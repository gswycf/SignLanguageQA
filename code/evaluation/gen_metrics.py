"""Corpus-level generation metrics over the FULL answer strings (template included),
computed on ALL QA answers without category splitting.

Provides ROUGE-L, BLEU-1..4, CIDEr-D (self-contained), and BLEURT (optional, lazy).
Used by the QA evaluator to report dev/test numbers comparable to standard
caption/translation metrics. CJK (CSL-Daily) is scored at character level via the
shared ``prepare_slt_metric_texts``; BLEURT sees raw (untokenized) text.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from .slt_metrics import corpus_bleu_scores, corpus_rouge_l, prepare_slt_metric_texts, tokenize_text


# --------------------------------------------------------------------------- #
# CIDEr-D (self-contained, single-reference; pycocoevalcap-compatible algorithm)
# --------------------------------------------------------------------------- #
def _count_ngrams(tokens: list[str], n: int) -> Counter:
    counts: Counter = Counter()
    for k in range(1, n + 1):
        for i in range(len(tokens) - k + 1):
            counts[tuple(tokens[i : i + k])] += 1
    return counts


def cider_d(refs: list[str], hyps: list[str], n: int = 4, sigma: float = 6.0) -> float:
    """CIDEr-D over (single-reference) pairs. Native scale (~0-10), not x100."""
    ref_tokens = [tokenize_text(r) for r in refs]
    hyp_tokens = [tokenize_text(h) for h in hyps]
    num_docs = len(ref_tokens)
    if num_docs == 0:
        return 0.0

    # Document frequency of each n-gram over the reference corpus.
    df: dict[tuple, float] = defaultdict(float)
    for toks in ref_tokens:
        for ngram in set(_count_ngrams(toks, n).keys()):
            df[ngram] += 1.0
    log_num = math.log(max(1, num_docs))

    def tfidf(counts: Counter) -> tuple[dict[tuple, float], list[float]]:
        vec: dict[tuple, float] = defaultdict(float)
        norm = [0.0] * (n + 1)  # indexed by n-gram order
        for ngram, count in counts.items():
            order = len(ngram)
            idf = log_num - math.log(max(1.0, df.get(ngram, 0.0)))
            vec[ngram] = count * idf
            norm[order] += vec[ngram] * vec[ngram]
        return vec, [math.sqrt(x) for x in norm]

    scores = []
    for rt, ht in zip(ref_tokens, hyp_tokens):
        rvec, rnorm = tfidf(_count_ngrams(rt, n))
        hvec, hnorm = tfidf(_count_ngrams(ht, n))
        delta = float(len(ht) - len(rt))
        per_order = [0.0] * (n + 1)
        for ngram, hval in hvec.items():
            order = len(ngram)
            rval = rvec.get(ngram, 0.0)
            per_order[order] += min(hval, rval) * rval  # CIDEr-D clipping
        order_scores = []
        for order in range(1, n + 1):
            denom = hnorm[order] * rnorm[order]
            sim = per_order[order] / denom if denom > 0 else 0.0
            sim *= math.exp(-(delta ** 2) / (2 * sigma * sigma))  # length penalty
            order_scores.append(sim)
        scores.append(10.0 * sum(order_scores) / n)
    return sum(scores) / len(scores)


# --------------------------------------------------------------------------- #
# BLEURT (optional, lazy; cached across dev+test calls within one run)
# --------------------------------------------------------------------------- #
_BLEURT_CACHE: dict[str, Any] = {}


def _bleurt_official(checkpoint: str, refs: list[str], hyps: list[str], batch_size: int) -> tuple[float | None, str]:
    try:
        from bleurt import score as bleurt_score  # google-research/bleurt (TF)
    except Exception:
        return None, "official 'bleurt' package not importable"
    try:
        scorer = _BLEURT_CACHE.get(("tf", checkpoint))
        if scorer is None:
            scorer = bleurt_score.BleurtScorer(checkpoint)
            _BLEURT_CACHE[("tf", checkpoint)] = scorer
        vals = scorer.score(references=refs, candidates=hyps, batch_size=batch_size)
        return float(sum(vals) / max(1, len(vals))), "ok"
    except Exception as exc:
        return None, f"official bleurt load/score failed: {exc!r}"


def _bleurt_pytorch(model_id: str, refs: list[str], hyps: list[str], batch_size: int) -> tuple[float | None, str]:
    try:
        import torch
        from bleurt_pytorch import BleurtForSequenceClassification, BleurtTokenizer  # lucadiliello/BLEURT-20
    except Exception:
        return None, "'bleurt-pytorch' not installed (pip install bleurt-pytorch)"
    try:
        cache = _BLEURT_CACHE.get(("pt", model_id))
        if cache is None:
            tokenizer = BleurtTokenizer.from_pretrained(model_id)
            model = BleurtForSequenceClassification.from_pretrained(model_id).eval()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = model.to(device)
            cache = (tokenizer, model, device)
            _BLEURT_CACHE[("pt", model_id)] = cache
        tokenizer, model, device = cache
        vals: list[float] = []
        with torch.no_grad():
            for i in range(0, len(refs), batch_size):
                enc = tokenizer(
                    refs[i : i + batch_size],
                    hyps[i : i + batch_size],
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(device)
                logits = model(**enc).logits.squeeze(-1)
                vals.extend(logits.detach().cpu().tolist())
        return float(sum(vals) / max(1, len(vals))), "ok"
    except Exception as exc:
        return None, f"bleurt-pytorch load/score failed ({model_id!r}): {exc!r}"


def bleurt_corpus(
    refs: list[str],
    hyps: list[str],
    checkpoint: str | None = None,
    model: str | None = None,
    batch_size: int = 64,
) -> tuple[float | None, str]:
    """Mean BLEURT over all pairs (raw text). Returns (score, reason); score is None
    when BLEURT is unavailable/not configured, with `reason` explaining why. Never
    raises — a misconfigured BLEURT must not abort the rest of the evaluation.
    Tries the official TF checkpoint first, then bleurt-pytorch."""
    if not refs:
        return None, "no samples"
    if not checkpoint and not model:
        return None, "not configured (set bleurt_model or bleurt_checkpoint in the config)"
    if checkpoint:
        score, reason = _bleurt_official(checkpoint, refs, hyps, batch_size)
        if score is not None:
            return score, reason
    model_id = model or checkpoint
    if model_id:
        return _bleurt_pytorch(model_id, refs, hyps, batch_size)
    return None, "not configured"


# --------------------------------------------------------------------------- #
# Unified entry
# --------------------------------------------------------------------------- #
def compute_overall_metrics(
    refs: list[str],
    hyps: list[str],
    cfg: dict[str, Any],
    run_bleurt: bool = False,
    log=None,
) -> dict[str, float]:
    """ROUGE-L / BLEU-1..4 / CIDEr-D (+ optional BLEURT) over ALL answer strings
    (template included, no category split). CJK scored at char level. `log` (if
    given) is called with a one-line reason whenever BLEURT is not reported, so
    an "n/a" is always explained rather than silent."""
    if not refs:
        return {}
    metric_refs, metric_hyps = prepare_slt_metric_texts(cfg, refs, hyps)
    out: dict[str, float] = {}
    out["rouge_l"] = corpus_rouge_l(metric_refs, metric_hyps)
    bleu = corpus_bleu_scores(metric_refs, metric_hyps)
    for order in range(1, 5):
        out[f"bleu{order}"] = bleu[f"bleu{order}"]
    out["cider_d"] = cider_d(metric_refs, metric_hyps)
    if run_bleurt:
        score, reason = bleurt_corpus(
            refs,
            hyps,
            checkpoint=cfg.get("bleurt_checkpoint"),
            model=cfg.get("bleurt_model"),
            batch_size=int(cfg.get("bleurt_batch_size", 64)),
        )
        if score is not None:
            out["bleurt"] = score
        elif log is not None:
            log(f"BLEURT not reported (n/a): {reason}")
    return out
