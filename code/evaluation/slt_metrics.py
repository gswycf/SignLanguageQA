from __future__ import annotations

import math
import re
from collections import Counter


def normalize_metric_text(text: str) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"([.,!?;:])", r" \1 ", text)
    return " ".join(text.split())


def tokenize_text(text: str) -> list[str]:
    return normalize_metric_text(text).split()


def lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for token_a in a:
        prev = 0
        for idx, token_b in enumerate(b, start=1):
            old = dp[idx]
            if token_a == token_b:
                dp[idx] = prev + 1
            else:
                dp[idx] = max(dp[idx], dp[idx - 1])
            prev = old
    return dp[-1]


def corpus_rouge_l(refs: list[str], hyps: list[str]) -> float:
    scores = []
    for ref, hyp in zip(refs, hyps):
        ref_tokens = tokenize_text(ref)
        hyp_tokens = tokenize_text(hyp)
        if not ref_tokens or not hyp_tokens:
            scores.append(0.0)
            continue
        lcs = lcs_len(ref_tokens, hyp_tokens)
        precision = lcs / len(hyp_tokens)
        recall = lcs / len(ref_tokens)
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return 100.0 * sum(scores) / max(1, len(scores))


def sign_style_rouge_l(refs: list[str], hyps: list[str]) -> float:
    """ROUGE-L used by SignDINO and Uni-Sign external_metrics/Rouge.py."""
    scores = []
    for ref, hyp in zip(refs, hyps):
        ref_tokens = tokenize_text(ref)
        hyp_tokens = tokenize_text(hyp)
        if not ref_tokens or not hyp_tokens:
            scores.append(0.0)
            continue
        lcs = lcs_len(hyp_tokens, ref_tokens)
        recall = lcs / len(ref_tokens)
        precision = lcs / len(hyp_tokens)
        beta = precision / (recall + 1e-12)
        numerator = (1 + beta**2) * recall * precision
        denominator = recall + beta**2 * precision
        scores.append(numerator / (denominator + 1e-12))
    return 100.0 * sum(scores) / max(1, len(scores))


def fallback_corpus_bleu_scores(refs: list[str], hyps: list[str], max_order: int = 4) -> dict[str, float]:
    matches = [0] * max_order
    totals = [0] * max_order
    ref_len = 0
    hyp_len = 0
    for ref, hyp in zip(refs, hyps):
        ref_tokens = tokenize_text(ref)
        hyp_tokens = tokenize_text(hyp)
        ref_len += len(ref_tokens)
        hyp_len += len(hyp_tokens)
        for order in range(1, max_order + 1):
            ref_counts = Counter(tuple(ref_tokens[i : i + order]) for i in range(max(0, len(ref_tokens) - order + 1)))
            hyp_counts = Counter(tuple(hyp_tokens[i : i + order]) for i in range(max(0, len(hyp_tokens) - order + 1)))
            overlap = hyp_counts & ref_counts
            matches[order - 1] += sum(overlap.values())
            totals[order - 1] += sum(hyp_counts.values())
    precisions = [(matches[i] + 1.0) / (totals[i] + 1.0) for i in range(max_order)]
    brevity = 0.0 if hyp_len == 0 else min(1.0, math.exp(1.0 - ref_len / hyp_len))
    return {
        f"bleu{order}": 100.0
        * brevity
        * math.exp(sum(math.log(p) for p in precisions[:order]) / order)
        for order in range(1, max_order + 1)
    }


def _extract_bleu_scores(bleu_result) -> dict[str, float] | None:
    if hasattr(bleu_result, "scores"):
        scores = list(getattr(bleu_result, "scores"))
        return {f"bleu{idx + 1}": float(score) for idx, score in enumerate(scores[:4])}
    if hasattr(bleu_result, "precisions") and hasattr(bleu_result, "bp"):
        precisions = [float(item) / 100.0 for item in list(getattr(bleu_result, "precisions"))[:4]]
        bp = float(getattr(bleu_result, "bp"))
        scores = {}
        for order in range(1, 5):
            order_precisions = precisions[:order]
            if len(order_precisions) < order or any(item <= 0.0 for item in order_precisions):
                scores[f"bleu{order}"] = 0.0
            else:
                scores[f"bleu{order}"] = 100.0 * bp * math.exp(sum(math.log(item) for item in order_precisions) / order)
        return scores
    return None


def corpus_bleu_scores(refs: list[str], hyps: list[str]) -> dict[str, float]:
    refs = [normalize_metric_text(ref) for ref in refs]
    hyps = [normalize_metric_text(hyp) for hyp in hyps]
    try:
        import sacrebleu
    except ImportError:
        return fallback_corpus_bleu_scores(refs, hyps)
    if hasattr(sacrebleu, "raw_corpus_bleu"):
        try:
            bleu_result = sacrebleu.raw_corpus_bleu(hyps, [refs])
        except TypeError:
            return fallback_corpus_bleu_scores(refs, hyps)
        scores = _extract_bleu_scores(bleu_result)
        if scores is not None:
            return scores
    return fallback_corpus_bleu_scores(refs, hyps)


def corpus_bleu(refs: list[str], hyps: list[str]) -> float:
    return corpus_bleu_scores(refs, hyps)["bleu4"]


def metric_score(metric: str, refs: list[str], hyps: list[str]) -> float:
    metric = str(metric or "rouge").lower()
    if metric in {"bleu", "bleu1", "bleu2", "bleu3", "bleu4"}:
        bleu_scores = corpus_bleu_scores(refs, hyps)
        return bleu_scores["bleu4" if metric == "bleu" else metric]
    if metric in {"rouge_f1", "rouge-l-f1"}:
        return corpus_rouge_l(refs, hyps)
    if metric in {"rouge", "rouge_l", "rouge-l"}:
        return sign_style_rouge_l(refs, hyps)
    raise ValueError(f"Unsupported SLT metric: {metric}")


def _char_spaced_zh(text: str) -> str:
    text = str(text or "").replace(" ", "").replace("\n", "")
    text = text.replace("，", ",").replace("？", "?")
    return " ".join(list(text))


def prepare_slt_metric_texts(cfg: dict, refs: list[str], hyps: list[str]) -> tuple[list[str], list[str]]:
    dataset_name = str(cfg.get("dataset", "")).lower()
    level = str(cfg.get("metric_level", cfg.get("level", ""))).lower()
    language = str(cfg.get("language", cfg.get("target_language", ""))).lower()
    use_char_level = level == "char" or language in {"zh", "cn", "chinese"} or "csl" in dataset_name
    if not use_char_level:
        return refs, hyps
    return [_char_spaced_zh(ref) for ref in refs], [_char_spaced_zh(hyp) for hyp in hyps]
