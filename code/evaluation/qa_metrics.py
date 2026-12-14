from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .gen_metrics import bleurt_corpus
from .slt_metrics import corpus_bleu_scores, corpus_rouge_l
def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Levenshtein distance over tokens, without the training utility module."""
    dp = list(range(len(hyp) + 1))
    for i, ref_token in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hyp_token in enumerate(hyp, start=1):
            old = dp[j]
            cost = 0 if ref_token == hyp_token else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = old
    return dp[-1]


class TemplateMatcher:
    def __init__(self, config_path: str | Path):
        with Path(config_path).open("r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.patterns: dict[tuple[int, str], list[re.Pattern[str]]] = {}
        self.common_patterns: dict[str, list[re.Pattern[str]]] = {}
        self.pattern_modules: dict[int, str] = {}
        self._compile_patterns()
        self._compile_common_templates()
        self._compile_dynamic_templates()

    def _compile_patterns(self) -> None:
        for pattern in self.config.get("patterns", []):
            pattern_id = int(pattern["id"])
            self.pattern_modules[pattern_id] = str(pattern.get("module", "unknown"))
            for lang_dict in pattern.get("answers", {}).values():
                for lang, templates in lang_dict.items():
                    key = (pattern_id, str(lang))
                    self.patterns.setdefault(key, [])
                    for template in templates:
                        regex = self._template_to_regex(str(template))
                        if regex is not None:
                            self.patterns[key].append(regex)

    def _compile_common_templates(self) -> None:
        for lang_dict in self.config.get("common_templates", {}).values():
            for lang, templates in lang_dict.items():
                self.common_patterns.setdefault(str(lang), [])
                for template in templates:
                    regex = self._template_to_regex(str(template))
                    if regex is not None:
                        self.common_patterns[str(lang)].append(regex)

    def _compile_dynamic_templates(self) -> None:
        dynamic = {
            29: {
                "zh": '这段手语的意思是“{spoken_text}”。',
                "de": 'Diese Gebärdsequenz bedeutet "{spoken_text}".',
                "en": 'The meaning of this signing is "{spoken_text}".',
            },
            30: {
                "zh": "这个手语视频的gloss序列是“{seq}”。",
                "de": 'Die Gloss-Sequenz des Videos ist "{seq}".',
                "en": 'The gloss sequence of this video is "{seq}".',
            },
        }
        for pattern_id, lang_templates in dynamic.items():
            for lang, template in lang_templates.items():
                regex = self._template_to_regex(template)
                if regex is not None:
                    self.patterns.setdefault((pattern_id, lang), []).append(regex)

    @staticmethod
    def _template_to_regex(template: str) -> re.Pattern[str] | None:
        try:
            regex = re.escape(template)
            regex = re.sub(r"\\{.*?\\}", "(.+)", regex)
            return re.compile(f"^{regex}$")
        except re.error:
            return None

    def extract_variables(self, pattern_id: Any, lang: Any, sentence: str) -> list[str] | None:
        pattern_id = parse_pattern_id(pattern_id)
        lang = str(lang or "")
        sentence = str(sentence or "")
        if pattern_id >= 0:
            for regex in self.patterns.get((pattern_id, lang), []):
                match = regex.match(sentence)
                if match:
                    return [group for group in match.groups() if group]
        for regex in self.common_patterns.get(lang, []):
            match = regex.match(sentence)
            if match:
                return [group for group in match.groups() if group]
        return None

    def get_module_name(self, pattern_id: Any) -> str:
        return self.pattern_modules.get(parse_pattern_id(pattern_id), "unknown")


def parse_pattern_id(pattern_id: Any) -> int:
    try:
        return int(pattern_id)
    except (TypeError, ValueError):
        try:
            return int(float(pattern_id))
        except (TypeError, ValueError):
            return -1


def normalize_qa_text(text: str) -> str:
    text = str(text or "").lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def tokenize_qa(text: str) -> list[str]:
    text = normalize_qa_text(text)
    return text.split() if " " in text else list(text)


def qa_f1_score(ref: str, hyp: str) -> float:
    ref_tokens = tokenize_qa(ref)
    hyp_tokens = tokenize_qa(hyp)
    if not ref_tokens and not hyp_tokens:
        return 1.0
    if not ref_tokens or not hyp_tokens:
        return 0.0
    common = Counter(ref_tokens) & Counter(hyp_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(hyp_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def qa_em_score(ref: str, hyp: str) -> float:
    return float(normalize_qa_text(ref) == normalize_qa_text(hyp))


def qa_em_f1(refs: list[str], hyps: list[str], prefix: str = "") -> dict[str, float]:
    if not refs:
        return {f"{prefix}em": 0.0, f"{prefix}f1": 0.0}
    em = sum(qa_em_score(ref, hyp) for ref, hyp in zip(refs, hyps)) / len(refs) * 100
    f1 = sum(qa_f1_score(ref, hyp) for ref, hyp in zip(refs, hyps)) / len(refs) * 100
    return {f"{prefix}em": em, f"{prefix}f1": f1}


def qa_text_metrics(refs: list[str], hyps: list[str]) -> dict[str, float]:
    return {"rouge": corpus_rouge_l(refs, hyps), **qa_em_f1(refs, hyps)}


def contains_cjk(text: str) -> bool:
    return any("一" <= char <= "鿿" for char in str(text or ""))


def char_spaced_cjk(text: str) -> str:
    text = str(text or "").replace(" ", "").replace("\n", "")
    return " ".join(list(text))


def prepare_slt_bleu_texts(refs: list[str], preds: list[str]) -> tuple[list[str], list[str]]:
    if any(contains_cjk(item) for item in refs + preds):
        return [char_spaced_cjk(item) for item in refs], [char_spaced_cjk(item) for item in preds]
    return refs, preds


def slt_payload_rouge_l(refs: list[str], preds: list[str]) -> float:
    """ROUGE-L over template-stripped M4 payloads.

    German is scored at word level; Chinese is character-spaced first, matching
    the existing SLT BLEU preprocessing rather than treating a full Chinese
    sentence as one token.
    """
    metric_refs, metric_preds = prepare_slt_bleu_texts(refs, preds)
    return corpus_rouge_l(metric_refs, metric_preds)


def build_variable_text(values: list[str] | None) -> str:
    return " ".join(str(value).strip() for value in (values or []) if str(value).strip())


def normalize_entity_value(value: str) -> str:
    text = str(value or "").lower().strip()
    text = re.sub(r"[\"'`“”‘’]", "", text)
    text = re.sub(r"[，。！？、；：,.!?;:\[\]（）(){}<>]", " ", text)
    return " ".join(text.split())


def signqa_category(pattern_id: Any) -> str:
    pattern_id = parse_pattern_id(pattern_id)
    if 1 <= pattern_id <= 27:
        return "structured"
    if pattern_id == 28:
        return "nmm"
    if pattern_id == 29:
        return "slt"
    if pattern_id == 30:
        return "cslr"
    return "unknown"


def extract_quoted_text(text: str) -> str:
    matches = re.findall(r"[“\"]([^”\"]+)[”\"]", str(text or ""))
    return matches[-1].strip() if matches else ""


def strip_answer_content(pattern_id: Any, text: str) -> str:
    text = str(text or "").strip()
    quoted = extract_quoted_text(text)
    if quoted:
        return quoted
    pattern_id = parse_pattern_id(pattern_id)
    if pattern_id == 29:
        markers = ("意思是", "完整句子是", "表达的是", "翻译为", "翻译成", "bedeutet", "meaning")
    elif pattern_id == 30:
        markers = ("gloss序列是", "gloss sequenz", "gloss sequence", "sequenz", "sequence")
    else:
        markers = ()
    lowered = text.lower()
    for marker in markers:
        index = lowered.find(marker.lower())
        if index >= 0:
            text = text[index + len(marker) :]
            break
    text = re.sub(r"^[：:\s]+", "", text)
    text = re.sub(r"[。.!！?？]+$", "", text)
    return text.strip("“”\"'` ")


def normalize_answer_payload(pattern_id: Any, text: str) -> str:
    text = strip_answer_content(pattern_id, text)
    text = re.sub(r"[\"'`“”‘’]", "", text)
    text = re.sub(r"[，。！？、；：,.!?;:\[\]（）(){}<>/|]", " ", text)
    return " ".join(text.split())


def binary_question_label(text: str) -> int | None:
    text = re.sub(r"\s+", "", str(text or "").lower())
    negative = ("不是", "并非", "没有在提问", "不是疑问", "not", "no", "nein", "nicht", "kein")
    positive = ("是一句疑问", "是一个疑问", "是疑问", "是在提问", "问问题", "yes", "question", "ja")
    if any(item in text for item in negative):
        return 0
    if any(item in text for item in positive):
        return 1
    return None


def anls_score(ref: str, hyp: str, threshold: float = 0.5) -> float:
    ref = normalize_entity_value(ref)
    hyp = normalize_entity_value(hyp)
    if not ref and not hyp:
        return 1.0
    if not ref or not hyp:
        return 0.0
    ref_units = ref.split() if " " in ref else list(ref)
    hyp_units = hyp.split() if " " in hyp else list(hyp)
    norm_dist = edit_distance(ref_units, hyp_units) / max(len(ref_units), len(hyp_units))
    return 1.0 - norm_dist if norm_dist <= threshold else 0.0


def init_signqa_records() -> dict[str, dict[str, list[Any]]]:
    return {
        "structured": {"refs": [], "preds": [], "anls": []},
        "nmm": {"refs": [], "preds": []},
        "slt": {"refs": [], "preds": []},
        "cslr": {"refs": [], "preds": []},
    }


def add_signqa_record(records, pattern_id: Any, ref: str, pred: str, ref_vars: list[str], pred_vars: list[str] | None) -> None:
    category = signqa_category(pattern_id)
    ref_value = build_variable_text(ref_vars)
    pred_value = build_variable_text(pred_vars or [])
    if category == "structured":
        ref_payload = ref_value or normalize_answer_payload(pattern_id, ref)
        pred_payload = pred_value or normalize_answer_payload(pattern_id, pred)
        records["structured"]["refs"].append(ref_payload)
        records["structured"]["preds"].append(pred_payload)
        records["structured"]["anls"].append(anls_score(ref_payload, pred_payload))
    elif category == "nmm":
        ref_label = binary_question_label(ref)
        pred_label = binary_question_label(pred)
        if ref_label is not None:
            records["nmm"]["refs"].append(ref_label)
            records["nmm"]["preds"].append(pred_label)
    elif category == "slt":
        records["slt"]["refs"].append(ref_value or strip_answer_content(pattern_id, ref))
        records["slt"]["preds"].append(pred_value or strip_answer_content(pattern_id, pred))
    elif category == "cslr":
        records["cslr"]["refs"].append(normalize_answer_payload(pattern_id, ref_value or ref))
        records["cslr"]["preds"].append(normalize_answer_payload(pattern_id, pred_value or pred))


def compute_signqa_metrics(
    records: dict[str, dict[str, list[Any]]],
    qa_eval_cfg: dict[str, Any] | None = None,
    metric_cfg: dict[str, Any] | None = None,
    log=None,
) -> dict[str, float]:
    cfg = qa_eval_cfg or {}
    metric_cfg = metric_cfg or {}
    metrics: dict[str, float] = {
        "signqa_structured_count": float(len(records["structured"]["refs"])),
        "signqa_nmm_count": float(len(records["nmm"]["refs"])),
        "signqa_slt_count": float(len(records["slt"]["refs"])),
        "signqa_cslr_count": float(len(records["cslr"]["refs"])),
    }
    components: dict[str, float] = {}

    structured_refs = records["structured"]["refs"]
    structured_preds = records["structured"]["preds"]
    if structured_refs:
        perf = qa_em_f1(structured_refs, structured_preds, prefix="variable_")
        metrics["signqa_structured_value_em"] = perf["variable_em"]
        metrics["signqa_structured_value_f1"] = perf["variable_f1"]
        metrics["signqa_structured_anls"] = sum(records["structured"]["anls"]) / len(records["structured"]["anls"]) * 100
        metrics["signqa_structured_score"] = perf["variable_f1"]
        components["structured"] = metrics["signqa_structured_score"]
    else:
        metrics.update(signqa_structured_value_em=0.0, signqa_structured_value_f1=0.0, signqa_structured_anls=0.0, signqa_structured_score=0.0)

    nmm_refs = records["nmm"]["refs"]
    nmm_preds = records["nmm"]["preds"]
    if nmm_refs:
        metrics["signqa_nmm_binary_acc"] = sum(int(r == p) for r, p in zip(nmm_refs, nmm_preds)) / len(nmm_refs) * 100
        metrics["signqa_nmm_parse_rate"] = sum(int(p is not None) for p in nmm_preds) / len(nmm_refs) * 100
        metrics["signqa_nmm_score"] = metrics["signqa_nmm_binary_acc"]
        components["nmm"] = metrics["signqa_nmm_score"]
    else:
        metrics.update(signqa_nmm_binary_acc=0.0, signqa_nmm_parse_rate=0.0, signqa_nmm_score=0.0)

    slt_refs = records["slt"]["refs"]
    slt_preds = records["slt"]["preds"]
    if slt_refs:
        perf = qa_em_f1(slt_refs, slt_preds, prefix="variable_")
        bleu_refs, bleu_preds = prepare_slt_bleu_texts(slt_refs, slt_preds)
        bleu = corpus_bleu_scores(bleu_refs, bleu_preds)
        metrics.update(
            signqa_slt_text_em=perf["variable_em"],
            signqa_slt_text_f1=perf["variable_f1"],
            signqa_slt_rouge_l=slt_payload_rouge_l(slt_refs, slt_preds),
        )
        for order in range(1, 5):
            metrics[f"signqa_slt_bleu{order}"] = bleu[f"bleu{order}"]
        slt_metric = str(cfg.get("slt_metric", "bleurt")).lower()
        if slt_metric == "bleurt":
            bleurt, reason = bleurt_corpus(
                slt_refs,
                slt_preds,
                checkpoint=metric_cfg.get("bleurt_checkpoint"),
                model=metric_cfg.get("bleurt_model"),
                batch_size=int(metric_cfg.get("bleurt_batch_size", 64)),
            )
            if bleurt is None:
                raise RuntimeError(f"signqa_slt_score requires BLEURT, but BLEURT could not be computed: {reason}")
            metrics["signqa_slt_bleurt"] = bleurt
            metrics["signqa_slt_score"] = bleurt
            if log is not None:
                log(f"SLT payload BLEURT={bleurt:.4f} over {len(slt_refs)} samples")
        elif slt_metric in {"bleu", "bleu4"}:
            metrics["signqa_slt_score"] = bleu["bleu4"]
        else:
            metrics["signqa_slt_score"] = perf["variable_f1"]
        components["slt"] = metrics["signqa_slt_score"]
    else:
        metrics.update(
            signqa_slt_text_em=0.0,
            signqa_slt_text_f1=0.0,
            signqa_slt_rouge_l=0.0,
            signqa_slt_bleurt=0.0,
            signqa_slt_score=0.0,
        )
        for order in range(1, 5):
            metrics[f"signqa_slt_bleu{order}"] = 0.0

    cslr_refs = records["cslr"]["refs"]
    cslr_preds = records["cslr"]["preds"]
    valid_pairs = [(ref, pred) for ref, pred in zip(cslr_refs, cslr_preds) if str(ref).strip()]
    if valid_pairs:
        total_err = 0
        total_ref = 0
        for ref, pred in valid_pairs:
            ref_tokens = str(ref).split()
            pred_tokens = str(pred).split()
            total_err += edit_distance(ref_tokens, pred_tokens)
            total_ref += len(ref_tokens)
        wer = 100.0 * total_err / max(1, total_ref)
        metrics["signqa_cslr_wer"] = wer
        metrics["signqa_cslr_score"] = max(0.0, min(100.0, 100.0 - wer))
        components["cslr"] = metrics["signqa_cslr_score"]
    else:
        metrics.update(signqa_cslr_wer=0.0, signqa_cslr_score=0.0)

    weights = cfg.get("signqa_score_weights", {}) or {}
    total = 0.0
    total_weight = 0.0
    for name, value in components.items():
        weight = float(weights.get(name, 1.0))
        if weight <= 0:
            continue
        total += float(value) * weight
        total_weight += weight
    metrics["signqa_score"] = total / total_weight if total_weight > 0 else 0.0
    metrics["signqa_component_count"] = float(len(components))
    return metrics


def compute_qa_metrics(
    refs: list[str],
    hyps: list[str],
    pattern_ids: list[Any],
    langs: list[str],
    matcher: TemplateMatcher | None,
    qa_eval_cfg: dict[str, Any] | None = None,
    metric_cfg: dict[str, Any] | None = None,
    log=None,
) -> dict[str, float]:
    metrics = qa_text_metrics(refs, hyps)
    records = init_signqa_records()
    variable_refs: list[str] = []
    variable_preds: list[str] = []
    correct_entities = 0
    total_entities = 0
    matched_values = 0
    total_values = 0

    for ref, hyp, pattern_id, lang in zip(refs, hyps, pattern_ids, langs):
        ref_vars = matcher.extract_variables(pattern_id, lang, ref) if matcher is not None else None
        pred_vars = matcher.extract_variables(pattern_id, lang, hyp) if matcher is not None else None
        ref_vars = ref_vars or []
        add_signqa_record(records, pattern_id, ref, hyp, ref_vars, pred_vars)
        if not ref_vars:
            continue

        total_entities += 1
        norm_hyp = normalize_entity_value(hyp)
        all_found = True
        for value in ref_vars:
            norm_value = normalize_entity_value(value)
            if not norm_value:
                continue
            total_values += 1
            if norm_value in norm_hyp:
                matched_values += 1
            else:
                all_found = False
        correct_entities += int(all_found)
        variable_refs.append(build_variable_text(ref_vars))
        variable_preds.append(build_variable_text(pred_vars or []))

    metrics["entity_acc"] = 100.0 * correct_entities / total_entities if total_entities else 0.0
    metrics["entity_recall"] = 100.0 * matched_values / total_values if total_values else 0.0
    metrics.update(qa_em_f1(variable_refs, variable_preds, prefix="variable_"))
    metrics["entity_f1"] = metrics.get("variable_f1", 0.0)
    metrics.update(compute_signqa_metrics(records, qa_eval_cfg=qa_eval_cfg, metric_cfg=metric_cfg, log=log))
    for order in range(1, 5):
        metrics[f"bleu{order}"] = metrics.get(f"signqa_slt_bleu{order}", 0.0)
    for category in ("structured", "nmm", "slt", "cslr"):
        metrics[f"{category}_score"] = metrics.get(f"signqa_{category}_score", 0.0)
        metrics[f"{category}_count"] = metrics.get(f"signqa_{category}_count", 0.0)
    metrics.setdefault("cider_d", 0.0)
    return metrics
