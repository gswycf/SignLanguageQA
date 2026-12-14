"""Score saved answers. This module never runs SignQA model inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.gen_metrics import compute_overall_metrics
from evaluation.qa_metrics import (
    TemplateMatcher,
    add_signqa_record,
    compute_qa_metrics,
    init_signqa_records,
)

_BLEURT_TAG = "__SIGNQA_BLEURT__"
_DATASETS = {
    "phoenix": "phoenix", "phoenix14t": "phoenix", "phoenix14t-qa": "phoenix",
    "PHOENIX-2014T": "phoenix", "csl": "csl", "csl_daily": "csl",
    "csl-daily-qa": "csl", "CSL-Daily": "csl",
}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: empty input")
    return rows


def _text(row: dict, fields: tuple[str, ...], label: str, allow_empty: bool = False) -> str:
    supplied = [(field, row[field]) for field in fields if field in row]
    if not supplied or any(not isinstance(value, str) for _, value in supplied):
        raise ValueError(f"{label}: expected a string in {' or '.join(fields)}")
    if len({value for _, value in supplied}) > 1:
        raise ValueError(f"{label}: conflicting values in {' and '.join(fields)}")
    value = supplied[0][1]
    if not allow_empty and not value.strip():
        raise ValueError(f"{label}: empty {fields[0]}")
    return value


def _pattern_id(row: dict, label: str) -> int:
    value = row.get("pattern_id")
    if isinstance(value, bool) or not (
        isinstance(value, int) or (isinstance(value, str) and value.isdecimal())
    ):
        raise ValueError(f"{label}: pattern_id must be a positive integer")
    value = int(value)
    if value < 1:
        raise ValueError(f"{label}: pattern_id must be a positive integer")
    return value


def _key(row: dict, label: str, use_qa_id: bool) -> str | tuple[str, int]:
    if use_qa_id:
        return _text(row, ("qa_id",), label)
    return (_text(row, ("video_id",), label), _pattern_id(row, label))


def prepare_rows(predictions: list[dict], dataset: str,
                 references: list[dict] | None = None,
                 split: str | None = None) -> list[dict]:
    """Validate and align one complete prediction set, without positional joins.

    With references, use qa_id when every row has it, otherwise the exact
    (video_id, pattern_id) pair. Missing, extra and duplicate predictions fail.
    Empty predictions remain in the corpus and are scored as failures.
    """
    if not predictions or references == []:
        raise ValueError("Cannot evaluate an empty prediction/reference set")
    source = references if references is not None else predictions
    if any(not isinstance(row, dict) for row in source + predictions):
        raise ValueError("Every prediction and reference row must be a JSON object")
    use_qa_id = all(isinstance(row.get("qa_id"), str) and row["qa_id"].strip()
                    for row in source + predictions)

    def indexed(rows: list[dict], label: str) -> dict:
        result = {}
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"{label} row {index}: expected an object")
            key = _key(row, f"{label} row {index}", use_qa_id)
            if key in result:
                raise ValueError(f"Duplicate {label} key: {key!r}")
            result[key] = row
        return result

    reference_index = indexed(source, "reference")
    prediction_index = indexed(predictions, "prediction")
    missing = reference_index.keys() - prediction_index.keys()
    extra = prediction_index.keys() - reference_index.keys()
    if missing or extra:
        raise ValueError(f"Prediction coverage mismatch: {len(missing)} missing, "
                         f"{len(extra)} extra; missing examples={list(missing)[:3]!r}; "
                         f"extra examples={list(extra)[:3]!r}")
    rows = []
    splits = set()
    for index, (key, ref_row) in enumerate(reference_index.items()):
        pred_row = prediction_index[key]
        label = f"row {index} ({key!r})"
        reference_fields = ("answer", "reference", "answer_gt") if references is not None else ("reference", "answer_gt")
        reference = _text(ref_row, reference_fields, label)
        prediction = _text(pred_row, ("prediction", "answer_pred"), label, allow_empty=True)
        pid = _pattern_id(ref_row, label)
        video_id = _text(ref_row, ("video_id",), label)
        lang = ref_row.get("lang") or ("de" if dataset == "phoenix" else "zh")
        if not isinstance(lang, str):
            raise ValueError(f"{label}: lang must be a string")
        for field in ("video_id", "pattern_id", "lang", "split", "dataset"):
            if field in pred_row and field in ref_row and pred_row[field] != ref_row[field]:
                # Numeric pattern strings are accepted as long as the values agree.
                if field == "pattern_id" and _pattern_id(pred_row, label) == pid:
                    continue
                raise ValueError(f"{label}: prediction {field} differs from reference")
        if references is not None:
            for field in ("answer_gt", "reference"):
                if field in pred_row and pred_row[field] != reference:
                    raise ValueError(f"{label}: prediction-supplied {field} differs from reference")
        for metadata_row in (ref_row, pred_row):
            if "dataset" in metadata_row:
                if not isinstance(metadata_row["dataset"], str) or _DATASETS.get(metadata_row["dataset"]) != dataset:
                    raise ValueError(f"{label}: dataset does not match --dataset={dataset}")
            if "split" in metadata_row:
                value = metadata_row["split"]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{label}: split must be a non-empty string")
                splits.add(value)
        rows.append({"reference": reference, "prediction": prediction,
                     "pattern_id": pid, "video_id": video_id, "lang": lang})
    if len(splits) > 1:
        raise ValueError(f"Mixed evaluation splits: {sorted(splits)}")
    if split and splits and splits != {split}:
        raise ValueError(f"Input split {sorted(splits)} does not match --split={split}")
    return rows


def _bleurt_worker(path: str) -> None:
    from evaluation.gen_metrics import _bleurt_official, _bleurt_pytorch

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    backend = payload["backend"]
    loader = _bleurt_official if backend == "tensorflow" else _bleurt_pytorch
    value, reason = loader(payload["checkpoint"], payload["references"],
                           payload["predictions"], payload["batch_size"])
    print(_BLEURT_TAG + json.dumps({"score": value, "reason": reason}))


def bleurt_subprocess(refs: list[str], hyps: list[str], checkpoint: str,
                      backend: str, batch_size: int = 64,
                      timeout: int = 1800) -> float:
    """Isolate optional BLEURT native dependencies from the metric process."""
    with tempfile.TemporaryDirectory(prefix="signqa_bleurt_") as directory:
        path = Path(directory) / "pairs.json"
        path.write_text(json.dumps({"references": refs, "predictions": hyps,
                                   "checkpoint": checkpoint, "backend": backend,
                                   "batch_size": batch_size}, ensure_ascii=False), encoding="utf-8")
        try:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--bleurt-worker", str(path)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"BLEURT timed out after {timeout}s") from exc
    if process.returncode:
        raise RuntimeError(f"BLEURT failed (exit {process.returncode}): {process.stderr[-1000:]}")
    for line in reversed(process.stdout.splitlines()):
        if line.startswith(_BLEURT_TAG):
            result = json.loads(line[len(_BLEURT_TAG):])
            score = result.get("score")
            if score is None or not math.isfinite(score):
                raise RuntimeError(f"BLEURT unavailable: {result.get('reason', 'invalid score')}")
            return float(score)
    raise RuntimeError("BLEURT worker returned no result")


def evaluate_rows(rows: list[dict], dataset: str, *, category_metrics: bool = False,
                  bleurt_checkpoint: str | None = None,
                  bleurt_backend: str = "tensorflow", bleurt_batch_size: int = 64) -> dict:
    import sacrebleu

    if not rows:
        raise ValueError("Cannot evaluate an empty set")
    refs = [row["reference"] for row in rows]
    hyps = [row["prediction"] for row in rows]
    result = {f"overall_{key}": value for key, value in compute_overall_metrics(
        refs, hyps, {"dataset": dataset}, run_bleurt=False).items()}
    if category_metrics:
        unsupported = sorted({row["pattern_id"] for row in rows} - set(range(1, 31)))
        if unsupported:
            raise ValueError(f"Legacy category metrics require pattern IDs 1–30; got {unsupported}")
        if any(row["pattern_id"] == 29 for row in rows) and not bleurt_checkpoint:
            raise ValueError("Legacy category score requires --bleurt-checkpoint for pattern 29")
        matcher = TemplateMatcher(Path(__file__).with_name("answer_templates.json"))
        weights = {"structured": 1.0, "nmm": 0.0 if dataset == "phoenix" else 1.0,
                   "slt": 1.0, "cslr": 1.0}
        # Compute BLEURT separately so a native backend crash cannot kill this process.
        metrics = compute_qa_metrics(
            refs, hyps, [row["pattern_id"] for row in rows], [row["lang"] for row in rows],
            matcher, qa_eval_cfg={"slt_metric": "bleu", "signqa_score_weights": weights},
        )
        records = init_signqa_records()
        for row in rows:
            ref_vars = matcher.extract_variables(row["pattern_id"], row["lang"], row["reference"])
            pred_vars = matcher.extract_variables(row["pattern_id"], row["lang"], row["prediction"])
            add_signqa_record(records, row["pattern_id"], row["reference"], row["prediction"],
                              ref_vars or [], pred_vars)
        if records["slt"]["refs"]:
            score = bleurt_subprocess(records["slt"]["refs"], records["slt"]["preds"],
                                      bleurt_checkpoint, bleurt_backend, bleurt_batch_size)
            metrics.update(signqa_slt_bleurt=score, signqa_slt_score=score, slt_score=score)
        denominator = sum(weight for name, weight in weights.items()
                          if metrics[f"signqa_{name}_count"] > 0 and weight > 0)
        metrics["signqa_score"] = sum(
            metrics[f"signqa_{name}_score"] * weight for name, weight in weights.items()
            if metrics[f"signqa_{name}_count"] > 0 and weight > 0
        ) / denominator if denominator else 0.0
        result.update(metrics)
    if bleurt_checkpoint:
        result["overall_bleurt"] = bleurt_subprocess(refs, hyps, bleurt_checkpoint,
                                                    bleurt_backend, bleurt_batch_size)
    result["count"] = len(rows)
    result["metric_config"] = {
        "dataset": dataset,
        "text_level": "character" if dataset == "csl" else "word",
        "sacrebleu_version": sacrebleu.__version__,
        "bleu": "raw_corpus_bleu; lowercase; punctuation spacing; floor smoothing 0.1; effective order",
        "rouge_l": "macro mean of token LCS F1, multiplied by 100",
        "cider_d": "single-reference corpus IDF, n=4, sigma=6; native scale",
        "bleurt": {"checkpoint": bleurt_checkpoint, "backend": bleurt_backend,
                   "batch_size": bleurt_batch_size, "scale": "raw mean (not multiplied by 100)"},
        "legacy_category_metrics": category_metrics,
    }
    return result


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--bleurt-worker":
        _bleurt_worker(sys.argv[2])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("phoenix", "csl"))
    parser.add_argument("--predictions", required=True, type=Path, help="Saved answers as JSONL")
    parser.add_argument("--references", type=Path, help="Trusted QA JSONL; match by qa_id or (video_id, pattern_id)")
    parser.add_argument("--split", choices=("train", "dev", "test"), help="Check split metadata when present")
    parser.add_argument("--output", type=Path, help="Metrics JSON; defaults to stdout")
    parser.add_argument("--category-metrics", action="store_true", help="Also compute the legacy pattern 1–30 protocol")
    parser.add_argument("--bleurt-checkpoint", help="Local checkpoint path or backend model ID; weights are not included")
    parser.add_argument("--bleurt-backend", choices=("tensorflow", "pytorch"), default="tensorflow")
    parser.add_argument("--bleurt-batch-size", type=int, default=64)
    args = parser.parse_args()
    try:
        if args.bleurt_batch_size < 1:
            raise ValueError("--bleurt-batch-size must be positive")
        rows = prepare_rows(load_jsonl(args.predictions), args.dataset,
                            load_jsonl(args.references) if args.references else None, args.split)
        result = evaluate_rows(rows, args.dataset, category_metrics=args.category_metrics,
                               bleurt_checkpoint=args.bleurt_checkpoint,
                               bleurt_backend=args.bleurt_backend, bleurt_batch_size=args.bleurt_batch_size)
        result["inputs"] = {
            "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
            "references_sha256": hashlib.sha256(args.references.read_bytes()).hexdigest() if args.references else None,
        }
        output = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            if args.output.resolve() in {args.predictions.resolve(), args.references.resolve() if args.references else None}:
                raise ValueError("--output must not overwrite an input file")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output, encoding="utf-8")
            print(f"Scored {len(rows)} answers; metrics saved to {args.output}")
        else:
            print(output, end="")
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.exit(2, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
