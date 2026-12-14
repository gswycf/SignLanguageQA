"""Inspect/export the public annotations: python -m dataloader --help."""

from __future__ import annotations

import argparse
import json
from collections import Counter

from .dataset import load_huggingface, load_qa_jsonl, write_qa_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--jsonl", nargs="+", metavar="PATH", help="Local public-release JSONL files")
    source.add_argument("--huggingface", action="store_true", help="Download the existing public SignQA-2026 release")
    parser.add_argument("--dataset", choices=["csl", "phoenix"], help="Dataset filter; required for --huggingface")
    parser.add_argument("--split", choices=["train", "dev", "validation", "test"], help="Split filter; required for --huggingface")
    parser.add_argument("--revision", help="Optional Hub commit for a fixed input")
    parser.add_argument("--output", help="Export selected public-schema records as JSONL")
    args = parser.parse_args()
    if args.huggingface:
        if args.dataset is None or args.split is None:
            parser.error("--huggingface requires --dataset and --split")
        rows = load_huggingface(args.dataset, args.split, revision=args.revision)
    else:
        if args.revision is not None:
            parser.error("--revision requires --huggingface")
        rows = load_qa_jsonl(args.jsonl, split=args.split, dataset=args.dataset)
    if not rows:
        parser.error("No records match the selected input/split/dataset")
    if args.output:
        write_qa_jsonl(rows, args.output)
    print(json.dumps({
        "qa_pairs": len(rows),
        "videos": len({(row["dataset"], row["split"], row["video_id"]) for row in rows}),
        "datasets": dict(Counter(row["dataset"] for row in rows)),
        "splits": dict(Counter(row["split"] for row in rows)),
        "modules": dict(Counter(row["module"] for row in rows)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
