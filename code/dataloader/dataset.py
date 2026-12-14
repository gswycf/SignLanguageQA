"""Read the eight-field SignQA-2026 schema without model dependencies."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

FIELDS = ("video_id", "split", "dataset", "module", "pattern_id", "question", "answer", "lang")
HF_REPOSITORY = "hulala/SignQA-2026"
HF_CONFIGS = {"csl": "csl-daily-qa", "phoenix": "phoenix14t-qa"}
DATASET_ALIASES = {"csl-daily-qa": "csl", "csl_daily": "csl", "phoenix14t-qa": "phoenix", "phoenix14t": "phoenix"}


def _split(value: str) -> str:
    result = {"validation": "dev"}.get(value.lower(), value.lower())
    if result not in {"train", "dev", "test"}:
        raise ValueError(f"Unknown split {value!r}; expected train, dev/validation, or test")
    return result


def _dataset(value: str) -> str:
    result = DATASET_ALIASES.get(value, value)
    if result not in HF_CONFIGS:
        raise ValueError(f"Unknown dataset {value!r}; expected csl or phoenix")
    return result


def _record(row: Mapping[str, Any], source: str) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError(f"{source}: expected a JSON object")
    missing = [key for key in FIELDS if key not in row]
    if missing:
        raise ValueError(f"{source}: missing required fields: {', '.join(missing)}")
    record = {key: row[key] for key in FIELDS}
    for key in FIELDS:
        if key == "pattern_id":
            if not isinstance(record[key], int) or isinstance(record[key], bool):
                raise ValueError(f"{source}: pattern_id must be an integer")
        elif not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f"{source}: {key} must be a nonempty string")
    record["split"] = _split(record["split"])
    record["dataset"] = _dataset(record["dataset"])
    if record["module"] not in {"M1", "M2", "M3", "M4", "M5"}:
        raise ValueError(f"{source}: module must be M1, M2, M3, M4, or M5")
    language = {"csl": "zh", "phoenix": "de"}[record["dataset"]]
    if record["lang"] != language:
        raise ValueError(f"{source}: {record['dataset']} records must use lang={language!r}")
    return record


def _select(rows: Iterable[Mapping[str, Any]], split: str | None, dataset: str | None) -> list[dict[str, Any]]:
    split = _split(split) if split is not None else None
    dataset = _dataset(dataset) if dataset is not None else None
    output = []
    for index, row in enumerate(rows):
        record = _record(row, f"record {index}")
        if split is not None and record["split"] != split:
            continue
        if dataset is not None and record["dataset"] != dataset:
            continue
        output.append(record)
    return output


def load_qa_jsonl(
    paths: str | Path | Sequence[str | Path],
    split: str | None = None,
    dataset: str | None = None,
) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL files in input order; blank lines are ignored.

    Pass multiple files as a list. Only the public eight fields are returned;
    question/answer text and template IDs are not changed.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    if not paths:
        raise ValueError("At least one JSONL path is required")

    def records():
        for path_value in paths:
            path = Path(path_value)
            with path.open("r", encoding="utf-8-sig") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    source = f"{path}:{line_number}"
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{source}: invalid JSON: {exc.msg}") from exc
                    yield _record(row, source)

    return _select(records(), split, dataset)


def load_huggingface(dataset: str, split: str, *, revision: str | None = None) -> list[dict[str, Any]]:
    """Load one split from the existing public release (requires ``datasets``).

    ``dev`` requests the Hub's ``validation`` split. Returned records use ``dev``
    to match the annotation files. Pass a Hub commit as revision for a fixed input.
    """
    dataset = _dataset(dataset)
    split = _split(split)
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Hugging Face loading requires: pip install datasets") from exc
    rows = load_dataset(
        HF_REPOSITORY,
        HF_CONFIGS[dataset],
        split="validation" if split == "dev" else split,
        revision=revision,
    )
    records = _select(rows, split, dataset)
    if len(records) != len(rows):
        raise ValueError("Hub rows contain a split/dataset different from the requested configuration")
    return records


def write_qa_jsonl(rows: Iterable[Mapping[str, Any]], path: str | Path) -> None:
    """Export the public schema as UTF-8 JSONL for independent evaluation."""
    # Validate before opening the destination so malformed input cannot truncate it.
    records = [_record(row, f"record {index}") for index, row in enumerate(rows)]
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class SignQADataset(Sequence):
    """A map-style annotation dataset usable with ``torch.utils.data.DataLoader``.

    PyTorch is optional: the class only needs Python's ``__len__``/``__getitem__``
    protocol. Set video_root to resolve your own videos, and optionally provide a
    video_loader(Path) callback to decode them. No visual transforms are applied.
    """

    def __init__(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        split: str | None = None,
        dataset: str | None = None,
        video_root: str | Path | None = None,
        video_template: str = "{split}/{video_id}.mp4",
        video_loader: Callable[[Path], Any] | None = None,
    ):
        self._rows = _select(rows, split, dataset)
        self.video_root = Path(video_root).resolve() if video_root is not None else None
        self.video_template = video_template
        self.video_loader = video_loader
        if video_loader is not None and self.video_root is None:
            raise ValueError("video_loader requires video_root")

    @classmethod
    def from_jsonl(cls, paths: str | Path | Sequence[str | Path], **kwargs) -> SignQADataset:
        return cls(load_qa_jsonl(paths), **kwargs)

    @classmethod
    def from_huggingface(cls, dataset: str, split: str, *, revision: str | None = None, **kwargs) -> SignQADataset:
        return cls(load_huggingface(dataset, split, revision=revision), **kwargs)

    def __len__(self) -> int:
        return len(self._rows)

    def _item(self, index: int) -> dict[str, Any]:
        row = dict(self._rows[index])
        if self.video_root is not None:
            # Never interpret an annotation's identifier as a path outside video_root.
            path = (self.video_root / self.video_template.format(**row)).resolve()
            if not path.is_relative_to(self.video_root):
                raise ValueError(f"Video path escapes video_root for video_id={row['video_id']!r}")
            if not path.exists():
                raise FileNotFoundError(f"Source video/frame directory not found: {path}")
            row["video_path"] = str(path)
            if self.video_loader is not None:
                row["video"] = self.video_loader(path)
        return row

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self._item(i) for i in range(*index.indices(len(self)))]
        return self._item(index)


def collate_qa(batch: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Keep each field as a list, including variable-length videos and text."""
    if not batch:
        return {}
    keys = batch[0].keys()
    if any(row.keys() != keys for row in batch):
        raise ValueError("All batch records must have identical fields")
    return {key: [row[key] for row in batch] for key in keys}


def read_rgb_video(path: str | Path) -> list[Any]:
    """Decode an ordinary video to a list of HWC uint8 RGB arrays (OpenCV).

    Frames retain their original resolution and order. This helper does not
    resize, sample, normalize, pad, or augment the video.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Video decoding requires: pip install opencv-python") from exc
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not frames:
            raise ValueError(f"No decodable frames in video: {path}")
        return frames
    finally:
        capture.release()
