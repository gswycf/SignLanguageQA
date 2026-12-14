"""Checks for the public annotation contract, without private datasets."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dataloader import SignQADataset, collate_qa, load_huggingface, load_qa_jsonl, read_rgb_video, write_qa_jsonl


def record(**updates):
    row = {
        "video_id": "synthetic-video",
        "split": "dev",
        "dataset": "csl",
        "module": "M1",
        "pattern_id": 3,
        "question": "示例问题？",
        "answer": "示例答案。",
        "lang": "zh",
    }
    row.update(updates)
    return row


class DatasetTests(unittest.TestCase):
    def test_jsonl_filter_alias_export_and_text_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.jsonl"
            rows = [record(split="train"), record(extra="ignored"), record(dataset="phoenix", lang="de")]
            path.write_text("\n" + "\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
            selected = load_qa_jsonl(path, split="validation", dataset="csl-daily-qa")
            self.assertEqual(selected, [record()])
            exported = Path(directory) / "export.jsonl"
            write_qa_jsonl(selected, exported)
            self.assertEqual(load_qa_jsonl(exported), selected)
            self.assertIn("示例答案。", exported.read_text(encoding="utf-8"))

    def test_errors_identify_file_and_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.jsonl"
            path.write_text("\n{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"invalid.jsonl:2: missing required fields"):
                load_qa_jsonl(path)
            path.write_text("[1]\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected a JSON object"):
                load_qa_jsonl(path)
        with self.assertRaisesRegex(ValueError, "pattern_id must be an integer"):
            SignQADataset([record(pattern_id=True)])

    def test_sequence_isolation_slices_and_collation(self):
        source = record()
        dataset = SignQADataset([source, record(video_id="another-video")])
        source["answer"] = "mutated"
        item = dataset[0]
        item["answer"] = "also mutated"
        self.assertEqual(dataset[0]["answer"], "示例答案。")
        self.assertEqual(len(dataset[:1]), 1)
        self.assertEqual(collate_qa(dataset[:])["video_id"], ["synthetic-video", "another-video"])
        with self.assertRaisesRegex(ValueError, "identical fields"):
            collate_qa([dataset[0], {"video_id": "incomplete"}])

    def test_video_callback_and_root_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dev" / "synthetic-video.mp4"
            path.parent.mkdir()
            path.write_bytes(b"synthetic-content")
            dataset = SignQADataset([record()], video_root=directory, video_loader=lambda p: p.read_bytes())
            self.assertEqual(dataset[0]["video"], b"synthetic-content")
            self.assertEqual(dataset[0]["video_path"], str(path.resolve()))
            escaping = SignQADataset([record(video_id="../../outside")], video_root=directory)
            with self.assertRaisesRegex(ValueError, "escapes video_root"):
                escaping[0]
            missing = SignQADataset([record(video_id="missing")], video_root=directory)
            with self.assertRaises(FileNotFoundError):
                missing[0]

    def test_hub_split_mapping_and_config_validation(self):
        calls = []

        def fake_load(*args, **kwargs):
            calls.append((args, kwargs))
            return [record()]

        with patch.dict(sys.modules, {"datasets": SimpleNamespace(load_dataset=fake_load)}):
            self.assertEqual(load_huggingface("csl", "dev", revision="fixed-commit"), [record()])
        args, kwargs = calls[0]
        self.assertEqual(args, ("hulala/SignQA-2026", "csl-daily-qa"))
        self.assertEqual(kwargs, {"split": "validation", "revision": "fixed-commit"})
        with patch.dict(sys.modules, {"datasets": SimpleNamespace(load_dataset=fake_load)}):
            with self.assertRaisesRegex(ValueError, "different from the requested"):
                load_huggingface("phoenix", "dev")

    def test_video_decoder_releases_capture_on_error(self):
        released = []

        class EmptyCapture:
            def isOpened(self):
                return True

            def read(self):
                return False, None

            def release(self):
                released.append(True)

        with patch.dict(sys.modules, {"cv2": SimpleNamespace(VideoCapture=lambda path: EmptyCapture())}):
            with self.assertRaisesRegex(ValueError, "No decodable frames"):
                read_rgb_video("synthetic.mp4")
        self.assertEqual(released, [True])


if __name__ == "__main__":
    unittest.main()
