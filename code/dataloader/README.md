# Public SignQA dataloader

This reader targets the existing [SignQA-2026 release](https://huggingface.co/datasets/hulala/SignQA-2026).
It includes no annotations, source videos, data-generation prompts, training code,
or model preprocessing. Python 3.10 or newer is required. Local annotation reading
uses only the Python standard library.

The eight public fields are `video_id`, `split`, `dataset`, `module`, `pattern_id`,
`question`, `answer`, and `lang`. The reader validates their types and returns
those fields only. Text and integer pattern IDs are preserved. Source identifiers
are `csl` / `phoenix`, modules are `M1` through `M5`, and languages are `zh` / `de`.

In the public annotation files, pattern 29 is marked `M4` (translation), and
pattern 30 is marked `M5` (gloss recognition). The evaluator uses `pattern_id`
for task-specific scoring; the loader preserves the published module labels.

The Hugging Face configurations are `csl-daily-qa` and `phoenix14t-qa`.
The Hub calls its development split `validation`; the records themselves use
`dev`. Both input names are accepted and the reader returns `dev`.

Run examples from the repository's `code/` directory.

## Local JSONL

```python
from dataloader import SignQADataset, load_qa_jsonl

rows = load_qa_jsonl("phoenix_dev_qa.jsonl", split="dev", dataset="phoenix")
dataset = SignQADataset(rows)
print(dataset[0]["question"], dataset[0]["answer"])

# Multiple files can be supplied as a list; their order is retained.
dataset = SignQADataset.from_jsonl(["csl_train_qa.jsonl", "csl_dev_qa.jsonl"], split="train")
```

Blank lines are ignored. Invalid JSON or missing fields raise an error with the
file and line number. Unknown fields are excluded from returned records.

## Existing Hugging Face release

Install the optional dependency with `pip install datasets`.

```python
from dataloader import SignQADataset

dataset = SignQADataset.from_huggingface("phoenix", "dev")
print(len(dataset))
```

Pass `revision="<Hub commit hash>"` to `from_huggingface` or
`load_huggingface` when fixing the data version for an experiment.

The CLI can inspect local files or export a Hub split to JSONL for the evaluator:

```bash
python -m dataloader --jsonl phoenix_dev_qa.jsonl --split dev
python -m dataloader --huggingface --dataset phoenix --split dev --output phoenix_dev_qa.jsonl
```

The output JSONL uses the same public eight-field schema, including `answer` for
reference answers. The CLI prints counts by dataset, split, module, and video.

## PyTorch and local videos

Install PyTorch separately if needed. The dataset follows the map-style
`__len__` / `__getitem__` protocol and works with PyTorch without importing it.
`collate_qa` keeps each field as a list, so variable-length videos are not padded.

```python
from torch.utils.data import DataLoader
from dataloader import SignQADataset, collate_qa

dataset = SignQADataset.from_jsonl("csl_dev_qa.jsonl", split="dev")
loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_qa)
batch = next(iter(loader))
print(batch["video_id"], batch["question"])
```

Obtain source videos from their original datasets under their access terms.
`video_root` and `video_template` explicitly describe your local storage layout;
no layout is inferred from video identifiers. For videos stored as
`videos/dev/<video_id>.mp4`:

```python
from dataloader import SignQADataset, read_rgb_video

dataset = SignQADataset.from_jsonl(
    "csl_dev_qa.jsonl",
    split="dev",
    video_root="videos",
    video_template="{split}/{video_id}.mp4",
    video_loader=read_rgb_video,
)
sample = dataset[0]
print(sample["video_path"], len(sample["video"]))
```

`read_rgb_video` requires `pip install opencv-python` and returns all decoded
frames as a list of RGB arrays in their original order and resolution. Omit
`video_loader` to receive only the verified local `video_path`. For an existing
frame directory, LMDB/HDF5 store, or custom decoding, supply your own
`video_loader(path)` callback. Use a module-level function for callbacks with
PyTorch worker processes. Path templates accept any public field, such as
`{dataset}/{split}/{video_id}`; resolved paths must stay inside `video_root`.

No resizing, sampling, augmentation, normalization, feature extraction, or
tokenization is applied. Those choices belong to the consuming system.

## Verification

```bash
python -m unittest discover -s dataloader/tests -v
```

Tests use synthetic records and require no dataset download, PyTorch, or OpenCV.
