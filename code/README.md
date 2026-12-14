# SignQA: Evaluation and Dataloader

This release provides model-independent tools for the public
[SignQA-2026 annotations](https://huggingface.co/datasets/hulala/SignQA-2026):

- [Dataloader](dataloader/README.md): load QA annotations from Hugging Face or local JSONL, connect them to locally obtained videos, and batch records without a model dependency.
- [Evaluation](evaluation/README.md): score generated answers with ROUGE-L, BLEU-1–4, CIDEr-D, optional BLEURT, and the original task-specific metrics.

Model implementations, training scripts, checkpoints, internal experiments,
raw source annotations, and unreleased dataset revisions are not part of this
release. The benchmark description and results in the [project README](../README.md)
refer to the existing public release, not any later internal dataset revision.

## Data

Obtain the public QA annotations from Hugging Face:

```python
from datasets import load_dataset

csl_daily = load_dataset("hulala/SignQA-2026", "csl-daily-qa")
phoenix14t = load_dataset("hulala/SignQA-2026", "phoenix14t-qa")
```

The public records contain `video_id`, `split`, `dataset`, `module`,
`pattern_id`, `question`, `answer`, and `lang`. Hugging Face calls the development
split `validation`; the annotation field uses `dev`.

Source videos are not redistributed. Obtain PHOENIX-2014T and CSL-Daily from their
original providers and follow their access and license terms. The dataloader
accepts local paths and a user-supplied video reader; video decoding and transforms
can be configured independently of any model.

For example, from the repository's `code/` directory:

```bash
python -m dataloader --huggingface --dataset phoenix --split dev --output phoenix_dev_qa.jsonl
python -m evaluation --dataset phoenix --split dev --references phoenix_dev_qa.jsonl --predictions predictions.jsonl --output metrics.json
```

The first command requires `pip install datasets`. Each prediction is a JSONL
object with `video_id`, `pattern_id`, and `prediction`; supply one prediction
for every reference row. See the evaluation README for optional BLEURT and
task-specific scores.

## Setup and usage

Use Python 3.10 or later. The JSONL dataloader and its tests need only the Python
standard library. Install the metric dependencies for evaluation:

```bash
python -m pip install -r code/evaluation/requirements.txt
```

See the linked component READMEs for complete commands, prediction formats,
strict reference alignment, optional Hugging Face/PyTorch integration, metric
scales, and the optional BLEURT setup. Evaluation consumes predictions produced
by your own system; it does not perform model inference.

## License

The software and answer-matching templates under `code/` are licensed under
[MIT](LICENSE). This license does not relicense the datasets, source videos,
paper, or project figures. Optional third-party metric packages and checkpoints
retain their own licenses.
