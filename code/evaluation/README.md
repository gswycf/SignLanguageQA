# SignQA evaluation

This directory scores **saved answer strings**. It contains no SignQA model,
training, video encoding, or inference implementation, and no QA annotation
files. The metric formulas and answer-template matching follow the original
SignQA evaluation code. `answer_templates.json` contains only the legacy answer
matching templates, without question-generation prompts.

Python 3.10 or later is required. From the repository root:

```bash
python -m pip install -r code/evaluation/requirements.txt
python code/evaluation/evaluate.py --help
```

## Inputs and scoring

Use a trusted reference file exported from the public SignQA dataset. Reference
rows use the dataset's `video_id`, `pattern_id`, `answer`, and optional `lang`,
`split`, and `dataset` fields. Prediction rows use `video_id`, `pattern_id`, and
`prediction` (the alias `answer_pred` is also accepted):

```json
{"video_id":"example_video","pattern_id":1,"prediction":"Das erste Gloss ist BEISPIEL."}
```

This is a synthetic format example, not a released annotation.

```bash
python code/evaluation/evaluate.py --dataset phoenix --split test \
  --references path/to/public_test.jsonl \
  --predictions path/to/predictions.jsonl --output results/metrics.json
```

Use `--dataset csl` for CSL-Daily. If every reference and prediction contains a
nonempty `qa_id`, it is the join key. Otherwise the key is the exact pair
`(video_id, pattern_id)`. Rows can appear in any order. Duplicate keys, missing
or extra predictions, mixed splits, conflicting metadata, empty reference
answers, and non-string answers fail. An empty prediction `""` remains in the
evaluation set. No rows are silently dropped. References are recommended so
coverage and gold answers can be checked independently of the prediction file.

A combined JSONL file can instead contain `video_id`, `pattern_id`, `lang`,
`answer_gt`, and `answer_pred` per row. `reference`/`prediction` are accepted
aliases. Omit `--references` for this format; completeness can then only be
checked against the rows in that file.

The command writes full precision JSON, including input SHA-256 checksums,
sample count, tokenizer configuration, SacreBLEU version, and BLEURT settings.
Only one split should be scored per invocation. `--split` checks supplied split
metadata; it does not filter a file that contains several splits.

## Overall metrics

By default all answers, including their answer-template text, contribute to:

| JSON key | Definition | Scale |
| --- | --- | --- |
| `overall_rouge_l` | Mean per-answer token LCS F1 | 0–100 |
| `overall_bleu1` through `overall_bleu4` | Corpus BLEU, orders 1 through 4 | 0–100 |
| `overall_cider_d` | Single-reference CIDEr-D with corpus reference IDF, orders 1–4, sigma 6 | Native scale, approximately 0–10 |
| `overall_bleurt` | Mean BLEURT over raw full answers, only when configured | Raw checkpoint output |

For overall ROUGE-L, BLEU and CIDEr-D, German is tokenized by whitespace after
lowercasing and spacing `. , ! ? ; :`. Chinese is character spaced first;
ordinary spaces and newlines are removed, and `，`/`？` become `,`/`?`. BLEURT
receives the original strings. BLEU uses SacreBLEU 2.5.1 `raw_corpus_bleu`
(no additional tokenizer, floor smoothing 0.1, effective order). The pinned
dependency avoids the old code's silent add-one fallback when SacreBLEU is
missing. CIDEr-D derives IDF from the complete reference set, so evaluate the
full split for comparable results. A one-item reference corpus has zero IDF
and therefore CIDEr-D of zero, even for a perfect answer.

BLEURT is optional and its weights are not distributed here. Install a compatible
backend separately and supply the checkpoint used for the reported experiment:

```bash
# Official google-research BLEURT package and a TensorFlow checkpoint
python code/evaluation/evaluate.py --dataset phoenix \
  --references path/to/public_test.jsonl --predictions path/to/predictions.jsonl \
  --bleurt-backend tensorflow --bleurt-checkpoint path/to/BLEURT-20 \
  --output results/metrics.json

# Alternatively, bleurt-pytorch and a checkpoint in its expected format
python code/evaluation/evaluate.py --dataset csl \
  --references path/to/public_test.jsonl --predictions path/to/predictions.jsonl \
  --bleurt-backend pytorch --bleurt-checkpoint path/to/compatible_checkpoint \
  --output results/metrics.json
```

Backend selection is explicit; the evaluator does not try to load a TensorFlow
checkpoint with a PyTorch loader. BLEURT runs in a child process. If a requested
backend fails, evaluation exits with an error rather than substituting another
metric. BLEURT checkpoint and backend differences can change scores.

## Legacy category metrics

Pass `--category-metrics` to additionally reproduce the legacy pattern-based
scores. Only pattern IDs 1–30 are valid for this protocol. Overall generation
metrics can score other positive pattern IDs without assigning them to these
legacy categories.

| Pattern IDs | Component | Score |
| --- | --- | --- |
| 1–27 | `structured` | F1 over extracted template variables, with normalized-answer fallback |
| 28 | `nmm` | Accuracy of parsed yes/no labels |
| 29 | `slt` | BLEURT over translation payload after answer-template removal |
| 30 | `cslr` | `max(0, 100 - corpus WER)` over gloss payload tokens |

```bash
python code/evaluation/evaluate.py --dataset phoenix \
  --references path/to/public_test.jsonl --predictions path/to/predictions.jsonl \
  --category-metrics --bleurt-backend tensorflow \
  --bleurt-checkpoint path/to/BLEURT-20 --output results/metrics.json
```

`signqa_score` retains the original equal-weight average of components present
in the input. The NMM weight is zero for PHOENIX and one for CSL-Daily. The
structured, NMM and CSLR components use a 0–100 scale, while SLT BLEURT remains
on its **raw scale**. This mixed-scale composite is preserved for compatibility;
it must not be interpreted as a percentage. Supplying pattern 29 without a
working BLEURT checkpoint fails. No BLEU or F1 replacement is reported as the
BLEURT-based composite.

The additional `rouge`, `em`, `f1`, variable/entity and SLT BLEU fields retain
their legacy definitions. In particular, `rouge` is the legacy raw-whitespace
full-answer score; use `overall_rouge_l` for the overall Chinese character-level
score. Category counts show how many rows contributed. NMM references that the
legacy yes/no parser cannot recognize are excluded from that component's count.

Run the small synthetic verification suite from the repository root:

```bash
python -m unittest discover -s code/evaluation -p "test_*.py"
```
