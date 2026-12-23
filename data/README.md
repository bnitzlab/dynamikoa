# Dynamikoa data

Each line in [train.jsonl](train.jsonl) or [test.jsonl](test.jsonl) is one UTF-8 JSON object containing a paper and up to 10 masked references. A paper belongs to exactly one split. Count the entries in `examples` to get the number of references.

The [dataset](../SPEC.md#23-data-split) contains 6,000 training and 2,000 test references across 3,428 papers. Each of `math.CO`, `math.PR`, `math.AP`, `cs.DS` and `cs.LG` contributes 1,200 training and 400 test references.

Both files use Git LFS. If a checkout contains only pointer files, run `git lfs pull` from the repository root.

## Record format

A small illustrative record, expanded for readability.

```json
{
  "arxiv_id": "YYMM.NNNNNv1",
  "category": "math.CO",
  "paragraphs": [
    {
      "id": 0,
      "text": "Every finite graph of minimum degree two contains a cycle.",
      "is_numbered_statement": true
    },
    {
      "id": 1,
      "text": "Fix such a graph. By Lemma 1, it has a cycle.",
      "is_numbered_statement": false
    }
  ],
  "examples": [
    {
      "source": 1,
      "target": 0,
      "original": "By Lemma 1, it has a cycle.",
      "masked": "It has a cycle.",
      "sentence_span": [18, 45]
    }
  ]
}
```

- `arxiv_id` identifies the version at `https://arxiv.org/html/{arxiv_id}`. `category` is the primary arXiv subject.
- `paragraphs` contains the unmasked text in reading order, with math in TeX. Standalone paper titles, section headings and theorem labels are outside the paragraph text. Each `id` is its zero-based array index. `is_numbered_statement` marks numbered statements occupying exactly one paragraph.
- `source` indexes the paragraph containing the selected sentence. `target` indexes the earlier paragraph linked by the author. Every paragraph before `source` is a candidate.
- `sentence_span` gives the start (inclusive) and end (exclusive) of `original` in the source paragraph, measured in Unicode code points. `masked` is the sentence after removing the citation and adjusting capitalization and spacing.

## Reconstructing one input

Mask only the chosen example. Leave every other reference intact and stop at the end of the selection.

```python
paragraphs = record["paragraphs"]
example = record["examples"][0]
source = example["source"]
start, end = example["sentence_span"]
text = paragraphs[source]["text"]
assert text[start:end] == example["original"]
prefix = [p["text"] for p in paragraphs[:source]]
model_input = "\n\n".join(prefix + [text[:start] + example["masked"]])
```

Each input fits within 12,288 tokens and each masked selection within 96 tokens for all nine models in the specification.

## Sampling

Papers were assigned to splits by arXiv ID and primary category using seed 42. The initial batch used November 2025 listings and prioritized theory-related titles in `cs.LG`. Later batches shuffled monthly listings without title filters.

## Extracted attention scores

For each masked reference, we run each frozen model once. Each full-attention head scores every candidate paragraph. The [extractor](../scripts/extract.py) uses bfloat16 for the model and recomputes the selected tokens' causal attention in float32. It saves two [scores](../SPEC.md#12-attention-based-methods) per head and paragraph.

- **Top Five** averages the five strongest attention weights from the selected tokens to the paragraph, or all weights if there are fewer than five.
- **Token Coverage** takes each selected token's strongest attention to the paragraph, divides it by that token's strongest attention to any earlier paragraph, then averages across selected tokens.

These scores support both single-head methods and all three logistic regressions. The raw token-to-token weights are discarded. Standardization and fitting happen later, using only training data.

### Files and indexing

The [Hugging Face dataset](https://huggingface.co/datasets/demivoleegaston/dynamikoa-attention-4ff0fee/tree/main/scores) stores `scores/<model>/<split>/<start>.npz`. Each file holds 100 references in JSONL order, counting examples within each paper. For example, `train/0100.npz` holds training references 100–199. A complete run has 60 train and 20 test files per model, or 720 files in total.

Each file contains two float32 matrices, `top5` and `coverage`. Rows are candidate paragraphs grouped by reference. Columns are heads, identified by `layer` (one-based) and `head` (zero-based). For reference `i`, slice both matrices from `offsets[i]` up to `offsets[i + 1]`. Row `r` within that slice corresponds to paragraph `r` in the paper.

The example below requires access to the private dataset. Sign in with `hf auth login` before downloading.

```python
import numpy as np
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    "demivoleegaston/dynamikoa-attention-4ff0fee",
    "scores/Qwen3.8-27B/train/0000.npz",
    repo_type="dataset",
)
with np.load(path, allow_pickle=False) as batch:
    i = 0
    start, stop = batch["offsets"][i:i + 2]
    top5 = batch["top5"][start:stop]
    coverage = batch["coverage"][start:stop]
    target = batch["target"][i]
    print(batch["arxiv_id"][i], batch["example"][i], target)
    print(top5.shape)  # (number of earlier paragraphs, 384 full-attention heads)
```

- `arxiv_id` and `example` locate the paper and zero-based entry in its `examples` array. `source` and `target` use the paragraph IDs from that record.
- `selection_span[i]` and `paragraph_spans[start + i:stop + i + 1]` give character spans in the reconstructed masked input. The paragraph spans include the source paragraph, ending at the selection. `tokens` and `selection_tokens` give the input and selection lengths.
- `model`, `revision`, `split`, `start` and `input_sha256` identify the checkpoint, first reference in the file and uncompressed input split.

## Learned weights

[`scripts/train.py`](../scripts/train.py) saves the three logistic regressions for each model in [`results/weights/<model>.npz`](../results/weights/). Each fit uses all 286,936 training pairs, with the cited paragraph labeled 1 and every other candidate labeled 0. The penalty is L2 with `C=0.01`.

Each file stores `top5`, `coverage` and `mixed` coefficient vectors and their corresponding `*_intercept` scalars. Each row in `heads` gives a layer and head number. The `mixed` vector and the training `mean` and `scale` arrays list all Top Five columns first, then all Token Coverage columns, in the same head order. Standardize each feature with `(x - mean) / scale` before applying its coefficient.

To reproduce from the repository root with NumPy and scikit-learn 1.7.2 installed, run

```sh
snapshot=$(hf download --quiet demivoleegaston/dynamikoa-attention-4ff0fee --repo-type dataset \
  --revision 88dab38383bc4c20b54d55943defc8a8129c00c8 --include 'scores/*/train/*.npz')
python3 scripts/train.py "$snapshot"/scores/*
```
