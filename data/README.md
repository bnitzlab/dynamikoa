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
