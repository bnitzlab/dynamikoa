# Citation recovery results

**Ministral 3 14B recovered 1,431 of 2,000 masked citations (71.55%)** with a logistic regression combining Top Five and Token Coverage. Combining both scores gave the highest accuracy for every model.

The [test set](../data/README.md) contains 2,000 references from 862 papers held out from training. Given a sentence with one citation removed, each method picks one earlier paragraph. A prediction is correct when it matches the paragraph the author cited. This measures citation recovery. Whether the same paragraph would help a reader is a separate question.

## Baselines

**Claude Haiku 5.5 recovered 775 of 2,000 citations (38.75%)**, the best baseline result. Ministral 3 14B’s mixed regression recovered 656 more citations, a gap of 32.80 percentage points.

| Baseline | Correct | Accuracy |
|---|---:|---:|
| Uniform random | 51 | 2.55% |
| Previous paragraph | 134 | 6.70% |
| Random numbered statement | 359 | 17.95% |
| Nearest numbered statement | 498 | 24.90% |
| BM25 | 480 | 24.00% |
| Claude Haiku 5.5 | **775** | **38.75%** |

The numbered baselines consider only earlier statements that occupy a single paragraph. BM25 ranks all earlier paragraphs against the masked sentence.

The [LLM prompt](../SPEC.md#llm-baseline) asked which paragraph would help a reader understand the selection. Haiku received no examples or hints about the removed citation. With thinking disabled and a JSON schema restricting the answer to earlier paragraph IDs, all 2,000 responses were valid. Since the model and training setup both differ, the comparison with Ministral cannot isolate the effect of using attention.

## Accuracy by model and method

The first two columns of scores use one attention head each. The three logistic regressions (LR) use all full-attention heads, with coefficients and normalization statistics fitted on the 6,000 training references. Bold marks the best result in each column.

| Model | Top Five | Token Coverage | LR Top Five | LR Coverage | LR Mixed |
|---|---:|---:|---:|---:|---:|
| Qwen3.5 0.8B | 30.50% | 27.80% | 35.40% | 40.10% | 40.95% |
| Qwen3.5 4B | 33.40% | 31.70% | 47.75% | 53.55% | 56.15% |
| Qwen3.8 27B | 35.20% | 36.45% | 60.95% | 64.20% | 67.10% |
| Gemma 4 E2B | 30.60% | 29.90% | 34.30% | 40.45% | 42.50% |
| Gemma 4 12B | 34.30% | 32.45% | 45.35% | 50.50% | 52.40% |
| Gemma 4 31B | **39.55%** | **38.20%** | 59.05% | 61.60% | 63.35% |
| Ministral 3 3B | 37.95% | 35.55% | 60.80% | 62.65% | 65.50% |
| Ministral 3 8B | 37.55% | 35.00% | 65.40% | 67.25% | 69.70% |
| Ministral 3 14B | 37.85% | 37.15% | **67.15%** | **69.15%** | **71.55%** |

**Head selection matters.** Following the [specification](../SPEC.md#23-data-split), we tested every head and reported the best one separately for each score on these same 2,000 examples. This makes the single-head estimates optimistic. Gemma 4 31B led both columns with layer 36, head 5.

## Accuracy by citation distance

Distance is the source paragraph number minus the cited paragraph number. The first row shows the LLM baseline. The remaining rows show mixed regression accuracy for each attention model.

| Model | 1 (134 cases) | 2–5 (623) | 6–20 (807) | 21+ (436) |
|---|---:|---:|---:|---:|
| Claude Haiku 5.5 (baseline) | 33.58% | 45.43% | 37.67% | 32.80% |
| Qwen3.5 0.8B | 52.24% | 49.76% | 37.55% | 31.19% |
| Qwen3.5 4B | 64.93% | 64.04% | 53.53% | 47.02% |
| Qwen3.8 27B | **76.12%** | 74.48% | 66.05% | 55.73% |
| Gemma 4 E2B | 55.22% | 50.56% | 38.66% | 34.17% |
| Gemma 4 12B | 67.16% | 59.07% | 49.94% | 42.89% |
| Gemma 4 31B | 65.67% | 69.98% | 61.96% | 55.73% |
| Ministral 3 3B | 74.63% | 76.40% | 63.57% | 50.69% |
| Ministral 3 8B | 73.13% | 78.81% | **69.02%** | 56.88% |
| Ministral 3 14B | 75.37% | **80.42%** | **69.02%** | **62.39%** |

Ministral 3 14B and 8B each recovered 557 of 807 citations at distances of 6–20 paragraphs. At 21 or more paragraphs, 14B recovered 272 and 8B recovered 248. That difference accounts for 24 of the 37 additional correct answers from 14B overall.

## Files

- [Baseline accuracy](baseline_accuracy.csv) and [baseline predictions](baseline_predictions.jsonl) cover the five non-LLM baselines. Each `predictions[method]` is a paragraph ID. Match rows across files by `arxiv_id` and `example`.
- [LLM accuracy](llm_structured_accuracy.csv) gives overall and per-distance scores. [LLM predictions](llm_structured_predictions.jsonl) include the JSON reply, parsed paragraph ID, target, model, provider, finish reason, token counts and cost in USD for each reference.
- [Overall accuracy](accuracy.csv) lists the correct count, denominator and percentage for all 45 combinations. For single heads, layers start at 1 and heads at 0.
- [Accuracy by distance](accuracy_by_distance.csv) uses the same selected heads across all four groups.
- [Predictions](predictions.jsonl) contains one line per test reference. Use `arxiv_id` and `example` to locate the original record. Each `predictions[model][method]` value is a zero-based paragraph ID to compare with `target`.

## Reproduce

Run from the repository root with Python 3.11+ and the [test JSONL](../data/test.jsonl) checked out via Git LFS.

The [baseline script](../scripts/evaluate_baselines.py) uses the Python standard library. The random methods share seed 42 and each draw once per reference. BM25 uses words, TeX commands and math operators with `k1=1.5` and `b=0.75`. It computes document frequencies over the earlier paragraphs for each reference. Ties go to the earliest paragraph.

```sh
python3 scripts/evaluate_baselines.py
```

The [LLM script](../scripts/evaluate_llm.py) validates and scores the saved replies offline by default.

```sh
python3 scripts/evaluate_llm.py
```

For a fresh paid run, set `OPENROUTER_API_KEY` and run `python3 scripts/evaluate_llm.py --run`. This checks one example per category from [train.jsonl](../data/train.jsonl), then sends all 2,000 test prompts and replaces the LLM results. The recorded test requests cost $2.50 in total. A new run may produce different answers.

For the attention methods, install NumPy and the Hugging Face CLI. Sign in with `hf auth login` for access to the private score files. The [evaluation script](../scripts/evaluate.py) uses the saved [weights](weights/) on CPU. Ties go to the earliest paragraph or the first head in stored order.

```sh
snapshot=$(hf download --quiet demivoleegaston/dynamikoa-attention-4ff0fee --repo-type dataset \
  --revision 88dab38383bc4c20b54d55943defc8a8129c00c8 --include 'scores/*/test/*.npz')
python3 scripts/evaluate.py "$snapshot/scores"
```
