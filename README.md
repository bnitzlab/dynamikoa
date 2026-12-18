# Dynamikoa

[Benchmark recap](Dynamikoa.md) · [Core concepts](Dynamikoa.md#core-concepts-for-reproducing-the-experiment) · [Previous 386-feature report](results/logistic/report.html) · [Original 386-feature protocol](results/logistic/protocol.md) · [Spec](SPEC.md)

**At 30% coverage, the 384-head scorer found 106 of 120 cited paragraphs (88.3%).** The previous scorer included L40.H7 token coverage and paragraph distance and found 103 (85.8%). [What changed](Dynamikoa.md#what-changed-from-the-previous-spec).

The original Qwen3.8-27B head found 46 (38.3%). Each method chose its own 120 most confident highlights from the same 400 cases.

| 2025 papers | What we compared | Result |
|---|---|---|
| [March](results/comparison.csv) | Eight models, BM25 text matching and the previous paragraph. Select heads on the other papers. | Of 129 cases, Qwen3.8 recovered 39, Gemma recovered 36, BM25 recovered 16 and the previous paragraph recovered 15. Qwen and Gemma agreed 59 times and were right 26 times (44.1%). |
| [April](results/fresh/report.html) | Frozen Qwen and Gemma heads, contrastive attention, token coverage, rank fusion, agreement and a [distance bonus](results/fresh/distance.csv). | The original heads recovered 68 and 69 of 264 respectively. They agreed 122 times and were right 40 times (32.8%). |
| [November](results/logistic/ablation.csv) | Compare the 384-head scorer with the previous 386-feature scorer and two Qwen baselines. | At full coverage the 384-head scorer recovered 242 of 400, versus 124 for the original head and 132 for token coverage. |

March and April became part of training. November was held out from fitting. We reused it to compare feature sets, so these results are exploratory. The previous report’s paper viewer uses the local `.arxiv` cache.

## Inspect the masking

Run `python3 scripts/inspect_references.py` with the local `.arxiv` cache, including the original HTML, `logistic/reader.js` and `logistic/download/*.xz`. Open [inspector.html](results/logistic/inspector.html) offline. The generated file contains paper text and stays local.

Shuffle through November cases or switch to **Forward links** for examples that cannot be scored. **Model input** shows the masked prefix through the selection. The audit checks both splits against the HTML paragraph order, link destinations, cached spans and selection hashes.

## Reproduce the November test

1. **Split by paper.** Use [2,000 training references](results/logistic/train.csv) from 372 March–July papers and [400 test references](results/logistic/test.csv) from 82 November papers. Keep paper IDs and masked sentence hashes disjoint.
2. **Mask references.** Extract outer arXiv HTML `.ltx_para` blocks and standalone abstract paragraphs in order. Keep equations as TeX and omit figures, data tables, notes and bibliography. Save the target of each single link to an earlier one-paragraph numbered statement. Remove all eligible links and adjacent citation wording together. Exclude fragments and remaining numbered references. Keep complete selections up to 96 visible tokens within 12,288 tokens using the Qwen3-0.6B-Base tokenizer.
3. **Extract attention.** Join paragraphs with a blank line. Run frozen Qwen3.8-27B with its own tokenizer and boundary token through the last selection. Use bfloat16 and recompute causal attention over the visible prefix in float32. The original HF jobs used A100 80 GB, PyTorch 2.8.0 and Transformers 5.9.0.
4. **Score each earlier paragraph.** For each head average its five strongest selected-token to paragraph-token attention values, or all if fewer. Layers 4, 8, …, 64 each have heads 0–23. The resulting 384 scores are the only inputs. L40.H7 Top Five and token coverage are separate baselines.
5. **Fit the scorer.** Label only the cited paragraph positive. Standardize each feature across the 93,534 training rows. Refit L2 logistic regression with an intercept using scikit-learn 1.7.2, LBFGS, tolerance 10⁻⁷ and at most 1,000 iterations. Keep C = 0.01 from the [previous model’s validation](results/logistic/protocol.md).
6. **Verify the comparison.** Pick the highest score per selection, preferring earlier paragraphs on ties. Rank [predictions](results/logistic/heads-predictions.csv) by relative gap, `(winner − runner-up) / winner`. The expected counts at 40, 120, 200 and 400 highlights are 37, 106, 158 and 242 correct.

**Skip the GPU pass.** With the local `.arxiv/logistic/download/` cache, run `python3 scripts/ablate_features.py` to fit the [384-head model](results/logistic/heads-weights.json) and save predictions. It reads only the first 384 feature columns of each cached array. Add `--compare` to reproduce the [four feature sets](results/logistic/ablation.csv). Only that comparison uses the extra coverage and distance columns.

## Open questions

- **How do we determine the confidence threshold?** When a reader selects one passage at a time, how should we decide whether to show a highlight?
- Do these results generalize from masked citations to passages that readers naturally select?
