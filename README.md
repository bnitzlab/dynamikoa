# Dynamikoa

[Benchmark recap](Dynamikoa.md) · [Core concepts](Dynamikoa.md#core-concepts-for-reproducing-the-experiment) · [Interactive comparison](results/logistic/report.html) · [Original protocol](results/logistic/protocol.md) · [Spec](SPEC.md)

**At 30% coverage, logistic regression found 103 of 120 cited paragraphs (85.8%).** The original Qwen3.8-27B head found 46 (38.3%). Each method chose its own 120 most confident highlights from the same 400 cases.

| 2025 papers | What we compared | Result |
|---|---|---|
| [March](results/comparison.csv) | Eight models, BM25 text matching and the previous paragraph. Select heads on the other papers. | Of 129 cases, Qwen3.8 recovered 39, Gemma recovered 36, BM25 recovered 16 and the previous paragraph recovered 15. Qwen and Gemma agreed 59 times and were right 26 times (44.1%). |
| [April](results/fresh/report.html) | Frozen Qwen and Gemma heads, contrastive attention, token coverage, rank fusion, agreement and a [distance bonus](results/fresh/distance.csv). | The original heads recovered 68 and 69 of 264 respectively. They agreed 122 times and were right 40 times (32.8%). |
| [November](results/logistic/summary.csv) | Two Qwen baselines and a learned scorer with two confidence rules. | At full coverage the learned scorer recovered 240 of 400, versus 124 for the original head and 132 for token coverage. |

March and April became part of training. November was the independent test. The report’s paper viewer uses the local `.arxiv` cache.

## Reproduce the November test

1. **Split by paper.** Use [2,000 training references](results/logistic/train.csv) from 372 March–July papers and [400 test references](results/logistic/test.csv) from 82 November papers. Keep paper IDs and masked sentence hashes disjoint.
2. **Mask references.** Extract outer arXiv HTML `.ltx_para` blocks and standalone abstract paragraphs in order. Keep equations as TeX and omit figures, data tables, notes and bibliography. Save the target of each single link to an earlier one-paragraph numbered statement. Remove all eligible links and adjacent citation wording together. Exclude fragments and remaining numbered references. Keep complete selections up to 96 visible tokens within 12,288 tokens using the Qwen3-0.6B-Base tokenizer.
3. **Extract attention.** Join paragraphs with a blank line. Run frozen Qwen3.8-27B with its own tokenizer and boundary token through the last selection. Use bfloat16 and recompute causal attention over the visible prefix in float32. The original HF jobs used A100 80 GB, PyTorch 2.8.0 and Transformers 5.9.0.
4. **Score each earlier paragraph.** For each head average its five strongest selected-token to paragraph-token attention values, or all if fewer. Layers 4, 8, …, 64 each have heads 0–23. L40.H7 alone is baseline one. For baseline two, average each selected token’s peak L40.H7 attention to this paragraph divided by its best peak across candidates.
5. **Fit the scorer.** Add log₂(1 + paragraphs back) to the 384 heads and token coverage. Label only the cited paragraph positive. Standardize inside training folds. Follow the [four-fold protocol](results/logistic/protocol.md) with scikit-learn 1.7.2, LBFGS, tolerance 10⁻⁷ and 1,000 iterations maximum. C = 0.01 won with 1,087/2,000. Refit on all 93,534 training rows.
6. **Verify the comparison.** Pick the highest score per selection, preferring earlier paragraphs on ties. Rank [predictions](results/logistic/predictions.csv) by each method’s confidence. Check [threshold counts](results/logistic/precision.csv) at 40, 120, 200 and 400 highlights. The [weights](results/logistic/weights.json) include the checkpoint revision, folds, column order, scaling and coefficients.

**Skip the GPU pass.** In the local `.arxiv/logistic/download/` cache, each XZ file maps papers to masked paragraphs and zero-based (source, start, exclusive end) spans in JSON. The matching NPZ array per paper stacks each span’s candidates in order, one row per earlier paragraph. Append distance to its 385 columns and start at step 5.

## Next question

Do these results generalize from masked citations to passages that readers naturally select?
