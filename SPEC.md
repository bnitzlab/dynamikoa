# Dynamikoa

**Can a language model’s attention guide a reader through a scientific paper?** For BNITZ, a dynamic highlight means *this matters for the passage you selected*.

## Interaction

Select words, a sentence or a paragraph. Highlight the highest-scoring earlier paragraph in full. Update the highlight when the selection changes and remove it when cleared. The clearing gesture is still open.

## Scoring

Use arXiv HTML paragraphs and keep equations with their prose. Score every earlier paragraph using **384 attention features**, one per head of frozen Qwen3.8-27B.

### What changed from the previous spec

| | Previous | Current |
|---|---|---|
| Inputs per candidate | 386 | **384** |
| Top Five attention scores | All 384 heads | All 384 heads |
| Extra L40.H7 token coverage | Included | Removed |
| Explicit distance `log₂(1 + paragraphs back)` | Included | Removed |
| Correct at 30% coverage | 103/120 (85.8%) | **106/120 (88.3%)** |

L40.H7 still contributes one Top Five score like every other head. Token coverage remains a separate baseline. Distance is used to report performance on long-range references. Neither extra feature showed a clear benefit in the [comparison](Dynamikoa.md#what-changed-from-the-previous-spec).

### Current scorer

1. Compute the mean of the five strongest token pairs for each head and candidate, using all pairs if fewer than five exist.
2. Standardize each head’s score using its training mean and standard deviation. Fit L2 logistic regression with one coefficient per head and an intercept.
3. Pick the candidate with the highest sigmoid score. The [benchmark](Dynamikoa.md#precision-at-equal-coverage) also evaluates how often to show that pick.

### Two meanings of coverage

- **Token coverage** scores a candidate paragraph using attention from every selected token. It is a standalone baseline.
- **Highlight coverage** measures the share of selections that receive a highlight. Every method first picks a paragraph for each selection. At 30% coverage, each method shows its own 120 most confident picks out of 400. The other 280 receive no highlight. The benchmark uses this setting to compare methods. The reader has no fixed quota.

### Top Five baseline

For each earlier paragraph, take one head’s attention or a layer’s mean across heads. Average the [five strongest token pairs](Dynamikoa.md#how-top-five-scores-a-paragraph), or all pairs if fewer.

### Token coverage baseline

**1. Find each token’s strongest connection.** For each token $t$ in the reader’s selection $T$, take its highest Qwen L40.H7 attention weight to any token $p$ in candidate paragraph $P_i$. The row maxima in the [example matrix](Dynamikoa.md#how-top-five-scores-a-paragraph) are 0.12, 0.09 and 0.06.

$$
M(t,P_i) = \max_{p \in P_i} A_{t,p}
$$

**2. Normalize across paragraphs.** Divide each token’s peak in $P_i$ by that same token’s best peak across all earlier paragraphs. If those peaks are 0.12, 0.18 and 0.15, the normalized scores are 1, 0.5 and 0.4.

$$
C(t,P_i) = \frac{M(t,P_i)}{\max_j M(t,P_j)}
$$

**3. Average across selected tokens.** Every selected token contributes equally. In this example, the paragraph score is $(1 + 0.5 + 0.4)/3 \approx 0.633$.

$$
S_{\mathrm{coverage}}(T,P_i) = \frac{1}{|T|}\sum_{t \in T} C(t,P_i)
$$

## Masked cross-reference recovery

[Remove a sentence’s reference](Dynamikoa.md#masking-and-labels) to one earlier statement and recover its paragraph. The primary metric is exact-match precision among the 30% most confident selections. Each selection counts equally. Report recovery for targets 21 or more paragraphs back separately.

[March](results/report.html) · Select heads across eight models on 129 cases in 21 papers. This earlier benchmark also reported distance-weighted accuracy.

[April](results/fresh/report.html) · Freeze Qwen3.8 L40.H7 and Gemma 4 L36.H5. Compare scoring rules on 264 cases in 44 new papers. Measure precision among highlights shown and coverage across all selections.

[November](results/logistic/ablation.csv) · Fit the 384-head scorer on 2,000 references from 372 papers. Compare it with the previous scorer and the two L40.H7 baselines on 400 references from 82 separate papers.

## Open questions

- **How do we determine the confidence threshold?** When a reader selects one passage at a time, how should we decide whether to show a highlight?
- Do these results generalize from masked citations to passages that readers naturally select?
