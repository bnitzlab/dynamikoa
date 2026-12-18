# Fixed-head test

Freeze Qwen3.8-27B L40.H7 and Gemma 4 31B L36.H5 at their March checkpoint revisions. Select the first 20 distinct April 2025 arXiv HTML links per category in order [math.CO](https://arxiv.org/list/math.CO/2025-04), [math.MG](https://arxiv.org/list/math.MG/2025-04), [math.PR](https://arxiv.org/list/math.PR/2025-04). Keep the original mask, Qwen3 eligibility limits, all earlier paragraphs and exact-match target. No tuning on April labels.

- **Top five** averages the five strongest attention pairs per candidate, or all if fewer.
- **Contrastive** divides that score by the candidate’s mean score from the preceding two masked sentences plus 0.000001. A sentence must follow the entire candidate. If neither can see it, use the mean of all available background scores, falling back to the current mean if none exist. Cap background sentences at the last 256 visible tokens.
- **Token coverage** takes each selected token’s peak attention to each paragraph, divides by that token’s best peak across candidates, then averages over selected tokens.
- **Rank fusion** sums 1/(1 + rank) across the two models for each rule. Ranks start at 1. Earlier paragraphs win ties.
- **Agreement** shows a highlight only when both models choose the same paragraph. Measure this separately for each rule.

Rank confidence by the winning score’s relative lead over the runner-up, using the weaker lead for agreement. A sole candidate has confidence 1. Precision is exact matches divided by highlights shown. Coverage is highlights divided by all eligible cases. Compare at 10%, 30% (primary), 50% and 100% coverage, rounding counts to nearest and averaging across ties at the cutoff. Report the full agreement point and precision at each distinct threshold. These rankings describe this sample. They do not calibrate deployment thresholds.
