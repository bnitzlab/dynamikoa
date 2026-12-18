# Dynamikoa’s masked reference benchmark

**Logistic regression recovered 103/120 citations (85.8%) at 30% coverage.** Top five found 46 (38.3%). Resampling whole papers put the 95% interval for the 47.5-point gain at 38.3 to 58.0.

## Precision at equal coverage

Coverage is the share of 400 selections that receive a highlight. Precision is the share of highlights that match the cited paragraph. Each method ranks November’s cases independently.

| Scoring rule | 10% | 30% | 50% | 100% |
|---|---:|---:|---:|---:|
| Top five (L40.H7) | 35.0% | 38.3% | 33.5% | 31.0% |
| Token coverage (L40.H7) | 30.0% | 35.0% | 35.0% | 33.0% |
| **Logistic regression, gap** | **92.5%** | **85.8%** | **79.0%** | **60.0%** |
| Logistic regression, score | 80.0% | 78.3% | 74.0% | 60.0% |

For targets 21+ paragraphs back, regression found 35/87 and top five found 19/87. [Cases](results/logistic/report.html).

**Earlier tests.** When Qwen and Gemma agreed, they got 26/59 right in [March](results/model-picks.csv) (44.1%) and 40/122 in [April](results/fresh/precision.csv) (32.8%). Both sets later went into training.

## Core concepts for reproducing the experiment

1. **Masking and labels.** Hide a citation in arXiv HTML. Every earlier paragraph is a candidate. Only the linked paragraph gets label 1.
2. **Tokenization.** Use character offsets to map tokens to the selection and candidates.
3. **Causal attention.** Each head in frozen Qwen3.8-27B assigns weights from a selected token to tokens it can see, up to and including itself.
4. **Two baselines.** Use layer 40, head 7. Top five averages the five strongest attention values per candidate. Token coverage averages each selected token’s peak for that candidate divided by its best peak across candidates.
5. **Features and distance.** Each candidate has 386 inputs. Use 384 head scores, token coverage and log₂(1 + paragraphs back).
6. **Logistic regression.** Standardize features on training data. Learn weights with an L2 penalty to limit their size. A sigmoid maps the weighted sum plus an intercept to a score.
7. **Validation and leakage.** Keep papers separate across folds. Four-fold validation chose C = 0.01. Fit on 2,000 references from 372 papers. Test on 400 from 82 separate papers.
8. **Ranking and confidence.** Pick the highest score. Rank selections by (winner − runner-up) / winner. The score variant ranks the same picks by the winning sigmoid score alone.

**Case 28.** Paragraph 12 cites Theorem 1.1 in paragraph 8. Of candidates 0–11, both baselines chose 0. Regression chose 8, four paragraphs back.

[Reproduction guide](README.md) · [Training cases](results/logistic/train.csv) · [Test cases](results/logistic/test.csv) · [Fitted weights](results/logistic/weights.json) · [Predictions](results/logistic/predictions.csv)

## Next question

Do these results generalize from masked citations to passages that readers naturally select?
