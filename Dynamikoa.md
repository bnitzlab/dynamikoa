# Dynamikoa’s masked reference benchmark

**The 384-head scorer recovered 106/120 citations (88.3%) at 30% coverage.** The previous scorer recovered 103/120 (85.8%). The single-head Top Five baseline recovered 46/120 (38.3%).

## What changed from the previous spec

We dropped two regression inputs, L40.H7 token coverage and `log₂(1 + paragraphs back)`. Each candidate now has **384 features instead of 386**. Every head, including L40.H7, contributes exactly one Top Five score. Token coverage remains a standalone baseline. We still use distance to evaluate long-range recovery.

| Regression inputs | 30% coverage | Full coverage | 21+ paragraphs back, full coverage |
|---|---:|---:|---:|
| **384 heads only (current)** | **106/120** | **242/400** | **35/87** |
| Heads + token coverage | 103/120 | 238/400 | 37/87 |
| Heads + distance | 106/120 | 243/400 | 34/87 |
| Heads + both (previous) | 103/120 | 240/400 | 35/87 |

We chose the simpler model because neither extra input clearly improved precision at 30% coverage. The observed gain over the previous model was 2.5 percentage points. The 95% interval from 10,000 paired resamples of whole papers ranged from −1.7 to +6.7 points. The [four variants](results/logistic/ablation.csv) used the same training data, regularization and November cases. We selected the feature set after seeing those results, so confirming a gain requires fresh papers.

## Precision at equal coverage

**Token coverage** is one way to score a paragraph. **Highlight coverage** is the share of selections for which we show the winning paragraph. The percentages in the column headings below refer to highlight coverage.

Each method first picks one paragraph for each of the 400 selections. It then ranks those picks by confidence. Top Five, token coverage and logistic gap use the relative lead over the runner-up. Logistic score uses the winner’s sigmoid score. Changing highlight coverage changes which picks we show. It leaves each winning paragraph unchanged.

At 30% coverage, each method shows its own top 120 picks. The sets can differ. Logistic gap gets 106 right and 14 wrong, leaving 280 selections without a highlight. Its **precision** is 106/120 = 88.3%. The 30% cutoff describes this benchmark sample. A live reader would need a confidence threshold validated on separate data.

| Scoring rule | 10% | 30% | 50% | 100% |
|---|---:|---:|---:|---:|
| Top five (L40.H7) | 35.0% | 38.3% | 33.5% | 31.0% |
| Token coverage (L40.H7) | 30.0% | 35.0% | 35.0% | 33.0% |
| **Logistic regression, gap** | **92.5%** | **88.3%** | **79.0%** | **60.5%** |
| Logistic regression, score | 80.0% | 77.5% | 68.5% | 60.5% |

For targets 21+ paragraphs back, regression found 35/87 and top five found 19/87. [Current predictions](results/logistic/heads-predictions.csv) · [Previous 386-feature report](results/logistic/report.html).

**Earlier tests.** When Qwen and Gemma agreed, they got 26/59 right in [March](results/model-picks.csv) (44.1%) and 40/122 in [April](results/fresh/precision.csv) (32.8%). Both sets later went into training.

## Logistic regression — gap vs. score

Both rules use the same fitted model and pick the same paragraph for every selection. They differ only in which highlights they show first.

- **Score** ranks selections by the winning paragraph’s sigmoid score.
- **Gap** ranks them by the winner’s relative lead, `(winner − runner-up) / winner`.

| [Test case](results/logistic/heads-predictions.csv) | Winner | Runner-up | Gap | Shown at 30% coverage | Correct? |
|---|---:|---:|---:|---|---|
| 38 | 0.9939 | 0.9934 | 0.05% | Score only | No |
| 94 | 0.7201 | 0.0209 | 97.1% | Gap only | Yes |

Score favors case 38 despite a near tie. Gap favors case 94 because one paragraph clearly leads. At 30% coverage, **gap recovered 106 of 120 citations versus 93 for score**. At 100%, both show every pick and recover 242 of 400.

## Proposed baselines without attention

These comparisons are pending on the 400 November cases. The [March benchmark](results/comparison.csv) already tested the previous paragraph and BM25 on a different set of papers.

| Baseline | How it picks a paragraph | What it tests |
|---|---|---|
| Uniform random | Draw uniformly from all earlier paragraphs. | Chance performance |
| Previous paragraph | Always pick the paragraph immediately before the selection. | Proximity alone |
| Random numbered statement | Draw uniformly from earlier single-paragraph numbered statements. | How much the benchmark’s target restriction helps |
| Nearest numbered statement | Pick the most recent such statement, regardless of the selected words. | Document structure plus proximity |
| BM25 | Rank all earlier paragraphs by how well their words and symbols match the masked selection. | Lexical overlap |

Compare all five at full coverage. For BM25, also compare precision at 30% coverage using the same relative gap rule. Report the numbered-statement baselines separately because they use HTML structure unavailable to the original scorer.

## Core concepts for reproducing the experiment

1. **[Masking and labels](#masking-and-labels).** Save the citation’s destination before deleting the reference. Only the linked paragraph gets label 1.
2. **Tokenization.** Use character offsets to map tokens to the selection and candidates.
3. **Causal attention.** Each full attention head in frozen Qwen3.8-27B assigns [weights](#token-attention-weights) from a selected token to tokens it can see, up to and including itself.
4. **Two baselines.** Use layer 40, head 7. [Top Five](#how-top-five-scores-a-paragraph) averages the five strongest attention weights per candidate. [Token coverage](SPEC.md#token-coverage-baseline) averages each selected token’s peak for that candidate divided by its best peak across candidates.
5. **Features.** Each selection–candidate pair gives one row of 384 Top Five scores, one per head across 16 layers with 24 heads each.
6. **Logistic regression.** Standardize each head’s scores using its training mean and standard deviation. Learn one weight per head with an L2 penalty. A sigmoid maps the weighted sum plus an intercept to a score.
7. **Training and evaluation.** Keep C = 0.01 from the previous model’s four-fold validation. Fit on 2,000 references from 372 papers. Evaluate on 400 from 82 separate papers.
8. **Ranking and confidence.** Pick the highest-scoring paragraph for each selection. Rank selections by confidence and keep the top fraction for the desired coverage.

**Case 28.** Paragraph 12 cites Theorem 1.1 in paragraph 8. Of candidates 0–11, both baselines chose 0. Regression chose 8, four paragraphs back.

## Masking and labels

**Split the paper.** Read the arXiv HTML in document order. Each outer `.ltx_para` block and each standalone abstract paragraph becomes one paragraph, numbered from P0. Nested lists and equations stay with the surrounding prose. We preserve equations as TeX, skip figures, data tables, notes, bibliography and empty blocks, then join paragraphs with a blank line.

**Follow the link.** We keep selections with a single reference to an earlier numbered statement that occupies exactly one paragraph. In [case 321](https://arxiv.org/html/2511.22393v1#S1.p7), the word “Theorem” is plain text in P30 (`S1.p7`). Only the number “7” is linked. Its `href="#Thmtheorem7"` points to the [statement container](https://arxiv.org/html/2511.22393v1#Thmtheorem7), whose only paragraph is `Thmtheorem7.p1`. That gives us P28 as the target before we remove any text.

**Assign labels.** For a selection in P30, we score P0–P29. P28 gets label 1 and the other 29 paragraphs get label 0. A zero means the author did not cite that paragraph here. It may still be relevant. Earlier words in the source paragraph are visible to the model, but the paragraph itself is excluded from scoring. We exclude forward references because causal attention cannot reach later text. The [audit](scripts/inspect_references.py) confirmed that all 2,400 training and test targets precede their selections.

**Delete the reference.** We remove eligible citations throughout the paper in one pass, including adjacent citation wording. For example, “By Lemma 2.2, there are…” becomes “there are…”. We record the selection’s character offsets in the masked paragraph. The model sees the remaining text without HTML IDs, statement headings or a mask token.

| Case 321 | Beginning of the selection |
|---|---|
| Original | **Theorem 7** is topological in nature, meaning that… |
| Masked | is topological in nature, meaning that… |

**Why deletion?** We avoid inserting phrases such as “this result” or “this theorem”. The added words could steer attention or reveal the type of statement to look for, biasing the evaluation.

**Limitation.** Deletion can remove a subject, as in case 321, or leave a dangling preposition, as in “In our proof of, we…” in case 28. These fragments may also change attention. The benchmark measures recovery from the surviving text, and its results may differ for passages readers select in an unedited paper.

## Token attention weights

Each head compares the **query** $q_i$ of the selected token with the **key** $k_j$ of each visible token. Both vectors have $d_k$ components. A softmax converts the scaled dot products into attention weights.

$$
A_{ij} =
\frac{\exp(q_i \cdot k_j / \sqrt{d_k})}
{\sum_{t=0}^{i} \exp(q_i \cdot k_t / \sqrt{d_k})},
\qquad 0 \le j \le i
$$

The denominator includes token $i$ itself. Future tokens get zero weight. Dynamikoa aggregates these weights over earlier paragraphs.

**Value vectors** enter when Qwen computes the weighted sum $\sum_{j=0}^{i} A_{ij}v_j$. They influence later layers, but the paragraph scorer never uses them directly.

## How Top Five scores a paragraph

Let $T = \{t_1,\ldots,t_m\}$ be the token positions in the reader’s selection and $P_i = \{p_1,\ldots,p_n\}$ the token positions in an earlier candidate paragraph. For one attention head, take the $m \times n$ matrix of weights from every selected token to every candidate token. Each cell $A_{t_a,p_b}$ keeps its original weight from the full visible context.

In this example, three selected tokens attend to four candidate tokens. The **five largest weights across the entire matrix** are bold.

| Selection ↓ / Candidate → | $p_1$ | $p_2$ | $p_3$ | $p_4$ |
|---|---:|---:|---:|---:|
| $t_1$ | **0.12** | **0.10** | 0.01 | 0.02 |
| $t_2$ | 0.01 | **0.09** | 0.03 | **0.08** |
| $t_3$ | 0.02 | 0.01 | **0.06** | 0.01 |

Sort all $mn$ weights from largest to smallest, $w_1 \ge \cdots \ge w_{mn}$. Average the first $k = \min(5,mn)$, so every pair counts if there are fewer than five.

$$
S(T,P_i) = \frac{1}{k}\sum_{r=1}^{k} w_r
= \frac{0.12+0.10+0.09+0.08+0.06}{5} = 0.09
$$

Repeat for every earlier paragraph. The baseline highlights the paragraph with the highest score from L40.H7. For logistic regression, repeat the calculation independently for all 384 heads. These 384 means are the complete input to the regression.

**Limitation of Top Five.** All five strongest connections can originate from a single selected token. The remaining tokens then have no effect on that head’s score.

[Token coverage](SPEC.md#token-coverage-baseline) addresses this by giving every selected token equal weight in the average.

[Reproduction guide](README.md) · [Training cases](results/logistic/train.csv) · [Test cases](results/logistic/test.csv) · [Fitted weights](results/logistic/heads-weights.json) · [Predictions](results/logistic/heads-predictions.csv)

## Open questions

- **How do we determine the confidence threshold?** When a reader selects one passage at a time, how should we decide whether to show a highlight?
- Do these results generalize from masked citations to passages that readers naturally select?
