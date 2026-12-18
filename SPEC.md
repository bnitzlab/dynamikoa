# Dynamikoa

**Can a language model’s attention guide a reader through a scientific paper?** For BNITZ, a dynamic highlight means *this matters for the passage you selected*. This is different from the static nature of current highlighting that you indicate "this matters in general". Dynamic/relative highlighting vs static/absolute highlighting. 

## Chrome Extension

Eventually, it will be provided as a chrome extension to support HTML version of arXiv papers. The user, given a scientific paper, will select a bunch of words, a sentence or a paragraph (block cross-paragraph highlighting). This is referred to as the selected tokens $T$. 

Dynamikoa will highlight the earlier paragraph (in full) that is mostly relevant to understand the selected passage $T$. The procedure to update the highlight when the selection changes or remove it when cleared still has to be defined.

## Infra

The infra section refers to the choice of the (best) method used to drive the highlighting decision. Of course we could use an LLM that takes the whole paper, $T$, and returns the paragraph $P^*$ after some reasoning, but this process would be highly expensive and probably also time-consuming. Instead, what I am trying to do here, is to see if we repurpose an internal mechanism of LLMs, attention, to drive the highlighting decision. [3blue1brown](https://www.3blue1brown.com/lessons/attention/) magnifically explains the nitty gritty details of attention in transformers. Intuitively, you can imagine that the forward pass at token $t_i$ requires information about the previous tokens $t_0, ..., t_{i-1}$ in order to decide which token to sample next. But not all the tokens contribute equally to form the context needed for $t_i$ to decide which token to sample next. Attention is the mechanism that drives the attention of $t_i$ to specific tokens in the set $t_0, ..., t_{i-1}$ (actually the set also includes $t_i$ itself). In particular, each token $t_0, ..., t_{i}$ is assigned a probability such that the sum of the probabilities is equal to 1. 

Here, for dynamikoa, we are not using attention to predict the next token. Instead, we are just interested in fetching the activation values assigned, for a given token, to previous the previous tokens in the paper. We want to figure out if this attention that is useful for the model to predict which token comes next can be also repurposed to guide a reader through a scientific paper, and, in particular, to see if we can reuse the attention to answer the following question: "given this selected passage of the paper, which of the previous paragraph is the most relevant to understand this passage?". Two more things before moving on: 

- The attention mechanism only operates an LLM through pre-fill. No inference or next-token sampling happens whatsover in dynamikoa. Avoiding inference makes the whole process cheaper and faster
- We are gonna see later how attention probabilities are consumed to assign a score to each candidate paragraph $P_i$, given a selected passage $T$.

## 1. Data collection

The chosen strategy to evaluate (and train, if needed) a scoring method is based on a clever hack. Let's think it from first principle, a good scoring method is one that, given $T$ chooses the most relevant paragraph $P$. But how to establish $P$? Having a human to manually annotate hundreds of papers would be too cumbersome and, even in that case, the choice might be disputable. But if you think deeper you will see that there's indeed some undisputable ground truth that we can use to evaluate (and train) a scoring method. Consider the selected passage “By Lemma 2.2, there are…”, we know for sure that the paragraph that should be highlighted is the one that contains the definiton of Lemma 2.2. We can use this hack to automatically extract as many eval and training label as we want. We proceed as follows:

- Collect arXiv HTML papers and split them into paragraphs.  Each outer `.ltx_para` block and each standalone abstract paragraph becomes one paragraph, numbered from P0. Nested lists and equations stay with the surrounding prose. We preserve equations as TeX, skip figures, data tables, notes, bibliography and empty blocks, then join paragraphs with a blank line.
- Given a paragraph contain a reference to a Lemma, Theorem, Claim etc.., extract the target paragraph $P*$. The structure of arXiv HTML papers provides us with an easy way to extract these linked references. For example, consider [this arXiv paper](https://arxiv.org/html/2511.22393v1#S1.p7), where paragraph $P_{30}$ contains a reference to Theorem 7.

```
<div id="S1.p7" class="ltx_para">
  <p>
    Theorem <a href="#Thmtheorem7">7</a>
    is topological in nature, meaning that ...
  </p>
</div>
```

The `href` attribute points to the HTML element (which is paragraph $P_{28}$) containing the statement of Theorem 7.

```
<div id="Thmtheorem7" class="ltx_theorem">
  <h6>Theorem 7.</h6>
  <div id="Thmtheorem7.p1" class="ltx_para">
    <p>
      Let f be a C¹ even function, then f has
      at least n distinct pairs of critical points.
    </p>
  </div>
</div>
```

Following the hyperlink allows us to automatically identify the target paragraph $P* = P_{28}$. For a selection in P30, we score P0–P29. P28 gets label 1 and the other 29 paragraphs get label 0. A zero means the author did not cite that paragraph here. It may still be relevant. Earlier words in the source paragraph are visible to the model through attention, but the paragraph itself is excluded from scoring. We exclude forward references because causal attention cannot reach later text. 

- Separate training and evaluation papers. mask references variant.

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
- What's the cost of the process (in terms of $ and time)
