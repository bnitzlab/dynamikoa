# Specs

Dynamic attention for scientific paper reading.

**Can a language model’s attention guide a reader through a scientific paper?** Dynamic highlight means *this matters for the passage you selected*. This is different from the static nature of current highlighting that you indicate "this matters in general". Dynamic/relative highlighting vs static/absolute highlighting. That's the thing.

**Can we borrow the attention of a language model to guide the attention of a human?**

This is also affine since it's using a tech (existing notation) to a different purpose (reusage is cool)  
First I need to explain what is attention and why this is the most important thing to the blossom of AI.

## Chrome Extension

In the HTML version of an arXiv paper, the reader can select any continuous passage $T$ within one paragraph, including a single symbol, a formula, or bold or italic text. Double-clicking selects a word, dragging selects a passage, and triple-clicking selects the whole paragraph.

Paper titles, section and subsection headings, and labels such as **Theorem 2.1 (Central Limit Theorem).**, **Definition 3.2.** and *Proof.* are outside $T$. Readers can still copy them. Triple-clicking the body of a theorem selects the statement without its label.

Dynamikoa highlights the full earlier paragraph most relevant to $T$. If the paragraph starts a theorem, definition, proof or similar statement, the highlight includes its label. In a multi-paragraph statement, only the first paragraph includes the label. Selecting a new passage replaces the highlight. Clearing the selection or pressing Escape removes it.

## 1. Scoring methods

Which earlier paragraph should we highlight? One approach is to ask a language model to read the paper through the end of $T$ and return a paragraph ID. We test this directly in [the LLM baseline](#llm-baseline).

Instead, what I am trying to do here, is to see if we repurpose an internal mechanism of LLMs, attention, to drive the highlighting decision. [3blue1brown](https://www.3blue1brown.com/lessons/attention/) magnifically explains the nitty gritty details of attention in transformers. Intuitively, you can imagine that the forward pass at token $t_i$ requires information about the previous tokens $t_0, ..., t_{i-1}$ in order to decide which token to sample next. But not all the tokens contribute equally to form the context needed for $t_i$ to inform their decision on which token to sample next. Attention is the mechanism that drives the attention of $t_i$ to specific tokens in the set $t_0, ..., t_{i-1}$ (actually the set also includes $t_i$ itself). In particular, each token $t_0, ..., t_{i}$ is assigned a weight (such that the sum of the weights is equal to 1) that indicates how much attention the token $t_i$ is paying to that token.

Dynamikoa uses the attention weights that each token $t_i$ assigns to tokens $t_0, \ldots, t_i$ to answer a question. Given a selected passage, which earlier paragraph is most relevant to understanding it?

Dynamikoa performs inference in a single forward pass (prefill), without generating any new tokens. How are the attention weights computed, and how do we use them to score each candidate paragraph $P_r$ for a selected passage $T$?

### 1.1 Attention

We use each model’s native full-attention weights. In layer $\ell$, each head compares the **query** $q_i$ of token $t_i$ with the **key** $k_j$ of each visible token $t_j$. For example, with standard scaling and vectors of dimension $d$, the weights are

$$
A_{ij} =  
\frac{\exp(q_i \cdot k_j / \sqrt{d})}  
{\sum_{t=0}^{i} \exp(q_i \cdot k_t / \sqrt{d})},  
\qquad 0 \le j \le i
$$

For a given layer and attention head, $A_{ij}$ is the weight assigned by token $t_i$ to token $t_j$. Future tokens get zero weight. 

### 1.2 Attention-based methods

Let $T$ be the set of tokens in the selected passage and $P_r$ be the candidate passage. For each token $t_i \in T$ and $t_j \in P_r$, write $A^{(h)}_{ij}$ for the weight that token $t_i$ assigns to token $t_j$, where $h$ identifies both the layer and the head. Each method scores every earlier paragraph and picks the one with the highest score. 

#### 1.2.1 Top Five

Pick one head and layer $h$. Take the five largest attention weights from $T$ to $P_r$ and average them to compute the paragraph score.

$$
S_{\mathrm{top5}}^{(h)}(T,P_r) = \frac{w_1 + w_2 + w_3 + w_4 + w_5}{5}
$$

If there are fewer than five weights, average them all.

#### 1.2.2 Token Coverage

What if all five weights in Top Five come from a single token? Token Coverage gives every selected token an equal say, rewarding paragraphs that many tokens in $T$ attend to.

**1. Score each token.** Pick one head $h$. For each token $t_i \in T$, let $M(t_i,P_r)$ be its largest attention weight to any token in $P_r$. Divide this by the largest weight the same token assigns to any token across all earlier paragraphs.

$$
C(t_i,P_r) = \frac{M(t_i,P_r)}{\max_{r'} M(t_i,P_{r'})}
$$

**2. Score the paragraph.** Average the token scores over the selected passage $T$.

$$
S_{\mathrm{coverage}}(T,P_r) = \frac{1}{|T|}\sum_{t_i \in T} C(t_i,P_r)
$$

#### 1.2.3 Logistic Regression

The first two methods each use a single head. What if we let every head score the paragraph and learn how much each head should count?

What score should we use? We consider three variants, each using all heads.

1. Top Five only
2. Token Coverage only
3. Both, with a separate weight for each score per head

$$
S_{\mathrm{logistic}}(T,P_r) = \operatorname{sigmoid}\left(b + \sum_f \beta_f x_f\right)
$$

Each feature $x_f$ is one head’s standardized score (given the chosen variant). We learn its weight $\beta_f$ and the intercept $b$.

We’ll cover the training details in the next paragraph, starting with how we obtain the labels.

## 2. Data strategy

Given a selected passage $T$, how do we know which is the right earlier paragraph $P*$ to highlight? We can use the author’s own cross-references to collect training and evaluation examples at scale. If a sentence begins “By Lemma 2.2, …”, the hyperlink tells us exactly which paragraph the author cited. We can then hide the citation and evaluate whether the result for a given scorer method matches that paragraph. Whether a reader would find it the most helpful paragraph is a separate question.

### 2.1 Extracting the target paragraph

We split each arXiv HTML paper into paragraphs starting at $P_0$. Each outer `.ltx_para` block and each standalone abstract paragraph becomes one paragraph. We keep nested lists and equations with the surrounding prose, preserve equations as TeX, skip figures, data tables, notes, bibliography and empty blocks, then join paragraphs with a blank line.

We look for sentences with a single link to an earlier numbered statement that occupies one paragraph. For example, in *[Robustness for expander graphs](https://arxiv.org/html/2511.00404v1#S5.p6)*, paragraph $P_{62}$ cites [Lemma 2.2](https://arxiv.org/html/2511.00404v1#S2.Thmtheorem2). The relevant HTML is shown here in simplified form.

```html
<div id="S5.p6" class="ltx_para">
  <p>… By Lemma <a href="#S2.Thmtheorem2">2.2</a>, there are at most …</p>
</div>
```

The `href` points to the element containing the lemma’s statement.

```html
<div id="S2.Thmtheorem2" class="ltx_theorem ltx_theorem_lemma">
  <h6>Lemma 2.2 ([4], Expander mixing lemma).</h6>
  <div id="S2.Thmtheorem2.p1" class="ltx_para">
    <p>Let G be an (n,d,λ)-graph. Then, for any two subsets …</p>
  </div>
</div>
```

We record $P* = P_{28}$ before masking. The scorer considers $P_0$ through $P_{61}$, excluding the paragraph containing $T$. We exclude forward references because causal attention cannot reach later text.

### 2.2 Masking

For each example, we remove the citation phrase only from the selected sentence. All other references stay intact. We keep the example only if the sentence remains complete and grammatical after adjusting capitalization and spacing.

| | Passage |
|---|---|
| Original | **By Lemma 2.2,** there are at most $d^3$ choices for the common hyperedge $v_1u_1v_2$ (i.e., corresponding to a triangle in $G$) in these 5 linear 3-cycles. |
| Masked selection $T$ | There are at most $d^3$ choices for the common hyperedge $v_1u_1v_2$ (i.e., corresponding to a triangle in $G$) in these 5 linear 3-cycles. |

We keep this example because the mathematical claim stands on its own. We discard sentences where deletion removes the subject or leaves a dangling preposition. 

### 2.3 Data split

We use arXiv papers first submitted from January 2024 through November 2026. We keep one copy per arXiv ID, using version 1 and its primary category (`math.CO`, `math.PR`, `math.AP`, `cs.DS`, `cs.LG`).

Using seed 42, we randomly split papers within each category and sample up to 10 masked references per paper, for a total of 8,000.

- **Training** — 6,000 references (1,200 per category) to fit the three logistic regression variants.
- **Test** — 2,000 references (400 per category) to compare all five methods. We test every head for Top Five and Token Coverage and report the best head for each.

### 2.4 Training the logistic regression

We pair each masked passage $T$ with every earlier paragraph $P_r$. In the example above, this gives us 62 training pairs. The pair with $P_{28}$ gets label 1 because the author cited it. The other 61 get label 0.

Before fitting the regression, we standardize each feature using its mean and standard deviation across all training pairs. At test time, we reuse the mean and standard deviation for standardization.

For each variant, we fit a separate logistic regression with L2 regularization ($C = 0.01$). Only the weights $\beta_f$ and intercept $b$ are learned. The language model stays frozen.

## 3. Models

The nine models used for attention scoring receive the same text from the start of the paper through the end of $T$. We keep an example only if the full text fits within 12,288 tokens and $T$ within 96 tokens for each of these models. We never truncate.

We record the character spans of $T$ and each paragraph after masking. For each model, we use its tokenizer’s offsets to select the tokens that overlap each span, excluding special tokens.

We test all five scoring methods (top-five, token coverage, regression with top-five, regression with token coverage and regression mixed) on each model using only full-attention heads.

| Family | Small | Medium | Large |
|---|---|---|---|
| Qwen | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Gemma 4 | [E2B](https://huggingface.co/google/gemma-4-E2B) | [12B](https://huggingface.co/google/gemma-4-12B) | [31B](https://huggingface.co/google/gemma-4-31B) |
| Ministral 3 | [3B](https://huggingface.co/mistralai/Ministral-3-3B-Base-2512) | [8B](https://huggingface.co/mistralai/Ministral-3-8B-Base-2512) | [14B](https://huggingface.co/mistralai/Ministral-3-14B-Base-2512) |

## 4. Eval

### 4.1 Baselines without attention

How often can we recover the cited paragraph without reading the model’s attention weights? We compare six baselines on all 2,000 test selections.

| Baseline | How it picks a paragraph |
|---|---|
| Uniform random | Pick uniformly from all earlier paragraphs. |
| Previous paragraph | Pick the paragraph immediately before the one containing $T$. |
| Random numbered statement | Pick uniformly from earlier numbered statements that occupy a single paragraph. |
| Nearest numbered statement | Pick the most recent such statement. |
| BM25 | Pick the earlier paragraph whose words and symbols best match the masked passage $T$. |
| LLM | Ask Claude Haiku 5.5 which earlier paragraph would most help the reader understand $T$. |

#### LLM baseline

We send one independent request per selection to Claude Haiku 5.5 (`anthropic/claude-haiku-5.5`) through OpenRouter, with Anthropic as the provider and thinking disabled. The system prompt gives no hint that a citation was removed.

```text
You are assisting a reader in understanding a scientific paper.

The reader has highlighted a passage marked by <selection> tags.

Which earlier paragraph would be most helpful for the reader
to revisit in order to understand the highlighted passage?

Return only the paragraph ID as JSON.
```

The user message numbers every earlier paragraph from zero in reading order. It then includes the unnumbered source paragraph through the end of $T$, wraps the masked passage in `<selection>…</selection>`, and repeats the final instruction. We omit the dataset's `is_numbered_statement` flags and give no examples.

The [evaluation script](scripts/evaluate_llm.py) constrains the response to a JSON object such as `{"id":"8"}`. The only allowed IDs are those of earlier paragraphs. We allow up to 32 output tokens and compare the returned ID with the author's original citation. Invalid answers count as misses.

### 4.2 Evaluation metrics

**Accuracy** is the percentage of the 2,000 test selections for which the given method picks the cited paragraph. Each method makes one prediction per selection.

**Accuracy by distance** groups selections by how far back the cited paragraph is. We report accuracy separately for 1, 2–5, 6–20 and 21+ paragraphs back.

## Open questions

- Do these results generalize from masked citations to passages that readers naturally select? Is there a risk that the training overfitted for that type of paper cross references?
- What's the cost of the process (in terms of $ and time)
- When should we show a highlight? 
  - Use only the model and scoring method with the highest overall accuracy in the first evaluation. Set a minimum accuracy (e.g. 80%) for displayed highlights. Compare confidence scores and thresholds to maximize coverage (the share of selections receiving a highlight) while meeting that minimum accuracy.
  - One candidate is the **relative confidence gap** $c = (S_1 - S_2)/S_1$, where $S_1$ and $S_2$ are the highest and second-highest paragraph scores. Show a highlight when $c$ meets or exceeds the threshold.

## Acknowledgement

I borrowed the idea from Dario Cline’s [Attention-View]([https://github.com/IIDCII/Attention-View](https://github.com/IIDCII/Attention-View)), which he built at the [SoTA × ARIA hackathon]([https://sotaletters.substack.com/p/trust-everything-everywhere-hackathon](https://sotaletters.substack.com/p/trust-everything-everywhere-hackathon)) in London in March 2026.
