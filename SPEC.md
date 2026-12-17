# Dynamikoa

## Question

**Can we borrow the attention of a language model to guide the attention of a human?**

## Affinity to BNITZ

A highlight usually means *this matters*. I want to make it dynamic so it says *this matters for the word you’re reading*.

## Example

> I lent Maya my bicycle last summer. She returned it on Tuesday.

Ideally, hovering over *She* highlights *Maya*. Moving to *it* shifts the highlight to *bicycle*.

## First version

A Chrome extension for Substack and LessWrong, off by default. Turn it on from the toolbar to analyze the post.

Hover over a token to highlight up to 10 earlier tokens the model attends to most. Darker highlights mean stronger attention. Move off the token to clear the highlights. Click to freeze them. Click again to resume hovering. Turning the extension off clears the highlights and any frozen selection.

## Technical specification

### Model and processing

Run [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) locally with Python and Hugging Face Transformers.

1. Extract the post body on each site, excluding comments and navigation. Tokenize it and match each token to its text on the page. Flag posts over 32,768 tokens without truncating them.
2. Compute token-to-token attention once per post in a single forward pass. Read attention in blocks to limit memory use.
3. Keep the strongest links and their scores in memory until the page reloads. Hovering reuses these results.

### Attention score

1. **Tokens.** Read [Qwen’s attention probabilities](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py). For token `i`, each query head computes `dot(query[i], key[j]) / √128` for every `j ≤ i`, then applies softmax across those positions.
2. **Heads.** Average the 16 probabilities for each token pair, following [Abnar & Zuidema, §3](https://arxiv.org/pdf/2005.00928#page=3).
3. **Ranking.** Keep up to 10 earlier tokens (`j < i`) with the highest positive scores. Skip special tokens and whitespace-only tokens.
4. **Highlights.** Set each token’s relative opacity to `score / highest score` for that hover. If there are no matches, show nothing.

On both sites, check that adjacent tokens can be hovered independently and that highlights can cross paragraph breaks.

## Open questions

- Do dynamic highlights help readers identify what a pronoun refers to when the two are several paragraphs apart?
- Which of the model’s [28 layers](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/main/config.json) produces the most useful highlights?
- How long does it take to process a typical Substack or LessWrong post locally?

## Later

Cache results across visits, keyed by post text hash, model revision and scoring settings.

## Acknowledgement

I borrowed the idea from Dario Cline’s [Attention-View](https://github.com/IIDCII/Attention-View), which he built at the [SoTA × ARIA hackathon](https://sotaletters.substack.com/p/trust-everything-everywhere-hackathon) in London in March 2026.
