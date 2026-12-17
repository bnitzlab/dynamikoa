# Attention View

## Question

**Can we borrow the attention of a language model to guide the attention of a human?**

## Affinity to BNITZ

A highlight usually means *this matters*. I want to make it dynamic so it says *this matters for the word you’re reading*.

## Example

> I lent Maya my bicycle last summer. She returned it on Tuesday.

Ideally, hovering over *She* highlights *Maya*. Moving to *it* shifts the highlight to *bicycle*.

## First version

A Chrome extension for Substack. Hover over a word to highlight the earlier words the model attends to most. Darker highlights mean stronger attention. Click to freeze the highlights. Click again to resume.

Compute token-to-token attention once per article. Cache the strongest links per token and group subword tokens for display.

## Open question

Do dynamic highlights help readers identify what a pronoun refers to when the two are several paragraphs apart?

## Acknowledgement

I borrowed the idea from Dario Cline’s [Attention-View](https://github.com/IIDCII/Attention-View), which he built at the [SoTA × ARIA hackathon](https://sotaletters.substack.com/p/trust-everything-everywhere-hackathon) in London in March 2026.
