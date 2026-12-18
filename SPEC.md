# Dynamikoa

**Can a language model’s attention guide a reader through a scientific paper?** For BNITZ, a dynamic highlight means *this matters for the passage you selected*.

## Interaction

Select words, a sentence or a paragraph. Highlight the highest-scoring earlier paragraph in full. Update the highlight when the selection changes and remove it when cleared. The clearing gesture is still open.

## Scoring

Use arXiv HTML paragraphs and keep equations with their prose. For each earlier paragraph, take one head’s attention or a layer’s mean across heads. Average the five strongest token pairs, or all pairs if fewer.

## Masked cross-reference recovery

Remove a sentence’s reference to one earlier statement and recover its paragraph. Select a full-attention layer and a head using the other papers. Report exact matches by distance and weight each case by `log2(1 + paragraph distance)` overall.

[March](results/report.html) · Select heads across eight models on 129 cases in 21 papers.

[April](results/fresh/report.html) · Freeze Qwen3.8 L40.H7 and Gemma 4 L36.H5. Compare scoring rules on 264 cases in 44 new papers. Measure precision among highlights shown and coverage across all selections.

[Logistic regression](results/logistic/report.html) · Combine 384 frozen Qwen3.8-27B heads, token coverage and paragraph distance using 2,000 references. Compare against L40.H7 on 400 references from separate papers, primarily at 30% coverage.

## Next question

Do these results generalize from masked citations to passages that readers naturally select?
