# Precomputed highlights for *Attention Is All You Need*

The [demo](https://bnitzlab.github.io/dynamikoa/) covers all **277,501 contiguous token spans** within the 65 selectable paragraphs, including 24,602 spans longer than 96 tokens.

1. Tokenize [arXiv v7](https://arxiv.org/html/1706.03762v7) with formulas in TeX. The 5,484 tokens include the abstract, which can be highlighted as a result.
2. Run Ministral 3 14B once. For each token, earlier paragraph and attention head, keep the five strongest attention weights and the normalized maximum.
3. Extend each span one token at a time. Combine Top Five and Token Coverage across 1,280 heads with the [trained mixed regression](../results/weights/Ministral-3-14B-Base-2512.npz). This scores 8,145,625 span–paragraph pairs.
4. Store one winning paragraph ID per span in [highlights.bin](highlights.bin), ordered by paragraph, span length and start token. The browser maps selections with [tokens.json](tokens.json) and looks up the result locally.

The lookup and index total **305,206 bytes**. The A100 job ran for **89 seconds**. Each selection costs **$0** in inference.

To rebuild on a GPU, save the linked HTML as `paper.html` and run `USE_HUB_KERNELS=NO python scripts/precompute.py paper.html` from the repository root.
