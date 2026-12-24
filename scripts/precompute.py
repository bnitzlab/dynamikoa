"""Build the static reader lookup from the original arXiv v7 HTML on one GPU."""

import hashlib
import json
import re
import sys
import unicodedata
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from lxml import html

from extract import ALL_ATTENTION_FUNCTIONS, MODELS, full_layers, load_model

MODEL = "mistralai/Ministral-3-14B-Base-2512"
WEIGHTS = Path("results/weights/Ministral-3-14B-Base-2512.npz")


def math_offsets(math):
    """Match rendered MathML symbols to their positions in $TeX$, even when scripts swap order."""
    symbols = {"cdot": "⋅", "times": "×", "in": "∈", "infty": "∞", "alpha": "α",
               "beta": "β", "pi": "π", "epsilon": "ε", "min": "min", "max": "max", "_": "_"}
    positions = defaultdict(deque)
    for m in re.finditer(r"\\([a-zA-Z]+|_)|[^{}^_~\s]", math.get("alttext")):
        glyph = symbols.get(m[1], "") if m[1] else m[0]
        for c in glyph:
            positions[c].append([m.start() + 1, m.end() + 1])

    offsets = []
    for leaf in math.xpath(".//mi|.//mo|.//mn|.//mtext"):
        glyph = unicodedata.normalize("NFKC", leaf.text or "").replace("−", "-")
        points = [positions[c].popleft() for c in glyph if c not in "\u200b\u2061"]
        offsets.append([points[0][0], points[-1][1]] if points else None)
    assert not any(positions.values())
    return offsets


def paragraphs(path, formulas):
    paper = html.fromstring(Path(path).read_text(encoding="utf-8")).find_class("ltx_document")[0]
    paper.get_element_by_id("p1").drop_tree()  # Permissions notice in the demo footer.
    for cls in ("ltx_title", "ltx_note", "ltx_figure", "ltx_table", "ltx_tabular", "ltx_bibliography"):
        for el in list(paper.find_class(cls)):
            el.drop_tree()
    for el in paper.iter():
        parents = list(el.iterancestors())
        abstract = el.tag == "p" and any("ltx_abstract" in x.classes for x in parents)
        if (abstract or "ltx_para" in el.classes) and not any("ltx_para" in x.classes for x in parents):
            for math in el.xpath('.//math[@alttext]'):
                formulas[math.get("id")] = math_offsets(math)
                math.text = "$" + math.get("alttext") + "$"
                for child in list(math):
                    math.remove(child)
            text = " ".join(el.text_content().split())
            if text:
                yield el.get("id"), text


def prepare(path, tokenizer):
    formulas = {}
    names, texts = zip(*paragraphs(path, formulas))
    text = "\n\n".join(texts)
    enc = tokenizer.encode(text)
    assert max(map(ord, text)) <= 0xffff  # Python and browser UTF-16 offsets agree.
    ends, pos = [], 0
    for p in texts:
        spans = [(a - pos, min(len(p), b - pos)) for (a, b), special in
                 zip(enc.offsets, enc.special_tokens_mask)
                 if not special and a < b and b > pos and a < pos + len(p)]
        assert [a for a, _ in spans] == [0] + [b for _, b in spans[:-1]]
        assert spans[-1][1] == len(p)
        ends.append([b for _, b in spans])
        pos += len(p) + 2
    counts = list(map(len, ends))
    assert len(names) == 66 and len(enc.ids) == sum(counts) + 1 == 5484
    assert enc.special_tokens_mask[0] and min(counts) >= 5
    assert sum(n * (n + 1) // 2 for n in counts[1:]) == 277501
    index = dict(ids=names, ends=ends, formulas=formulas, sha256=hashlib.sha256(text.encode()).hexdigest())
    return enc.ids, index


def capture_layer(q, k, scale, future, bounds, cache, layer):
    """Keep the top five probabilities and normalized maximum per token, paragraph and head."""
    heads, length, d = q.shape
    grouped = q.reshape(k.size(0), -1, d)
    logits = torch.bmm(grouped.float(), k.float().transpose(1, 2)).view(heads, length, length)
    logits.mul_(scale).masked_fill_(future, -torch.inf)
    log_z = logits.logsumexp(-1)
    top = torch.stack([logits[:, :, a:b].topk(5).values for a, b in bounds], dim=2)
    columns = slice(layer * heads, (layer + 1) * heads)
    for i, (a, b) in enumerate(bounds[1:], 1):
        row = top[:, a:b, :i]
        best = row[..., 0]
        coverage = (best - best.amax(-1, keepdim=True)).exp()
        probs = (row - log_z[:, a:b, None, None]).exp()
        cache[i][:, :, columns] = torch.cat([probs, coverage.unsqueeze(-1)], -1).permute(1, 2, 0, 3)


def rank(features, coefficients):
    """Extend each span by one token. Within each length, sort by starting token."""
    n = len(features)
    top, coverage = features[..., :5], features[..., 5]
    # Centering and the intercept add the same constant to every candidate.
    w_top, w_cov = coefficients.chunk(2)
    prefix = (coverage.double() @ w_cov).cumsum(0)
    prefix = torch.cat([torch.zeros_like(prefix[:1]), prefix])
    winners = []
    best = top
    for length in range(1, n + 1):
        if length > 1:
            best = torch.cat([best[:-1], top[length - 1:]], -1).topk(5, sorted=False).values
        scores = best.mean(-1).double() @ w_top
        scores += (prefix[length:] - prefix[:-length]) / length
        winners.append(scores.argmax(-1))
    return torch.cat(winners).byte()


@torch.inference_mode()
def compute(model, ids, counts):
    w = np.load(WEIGHTS)
    layers = full_layers(model.config)
    heads = model.config.num_attention_heads
    assert np.array_equal(w["heads"], [(l + 1, h) for l in layers for h in range(heads)])
    coeff = torch.as_tensor(w["mixed"] / w["scale"], device=model.device)
    offsets = np.cumsum([1, *counts]).tolist()  # Skip BOS in candidates, keep it in softmax.
    bounds = list(zip(offsets, offsets[1:]))
    future = torch.ones((len(ids), len(ids)), dtype=torch.bool, device=model.device).triu_(1)
    cache = [torch.empty(n, i, len(w["heads"]), 6, device=model.device, dtype=torch.float32)
             for i, n in enumerate(counts)]
    native = ALL_ATTENTION_FUNCTIONS["sdpa"]
    seen = []

    def capture(module, query, key, value, attention_mask=None, **kwargs):
        assert module.layer_idx == layers[len(seen)] and not kwargs.get("sliding_window")
        capture_layer(query[0], key[0], kwargs["scaling"], future, bounds, cache, len(seen))
        seen.append(module.layer_idx)
        return native(module, query, key, value, attention_mask, **kwargs)

    ALL_ATTENTION_FUNCTIONS["sdpa"] = capture
    try:
        model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = native
    assert seen == layers
    for i, features in enumerate(cache[1:], 1):
        assert torch.isfinite(features).all()
        winners = rank(features, coeff).cpu().numpy()
        assert len(winners) == counts[i] * (counts[i] + 1) // 2 and winners.max() < i
        print(f"{i}/{len(counts) - 1}: {len(winners)} spans", flush=True)
        yield winners.tobytes()


def load():
    path = snapshot_download(MODEL, revision=MODELS[MODEL], allow_patterns=[
        "config.json", "tokenizer.json", "model*.safetensors", "model*.index.json"])
    return load_model(path)


if __name__ == "__main__":
    model, tokenizer = load()
    ids, index = prepare(sys.argv[1], tokenizer)
    data = b"".join(compute(model, ids, list(map(len, index["ends"]))))
    Path("demo/highlights.bin").write_bytes(data)
    Path("demo/tokens.json").write_text(json.dumps(index, separators=(",", ":")) + "\n")
