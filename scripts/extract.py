"""Extract the two per-head features in SPEC.md with one frozen prefill per example."""

import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModel
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

MODELS = {
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "Qwen/Qwen3.8-27B": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
    "google/gemma-4-E2B": "433813a669639fd7eaa83155828e9000ed357d53",
    "google/gemma-4-12B": "1a2c7729392586f5ecddae8807ee2ef741eabb9a",
    "google/gemma-4-31B": "5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89",
    "mistralai/Ministral-3-3B-Base-2512": "6f9c4b12a95b139af68670a6713616b757923735",
    "mistralai/Ministral-3-8B-Base-2512": "d4883f9b36aa2e5d775730d3fdba3d30de51a8ef",
    "mistralai/Ministral-3-14B-Base-2512": "5b0ceedbb42dff466ae60b258ba296f32da51384",
}
SHA256 = {
    "train": "93eb63a0a92ec85845db0076ae3cf92ba6d7b062f7ec90c688e5e5d3695c0f9d",
    "test": "ffe6af8e1069b9e949f67782abeff5bb3b85c09f502abff0532f461405413568",
}


def load_split(path, split):
    rows = []
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for line in f:
            digest.update(line)
            paper = json.loads(line)
            rows.extend((paper, i) for i in range(len(paper["examples"])))
    assert digest.hexdigest() == SHA256[split]
    assert len(rows) == {"train": 6000, "test": 2000}[split]
    return rows


def prepare(paper, i, tokenizer):
    ex = paper["examples"][i]
    source = ex["source"]
    ps = [p["text"] for p in paper["paragraphs"][:source + 1]]
    a, b = ex["sentence_span"]
    assert ps[-1][a:b] == ex["original"] and 0 <= ex["target"] < source
    ps[-1] = ps[-1][:a] + ex["masked"]
    text = "\n\n".join(ps)
    starts = np.cumsum([0] + [len(p) + 2 for p in ps[:-1]])
    spans = np.column_stack((starts, starts + list(map(len, ps))))
    selection = (len(text) - len(ex["masked"]), len(text))
    enc = tokenizer.encode(text)
    left, right = np.asarray(enc.offsets).T
    valid = (right > left) & (np.asarray(enc.special_tokens_mask) == 0)
    queries = np.flatnonzero(valid & (right > selection[0]) & (left < selection[1]))
    paragraphs = [np.flatnonzero(valid & (right > x) & (left < y)) for x, y in spans[:-1]]
    assert 0 < len(queries) <= 96 and len(enc.ids) <= 12288 and all(map(len, paragraphs))
    meta = dict(arxiv_id=paper["arxiv_id"], example=i, source=source, target=ex["target"],
                selection_span=selection, tokens=len(enc.ids), selection_tokens=len(queries))
    return enc.ids, queries, paragraphs, spans, meta


class Scorer:
    """Observe native post-RoPE Q and K. SDPA still computes the model's hidden states."""

    def __init__(self, queries, paragraphs, length, device, layers):
        self.layers = layers
        self.results = {}
        self.query = torch.as_tensor(queries, device=device)
        self.future = torch.arange(length, device=device)[None, :] > self.query[:, None]
        # Partition long paragraphs into tiles, keeping the best five pairs per tile.
        # The global top five must be among these. Pad only the final tile of each paragraph.
        width = 128
        counts = np.array(list(map(len, paragraphs)))
        sizes = (counts + width - 1) // width
        owners = np.repeat(np.arange(len(sizes)), sizes)
        blocks = np.full((len(owners), width), -1, dtype=np.int64)
        merge = np.full((len(sizes), sizes.max()), len(owners), dtype=np.int64)
        begin = 0
        for i, (ids, size) in enumerate(zip(paragraphs, sizes)):
            blocks[begin:begin + size].reshape(-1)[:len(ids)] = ids
            merge[i, :size] = np.arange(begin, begin + size)
            begin += size
        self.keys = torch.as_tensor(blocks.clip(min=0).ravel(), device=device)
        self.pad = torch.as_tensor(blocks < 0, device=device)
        self.owners = torch.as_tensor(owners, device=device)
        self.merge = torch.as_tensor(merge, device=device)
        self.divisor = torch.as_tensor(np.minimum(5, counts * len(queries)), device=device)
        self.sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def scores(self, q, k, scale):
        h, length, d = q.shape
        groups = k.shape[0]
        assert k.shape[1:] == (length, d) and length == self.future.size(1)
        # Keep the native key groups without duplicating every key for every head.
        selected = q.index_select(1, self.query).reshape(groups, -1, d)
        logits = torch.bmm(selected.float(), k.float().transpose(1, 2)).view(h, -1, length)
        logits.mul_(scale).masked_fill_(self.future, -torch.inf)
        normalizer = torch.logsumexp(logits, dim=-1, keepdim=True)
        blocks = logits.index_select(-1, self.keys).view(h, len(self.query), *self.pad.shape)
        blocks.masked_fill_(self.pad, -torch.inf)
        maxima = blocks.amax(-1)
        per_p = maxima.new_full((h, len(self.query), len(self.divisor)), -torch.inf)
        per_p.scatter_reduce_(2, self.owners.expand_as(maxima), maxima, "amax")
        # Softmax's denominator cancels in coverage. Subtract in log space to avoid 0/0.
        coverage = (per_p - per_p.amax(-1, keepdim=True)).exp_().mean(1)
        blocks.sub_(normalizer.unsqueeze(-1)).exp_()
        tile_top = blocks.transpose(1, 2).flatten(2).topk(5, sorted=False).values
        padded = torch.nn.functional.pad(tile_top, (0, 0, 0, 1))
        best = padded[:, self.merge].flatten(2).topk(5, sorted=False).values
        top5 = best.sum(-1) / self.divisor
        return torch.stack((top5, coverage), dim=0)

    def __call__(self, module, query, key, value, attention_mask=None, **kwargs):
        layer = module.layer_idx
        if layer in self.layers:
            assert query.shape[0] == 1 and layer not in self.results
            assert not kwargs.get("softcap") and not kwargs.get("sliding_window")
            assert getattr(module, "is_causal", True)
            self.results[layer] = self.scores(query[0], key[0], kwargs["scaling"])
        return self.sdpa(module, query, key, value, attention_mask, **kwargs)


def full_layers(config):
    types = getattr(config, "layer_types", None)
    if types is None:
        assert config.model_type == "ministral3" and not config.sliding_window
        return list(range(config.num_hidden_layers))
    return [i for i, name in enumerate(types) if name == "full_attention"]


@torch.inference_mode()
def extract(model, ids, queries, paragraphs, layers):
    capture = Scorer(queries, paragraphs, len(ids), model.device, layers)
    ALL_ATTENTION_FUNCTIONS["sdpa"] = capture
    try:
        model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = capture.sdpa
    assert list(capture.results) == layers and layers
    return torch.cat(list(capture.results.values()), dim=1).transpose(1, 2).contiguous().cpu().numpy()


def load_model(path):
    # Only the text decoder is used. Gemma 4 E2B's audio tower rejects SDPA
    # even during initialization, before we can select the decoder.
    attention = {"text_config": "sdpa", "audio_config": "eager"}
    model = AutoModel.from_pretrained(path, dtype=torch.bfloat16, device_map={"": "cuda:0"},
                                      attn_implementation=attention, local_files_only=True).get_decoder().eval()
    assert model.config._attn_implementation == "sdpa"
    tokenizer = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
    assert tokenizer.truncation is None
    return model, tokenizer


def save_shard(path, name, model, tokenizer, rows, split, start):
    layers = full_layers(model.config)
    heads = model.config.num_attention_heads
    scores, spans, metadata = [], [], []
    t0 = time.monotonic()
    for paper, index in rows:
        ids, queries, paragraphs, char_spans, meta = prepare(paper, index, tokenizer)
        scores.append(extract(model, ids, queries, paragraphs, layers))
        spans.append(char_spans)
        metadata.append(meta)
        if start == 0 and len(scores) in (1, 10, 50):
            print(name, split, len(scores), "examples in", round(time.monotonic() - t0, 2), "s", flush=True)
    top5, coverage = np.concatenate(scores, axis=1)
    fields = {k: np.array([row[k] for row in metadata]) for k in metadata[0]}
    offsets = np.cumsum([0, *fields["source"]])
    for data in (top5, coverage):
        assert data.shape == (offsets[-1], len(layers) * heads)
        assert np.isfinite(data).all() and data.min() >= 0 and 0 < data.max() <= 1.0001
    np.savez(path, model=name, revision=MODELS[name], split=split, start=start,
             input_sha256=SHA256[split], offsets=offsets, paragraph_spans=np.concatenate(spans),
             layer=np.repeat(np.array(layers) + 1, heads), head=np.tile(np.arange(heads), len(layers)),
             top5=top5, coverage=coverage, **fields)
    return int(fields["tokens"].sum())
