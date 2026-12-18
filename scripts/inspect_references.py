"""Audit the benchmark and build an offline inspector from the local arXiv cache."""
import base64
import csv
import gzip
import hashlib
import json
import lzma
import re
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".arxiv"
RESULTS = ROOT / "results/logistic"
SKIP = {"ltx_figure", "ltx_tabular", "ltx_table", "ltx_note", "ltx_bibliography"}


class Blocks(HTMLParser):
    """Independently reconstruct paragraph IDs, statement containers and links."""

    def __init__(self, path):
        super().__init__()
        self.blocks = {}
        self.statements = defaultdict(list)
        self.stack = []
        # We need the presence of math here, not its contents. Keep SVG text.
        self.feed(re.sub(r"<math\b.*?</math>", "M", path.read_text(), flags=re.S))
        self.close()
        self.blocks = {k: v for k, v in self.blocks.items() if v["content"]}
        for n, (key, block) in enumerate(self.blocks.items()):
            block["order"] = n
            if block["statement"]:
                self.statements[block["statement"]].append(key)

    def handle_data(self, data):
        if self.stack and data.strip():
            _, parent, _, _, skip = self.stack[-1]
            if parent and not skip:
                self.blocks[parent]["content"] = True

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        key = attrs.get("id")
        parent, statement, abstract, skip = self.stack[-1][1:] if self.stack else (None, None, False, False)
        if tag == "a" and parent and not skip:
            href = attrs.get("href", "")
            if href.startswith("#"):
                self.blocks[parent]["links"].append(href[1:])
        if tag not in ("div", "p", "section", "figure", "aside", "table", "span", "footer"):
            return
        abstract |= "ltx_abstract" in classes
        skip |= bool(SKIP.intersection(classes))
        if "ltx_theorem" in classes:
            statement = key
        if not skip and ("ltx_para" in classes or (abstract and tag == "p")):
            if parent:
                self.blocks[parent]["nested"].append(key)
            elif key:
                parent = key
                self.blocks[key] = dict(links=[], nested=[], content=False, statement=statement,
                                        kind="abstract" if tag == "p" else "ltx_para")
        self.stack.append((tag, parent, statement, abstract, skip))

    def handle_endtag(self, tag):
        if self.stack and self.stack[-1][0] == tag:
            self.stack.pop()


def annotate(book, name, html, texts):
    paper = book["papers"][name]
    paragraphs = paper["paragraphs"]
    if list(html.blocks) != [p["id"] for p in paragraphs]:
        raise ValueError(f"{name}: paragraph boundaries differ from the cached reader")
    paper["inputs"] = texts
    for i, p in enumerate(paragraphs):
        block = html.blocks[p["id"]]
        p.update(kind=block["kind"], nested=block["nested"])
        # Show clear counterexamples only. Require one explicit, unambiguous
        # statement name in the source and a matching anchor to a later block.
        for link in dict.fromkeys(block["links"]):
            ids = html.statements.get(link, [])
            if len(ids) != 1:
                continue
            j = html.blocks[ids[0]]["order"]
            label = paragraphs[j]["label"]
            original = p.get("original", p["text"])
            if j <= i or not re.fullmatch(r"(?:Theorem|Lemma) [\d.]+", label):
                continue
            pattern = re.escape(label).replace(r"\ ", r"\s+") + r"(?!\d|\.\d)"
            marked, count = re.subn(pattern, r"<mark>\g<0></mark>", original)
            if count == 1 and len(original) < 4000:
                book["forward"].append(dict(paper=name, source=i, target=j, label=label,
                                            anchor=link, original=marked))


def verify():
    reader = (CACHE / "logistic/reader.js").read_text()
    book = json.loads(reader.split("=", 1)[1].strip().rstrip(";"))
    book.update(forward=[], counts={})
    for split in ["test", "train"]:
        inputs = {}
        for path in sorted((CACHE / "logistic/download").glob(f"{split}-*.xz")):
            with lzma.open(path) as f:
                inputs.update(json.load(f))
        grouped = defaultdict(list)
        with (RESULTS / f"{split}.csv").open() as f:
            for i, row in enumerate(csv.DictReader(f)):
                for key in ("source", "target", "start", "end"):
                    row[key] = int(row[key])
                grouped[row["paper"]].append((i, row))
        if not grouped or set(grouped) != set(inputs):
            raise ValueError(f"{split}: missing or unexpected papers")
        for name, rows in grouped.items():
            html = Blocks(CACHE / f"{name}.html")
            texts, spans = inputs[name]
            if spans != [[r["source"], r["start"], r["end"]] for _, r in rows]:
                raise ValueError(f"{name}: span mismatch")
            if split == "test":
                annotate(book, name, html, texts)
            for i, row in rows:
                s, t = row["source"], row["target"]
                a, b = row["start"], row["end"]
                src = html.blocks[row["source_id"]]
                tgt = html.blocks[row["target_id"]]
                anchor = tgt["statement"]
                if not (0 <= t < s < len(texts) and src["order"] == s and tgt["order"] == t
                        and anchor in src["links"] and html.statements[anchor] == [row["target_id"]]):
                    raise ValueError(f"{split} case {i+1}: invalid link, direction or paragraph")
                query = texts[s][a:b]
                if not (0 <= a < b <= len(texts[s]) and hashlib.sha256(query.encode()).hexdigest() == row["query_hash"]):
                    raise ValueError(f"{split} case {i+1}: invalid span or masked text")
                if split == "test":
                    case = book["cases"][i]
                    paragraphs = book["papers"][name]["paragraphs"]
                    if not (all(case[k] == v for k, v in row.items()) and case["raw"] == query
                            and paragraphs[t]["label"] == row["label"]):
                        raise ValueError(f"Test case {i+1}: reader mismatch")
                    case["anchor"] = anchor
        book["counts"][split] = sum(map(len, grouped.values()))
        print(split, book["counts"][split], "verified references in", len(grouped), "papers")
    if not book["forward"] or book["counts"]["test"] != len(book["cases"]):
        raise ValueError("Missing examples")
    return book


if __name__ == "__main__":
    data = verify()
    print(len(data["forward"]), "illustrative forward links")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    encoded = base64.b64encode(gzip.compress(payload, mtime=0)).decode()
    template = Path(__file__).with_name("inspector.html").read_text()
    (RESULTS / "inspector.html").write_text(template.replace("__PAYLOAD__", encoded))
