"""Evaluate the five non-LLM citation recovery baselines."""

import csv
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

RESULTS = Path("results")


def tokens(text):
    return re.findall(r"\\[a-z]+|\w+|[=<>+*/^-]", text.lower())


def bm25(paragraphs, query):
    docs = [Counter(tokens(p["text"])) for p in paragraphs]
    avg_len = max(1, sum(doc.total() for doc in docs) / len(docs))
    idf = {}
    for term in sorted(set(tokens(query))):
        frequency = sum(term in doc for doc in docs)
        idf[term] = math.log((len(docs) + 1) / (frequency + 0.5))

    def score(i):
        doc = docs[i]
        norm = 1.5 * (0.25 + 0.75 * doc.total() / avg_len)
        return sum(weight * 2.5 * doc[t] / (doc[t] + norm)
                   for t, weight in idf.items() if t in doc)

    return max(range(len(docs)), key=score)


def main():
    rng = random.Random(42)
    records = []
    with open("data/test.jsonl", encoding="utf-8") as papers:
        for paper in map(json.loads, papers):
            for i, example in enumerate(paper["examples"]):
                source = example["source"]
                earlier = paper["paragraphs"][:source]
                numbered = [p["id"] for p in earlier if p["is_numbered_statement"]]
                picks = {
                    "uniform_random": rng.randrange(source),
                    "previous_paragraph": source - 1,
                    "random_numbered_statement": rng.choice(numbered),
                    "nearest_numbered_statement": numbered[-1],
                    "bm25": bm25(earlier, example["masked"]),
                }
                records.append(dict(arxiv_id=paper["arxiv_id"], example=i, source=source,
                                    target=example["target"], predictions=picks))

    assert len(records) == 2000
    with (RESULTS / "baseline_predictions.jsonl").open("w") as out:
        for record in records:
            print(json.dumps(record, separators=(",", ":")), file=out)
    with (RESULTS / "baseline_accuracy.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["method", "correct", "total", "accuracy_pct"])
        for method in records[0]["predictions"]:
            correct = sum(r["predictions"][method] == r["target"] for r in records)
            writer.writerow([method, correct, len(records), f"{100 * correct / len(records):.2f}"])


if __name__ == "__main__":
    main()
