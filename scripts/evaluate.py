"""Evaluate the five attention methods on the cached test scores."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path("results")
TEST = Path("data/test.jsonl")
METHODS = ("top5", "coverage", "lr_top5", "lr_coverage", "lr_mixed")


def evaluate(folder, rows, digest):
    with np.load(RESULTS / "weights" / f"{folder.name}.npz") as f:
        w = dict(f)
    batches = []
    for start in range(0, len(rows), 100):
        with np.load(folder / "test" / f"{start:04}.npz") as f:
            assert f["input_sha256"] == digest and f["split"] == "test" and f["start"] == start
            assert str(f["model"]).split("/")[-1] == folder.name
            assert np.array_equal(w["heads"], np.column_stack((f["layer"], f["head"])))
            assert list(zip(f["arxiv_id"], f["example"], f["source"], f["target"])) == rows[start:start+100]
            offsets = f["offsets"]
            x = np.column_stack((f["top5"], f["coverage"]))
            assert np.array_equal(offsets, np.cumsum([0, *f["source"]]))
            assert offsets[-1] == len(x) and np.isfinite(x).all()

        # Each reference has its own candidate set. Ties go to the first paragraph.
        def pick(scores):
            return np.array([scores[a:b].argmax(axis=0) for a, b in zip(offsets, offsets[1:])])

        individual = pick(x)
        x -= w["mean"]
        x /= w["scale"]
        top5, coverage = np.hsplit(x, 2)
        # Logistic probabilities and their logits have identical rankings.
        regressions = [pick(features @ w[key] + w[key + "_intercept"])
                       for key, features in (("top5", top5), ("coverage", coverage), ("mixed", x))]
        batches.append(np.column_stack([individual, *regressions]))

    picks = np.vstack(batches)
    targets = np.array([row[3] for row in rows])
    # Select each best head once on the full test split, including for distance breakdowns.
    hits = (picks[:, :-3] == targets[:, None]).sum(axis=0)
    best = hits.reshape(2, -1).argmax(axis=1)
    columns = [best[0], len(w["heads"]) + best[1], -3, -2, -1]
    return picks[:, columns], w["heads"][best]


def main(scores):
    with TEST.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with TEST.open(encoding="utf-8") as papers:
        rows = [(p["arxiv_id"], i, e["source"], e["target"])
                for p in map(json.loads, papers) for i, e in enumerate(p["examples"])]
    assert len(rows) == 2000
    targets = np.array([r[3] for r in rows])
    bins = np.digitize([r[2] - r[3] for r in rows], [2, 6, 21])
    predictions = [dict(arxiv_id=a, example=i, source=s, target=t, predictions={}) for a, i, s, t in rows]
    overall, distances = [], []
    weights = sorted((RESULTS / "weights").glob("*.npz"))
    if len(weights) != 9:
        raise ValueError("Expected nine model files in results/weights")
    for path in weights:
        model = path.stem
        picks, heads = evaluate(scores / model, rows, digest)
        for record, choices in zip(predictions, picks, strict=True):
            record["predictions"][model] = dict(zip(METHODS, choices.tolist()))
        for i, method in enumerate(METHODS):
            key = [model, method, *(heads[i] if i < 2 else ("", ""))]
            hits = picks[:, i] == targets
            overall.append([*key, hits.sum(), len(hits), f"{100 * hits.mean():.2f}"])
            for j, label in enumerate(("1", "2-5", "6-20", "21+")):
                group = hits[bins == j]
                distances.append([label, *key, group.sum(), len(group), f"{100 * group.mean():.2f}"])

    header = ["model", "method", "layer", "head", "correct", "total", "accuracy_pct"]
    for filename, columns, records in [("accuracy", header, overall),
                                       ("accuracy_by_distance", ["distance", *header], distances)]:
        with (RESULTS / f"{filename}.csv").open("w", newline="") as out:
            csv.writer(out, lineterminator="\n").writerows([columns, *records])
    with (RESULTS / "predictions.jsonl").open("w") as out:
        for record in predictions:
            print(json.dumps(record, separators=(",", ":")), file=out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
