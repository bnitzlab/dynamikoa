"""Fit the 384-head scorer. Use --compare to also refit the previous feature sets."""
import argparse
import csv
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/logistic"
CACHE = ROOT / ".arxiv/logistic/download"
MODEL = json.loads((RESULTS / "weights.json").read_text())
FEATURES = {
    "heads": slice(384),
    "heads + coverage": slice(385),
    "heads + distance": [*range(384), 385],
    "heads + coverage + distance": slice(386),
}


def load(split, compare=False):
    with (RESULTS / f"{split}.csv").open() as f:
        rows = list(csv.DictReader(f))
    lengths = np.array([int(r["source"]) for r in rows])
    papers = np.array([r["paper"] for r in rows])
    x = np.empty((lengths.sum(), 386 if compare else 384))
    offset = case = 0
    for path in sorted(CACHE.glob(f"{split}-*.npz")):
        archive = path.with_suffix(".xz").read_bytes()
        with np.load(path) as arrays:
            assert arrays["revision"] == MODEL["revision"]
            assert arrays["digest"] == hashlib.sha256(archive).hexdigest()
            for paper, (texts, spans) in json.loads(lzma.decompress(archive)).items():
                start = offset
                for source, a, b in spans:
                    row = rows[case]
                    assert paper == papers[case] and source == lengths[case]
                    assert (a, b) == (int(row["start"]), int(row["end"]))
                    assert hashlib.sha256(texts[source][a:b].encode()).hexdigest() == row["query_hash"]
                    if compare:
                        x[offset:offset + source, -1] = np.log2(1 + np.arange(source, 0, -1))
                    offset += source
                    case += 1
                width = 385 if compare else 384
                x[start:offset, :width] = arrays[paper][:, :width]
    assert case == len(rows) and offset == len(x)
    return x, papers, lengths, np.array([int(r["target"]) for r in rows])


def predict(scores, lengths):
    picks, gaps = [], []
    for values in np.split(scores, lengths.cumsum()[:-1]):
        pick = values.argmax()
        runner = np.partition(values, -2)[-2] if len(values) > 1 else 0
        picks.append(pick)
        gaps.append((values[pick] - runner) / values[pick])
    return np.array(picks), np.array(gaps)


def fit(compare=False):
    x, train_papers, sizes, targets = load("train", compare)
    y = np.zeros(len(x))
    y[sizes.cumsum() - sizes + targets] = 1
    scaler = StandardScaler(copy=False)
    x = scaler.fit_transform(x)
    np.testing.assert_allclose(scaler.mean_, MODEL['mean'][:x.shape[1]], atol=1e-10)
    np.testing.assert_allclose(scaler.scale_, MODEL['scale'][:x.shape[1]], atol=1e-10)
    test, papers, lengths, truth = load("test", compare)
    assert set(papers).isdisjoint(train_papers)
    test = scaler.transform(test)
    predictions = {}
    for name, cols in FEATURES.items():
        if name != "heads" and not compare:
            continue
        clf = LogisticRegression(C=MODEL["c"], solver="lbfgs", tol=1e-7, max_iter=1000)
        clf.fit(x[:, cols], y)
        assert clf.n_iter_[0] < clf.max_iter
        scores = clf.predict_proba(test[:, cols])[:, 1]
        predictions[name] = predict(scores, lengths)
        if name == "heads":
            weights = dict(columns=MODEL["columns"][:384], revision=MODEL["revision"],
                           c=MODEL["c"], mean=scaler.mean_[:384].tolist(),
                           scale=scaler.scale_[:384].tolist(), coef=clf.coef_[0].tolist(),
                           intercept=clf.intercept_[0], queries=len(sizes), candidates=len(y))
            picks, gaps = predictions[name]
            winners = scores[lengths.cumsum() - lengths + picks]
        print(name, "fit in", clf.n_iter_[0], "iterations", flush=True)
    if compare:
        verify_original(predictions)
    (RESULTS / "heads-weights.json").write_text(json.dumps(weights, separators=(",", ":")) + "\n")
    with (RESULTS / "heads-predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "paper", "pick", "score", "gap", "correct", "distance"])
        for i, pick in enumerate(picks):
            writer.writerow([i+1, papers[i], pick, winners[i], gaps[i], int(pick == truth[i]),
                             lengths[i] - truth[i]])
    return predictions, papers, lengths, truth


def verify_original(predictions):
    with (RESULTS / "predictions.csv").open() as f:
        original = [r for r in csv.DictReader(f) if r["method"] == "Logistic gap"]
    picks, gaps = predictions["heads + coverage + distance"]
    np.testing.assert_array_equal(picks, [int(r["pick"]) for r in original])
    # LBFGS convergence can vary slightly by BLAS implementation. Check the
    # selected sets at each reporting threshold against the saved model.
    saved = np.array([float(r["confidence"]) for r in original])
    for k in (40, 120, 200):
        assert set(np.argsort(-gaps)[:k]) == set(np.argsort(-saved)[:k])
    print("Largest change in refitted confidence:", abs(gaps - saved).max())


def precision(hit, gaps, counts, fraction):
    """Rank per resample and give tied cases proportional credit at the cutoff."""
    order = np.argsort(-gaps)
    starts = np.r_[0, np.flatnonzero(np.diff(gaps[order])) + 1]
    weights = counts[:, order]
    total = np.add.reduceat(weights, starts, axis=1)
    right = np.add.reduceat(weights * hit[order], starts, axis=1)
    k = np.floor(fraction * weights.sum(axis=1) + 0.5).astype(int)
    remaining = k[:, None] - total.cumsum(axis=1) + total
    share = np.clip(remaining / np.maximum(total, 1), 0, 1)
    return (share * right).sum(axis=1) / k


def summarize(predictions, papers, lengths, truth):
    # Resample whole papers in pairs, reranking each model within each draw.
    ids, indices = np.unique(papers, return_inverse=True)
    rng = np.random.default_rng(20261218)
    draws = rng.integers(len(ids), size=(10000, len(ids)))
    weights = np.array([np.bincount(row, minlength=len(ids)) for row in draws])
    estimates = {}
    rows = []
    far = lengths - truth >= 21
    for name, (picks, gaps) in predictions.items():
        hit = picks == truth
        counts = np.ones((1, len(hit)), dtype=int)
        hits = [precision(hit, gaps, counts, f)[0] * round(len(hit)*f) for f in (.1, .3, .5, 1)]
        estimates[name] = np.concatenate([
            precision(hit, gaps, w[:, indices], .3) for w in np.split(weights, 20)
        ])
        low, high = np.percentile(estimates[name] - estimates["heads"], [2.5, 97.5])
        rows.append([name, MODEL["c"], len(hit), *np.round(hits, 6), far.sum(), hit[far].sum(),
                     round(low, 6), round(high, 6)])
        print(rows[-1])
    with (RESULTS / "ablation.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["features", "C", "total", "hits10", "hits30", "hits50", "hits100",
                         "distant", "distant_hits", "delta30_vs_heads_low", "delta30_vs_heads_high"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Also regenerate ablation.csv")
    args = parser.parse_args()
    results = fit(args.compare)
    if args.compare:
        summarize(*results)
