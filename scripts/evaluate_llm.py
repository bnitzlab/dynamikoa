"""Score saved Haiku replies offline, or use --run for a paid OpenRouter run."""

import argparse
import csv
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "anthropic/claude-haiku-5.5"
PREDICTIONS = Path("results/llm_structured_predictions.jsonl")
ACCURACY = Path("results/llm_structured_accuracy.csv")
OUTPUT = "Return only the paragraph ID as JSON."
SYSTEM = f"""You are assisting a reader in understanding a scientific paper.

The reader has highlighted a passage marked by <selection> tags.

Which earlier paragraph would be most helpful for the reader
to revisit in order to understand the highlighted passage?

{OUTPUT}"""


def examples(split):
    with open(f"data/{split}.jsonl", encoding="utf-8") as papers:
        for paper in map(json.loads, papers):
            paragraphs = paper["paragraphs"]
            assert all(p["id"] == i for i, p in enumerate(paragraphs))
            for i, e in enumerate(paper["examples"]):
                source = e["source"]
                start, end = e["sentence_span"]
                text = paragraphs[source]["text"]
                assert text[start:end] == e["original"] and 0 <= e["target"] < source
                earlier = [f"{p['id']}. {p['text']}" for p in paragraphs[:source]]
                passage = text[:start] + f"<selection>{e['masked']}</selection>"
                user = "\n\n".join([*earlier, passage, OUTPUT])
                meta = dict(arxiv_id=paper["arxiv_id"], example=i, source=source, target=e["target"])
                yield paper["category"], meta, user


def id_pattern(source):
    # Encode 0 through source - 1 as complete decades and a final partial decade.
    assert 1 <= source < 200  # The largest source in the test set is 145.
    tens, tail = divmod(source, 10)
    parts = [f"[0-{min(source, 10) - 1}]"]
    if tens >= 2:
        parts.append(f"[1-{min(tens, 10) - 1}][0-9]")
    if tens > 10:
        parts.append(f"1[0-{tens - 11}][0-9]")
    if tens and tail:
        parts.append(f"{tens}[0-{tail - 1}]")
    return "^(" + "|".join(parts) + ")$"


def prediction(reply, source):
    try:
        obj = json.loads(reply)
    except ValueError:
        return None
    if isinstance(obj, dict) and set(obj) == {"id"} and isinstance(obj["id"], str):
        if re.fullmatch(id_pattern(source), obj["id"]):
            return int(obj["id"])
    return None


def predict(case):
    _, meta, user = case
    schema = {"type": "object", "required": ["id"], "additionalProperties": False,
              "properties": {"id": {"type": "string", "pattern": id_pattern(meta["source"])}}}
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "selection", "strict": True, "schema": schema}},
        "max_tokens": 32, "reasoning": {"enabled": False},
        "provider": {"only": ["anthropic"], "allow_fallbacks": False, "require_parameters": True,
                     "max_price": {"prompt": 0.10, "completion": 0.50, "request": 0}},
    }
    headers = {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
               "Content-Type": "application/json"}
    request = Request("https://openrouter.ai/api/v1/chat/completions",
                      json.dumps(body, ensure_ascii=False).encode(), headers)
    for attempt in range(3):
        try:
            with urlopen(request, timeout=90) as response:
                data = json.load(response)
            break
        except (URLError, TimeoutError) as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code != 429 and error.code < 500):
                raise
            time.sleep(2 ** (attempt + 1))

    choice, usage = data["choices"][0], data["usage"]
    reply = (choice["message"]["content"] or "").strip()
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    if data["model"] != MODEL or data["provider"] != "Anthropic" or reasoning:
        raise ValueError("Unexpected model, provider or reasoning usage")
    return dict(**meta, prediction=prediction(reply, meta["source"]), reply=reply,
                model=MODEL, provider=data["provider"], finish=choice["finish_reason"],
                prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
                reasoning_tokens=reasoning, cost=usage["cost"])


def run(cases):
    seen = set()
    for case in examples("train"):
        category = case[0]
        if category not in seen:
            row = predict(case)
            if row["finish"] != "stop" or row["prediction"] is None:
                raise ValueError(f"Smoke test failed for {category}")
            seen.add(category)
            if len(seen) == 5:
                break
    assert len(seen) == 5
    rows = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for start in range(0, len(cases), 12):
            rows.extend(pool.map(predict, cases[start:start + 12]))
    with PREDICTIONS.open("w") as out:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Call OpenRouter and replace saved results")
    args = parser.parse_args()
    cases = list(examples("test"))
    assert len(cases) == 2000
    if args.run:
        run(cases)

    groups = {k: [] for k in ("overall", "1", "2-5", "6-20", "21+")}
    with PREDICTIONS.open() as predictions:
        for (_, meta, _), row in zip(cases, map(json.loads, predictions), strict=True):
            assert row["model"] == MODEL and row["provider"] == "Anthropic" and not row["reasoning_tokens"]
            assert all(row[k] == v for k, v in meta.items())
            pick = prediction(row["reply"], meta["source"])
            assert pick == row["prediction"]
            distance = meta["source"] - meta["target"]
            label = "1" if distance == 1 else "2-5" if distance <= 5 else "6-20" if distance <= 20 else "21+"
            hit = None if pick is None else pick == meta["target"]
            groups["overall"].append(hit)
            groups[label].append(hit)

    with ACCURACY.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["model", "distance", "correct", "invalid", "total", "accuracy_pct"])
        for label, hits in groups.items():
            correct = hits.count(True)
            writer.writerow([MODEL, label, correct, hits.count(None), len(hits), f"{100 * correct / len(hits):.2f}"])


if __name__ == "__main__":
    main()
