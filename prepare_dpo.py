"""Step 3a: build preference pairs for DPO from PsychoCounsel-Preference.

Dataset: Psychotherapy-LLM/PsychoCounsel-Preference (arXiv 2502.19731), CC BY-NC 4.0.
The data is downloaded here, never committed. Please credit the authors.
"""
import json
import random
from pathlib import Path

from datasets import load_dataset

N_TRAIN, N_VAL = 3000, 100
MAX_WORDS = 130  # keeps replies short, like the SFT replies, and fits a 4GB card


def text_of(value):
    """The dataset may store a reply as text or as a list of chat messages."""
    if isinstance(value, list):
        value = value[-1]
    if isinstance(value, dict):
        value = value.get("content", "")
    return str(value).strip()


def words(text):
    return len(text.split())


def mean_rating(row, columns):
    values = [row[c] for c in columns if isinstance(row[c], (int, float))]
    return sum(values) / len(values) if values else None


def build_pairs(rows, columns):
    low = {c: c.lower() for c in columns}
    skip = {"chosen", "rejected", "chosen_model", "rejected_model"}
    chosen_cols = [c for c in columns if "chosen" in low[c] and low[c] not in skip]
    rejected_cols = [c for c in columns if "rejected" in low[c] and low[c] not in skip]
    safety_cols = [c for c in chosen_cols if "safety" in low[c]]
    use_ratings = bool(chosen_cols) and bool(rejected_cols)
    print("Rating columns found:", use_ratings, chosen_cols[:3], "...")

    stages = {"all pairs": len(rows)}
    pairs = []
    for row in rows:
        question, chosen, rejected = text_of(row["question"]), text_of(row["chosen"]), text_of(row["rejected"])
        if not question or not chosen or not rejected or chosen == rejected:
            continue
        if max(words(question), words(chosen), words(rejected)) > MAX_WORDS:
            continue
        if use_ratings:
            c, r = mean_rating(row, chosen_cols), mean_rating(row, rejected_cols)
            if c is None or r is None or c - r < 1.0:
                continue  # keep only clear differences
            if safety_cols and mean_rating(row, safety_cols) < 4:
                continue
        pairs.append({
            "prompt": [{"role": "user", "content": question}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
        })
    stages["after filters"] = len(pairs)
    return pairs, stages


def main():
    data = load_dataset("Psychotherapy-LLM/PsychoCounsel-Preference", split="train")
    columns = data.column_names
    print("Columns:", columns)
    print("First row:", json.dumps({k: data[0][k] for k in columns}, default=str)[:1200])

    pairs, stages = build_pairs(data, columns)
    print(stages)
    if len(pairs) < 500:
        raise SystemExit("Fewer than 500 pairs left. Send me the printout above and I will adjust the filters.")

    random.Random(42).shuffle(pairs)
    val, train = pairs[:N_VAL], pairs[N_VAL:N_VAL + N_TRAIN]
    avg = lambda key, items: sum(words(p[key][0]["content"]) for p in items) / len(items)
    print(f"Average words, chosen {avg('chosen', train):.0f}, rejected {avg('rejected', train):.0f}")

    Path("data").mkdir(exist_ok=True)
    for name, items in [("dpo_train.jsonl", train), ("dpo_val.jsonl", val)]:
        with open(Path("data") / name, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Saved {len(items)} pairs to data/{name}")

    print("\nThree examples:")
    for p in train[:3]:
        print("MESSAGE :", p["prompt"][0]["content"])
        print("CHOSEN  :", p["chosen"][0]["content"])
        print("REJECTED:", p["rejected"][0]["content"], "\n")


if __name__ == "__main__":
    main()
