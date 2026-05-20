#!/usr/bin/env python3
"""
Download MMLU-Pro (TIGER-Lab/MMLU-Pro) and group by category into src/data/mmlu_pro/<category>_converted.jsonl.

Categories required (14): biology, business, chemistry, computer_science, economics, engineering,
health, history, law, math, other, philosophy, physics, psychology.

JSONL schema per row: {"instruction": <formatted MC question>, "response": "<letter>. <choice>", "category": str}
"""
import argparse

from download_common import (
    get_output_data_dir,
    human_mb,
    print_preview,
    require_hf_datasets,
    write_jsonl,
)


REQUIRED_CATEGORIES = [
    "biology", "business", "chemistry", "computer_science", "economics",
    "engineering", "health", "history", "law", "math", "other",
    "philosophy", "physics", "psychology",
]


def format_item(item):
    question = item.get("question", "")
    options = item.get("options") or []
    answer = item.get("answer")  # this is the letter, e.g. "A"
    answer_index = item.get("answer_index")
    category = item.get("category", "")

    if not options:
        return None

    labels = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]
    options_text = "\n".join(f"{labels[i]}. {opt}" for i, opt in enumerate(options))
    letters = ", ".join(labels[: len(options)])
    instruction = (
        f"The following is a multiple choice question about {category}. "
        "Please select the correct answer.\n\n"
        f"Question: {question}\n\n"
        f"Options:\n{options_text}\n\n"
        f"Please choose the correct answer from {letters}."
    )

    # Determine correct index
    correct_idx = None
    if isinstance(answer_index, int) and 0 <= answer_index < len(options):
        correct_idx = answer_index
    elif isinstance(answer, str) and len(answer) > 0:
        letter = answer.strip().upper()[0]
        if letter in labels:
            li = labels.index(letter)
            if li < len(options):
                correct_idx = li
    if correct_idx is None:
        return None
    response = f"{labels[correct_idx]}. {options[correct_idx]}"
    return {"instruction": instruction, "response": response, "category": category}


def main():
    parser = argparse.ArgumentParser(description="Download MMLU-Pro into per-category JSONL")
    parser.add_argument("--preview", type=int, default=1)
    args = parser.parse_args()

    require_hf_datasets()
    from datasets import load_dataset

    print("Loading TIGER-Lab/MMLU-Pro split=test ...")
    test_ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    print(f"test pool size: {len(test_ds)}")

    out_dir = get_output_data_dir() / "mmlu_pro"
    out_dir.mkdir(parents=True, exist_ok=True)

    by_cat = {c: [] for c in REQUIRED_CATEGORIES}
    other_cats_seen = {}
    for item in test_ds:
        formatted = format_item(item)
        if formatted is None:
            continue
        cat = formatted["category"]
        cat_norm = cat.lower().replace(" ", "_") if isinstance(cat, str) else "other"
        if cat_norm in by_cat:
            by_cat[cat_norm].append(formatted)
        else:
            other_cats_seen[cat_norm] = other_cats_seen.get(cat_norm, 0) + 1

    if other_cats_seen:
        print(f"Note: encountered categories not in required list: {other_cats_seen}")

    for cat, rows in by_cat.items():
        path = write_jsonl(out_dir / f"{cat}_converted.jsonl", rows)
        try:
            sz = human_mb(path.stat().st_size)
        except Exception:
            sz = "n/a"
        print(f"  {cat}: {len(rows)} rows ({sz}) -> {path}")
        if args.preview and rows:
            print_preview(rows, n=args.preview, instruction_chars=80, response_chars=60)
    print("done")


if __name__ == "__main__":
    main()
