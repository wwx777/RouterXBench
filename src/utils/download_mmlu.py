#!/usr/bin/env python3
"""
Download MMLU (cais/mmlu, config "all") and export train/test JSONL under src/data/.

Output:
  src/data/mmlu_train.jsonl  (5k samples by default from auxiliary_train, shuffled with seed=42)
  src/data/mmlu_test.jsonl   (1k samples by default from test, shuffled with seed=42)

JSONL schema: {"instruction": <formatted MC question>, "response": "<letter>. <choice>"}
"""
import argparse
import random
import sys

from download_common import (
    get_output_data_dir,
    human_mb,
    print_preview,
    require_hf_datasets,
    write_jsonl,
)


def format_item(item):
    question = item.get("question", "")
    choices = item.get("choices", [])
    answer_idx = item.get("answer")
    subject = item.get("subject", "")
    if not choices or answer_idx is None:
        return None
    if not (0 <= int(answer_idx) < len(choices)):
        return None
    labels = ["A", "B", "C", "D", "E", "F", "G", "H"]
    options_text = "\n".join(f"{labels[i]}. {c}" for i, c in enumerate(choices))
    letters = ", ".join(labels[: len(choices)])
    instruction = (
        f"The following is a multiple choice question about {subject}. "
        "Please select the correct answer.\n\n"
        f"Question: {question}\n\n"
        f"Options:\n{options_text}\n\n"
        f"Please choose the correct answer from {letters}."
    )
    response = f"{labels[int(answer_idx)]}. {choices[int(answer_idx)]}"
    return {"instruction": instruction, "response": response, "subject": subject}


def sample_split(dataset, n, seed=42):
    idxs = list(range(len(dataset)))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    n = min(n, len(idxs))
    rows = []
    for i in idxs[:n]:
        formatted = format_item(dataset[int(i)])
        if formatted is not None:
            rows.append(formatted)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Download MMLU to JSONL")
    parser.add_argument("--train-n", type=int, default=5000)
    parser.add_argument("--test-n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview", type=int, default=2)
    args = parser.parse_args()

    require_hf_datasets()
    from datasets import load_dataset

    print("Loading cais/mmlu config=all split=auxiliary_train ...")
    try:
        train_ds = load_dataset("cais/mmlu", "all", split="auxiliary_train")
    except Exception as e:
        print(f"auxiliary_train not available ({e}); falling back to dev+validation")
        from datasets import concatenate_datasets
        dev_ds = load_dataset("cais/mmlu", "all", split="dev")
        val_ds = load_dataset("cais/mmlu", "all", split="validation")
        train_ds = concatenate_datasets([dev_ds, val_ds])

    print(f"train pool size: {len(train_ds)}")
    print("Loading cais/mmlu config=all split=test ...")
    test_ds = load_dataset("cais/mmlu", "all", split="test")
    print(f"test pool size: {len(test_ds)}")

    train_rows = sample_split(train_ds, args.train_n, seed=args.seed)
    test_rows = sample_split(test_ds, args.test_n, seed=args.seed)

    out_dir = get_output_data_dir()
    train_path = write_jsonl(out_dir / "mmlu_train.jsonl", train_rows)
    test_path = write_jsonl(out_dir / "mmlu_test.jsonl", test_rows)

    print(f"Saved {len(train_rows)} train rows to {train_path} ({human_mb(train_path.stat().st_size)})")
    print(f"Saved {len(test_rows)} test rows to {test_path} ({human_mb(test_path.stat().st_size)})")
    if args.preview:
        print_preview(train_rows, n=args.preview)
    print(f"saved_jsonl={train_path} rows={len(train_rows)}")
    print(f"saved_jsonl={test_path} rows={len(test_rows)}")
    print("done")


if __name__ == "__main__":
    main()
