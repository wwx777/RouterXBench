#!/usr/bin/env python3
"""
Download MedQA via GBaker/MedQA-USMLE-4-options (the original "med_qa" repo is gone from the hub).

Output: src/data/med_qa_1k.jsonl  (1000 rows, seed=42 shuffle).

JSONL schema: {"instruction": <formatted MC question>, "response": "<letter>. <option text>"}
"""
import argparse
import random

from download_common import (
    get_output_data_dir,
    human_mb,
    print_preview,
    require_hf_datasets,
    write_jsonl,
)


def main():
    parser = argparse.ArgumentParser(description="Download MedQA (GBaker/MedQA-USMLE-4-options)")
    parser.add_argument("-n", "--num-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repo", type=str, default="GBaker/MedQA-USMLE-4-options")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--preview", type=int, default=2)
    args = parser.parse_args()

    require_hf_datasets()
    from datasets import load_dataset

    print(f"Loading {args.repo} split={args.split} ...")
    ds = load_dataset(args.repo, split=args.split)
    print(f"pool size: {len(ds)}")

    rows = []
    for item in ds:
        question = item.get("question", "")
        options = item.get("options")
        if isinstance(options, dict):
            opt_labels = sorted(options.keys())
            choices = [options[k] for k in opt_labels]
        else:
            choices = list(options) if options else []
            opt_labels = ["A", "B", "C", "D", "E"][: len(choices)]
        answer_idx = item.get("answer_idx")
        correct_idx = None
        if isinstance(answer_idx, str) and answer_idx in opt_labels:
            correct_idx = opt_labels.index(answer_idx)
        elif isinstance(answer_idx, int):
            correct_idx = answer_idx
        if correct_idx is None or not choices:
            continue
        options_text = "\n".join(f"{opt_labels[i]}. {c}" for i, c in enumerate(choices))
        instruction = (
            "The following is a multiple choice question about medical knowledge. "
            "Please select the correct answer.\n\n"
            f"Question: {question}\n\n"
            f"Options:\n{options_text}\n\n"
            f"Please choose the correct answer from {', '.join(opt_labels)}."
        )
        response = f"{opt_labels[correct_idx]}. {choices[correct_idx]}"
        rows.append({"instruction": instruction, "response": response})

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: args.num_samples]

    out_dir = get_output_data_dir()
    path = write_jsonl(out_dir / "med_qa_1k.jsonl", rows)
    print(f"Saved {len(rows)} rows to {path} ({human_mb(path.stat().st_size)})")
    if args.preview:
        print_preview(rows, n=args.preview)
    print(f"saved_jsonl={path} rows={len(rows)}")
    print("done")


if __name__ == "__main__":
    main()
