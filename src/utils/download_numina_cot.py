#!/usr/bin/env python3
"""
Download NuminaMath-CoT (AI-MO/NuminaMath-CoT) and produce train/test JSONL.

Output:
  src/data/numina_cot_5k_train.jsonl  (5000 rows)
  src/data/numina_cot_5k_test.jsonl   (1000 rows)

JSONL schema: {"instruction": <problem>, "response": <solution>}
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
    parser = argparse.ArgumentParser(description="Download NuminaMath-CoT to JSONL")
    parser.add_argument("--train-n", type=int, default=5000)
    parser.add_argument("--test-n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repo", type=str, default="AI-MO/NuminaMath-CoT")
    parser.add_argument("--preview", type=int, default=2)
    args = parser.parse_args()

    require_hf_datasets()
    from datasets import load_dataset

    print(f"Loading {args.repo} ...")
    # Use streaming-friendly indices
    try:
        train_ds = load_dataset(args.repo, split="train")
        print(f"train pool: {len(train_ds)}")
    except Exception:
        train_ds = load_dataset(args.repo, split="train", streaming=True)
        print("loaded streaming train split")

    rng = random.Random(args.seed)
    total_needed = args.train_n + args.test_n

    rows = []
    if hasattr(train_ds, "__len__"):
        idxs = list(range(len(train_ds)))
        rng.shuffle(idxs)
        for i in idxs:
            if len(rows) >= total_needed:
                break
            item = train_ds[int(i)]
            problem = item.get("problem") or item.get("question") or ""
            solution = item.get("solution") or item.get("answer") or ""
            if problem and solution:
                rows.append({"instruction": problem, "response": solution})
    else:
        # streaming fallback - reservoir sampling
        pool = []
        for i, item in enumerate(train_ds):
            problem = item.get("problem") or item.get("question") or ""
            solution = item.get("solution") or item.get("answer") or ""
            if not (problem and solution):
                continue
            if len(pool) < total_needed:
                pool.append({"instruction": problem, "response": solution})
            else:
                j = rng.randint(0, i)
                if j < total_needed:
                    pool[j] = {"instruction": problem, "response": solution}
            if i > 500_000:
                break
        rows = pool

    if len(rows) < total_needed:
        print(f"Warning: only obtained {len(rows)} rows (wanted {total_needed})")

    train_rows = rows[: args.train_n]
    test_rows = rows[args.train_n : args.train_n + args.test_n]

    out_dir = get_output_data_dir()
    train_path = write_jsonl(out_dir / "numina_cot_5k_train.jsonl", train_rows)
    test_path = write_jsonl(out_dir / "numina_cot_5k_test.jsonl", test_rows)
    print(f"Saved {len(train_rows)} train rows to {train_path} ({human_mb(train_path.stat().st_size)})")
    print(f"Saved {len(test_rows)} test rows to {test_path} ({human_mb(test_path.stat().st_size)})")
    if args.preview:
        print_preview(train_rows, n=args.preview)
    print("done")


if __name__ == "__main__":
    main()
