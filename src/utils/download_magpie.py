#!/usr/bin/env python3
"""
Download Magpie (Magpie-Align/Magpie-Pro-300K-Filtered) and produce train/test JSONL.

Output:
  src/data/magpie_5k_train.jsonl  (5000 rows)
  src/data/magpie_5k_test.jsonl   (1000 rows)

JSONL schema: {"instruction": ..., "response": ...}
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


def extract_instr_resp(item):
    """
    Magpie-Pro-300K-Filtered rows usually have 'instruction' and 'response' fields directly.
    Fall back to conversation parsing if needed.
    """
    if isinstance(item, dict):
        if "instruction" in item and "response" in item and item["instruction"] and item["response"]:
            return {"instruction": item["instruction"], "response": item["response"]}
        # Sharegpt-style conversations
        conv = item.get("conversations") or item.get("messages")
        if conv:
            user_msg = None
            asst_msg = None
            for turn in conv:
                role = turn.get("role") or turn.get("from")
                content = turn.get("content") or turn.get("value")
                if role in ("user", "human") and user_msg is None:
                    user_msg = content
                elif role in ("assistant", "gpt") and user_msg is not None and asst_msg is None:
                    asst_msg = content
                    break
            if user_msg and asst_msg:
                return {"instruction": user_msg, "response": asst_msg}
    return None


def main():
    parser = argparse.ArgumentParser(description="Download Magpie to JSONL")
    parser.add_argument("--train-n", type=int, default=5000)
    parser.add_argument("--test-n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--repo",
        type=str,
        default="Magpie-Align/Magpie-Pro-300K-Filtered",
        help="HF dataset repo id"
    )
    parser.add_argument("--preview", type=int, default=2)
    args = parser.parse_args()

    require_hf_datasets()
    from datasets import load_dataset

    print(f"Loading {args.repo} split=train ...")
    ds = load_dataset(args.repo, split="train")
    print(f"pool size: {len(ds)}")

    total_needed = args.train_n + args.test_n
    idxs = list(range(len(ds)))
    rng = random.Random(args.seed)
    rng.shuffle(idxs)

    rows = []
    for i in idxs:
        if len(rows) >= total_needed:
            break
        formatted = extract_instr_resp(ds[int(i)])
        if formatted is not None:
            rows.append(formatted)

    if len(rows) < total_needed:
        print(f"Warning: only obtained {len(rows)} usable rows (wanted {total_needed})")

    train_rows = rows[: args.train_n]
    test_rows = rows[args.train_n : args.train_n + args.test_n]

    out_dir = get_output_data_dir()
    train_path = write_jsonl(out_dir / "magpie_5k_train.jsonl", train_rows)
    test_path = write_jsonl(out_dir / "magpie_5k_test.jsonl", test_rows)
    print(f"Saved {len(train_rows)} train rows to {train_path} ({human_mb(train_path.stat().st_size)})")
    print(f"Saved {len(test_rows)} test rows to {test_path} ({human_mb(test_path.stat().st_size)})")
    if args.preview:
        print_preview(train_rows, n=args.preview)
    print("done")


if __name__ == "__main__":
    main()
