#!/usr/bin/env python3
"""
Post-process alpaca_10k.jsonl into alpaca_5k_train.jsonl and alpaca_5k_test.jsonl.

Uses seed=42 shuffle. Train=5000, Test=1000 (matching the convention "<N>_train/test" where N=5000 train).
"""
import argparse
import json
import random
import sys

from download_common import get_output_data_dir, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=None,
                        help="path to alpaca_10k.jsonl (default: <data_dir>/alpaca_10k.jsonl)")
    parser.add_argument("--train-n", type=int, default=5000)
    parser.add_argument("--test-n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = get_output_data_dir()
    in_path = args.input or (out_dir / "alpaca_10k.jsonl")
    rows = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    print(f"Loaded {len(rows)} rows from {in_path}")

    rng = random.Random(args.seed)
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    shuffled = [rows[i] for i in idxs]
    need = args.train_n + args.test_n
    if len(shuffled) < need:
        print(f"Warning: only {len(shuffled)} rows available (wanted {need})")
    train_rows = shuffled[: args.train_n]
    test_rows = shuffled[args.train_n : args.train_n + args.test_n]

    train_path = write_jsonl(out_dir / "alpaca_5k_train.jsonl", train_rows)
    test_path = write_jsonl(out_dir / "alpaca_5k_test.jsonl", test_rows)
    print(f"Saved {len(train_rows)} train rows to {train_path}")
    print(f"Saved {len(test_rows)} test rows to {test_path}")
    print("done")


if __name__ == "__main__":
    main()
