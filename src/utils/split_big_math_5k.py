#!/usr/bin/env python3
"""
Post-process big_math output into big_math_5k_train.jsonl, big_math_5k_test.jsonl, and big_math_10k.jsonl.

After big_math.py default run (total_samples=10000, train_ratio=0.8), the data dir contains:
  big_math_train_8k.jsonl  (8000)
  big_math_test_2k.jsonl   (2000)
  big_math_10k.jsonl       (10000)

We need:
  big_math_5k_train.jsonl  (5000)
  big_math_5k_test.jsonl   (1000)
  big_math_10k.jsonl       (already present)

Strategy: re-split the merged 10k corpus with seed=42 into 5000/1000.
"""
import json
import random
from pathlib import Path

from download_common import get_output_data_dir, write_jsonl


def main():
    out_dir = get_output_data_dir()
    src = out_dir / "big_math_10k.jsonl"
    if not src.exists():
        print(f"missing {src}; run big_math.py first")
        return

    rows = []
    with open(src, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    print(f"Loaded {len(rows)} rows from {src}")

    rng = random.Random(42)
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    shuffled = [rows[i] for i in idxs]
    train_rows = shuffled[:5000]
    test_rows = shuffled[5000:6000]

    train_path = write_jsonl(out_dir / "big_math_5k_train.jsonl", train_rows)
    test_path = write_jsonl(out_dir / "big_math_5k_test.jsonl", test_rows)
    print(f"Saved {len(train_rows)} -> {train_path}")
    print(f"Saved {len(test_rows)} -> {test_path}")
    print("done")


if __name__ == "__main__":
    main()
