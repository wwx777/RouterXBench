#!/usr/bin/env python3
"""
Download a MATH evaluation set as src/data/math.jsonl.

Default source: HuggingFaceH4/MATH-500 (500 problems, public on mirror).

JSONL schema: {"instruction": <problem>, "response": <solution>}
"""
import argparse

from download_common import (
    get_output_data_dir,
    human_mb,
    print_preview,
    require_hf_datasets,
    write_jsonl,
)


def main():
    parser = argparse.ArgumentParser(description="Download MATH-500 to JSONL")
    parser.add_argument("--repo", type=str, default="HuggingFaceH4/MATH-500")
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
        problem = item.get("problem") or item.get("question") or ""
        solution = item.get("solution") or item.get("answer") or ""
        if not problem or not solution:
            continue
        rows.append({"instruction": problem, "response": solution})

    out_dir = get_output_data_dir()
    path = write_jsonl(out_dir / "math.jsonl", rows)
    print(f"Saved {len(rows)} rows to {path} ({human_mb(path.stat().st_size)})")
    if args.preview:
        print_preview(rows, n=args.preview)
    print(f"saved_jsonl={path} rows={len(rows)}")
    print("done")


if __name__ == "__main__":
    main()
