#!/usr/bin/env python3
"""
Run hidden-states extraction (generate_logits_for_models) for each (weak_model, non-general task)
using the per-model score files at results/<bucket>/<model>/<task>.jsonl (NOT the combined results/<task>.jsonl).

This mirrors the source code's generate_logits → _process_model_single_gpu pipeline,
but feeds per-model score files so we don't have to recompute combined files or run strong GPT-5.

Output: ../hs/<weak_name>_<task>.pt   (or ../hs/mmlu_pro/<weak>_<task>.pt for mmlu_pro_*)
"""

import argparse
import os
import sys
from pathlib import Path

REPO = Path("/data1/wwx/RouterXBench")
sys.path.insert(0, str(REPO / "src"))

# Imports from RouterXBench (which already patched fp32 → bf16)
from train_router import generate_logits_for_models  # noqa: E402

RESULTS_DIR = REPO / "results"
ARTIFACTS_DIR = REPO / "artifacts" / "inference"

NON_GENERAL_DATASETS = [
    "math", "big_math_10k", "mmlu_test",
] + [f"mmlu_pro_{s}" for s in [
    "biology", "business", "chemistry", "computer_science", "economics",
    "engineering", "health", "history", "law", "math", "other",
    "philosophy", "physics", "psychology",
]]


def task_score_file(model: str, task: str) -> Path:
    bucket = "mmlu_pro" if task.startswith("mmlu_pro_") else ""
    return RESULTS_DIR / bucket / model / f"{task}.jsonl"


def hs_output_file(model: str, task: str, output_dir: Path) -> Path:
    if task.startswith("mmlu_pro_"):
        return output_dir / "mmlu_pro" / f"{model}_{task}.pt"
    return output_dir / f"{model}_{task}.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="weak model dir names")
    ap.add_argument("--datasets", nargs="+", default=NON_GENERAL_DATASETS,
                    help="non-general dataset keys")
    ap.add_argument("--output-dir", default=str(REPO.parent / "hs"),
                    help="hs output dir (default: ../hs per config.yaml)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-gpus", type=int, default=1,
                    help="num_gpus passed to generate_logits_for_models (1 uses device_map=auto)")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    (output_dir / "mmlu_pro").mkdir(parents=True, exist_ok=True)

    print(f"output_dir: {output_dir}")
    print(f"models : {args.models}")
    print(f"datasets ({len(args.datasets)}): {args.datasets}")
    print(f"num_gpus: {args.num_gpus}  batch_size: {args.batch_size}")
    print()

    for model in args.models:
        model_path = f"/data1/wwx/models/{model}"
        if not Path(model_path).exists():
            print(f"!! model path missing: {model_path}, skipping")
            continue

        print(f"=== weak model: {model} ===")
        for ds in args.datasets:
            score_file = task_score_file(model, ds)
            if not score_file.exists():
                print(f"  skip {ds}: score file missing at {score_file}")
                continue

            out_file = hs_output_file(model, ds, output_dir)
            if out_file.exists():
                print(f"  skip {ds}: already done at {out_file}")
                continue

            print(f"  -> {ds} (score_file={score_file})")
            # generate_logits_for_models writes to output_dir/<model_name>_<task_stem>.pt
            # We need task_stem to equal `ds` (not include path), which Path(score_file).stem does.
            generate_logits_for_models(
                model_paths=[model_path],
                dataset_path=str(score_file),
                output_dir=str(output_dir),
                batch_size=args.batch_size,
                num_gpus=args.num_gpus,
            )
        print()

    print("=== ALL DONE ===")


if __name__ == "__main__":
    main()
