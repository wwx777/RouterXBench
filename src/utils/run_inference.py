#!/usr/bin/env python3
"""
Run inference for ONE model on multiple datasets, writing
artifacts/inference/<model_short_name>/<dataset>.jsonl

Loads the qwen3_nonthinking.jinja chat template automatically for Qwen3 paths.
Skip-if-exists at the (model, dataset) granularity.

Usage:
    python src/utils/run_inference.py \\
        --model /data1/wwx/models/Qwen3-8B \\
        --datasets alpaca_10k,mmlu_test,math \\
        --gpu 1

    # 32B needs tensor parallel:
    python src/utils/run_inference.py \\
        --model /data1/wwx/models/Qwen3-32B \\
        --datasets math --gpu 1,3 --tp 2

    # Quick smoke test (limit per dataset):
    python src/utils/run_inference.py \\
        --model /data1/wwx/models/Qwen3-1.7B \\
        --datasets mmlu_pro_history --gpu 1 --limit 20
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "src" / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "inference"
TEMPLATE_PATH = REPO_ROOT / "src" / "inference" / "qwen3_nonthinking.jinja"


MMLU_PRO_SUBJECTS = [
    "biology", "business", "chemistry", "computer_science", "economics",
    "engineering", "health", "history", "law", "math", "other",
    "philosophy", "physics", "psychology",
]

DATASET_FILE_MAP: dict[str, str] = {
    "alpaca_10k": "alpaca_10k.jsonl",
    "alpaca_5k": "alpaca_5k.jsonl",
    "alpaca_5k_train": "alpaca_5k_train.jsonl",
    "alpaca_5k_test": "alpaca_5k_test.jsonl",
    "big_math_10k": "big_math_10k.jsonl",
    "big_math_5k": "big_math_5k.jsonl",
    "big_math_5k_train": "big_math_5k_train.jsonl",
    "big_math_5k_test": "big_math_5k_test.jsonl",
    "magpie_5k": "magpie_5k.jsonl",
    "magpie_5k_train": "magpie_5k_train.jsonl",
    "magpie_5k_test": "magpie_5k_test.jsonl",
    "mmlu_train": "mmlu_train.jsonl",
    "mmlu_test": "mmlu_test.jsonl",
    "math": "math.jsonl",
    "hotpotqa_500": "hotpotqa_500.jsonl",
    "hotpotqa_4k": "hotpotqa_4k.jsonl",
    "med_qa_1k": "med_qa_1k.jsonl",
    "numina_cot_5k_train": "numina_cot_5k_train.jsonl",
    "numina_cot_5k_test": "numina_cot_5k_test.jsonl",
}
for subj in MMLU_PRO_SUBJECTS:
    DATASET_FILE_MAP[f"mmlu_pro_{subj}"] = f"mmlu_pro/{subj}_converted.jsonl"


def load_dataset(name: str) -> list[dict]:
    fp = DATA_DIR / DATASET_FILE_MAP[name]
    rows = []
    with open(fp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def model_short_name(model_path: str) -> str:
    return Path(model_path).name


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="model directory (e.g. /data1/wwx/models/Qwen3-8B)")
    p.add_argument("--datasets", required=True, help="comma-separated dataset keys")
    p.add_argument("--gpu", required=True, help="CUDA_VISIBLE_DEVICES value, e.g. '1' or '1,3'")
    p.add_argument("--tp", type=int, default=1, help="tensor_parallel_size (set 2+ for 32B)")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--limit", type=int, default=None, help="cap rows per dataset (for testing)")
    p.add_argument("--force", action="store_true", help="overwrite existing artifact files")
    args = p.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # Lazy imports so --help works without CUDA
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    model_path = args.model
    model_name = model_short_name(model_path)
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    unknown = [d for d in datasets if d not in DATASET_FILE_MAP]
    if unknown:
        raise SystemExit(f"unknown dataset keys: {unknown}")

    print(f"=== model: {model_name} ===")
    print(f"=== path : {model_path} ===")
    print(f"=== gpus : {args.gpu}   tp={args.tp} ===")
    print(f"=== datasets ({len(datasets)}): {datasets} ===")

    # Filter datasets already complete
    todo = []
    for d in datasets:
        out_path = ARTIFACTS_DIR / model_name / f"{d}.jsonl"
        if out_path.exists() and not args.force:
            n_done = sum(1 for _ in open(out_path))
            n_exp = len(load_dataset(d))
            if args.limit:
                n_exp = min(n_exp, args.limit)
            if n_done >= n_exp:
                print(f"SKIP {d}: {n_done}/{n_exp} already done at {out_path}")
                continue
            else:
                print(f"REDO {d}: only {n_done}/{n_exp} done")
        todo.append(d)

    if not todo:
        print("nothing to do.")
        return

    # Tokenizer + chat template
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if "qwen3" in model_path.lower():
        if TEMPLATE_PATH.exists():
            tokenizer.chat_template = TEMPLATE_PATH.read_text(encoding="utf-8")
            print(f"loaded non-thinking chat template from {TEMPLATE_PATH}")
        else:
            print(f"WARNING: qwen3 path but no template at {TEMPLATE_PATH}")

    # Load vLLM
    print(f"loading vLLM ...")
    t_load = time.time()
    llm = LLM(
        model=model_path,
        tokenizer_mode="auto",
        trust_remote_code=True,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        dtype="bfloat16",
    )
    print(f"vLLM loaded in {time.time()-t_load:.1f}s")

    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        skip_special_tokens=True,
    )

    # Run each dataset
    for ds_name in todo:
        rows = load_dataset(ds_name)
        if args.limit:
            rows = rows[: args.limit]
        print(f"\n--- {ds_name}: {len(rows)} rows ---")

        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": r["instruction"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in rows
        ]

        if ds_name == todo[0]:
            print(f"\n[first formatted prompt sample]:\n{prompts[0][:600]}\n[/end sample]\n")

        t0 = time.time()
        outputs = llm.generate(prompts, sampling)
        dt = time.time() - t0
        print(f"  generated {len(rows)} rows in {dt:.1f}s ({len(rows)/dt:.2f} rows/s)")

        out_path = ARTIFACTS_DIR / model_name / f"{ds_name}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for r, o in zip(rows, outputs):
                rec = {
                    "instruction": r["instruction"],
                    "response_gold": r.get("response", ""),
                    "model_response": o.outputs[0].text,
                    "model": model_name,
                    "dataset": ds_name,
                }
                for k in ("level", "domain", "difficulty_tier", "source", "solve_rate"):
                    if k in r:
                        rec[k] = r[k]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  wrote -> {out_path}")

    print(f"\n=== DONE: {model_name} on {len(todo)} datasets ===")


if __name__ == "__main__":
    main()
