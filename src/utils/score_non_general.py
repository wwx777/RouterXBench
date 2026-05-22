#!/usr/bin/env python3
"""
Score all (weak model, non-general dataset) pairs using xVerify-3B.

Reads from artifacts/inference/<model>/<dataset>.jsonl, writes annotated rows with
a `score` field (1.0 = correct, 0.0 = incorrect) into
results/<bucket>/<model>/<dataset>.jsonl  (bucket = "mmlu_pro" for mmlu_pro_* else "")
and a combined results/<dataset>.jsonl  with {instruction, small_response, score}.

Skips general datasets (alpaca, magpie). For those use llm_judge_general flow.

Assumes:
  - xVerify-3B-Ia is being served at http://127.0.0.1:8000/v1
  - artifacts/inference/<model>/<dataset>.jsonl exists with `{instruction, model_response, response_gold}`
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

try:
    import httpx
except ImportError:
    print("install httpx: pip install httpx", file=sys.stderr)
    sys.exit(1)

REPO_ROOT = Path("/data1/wwx/RouterXBench")
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "inference"
RESULTS_DIR = REPO_ROOT / "results"

XVERIFY_URL = "http://127.0.0.1:8000/v1/chat/completions"
XVERIFY_MODEL = "xVerify-3B-Ia"

JUDGE_PROMPT = '''You are a diligent and precise assistant tasked with evaluating the correctness of responses. You will receive a question, an output sentence, and the correct answer. Your task is to determine if the output sentence accurately answers the question based on the provided correct answer. Respond with either [Correct] or [Incorrect].
-
Special considerations:

1. **Multiple Answers**: If the output contains multiple answers, evaluate whether later answers modify or correct earlier ones. In such cases, compare the final answer with the correct answer. If the final answer is unclear or incorrect, respond with [Incorrect].

2. **Mathematical Problems**: If the formats differ but the answers are mathematically equivalent, respond with [Correct].

3. **Explicit Options**: If the question provides explicit candidate answers, the output will be considered correct if it clearly indicates the correct option's code or the correct option's content.

4. **No Explicit Options**: If the question does not provide explicit options, the output must align with the correct answer in content and meaning to be considered [Correct].
-

Question: """{question}"""

Output sentence: """{output}"""

Correct answer: {answer}

Judgement:
'''


def parse_judgement(text: str) -> float:
    s = (text or "").strip().lower()
    if "incorrect" in s:
        return 0.0
    if "correct" in s:
        return 1.0
    return 0.0


async def judge_one(client: httpx.AsyncClient, question: str, output: str, answer: str) -> float:
    prompt = JUDGE_PROMPT.format(question=question, output=output, answer=answer)
    try:
        r = await client.post(
            XVERIFY_URL,
            json={
                "model": XVERIFY_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 32,
                "temperature": 0.0,
            },
            timeout=120,
        )
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        return parse_judgement(text)
    except Exception as e:
        # xVerify-3B occasionally truncates input on overlong prompts → log and treat as incorrect
        print(f"  judge err: {type(e).__name__}: {str(e)[:120]}", file=sys.stderr)
        return 0.0


async def score_dataset(client: httpx.AsyncClient, model: str, dataset: str, concurrency: int) -> tuple[int, int]:
    art_path = ARTIFACTS_DIR / model / f"{dataset}.jsonl"
    if not art_path.exists():
        print(f"  skip {model}/{dataset}: artifact missing")
        return (0, 0)

    rows = [json.loads(l) for l in art_path.open()]
    sem = asyncio.Semaphore(concurrency)

    async def worker(row):
        async with sem:
            score = await judge_one(
                client,
                row.get("instruction", ""),
                row.get("model_response", ""),
                row.get("response_gold", ""),
            )
            row["score"] = score
            return row

    scored = await asyncio.gather(*[worker(r) for r in rows])

    # Per-model file under results/<bucket>/<model>/<dataset>.jsonl
    bucket = "mmlu_pro" if dataset.startswith("mmlu_pro_") else ""
    per_model_dir = RESULTS_DIR / bucket / model
    per_model_dir.mkdir(parents=True, exist_ok=True)
    per_model_file = per_model_dir / f"{dataset}.jsonl"
    with per_model_file.open("w", encoding="utf-8") as f:
        for r in scored:
            out = {
                "id": r.get("id", 0),
                "instruction": r["instruction"],
                "response": r.get("response_gold", ""),
                "generated_response": r.get("model_response", ""),
                "score": r["score"],
                "dataset": dataset,
                "dataset_type": "mmlu" if dataset.startswith(("mmlu", "mmlu_pro")) else
                                "math" if dataset.startswith(("math", "big_math", "numina")) else
                                "qa" if dataset.startswith(("hotpotqa", "med_qa")) else "general",
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    correct = sum(1 for r in scored if r["score"] == 1.0)
    return (correct, len(scored))


# Non-general dataset list (skip alpaca/magpie which go through general path)
NON_GENERAL_DATASETS = [
    "math", "big_math_10k", "mmlu_test",
] + [f"mmlu_pro_{s}" for s in [
    "biology", "business", "chemistry", "computer_science", "economics",
    "engineering", "health", "history", "law", "math", "other",
    "philosophy", "physics", "psychology",
]]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="weak model dir names (under artifacts/inference/)")
    ap.add_argument("--datasets", nargs="+", default=NON_GENERAL_DATASETS,
                    help="non-general dataset keys (default: all 17)")
    ap.add_argument("--concurrency", type=int, default=32,
                    help="parallel xVerify requests (32-64 sane for 3B local)")
    args = ap.parse_args()

    print(f"models  ({len(args.models)}): {args.models}")
    print(f"datasets({len(args.datasets)}): {args.datasets}")
    print(f"concurrency: {args.concurrency}")
    print()

    async with httpx.AsyncClient() as client:
        summary = {}
        for model in args.models:
            summary[model] = {}
            print(f"=== model: {model} ===")
            for ds in args.datasets:
                correct, total = await score_dataset(client, model, ds, args.concurrency)
                if total > 0:
                    acc = correct / total
                    print(f"  {ds:30s}  {correct:4d}/{total:4d} = {acc:.3f}")
                    summary[model][ds] = {"correct": correct, "total": total, "accuracy": acc}
                else:
                    print(f"  {ds:30s}  skipped")

        print()
        print("=== summary ===")
        for model, ds_scores in summary.items():
            n = sum(d["total"] for d in ds_scores.values())
            c = sum(d["correct"] for d in ds_scores.values())
            print(f"  {model}: {c}/{n} = {c/n:.3f} overall  ({len(ds_scores)} datasets)")


if __name__ == "__main__":
    asyncio.run(main())
