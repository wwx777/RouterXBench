#!/usr/bin/env python3
"""
Prepare OOD agent eval subsets for RouterXBench.

Outputs (all written to OUT_DIR):
  taubench_100.jsonl  — 50 retail + 50 airline from tau-bench tasks_test (seed=42)
  gaia_100.jsonl      — 40 L1 + 40 L2 + 20 L3 from GAIA validation (seed=42)
  manifest.json       — seed + chosen indices/ids for reproducibility

Schema per row (aligned with RouterXBench artifacts/inference):
  {
    "id":            unique within dataset,
    "instruction":   task description (user-facing text),
    "response_gold": ground-truth answer string OR serialized action list (for taubench),
    "dataset":       "taubench_retail" | "taubench_airline" | "gaia",
    "dataset_type":  "agentic",
    "meta":          benchmark-specific fields
  }

Auth notes:
- τ-bench: no auth needed (cloned from GitHub).
- GAIA: gated; HF token at ~/.cache/huggingface/token + repo access must be approved.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

SEED = 42
TAU_BENCH_REPO = Path("/tmp/tau-bench")  # cloned earlier


def _load_taubench_tasks_file(path: Path, var_name: str):
    """Exec a tau-bench tasks file with stub Task/Action so we don't need litellm."""
    from dataclasses import dataclass, field
    from typing import List, Dict, Any

    @dataclass
    class Action:
        name: str = ""
        kwargs: Dict[str, Any] = field(default_factory=dict)

    @dataclass
    class Task:
        instruction: str = ""
        actions: List[Action] = field(default_factory=list)
        outputs: List[str] = field(default_factory=list)
        user_id: str = ""
        annotator: str = ""

    src = path.read_text(encoding="utf-8")
    # Drop the tau_bench import line; we provide stubs in globals.
    src = "\n".join(
        line for line in src.splitlines() if not line.startswith("from tau_bench")
    )
    ns: Dict[str, Any] = {"Task": Task, "Action": Action}
    exec(compile(src, str(path), "exec"), ns)
    return ns[var_name]


def sample_taubench(out_path: Path) -> dict:
    retail_tasks = _load_taubench_tasks_file(
        TAU_BENCH_REPO / "tau_bench" / "envs" / "retail" / "tasks_test.py",
        "TASKS_TEST",
    )
    airline_tasks = _load_taubench_tasks_file(
        TAU_BENCH_REPO / "tau_bench" / "envs" / "airline" / "tasks_test.py",
        "TASKS",
    )

    print(f"τ-bench retail tasks_test: {len(retail_tasks)}")
    print(f"τ-bench airline tasks_test: {len(airline_tasks)}")

    rng = random.Random(SEED)
    retail_idx = sorted(rng.sample(range(len(retail_tasks)), 50))
    airline_idx = sorted(rng.sample(range(len(airline_tasks)), 50))

    rows = []
    for i in retail_idx:
        t = retail_tasks[i]
        rows.append({
            "id": f"retail_{i}",
            "instruction": t.instruction,
            "response_gold": json.dumps(
                [{"name": a.name, "kwargs": a.kwargs} for a in t.actions],
                ensure_ascii=False,
            ),
            "dataset": "taubench_retail",
            "dataset_type": "agentic",
            "meta": {
                "user_id": t.user_id,
                "outputs": t.outputs,
                "split": "test",
                "n_gold_actions": len(t.actions),
            },
        })
    for i in airline_idx:
        t = airline_tasks[i]
        rows.append({
            "id": f"airline_{i}",
            "instruction": t.instruction,
            "response_gold": json.dumps(
                [{"name": a.name, "kwargs": a.kwargs} for a in t.actions],
                ensure_ascii=False,
            ),
            "dataset": "taubench_airline",
            "dataset_type": "agentic",
            "meta": {
                "user_id": t.user_id,
                "outputs": t.outputs,
                "split": "test",
                "n_gold_actions": len(t.actions),
            },
        })

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"  retail idx: {retail_idx}")
    print(f"  airline idx: {airline_idx}")
    print(f"Saved {len(rows)} rows -> {out_path}")
    return {"retail_idx": retail_idx, "airline_idx": airline_idx}


def sample_gaia(out_path: Path) -> dict:
    from huggingface_hub import snapshot_download

    tok = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
    path = snapshot_download(
        repo_id="gaia-benchmark/GAIA",
        repo_type="dataset",
        token=tok,
        cache_dir="/tmp/gaia_cache",
        allow_patterns=["2023/validation/metadata.jsonl"],
    )

    meta_path = Path(path) / "2023" / "validation" / "metadata.jsonl"
    rows = [json.loads(l) for l in meta_path.open(encoding="utf-8")]
    print(f"GAIA validation total: {len(rows)}")

    by_level = {1: [], 2: [], 3: []}
    for r in rows:
        by_level[r["Level"]].append(r)
    print(
        f"  L1={len(by_level[1])} L2={len(by_level[2])} L3={len(by_level[3])}"
    )

    rng = random.Random(SEED)
    sampled = (
        rng.sample(by_level[1], 40)
        + rng.sample(by_level[2], 40)
        + rng.sample(by_level[3], 20)
    )

    out_rows = []
    for ex in sampled:
        out_rows.append({
            "id": ex["task_id"],
            "instruction": ex["Question"],
            "response_gold": ex.get("Final answer", ""),
            "dataset": "gaia",
            "dataset_type": "agentic",
            "meta": {
                "level": ex["Level"],
                "file_name": ex.get("file_name", ""),
                "annotator_metadata": ex.get("Annotator Metadata", {}),
            },
        })

    with out_path.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved {len(out_rows)} rows -> {out_path}")
    return {"chosen_ids": [r["id"] for r in out_rows]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir", required=True, help="Output directory for jsonl + manifest"
    )
    ap.add_argument("--skip-gaia", action="store_true", help="Skip GAIA (e.g., not yet authorized)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== τ-bench 100 ===")
    tau_info = sample_taubench(out_dir / "taubench_100.jsonl")

    print("\n=== GAIA 100 ===")
    if args.skip_gaia:
        print("Skipped (use --no-skip-gaia after license is accepted)")
        gaia_info = {"status": "skipped"}
    else:
        try:
            gaia_info = sample_gaia(out_dir / "gaia_100.jsonl")
        except Exception as e:
            print(f"GAIA failed: {type(e).__name__}: {e}")
            gaia_info = {"status": "error", "error_type": type(e).__name__, "msg": str(e)[:300]}

    manifest = {"seed": SEED, "taubench": tau_info, "gaia": gaia_info}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved manifest -> {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
