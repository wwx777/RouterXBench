#!/usr/bin/env python3
"""
Bootstrap a new RouterXBench experiment run directory.

Usage:
    python src/utils/new_run.py --model Qwen3-8B \\
        --dataset alpaca_10k \\
        --router probe \\
        --tag dyn-dirichlet \\
        --eval-datasets "alpaca_5k_test,mmlu_test"

Prints the path to the created run directory on stdout.
Appends a status=started line to experiments/registry.jsonl.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
RUNS_DIR = EXPERIMENTS_DIR / "runs"
REGISTRY_PATH = EXPERIMENTS_DIR / "registry.jsonl"


def sluggify(s: str) -> str:
    return s.lower().replace("/", "-").replace(" ", "-").replace("_", "-")


def make_run_id(model: str, dataset: str, router: str, tag: str | None) -> str:
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    parts = [ts, sluggify(model), sluggify(dataset), sluggify(router)]
    if tag:
        parts.append(sluggify(tag))
    return "__".join(parts)


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.STDOUT
        ).strip()
    except Exception as e:
        return f"unknown: {e}"


def pip_freeze() -> str:
    try:
        return subprocess.check_output(["pip", "freeze"], text=True, stderr=subprocess.STDOUT)
    except Exception as e:
        return f"unknown: {e}"


def gpu_info() -> str:
    try:
        return subprocess.check_output(["nvidia-smi", "-L"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        return "nvidia-smi not available"


def main() -> None:
    p = argparse.ArgumentParser(description="Create a new experiment run directory.")
    p.add_argument("--model", required=True, help="model name (matches dir under /data1/wwx/models/)")
    p.add_argument("--dataset", required=True, help="training dataset key (from src/data.py)")
    p.add_argument("--router", required=True, help="router type, e.g. probe / embedding_mlp / logits_based_routers")
    p.add_argument("--tag", default=None, help="optional short tag (e.g. dyn-dirichlet)")
    p.add_argument("--config", default=str(REPO_ROOT / "config.yaml"), help="config file to freeze")
    p.add_argument("--eval-datasets", default="", help="comma-separated list of eval dataset keys")
    args = p.parse_args()

    run_id = make_run_id(args.model, args.dataset, args.router, args.tag)
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    src_cfg = Path(args.config)
    if src_cfg.exists():
        shutil.copy2(src_cfg, run_dir / "config.yaml")
    else:
        (run_dir / "config.yaml").write_text(f"# config file not found at run start: {src_cfg}\n")

    (run_dir / "git_sha.txt").write_text(git_sha() + "\n")
    (run_dir / "env.txt").write_text(f"# pip freeze\n{pip_freeze()}\n\n# GPUs\n{gpu_info()}\n")

    cmd = f"""#!/bin/bash
# Run dir: {run_dir}
# Edit the actual commands below, then:
#   bash command.sh 2>&1 | tee log.txt
# Then commit:
#   python src/utils/commit_run.py {run_dir}
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

# Activate env (edit if your env path differs)
source /data1/wwx/miniconda3/etc/profile.d/conda.sh
conda activate routerxbench

# Example: prepare → train → eval
# python src/main.py prepare --config "$RUN_DIR/config.yaml"
# python src/main.py train   --config "$RUN_DIR/config.yaml"
# python src/main.py eval    --config "$RUN_DIR/config.yaml" --output "$RUN_DIR/metrics.json"
"""
    cmd_path = run_dir / "command.sh"
    cmd_path.write_text(cmd)
    cmd_path.chmod(0o755)

    (run_dir / "notes.md").write_text(
        f"# {run_id}\n\n## Intent\n\n## Setup\n\n## Observations\n\n## Outcome\n"
    )

    entry = {
        "run_id": run_id,
        "ts": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "train_dataset": args.dataset,
        "eval_datasets": [s.strip() for s in args.eval_datasets.split(",") if s.strip()],
        "router": args.router,
        "router_type": args.router,
        "tag": args.tag,
        "status": "started",
        "metrics": {},
        "run_dir": str(run_dir.relative_to(REPO_ROOT)),
        "notes_path": str((run_dir / "notes.md").relative_to(REPO_ROOT)),
    }
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(str(run_dir))


if __name__ == "__main__":
    main()
