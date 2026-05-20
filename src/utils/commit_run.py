#!/usr/bin/env python3
"""
Finalize a RouterXBench run: update its registry line with status + metrics.

Usage:
    python src/utils/commit_run.py <run_dir>                  # reads <run_dir>/metrics.json
    python src/utils/commit_run.py <run_dir> --status failed
    python src/utils/commit_run.py <run_dir> --metrics path/to/other.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REGISTRY_PATH = REPO_ROOT / "experiments" / "registry.jsonl"


def main() -> None:
    p = argparse.ArgumentParser(description="Mark a run as finished and merge its metrics into the registry.")
    p.add_argument("run_dir", help="path to the run directory")
    p.add_argument(
        "--status",
        default="done",
        choices=["done", "failed", "aborted"],
        help="terminal status to record (default: done)",
    )
    p.add_argument(
        "--metrics",
        default=None,
        help="path to metrics.json (default: <run_dir>/metrics.json)",
    )
    args = p.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.exists():
        print(f"error: run dir does not exist: {run_dir}", file=sys.stderr)
        sys.exit(2)
    run_id = run_dir.name

    metrics_path = Path(args.metrics) if args.metrics else (run_dir / "metrics.json")
    metrics: dict = {}
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warning: failed to parse {metrics_path}: {e}", file=sys.stderr)
    else:
        if args.status == "done":
            print(
                f"warning: no metrics.json at {metrics_path}; committing with empty metrics",
                file=sys.stderr,
            )

    if not REGISTRY_PATH.exists():
        print(f"error: registry not found: {REGISTRY_PATH}", file=sys.stderr)
        sys.exit(2)

    lines = REGISTRY_PATH.read_text(encoding="utf-8").splitlines()
    updated = False
    new_lines = []
    for line in lines:
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("run_id") == run_id:
            entry["status"] = args.status
            entry["metrics"] = metrics
            updated = True
        new_lines.append(json.dumps(entry, ensure_ascii=False))

    if not updated:
        # No matching started entry — append a minimal one so the run is still tracked.
        new_lines.append(
            json.dumps(
                {
                    "run_id": run_id,
                    "status": args.status,
                    "metrics": metrics,
                    "run_dir": str(run_dir.relative_to(REPO_ROOT))
                    if run_dir.is_relative_to(REPO_ROOT)
                    else str(run_dir),
                },
                ensure_ascii=False,
            )
        )

    tmp = REGISTRY_PATH.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    tmp.replace(REGISTRY_PATH)
    print(f"updated registry: {run_id} -> status={args.status}, metrics_keys={list(metrics.keys())}")


if __name__ == "__main__":
    main()
