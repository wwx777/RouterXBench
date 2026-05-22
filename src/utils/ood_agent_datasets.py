"""
Registry of OOD agentic datasets for RouterXBench.

Each entry describes:
  subset_path:   path to the canonical subset jsonl (produced by prepare_ood_agent.py)
  n_tasks:       row count expected in subset
  scoring:       how `score` is obtained
                 - "env":    runner script writes score directly (e.g., τ-bench reward from env)
                 - "xverify": needs xVerify-3B-Ia judge (see score_non_general.py)
                 - "gpt":    needs strong-model judge (see prepare_scores)
  runner:        relative command (without `python`) that produces
                 artifacts/inference/<model>/<dataset>.jsonl
"""

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO / "src" / "data" / "ood_agent"

OOD_AGENT_DATASETS = {
    "taubench_retail": {
        "subset_path": DATA_DIR / "taubench_100.jsonl",
        "n_tasks": 50,
        "scoring": "env",
        "runner": "src/utils/run_taubench.py --env retail",
        "source": "sierra-research/tau-bench tasks_test.py",
        "flavor": "multi-turn customer service tool-calling",
    },
    "taubench_airline": {
        "subset_path": DATA_DIR / "taubench_100.jsonl",
        "n_tasks": 50,
        "scoring": "env",
        "runner": "src/utils/run_taubench.py --env airline",
        "source": "sierra-research/tau-bench tasks_test.py",
        "flavor": "multi-turn airline booking tool-calling",
    },
    # "gaia": deferred — needs gaia-benchmark/GAIA license acceptance on wanxwu HF account
}

# Convenience lookup: which datasets need which scorer
SCORING_STRATEGY = {name: meta["scoring"] for name, meta in OOD_AGENT_DATASETS.items()}


def list_datasets():
    return list(OOD_AGENT_DATASETS.keys())


def get_subset_path(dataset: str) -> Path:
    return OOD_AGENT_DATASETS[dataset]["subset_path"]
