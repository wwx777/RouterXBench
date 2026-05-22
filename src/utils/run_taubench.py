#!/usr/bin/env python3
"""
Run τ-bench (retail | airline) on one weak agent model + a fixed user simulator,
outputs RouterXBench-schema artifacts + results.

Outputs (per env):
  artifacts/inference/<agent>/taubench_<env>.jsonl  # full trajectory + score
  results/<agent>/taubench_<env>.jsonl              # score column for routing pipeline

Pre-reqs:
  pip install -e external/tau-bench
  vLLM serving agent model on  --agent-api-base  (--served-model-name == --agent-model)
  vLLM serving user-sim model on --user-api-base (--served-model-name == --user-model)
  (If agent == user model, one endpoint suffices; pass same base for both.)

Why monkey-patch litellm:
  tau_bench/agents/tool_calling_agent.py and tau_bench/envs/user.py both do
    from litellm import completion
    completion(model=..., custom_llm_provider=..., ...)
  with no api_base argument — litellm picks up from env vars. We override
  per-call by binding our own completion in those modules so we can route
  agent and user-sim calls to different vLLM endpoints simultaneously.

Usage example:
  python src/utils/run_taubench.py \
      --env retail \
      --agent-model Qwen3-1.7B \
      --agent-api-base http://127.0.0.1:8000/v1 \
      --user-model Qwen3-32B \
      --user-api-base http://127.0.0.1:8001/v1 \
      --max-concurrency 4
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent  # /data1/wwx/RouterXBench
DEFAULT_SUBSET = REPO / "src" / "data" / "ood_agent" / "taubench_100.jsonl"


def patch_litellm_routing(agent_model: str, agent_base: str, user_model: str, user_base: str):
    """Rebind `completion` inside tau_bench so each call gets the right api_base."""
    import tau_bench.agents.tool_calling_agent as tca
    import tau_bench.envs.user as tu
    from litellm import completion as _orig_completion

    def routed(*args, model=None, **kwargs):
        # Match on model name suffix (litellm allows "openai/x" or "x")
        mname = (model or "").split("/")[-1]
        if mname == user_model:
            kwargs["api_base"] = user_base
        else:
            kwargs["api_base"] = agent_base
        kwargs.setdefault("api_key", "EMPTY")
        return _orig_completion(*args, model=model, **kwargs)

    tca.completion = routed
    tu.completion = routed
    return routed


def load_subset(subset_path: Path, env_name: str):
    rows = [json.loads(l) for l in subset_path.open(encoding="utf-8")]
    rows = [r for r in rows if r["dataset"] == f"taubench_{env_name}"]
    indices = sorted(int(r["id"].split("_", 1)[1]) for r in rows)
    by_id = {r["id"]: r for r in rows}
    return indices, by_id


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description=__doc__)
    ap.add_argument("--env", choices=["retail", "airline"], required=True)
    ap.add_argument("--agent-model", required=True,
                    help="--served-model-name on agent vLLM")
    ap.add_argument("--agent-api-base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--user-model", default="Qwen3-32B")
    ap.add_argument("--user-api-base", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--provider", default="hosted_vllm",
                    help="litellm provider for agent (default hosted_vllm)")
    ap.add_argument("--user-provider", default="hosted_vllm")
    ap.add_argument("--user-strategy", default="llm",
                    choices=["llm", "react", "verify", "reflection"])
    ap.add_argument("--subset", default=str(DEFAULT_SUBSET),
                    help="taubench_100.jsonl from prepare_ood_agent.py")
    ap.add_argument("--task-ids", nargs="*", type=int, default=None,
                    help="explicit task indices (override subset filter)")
    ap.add_argument("--max-concurrency", type=int, default=4)
    ap.add_argument("--max-num-steps", type=int, default=30)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-dir", default=str(REPO / "logs_tau"))
    args = ap.parse_args()

    patch_litellm_routing(args.agent_model, args.agent_api_base,
                          args.user_model, args.user_api_base)

    # Import AFTER patch so tau_bench's `completion` name refs are already in-module.
    # (Actually patch_litellm_routing has already imported them.)
    from tau_bench.types import RunConfig
    from tau_bench.run import run

    subset_path = Path(args.subset)
    if args.task_ids:
        task_ids, by_id = args.task_ids, {}
    else:
        task_ids, by_id = load_subset(subset_path, args.env)

    print(f"=== τ-bench {args.env} ===")
    print(f"  agent      = {args.agent_model:24s} @ {args.agent_api_base}")
    print(f"  user_sim   = {args.user_model:24s} @ {args.user_api_base}")
    print(f"  task_ids   = {task_ids}  (n={len(task_ids)})")
    print(f"  strategy   = tool-calling   user_strategy = {args.user_strategy}")
    print()

    config = RunConfig(
        env=args.env,
        model=args.agent_model,
        model_provider=args.provider,
        user_model=args.user_model,
        user_model_provider=args.user_provider,
        user_strategy=args.user_strategy,
        task_split="test",
        task_ids=task_ids,
        agent_strategy="tool-calling",
        temperature=args.temperature,
        seed=args.seed,
        max_concurrency=args.max_concurrency,
        log_dir=args.log_dir,
    )

    results = run(config)

    art_dir = REPO / "artifacts" / "inference" / args.agent_model
    art_dir.mkdir(parents=True, exist_ok=True)
    res_dir = REPO / "results" / args.agent_model
    res_dir.mkdir(parents=True, exist_ok=True)

    art_path = art_dir / f"taubench_{args.env}.jsonl"
    res_path = res_dir / f"taubench_{args.env}.jsonl"

    correct = 0
    with art_path.open("w", encoding="utf-8") as af, res_path.open("w", encoding="utf-8") as rf:
        for r in results:
            task_id = f"{args.env}_{r.task_id}"
            sub_row = by_id.get(task_id, {})
            score = float(r.reward >= 0.5)
            correct += int(score == 1.0)

            traj_str = json.dumps(r.traj, ensure_ascii=False, default=str)
            af.write(json.dumps({
                "id": task_id,
                "instruction": sub_row.get("instruction", ""),
                "response_gold": sub_row.get("response_gold", ""),
                "model_response": traj_str,
                "model": args.agent_model,
                "dataset": f"taubench_{args.env}",
                "dataset_type": "agentic",
                "score": score,
                "meta": {
                    "raw_reward": r.reward,
                    "info": r.info,
                    "trial": r.trial,
                    "n_messages": len(r.traj or []),
                },
            }, ensure_ascii=False) + "\n")

            rf.write(json.dumps({
                "id": task_id,
                "instruction": sub_row.get("instruction", ""),
                "response": sub_row.get("response_gold", ""),
                "generated_response": traj_str,
                "score": score,
                "dataset": f"taubench_{args.env}",
                "dataset_type": "agentic",
            }, ensure_ascii=False) + "\n")

    n = len(results)
    print(f"\n=== {args.agent_model} on taubench_{args.env}: {correct}/{n} = {correct/n:.3f} ===")
    print(f"  artifacts -> {art_path}")
    print(f"  results   -> {res_path}")


if __name__ == "__main__":
    main()
