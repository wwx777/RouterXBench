# experiments/

Records of every RouterXBench run. See repo-root `CLAUDE.md` for the full conventions.

## Layout

```
experiments/
├── README.md          ← this file
├── LOG.md             ← high-level free-form project log
├── registry.jsonl     ← append-only; one JSON line per run
└── runs/
    └── <run_id>/
        ├── config.yaml
        ├── command.sh
        ├── git_sha.txt
        ├── env.txt
        ├── metrics.json
        ├── log.txt
        └── notes.md
```

## Starting a run

```bash
RUN_DIR=$(python src/utils/new_run.py \
  --model Qwen3-8B \
  --dataset alpaca_10k \
  --router probe \
  --tag dyn-dirichlet)
echo "$RUN_DIR"
```

## Finishing a run

After `$RUN_DIR/metrics.json` exists:

```bash
python src/utils/commit_run.py "$RUN_DIR"
```

## Querying

```bash
# All Qwen3-8B runs
jq 'select(.model=="Qwen3-8B")' experiments/registry.jsonl

# Best AUROC across probe runs on alpaca_10k
jq -s 'map(select(.router_type=="probe" and .train_dataset=="alpaca_10k")) | sort_by(.metrics.auroc) | last' experiments/registry.jsonl
```
