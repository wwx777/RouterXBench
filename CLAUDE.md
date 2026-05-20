# RouterXBench — contributor & agent conventions

This file is the source of truth for **where things go** and **how runs are recorded**. Every contributor (human or agent) should read it before adding files to the repo.

## Project layout

```
RouterXBench/
├── CLAUDE.md                       ← this file
├── config.yaml                     ← runtime config (edit per run)
├── src/
│   ├── data/                       ← all JSONL datasets (canonical)
│   ├── utils/
│   │   ├── download_*.py           ← reproducible dataset fetchers
│   │   ├── new_run.py              ← bootstrap a new experiment dir
│   │   └── commit_run.py           ← mark a run as done + capture metrics
│   ├── main.py / pipeline.py / router.py / ...
├── data/                           ← symlink mirror of src/data/ (config.yaml-friendly)
├── artifacts/                      ← (model, dataset) keyed shared products
│   ├── inference/<model>/<dataset>.jsonl
│   ├── logits/<model>/<dataset>.pt
│   ├── hidden_states/<model>/<dataset>.pt
│   └── query_embeddings/<embed_model>/<dataset>.pt
├── checkpoints/                    ← trained router weights
│   └── <router_type>/<train_dataset>__<config_hash>/{model.pt, train_args.json}
└── experiments/                    ← per-run records (lightweight)
    ├── README.md                   ← folder usage
    ├── LOG.md                      ← high-level free-form project log
    ├── registry.jsonl              ← one JSON line per run; query with jq
    └── runs/<run_id>/              ← see "Run directory" below
```

Legacy paths (`results/`, `metric_results/`, `probe_save/`, `embedding_mlp/`, `hs/`) still appear in `config.yaml`. Treat them as **deprecated**: new code should write to `artifacts/` and `checkpoints/` instead. Migrate gradually.

---

## Data

- **Canonical location**: `src/data/` (JSONL, one record per line).
- A `data/` symlink mirror exists so `config.yaml`'s `data_dir: "data"` resolves to the same files.
- Don't write datasets anywhere else. New downloads → `src/utils/download_<name>.py`, output to `src/data/`.
- `*.jsonl` under `src/data/` is **not gitignored** by default; keep individual files small (< 50MB). Larger generated splits should go in `artifacts/` (gitignored).

---

## Artifacts — shared by (model, dataset)

These are the expensive products. **Skip-if-exists** is the rule.

| Kind | Path | Notes |
|------|------|-------|
| Inference output | `artifacts/inference/<model>/<dataset>.jsonl` | One record per input |
| Top-k logits / stats | `artifacts/logits/<model>/<dataset>.pt` | Used by logits-based routers |
| Per-layer hidden states | `artifacts/hidden_states/<model>/<dataset>.pt` | Used by probe routers |
| Query embeddings | `artifacts/query_embeddings/<embed_model>/<dataset>.pt` | Used by embedding-MLP routers |

Conventions:
- `<model>` = the exact directory name under `/data1/wwx/models/`, e.g. `Qwen3-8B`, `Qwen3-4B-Instruct-2507`.
- `<dataset>` = the exact key from `DatasetRegistry` in `src/data.py`, e.g. `alpaca_10k`, `mmlu_pro_biology`.
- Before generating an artifact, check if the target file exists. If yes, **reuse**; never overwrite silently. If you truly need to regenerate, delete the old file first.
- Everything under `artifacts/` is gitignored. Don't commit `.pt` files.

---

## Checkpoints — router weights

`checkpoints/<router_type>/<train_dataset>__<config_hash>/`

- `<router_type>`: `probe`, `embedding_mlp`, `deberta`, etc.
- `<train_dataset>`: the training set key.
- `<config_hash>`: first 8 chars of `sha256(json.dumps(train_args, sort_keys=True))`.

Inside the dir:
- `model.pt` (or `model.safetensors`)
- `train_args.json` — the training hyperparams used (so the hash is reconstructible)
- `metrics.json` — final training metrics (loss curve summary, val AUROC, etc.)

---

## Run directory

Each invocation that produces a publishable number lives under `experiments/runs/<run_id>/`.

`<run_id>` format: `YYYY-MM-DD_HHMMSS__<model>__<dataset>__<router>[__<tag>]`

Example: `2026-05-20_143012__qwen3-8b__alpaca_10k__probe-dyn-dirichlet`

Run dir contents (all small, totally under 1 MB — no weights, no `.pt`):

| File | Required | Purpose |
|------|----------|---------|
| `config.yaml` | yes | Frozen snapshot of the config used |
| `command.sh` | yes | The actual command executed |
| `git_sha.txt` | yes | Output of `git rev-parse HEAD` at run start |
| `env.txt` | yes | `pip freeze` + GPU info |
| `metrics.json` | yes | Final metrics (AUROC / LPM / MPM / HCR / etc.) |
| `log.txt` | optional | Stdout+stderr (use `tee` to populate) |
| `notes.md` | optional | Free-form observations |

**Run dirs are immutable** once committed. If you re-run, make a new one.

---

## Registry

`experiments/registry.jsonl` — append-only, one JSON object per line.

Required fields:
- `run_id` (string)
- `ts` (ISO datetime)
- `model` (string)
- `train_dataset` (string)
- `eval_datasets` (array of strings)
- `router` (string)
- `router_type` (string)
- `tag` (string or null)
- `status`: one of `started`, `done`, `failed`, `aborted`
- `metrics` (object — empty until run finishes)
- `run_dir` (string, repo-relative)
- `notes_path` (string, repo-relative)

When you call `new_run.py`, a `status=started` line is appended. When you call `commit_run.py`, the registry line is **updated in place** with `status=done` and the contents of `metrics.json`.

---

## Helper scripts

### Bootstrap a new run
```bash
RUN_DIR=$(python src/utils/new_run.py \
  --model Qwen3-8B \
  --dataset alpaca_10k \
  --router probe \
  --tag dyn-dirichlet \
  --eval-datasets "alpaca_5k_test,mmlu_test,mmlu_pro_math")
echo "$RUN_DIR"
```

This creates the run dir, writes frozen config + git_sha + env, generates a starter `command.sh`, and appends `status=started` to the registry.

### Commit metrics after the run
```bash
# Make sure $RUN_DIR/metrics.json exists, then:
python src/utils/commit_run.py "$RUN_DIR"
```

Or if the run failed:
```bash
python src/utils/commit_run.py "$RUN_DIR" --status failed
```

---

## Recommended workflow

1. Update `config.yaml` for the run (model paths, ports, GPU ids).
2. `RUN_DIR=$(python src/utils/new_run.py --model ... --dataset ... --router ... --tag ...)`
3. Edit `$RUN_DIR/command.sh` if needed, then `cd "$RUN_DIR" && bash command.sh 2>&1 | tee log.txt`
   (or run `src/main.py` directly — just make sure `$RUN_DIR/metrics.json` gets written.)
4. `python src/utils/commit_run.py "$RUN_DIR"`
5. Write `$RUN_DIR/notes.md` for anything surprising.

---

## Querying past runs

```bash
# All Qwen3-8B runs
jq 'select(.model=="Qwen3-8B")' experiments/registry.jsonl

# Best AUROC across probe runs on alpaca_10k
jq -s 'map(select(.router_type=="probe" and .train_dataset=="alpaca_10k")) | sort_by(.metrics.auroc) | last' experiments/registry.jsonl

# All failed runs from the last week
jq 'select(.status=="failed" and .ts > "2026-05-13")' experiments/registry.jsonl
```

---

## Things NOT to do

- Don't put `.pt` files in `experiments/runs/` — they belong in `artifacts/` or `checkpoints/`.
- Don't edit a completed run directory — start a new run.
- Don't write to `results/` or `metric_results/` in new code (deprecated locations).
- Don't commit anything under `artifacts/` or `checkpoints/`.
- Don't manually edit `registry.jsonl` — use the helper scripts.
- Don't disable `HF_ENDPOINT=https://hf-mirror.com` on this server — `huggingface.co` is blocked.
