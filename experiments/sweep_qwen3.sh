#!/bin/bash
# Orchestrate the Qwen3 inference sweep: wait for 1.7B (already running) → 4B → 8B → 14B → 32B.
# Each step waits for GPU room, creates an experiment run, runs inference on 19 datasets,
# writes metrics.json, and commits the run to the registry.

set -u  # NOT -e: we want to continue past per-model failures

REPO=/data1/wwx/RouterXBench
CONDA=/data1/wwx/miniconda3
DATASETS="alpaca_10k,big_math_10k,magpie_5k,mmlu_test,math,mmlu_pro_biology,mmlu_pro_business,mmlu_pro_chemistry,mmlu_pro_computer_science,mmlu_pro_economics,mmlu_pro_engineering,mmlu_pro_health,mmlu_pro_history,mmlu_pro_law,mmlu_pro_math,mmlu_pro_other,mmlu_pro_philosophy,mmlu_pro_physics,mmlu_pro_psychology"

source "$CONDA/etc/profile.d/conda.sh"
conda activate routerxbench
export NCCL_P2P_DISABLE=1
cd "$REPO"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# Pick GPU 1 or 3 with at least <threshold_mib> free. Echoes the GPU id, or empty if none.
pick_gpu() {
    local threshold_mib=$1
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | \
        awk -F", " -v t="$threshold_mib" '($1==1 || $1==3) && $2 >= t {print $1; exit}'
}

# Block until pick_gpu returns non-empty.
wait_for_gpu() {
    local threshold=$1
    local found=""
    while [ -z "$found" ]; do
        found=$(pick_gpu "$threshold")
        if [ -z "$found" ]; then
            log "  waiting for GPU 1 or 3 with >= ${threshold}MiB free ..."
            sleep 60
        fi
    done
    echo "$found"
}

# Block until BOTH GPU 1 and GPU 3 have at least <threshold> free (for 32B TP=2).
wait_for_both_gpus() {
    local threshold=$1
    while true; do
        local g1 g3
        g1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
        g3=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 3)
        if [ "$g1" -ge "$threshold" ] && [ "$g3" -ge "$threshold" ]; then
            return 0
        fi
        log "  waiting for both GPU 1 and 3 with >= ${threshold}MiB; current 1=${g1}, 3=${g3} ..."
        sleep 90
    done
}

# After inference finishes, write a metrics.json under the run dir.
write_metrics() {
    local run_dir=$1
    local model=$2
    python - "$run_dir" "$model" <<'PYEOF'
import json, sys
from pathlib import Path
run_dir = Path(sys.argv[1])
model = sys.argv[2]
art = Path("artifacts/inference") / model
summary = {}
for ds_file in sorted(art.glob("*.jsonl")):
    n = sum(1 for _ in open(ds_file))
    summary[ds_file.stem] = n
metrics = {
    "model": model,
    "datasets_completed": len(summary),
    "rows_per_dataset": summary,
    "total_rows": sum(summary.values()),
}
out = run_dir / "metrics.json"
out.write_text(json.dumps(metrics, indent=2))
print(f"wrote {out}: {metrics['datasets_completed']} datasets, {metrics['total_rows']} rows")
PYEOF
}

# Sanity-check: warn if any artifact contains <think>
sanity_check_think() {
    local model=$1
    python - "$model" <<'PYEOF'
import json, sys
from pathlib import Path
model = sys.argv[1]
warns = 0
for f in sorted(Path("/data1/wwx/RouterXBench/artifacts/inference").joinpath(model).glob("*.jsonl")):
    with open(f) as ff:
        for line in ff:
            d = json.loads(line)
            if "<think>" in d.get("model_response", ""):
                print(f"WARN {model}/{f.name}: contains <think>")
                warns += 1
                break
print(f"sanity {model}: {warns} datasets had <think> leak")
PYEOF
}

# Run inference for one model. Args: model_short_name, gpu_arg, tp, gmu, max_len
run_model() {
    local model=$1
    local gpu_arg=$2
    local tp=$3
    local gmu=$4
    local max_len=$5

    log "=========================="
    log "STARTING: $model on GPU $gpu_arg (tp=$tp, gmu=$gmu)"
    log "=========================="

    local run_dir
    run_dir=$(python src/utils/new_run.py \
        --model "$model" \
        --dataset all_math_mmlu \
        --router none \
        --tag inference-sweep \
        --eval-datasets "$DATASETS")
    log "run_dir=$run_dir"

    local t0=$SECONDS
    if python src/utils/run_inference.py \
        --model "/data1/wwx/models/$model" \
        --datasets "$DATASETS" \
        --gpu "$gpu_arg" \
        --tp "$tp" \
        --gpu-memory-utilization "$gmu" \
        --max-model-len "$max_len" \
        2>&1 | tee "$run_dir/log.txt"; then
        local dt=$((SECONDS - t0))
        log "$model finished OK in ${dt}s"
        write_metrics "$run_dir" "$model" | tee -a "$run_dir/log.txt"
        python src/utils/commit_run.py "$run_dir" | tee -a "$run_dir/log.txt"
        sanity_check_think "$model" | tee -a "$run_dir/log.txt"
    else
        local dt=$((SECONDS - t0))
        log "$model FAILED after ${dt}s"
        write_metrics "$run_dir" "$model" | tee -a "$run_dir/log.txt"
        python src/utils/commit_run.py "$run_dir" --status failed | tee -a "$run_dir/log.txt"
    fi
}

#############################
# Stage 0: wait for the already-running 1.7B sweep to exit,
# then commit it.
#############################
LB17_RUN_DIR="$REPO/experiments/runs/2026-05-20_010835__qwen3-1.7b__all-math-mmlu__none__inference-sweep"
log "Stage 0: wait for current 1.7B run_inference.py to finish ..."
while pgrep -f "run_inference.py --model /data1/wwx/models/Qwen3-1.7B" >/dev/null; do
    sleep 60
done
log "  1.7B process exited"
if [ -d "$LB17_RUN_DIR" ]; then
    write_metrics "$LB17_RUN_DIR" "Qwen3-1.7B" | tee -a "$LB17_RUN_DIR/log.txt"
    python src/utils/commit_run.py "$LB17_RUN_DIR" | tee -a "$LB17_RUN_DIR/log.txt"
    sanity_check_think "Qwen3-1.7B" | tee -a "$LB17_RUN_DIR/log.txt"
fi

#############################
# Stage 1-3: 4B → 8B → 14B (single GPU each)
#############################
for cfg in "Qwen3-4B-Instruct-2507 25000 0.35 8192" \
           "Qwen3-8B 35000 0.45 8192" \
           "Qwen3-14B 50000 0.60 8192"; do
    read -r MODEL THRESH GMU MAXLEN <<< "$cfg"
    log "Stage: $MODEL"
    GPU=$(wait_for_gpu "$THRESH")
    log "  picked GPU=$GPU"
    run_model "$MODEL" "$GPU" 1 "$GMU" "$MAXLEN"
done

#############################
# Stage 4: 32B (TP=2 across GPU 1 + 3)
#############################
log "Stage: Qwen3-32B (TP=2)"
wait_for_both_gpus 40000
run_model "Qwen3-32B" "1,3" 2 0.80 8192

log "=========================="
log "SWEEP COMPLETE"
log "=========================="
ls -la "$REPO/artifacts/inference/"
for d in "$REPO"/artifacts/inference/*/; do
    n=$(ls "$d"*.jsonl 2>/dev/null | wc -l)
    sz=$(du -sh "$d" | awk '{print $1}')
    log "  $(basename "$d"): $n files, $sz"
done
