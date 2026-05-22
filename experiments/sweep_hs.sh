#!/bin/bash
# Sweep HS extraction across all 5 Qwen3 weak models × 17 non-general datasets.
# Each model run uses device_map="auto" via num_gpus=1 in extract_hs.py
# (so a model that doesn't fit a single GPU spreads via accelerate).
# All 17 datasets are passed per model.
set -u

REPO=/data1/wwx/RouterXBench
CONDA=/data1/wwx/miniconda3
source "$CONDA/etc/profile.d/conda.sh"
conda activate routerxbench
export NCCL_P2P_DISABLE=1
cd "$REPO"

# All 5 weak models + GPU plan per model.
# Format: "MODEL  GPU_IDS"  (GPU_IDS becomes CUDA_VISIBLE_DEVICES)
declare -a plan=(
  "Qwen3-1.7B               3"
  "Qwen3-4B-Instruct-2507   3"
  "Qwen3-8B                 3"
  "Qwen3-14B                3"
  "Qwen3-32B                0,1,2,3"
)

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

for row in "${plan[@]}"; do
    MODEL=$(echo "$row" | awk '{print $1}')
    GPUS=$(echo "$row" | awk '{print $2}')
    log "=========================="
    log "HS sweep: $MODEL on GPU=$GPUS"
    log "=========================="
    export CUDA_VISIBLE_DEVICES="$GPUS"
    if python src/utils/extract_hs.py --models "$MODEL" --num-gpus 1 --batch-size 16; then
        log "$MODEL: OK"
    else
        log "$MODEL: FAILED (continuing to next)"
    fi
done

log "=========================="
log "HS SWEEP COMPLETE"
log "=========================="
ls -la "$REPO"/../hs/ "$REPO"/../hs/mmlu_pro/ 2>/dev/null | head -50
du -sh "$REPO"/../hs/ 2>/dev/null
