#!/bin/bash
# Retry HS extraction with batch_size=2 + expandable_segments to handle big models.
# extract_hs.py's skip-if-exists logic handles already-done (model, task) pairs.
set -u

REPO=/data1/wwx/RouterXBench
source /data1/wwx/miniconda3/etc/profile.d/conda.sh
conda activate routerxbench
export NCCL_P2P_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$REPO"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

declare -a plan=(
  "Qwen3-4B-Instruct-2507   3        2"
  "Qwen3-8B                 3        2"
  "Qwen3-14B                3        2"
  "Qwen3-32B                0,1,2,3  1"
)

for row in "${plan[@]}"; do
    MODEL=$(echo "$row" | awk '{print $1}')
    GPUS=$(echo "$row"  | awk '{print $2}')
    BS=$(echo "$row"    | awk '{print $3}')
    log "=========================="
    log "HS retry: $MODEL on GPU=$GPUS  bs=$BS"
    log "=========================="
    export CUDA_VISIBLE_DEVICES="$GPUS"
    if python src/utils/extract_hs.py --models "$MODEL" --num-gpus 1 --batch-size "$BS"; then
        log "$MODEL: OK"
    else
        log "$MODEL: FAILED"
    fi
done

log "=========================="
log "HS RETRY COMPLETE"
log "=========================="
echo "===Final inventory==="
ls /data1/wwx/hs/*.pt 2>/dev/null | wc -l
ls /data1/wwx/hs/mmlu_pro/*.pt 2>/dev/null | wc -l
du -sh /data1/wwx/hs/
