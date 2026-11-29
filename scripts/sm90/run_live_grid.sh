#!/usr/bin/env bash
# One shared H20 EP8 group, fifteen independently generated arms. Reuse completed rows.
set -eo pipefail
[[ $# == 1 ]] || { echo 'usage: bash scripts/sm90/run_live_grid.sh JOB'; exit 2; }
cd "$(git rev-parse --show-toplevel)"
job=$(realpath -e "$1")
exec 8>"$job/live-grid.lock"
flock -n 8 || { echo 'another launcher is using this job'; exit 2; }
sha=$(git rev-parse HEAD)
if [[ -f $job/measurement.sha ]]; then
  [[ $(cat "$job/measurement.sha") == "$sha" ]] || exit 2
else
  echo "$sha" > "$job/measurement.sha"
fi
export MODEL=${SM90_LOCAL_MODEL:-/mnt/fuse/models/DeepSeek-V4.1-Flash}
data=/mnt/dsv41/nanjun.cp/MoE-Bench-Experiments/datasets
export DATASET="${SM90_LIVE_DATASET:-$data/dsv4-flash_online_input_ids_26-10-08_1.jsonl,$data/dsv4-flash_online_input_ids_26-10-08_2.jsonl}"
test -s "$MODEL/model.safetensors.index.json"
export NCCL_IB_HCA=mlx5_4:1,mlx5_5:1,mlx5_9:1,mlx5_17:1,mlx5_21:1,mlx5_29:1
export NVSHMEM_HCA_LIST="$NCCL_IB_HCA"
# Isolate the task from switches left by older experiments in the executor's shell.
for key in ${!GC_MOE_@} ${!SM90_@}; do unset "$key"; done
source config/experiment.env
source scripts/env.sh
export PYTHONPATH="$PWD/source:$PWD/patches:$PWD/integration" GC_MOE_SRC="$PWD/source"
export SM90_LIVE_GRID=1 SM90_FULL_MODEL_FOUR=1 GC_MOE_MATRIX_SIZE=24 GC_MOE_EP8_LINEAR=1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
export WORLD=8 GPU_UTIL=0.90 ENFORCE_EAGER=0 CUDAGRAPH_MODE=FULL_DECODE_ONLY
export GC_MOE_SHARED_IN_GC=1 GC_MOE_SM90_SPLIT_SHARED=1 GC_MOE_SM90_SPLIT_SHARED_M=32
export GC_MOE_SM90_DISPATCH_SMS=6 GC_MOE_SM90_PLAN_DISPATCH=1 GC_MOE_SM90_SM_REUSE=0
export GC_MOE_ECOPLB_PER_LAYER=1 GC_MOE_ECO_PER_LAYER=1 GC_MOE_SLOT_PLACEMENT=identity
export GC_MOE_ECO_WB=26 GC_MOE_ECO_WA=1 GC_MOE_ECO_COSTFN=0 GC_MOE_ECO_FINE_AUCTION=0
export GC_MOE_ECO_ROUNDS=1 GC_MOE_ECO_COLD_ROUNDS=6 GC_MOE_ECO_MAX_COPIES=8 GC_MOE_EPLB_WINDOW=1000
export GC_MOE_MB_CLAIM=1 GC_MOE_SM90_PULL_TMA=1 GC_MOE_SM90_STREAM_M_BLOCKS=1 GC_MOE_BLOCK_M_FORCE=0
export GC_MOE_LONG_COST=1 GC_MOE_STEP_PROFILE=1 GC_MOE_ECO_TRACE=1 GC_MOE_PULL_TRACE=1 GC_MOE_FINE_TRACE=0
export GC_MOE_IR_STEP=0 GC_MOE_LAYERS=40 GC_MOE_NO_PREFETCH=1 GC_MEASURE_LOAD=0
py="$GC_ENV/bin/python"
report=scripts/sm90/live_grid_report.py
exec 9>/home/admin/workspace/aop_lab/app_source/sm90_persist_20261123/h20-eight.lock
# This task targets the existing eight-H20 node; honor the scheduler mask as-is.
inventory=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader)
awk -F, '$2 !~ /NVIDIA H20/ {bad=1} END {exit (NR != 8 || bad)}' <<< "$inventory"
printf '%s\n' "$inventory" > "$job/hardware.csv"
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
  mask_count=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
  [[ $mask_count == 8 ]] || { echo 'need an assigned eight-GPU group'; exit 2; }
fi
idle() {
  local apps snapshot
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
  [[ -z $apps ]] || return 1
  snapshot=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits) || return 1
  awk -F ', *' '$1 ~ /^0$/ && $2 ~ /^[0-9]+$/ && $2 <= 1024 {n++} END {exit (NR!=8 || n!=8)}' <<< "$snapshot"
}
acquire() {
  while true; do
    flock 9
    if idle && sleep 5 && idle; then return; fi
    flock -u 9
    echo "$(date -Is) waiting for all eight H20s to be idle"
    sleep 60
  done
}
bash scripts/warm_page_cache.sh "$MODEL" > "$job/weights.log" 2>&1
for size in 32 64 128 256 512; do
  export GC_MOE_SOURCE_BATCH=$size GC_MOE_MATRIX_BS=$((8*size))
  export MAX_BATCHED=2048
  if (( GC_MOE_MATRIX_BS > MAX_BATCHED )); then export MAX_BATCHED=$GC_MOE_MATRIX_BS; fi
  export GC_MOE_CAPACITY=$MAX_BATCHED GC_MOE_BOUND=$MAX_BATCHED
  for arm in vanilla rr eco; do
    dst="$job/bs$size/$arm"
    mkdir -p "$dst"
    if [[ -s $dst/row.json ]]; then continue; fi
    if [[ ! -s $dst/run.json ]]; then
      for saved in "$dst"/attempt-*/run.json; do
        [[ -s $saved ]] || continue
        ln -sfn "$(basename "$(dirname "$saved")")" "$dst/finished"
        ln -sfn finished/run.json "$dst/run.json"
        break
      done
    fi
    if [[ ! -s $dst/run.json ]]; then
      export GC_MOE_MATRIX_ARM=$arm GC_MOE_ECO=0 GC_MOE_EPLB=0 GC_MOE_EPLB_NO_REARRANGE=1
      export GC_MOE_EPLB_EXTRA_PER_RANK=0 GC_MOE_SM90_TAIL_L1=0
      if [[ $arm != vanilla ]]; then export GC_MOE_EPLB=1 GC_MOE_EPLB_NO_REARRANGE=0 GC_MOE_EPLB_EXTRA_PER_RANK=1; fi
      if [[ $arm == eco ]]; then export GC_MOE_ECO=1 GC_MOE_EPLB_EXTRA_PER_RANK=8 GC_MOE_SM90_TAIL_L1=1; fi
      attempt=$(mktemp -d "$dst/attempt-XXXXXXXX")
      acquire
      echo "$(date -Is) starting BS$size/rank $arm on eight idle H20s"
      rc=0
      "$py" -u scripts/sm90/live_grid.py "$attempt" > "$attempt/runner.log" 2>&1 || rc=$?
      flock -u 9
      echo "$rc" > "$attempt/exit-code.txt"
      if (( rc )); then echo "failed: $attempt/runner.log"; continue; fi
      # Atomic pointer to the completed arm; a later report retry consumes the same files.
      ln -sfn "$(basename "$attempt")" "$dst/finished"
      ln -sfn finished/run.json "$dst/run.json"
    fi
    if "$py" "$report" arm "$dst/finished"; then
      ln -sfn finished/row.json "$dst/row.json"
      "$py" "$report" merge "$job"
    else
      echo "offline report needs attention: $dst/finished"
    fi
  done
done
"$py" "$report" complete "$job"
