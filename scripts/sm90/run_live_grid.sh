#!/usr/bin/env bash
# Live H20 EP8 sweeps and targeted peak studies. Reuse completed rows.
set -eo pipefail
sizes=(32 64 128 256 512)
arms=(vanilla rr eco)
peak_study=0
second_study=0
live24=0
five_arms=0
main_table=0
rr8_only=0
replica_pair=0
self_route_pair=0
dispatch_table_pair=0
combine_port=0
control_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $# == 3 && ( $2 == --live24 || $2 == --live30 || $2 == --main-table30 || $2 == --rr8-only ) && $3 =~ ^(32|64|128|256|512|1024)$ ]]; then
  sizes=("$3")
  arms=(vanilla rr eco8 eco12)
  live24=1
  if [[ $2 != --live24 ]]; then
    if [[ $2 == --main-table30 ]]; then main_table=1; fi
    five_arms=1
    arms=(vanilla rr rr8 eco8 eco12)
    if [[ $2 == --rr8-only ]]; then rr8_only=1; arms=(rr8); fi
  fi
elif [[ $# == 3 && $2 == --combine-port ]]; then
  sizes=(64)
  arms=(eco8_eager_combine)
  history=$(realpath -e "$3")
  combine_port=1
  replica_pair=1
  live24=1
elif [[ $# == 2 && $2 == --dispatch-table-pair ]]; then
  sizes=(64)
  arms=(eco8_static eco8_dispatch_tables)
  replica_pair=1
  dispatch_table_pair=1
  live24=1
elif [[ $# == 2 && $2 == --self-route-pair ]]; then
  sizes=(64)
  arms=(eco8_static eco8_selfroute)
  replica_pair=1
  self_route_pair=1
  live24=1
elif [[ $# == 2 && $2 == --static-replica-pair ]]; then
  sizes=(64)
  arms=(eco8_scan eco8_static)
  replica_pair=1
  live24=1
elif [[ $# == 3 && $2 == --peak-study && $3 =~ ^(128|256)$ ]]; then
  sizes=("$3")
  arms=(rr eco eco_peak)
  peak_study=1
elif [[ $# == 2 && $2 == --second-peak ]]; then
  sizes=(256)
  arms=(eco_peak2)
  peak_study=1
  second_study=1
elif [[ $# != 1 ]]; then
  echo 'usage: run_live_grid.sh JOB [--peak-study 128|256 | --second-peak | --static-replica-pair | --self-route-pair | --dispatch-table-pair | --combine-port HISTORICAL_STATIC_ARM | --live24|--live30|--main-table30|--rr8-only BS]' >&2; exit 2
fi
cd "$(git rev-parse --show-toplevel)"
job=$(realpath -e "$1")
# The supplement owns only rr8 and starts after the old four-arm receipt for this BS.
grid_lock=live-grid
if (( rr8_only )); then grid_lock=rr8-grid; fi
exec 8>"$job/$grid_lock.lock"
flock -n 8 || { echo 'another launcher is using this job'; exit 2; }
stamp="live15-peak2"
if (( peak_study )); then stamp="peak-study-${sizes[0]}"; fi
if (( second_study )); then stamp="second-peak-256"; fi
if (( live24 )); then stamp="live24-shared-dispatch-plan"; fi
if (( main_table )); then stamp="h20-main-table30-static"; fi
if (( replica_pair )); then stamp="static-replicas-eco8-bs64"; fi
if (( self_route_pair )); then stamp="self-route-eco8-bs64"; fi
if (( dispatch_table_pair )); then stamp="dispatch-tables-eco8-bs64"; fi
if (( combine_port )); then stamp="eager-combine-eco8-bs64"; fi
if [[ -f $job/mode ]]; then
  [[ $(cat "$job/mode") == "$stamp" ]] || { echo "job belongs to another experiment" >&2; exit 2; }
elif (( peak_study || live24 )) && [[ -e $job/measurement.sha ]]; then
  echo 'peak study needs its own job directory' >&2; exit 2
else
  echo "$stamp" > "$job/mode"
fi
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
if (( live24 )); then export SM90_LIVE_24=1 GC_MOE_SM90_SHARED_DISPATCH_PLAN=1; fi
if (( main_table )); then
  export SM90_MAIN_TABLE_ONLY=1 GC_MOE_ECO_TRACE=0 GC_MOE_PULL_TRACE=0 GC_MOE_STEP_PROFILE=0
  export GC_MOE_SM90_STATIC_REPLICAS=1 GC_MOE_SM90_SELF_ROUTE=0 GC_MOE_SM90_DISPATCH_TABLES=0 GC_MOE_SM90_EAGER_COMBINE=0
fi
if (( replica_pair )); then
  export SM90_REPLICA_PAIR=1 SM90_REPLICA_BASE="$job/bs64/${arms[0]}/finished"
  export SM90_SELF_ROUTE_PAIR=$self_route_pair SM90_DISPATCH_TABLE_PAIR=$((dispatch_table_pair || combine_port))
fi
if (( combine_port )); then
  public=docs/trace_executor_20261119/sm90_h20_dispatch_tables_pair_results/eco8_static
  cmp "$public/run.json" "$history/run.json"
  cmp "$public/row.json" "$history/row.json"
  require_history() {
    [[ -s $history/$1 ]] || { echo "historical control missing: $history/$1" >&2; return 1; }
  }
  for file in installed-slots.npy sample.json; do require_history "$file"; done
  for rank in {0..7}; do
    for phase in stats measure; do
      require_history "$phase-routes-r$rank.npz"
      require_history "$phase-route-hashes-r$rank.json"
    done
    for file in "last-pulls-r$rank.npz" "sample-r$rank.npz" "s0000-r$rank.npz" "final-plan-r$rank.npz" "plan-stages-r$rank.npy"; do
      require_history "$file"
    done
  done
  control="$job/bs64/eco8_static"
  mkdir -p "$control"
  if [[ ! -e $control/finished ]]; then ln -s "$history" "$control/finished"; fi
  [[ $(realpath -e "$control/finished") == "$history" ]]
  export SM90_REPLICA_BASE="$history"
fi
py="$GC_ENV/bin/python"
report="$control_dir/live_grid_report.py"
exec 9>/home/admin/workspace/aop_lab/app_source/sm90_persist_20261123/h20-eight.lock
# This task targets the existing eight-H20 node; honor the scheduler mask as-is.
inventory=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader)
awk -F, '$2 !~ /NVIDIA H20/ {bad=1} END {exit (NR != 8 || bad)}' <<< "$inventory"
printf '%s\n' "$inventory" > "$job/hardware.csv"
if (( combine_port )); then cmp "$job/hardware.csv" "$public/../hardware.csv"; fi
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

run_attempt() {
  attempt=$(mktemp -d "$dst/attempt-XXXXXXXX")
  ln -sfn "$(basename "$attempt")" "$dst/last-attempt"
  acquire
  echo "$(date -Is) starting BS$size/rank $variant on eight idle H20s"
  printf 'GPU_UTIL=%s\nNCCL_IB_DISABLE=%s\n' "$GPU_UTIL" "$NCCL_IB_DISABLE" > "$attempt/resources.env"
  rc=0
  if (( live24 )); then
    # vLLM may leave workers after a CUDA OOM. Isolate this attempt so
    # those workers cannot indefinitely block the next idle-GPU check.
    set +m
    setsid "$py" -u scripts/sm90/live_grid.py "$attempt" > "$attempt/runner.log" 2>&1 &
    arm_pid=$!
    wait "$arm_pid" || rc=$?
    if kill -0 -- "-$arm_pid" 2>/dev/null; then
      kill -TERM -- "-$arm_pid" 2>/dev/null || true
      for _ in {1..10}; do kill -0 -- "-$arm_pid" 2>/dev/null || break; sleep 1; done
      kill -KILL -- "-$arm_pid" 2>/dev/null || true
    fi
  else
    "$py" -u scripts/sm90/live_grid.py "$attempt" > "$attempt/runner.log" 2>&1 || rc=$?
  fi
  flock -u 9
  echo "$rc" > "$attempt/exit-code.txt"
}
bash scripts/warm_page_cache.sh "$MODEL" > "$job/weights.log" 2>&1
for size in "${sizes[@]}"; do
  export GC_MOE_SOURCE_BATCH=$size GC_MOE_MATRIX_BS=$((8*size))
  export MAX_BATCHED=2048
  if (( GC_MOE_MATRIX_BS > MAX_BATCHED )); then export MAX_BATCHED=$GC_MOE_MATRIX_BS; fi
  export GC_MOE_CAPACITY=$MAX_BATCHED GC_MOE_BOUND=$MAX_BATCHED
  if (( main_table && size >= 512 )); then
    export SM90_LOCAL_WORKSPACE=1 GC_MOE_CAPACITY=$size GC_MOE_BOUND=$size
  fi
  for variant in "${arms[@]}"; do
    arm=$variant
    if [[ $variant == rr8 ]]; then arm=rr; fi
    export GC_MOE_SM90_PEAK_MOVE=0 GC_MOE_SM90_PEAK_SECOND_MIN_GAIN=0 GC_MOE_SM90_READY_CLOCKS=$((peak_study || live24))
    # The live ECO arm uses two peak moves. The study's ECO and eco_peak
    # controls explicitly select zero and one move, respectively.
    if [[ $variant == eco8 || $variant == eco12 || $variant == eco_peak || $variant == eco_peak2 || ( $variant == eco && $peak_study == 0 ) ]]; then
      arm=eco
      export GC_MOE_SM90_PEAK_MOVE=1
      if [[ $variant != eco_peak ]]; then export GC_MOE_SM90_PEAK_SECOND_MIN_GAIN=7; fi
    fi
    if (( main_table )) && [[ $arm != eco ]]; then export GC_MOE_SM90_READY_CLOCKS=0; fi
    if (( replica_pair )); then
      arm=eco
      export GC_MOE_SM90_STATIC_REPLICAS=1 GC_MOE_SM90_SELF_ROUTE=0 GC_MOE_SM90_DISPATCH_TABLES=0
      if [[ $variant == eco8_dispatch_tables ]]; then export GC_MOE_SM90_DISPATCH_TABLES=1; fi
      export SM90_PAIR_REPLAY=0 GC_MOE_SM90_PEAK_MOVE=1 GC_MOE_SM90_PEAK_SECOND_MIN_GAIN=7
      if [[ $variant == eco8_scan ]]; then export GC_MOE_SM90_STATIC_REPLICAS=0; fi
      if [[ $variant == eco8_selfroute ]]; then export GC_MOE_SM90_SELF_ROUTE=1; fi
      if (( combine_port )); then export GC_MOE_SM90_EAGER_COMBINE=1; fi
      if (( combine_port )) || [[ $variant == "${arms[1]}" ]]; then
        export SM90_PAIR_REPLAY=1
        test -s "$SM90_REPLICA_BASE/row.json" || { echo "baseline route bank incomplete"; exit 1; }
      fi
    fi
    dst="$job/bs$size/$variant"
    mkdir -p "$dst"
    if [[ -s $dst/row.json || ( $live24 == 1 && -s $dst/oom.txt ) ]]; then continue; fi
    if (( live24 )); then export SM90_LIVE_ARM=$variant; fi
    if (( replica_pair )); then export SM90_LIVE_ARM=eco8; fi
    if [[ ! -s $dst/run.json ]]; then
      for saved in "$dst"/attempt-*/run.json; do
        [[ -s $saved ]] || continue
        if (( dispatch_table_pair || combine_port )) && [[ ! -s $(dirname "$saved")/sample.json ]]; then continue; fi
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
      if [[ $variant == rr8 ]]; then export GC_MOE_EPLB_EXTRA_PER_RANK=8; fi
      if [[ $variant == eco12 ]]; then export GC_MOE_EPLB_EXTRA_PER_RANK=12; fi
      resource_retry=0
      transport_retry=0
      if (( main_table )); then export GPU_UTIL=0.90 NCCL_IB_DISABLE=0; fi
      while true; do
        run_attempt
        if (( rc == 0 )) || [[ -s $attempt/run.json ]]; then break; fi
        if (( main_table && size >= 512 )); then
          if (( ! resource_retry )); then
            if grep -Eiq 'no available memory for (the )?cache blocks|prefill did not reach|KV cache.*(too small|insufficient)|larger than.*KV cache' "$attempt/runner.log"; then
              export GPU_UTIL=0.94
              resource_retry=1
              continue
            elif grep -Eiq 'OutOfMemoryError|CUDA out of memory|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY' "$attempt/runner.log"; then
              # Leave more workspace/headroom outside vLLM's KV reservation.
              export GPU_UTIL=0.85
              resource_retry=1
              continue
            fi
          fi
          if (( ! transport_retry )) && grep -Eq 'proxyProgressAsync|proxyServiceInitOp' "$attempt/runner.log"; then
            export NCCL_IB_DISABLE=1
            transport_retry=1
            continue
          fi
        fi
        break
      done
      if (( rc )); then
        echo "failed: $attempt/runner.log"
        if (( dispatch_table_pair || combine_port )) && [[ ! -s $attempt/sample.json ]]; then exit "$rc"; fi
        if [[ ! -s $attempt/run.json ]]; then
          if (( live24 )) && grep -Ei -m1 '(CUDA|torch([.]cuda)?[.]OutOfMemoryError|cudaErrorMemoryAllocation).*out of memory|CUDA_ERROR_OUT_OF_MEMORY|torch([.]cuda)?[.]OutOfMemoryError|cudaErrorMemoryAllocation|no available memory for (the )?cache blocks' "$attempt/runner.log" > "$attempt/oom-match.txt"; then
            cp "$attempt/oom-match.txt" "$dst/oom.txt"
          fi
          continue
        fi
      fi
      # Atomic pointer to the completed arm; a later report retry consumes the same files.
      ln -sfn "$(basename "$attempt")" "$dst/finished"
      ln -sfn finished/run.json "$dst/run.json"
    fi
    if "$py" "$report" arm "$dst/finished"; then
      ln -sfn finished/row.json "$dst/row.json"
      if (( ! peak_study && ! live24 )); then "$py" "$report" merge "$job"; fi
    else
      echo "offline report needs attention: $dst/finished"
    fi
  done
done
if (( replica_pair )); then
  args=()
  if (( self_route_pair )); then args+=(--self-route); fi
  if (( dispatch_table_pair )); then args+=(--dispatch-tables); fi
  if (( combine_port )); then args+=(--combine); fi
  CUDA_VISIBLE_DEVICES="" "$py" "$control_dir/static_replica_report.py" "$job" "${args[@]}"
elif (( live24 )); then
  receipt_args=()
  if (( five_arms )); then receipt_args+=(--include-rr8); fi
  if (( main_table )); then receipt_args+=(--main-table-only); fi
  CUDA_VISIBLE_DEVICES="" "$py" "$control_dir/live_bs_receipt.py" "$job" "${sizes[0]}" "${receipt_args[@]}"
elif (( second_study )); then
  CUDA_VISIBLE_DEVICES="" "$py" scripts/sm90/live_headroom.py "$job" "$job/analysis" --second-peak
elif (( peak_study )); then
  for variant in "${arms[@]}"; do test -s "$job/bs${sizes[0]}/$variant/row.json" || exit 1; done
  CUDA_VISIBLE_DEVICES="" "$py" scripts/sm90/live_headroom.py "$job" "$job/analysis" --study "${sizes[0]}"
else
  "$py" "$report" complete "$job"
fi
