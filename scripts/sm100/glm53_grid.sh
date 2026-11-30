#!/usr/bin/env bash
# Run the selected EP8 cohorts. Restarting this wrapper never repeats an archived GPU run.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
grid=$(realpath -e "${1:?pass the persistent grid directory}")
native32=${2:-/data0/home/admin/workspace/glm53-work/formal.aR8JB7wm/results}
export GLM_GRID_ROOT="$grid"
exec 7>"$grid/grid.lock"
flock -n 7 || { echo "This grid is already being executed."; exit 75; }
sizes=(32 64 128)
case "$native32" in
  --bs64-only|--self-route-bs64|--canonical-pair-bs64|--ports-bs64|--natureal-bs64) sizes=(64) ;;
  --fast-grid) sizes=(64 128 256) ;;
  --*) echo "Unknown grid mode: $native32" >&2; exit 2 ;;
esac
if (( $# > 2 )) && [[ $# != 3 || $native32 != --canonical-pair-bs64 ]]; then
  echo 'A completed control directory is supported only for the BS64 canonical pair.' >&2; exit 2
fi
status=0
for b in "${sizes[@]}"; do
  index="$grid/job-$b"
  if [[ ! -s $index ]]; then
    job=$(mktemp -d "$(dirname "$grid")/formal.b$b-XXXXXXXX")
    echo "$job" > "$index"
  fi
  job=$(cat "$index")
  dest="$job/receipt/$(basename "$job")"
  if [[ -s $job/published-sha ]]; then
    echo "Skipping published $job ($(cat "$job/published-sha"))"
  elif [[ -s $dest/receipt.json ]]; then
    # The private measurement has already finished; only retry delivery.
    if ! python3 "$repo/scripts/sm100/glm53_publish.py" "$dest" > "$job/publish-url.tmp"; then
      status=1
      continue
    fi
    mv "$job/publish-url.tmp" "$job/published-sha"
  elif [[ -e $job/results ]]; then
    echo "Incomplete previous process at $job. Preserve its logs and completed arms for recovery." >&2
    status=1
    continue
  else
    if [[ $native32 == --bs64-only || $native32 == --self-route-bs64 || $native32 == --canonical-pair-bs64 || $native32 == --ports-bs64 || $native32 == --natureal-bs64 ]]; then
      export GLM_MODEL=${GLM_MODEL:-/mnt/hf3fs/3fs/models/GLM-5.3-FP4Moe-FP8ue8m0}
      CUDA_VISIBLE_DEVICES='' python3 "$repo/scripts/sm100/glm53_wait_model.py" "$GLM_MODEL"
    fi
    if [[ $native32 == --fast-grid || $native32 == --bs64-only || $native32 == --self-route-bs64 || $native32 == --canonical-pair-bs64 || $native32 == --ports-bs64 || $native32 == --natureal-bs64 ]]; then
      args=(--fast-grid "$b")
      if [[ $native32 == --self-route-bs64 || $native32 == --canonical-pair-bs64 || $native32 == --ports-bs64 || $native32 == --natureal-bs64 ]]; then
        args=("$native32" "${GLM_BS64_HISTORY:-$(dirname "$grid")/formal.b64-fjrShEpV/results}")
        if [[ $# == 3 ]]; then args+=("$3"); fi
      fi
      if ! bash "$repo/scripts/sm100/glm53_execute.sh" "$job" "${args[@]}"; then
        if [[ -s $dest/receipt.json && ! -s $job/published-sha ]]; then
          if python3 "$repo/scripts/sm100/glm53_publish.py" "$dest" > "$job/publish-url.tmp"; then
            mv "$job/publish-url.tmp" "$job/published-sha"
          else
            status=1
          fi
        fi
      fi
    else
      bash "$repo/scripts/sm100/glm53_execute.sh" "$job" --source-grid "$b" "$native32" || status=1
    fi
  fi
  if [[ ! -s $dest/receipt.json ]] || ! python3 -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["exit_code"])' "$dest/receipt.json"; then
    status=1
  fi
done
exit "$status"
