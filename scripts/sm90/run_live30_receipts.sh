#!/usr/bin/env bash
# The compute checkout is pinned. Only the dedicated receipt checkout follows main.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
job=$(realpath -e "${1:?pass the job directory}")
pub=$(realpath -e "${2:?pass its separate publishing worktree}")
mode_arg=${3:-}
[[ $# -eq 2 || ( $# -eq 3 && $mode_arg == --main-table30 ) ]]
[[ "$pub" != "$repo" && -f "$pub/.git" ]]
if [[ $mode_arg == --main-table30 && -e "$job/measurement.sha" ]]; then
  [[ $(cat "$job/mode") == h20-main-table30-static && $(cat "$job/measurement.sha") == "$(git rev-parse HEAD)" ]]
fi
control_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$repo"
exec 6>"$job/live30-series.lock"
flock -n 6 || { echo "The five-arm series is already running."; exit 2; }
exec 7>"$job/live24-series.lock"
own_series=0

five_rows() {
  grep -Fq '"arm": "rr8"' "$job/receipts/bs$1/status.json" 2>/dev/null
}

publish() (
  set -eu
  bs=$1
  src="$job/receipts/bs$bs"
  archive="docs/trace_executor_20261119/sm90_shared_dispatch_live24_results/bs$bs"
  reply="docs/trace_handover_20261119/REPLY_SM90_SHARED_DISPATCH_BS$bs.md"
  label="该档完整主表、状态和逐 rank 诊断"
  if [[ $mode_arg == --main-table30 ]]; then
    archive="docs/trace_executor_20261119/sm90_h20_static_main30_results/bs$bs"
    reply="docs/trace_handover_20261119/REPLY_SM90_H20_STATIC_MAIN30_BS$bs.md"
    label="该档完整主表和五臂状态"
  fi
  five_rows "$bs" || exit 1
  cd "$pub" || exit 1
  git fetch origin main || exit 1
  git rebase origin/main || { git rebase --abort || true; return 1; }
  mkdir -p "$archive" || exit 1
  cp -a "$src/." "$archive/" || exit 1
  cp "$src/README.md" "$reply" || exit 1
  printf '\n[%s](../../%s/)\n' "$label" "$archive" >> "$reply" || exit 1
  git add -- "$archive" "$reply" || exit 1
  if ! git diff --cached --quiet; then
    git commit -m "[SM90] Report five H20 arms at BS$bs per rank" || exit 1
  fi
  git push origin HEAD:main || exit 1
  git rev-parse HEAD > "$job/receipts/bs$bs.five.published"
  if (( own_series )); then cp "$job/receipts/bs$bs.five.published" "$job/receipts/bs$bs.published"; fi
)
sizes=(32 64 128 256 512 1024)
for bs in "${sizes[@]}"; do
  if [[ -s "$job/receipts/bs$bs.five.published" ]]; then continue; fi
  if ! five_rows "$bs"; then
    # An old launcher may still be working through the batch sizes. It owns
    # the old worktree and receipt until it has pushed this specific BS.
    while (( ! own_series )); do
      if flock -n 7; then own_series=1; break; fi
      if [[ -s "$job/receipts/bs$bs.published" ]]; then break; fi
      sleep 10
    done
    mode=--live30
    if [[ $mode_arg == --main-table30 ]]; then
      mode=$mode_arg
    elif [[ -s "$job/receipts/bs$bs/status.json" ]]; then
      mode=--rr8-only
    fi
    bash "$control_dir/run_live_grid.sh" "$job" "$mode" "$bs" 2>&1 | tee -a "$job/bs$bs-launcher.log" || {
      echo "BS$bs launcher failed; preserving its log and continuing."
    }
  fi
  if ! publish "$bs"; then echo "BS$bs receipt pending; continuing on the compute checkout."; fi
done
rc=0
for bs in "${sizes[@]}"; do
  if [[ ! -s "$job/receipts/bs$bs.five.published" ]]; then publish "$bs" || rc=1; fi
done
exit "$rc"
