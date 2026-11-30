#!/usr/bin/env bash
# One private directory per launch. Packaging and publishing can be retried separately.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
job=$(realpath "${1:?pass the formal.XXXXXXXX path created during bootstrap}")
unset GLM_FIVE_SUMMARY GLM_PORT_PAIR GC_MOE_SM100_ECO_PORT GLM_RAW_NATUREAL GLM_CANONICAL_CONTROL GLM_CANONICAL_PAIR GLM_SELF_ROUTE_REFERENCE GC_MOE_SM100_SELF_ROUTE GLM_FAST_GRID GC_MOE_SM100_COUNT_FIRST GLM_COUNT_FIRST GC_MOE_SM100_SHARED_PREFETCH GLM_SHARED_PREFETCH GC_MOE_SM100_ORDERED_START GLM_ORDERED_START GLM_PEAK_TWO GLM_DISPATCH_PAIR GLM_FIRST_L1_PAIR GLM_SLOT_TOTALS GLM_SINGLETON_COUNTS GLM_SPLIT_INDEX_REFERENCE GLM_COMPACT_B128 GLM_ECO_ONLY GLM_REFIT4 GLM_SLOT_BUDGETS GLM_ARM_LABEL GLM_GRID_SOURCE
if [[ ${2:-} == --summary-five-bs128 ]]; then
  [[ $# == 2 && -n ${CUDA_VISIBLE_DEVICES:-${SM100_GPU_UUIDS:-}} ]] || exit 2
  export GLM_FIVE_SUMMARY=1
  set -- "$1" --fast-grid 128
fi
if [[ ${2:-} == --ports-bs64 ]]; then
  [[ $# == 3 ]] || exit 2
  export GLM_PORT_PAIR=1
  set -- "$1" --self-route-bs64 "$3"
fi
if [[ ${2:-} == --natureal-bs64 ]]; then
  [[ $# == 3 ]] || { echo "expected --natureal-bs64 HISTORICAL_RESULTS" >&2; exit 2; }
  export GLM_RAW_NATUREAL=1
  set -- "$1" --self-route-bs64 "$3"
fi
if [[ ${2:-} == --canonical-pair-bs64 ]]; then
  [[ $# == 3 || $# == 4 ]] || { echo "expected --canonical-pair-bs64 INPUTS [COMPLETED_CONTROL_RESULTS]" >&2; exit 2; }
  if [[ $# == 4 ]]; then
    GLM_CANONICAL_CONTROL=$(realpath -e "$4")
    export GLM_CANONICAL_CONTROL
  fi
  export GLM_CANONICAL_PAIR=1
  set -- "$1" --self-route-bs64 "$3"
fi
if [[ ${2:-} == --self-route-bs64 ]]; then
  [[ $# == 3 ]] || { echo "expected --self-route-bs64 HISTORICAL_RESULTS" >&2; exit 2; }
  export GLM_SELF_ROUTE_REFERENCE="$3"
  set -- "$1" --fast-grid 64
fi
if [[ ${2:-} == --fast-grid ]]; then
  [[ $# == 3 && $3 =~ ^(64|128|256)$ ]] || { echo "expected --fast-grid 64|128|256" >&2; exit 2; }
  export GLM_FAST_GRID=1 GLM_GRID_SOURCE=$3 GLM_SLOT_BUDGETS=1 GLM_REFIT4=1
  unset GLM_LAUNCH_REFERENCE GLM_PRICE_REFERENCE
  set -- "$1"
fi
if [[ ${2:-} == --count-first ]]; then
  [[ $# == 3 ]] || { echo "expected --count-first previous-dispatch-pair-results" >&2; exit 2; }
  export GLM_COUNT_FIRST=1
  set -- "$1" --shared-prefetch "$3"
fi
if [[ ${2:-} == --shared-prefetch ]]; then
  [[ $# == 3 ]] || { echo "expected --shared-prefetch previous-dispatch-pair-results" >&2; exit 2; }
  export GLM_SHARED_PREFETCH=1
  set -- "$1" --peak-two "$3"
fi
if [[ ${2:-} == --ordered-start ]]; then
  [[ $# == 3 ]] || { echo "expected --ordered-start previous-dispatch-pair-results" >&2; exit 2; }
  export GLM_ORDERED_START=1
  set -- "$1" --peak-two "$3"
fi
if [[ ${2:-} == --peak-two ]]; then
  [[ $# == 3 ]] || { echo "expected --peak-two previous-dispatch-pair-results" >&2; exit 2; }
  export GLM_PEAK_TWO=1
  set -- "$1" --split-index "$3"
fi
if [[ ${2:-} == --dispatch-counts-pair ]]; then
  [[ $# == 3 ]] || { echo "expected --dispatch-counts-pair previous-inputs" >&2; exit 2; }
  export GLM_DISPATCH_PAIR=1
  set -- "$1" --split-index "$3"
fi
if [[ ${2:-} == --first-l1-pair ]]; then
  [[ $# == 3 ]] || { echo "expected --first-l1-pair previous-inputs" >&2; exit 2; }
  export GLM_FIRST_L1_PAIR=1
  set -- "$1" --split-index "$3"
fi
if [[ ${2:-} == --slot-totals ]]; then
  [[ $# == 3 ]] || { echo "expected --slot-totals previous-split-results" >&2; exit 2; }
  export GLM_SLOT_TOTALS=1
  set -- "$1" --singleton-counts "$3"
fi
if [[ ${2:-} == --singleton-counts ]]; then
  [[ $# == 3 ]] || { echo "expected --singleton-counts previous-split-results" >&2; exit 2; }
  export GLM_SINGLETON_COUNTS=1
  set -- "$1" --split-index "$3"
fi
if [[ ${2:-} == --split-index ]]; then
  [[ $# == 3 ]] || exit 2
  GLM_SPLIT_INDEX_REFERENCE=$(realpath -e "$3")
  export GLM_SPLIT_INDEX_REFERENCE
  set -- "$1" --compact-b128
fi
if [[ ${2:-} == --compact-b128 ]]; then
  [[ $# == 2 ]] || exit 2
  export GLM_COMPACT_B128=1 GLM_GRID_SOURCE=128 GLM_SLOT_BUDGETS=1 GLM_REFIT4=1
  unset GLM_GRID_ROOT GLM_LAUNCH_REFERENCE GLM_PRICE_REFERENCE
  set -- "$1"
fi
if [[ ${2:-} == --source-grid ]]; then
  [[ $# == 4 && $3 =~ ^(32|64|128)$ ]] || { echo 'expected --source-grid 32|64|128 native32-results' >&2; exit 2; }
  export GLM_GRID_SOURCE=$3 GLM_SLOT_BUDGETS=1 GLM_REFIT4=1 GLM_NATIVE32=$4
  unset GLM_LAUNCH_REFERENCE GLM_PRICE_REFERENCE
  set -- "$1"
fi
if [[ ${2:-} == --refit4 || ${2:-} == --slot-budgets ]]; then
  if [[ $2 == --slot-budgets ]]; then export GLM_SLOT_BUDGETS=1; fi
  [[ $# == 3 ]] || { echo "expected --refit4 previous-three-arm-results" >&2; exit 2; }
  export GLM_REFIT4=1
  GLM_PRICE_REFERENCE=$(realpath -e "$3")
  export GLM_PRICE_REFERENCE
  unset GLM_RESUME_FROM GLM_LAUNCH_REFERENCE
  set -- "$1"
fi
if [[ $# == 3 && ( $2 == --resume || $2 == --eco-only ) ]]; then
  GLM_RESUME_FROM=$(realpath -e "$3")
  export GLM_RESUME_FROM
  test -s "$GLM_RESUME_FROM/vanilla/result.json"
  if [[ $2 == --eco-only ]]; then
    test -s "$GLM_RESUME_FROM/rr/result.json"
    export GLM_ECO_ONLY=1
  fi
elif [[ $# == 1 ]]; then
  unset GLM_RESUME_FROM
else
  echo "usage: glm53_execute.sh NEW_JOB [--fast-grid 64|128|256 | --count-first INPUTS | --shared-prefetch INPUTS | --ordered-start INPUTS | --peak-two INPUTS | --dispatch-counts-pair INPUTS | --first-l1-pair INPUTS | --compact-b128 | --split-index BS128_RESULTS | --singleton-counts SPLIT_RESULTS | --slot-totals SPLIT_RESULTS | --resume BASELINE_RESULTS | --eco-only COMPLETED_RR_RESULTS]" >&2; exit 2
fi
results="$job/results"
dest="$job/receipt/$(basename "$job")"
test -r "$repo/SOURCE_REVISION"
mkdir "$results"
if [[ -n ${GLM_GRID_SOURCE:-} ]]; then
  echo "$GLM_GRID_SOURCE" > "$results/streams-per-rank"
fi
if [[ ${GLM_SLOT_BUDGETS:-0} == 1 ]]; then echo '["vanilla","rr","eco8","eco12"]' > "$results/scheduled-arms.json"; fi
if [[ ${GLM_FIVE_SUMMARY:-0} == 1 ]]; then
  echo '["vanilla","rr","rr8","eco8_upstream","eco8_combine"]' > "$results/scheduled-arms.json"
elif [[ ${GLM_PORT_PAIR:-0} == 1 ]]; then
  echo '["eco8_combine","eco8_fused_plan"]' > "$results/scheduled-arms.json"
elif [[ ${GLM_CANONICAL_PAIR:-0} == 1 ]]; then
  echo '["eco8","eco8_canonical"]' > "$results/scheduled-arms.json"
elif [[ -n ${GLM_SELF_ROUTE_REFERENCE:-} ]]; then
  echo '["eco8"]' > "$results/scheduled-arms.json"
elif [[ ${GLM_FAST_GRID:-0} == 1 ]]; then
  echo '["vanilla","rr","eco8"]' > "$results/scheduled-arms.json"
elif [[ ${GLM_COUNT_FIRST:-0} == 1 ]]; then
  echo '["eco8_count_first"]' > "$results/scheduled-arms.json"
elif [[ ${GLM_SHARED_PREFETCH:-0} == 1 ]]; then
  echo '["eco8_prefetch"]' > "$results/scheduled-arms.json"
elif [[ ${GLM_PEAK_TWO:-0} == 1 ]]; then
  echo '["eco8_peak2"]' > "$results/scheduled-arms.json"
elif [[ ${GLM_DISPATCH_PAIR:-0} == 1 ]]; then
  echo '["eco8","eco8_dispatch"]' > "$results/scheduled-arms.json"
elif [[ ${GLM_FIRST_L1_PAIR:-0} == 1 ]]; then
  echo '["rr","eco8"]' > "$results/scheduled-arms.json"
elif [[ -n ${GLM_SPLIT_INDEX_REFERENCE:-} ]]; then echo '["eco8"]' > "$results/scheduled-arms.json"; fi
# Serialize this task even while preparing on CPU, including across login accounts.
lock=/tmp/gcmoe-glm53-bs256-execution.lock
if [[ ! -e $lock ]]; then (umask 022; set -C; : > "$lock") 2>/dev/null || test -e "$lock"; fi
exec 8<"$lock"
rc=0
(
  set -euo pipefail
  if [[ -n ${GLM_GRID_SOURCE:-} ]]; then
    flock 8
  else
    flock -n 8 || { echo "An existing GLM executor is active on this node."; exit 75; }
  fi
  active=$(pgrep -af '^([^ ]*/)?bash[[:space:]]+([^ ]*/)?run_glm53_three[.]sh([[:space:]]|$)' || true)
  if [[ -n $active ]]; then
    echo "An earlier formal launcher is active: $active"
    exit 75
  fi
  # Keep credentials out of the CUDA worker processes.
  unset GH_TOKEN GITHUB_TOKEN
  bash "$repo/scripts/sm100/run_glm53_three.sh" "$results"
) 2>&1 | tee "$results/run.log" || rc=$?
if [[ ! -f $results/revision ]]; then cp "$repo/SOURCE_REVISION" "$results/revision"; fi
python3 "$repo/scripts/sm100/glm53_receipt.py" "$results" "$dest" "$rc"
echo "Private run exit=$rc, receipt=$dest"
if [[ -n ${GLM_GRID_SOURCE:-} ]]; then
  python3 "$repo/scripts/sm100/glm53_publish.py" "$dest" > "$job/publish-url.tmp"
  mv "$job/publish-url.tmp" "$job/published-sha"
  cat "$job/published-sha"
else
  python3 "$repo/scripts/sm100/glm53_publish.py" "$dest"
fi
exit "$rc"
