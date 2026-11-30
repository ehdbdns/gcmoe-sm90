#!/usr/bin/env bash
# One GLM cohort. Paths under the caller's private archive only.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
root=$(realpath "${1:?pass an existing empty private run directory}")
if [[ -e $root/revision ]]; then echo "use an empty run directory" >&2; exit 2; fi
cd "$repo"
if [[ -f $repo/SOURCE_REVISION ]]; then
  cat "$repo/SOURCE_REVISION" > "$root/revision"
else
  git rev-parse HEAD > "$root/revision"
fi
base=${GLM_RUNTIME_PYTHON:-/data0/home/admin/workspace/glm53-work/glm53-runtime-qgmxfwva/venv/bin/python}
export GLM_MODEL=${GLM_MODEL:-/mnt/hf3fs/3fs/models/GLM-5.3-FP4Moe-FP8ue8m0}
mask=${CUDA_VISIBLE_DEVICES-${SM100_GPU_UUIDS-}}
if [[ ${CUDA_VISIBLE_DEVICES+x} && -z $mask ]]; then echo "empty allocation mask" >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES=''
export PIP_DISABLE_PIP_VERSION_CHECK=1
# Prefill and graph capture exercise the shapes needed by these fixed-batch runs.
export VLLM_DEEP_GEMM_WARMUP=skip
if [[ ! -x $base && -z ${GLM_RUNTIME_PYTHON:-} ]]; then
  for prev in "$(dirname "$(dirname "$root")")"/formal.*/results/base/bin/python; do
    [[ -x $prev ]] || continue
    if "$prev" -c 'import torch,vllm; assert vllm.__version__=="0.31.0" and torch.__version__.split("+")[0]=="2.13.0" and torch.version.cuda=="13.0"' >/dev/null 2>&1; then
      base=$prev
      break
    fi
  done
  if [[ ! -x $base ]]; then
    echo "[prepare] installing pinned runtime in private storage"
    python3.12 -m venv "$root/base"
    base="$root/base/bin/python"
    "$base" -m pip install --only-binary=vllm,torch 'vllm==0.31.0' 'torch==2.13.0' 'safetensors==0.8.0'
  fi
fi
"$base" -c 'import torch,vllm,safetensors; assert vllm.__version__=="0.31.0" and torch.__version__.split("+")[0]=="2.13.0" and torch.version.cuda=="13.0" and safetensors.__version__=="0.8.0", (vllm.__version__, torch.__version__, torch.version.cuda, safetensors.__version__)'
echo "[prepare] verified runtime $base"
(cd "$GLM_MODEL" && sha256sum -c <<'DIGEST'
82bd28e0ac294868b134211748cbe27a166621928231607a5510fced5a86cb2b  config.json
fbf6cbce2835c7002fcf62a0e9bcf57016323d25083f4f9d011ac30ccc1aac0c  model.safetensors.index.json
DIGEST
)
echo "[prepare] each arm keeps its own live vLLM KV through both windows"
df -h "$root"
raw=${GLM_RAW_NATUREAL:-0}
five=${GLM_FIVE_SUMMARY:-0}
if [[ $raw == 1 ]]; then
  [[ ${GLM_FAST_GRID:-0} == 1 && ${GLM_GRID_SOURCE:-} == 64 && -n ${GLM_SELF_ROUTE_REFERENCE:-} && -n $mask ]]
  [[ -z ${GLM_CANONICAL_PAIR:-} && -z ${GLM_CANONICAL_CONTROL:-} ]]
  (cd "$repo/scripts/sm100" && sha256sum -c natureal-64a9564.sha256)
  mkdir "$root/upstream"
  tar xzf "$repo/scripts/sm100/natureal-64a9564.tar.gz" -C "$root/upstream"
  performance_pair=1
else
echo "[prepare] unpacking pinned upstream GC source"
echo "67105182741957269ed1f3a321a091ea78a5ee363ba7707eb814baac8048370d  scripts/sm100/bruce-af5a7a7.tar.gz" | sha256sum -c -
mkdir "$root/upstream"
tar -xzf scripts/sm100/bruce-af5a7a7.tar.gz -C "$root/upstream"
(cd "$root/upstream" && git apply --no-index "$repo/scripts/sm100/bruce_sm100_eco.patch")
cp -R source/gc_moe/eplb "$root/upstream/gc_moe/"
cp source/gc_moe/eco/meta_sm{90,100}.py "$root/upstream/gc_moe/eco/"

# Each arm starts a new Python process. Keep the split-index ECO and the
# control in separate import trees so the RR scheduler cannot change ECO.
cp -R "$root/upstream" "$root/eco-upstream"
apply_gc_patch() {
  (cd "$1" && git apply --no-index "$repo/scripts/sm100/bruce_sm100_$2.patch")
}
apply_gc_patch "$root/eco-upstream" split_index
performance_pair=0
if [[ ${GLM_PEAK_TWO:-0} == 1 || ${GLM_DISPATCH_PAIR:-0} == 1 || ${GLM_FIRST_L1_PAIR:-0} == 1 ]]; then performance_pair=1; fi
if [[ ${GLM_FAST_GRID:-0} == 1 ]]; then
  performance_pair=1
  apply_gc_patch "$root/eco-upstream" peak2
  apply_gc_patch "$root/eco-upstream" shared_prefetch
  apply_gc_patch "$root/eco-upstream" grid_prefetch
  if [[ $five == 1 ]]; then
    apply_gc_patch "$root/eco-upstream" isolated_ports
    for tree in upstream eco-upstream; do
      (cd "$root/$tree" && git apply --no-index "$repo/scripts/sm100/summary_control.patch")
    done
    (cd scripts/sm100 && sha256sum -c natureal-64a9564.sha256)
    mkdir "$root/natureal"
    tar xzf scripts/sm100/natureal-64a9564.tar.gz -C "$root/natureal"
    (cd "$root/natureal" && git apply --no-index "$repo/scripts/sm100/summary_natureal.patch")
  elif [[ ${GLM_PORT_PAIR:-0} == 1 ]]; then
    apply_gc_patch "$root/eco-upstream" isolated_ports
  elif [[ ${GLM_CANONICAL_PAIR:-0} == 1 ]]; then
    cp -R "$root/eco-upstream" "$root/canonical-upstream"
    apply_gc_patch "$root/canonical-upstream" self_route
    apply_gc_patch "$root/canonical-upstream" canonical_scan
  elif [[ -n ${GLM_SELF_ROUTE_REFERENCE:-} ]]; then
    apply_gc_patch "$root/eco-upstream" self_route
    export GC_MOE_SM100_SELF_ROUTE=1
  fi
elif [[ ${GLM_PEAK_TWO:-0} == 1 ]]; then
  apply_gc_patch "$root/eco-upstream" peak2
  if [[ ${GLM_SHARED_PREFETCH:-0} == 1 ]]; then
    [[ ${GLM_ORDERED_START:-0} == 0 ]]
    apply_gc_patch "$root/eco-upstream" shared_prefetch
    export GC_MOE_SM100_SHARED_PREFETCH=1
    if [[ ${GLM_COUNT_FIRST:-0} == 1 ]]; then
      apply_gc_patch "$root/eco-upstream" count_first
      export GC_MOE_SM100_COUNT_FIRST=1
    fi
  elif [[ ${GLM_ORDERED_START:-0} == 1 ]]; then
    apply_gc_patch "$root/eco-upstream" ordered_start
    export GC_MOE_SM100_ORDERED_START=1
  fi
elif [[ ${GLM_DISPATCH_PAIR:-0} == 1 ]]; then
  cp -R "$root/eco-upstream" "$root/dispatch-upstream"
  apply_gc_patch "$root/dispatch-upstream" dispatch_counts
elif [[ ${GLM_FIRST_L1_PAIR:-0} == 1 ]]; then
  for patch in split_index singleton_counts slot_totals rr_first_l1; do
    apply_gc_patch "$root/upstream" "$patch"
  done
else
  # These two explicit historical replay modes select their original kernels.
  if [[ ${GLM_SINGLETON_COUNTS:-0} == 1 ]]; then apply_gc_patch "$root/eco-upstream" singleton_counts; fi
  if [[ ${GLM_SLOT_TOTALS:-0} == 1 ]]; then apply_gc_patch "$root/eco-upstream" slot_totals; fi
fi
fi
blib=$("$base" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
storage=$(dirname "$(dirname "$root")")
py=''
for prev in "$storage"/formal.*/results/dsl/bin/python; do
  [[ -x $prev ]] || continue
  prev_lib=$("$prev" -c 'import sysconfig;print(sysconfig.get_path("purelib"))' 2>/dev/null) || continue
  cmp -s "$prev_lib/sitecustomize.py" docs/sm100_megamoe/v41_full_decode_pair_results/compat/sitecustomize.py || continue
  grep -Fxq "import site; site.addsitedir('$blib')" "$prev_lib/zz_glm_runtime.pth" || continue
  if "$prev" -c 'import torch, vllm, cutlass; from importlib.metadata import version; assert version("nvidia-cutlass-dsl")=="4.8.1" and vllm.__version__=="0.31.0"' >/dev/null 2>&1; then
    py=$prev
    lib=$prev_lib
    echo "[prepare] using existing GLM CuTe environment $py"
    break
  fi
done
if [[ -z $py ]]; then
  "$base" -m venv "$root/dsl"
  py="$root/dsl/bin/python"
  lib=$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
  pkgs=(nvidia-cutlass-dsl nvidia-cutlass-dsl-libs-base nvidia-cutlass-dsl-libs-core nvidia-cutlass-dsl-libs-cu12 nvidia-cutlass-dsl-libs-cu13)
  manifest="$repo/docs/sm100_megamoe/v41_native_phase_results/dsl-wheelhouse.sha256"
  wheels=""
  for candidate in "${SM100_DSL_WHEELS:-}" "$storage/dsl-wheels-4.8.1" "$storage"/formal.*/results/wheels; do
    if [[ -d $candidate ]] && (cd "$candidate" && sha256sum --status -c "$manifest"); then
      wheels=$candidate
      echo "[prepare] reusing verified wheels $candidate"
      break
    fi
  done
  if [[ -z $wheels ]]; then
    wheels="$root/wheels"
    mkdir "$wheels"
    "$py" -m pip download --no-deps -d "$wheels" "${pkgs[@]/%/==4.8.1}"
    (cd "$wheels" && sha256sum -c "$manifest")
  fi
  "$py" -m pip install --no-deps --no-index --find-links "$wheels" "${pkgs[@]/%/==4.8.1}"
  printf "import site; site.addsitedir('%s')\n" "$blib" > "$lib/zz_glm_runtime.pth"
  cp docs/sm100_megamoe/v41_full_decode_pair_results/compat/sitecustomize.py "$lib/sitecustomize.py"
fi
# DeepJIT discovers CUDA_HOME and its DG-prefixed nvcc override at import.
# GC assembles newer CuTe PTX separately from C++ compilation.
export CUDA_HOME=/usr/local/cuda
export CUDA_PATH="$CUDA_HOME"
export DG_JIT_NVCC_COMPILER="$CUDA_HOME/bin/nvcc"
export GC_MOE_NVCC="$DG_JIT_NVCC_COMPILER"
export PATH="$CUDA_HOME/bin:$(dirname "$py"):$lib/nvidia/cu13/bin:$blib/nvidia/cu13/bin:$PATH"
"$DG_JIT_NVCC_COMPILER" --version
"$py" - <<'HEADERS'
import sysconfig
from pathlib import Path
includes = [Path(sysconfig.get_path(key)) / "Python.h" for key in ("include", "platinclude")]
if not any(path.is_file() for path in includes):
    raise SystemExit(f"Inductor needs the Python development header: {includes}")
HEADERS
ptx="$repo/scripts/sm100/glm53_probe.ptx"
GC_MOE_PTXAS=""
for candidate in "$lib/nvidia/cu13/bin/ptxas" "$blib/nvidia/cu13/bin/ptxas" "$CUDA_HOME/bin/ptxas"; do
  [[ -x $candidate ]] || continue
  version=$("$candidate" --version) || continue
  [[ $version =~ release[[:space:]]+([0-9]+)\.([0-9]+) ]] || continue
  (( BASH_REMATCH[1] > 13 || (BASH_REMATCH[1] == 13 && BASH_REMATCH[2] >= 2) )) || continue
  if "$candidate" -arch=sm_103f "$ptx" -o "$root/sm103f.cubin"; then
    GC_MOE_PTXAS=$candidate
    break
  fi
done
if [[ -z $GC_MOE_PTXAS ]]; then
  "$py" -m pip install --no-deps --target "$root/assembler" 'nvidia-cuda-nvcc==13.5.37'
  GC_MOE_PTXAS="$root/assembler/nvidia/cu13/bin/ptxas"
  "$GC_MOE_PTXAS" -arch=sm_103f "$ptx" -o "$root/sm103f.cubin"
fi
export GC_MOE_PTXAS
echo "[prepare] DeepGEMM nvcc=$DG_JIT_NVCC_COMPILER GC ptxas=$GC_MOE_PTXAS"
"$GC_MOE_PTXAS" --version
export PYTHONPATH="$root/upstream:$repo/scripts/sm100:$repo/integration"
if ! "$py" -c 'from cuda.bindings import driver as cu; assert hasattr(cu.CUdevWorkqueueConfigScope, "CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED")' >/dev/null 2>&1; then
  "$py" -m pip install --ignore-installed 'cuda-bindings==13.2.0' 'cuda-python==13.2.0'
fi
if [[ $raw == 1 ]]; then
  "$py" -c 'import gc_moe, sys; from pathlib import Path; assert Path(gc_moe.__file__).resolve().parent == Path(sys.argv[1]) / "gc_moe"' "$root/upstream"
else
  "$py" -c 'import gc_moe; from gc_moe.eco.meta_sm100 import build_eco_meta_sm100; from gc_moe.eco.measurement import snapshot'
fi
export GC_MOE_SM100_TRACE=2 GC_MOE_ECO_PLAN_DISPATCH=1 GC_MOE_SM100_TRACE_EVENTS=65536
if [[ $five == 1 ]]; then export GC_MOE_SM100_TRACE=1 GC_MOE_SM100_TRACE_EVENTS=0; fi
if [[ -n ${GLM_LAUNCH_REFERENCE:-} ]]; then
  [[ ${GLM_ECO_ONLY:-0} == 1 ]] || { echo "launch comparison requires --eco-only" >&2; exit 2; }
  "$py" scripts/sm100/glm53_launch_compare.py "$GLM_LAUNCH_REFERENCE"
  export GC_MOE_SM100_SHARED_FIRST=1
else
  export GC_MOE_SM100_SHARED_FIRST=0
fi
unset GC_MOE_ECO_UNIT_CFG GC_MOE_ECO_OBJECTIVE GC_MOE_ECO_BLOCK_M GC_MOE_ECO_HELPER GC_MOE_DISPATCH_SMS
unset GC_MOE_PREFIX_DIAG GC_MOE_VANILLA_STATS_REPLAY SM90_SIX_ARM SM90_EIGHT_ARM SM90_AUCTION_PAIR
if [[ -n ${GLM_GRID_SOURCE:-} ]]; then
  export GC_MOE_SM100_SHARED_FIRST=1 GC_MOE_ECO_UNIT_CFG=249,89,1,6,0
  if [[ ${GLM_PEAK_TWO:-0} == 1 ]]; then export GC_MOE_SM100_SHARED_FIRST=0; fi
elif [[ ${GLM_REFIT4:-0} == 1 ]]; then
  export GC_MOE_SM100_SHARED_FIRST=1 GC_MOE_ECO_UNIT_CFG=66,74,1,6,0
  # CPU-only archive analysis. Keep its dependencies out of the CUDA interpreters.
  fit_py=''
  for candidate in "$py" "$base" python3; do
    if "$candidate" -c 'import hashlib; from scipy.optimize import least_squares; assert hasattr(hashlib, "file_digest")' >/dev/null 2>&1; then
      fit_py=$candidate
      break
    fi
  done
  if [[ -z $fit_py ]]; then
    "$base" -m venv "$root/cpu-fit"
    fit_py="$root/cpu-fit/bin/python"
    "$fit_py" -m pip install --only-binary=:all: 'numpy==2.2.6' 'scipy==1.15.3'
  fi
  "$fit_py" scripts/sm100/glm53_price.py historical "${GLM_PRICE_REFERENCE:?}" --output "$root/historical-price"
fi
export GC_MOE_ECO_CACHE_DIR="$root/eco-cache" TRITON_CACHE_DIR="$root/triton" VLLM_CACHE_ROOT="$root/vllm-cache"
# Reuse machine code across jobs using the same private runtime and nvcc toolchain.
dg_key=$({ realpath "$blib" "$DG_JIT_NVCC_COMPILER"; "$DG_JIT_NVCC_COMPILER" --version; } | sha256sum | cut -d' ' -f1)
export DG_JIT_CACHE_DIR="$storage/deepgemm-$(id -u)/sm103-vllm031-cu130-$dg_key"
(umask 077 && mkdir -p "$DG_JIT_CACHE_DIR")
[[ -O "$DG_JIT_CACHE_DIR" && -w "$DG_JIT_CACHE_DIR" ]]
echo "[prepare] DeepGEMM warmup=$VLLM_DEEP_GEMM_WARMUP cache=$DG_JIT_CACHE_DIR"
export HF_HUB_OFFLINE=1 TORCHINDUCTOR_CACHE_DIR="$root/inductor" PYTHONHASHSEED=0
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1
arms=(vanilla rr eco)
if [[ ${GLM_SLOT_BUDGETS:-0} == 1 ]]; then arms=(vanilla rr eco8 eco12); fi
if [[ -n ${GLM_SELF_ROUTE_REFERENCE:-} ]]; then
  arms=(eco8)
  if [[ ${GLM_PORT_PAIR:-0} == 1 ]]; then arms=(eco8_combine eco8_fused_plan); fi
  if [[ ${GLM_CANONICAL_PAIR:-0} == 1 ]]; then arms+=(eco8_canonical); fi
  "$py" scripts/sm100/glm53_self_route.py stage "$root" "$GLM_SELF_ROUTE_REFERENCE"
  if [[ -n ${GLM_CANONICAL_CONTROL:-} ]]; then
    "$py" scripts/sm100/glm53_self_route.py reuse-control "$root" "$GLM_CANONICAL_CONTROL"
    arms=(eco8_canonical)
  fi
elif [[ ${GLM_FAST_GRID:-0} == 1 ]]; then
  arms=(vanilla rr eco8)
  if [[ $five == 1 ]]; then arms=(vanilla rr rr8 eco8_upstream eco8_combine); fi
  "$py" scripts/sm100/glm53_matrix.py prepare "$root"
elif [[ $performance_pair == 1 ]]; then
  "$py" scripts/sm100/glm53_split_index.py pair-inputs "$root" "$GLM_SPLIT_INDEX_REFERENCE"
  arms=(rr eco8)
  if [[ ${GLM_COUNT_FIRST:-0} == 1 ]]; then arms=(eco8_count_first)
  elif [[ ${GLM_SHARED_PREFETCH:-0} == 1 ]]; then arms=(eco8_prefetch)
  elif [[ ${GLM_PEAK_TWO:-0} == 1 ]]; then arms=(eco8_peak2); fi
  if [[ ${GLM_DISPATCH_PAIR:-0} == 1 ]]; then arms=(eco8 eco8_dispatch); fi
elif [[ -n ${GLM_SPLIT_INDEX_REFERENCE:-} ]]; then
  "$py" scripts/sm100/glm53_split_index.py stage "$root" "$GLM_SPLIT_INDEX_REFERENCE"
  arms=(eco8)
elif [[ ${GLM_GRID_SOURCE:-} == 32 ]]; then
  export GLM_RESUME_FROM=${GLM_NATIVE32:?}
  "$py" scripts/sm100/glm53_resume.py "$GLM_RESUME_FROM" "$root" --grid-native32
  arms=(rr eco8 eco12)
elif [[ ${GLM_ECO_ONLY:-0} == 1 ]]; then
  "$py" scripts/sm100/glm53_resume.py "${GLM_RESUME_FROM:?missing completed RR results}" "$root" --eco-only
  arms=(eco)
elif [[ -n ${GLM_RESUME_FROM:-} ]]; then
  "$py" scripts/sm100/glm53_resume.py "$GLM_RESUME_FROM" "$root"
  arms=(rr eco)
else
  "$py" scripts/sm100/glm53_matrix.py prepare "$root"
fi
# Resolve only the assigned mask; a dedicated 8-device grant may expose all eight.
if [[ -n $mask ]]; then
  # CUDA ordinals can differ from nvidia-smi indices. Resolve the original
  # allocation in the driver's device order without retaining a CUDA context.
  grant_ids=$(CUDA_VISIBLE_DEVICES="$mask" "$base" - <<'ENUM'
import ctypes as c
import uuid
cu=c.CDLL("libcuda.so.1")
def check(status):
    if status:
        raise RuntimeError(f"CUDA device enumeration failed: {status}")
check(cu.cuInit(0))
count=c.c_int()
check(cu.cuDeviceGetCount(c.byref(count)))
if count.value!=8:
    raise SystemExit("expected exactly eight devices in the authorized mask")
ids=[]
for ordinal in range(count.value):
    dev=c.c_int()
    check(cu.cuDeviceGet(c.byref(dev),ordinal))
    buf=(c.c_ubyte*16)()
    check(cu.cuDeviceGetUuid_v2(c.byref(buf),dev))
    ids.append("GPU-"+str(uuid.UUID(bytes=bytes(buf))))
print(",".join(ids))
ENUM
  )
  gpu_args=(-i "$grant_ids")
else
  gpu_args=()
fi
list=$(nvidia-smi "${gpu_args[@]}" --query-gpu=index,uuid --format=csv,noheader,nounits)
mapfile -t ids < <(awk -F', ' '{print $2}' <<< "$list")
mapfile -t devs < <(awk -F', ' '{print "/dev/nvidia"$1}' <<< "$list")
[[ ${#ids[@]} == 8 && $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) == 8 ]]
grant=$(IFS=,; echo "${ids[*]}")
if [[ -n ${GLM_RESUME_FROM:-} ]]; then
  grant=$("$py" - "$root/resume.json" "$grant" <<'GPU_ORDER'
import json, sys
native = ["GPU-" + uuid.removeprefix("GPU-") for uuid in json.load(open(sys.argv[1]))["original_gpus_in_rank_order"]]
if sorted(native) != sorted(sys.argv[2].split(",")):
    raise SystemExit("request the same eight GPU UUIDs as the completed vanilla reference")
print(",".join(native))
GPU_ORDER
  )
fi
if [[ ${GLM_REFIT4:-0} == 1 && ( $performance_pair != 1 || -n ${GLM_SELF_ROUTE_REFERENCE:-} ) ]]; then
  if [[ -n ${GLM_SELF_ROUTE_REFERENCE:-} ]]; then
    reference=$GLM_SELF_ROUTE_REFERENCE
  elif [[ -n ${GLM_GRID_SOURCE:-} ]]; then
    reference="$repo/docs/sm100_megamoe/glm53_formal_results/formal.aR8JB7wm"
  else
    reference=$GLM_PRICE_REFERENCE
  fi
  grant=$("$py" - "$reference/vanilla/result.json" "$grant" <<'ORDER'
import json, sys
expected = ["GPU-" + r["gpu"].removeprefix("GPU-") for r in json.load(open(sys.argv[1]))["setup"]]
if len(set(expected)) != 8 or sorted(expected) != sorted(sys.argv[2].split(",")):
    raise SystemExit("need the same eight authorized GPU UUIDs as the historical GLM cohort")
print(",".join(expected))
ORDER
  )
fi
command -v fuser >/dev/null
lock=/tmp/gcmoe-sm100-gpu-group.lock
if [[ ! -e $lock ]]; then (umask 022; set -C; : > "$lock") 2>/dev/null || test -e "$lock"; fi
exec 9<"$lock"
idle_snapshot() {
  local procs rows handles="" busy=0
  procs=$(nvidia-smi -i "$grant" --query-compute-apps=pid --format=csv,noheader,nounits) || busy=1
  [[ -z $procs ]] || busy=1
  rows=$(nvidia-smi -i "$grant" --query-gpu=uuid,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits) || busy=1
  # Host PID namespaces can hide compute clients. Memory.used catches resident
  # jobs even when no kernels happen to be running at the moment of admission.
  if ! awk -F ', *' '$2 ~ /^0$/ && $3 ~ /^[0-9]+$/ && $3 <= 1024 && $4+0 > 0 {idle++}
                      END {exit !(NR==8 && idle==8)}' <<< "$rows"; then busy=1; fi
  if handles=$(fuser "${devs[@]}" 2>/dev/null); then busy=1; fi
  { date -Is; printf '%s\n' "$rows"; echo "compute_pids=[$procs] handles=[$handles] busy=$busy"; } >> "$root/gpu-admission.csv"
  (( busy == 0 ))
}
acquire() {
  while true; do
    if flock -n 9; then
      if idle_snapshot && sleep 5 && idle_snapshot; then return; fi
      flock -u 9
    fi
    echo "$(date -Is) waiting for eight idle allocated GPUs (see gpu-admission.csv)"
    sleep 60
  done
}
extra=8
if [[ ${GLM_REFIT4:-0} == 1 ]]; then extra=4; fi
pos=0
retry=0
cohort_rc=0
while (( pos < ${#arms[@]} )); do
  arm=${arms[pos]}
  if [[ ${GLM_SLOT_BUDGETS:-0} == 1 ]]; then
    extra=$("$py" -c 'import sys; from glm53_matrix import SLOT_BUDGETS; print(SLOT_BUDGETS[sys.argv[1]])' "$arm")
    if [[ $arm != vanilla && ( $five != 1 || ! -s $root/placement-extra$extra.npy ) && -z ${GLM_SPLIT_INDEX_REFERENCE:-} && -z ${GLM_SELF_ROUTE_REFERENCE:-} ]]; then "$py" scripts/sm100/glm53_matrix.py plan "$root" --extra "$extra"; fi
  fi
  echo "$(date -Is) $arm model weight readahead"
  "$base" - "$GLM_MODEL" <<'WARM'
import errno, json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
files = sorted(set(json.loads((root/"model.safetensors.index.json").read_text())["weight_map"].values()))
queued = 0
for name in files:
    with (root/name).open("rb") as f:
        try:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_WILLNEED)
        except OSError as e:
            if e.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise
            print(f"filesystem declined readahead ({e}); proceeding with local expert mmap")
            break
        queued += 1
print(f"queued {queued}/{len(files)} shards; vLLM EP weight filter enabled")
WARM
  acquire
  export CUDA_VISIBLE_DEVICES="$grant"
  if [[ $arm == vanilla && $five == 0 ]]; then
    DG_JIT_PRINT_COMPILER_COMMAND=1 "$py" -u "$repo/scripts/sm100/glm53_probe.py" "$root"
  fi
  echo "$(date -Is) starting $arm $grant"
  code=0
  log="$root/$arm-extra$extra-try$retry.log"
  # Keep the Natureal environment and its price overrides private to its worker.
  (
    arm_upstream="$root/upstream"
    if [[ $arm == eco* ]]; then arm_upstream="$root/eco-upstream"; fi
    if [[ $arm == eco8_canonical ]]; then
      arm_upstream="$root/canonical-upstream"
      export GC_MOE_SM100_SELF_ROUTE=1
    fi
    if [[ $arm == eco8_dispatch ]]; then arm_upstream="$root/dispatch-upstream"; fi
    if [[ ${GLM_FAST_GRID:-0} == 1 ]]; then
      export GC_MOE_SM100_SHARED_FIRST=1 GC_MOE_SM100_SHARED_PREFETCH=0
      if [[ $arm == eco8 || $arm == eco8_canonical ]]; then export GC_MOE_SM100_SHARED_FIRST=0 GC_MOE_SM100_SHARED_PREFETCH=1; fi
    fi
    if [[ ${GLM_PORT_PAIR:-0} == 1 ]]; then
      case "$arm" in
        eco8_combine) export GC_MOE_SM100_ECO_PORT=combine ;;
        eco8_fused_plan) export GC_MOE_SM100_ECO_PORT=dispatch ;;
        *) exit 2 ;;
      esac
      export GC_MOE_SM100_SHARED_FIRST=0 GC_MOE_SM100_SHARED_PREFETCH=1
    fi
    if [[ $five == 1 && $arm == eco8_combine ]]; then
      export GC_MOE_SM100_ECO_PORT=combine GC_MOE_SM100_SHARED_FIRST=0 GC_MOE_SM100_SHARED_PREFETCH=1
    fi
    if [[ $raw == 1 || $arm == eco8_upstream ]]; then
      arm_upstream="$root/upstream"
      if [[ $five == 1 ]]; then
        arm_upstream="$root/natureal"
        export GLM_RAW_NATUREAL=1
      else
        [[ $arm == eco8 ]] || exit 2
      fi
      for key in ${!GC_MOE_@}; do
        case "$key" in GC_MOE_NVCC|GC_MOE_PTXAS|GC_MOE_ECO_CACHE_DIR) ;; *) unset "$key";; esac
      done
      export GC_MOE_SELF_ROUTE=1 GC_MOE_ECO_HYDRO=1 GC_MOE_ECO_FUSED_PLAN=1 GC_MOE_ROUTING_WARPS=24
      export GC_MOE_ECO_COMBINE_COPIES=1 GC_MOE_ECO_R3_EAGER_TMA=1 GC_MOE_ECO_SPLIT_COUNTS=1
      export GC_MOE_ECO_INTERLEAVE=1 GC_MOE_ECO_OWNER_GATE=1 GC_MOE_ECO_FAST_SCAN=1
      export GC_MOE_ECO_UNIT_HSPLIT=1 GC_MOE_ECO_UNIT_HORD=1 GC_MOE_ECO_UNIT_HREFINE=0
      export GC_MOE_ECO_UNIT_HGRAPH=1 GC_MOE_ECO_UNIT_HAUG=4 GC_MOE_ECO_BLOCK_M=32 GC_MOE_LEAN_PROBE=1
      if [[ $five == 1 ]]; then export GC_MOE_ECO_BLOCK_M=64 GC_MOE_SM100_TRACE=1; fi
    fi
    PYTHONPATH="$arm_upstream:$repo/scripts/sm100:$repo/integration" \
      "$py" -u scripts/sm100/glm53_matrix.py "$arm" "$root"
  ) 2>&1 | tee "$log" || code=$?
  export CUDA_VISIBLE_DEVICES=''
  flock -u 9
  echo "$(date -Is) released $arm"
  if [[ -n ${GLM_RESUME_FROM:-} || ${GLM_REFIT4:-0} == 1 ]]; then
    actual_extra=$extra
    if [[ $arm == vanilla ]]; then actual_extra=0; fi
    echo "$(date -Is) arm=$arm extra=$actual_extra retry=$retry exit=$code" >> "$root/resume-attempts.txt"
  fi
  if (( code == 0 )); then
    if [[ $arm == vanilla && ${GLM_SLOT_BUDGETS:-0} != 1 ]]; then "$py" scripts/sm100/glm53_matrix.py plan "$root" --extra "$extra"; fi
    pos=$((pos + 1))
    retry=0
    continue
  fi
  if [[ ${GLM_FAST_GRID:-0} == 1 ]]; then
    if [[ $arm == vanilla ]]; then exit "$code"; fi
    cohort_rc=$code
    pos=$((pos + 1))
    continue
  fi
  if [[ ${GLM_COMPACT_B128:-0} == 1 ]]; then
    if (( retry == 0 )) && grep -Eiq 'out of memory' "$log" &&
       { grep -Eq 'out of memory.*Process [0-9]+ has [0-9.]+ [GM]iB memory in use' "$log" || ! idle_snapshot; }; then
      if [[ $arm == vanilla ]]; then
        # The reference contains the route banks and native feedback.
        partial="$root/failed-native-reference-try$retry"
        mkdir "$partial"
        shopt -s nullglob
        files=("$root"/*-reference-*.pt)
        if [[ -f $root/tokens.json ]]; then files+=("$root/tokens.json"); fi
        if (( ${#files[@]} )); then mv -- "${files[@]}" "$partial/"; fi
        shopt -u nullglob
      fi
      [[ ! -d $root/$arm ]] || mv "$root/$arm" "$root/failed-$arm-extra$extra-try$retry"
      retry=$((retry + 1))
      continue
    fi
    exit "$code"
  fi
  if [[ -n ${GLM_GRID_SOURCE:-} || ${GLM_ECO_ONLY:-0} == 1 || -z ${GLM_RESUME_FROM:-} ]] || ! grep -Eq 'torch\.(cuda\.)?OutOfMemoryError: CUDA out of memory|CUDA out of memory\. Tried to allocate' "$log"; then
    exit "$code"
  fi
  # Two ranks in the receipt named another PID with ~198 GiB. Under
  # contention wait and retry the same arm, never trade capacity for coexistence.
  if grep -E 'out of memory.*Process [0-9]+ has [0-9.]+ [GM]iB memory in use' "$log" >/dev/null || ! idle_snapshot; then
    if (( retry >= 1 )); then echo "Repeated contention; arrange an exclusive grant."; exit "$code"; fi
    if [[ -d $root/$arm ]]; then mv "$root/$arm" "$root/failed-$arm-extra$extra-try$retry"; fi
    retry=$((retry + 1))
    continue
  fi
  if (( extra == 4 )); then exit "$code"; fi
  # Keep both consumers on one placement. Preserve any previous results in
  # this new run before deriving the smaller plan from the original statistics.
  for prior in rr eco; do
    if [[ -d $root/$prior ]]; then mv "$root/$prior" "$root/$prior-extra8"; fi
  done
  mv "$root/placement.npy" "$root/placement-extra8.npy"
  extra=4
  "$py" scripts/sm100/glm53_matrix.py plan "$root" --extra "$extra"
  pos=0
  retry=0
done
if [[ $raw == 1 ]]; then
  (( cohort_rc == 0 )) || exit "$cohort_rc"
  "$py" scripts/sm100/glm53_natureal.py "$root"
  exit 0
fi
if [[ $performance_pair == 1 ]]; then
  if [[ -n ${GLM_SELF_ROUTE_REFERENCE:-} && ${GLM_PORT_PAIR:-0} != 1 && $cohort_rc != 0 && ! -s "$root/canonical-control.json" ]]; then
    exit "$cohort_rc"
  fi
  "$py" scripts/sm100/glm53_matrix.py report "$root"
  exit "$cohort_rc"
fi
if [[ -n ${GLM_SPLIT_INDEX_REFERENCE:-} ]]; then
  "$py" scripts/sm100/glm53_split_index.py report "$root" "$GLM_SPLIT_INDEX_REFERENCE"
  exit 0
fi
"$py" scripts/sm100/glm53_matrix.py report "$root"
if [[ ${GLM_REFIT4:-0} == 1 ]]; then
  "$py" scripts/sm100/glm53_price.py new "$root" --output "$root/new-price"
fi
if [[ -n ${GLM_LAUNCH_REFERENCE:-} ]]; then
  "$py" scripts/sm100/glm53_launch_compare.py "$GLM_LAUNCH_REFERENCE" "$root"
fi
