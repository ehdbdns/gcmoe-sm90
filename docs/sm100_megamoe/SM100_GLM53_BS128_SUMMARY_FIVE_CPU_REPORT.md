# SM100 · GLM-5.3 每卡 BS128 · 五臂主表离线补交

在原节点读取 `formal.b128-YT5jats8/results` 内的原始数据。五臂均已完成，测量版本为 `90882a36093167c3e66a176bd3e903593d3bc320`。只在 CPU 上运行以下命令。免预约 GPU，无模型加载、KV 操作或重跑。原始回执与数据保留在原位置。[测量回执](REPLY_SM100_GLM53_BS128_SUMMARY_FIVE.md)

汇总代码为 `4084f370863382c413fde9c153d43faab6b977f5`。完整 MoE 仍用全部 75,000 次调用的八卡峰值，单位 µs/层。上游设备时钟按整数纳秒还原，分别检查 routed 起点和终点。任一活跃 rank 的 routed 区间越界，整次 EP8 调用仅退出上游 routed 预测指标分母，以保证八卡份额仍归一；所有负载、配额和原始时间保留。另给五臂在相同有效调用子集上的 MoE 均值，字段为 `moe_us_on_hydro_valid_calls`。

在原节点终端复制以下整段。沿用上次 GitHub 发布凭证，默认 Python 仅需 NumPy。

~~~bash
(
set -euo pipefail
set +x
umask 077
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
job="$work/formal.b128-YT5jats8"
root="$job/results"
old="$work/bs128-summary-five-90882a36/repo/scripts/sm100"
code="$job/reduce-4084f37"
out="$job/cpu-receipt/formal.b128-YT5jats8-reduce1"
test "$(cat "$root/revision")" = 90882a36093167c3e66a176bd3e903593d3bc320
test -f "$old/glm53_publish.py"
mkdir -p "$code" "$out"
token=${GH_TOKEN:-${GITHUB_TOKEN:-}}
if [[ -z $token ]] && command -v gh >/dev/null; then token=$(gh auth token --hostname github.com 2>/dev/null) || token=; fi
if [[ -z $token ]]; then
  token=$(printf 'protocol=https\nhost=github.com\n\n' | GIT_TERMINAL_PROMPT=0 git credential fill 2>/dev/null | sed -n 's/^password=//p') || token=
fi
test -n "$token"
export GH_TOKEN=$token
PYTHONPATH="$old" python3 - "$code" <<'FETCH'
from pathlib import Path
import base64, hashlib, sys
from glm53_publish import request
for name, sha in {"glm53_matrix.py":"a4469e18ff219dbf0156ecff497dd4dd0c099f08",
                  "glm53_natureal.py":"73660675cc3cfebb4a9269b0c4cb518a1aa6ce8b"}.items():
    obj = request("GET", f"git/blobs/{sha}")
    data = base64.b64decode(obj["content"])
    assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == sha
    (Path(sys.argv[1])/name).write_bytes(data)
FETCH
py=${GLM_RUNTIME_PYTHON:-python3}
if ! "$py" -c 'import numpy' 2>/dev/null; then
  py="$work/glm53-runtime-qgmxfwva/venv/bin/python"
fi
GLM_FIVE_SUMMARY=1 GLM_FAST_GRID=1 GLM_REFIT4=1 GLM_GRID_SOURCE=128 GLM_SLOT_BUDGETS=1 \
  PYTHONPATH="$old" "$py" "$code/glm53_matrix.py" report "$root" --report-dir "$out"
python3 - "$root" "$out" <<'RECEIPT'
import csv, json, sys
from pathlib import Path
root, out = map(Path, sys.argv[1:])
arms = json.loads((root/"scheduled-arms.json").read_text())
with (out/"main.csv").open() as f:
    rows = list(csv.DictReader(f))
assert [r["arm"] for r in rows] == arms and len(rows) == 5
audit = json.loads((out/"hydro-clock-audit.json").read_text())
assert audit["total_calls"] == 75000 and audit["valid_ep8_calls"] > 0
receipt = dict(private_archive=str(root), revision=(root/"revision").read_text().strip(),
               reduction_revision="4084f370863382c413fde9c153d43faab6b977f5", exit_code=0,
               scheduled_arms=arms, complete_arms=arms, streams_per_source_rank=128,
               rerun_gpu_arms=0, original_receipt="formal.b128-YT5jats8")
(out/"receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
print("rank records flagged", audit["invalid_rank_records"], "valid calls", audit["valid_ep8_calls"])
for row in rows:
    print(row["arm"], row["moe_us"], row["moe_us_on_hydro_valid_calls"])
RECEIPT
python3 "$old/glm53_publish.py" "$out"
)
~~~

回传新目录中的 main.csv、hydro-clock-audit.json、receipt.json。核对五臂完整均值与同一有效子集均值、越界 rank 记录数与受影响调用数、最大越界 ns 和原始 tick 示例。若严格检查报其他错误，保留首错和已有诊断并回复，不占卡。此次 summary 任务的阶段文件为 hydro-clock-audit.json，原任务的 trace 1 模式没有要求生成 pair-phases.json。
