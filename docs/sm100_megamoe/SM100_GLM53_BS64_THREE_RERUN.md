# SM100 执行任务 · GLM-5.3 EP8 · BS64/rank 三臂重测

本轮三臂已完成。下一项 SM100 任务仅新测 BS64/rank ECO8 self-route。[单臂任务书](./SM100_GLM53_BS64_ECO8_SELF_ROUTE.md)

在分配的八张空闲 B300 上只执行每卡 64 条独立流这一批，全局 512 条流。按下表顺序新测三个臂。比较基准是本次测得的原生和 EPLB1。ECO 使用历史 BS128 每层 157.010 µs 的预取版本。[最快版历史回执](./REPLY_SM100_GLM53_B128_ECO8_SHARED_PREFETCH.md)

| 顺序 | 实验臂 | 每卡冗余槽 | 每卡物理槽 | 图中 SM 分工 |
|---:|---|---:|---:|---|
| 1 | 原生 GC（vanilla） | 0 | 32 | compute 136，dispatch 12 |
| 2 | DeepInfer EPLB + RR（rr） | 1 | 33 | compute 136，dispatch 12 |
| 3 | DeepInfer EPLB + ECO（eco8） | 8 | 40 | compute 136，dispatch 11，plan 1 |

## 实验与资源

- 三臂均为 GLM‑5.3 FP4 MoE / FP8 UE8M0，TP8、EP8、top‑8，使用上游 M=32、完整 decode CUDA Graph 和 trace 2。ECO 的 dispatch、shared compute 和 plan 并行入图，沿用 split-index、shared L1 描述符预取和两笔 warm 峰值修正。代价为 `T + 249M + 89A`，这里 M 是本 rank 的 M 块数，slack 为 370。
- 每臂一次加载模型，连续 KV，96 GiB/卡。先统计 1,000 个满批步，再测 1,000 个满批步，每步 75 层。原生保存本批的反馈 token、route ID、gate 权重和放置所需统计，EPLB1、ECO8 使用同一批参考。复用已安装的运行环境和 DeepGEMM 缓存，打开 EP 过滤、mmap 与预读。
- 上轮三档均在 3FS 模型目录读取失败，GPU 测量为零。本次使用新的任务目录。入口在 CPU 上检查模型配置、索引、每个权重分片是否可读。存储返回临时 I/O 错误时，每 60 秒重试。若 FUSE 读取本身阻塞，保留 tmux 中这一个探针，等待内核返回即可。在此期间 GPU 仍可供其他任务使用。若站点已提供同一原始 checkpoint 的完整可读镜像，可在启动前设置 `GLM_MODEL` 为其绝对目录，启动器会核对固定的配置和索引摘要。
- 仅在站点授权的八卡会话运行。每臂前连续两次检查这八张卡的 GPU 进程、设备句柄、显存与利用率，忙时等待。每臂结束立即释放卡锁。执行者仅负责执行、记录与发布；只有编译失败可保持语义做最小修复，并在回执附原错与 diff。

## 启动

在节点的 tmux 里执行整段。已有同一任务时接回原 tmux 查看，任务目录在本机 `glm53-work/bs64-three-5d69ace`。旧的 3FS 失败记录保留在原目录。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
test -n "${CUDA_VISIBLE_DEVICES:-${SM100_GPU_UUIDS:-}}" || { echo "请先取得站点分配的八卡会话"; exit 2; }
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
grid="$work/bs64-three-5d69ace"
mkdir -p "$grid/repo"
exec 6>"$grid/bootstrap.lock"
flock -n 6 || { echo "本批任务已在运行：$grid"; exit 0; }
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
token=${GH_TOKEN:-${GITHUB_TOKEN:-}}
if [[ -z $token ]] && command -v gh >/dev/null; then token=$(gh auth token --hostname github.com 2>/dev/null) || token=; fi
if [[ -z $token ]]; then
  token=$(printf 'protocol=https\nhost=github.com\n\n' | GIT_TERMINAL_PROMPT=0 git credential fill 2>/dev/null | sed -n 's/^password=//p') || token=
fi
test -n "$token" || { echo '需要节点已有的 GitHub 下载与回执身份'; exit 2; }
export GH_TOKEN=$token
cd "$grid"
blob=80ed59d366e4b3815cb75a6291d917df2b1771e0
revision=5d69aced7ab7bf961bcf03eba5b39b603138ff3a
if [[ ! -s repo/SOURCE_REVISION ]]; then
  printf 'Authorization: Bearer %s\n' "$GH_TOKEN" |
    curl -fsS --retry 3 --connect-timeout 10 --max-time 90 -H @- -H 'Accept: application/vnd.github+json' \
      "https://api.github.com/repos/ehdbdns/gcmoe-sm90/git/blobs/$blob" -o bundle.json
  python3 - "$blob" <<'VERIFY'
import base64, hashlib, json, pathlib, sys
j = json.loads(pathlib.Path("bundle.json").read_text())
assert j["sha"] == sys.argv[1] and j["encoding"] == "base64"
data = base64.b64decode(j["content"])
assert hashlib.sha256(data).hexdigest() == "5ae77f0cd4a8abf1db262aff9dfcb8f41bf27f91827a778b5652fd7c4052a094"
pathlib.Path("executor.tar.gz").write_bytes(data)
VERIFY
  tar xzf executor.tar.gz -C repo
  echo "$revision" > repo/SOURCE_REVISION
fi
test "$(cat repo/SOURCE_REVISION)" = "$revision"
bash repo/scripts/sm100/glm53_grid.sh "$grid" --bs64-only
)
~~~

## 回执与收尾

1. 任务目录的 `job-64` 指向本次私有作业。检查 `results/scheduled-arms.json` 为 `["vanilla","rr","eco8"]` 且 `streams-per-rank` 为 64。报告每臂完成情况及退出码。原生失败则归档该批错误；若 RR 进程失败，入口继续测量 ECO，缺失的分母在表中记为空。
2. 主表交付 `main.csv`、`pair-phases.json`。完整 MoE 取每次调用八卡最长跨度，再对 75,000 次调用平均。表中列各臂 µs/层、相对当批原生和 EPLB1 的带符号百分比、token IR、总与峰值 M 块、M 块 IR、总与峰值活跃槽。ECO 另列 routed MAE、前二命中、最慢差距、报价数和成交数，以及两笔修正计数。分阶段数据含到首次 routed、routed 跨度、combine 尾段、三角色重叠和 20 个 50 步窗口。
3. 测量步 2 采样第 8、20、32 层。每臂每层交付 kernel Perfetto、CTA absolute Perfetto 和逐 rank token/M 块 JSON，各 9 份；给出可点开的 GitHub 链接。核对 ECO 每个采样层 4,096 次实际 pull 的源 token 与目的槽。
4. 正常发布后 `job-64` 指向目录中的 `published-sha` 为公开结果链接。在 `docs/sm100_megamoe/REPLY_SM100_GLM53_BS64_THREE_RERUN.md` 写人工回执，列出主表、采样链接和八卡释放情况。保留路由依据、原始 NPZ/Kineto、结果和共享缓存。网络发布中断可原样重进上方入口，从现有回执补发。若只剩 CPU 汇总且三臂 `result.json` 已齐，使用下面的命令补交。

~~~bash
(
set -euo pipefail
b=64
grid="${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}/bs64-three-5d69ace"
job=$(cat "$grid/job-$b")
cd "$grid/repo"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 GLM_FAST_GRID=1 GLM_REFIT4=1 GLM_SLOT_BUDGETS=1
export GLM_GRID_SOURCE="$b" GLM_GRID_ROOT="$grid"
unset GLM_COMPACT_B128 GLM_SHARED_PREFETCH GLM_PEAK_TWO GLM_ORDERED_START GLM_COUNT_FIRST GLM_DISPATCH_PAIR GLM_FIRST_L1_PAIR
for arm in vanilla rr eco8; do test -s "$job/results/$arm/result.json"; done
py=${GLM_RUNTIME_PYTHON:-/data0/home/admin/workspace/glm53-work/glm53-runtime-qgmxfwva/venv/bin/python}
"$py" scripts/sm100/glm53_matrix.py report "$job/results"
parent=$(mktemp -d "$job/cpu-receipt-XXXXXXXX")
dest="$parent/$(basename "$job")-cpu"
python3 scripts/sm100/glm53_receipt.py "$job/results" "$dest" 0
python3 scripts/sm100/glm53_publish.py "$dest" > "$job/cpu-published-url"
cat "$job/cpu-published-url"
)
~~~
