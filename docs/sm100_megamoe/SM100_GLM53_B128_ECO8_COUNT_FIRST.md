# SM100 执行任务 · GLM-5.3 · 每个 rank 先启动 count exchange

只执行一臂 `eco8_count_first`。每个 rank 的本地专家计数交换必须早于该 rank 的 shared compute、索引 dispatch 和 ECO plan。按本卡原始 GPU 时间戳逐次判定。完整 MoE 与上一轮 ECO8 的 **157.010300 µs/层** 和历史 EPLB + RR1 的 **161.131611 µs/层** 分别对照。[上一轮 ECO8](./glm53_formal_results/formal.prefetch-ae66687/main.csv)

## 本次改动与配置

每卡用通信分区上的一个 CTA 统计本卡的 128 × 8 条路由，将带轮次标记的完整专家计数行写往八张卡。它是 MoE 子图唯一的根节点。其余三个 kernel 依赖这张卡的发布 kernel 完成，随后可以并行。plan 读取各源发来的计数，单副本槽和多副本槽沿用上一轮索引及 pull 流程。发布阶段只发本地数据，无跨卡汇合。Trace 2 记录发布 CTA 的入口和最后一批计数写指令均已发出的时间，另记三个后继原有的入口。图中单独显示计数发送和后续索引交换，中间的调度间隔留白。

| 项目 | 本次运行 |
|---|---|
| 模型与输入 | B300 八卡、GLM-5.3 FP4 MoE / FP8 UE8M0、TP8/EP8。每 rank 128 个独立流，全局 1,024 个，top‑8 |
| 放置与内核 | 固定历史逐层 ECO8 放置、路由及 gate 权重。M64、136 个 compute SM、11 个 dispatch SM、通信侧 1 个 plan SM。沿用 shared L1 描述符预取 |
| 拍卖 | 每卡 8 个额外槽，线性 `T + 249M + 89A`，slack 402，两笔 warm 峰值修正 |
| 测量 | 单次权重装载，进程内 KV，1,000 步统计 + 1,000 步测量，75 个 MoE 层。trace 2，测量步 2 采第 8、20、32 层 |

## 共享节点启动

在站点分配的八卡会话中用 tmux 运行下面整段命令。有旧作业正在跑时保留它。启动器取得协作锁后连续两次确认八卡全部空闲才加载模型，遇到其他用户占卡就等待。启用 EP 权重过滤、本地 mmap、权重预读及持久 DeepGEMM 编译缓存，跳过全面 DeepGEMM 预热。用完八卡就释放，再由 CPU 汇总、打包和发布。固定输入目录若搬迁，可设置 `GLM_PREVIOUS_PAIR_RESULTS` 指向上一轮两臂作业的 results 目录。该目录应保留原始输入文件或有效的符号链接。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
test -n "${CUDA_VISIBLE_DEVICES:-${SM100_GPU_UUIDS:-}}" || { echo '请在已分配的八卡会话中运行'; exit 2; }
previous=${GLM_PREVIOUS_PAIR_RESULTS:-/data0/home/admin/workspace/glm53-work/formal.dispatchpair-WpTafy5p/results}
previous=$(realpath -e "$previous")
test -s "$previous/measure-reference-7.pt"
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
mkdir -p "$work"
job="$work/formal.countfirst-37b5d98"
mkdir -p "$job/repo"
exec 7>"$job/count-first-bootstrap.lock"
flock -n 7 || { echo "本臂正在执行，见 $job/results/run.log"; exit 0; }
if [[ -s "$job/published-sha" ]]; then cat "$job/published-sha"; exit 0; fi
if [[ -e "$job/results" ]]; then echo "使用已有结果和日志，见下方恢复说明：$job"; exit 2; fi
echo "job=$job"
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
token=${GH_TOKEN:-${GITHUB_TOKEN:-}}
if [[ -z $token ]] && command -v gh >/dev/null; then token=$(gh auth token --hostname github.com 2>/dev/null) || token=; fi
if [[ -z $token ]]; then
  token=$(printf 'protocol=https\nhost=github.com\n\n' | GIT_TERMINAL_PROMPT=0 git credential fill 2>/dev/null | sed -n 's/^password=//p') || token=
fi
test -n "$token" || { echo '需要节点已有的 GitHub 下载与回执身份'; exit 2; }
export GH_TOKEN=$token
blob=a769608f7127df78c8b631f496b3aafbbf707325
revision=37b5d982e9d4d731e2ae90548de793bc6dd1f9e8
cd "$job"
printf 'Authorization: Bearer %s\n' "$GH_TOKEN" |
  curl -fsS --retry 3 --connect-timeout 10 --max-time 90 -H @- \
    -H 'Accept: application/vnd.github+json' \
    "https://api.github.com/repos/ehdbdns/gcmoe-sm90/git/blobs/$blob" -o bundle.json
python3 - "$blob" <<'PY'
import base64, hashlib, json, pathlib, sys
data = json.loads(pathlib.Path("bundle.json").read_text())
assert data["encoding"] == "base64" and data["sha"] == sys.argv[1]
payload = base64.b64decode(data["content"])
assert hashlib.sha256(payload).hexdigest() == "b6f159c5cde1c5df65a83023b521a2a94656e265854c03107649540802e7ca2b"
pathlib.Path("executor.tar.gz").write_bytes(payload)
PY
tar xzf executor.tar.gz -C "$job/repo"
echo "$revision" > "$job/repo/SOURCE_REVISION"
bash "$job/repo/scripts/sm100/glm53_execute.sh" "$job" --count-first "$previous"
)
~~~

## 验收和回执

1. 执行者负责运行和提交结果。仅编译失败时允许做保持语义的最小修复，回执附首错、diff 和实际版本。八卡占用、内核顺序、计数与索引协议、采样及验收口径按本任务执行。
2. 确认 `scheduled-arms.json` 只有 `eco8_count_first`，八个 rank 的 `setup.json` 都有 `count_first_active=true` 与 `shared_prefetch_active=true`。统计第一步立即核对 8 × 75 次顺序，检查 `first-step-order.json`。有倒序、并列、缺失或过期时间戳即提交失败回执，释放卡组。
3. 正式窗口逐卡检查 75,000 次。逐次要求计数发布开始严格早于索引 dispatch 入口、compute 入口、plan 入口；三个后继均应在发布 CTA 发出全部计数写指令之后或同刻进入。每卡列检查数、严格命中数、并列数、违规数和最小领先时间。8 卡总计须为 **600,000 / 600,000 严格命中，0 次违规**。见 `count-first.json`。shared 和 plan 之间允许任意先后。
4. 附测量步 2 的三层 kernel Perfetto、CTA absolute Perfetto、各 rank 的 token 和 M 块。检查 `count exchange` 在每个 rank 都最早；后续 `source index exchange` 是索引 dispatch 开始到首个 pull。两段之间的间隔计入整层耗时。每层 8,192 个实际 pull 应通过源 rank、token、专家和槽位检查。见 `sampled-pulls.json`。测速后在第 77 层以同一份量化输入和 warm 状态执行未拆分版两次、新版一次，核对真实 BF16 输出、槽计数与拍卖状态。见 `count-first-output.json`。
5. 用每次调用各 rank 从首个真实计数发布开始到 combine 结束的跨度，取八卡最大值，再对 75,000 次调用求均值。回执给出主表指标、完整 MoE 相对两条历史基线的带符号百分比、三层从图起点至首个单副本 pull、最慢 rank 至首个 routed CTA、shared L1 / 索引 dispatch / plan 重叠。启动顺序和性能分别下结论，即使变慢也发布全部实测结果。
6. 自动发布后，人工回执提交到 `docs/sm100_megamoe/REPLY_SM100_GLM53_B128_ECO8_COUNT_FIRST.md`，附结果 SHA、作业目录、退出码和八卡释放情况。故障时保留原始错误与已完成的测量。NPZ 和原始 Kineto 保留在本机，清理本作业临时文件。

## 断线或 CPU 汇总失败

先看同一个 job 的 `results/run.log`、`published-sha`、`receipt/`。若只是发布失败，直接对已有回执目录重试 `glm53_publish.py`。若 `results/eco8_count_first/result.json` 已写完而离线汇总失败，以下操作只使用 CPU，复用八份 NPZ 与原 Kineto 采样。CPU 补交使用单独的回执目录，以便保留原始失败记录。GitHub 认证沿用上方节点身份。

~~~bash
(
set -euo pipefail
job="${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}/formal.countfirst-37b5d98"
cd "$job/repo"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
export GLM_COUNT_FIRST=1 GLM_SHARED_PREFETCH=1 GLM_PEAK_TWO=1 GLM_COMPACT_B128=1 GLM_GRID_SOURCE=128 GLM_SLOT_BUDGETS=1 GLM_REFIT4=1
export GLM_SPLIT_INDEX_REFERENCE="${GLM_PREVIOUS_PAIR_RESULTS:-/data0/home/admin/workspace/glm53-work/formal.dispatchpair-WpTafy5p/results}"
py="${GLM_RUNTIME_PYTHON:-/data0/home/admin/workspace/glm53-work/glm53-runtime-qgmxfwva/venv/bin/python}"
test -s "$job/results/eco8_count_first/result.json"
"$py" scripts/sm100/glm53_matrix.py report "$job/results"
parent=$(mktemp -d "$job/cpu-receipt-XXXXXXXX")
dest="$parent/formal.countfirst-37b5d98-cpu"
python3 scripts/sm100/glm53_receipt.py "$job/results" "$dest" 0
python3 scripts/sm100/glm53_publish.py "$dest"
)
~~~
