# SM100 执行任务 · GLM-5.3 · ECO8 shared L1 描述符预取 · 单臂

运行 `eco8_prefetch`。目标是让 shared 更早发出首条 MMA，同时保持首个单副本 pull 的启动时间，并缩短完整 MoE。参考臂为历史 `formal.peak2-3e20c07/eco8_peak2`（157.273178 µs/层），另列历史 EPLB + RR1（161.131611 µs/层）。请在回执中分开写正确性检查和实测性能结论。[参考阶段数据](./glm53_formal_results/formal.peak2-3e20c07/pair-phases.json)

## 配置

| 项目 | 取值 |
|---|---|
| 设备和模型 | 共享 B300 节点的 8 张空闲卡，GLM-5.3 FP4 MoE / FP8 UE8M0，TP8、EP8 |
| 输入和放置 | 每个源 rank 128 个独立流，全局 1,024 流，top‑8。固定历史路由、gate 权重和逐层 ECO8 placement，每卡 8 个额外槽 |
| 内核 | M64，11 个 dispatch SM、136 个 compute SM、通信侧 1 个 plan SM。dispatch、含 shared 的 compute 和 plan 都是独立 CUDA Graph 根，combine 等三个生产者完成 |
| 拍卖 | 保留两笔 warm 峰值修正，`T + 249M + 89A`，slack 402 |
| 测量 | 单次装载，1,000 步统计 + 1,000 步测量，每步 75 个 MoE 层，进程内 KV，每卡 184 GiB。trace 2，记录测量步 2 的第 8、20、32 层 |

本次只改变 compute 的 TensorMap 预取。shared L1 首批输入的 4 个描述符由两个 TMA warp 在入口预取，其余 18 个由 epilogue warp 在原有启动同步后预取。计数发布、单副本和多副本索引路径及 shared/routed 数学运算沿用参考臂。设备调度允许 plan 先入场，按设备时钟上的 shared 开算、pull 开始和完整 MoE 判定效果。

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
job="$work/formal.prefetch-ae66687"
mkdir -p "$job/repo"
exec 7>"$job/prefetch-bootstrap.lock"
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
blob=e35b77432f9e08da3fc3d0e629460a2881fdf215
revision=ae666877f5e137959b4b3757ad60c767b4acba2e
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
assert hashlib.sha256(payload).hexdigest() == "06e4ff217e349e6af856129bbec1e735c8a4021a3dd7a833867f3ae3a02efc82"
pathlib.Path("executor.tar.gz").write_bytes(payload)
PY
tar xzf executor.tar.gz -C "$job/repo"
echo "$revision" > "$job/repo/SOURCE_REVISION"
bash "$job/repo/scripts/sm100/glm53_execute.sh" "$job" --shared-prefetch "$previous"
)
~~~

## 正确性和耗时验收

1. `scheduled-arms.json` 只含 `eco8_prefetch`。检查八卡 `setup.json` 的 `shared_prefetch_active`、角色配置和 trace 等级。执行者只运行、记录和回执，只有编译错误可做保持语义的最小修复，并附首错与 diff。
2. 单臂结束后，在计时窗口外复用最后一个真实测量步的第 77 层、已加载的权重和原进程。八个 rank 各运行旧版两次、新版一次，每次恢复同样的量化输入、路由、gate 权重和私有 warm plan 初态。检查两次旧版命中同一个 compute cubin、新版命中另一个。三次都应输出有限 BF16 值；逐位比较两组输出（每 rank 786,432 项），并比较本卡各槽收量和拍卖后状态。见 `eco8_prefetch/prefetch-output.json`。若旧版复跑本身不同，也要给出差异数。检查失败即提交失败回执，保留测量文件和 `timing-result.json`。
3. 对测量步 2 的三层，各自核对 8,192 个实际 pull 的来源 rank、token/top‑k 项、目标专家及槽位，见 `sampled-pulls.json`。附三层 kernel、CTA absolute Perfetto 和逐 rank token/M 块链接。提交 GPU 退出状态后再做 CPU 汇总。
4. 自动报告 `prefetch-comparison.json`。同时满足下列三个实测条件才标记本次达标。首个业务角色入口到首个 shared L1 MMA 的全窗口均值须低于 **4.409583 µs**。三层各自八 rank 平均的图起点到首个单副本 pull 须分别不晚于 **14.056、14.424、13.624 µs**。完整 MoE 须低于 **157.273178 µs/层**。另列各 rank 差值、从 dispatch 起算的单副本 pull、最慢 rank 的首 pull 与首 routed、三者重叠时长及 20 个 50 步窗口的差值。各层都用同 rank 自己的时间戳；三个采样层只代表所采样的调用。
5. 报告相对历史 ECO8 与 EPLB 的带符号百分比、主表指标、两笔峰值修正和拍卖次数。性能未达标也应发布实测值和失败的具体条件。人工回执放到 `docs/sm100_megamoe/REPLY_SM100_GLM53_B128_ECO8_SHARED_PREFETCH.md`，附结果 SHA、作业目录、退出码和八卡释放状态。保留原始 NPZ 与 Kineto，只清理本作业的临时文件。

## 断线或 CPU 汇总失败

先看同一个 job 的 `results/run.log`、`published-sha`、`receipt/`。若只是发布失败，直接对已有回执目录重试 `glm53_publish.py`。若 `results/eco8_prefetch/result.json` 已写完而离线汇总失败，以下操作只使用 CPU，复用八份 NPZ 与原 Kineto 采样。CPU 补交使用单独的回执目录，以便保留原始失败记录。GitHub 认证沿用上方节点身份。

~~~bash
(
set -euo pipefail
job="${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}/formal.prefetch-ae66687"
cd "$job/repo"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
export GLM_SHARED_PREFETCH=1 GLM_PEAK_TWO=1 GLM_COMPACT_B128=1 GLM_GRID_SOURCE=128 GLM_SLOT_BUDGETS=1 GLM_REFIT4=1
export GLM_SPLIT_INDEX_REFERENCE="${GLM_PREVIOUS_PAIR_RESULTS:-/data0/home/admin/workspace/glm53-work/formal.dispatchpair-WpTafy5p/results}"
py="${GLM_RUNTIME_PYTHON:-/data0/home/admin/workspace/glm53-work/glm53-runtime-qgmxfwva/venv/bin/python}"
test -s "$job/results/eco8_prefetch/result.json"
"$py" scripts/sm100/glm53_matrix.py report "$job/results"
parent=$(mktemp -d "$job/cpu-receipt-XXXXXXXX")
dest="$parent/formal.prefetch-ae66687-cpu"
python3 scripts/sm100/glm53_receipt.py "$job/results" "$dest" 0
python3 scripts/sm100/glm53_publish.py "$dest"
)
~~~
