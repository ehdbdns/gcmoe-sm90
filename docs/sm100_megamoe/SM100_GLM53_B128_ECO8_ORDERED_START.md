# SM100 执行任务 · GLM-5.3 · BS128/rank · ECO8 实际启动顺序

本轮只跑改后的 ECO8。上一轮第 2 步第 8 层 rank 0 的设备时钟显示，plan 在 0.000 µs、dispatch 在 1.856 µs、shared 首条 MMA 在 5.856 µs 开始。验证这一次每个 rank 都先开始 dispatch，再发出 shared L1 矩阵指令，随后 plan 才进场。单独报告三个角色仍有多长的重叠时间及完整 MoE 的代价。

## 本臂配置

| 项目 | 设置 |
|---|---|
| 模型与设备 | 同一共享节点 8 张 B300，GLM‑5.3 FP4 MoE / FP8 UE8M0，TP8、EP8 |
| BS | 每个源 rank 独立 128 个流，全局 1,024 流，top‑8，每步 75 个 MoE 层 |
| ECO | 每卡 8 个额外槽，固定上轮逐层 placement，M64，136 个 compute SM、11 个 dispatch SM、通信侧预留 1 个 plan SM |
| 价格与修正 | `T + 249M + 89A`，slack 402，保留最快版的两笔 warm 峰值修正、原分批 source index 路径 |
| 运行 | 单次装载，1,000 步统计 + 1,000 步测量。复用已存输入，各臂 KV 沿用进程内路径，每卡 184 GiB，跳过全窗口公平性读回 |
| Trace | 级别 2，第 2 个测量步的模型层 8、20、32，kernel 与 CTA absolute Perfetto，逐 rank token、M 块 |
| 参考 | 历史 ECO8 两笔修正 157.273178 µs/层，历史 EPLB + RR1 161.131611 µs/层。两条参考均取已发布结果 |

本轮使用同一价格、拍卖和峰值修正。图上新增两个设备端放行节点。dispatch 发布本轮 epoch 后，第一个节点结束并允许 compute 入场。任一处理 shared L1 的 leader 在发出首组 K128 MMA 后发布该 epoch，第二个节点结束并允许独立的 plan kernel 入场。各生产者可继续执行，combine 汇合三者。实际开始与结束均以原有设备时钟为准。主表和采样层的完整 MoE 从首个放行线程或首个业务角色最早的时间算到 combine 结束。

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
job="$work/formal.ordered-3888b69"
mkdir -p "$job/repo"
exec 7>"$job/ordered-bootstrap.lock"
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
blob=d1c139c0447cdb09914f7b2abefd998ed971dc00
revision=3888b6986a1eca9897bc88035852c5a6a86d42a7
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
assert hashlib.sha256(payload).hexdigest() == "594dd1318e49c771f9d93e0341f266b74aca5da262e36d0d3fedcffd0230c5cd"
pathlib.Path("executor.tar.gz").write_bytes(payload)
PY
tar xzf executor.tar.gz -C "$job/repo"
echo "$revision" > "$job/repo/SOURCE_REVISION"
bash "$job/repo/scripts/sm100/glm53_execute.sh" "$job" --ordered-start "$previous"
)
~~~

## 核对与回执

1. 本次作业名是 `formal.ordered-3888b69`。原始数据中的臂标签沿用 `eco8_peak2`，可用 `setup.json` 的 `start_policy` 和任务 revision 区分本轮。只运行上方单臂命令。执行者可修不改变语义的编译错误，保留首错和最小 diff。若启动、时钟或数据检查失败，提交原始日志和失败回执。
2. 第一个已有统计步自动检查 75 层 × 8 rank 的设备时钟，见 `first-step-order.json`。正式报告以 1,000 步 × 75 层 × 8 rank 的 600,000 条本卡时钟验收。逐条核对 dispatch 入口 ≤ compute 入口 ≤ 首个 shared L1 MMA ≤ plan 入口，要求 `start-order.json` 中倒序数为零。报告同刻数、shared MMA 到 plan 的均值与最大值、三者平均重叠时长。等待超时或顺序失败时保留数据，停止本臂。
3. 打印包含放行开销的完整 MoE，一并列出相对 **157.273178** 和 **161.131611** 的 µs 与百分比。报告 20 个 50 步窗口、token IR、M 块与活跃槽峰值、routed 跨 rank 超均值百分比、两笔修正成交数。已有 `peak-comparison.json` 使用更早的 158.100022 ECO 分母，本轮两条正式分母见 `start-order.json`。
4. 附三层 kernel / absolute Perfetto、逐 rank 表及每层 8,192 个 top‑k 项的 pull 核对。第 8 层另报 rank 0 的 dispatch、首个 shared MMA、plan 相对起点时间，可直接与上轮对照。kernel Perfetto 中 `first admission thread entered` 为独立标记。
5. 在 `docs/sm100_megamoe/REPLY_SM100_GLM53_B128_ECO8_ORDERED_START.md` 回执，列出结果提交、退出码、作业路径及八卡释放状态。保留原始 NPZ、Kineto 和共享缓存，清理本次作业产生的临时文件。

## 断线或 CPU 汇总失败

先看同一个 job 的 `results/run.log`、`published-sha`、`receipt/`。若只是发布失败，直接对已有回执目录重试 `glm53_publish.py`。若 `results/eco8_peak2/result.json` 已写完而离线汇总失败，以下操作只使用 CPU，复用八份 NPZ 与原 Kineto 采样。CPU 补交使用单独的回执目录，以便保留原始失败记录。GitHub 认证沿用上方节点身份。

~~~bash
(
set -euo pipefail
job="${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}/formal.ordered-3888b69"
cd "$job/repo"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
export GLM_ORDERED_START=1 GLM_PEAK_TWO=1 GLM_COMPACT_B128=1 GLM_GRID_SOURCE=128 GLM_SLOT_BUDGETS=1 GLM_REFIT4=1
export GLM_SPLIT_INDEX_REFERENCE="${GLM_PREVIOUS_PAIR_RESULTS:-/data0/home/admin/workspace/glm53-work/formal.dispatchpair-WpTafy5p/results}"
py="${GLM_RUNTIME_PYTHON:-/data0/home/admin/workspace/glm53-work/glm53-runtime-qgmxfwva/venv/bin/python}"
test -s "$job/results/eco8_peak2/result.json"
"$py" scripts/sm100/glm53_matrix.py report "$job/results"
parent=$(mktemp -d "$job/cpu-receipt-XXXXXXXX")
dest="$parent/formal.ordered-3888b69-cpu"
python3 scripts/sm100/glm53_receipt.py "$job/results" "$dest" 0
python3 scripts/sm100/glm53_publish.py "$dest"
)
~~~
