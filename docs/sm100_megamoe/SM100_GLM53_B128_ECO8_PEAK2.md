# SM100 执行任务 · GLM-5.3 · ECO8 两笔峰值修正 · 仅一臂

只在共享 B300 节点运行一次 `eco8_peak2`，用已有 `formal.dispatchpair-WpTafy5p/eco8` 的 158.10002176 µs/层作分母。按本次要求提交 **dispatch → shared → ECO plan**，三个 CUDA Graph 根独立，combine 在生产者结束后运行。历史分母的根顺序为 shared → dispatch → plan。结果体现启动顺序及两笔峰值修正的合计效果。[历史主表](./glm53_formal_results/formal.dispatchpair-WpTafy5p/main.csv) · [历史阶段数据](./glm53_formal_results/formal.dispatchpair-WpTafy5p/pair-phases.json)

## 执行配置

| 项目 | 本臂 |
|---|---|
| 模型和工作量 | GLM‑5.3 FP4 MoE / FP8 UE8M0，TP8/EP8，每个 rank 128 个独立流，全局 1,024 流，top‑8，每步 75 个 MoE 层 |
| 放置和计算 | 固定上轮逐层 placement，每卡 8 个额外槽，M64，136 compute SM、11 dispatch SM、通信侧 1 个 plan SM |
| 索引路径 | 沿用最快的分批索引实现。dispatch 先写单副本 source index，plan 发布固定槽总数，配额就绪后补发多副本索引 |
| 拍卖和修正 | 线性价格 `T + 249M + 89A`，slack 402。原拍卖结束后，仅在 warm plan 中寻找第一笔能降低八卡峰值的合法转移。第一笔成交后重算八卡价格，第二笔至少再降 7 个价格单位才成交。满块或本专家唯一尾块只能转给另一个 rank 的已有活跃副本槽 |
| 测量 | 一次启动、1,000 步统计 + 1,000 步测量。沿用上轮 prompts、反馈 token、路由和 gate 权重。使用本臂进程内 KV，每卡 184 GiB。跳过全窗口公平性读回 |
| 采样 | trace 2，测量步 2 的模型层 8、20、32，各产出 kernel Perfetto、CTA absolute Perfetto 和逐 rank token / M 块表 |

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
job="$work/formal.peak2-3e20c07"
mkdir -p "$job/repo"
exec 7>"$job/peak2-bootstrap.lock"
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
blob=dc56c9f4316d8868875b98a4daa6465f69004126
revision=3e20c07c0ef3f78455ad3ac57dc720a96674ec52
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
assert hashlib.sha256(payload).hexdigest() == "008d783795ddf7de5c7124171fde6d57b7a50890a3fbc1235b051b806558fb89"
pathlib.Path("executor.tar.gz").write_bytes(payload)
PY
tar xzf executor.tar.gz -C "$job/repo"
echo "$revision" > "$job/repo/SOURCE_REVISION"
bash "$job/repo/scripts/sm100/glm53_execute.sh" "$job" --peak-two "$previous"
)
~~~

## 每臂回执

1. 在 `main.csv` 核实唯一结果为 `eco8_peak2`。逐 rank 实际设置应为角色 1 dispatch、2 含 shared 的 compute、4 plan、3 combine；前三个节点的 SM 配额依次为 11、136、1。分别报告设备时钟上的三者实际启动次序命中率和 shared L1、dispatch、plan 的重叠时长。
2. 对照历史完整 MoE 158.10002176 µs/层，给出本臂实测、带符号差值和百分比，负值代表更快。同时报告最慢 rank 的 dispatch→首 pull、图起点→首个 routed MMA、首至末 routed、末 routed→combine、八卡平均 plan 时长；给出 20 个对应 50 步窗口中有几组更快。两个运行彼此独立。
3. 报 routed 最慢 rank 与均值的差距。口径为每个调用在本卡先算首至末 routed 时长，求八卡最大与均值，然后平均 75,000 个调用的超均值百分比。历史八卡最大跨度均值为 124.099420 µs。CPU 在原始八份时钟文件仍可用时自动补算历史均值和超均值百分比，文件缺失时保留该项空值。
4. 报 token IR、M 块数与峰值、活跃槽、routed MAE、拍卖提议和成交，以及 `first_moves`、`second_scans`、`second_moves`、两笔分别累计降低的价格。发生率的分母为 75,000 次调用。普通拍卖与事后两笔修正分别计数。附三个采样层的 GitHub Perfetto 地址、逐 rank 表和每层 8,192 个 top‑k 项的 pull 核对结果。
5. 自动结果放在 `docs/sm100_megamoe/glm53_formal_results/formal.peak2-3e20c07/`。人工回执放到 `docs/sm100_megamoe/REPLY_SM100_GLM53_B128_ECO8_PEAK2.md`，附实测 SHA、job、退出码、八卡释放状态和结果链接。执行者只运行与回执，仅允许修不改变语义的编译错误并附首错及最小 diff。保留原始数据和共享缓存，清理限于本作业的临时文件。

## 断线或 CPU 汇总失败

先看同一个 job 的 `results/run.log`、`published-sha`、`receipt/`。若只是发布失败，直接对已有回执目录重试 `glm53_publish.py`。若 `results/eco8_peak2/result.json` 已写完而离线汇总失败，以下操作只使用 CPU，复用八份 NPZ 与原 Kineto 采样。CPU 补交使用单独的回执目录，以便保留原始失败记录。GitHub 认证沿用上方节点身份。

~~~bash
(
set -euo pipefail
job="${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}/formal.peak2-3e20c07"
cd "$job/repo"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
export GLM_PEAK_TWO=1 GLM_COMPACT_B128=1 GLM_GRID_SOURCE=128 GLM_SLOT_BUDGETS=1 GLM_REFIT4=1
export GLM_SPLIT_INDEX_REFERENCE="${GLM_PREVIOUS_PAIR_RESULTS:-/data0/home/admin/workspace/glm53-work/formal.dispatchpair-WpTafy5p/results}"
py="${GLM_RUNTIME_PYTHON:-/data0/home/admin/workspace/glm53-work/glm53-runtime-qgmxfwva/venv/bin/python}"
test -s "$job/results/eco8_peak2/result.json"
"$py" scripts/sm100/glm53_matrix.py report "$job/results"
parent=$(mktemp -d "$job/cpu-receipt-XXXXXXXX")
dest="$parent/formal.peak2-3e20c07-cpu"
python3 scripts/sm100/glm53_receipt.py "$job/results" "$dest" 0
python3 scripts/sm100/glm53_publish.py "$dest"
)
~~~
