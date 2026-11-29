# SM100 · GLM-5.3 EP8 · ECO8 最快版与 dispatch 提前发送计数两臂

在共享 B300 节点上各实跑一次 ECO8。先重测历史最快的分批索引版，再测 dispatch 发计数版。主指标是完整 MoE 的八卡最慢耗时。历史最快版为 158.508 µs/层，正式对比的分母用本轮第一臂实测值。[历史回执](./REPLY_SM100_GLM53_B128_ECO8_SPLIT_INDEX.md)

| 顺序 | 结果名 | CUDA Graph 前三个独立根的插入顺序 | 单副本 pull 的前置条件 |
|---|---|---|---|
| 1 | `eco8` | compute（shared）→ dispatch → plan | dispatch 完成单副本索引交换，plan 发布固定槽总数 |
| 2 | `eco8_dispatch` | dispatch → compute（shared）→ plan | dispatch 确认八个来源的单副本索引可见，且本地固定槽总数已发布 |

新版中，各 dispatch CTA 在统计路由时累加本地直方图，一张既有 dispatch CTA 将带代际标签的计数行发往八个 rank。其余 dispatch CTA 可以同时写单副本索引。目的端 dispatch 汇总固定槽的 token 数，在来源索引可见后开始 pull。plan 同时读取计数做拍卖，配额就绪后按配额补发多副本索引。三项工作保持可重叠，图中真实开工顺序由各卡时间戳给出。

## 实验设置

GLM-5.3 FP4 MoE / FP8 UE8M0，TP8/EP8，每源 rank 128 个独立流，全局 1,024 流，top‑8。两臂均为每卡 8 个冗余槽、M64、136 个 compute SM、11 个 dispatch SM，另由 dispatch 分区提供 1 个 plan SM。线性价格为 `T + 249M + 89A`，slack 为 402。两臂均开启 trace 2，使用同一份逐层 placement、prompts、反馈 token、路由 ID 和 gate 权重。每臂统计 1,000 步、测量 1,000 步，每步 75 个 MoE 层。每卡 184 GiB KV，两段直接沿用本臂进程内 KV。启用权重预读、EP 加载和本地 mmap。跳过全窗口公平性回读。

## 执行

已领取或已完成的作业沿用其原始 revision。以下启动包供下次新作业使用。启动器设置 `VLLM_DEEP_GEMM_WARMUP=skip`，同一节点、账号和工具链的后续作业可复用 DeepGEMM 编译缓存。每个新进程仍装载本 rank 的 GC 权重，在实际 batch 上完成两次 CUDA Graph 预热后再计时。

在 `e01-cn-il24rbk1805` 节点的持久 bash 会话执行下段。只使用调度器分配的八卡，保留掩码。每臂启动前，启动器在锁内连续两次检查八卡的进程、设备句柄、显存和利用率。任一卡在用就等待。确认同任务是否已有运行中的 job，有则继续跟踪原 job。执行者只负责运行、汇总与回执，允许修复保持语义的编译错误，回执随附编译日志和最小 diff。运行错误保留现场并回报。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
test -n "${CUDA_VISIBLE_DEVICES:-${SM100_GPU_UUIDS:-}}" || { echo '请在已分配的八卡会话中运行'; exit 2; }
previous=${GLM_PREVIOUS_SPLIT_RESULTS:-/data0/home/admin/workspace/glm53-work/formal.split-QsWcz1zZ/results}
previous=$(realpath -e "$previous")
test -s "$previous/measure-reference-7.pt"
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
mkdir -p "$work"
job=$(mktemp -d "$work/formal.dispatchpair-XXXXXXXX")
mkdir "$job/repo"
echo "job=$job"
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
token=${GH_TOKEN:-${GITHUB_TOKEN:-}}
if [[ -z $token ]] && command -v gh >/dev/null; then token=$(gh auth token --hostname github.com 2>/dev/null) || token=; fi
if [[ -z $token ]]; then
  token=$(printf 'protocol=https\nhost=github.com\n\n' | GIT_TERMINAL_PROMPT=0 git credential fill 2>/dev/null | sed -n 's/^password=//p') || token=
fi
test -n "$token" || { echo '需要节点已有的 GitHub 下载与回执身份'; exit 2; }
export GH_TOKEN=$token
blob=5936ae6116cf66d627d8b6e88f23c485c22181b8
revision=c060b147893753105ee42d1e25fde11872426265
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
assert hashlib.sha256(payload).hexdigest() == "3612ddb90a41055a9af45bdb28ca54992033506c4de6ec096f0702ad105c6047"
pathlib.Path("executor.tar.gz").write_bytes(payload)
PY
tar xzf executor.tar.gz -C "$job/repo"
echo "$revision" > "$job/repo/SOURCE_REVISION"
bash "$job/repo/scripts/sm100/glm53_execute.sh" "$job" --dispatch-counts-pair "$previous"
)
~~~

## 交付

1. 两臂各报完整 MoE 的 µs/层，给出新版减原版的 µs 和带符号百分比。每步每层先在各卡取最早角色入口至 combine 完成的跨度，取八卡最大值，再平均 75,000 次。附 `main.csv` 中的 token IR、总量与峰值 M 块、总量与峰值激活槽、M 块 IR、routed MAE 及拍卖接受次数。附两臂每 50 步一组的 20 个 MoE 均值。
2. 用 `pair-phases.json` 比较完整 MoE 最慢 rank 上 dispatch 至首 pull、MoE 起点至首次 routed MMA、首至末 routed、末 routed 至 combine。附全窗口 dispatch 早于 plan 的比例，与 shared L1、dispatch、plan 三者的重叠时间。
3. 每臂在测量步 2 的第 8、20、32 层各给出 kernel 阶段 Perfetto、CTA absolute Perfetto 和八卡 token/M 块 JSON 的 GitHub 页面地址。按层按 rank 列出 dispatch 入口、首个单副本 pull、plan 结束、多副本索引补发区间、第一块 ready、首次 routed MMA。以首个单副本 pull 减 plan 完成的有符号差判断是否提前，并报提前的 rank 数及分母。某 rank 确无单副本 pull 时标注无样本。阶段图中 count exchange 的右端为首次任意 token pull。新版另标出本源发出计数行写指令和目的端即将发布固定槽总数的时间点。前者不代表远端已全部接收。
4. GPU 释放后，CPU 仅核对六份采样里实际 pull 的源索引、目标专家和覆盖数。每臂每个采样层应覆盖 8,192 个 top‑k 项，结果见 `sampled-pulls.json`。若只有 CPU 汇总或上传失败，用已保存的结果补交。同一 job 下两臂各有 `result.json` 时保留已完成的测量。
5. 自动回执在 `docs/sm100_megamoe/glm53_formal_results/formal.dispatchpair-*/`。人工回执写到 `docs/sm100_megamoe/REPLY_SM100_GLM53_B128_ECO8_DISPATCH_COUNTS_PAIR.md`，写明 revision、job 路径、两臂退出码、八卡释放状态和可点击的结果链接。保留私有采样和原始日志，仅清理本 job 的临时编译产物。

## 用原归档补报最快版的峰值与均值差

在任意时刻的独立 CPU 会话执行下面的命令，不需要等八卡空闲。使用历史分批索引版 `formal.split-QsWcz1zZ` 的八份测量时钟。把命令打印的完整 MoE 和 routed 两行结果写入本单人工回执，注明原始运行 ID。两臂 GPU 实验照常进行。

~~~bash
(
set -eu
previous=${GLM_PREVIOUS_SPLIT_RESULTS:-/data0/home/admin/workspace/glm53-work/formal.split-QsWcz1zZ/results}
py=${GLM_RUNTIME_PYTHON:-/data0/home/admin/workspace/glm53-work/glm53-runtime-qgmxfwva/venv/bin/python}
CUDA_VISIBLE_DEVICES='' "$py" - "$previous" <<'PY'
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1]) / "eco8"
durations = {"full_moe": [], "routed": []}
for rank in range(8):
    with np.load(root / f"measure-rank{rank}.npz", allow_pickle=False) as data:
        c = data["clocks"].astype(np.int64, copy=False)
    assert c.shape[:2] == (1000, 75) and c.shape[2] >= 16
    start = np.minimum(np.minimum(c[..., 0], c[..., 1]), c[..., 15])
    assert (start > 0).all() and (c[..., 4] >= start).all()
    durations["full_moe"].append(c[..., 13] - start)
    durations["routed"].append(c[..., 7] - c[..., 4])

for name, ranks in durations.items():
    ns = np.stack(ranks, axis=-1)
    assert (ns > 0).all()
    peak, mean = ns.max(axis=-1), ns.mean(axis=-1)
    if name == "full_moe":
        assert abs(peak.mean() / 1000 - 158.50768981333334) < 0.000001, "核对归档与时钟口径"
    pct = 100 * (peak - mean) / mean
    print(f"{name} calls={pct.size} mean_rank_us={mean.mean()/1000:.6f} "
          f"slowest_rank_us={peak.mean()/1000:.6f} gap_us={(peak-mean).mean()/1000:.6f} "
          f"mean_call_excess_pct={pct.mean():.6f}")
PY
)
~~~

`mean_call_excess_pct` 是每次调用先算（最慢 rank − 八卡均值）/ 八卡均值，再对 75,000 次调用取平均。每个 rank 的跨度在本卡时钟上相减。
