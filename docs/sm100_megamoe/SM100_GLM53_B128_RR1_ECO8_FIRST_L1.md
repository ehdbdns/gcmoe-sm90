# SM100 · GLM-5.3 EP8 · EPLB+RR1 与 EPLB+ECO8 首个 routed L1 两臂实测

**历史任务已完成。** 下方命令固定到两臂均提前领首票的历史执行包。当前 GLM 执行器的 ECO 默认采用分批发索引版（`678d587`，每卡 128 流时实测 158.508 µs/层），RR1 对照仍采用提前领首票。这次切换只更新代码和执行包。[当前执行包](./glm53_first_l1_pair_executor.tar.gz) · [分批版实测与 trace](./REPLY_SM100_GLM53_B128_ECO8_SPLIT_INDEX.md) · [历史两臂回执](./REPLY_SM100_GLM53_B128_RR1_ECO8_FIRST_L1.md)

本轮只执行下面两臂，各一次。以本轮 RR1 为基线，比较完整 MoE 的八卡最慢 rank 耗时。每个 compute cluster 都先从原有队列领取第一张 routed L1 票，确定对应槽、M 块和 N tile 后就发给 CTA。该 M 块数据就绪后才可发起 MMA。后续槽的计数可以继续到达。

| 执行顺序 | 每卡额外专家槽 | Compute SM | Dispatch SM | Plan SM | 计数与路由 |
|---|---:|---:|---:|---:|---|
| 1 · EPLB+RR1 | 1 | 136 | 12 | 0 | RR 物理槽沿用各源的 dispatch 计数协议 |
| 2 · EPLB+ECO8 | 8 | 136 | 11 | 1 | 单副本按目的槽汇总八个来源的贡献，直接 pull。多副本按 plan 配额分配 |

GLM-5.3 FP4 MoE / FP8 UE8M0，TP8/EP8，每卡 128 个独立流，全局 1,024 流，top‑8，M64，shared 优先。ECO 价格为 `T + 249M + 89A`，slack 402。两臂各用已有的对应 placement，读取同一组 prompts、反馈 token、路由 ID 和门控权重。保留权重预读、EP 权重过滤、lazy mmap、UVA 和每卡 184 GiB KV 预算。各臂沿用进程内 KV，统计 1,000 步，再测 1,000 步，每步 75 个 MoE 层。

**跳过公平性检查。** 启动器直接挂已有输入，跳过历史归档哈希、逐步请求归属审计、原生 top‑1、实时路由和 gate 权重的记录与回读比对。回执记为 `fairness_audit=skipped`。原生臂、旧单臂任务和额外审计作业均已移出本次调度。

## 启动

在共享节点 `e01-cn-il24rbk1805` 的持久 bash 会话中运行下面整段命令。保留调度器分配的八卡掩码。每臂开跑前启动器拿锁，连续两次确认八张卡均空闲，检查进程、设备句柄、显存和利用率。若卡忙则等待，保留其他用户的作业。有本任务在运行时请跟踪已有 job。每臂结束释放卡，两臂均结束后在 CPU 生成图表。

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
job=$(mktemp -d "$work/formal.firstl1pair-XXXXXXXX")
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
blob=f97e14c14991770e40e304bc65a1e39ab69fc39c
revision=474b894daedd65b20610858621fd35cd9029cf85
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
assert hashlib.sha256(payload).hexdigest() == "e5c68e24cb44851d406b750114ff33b0b3fbb12642ada5938a8b82990b080dae"
pathlib.Path("executor.tar.gz").write_bytes(payload)
PY
tar xzf executor.tar.gz -C "$job/repo"
echo "$revision" > "$job/repo/SOURCE_REVISION"
bash "$job/repo/scripts/sm100/glm53_execute.sh" "$job" --first-l1-pair "$previous"
)
~~~

## 交付

1. 回执列出本轮两臂完整 MoE（µs/层）、ECO 减 RR 的 µs 和百分比。每次调用先在各 rank 取最早角色入口到 combine 完成的跨度，再取八卡最大，最后对 75,000 次调用求均值。`main.csv` 的 `vs_rr_pct` 为负代表 ECO 更快。附 token IR、总 M 块、峰值 M 块、总激活槽、峰值激活槽、M 块 IR，以及 ECO routed MAE、拍卖接受和报价次数。
2. 用 `pair-phases.json` 列出完整 MoE 最慢 rank 的 dispatch 到首 pull、MoE 起点到首次 routed MMA、首至末 routed 和末 routed 到 combine，另列独立的八卡 routed 最大跨度，以及每 50 步的 20 组均值。首票发布、M 块 ready 和首次 MMA 是三个不同的事件，首次计算取实际 MMA 时间戳。
3. 两臂均开 trace 2。在测量步 2 的第 8、20、32 层各交付阶段 Perfetto、CTA absolute Perfetto、逐 rank 的 token / M 块 JSON 的 GitHub 地址。首块 ready 和首次 routed MMA 可在 `pair-phases.json` 的 `replay2_rank_timings` 中按 rank 查看。
4. 报自动回执路径、内核版本、两臂退出状态和八卡释放情况。保留私有原始数据与任务日志，清理本轮临时编译文件。若仅 CPU 汇总或上传失败，复用本轮归档补交；两臂完成的标志是各自的 `result.json`。执行者只可修复不改变语义的编译问题，回执附最小 diff。人工回执位置为 `docs/sm100_megamoe/REPLY_SM100_GLM53_B128_RR1_ECO8_FIRST_L1.md`。
