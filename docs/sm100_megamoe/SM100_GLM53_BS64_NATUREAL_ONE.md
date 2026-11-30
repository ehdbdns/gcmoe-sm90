# SM100 执行任务 · B300 · GLM-5.3 · 每卡 64 流 · Natureal 原版 ECO8 单臂补跑

在原 B300 节点只跑一个新臂。执行器包含从 Natureal 的 `push-dispatch` 克隆、按提交 `64a95643adb15c1cc921c3d7e3ee48f35a4072a3` 导出的完整 `gc_moe/` 目录及许可证。执行包使用我们的真实模型、实测路由和外部统计适配器。设备端使用该提交的原文件。[上游源码](https://github.com/Natureal/gc-moe/tree/64a95643adb15c1cc921c3d7e3ee48f35a4072a3/gc_moe)

首次执行在 vLLM 捕获整步 CUDA Graph 时返回错误 900，完成 0/1 臂。请从下面的新目录启动一次。执行器在捕获前为 75 个 MoE 层分别保留输出缓冲，用该层真实权重、放置表、输出地址和统计地址实例化上游子图。捕获时上游把这些子图挂入 vLLM 父图。额外输出缓冲为每卡 56.25 MiB。准备子图只需构图，无需额外执行模型步。[首次回执](./REPLY_SM100_GLM53_BS64_NATUREAL_ONE.md)

| 项目 | 此次设置 |
|---|---|
| 输入 | GLM-5.3 FP4 MoE / FP8 UE8M0，TP8、EP8，64 条独立流/rank，全局 512，top-8 |
| 放置 | 原 75 层 ECO8 放置表，40 槽/rank，M32。每层权重、元数据在 warmup 和捕获前即按最终放置装入。上游图按值捕获各 rank 的单副本前缀长度 |
| 调度 | 上游 self-route、dispatch 内融合 Hydro planner、按副本依赖分批读取 combine。采用上游 M32 权重 `T + 272M + 117A`。现有放置的紧凑 Hydro 路径命中 0/75 层，实际运行普通 Hydro |
| 运行 | 同一模型进程、连续 KV 96 GiB/rank，1,000 步统计 + 1,000 步正式测量。复用历史 prompts、反馈、统计与测量的 16 份路由 bank；统计步也在固定布局上运行 |
| 历史对照 | `formal.b64-fjrShEpV` 的 ECO8 **145.84668544 µs/层**。同批原生 151.23216171、EPLB1 149.05888469 µs/层。此次 GPU 调度仅含上游 ECO8 |
| 测量 | 每次取每个 rank 最早 dispatch/compute/plan 设备标记至最后 combine warp 完成，再取八卡最大值。主值为 1,000 步 × 75 层的均值。历史使用 trace 2，此次使用上游 LEAN_PROBE。两套埋点及开销不同 |

### 运行

在节点 `e01-cn-il24rbk1805` 的八卡分配会话里开 tmux。**仅在分配的八卡全部空闲时占用，任意一卡忙就等待。** 启动器核对历史卡序、进程、设备句柄、显存与利用率，连续两次满足空闲条件才开跑。沿用原 vLLM/CuTe 环境、按 rank 读权重、权重预读与 DeepGEMM 缓存。把下面整段粘贴执行。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
test -n "${CUDA_VISIBLE_DEVICES:-${SM100_GPU_UUIDS:-}}" || { echo '请进入获分配的八卡会话'; exit 2; }
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
grid="$work/bs64-natureal-64a9564-capture-retry"
mkdir -p "$grid/repo"
exec 6>"$grid/bootstrap.lock"
flock -n 6 || { echo "任务已在运行 $grid"; exit 0; }
token=${GH_TOKEN:-${GITHUB_TOKEN:-}}
if [[ -z $token ]] && command -v gh >/dev/null; then token=$(gh auth token --hostname github.com 2>/dev/null) || token=; fi
if [[ -z $token ]]; then
  token=$(printf 'protocol=https\nhost=github.com\n\n' | GIT_TERMINAL_PROMPT=0 git credential fill 2>/dev/null | sed -n 's/^password=//p') || token=
fi
test -n "$token" || { echo '需要节点已有的 GitHub 下载与回执身份'; exit 2; }
export GH_TOKEN=$token
cd "$grid"
blob=c5ce6514a2e93ff1580d37abd10d9e698846707e
revision=ce527d6cc4efa8c3a5cd93b957fd6b52260fcc16
if [[ ! -s repo/SOURCE_REVISION ]]; then
  printf 'Authorization: Bearer %s\n' "$GH_TOKEN" |
    curl -fsS --retry 3 --connect-timeout 10 --max-time 90 -H @- -H 'Accept: application/vnd.github+json' \
      "https://api.github.com/repos/ehdbdns/gcmoe-sm90/git/blobs/$blob" -o bundle.json
  python3 - "$blob" <<'VERIFY'
import base64, hashlib, json, pathlib, sys
j = json.loads(pathlib.Path("bundle.json").read_text())
assert j["sha"] == sys.argv[1] and j["encoding"] == "base64"
b = base64.b64decode(j["content"])
assert hashlib.sha256(b).hexdigest() == "219c43b758dfba11e2a43820f977e8d236d90fd6bca4de0c1696138112fa5b60"
pathlib.Path("executor.tar.gz").write_bytes(b)
VERIFY
  tar xzf executor.tar.gz -C repo
  printf '%s\n' "$revision" > repo/SOURCE_REVISION
fi
test "$(cat repo/SOURCE_REVISION)" = "$revision"
export GLM_BS64_HISTORY=${GLM_BS64_HISTORY:-"$work/formal.b64-fjrShEpV/results"}
bash repo/scripts/sm100/glm53_grid.sh "$grid" --natureal-bs64
)
~~~

历史目录迁移时，`GLM_BS64_HISTORY` 指向同一份含私有输入的 `results` 目录。启动器在占卡前检查该目录的放置、原生配置和 16 份 bank。遇到输入缺失、运行超时、CUDA trap 或计数校验失败时，保留原始日志和现场，交失败回执。编译错误可排查工具链，附原始错误和修复 diff；改过上游源码的产物须单列，不计入原版结果。

### 回执

在 `docs/sm100_megamoe/REPLY_SM100_GLM53_BS64_NATUREAL_CAPTURE_RETRY.md` 写本次回执。每个 rank 的 `setup.json` 记录 `prepared_layers` 和 `captured_layers`，两列应全部覆盖第 3 至第 77 层。列出执行器和内核提交、GPU 型号与卡序、实际加载的角色、运行与释放时间、两个窗口各 1,000 次 full graph replay、退出码和自动归档的 GitHub 地址。主结果取 `upstream-comparison.json`，列出完整 MoE、相对历史 ECO8 的带符号 µs 和百分比、20 个 50 步窗口里更快的个数，以及 token IR、总/峰值 M 块、M 块 IR、总/峰值活跃槽。注明这是上游整套实现与历史的跨批次对照。若差值接近历史重复测量的波动，请按实报告。

第 2 步第 8、20、32 层分别交 kernel Perfetto 和各 rank 的 token/M 块 JSON。它们来自本臂真实的 torch profiler 和接收计数。程序核验所有正式调用每层合计 4,096 条路由，三个采样层按逻辑专家逐一对比历史路由量。原始 Kineto 和八份 `upstream-rank*.npz` 留在私有作业目录。发布失败时用同一网格目录重试交付。结束后释放八卡，检查本作业无 GPU 残留，保留共享缓存和历史归档。
