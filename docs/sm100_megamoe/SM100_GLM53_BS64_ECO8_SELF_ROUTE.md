# SM100 执行任务 · GLM-5.3 EP8 · BS64/rank · ECO8 self-route 单臂

本轮已回执。当前 SM100 任务是同批重跑历史最快 ECO8 和主副本索引版两臂。[两臂任务书](./SM100_GLM53_BS64_CANONICAL_PAIR.md)

只新测一臂。用下方启动块运行 ECO8 self-route，直接与已完成的同批量最快 ECO8 比较。基准提交 `7459b68` 的完整 MoE 是 **145.84668544 µs/层**，最慢 rank 从 dispatch 入场到首个 pull 是 **15.394545 µs**，从图起点到首个 routed MMA 是 **22.288823 µs**。历史原生和 EPLB1 已有结果。[历史主表](./glm53_formal_results/formal.b64-fjrShEpV/main.csv) · [历史分阶段数据](./glm53_formal_results/formal.b64-fjrShEpV/pair-phases.json)

## 改动和观测目标

历史 split-index 的第一段由 dispatch 推单副本 source index，并保存多副本路由在源端的序号。第二段由 plan 按配额只向选中的副本推索引。新臂把索引生成移到目的 rank，保留按两类槽分别开始 pull 的调度逻辑。

1. 源 rank 发布本代 top-k 就绪。目的 rank 用 8 个现有 dispatch CTA 各负责一个源，每源一次 bulk TMA 读入 64 × 8 个 int64 路由 ID，即 4 KiB。按源 token 和 gate 的顺序生成本地候选索引及计数。连续出现同一专家、同一 rank 的被动副本和零配额都按既有放置规则处理。
2. 本地 8 份索引就绪后，单副本可以直接 pull。多副本沿用原拍卖和两笔峰值修正，等本 rank 的 quota 发布，再从同一批索引中选取自己的区间。plan 仍交换拍卖需要的计数。源端收到所有读完确认后才能回收 top-k，等待放在 dispatch 尾部。
3. 用完整 MoE 判断净收益。同时看首个单副本 pull、首个完整 M 块、首个 routed CTA、最慢 rank 的 routed 跨度和 combine 尾段。核对各 rank 的首个多副本 pull 在 quota 发布后。首个单副本 pull 相对 quota 的有符号时间给出实际重叠，负值表示该 rank 已在 plan 完成配额之前拉取。

## 固定配置

| 项目 | 本臂 |
|---|---|
| 机器与模型 | 站点分配的同一组 8 张空闲 B300，GLM‑5.3 FP4 MoE / FP8 UE8M0，EP8、TP8、top‑8 |
| 负载 | 每 rank 64 条不同流，全局 512 条，75 个 MoE 层，M=32 |
| 放置与调度 | 历史 EPLB 放置，8 冗余槽/rank，40 个物理槽/rank。136 个 compute SM、11 个 dispatch SM、1 个 plan SM，dispatch / shared / plan 三个独立图根，沿用 shared L1 描述符预取 |
| ECO | 线性价格 `T + 249M + 89A`，slack=370，两笔 warm 峰值修正 |
| 测量 | 一次模型装载，连续 KV，96 GiB/卡，1,000 步统计再测 1,000 步，完整 decode CUDA Graph，trace 2。第 2 个测量步捕获第 8、20、32 层 |

## 节点执行

在节点 tmux 中执行下面整段。执行者负责启动和回执，编译失败时可做最小等价修复，并附原始报错、diff 和实际代码版本。运行、显存或数据异常时保留现场，发布失败回执。使用当前站点已授权的八卡会话。启动器核对历史 GPU UUID 并恢复 rank 顺序，连续两次检查进程、设备句柄、显存和利用率。有人使用时等待，只有八卡均空闲才占用。

默认从节点 `/data0/home/admin/workspace/glm53-work/formal.b64-fjrShEpV/results` 读取原 prompts、反馈 token、16 份 route/gate bank 和原放置。历史目录如已整体搬迁，可事先设置 `GLM_BS64_HISTORY` 指向同一归档的 results 目录。缺件时回报路径，不重跑原生来生成输入。复用现成权重加载优化、运行时和 DeepGEMM 缓存。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
test -n "${CUDA_VISIBLE_DEVICES:-${SM100_GPU_UUIDS:-}}" || { echo "请先取得站点分配的八卡会话"; exit 2; }
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
grid="$work/bs64-eco8-self-route-296357e"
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
blob=78ef56f7d57350d180c1827f11a4e9bc649c4747
revision=296357e8e3b4d41f16833942aa780837bc3b1b75
if [[ ! -s repo/SOURCE_REVISION ]]; then
  printf 'Authorization: Bearer %s\n' "$GH_TOKEN" |
    curl -fsS --retry 3 --connect-timeout 10 --max-time 90 -H @- -H 'Accept: application/vnd.github+json' \
      "https://api.github.com/repos/ehdbdns/gcmoe-sm90/git/blobs/$blob" -o bundle.json
  python3 - "$blob" <<'VERIFY'
import base64, hashlib, json, pathlib, sys
j = json.loads(pathlib.Path("bundle.json").read_text())
assert j["sha"] == sys.argv[1] and j["encoding"] == "base64"
data = base64.b64decode(j["content"])
assert hashlib.sha256(data).hexdigest() == "917ebfd783834c459ee262fd83e446ca46525d563253e9dbdaab0a37b06cea29"
pathlib.Path("executor.tar.gz").write_bytes(data)
VERIFY
  tar xzf executor.tar.gz -C repo
  echo "$revision" > repo/SOURCE_REVISION
fi
test "$(cat repo/SOURCE_REVISION)" = "$revision"
bash repo/scripts/sm100/glm53_grid.sh "$grid" --self-route-bs64
)
~~~

## 输出与回执

- 入口自动发布到 `docs/sm100_megamoe/glm53_formal_results/formal.b64-<本轮编号>/`。回执须注明 `scheduled_arms=["eco8"]`、八个 rank 的 `self_route_active=true`、运行代码版本、完整步数和八卡释放时间。
- `main.csv` 是新臂主表。以 `self-route-comparison.json` 给出历史和本臂完整 MoE、差值 µs、相对变化百分比、20 个对应的 50 步窗口中快了几个。百分比用 `100 × (本臂 / 历史 − 1)`。同时给出阶段变化。两次测量分属不同作业，若改进很小，在回执里标出窗口波动。
- `eco8/perfetto/step0002-layer{08,20,32}` 每层给出 kernel Perfetto、absolute Perfetto 和 ranks JSON。提供可直接打开的 GitHub 文件地址。kernel 图保留 count exchange、pull token、shared L1/L2、wait token、routed GEMM 和 combine。新索引轨标出本地 top-k 发布、本 rank 的候选索引就绪和 replica quota 发布。新旧图的 count exchange 均按 dispatch 至首个 pull 解读，这包含等待和本地索引准备。
- 三层各核对 4,096 次真实 pull，每个源 token/gate 仅出现一次、目的专家正确、各槽数量与历史一致、多副本实际数量等于 quota。八卡退出后在 CPU 汇总并发布。仅发布约定的回执、汇总表与轨迹，私有权重、KV 和输入保存在节点原位置。网络中断后重执行同一启动块会复用已有回执；已有未封装数据时先保留原目录，优先用已有原始结果恢复汇总。

本机已从干净的上游源码依序应用执行包内的补丁，离线生成 SM103f 的 dispatch 与 plan cubin，并用三层历史轨迹复核本地索引和配额覆盖。八卡执行、跨卡同步和性能由本次回执确认。
