# SM100 · B300 · GLM‑5.3 · 每卡 BS64 · 补跑主副本索引臂

只占用八卡执行一次 `eco8_canonical`。本轮分段推索引的 `eco8` 已完成，执行者回报为 145.9446 µs/层。启动器从 `formal.b64-0RI5xmbt/results` 复制这条基线的原始数据，在新的目录中重算两臂主表并生成图。原作业归档保留。[上次回执](./REPLY_SM100_GLM53_BS64_CANONICAL_PAIR.md)

这次修正 role 1 主副本索引地址的类型。CuTe 分支和循环携带一个 64 位字节地址，在读取 32 位索引时构造对齐指针。本地用生产入口的 4 字节对齐重现了原错误，修正后的 4 字节和 16 字节对齐均已生成 `sm_103f` cubin。

### 配置与执行

GLM‑5.3 FP4 MoE / FP8 UE8M0，TP8/EP8，每 rank 64 条独立流、全局 512，top‑8、M32、每卡 8 个冗余槽。dispatch、compute、plan 分别使用 11、136、1 个 SM。保留 shared L1 描述符预取、线性 cost `T + 249M + 89A`、slack 370、两笔峰值修正及 trace 2。复用上次的 placement、prompts、反馈和 16 份路由 bank，候选臂使用连续 KV，重新跑 1,000 步统计加 1,000 步测量。

在原 B300 节点获分配的八卡会话中运行下列整段。启动器在 CPU 上检查旧文件，与发布过的回执核对，并在新目录记录 `canonical-control.json`。GPU 忙时等待，整组空闲后运行。复用现有基础环境、权重加载优化和 DeepGEMM 缓存。结束时释放本任务占用的 GPU 和预约。执行者只负责运行和交付；如有编译失败，可以提交保持语义的最小修复、完整 diff 和原始日志。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
test -n "${CUDA_VISIBLE_DEVICES:-${SM100_GPU_UUIDS:-}}" || { echo "请先取得站点分配的八卡会话"; exit 2; }
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
grid="$work/bs64-eco8-canonical-retry-2c8f18e"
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
blob=64ccf9373ef8f102a066fc633704cd8c7071f790
revision=2c8f18e7c60466287537db07cffd75fc3ff444bb
if [[ ! -s repo/SOURCE_REVISION ]]; then
  printf 'Authorization: Bearer %s\n' "$GH_TOKEN" |
    curl -fsS --retry 3 --connect-timeout 10 --max-time 90 -H @- -H 'Accept: application/vnd.github+json' \
      "https://api.github.com/repos/ehdbdns/gcmoe-sm90/git/blobs/$blob" -o bundle.json
  python3 - "$blob" <<'VERIFY'
import base64, hashlib, json, pathlib, sys
j = json.loads(pathlib.Path("bundle.json").read_text())
assert j["sha"] == sys.argv[1] and j["encoding"] == "base64"
data = base64.b64decode(j["content"])
assert hashlib.sha256(data).hexdigest() == "f44d3d386d10caf8dc0809f86bd79c8e1164e35a5659654222390303c9e2832c"
pathlib.Path("executor.tar.gz").write_bytes(data)
VERIFY
  tar xzf executor.tar.gz -C repo
  echo "$revision" > repo/SOURCE_REVISION
fi
test "$(cat repo/SOURCE_REVISION)" = "$revision"
export GLM_BS64_HISTORY=${GLM_BS64_HISTORY:-"$work/formal.b64-fjrShEpV/results"}
control=${GLM_CANONICAL_CONTROL_RESULTS:-"$work/formal.b64-0RI5xmbt/results"}
bash repo/scripts/sm100/glm53_grid.sh "$grid" --canonical-pair-bs64 "$control"
)
~~~

### 回执

1. 核对 `canonical-control.json` 中 `reused_arm=eco8`，新作业的 `resume-attempts.txt` 只应列 `eco8_canonical`。附实际代码 revision、退出码、用卡和释放时间。
2. 从原始设备时钟重算正式窗口的 `main.csv`、`pair-phases.json`、`canonical-pair.json`。分别列两臂完整 MoE、带符号差值及百分比、20 个窗口中候选更快的个数。对最慢 rank 分别列出 dispatch → 首个 pull（`slow_rank_dispatch_to_first_pull_us`）、graph 起点 → 首个 routed CTA（`slow_rank_to_routed_us`）、routed 跨度与 combine 尾段。plan 时长读取 `plan_rank_mean_us`。各列直接保留工具的口径。
3. 在测量第 2 步的第 8、20、32 层提供两臂 kernel 和 absolute CTA Perfetto、每 rank 的 token/M 块、首个满 M 块时间。逐层核对 4,096 个唯一来源坐标、目标专家、槽计数及配额。写出首次单副本 pull 与配额发布的先后，以及跨 rank 读取主副本索引的 token 数。
4. 自动归档后，在 `docs/sm100_megamoe/REPLY_SM100_GLM53_BS64_CANONICAL_RETRY.md` 写简明回执，附上第 8 层四张图的 GitHub 文件链接。若新臂中止，保留原始错误和已收集的数据，按实际完成情况回报。
