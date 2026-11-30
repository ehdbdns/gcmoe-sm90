# SM100 执行任务 · B300 · GLM‑5.3 EP8 · BS64/rank · ECO8 两臂

本任务第一臂已完成，后续只执行主副本索引臂。[补跑任务书](./SM100_GLM53_BS64_CANONICAL_RETRY.md)

**同批新跑两臂，依次运行历史最快的分段推送版和 Natureal 主副本索引版。** 主要指标为 1,000 个测量步、75 个 MoE 层中，每次调用的八卡最大完整 MoE 跨度，再对步和层取平均。历史最快的 145.8467 µs/层供核对，同批差值以新测第一臂为分母。

| 顺序 | 输出目录 | 实际运行路径 |
|---|---|---|
| 1 | `eco8` | 同历史最快版的源码补丁链。dispatch 推单副本索引，plan 发布配额后向分到 token 的副本推索引。 |
| 2 | `eco8_canonical` | 按 Natureal `a44d47d` 快速扫描路径处理。dispatch 轮转分配来源，每源的 top‑k 分成四段 bulk copy。扫描产生本地 planner 的需求计数，每个专家只有其第一个活跃物理槽写索引。单副本等本槽来源计数齐备即可拉激活，多副本等配额及主副本索引就绪，再读取对应索引并从实际源 rank 拉激活。 |

两臂都使用同一组 B300、GLM‑5.3 FP4 MoE / FP8 UE8M0、TP8/EP8、每 rank 64 条不同流（全局 512）、top‑8、M32、8 个冗余槽/rank、11 个 dispatch SM、136 个 compute SM、1 个独立 plan SM。图采用独立的 dispatch、shared、plan 根节点，开启 shared L1 描述符预取。拍卖沿用 `T + 249M + 89A`、slack 370、两笔峰值修正。两臂各自使用连续 KV、96 GiB/卡、1,000 步统计和 1,000 步测量，均开启 trace 2。

## 启动

在分配给本作业的八卡会话里开 tmux，执行下方整段。每臂开跑前启动器会对已授权的同一组 GPU 连续两次检查利用率、显存、设备句柄和活动进程。**有其他作业时等待，八卡均空闲才开始。** 每臂完成即释放八卡。启动器复用权重加载优化、历史 GPU 顺序、已授权的软件栈与 DeepGEMM 缓存。

输入沿用节点上的 `/data0/home/admin/workspace/glm53-work/formal.b64-fjrShEpV/results`，含原 placement、prompts、反馈 token 和 16 份路由 bank。如整份目录已迁移，设置 `GLM_BS64_HISTORY` 指向同一归档。执行者只负责运行、交付及编译失败时的最小等价修复。保留原始编译错误和 diff。对输入、内核语义、SM 分配、trace 或显存配置的任何额外变更会影响结论，遇到这些问题时提交失败回执。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
test -n "${CUDA_VISIBLE_DEVICES:-${SM100_GPU_UUIDS:-}}" || { echo "请先取得站点分配的八卡会话"; exit 2; }
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
grid="$work/bs64-eco8-canonical-pair-cffd495"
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
blob=c26b84621d15ea115a05078d3e68d95e22e7bc6d
revision=cffd495e7e0ac36c0c7dfed86f783b9e0df32dd6
if [[ ! -s repo/SOURCE_REVISION ]]; then
  printf 'Authorization: Bearer %s\n' "$GH_TOKEN" |
    curl -fsS --retry 3 --connect-timeout 10 --max-time 90 -H @- -H 'Accept: application/vnd.github+json' \
      "https://api.github.com/repos/ehdbdns/gcmoe-sm90/git/blobs/$blob" -o bundle.json
  python3 - "$blob" <<'VERIFY'
import base64, hashlib, json, pathlib, sys
j = json.loads(pathlib.Path("bundle.json").read_text())
assert j["sha"] == sys.argv[1] and j["encoding"] == "base64"
data = base64.b64decode(j["content"])
assert hashlib.sha256(data).hexdigest() == "01a59930c8782cdb323fd9867a866686a4e7bd52017a39879af81eff571db85b"
pathlib.Path("executor.tar.gz").write_bytes(data)
VERIFY
  tar xzf executor.tar.gz -C repo
  echo "$revision" > repo/SOURCE_REVISION
fi
test "$(cat repo/SOURCE_REVISION)" = "$revision"
bash repo/scripts/sm100/glm53_grid.sh "$grid" --canonical-pair-bs64
)
~~~

## 验收与回执

1. `scheduled_arms.json` 和 `receipt.json` 应记录两条完整新臂，`complete_arms` 顺序为 `eco8, eco8_canonical`，两臂各有本次作业自己的 `result.json`。首臂八个 rank 的 `self_route_active` 均为 false，第二臂均为 true。
2. 用 `canonical-pair.json` 和 `main.csv` 报告两臂主表指标、相对变化 `100 × (新臂 / 同批第一臂 − 1)`、每层差多少微秒、20 个 50 步窗口中有多少更快。用 `pair-phases.json` 对照 dispatch 至首个 pull、图起点至首个 routed CTA、routed 跨度和 combine 尾段。两臂都给出采样的首个满 M 块时间。
3. 测量第 2 步的第 8、20、32 层，每臂每层交付 kernel Perfetto、absolute CTA Perfetto、各 rank 的 token/M 块数据。采样层各应有 4,096 个唯一源坐标，实际目的专家匹配路由，逐槽比较两臂接收数量和配额。新臂另给出有多少 token 需要使用远端主副本索引、单副本首次 pull 相对配额发布时间，以及末个本地扫描 CTA 的发布时间。此末次发布允许与 pull 重叠。
4. 启动器将报告上传至 `docs/sm100_megamoe/glm53_formal_results/formal.b64-<本次编号>/`。执行者把结论、实际源码版本、退出码、八卡释放时间和两臂第 8 层 Perfetto 的 GitHub 链接写入 `docs/sm100_megamoe/REPLY_SM100_GLM53_BS64_CANONICAL_PAIR.md`。发布失败时保留作业目录，重试交付已有数据。已完成的单臂保留原始数据。退出后检查无本任务残留 GPU 进程，保留共享缓存、历史输入和可复核的原始结果。

本机已从执行包重建两棵源码树，验证控制臂的 dispatch 和 planner 源码与历史归档一致，并编译新臂的 `sm_103f` dispatch 和 CUDA planner。CPU 已核验 75 层静态表及三层历史路由。八卡性能与设备间同步由本次实测确认。
