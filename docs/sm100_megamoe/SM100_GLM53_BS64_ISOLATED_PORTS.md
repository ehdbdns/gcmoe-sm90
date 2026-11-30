# SM100 · B300 · GLM-5.3 EP8 · BS64/rank · 上游 combine 与 dispatch 并发分别移植

本轮只跑两条正式臂。共同控制取历史最快自研 ECO8 `formal.b64-fjrShEpV` 的 **145.846685 µs/层**。每臂分别对照这条历史记录。上游整套内核 138.060346 µs/层使用不同的计时探针，仅供背景参考。

| 正式臂 | Combine | Dispatch 与 plan |
|---|---|---|
| `eco8_combine` | 按 token 的 top‑k 专家副本表确定可能的写入 rank，先用 TMA 搬 shared 与已就绪的 routed 分片，再等余下写入者。保留原 BF16 累加顺序与最后一笔输出写回等待 | 历史分段推索引，11 个 dispatch CTA，1 个独立拍卖 CTA |
| `eco8_fused_plan` | 历史八 rank 就绪等待 | 12 个 dispatch CTA，每 CTA 24 个 warp。单副本索引与 ordinal 在本地 staging 完成后，最后一个 CTA 的 18 个 warp 运行原拍卖及副本索引发布，其余 6 个 warp 与前 11 个 CTA 一起 pull；这 270 个 pull warp 各自领取独立的 token 序列 |

## 实验口径

同组八张空闲 B300，TP8/EP8，每 rank 64 条独立流，全局 512 流，top‑8、M32、每卡 8 个冗余槽。两臂均用自研的分段推索引、线性拍卖 `T + 249M + 89A`、slack 370、两笔峰值修正、136 个 compute SM、shared L1 描述符预取与 trace 2。复用历史 placement、prompts、反馈及统计和测量两套分 rank 的路由 bank。每臂 1,000 步统计、1,000 步测量，使用同一进程内的 KV。主指标覆盖 75 层 × 1,000 步，对每层先取八卡中最大的本地跨度，再取平均。跨度从 dispatch、compute、plan 最早设备戳至最后一个 combine warp 等完输出 TMA 后的结束戳。

## 执行

在节点 `e01-cn-il24rbk1805` 已获分配的八卡会话中执行下列整段。启动器先在 CPU 上复用运行环境、模型与缓存，核对历史文件，按历史卡序等待这八张卡**整组空闲**；两次检查均无其他计算进程后才启动。每臂结束释放本任务用卡锁，进入下一臂前重新检查。保留已有权重加载优化与 DeepGEMM 缓存。执行者仅可修复不改变语义的编译错误，附完整 diff 和日志。其他错误按原样回执。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
test -n "${CUDA_VISIBLE_DEVICES:-${SM100_GPU_UUIDS:-}}" || { echo '需要站点分配的八卡会话'; exit 2; }
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
grid="$work/bs64-eco8-isolated-ports-a566e48"
mkdir -p "$grid"
exec 6>"$grid/bootstrap.lock"
flock -n 6 || { echo "本批已在运行 $grid"; exit 0; }
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
token=${GH_TOKEN:-${GITHUB_TOKEN:-}}
if [[ -z $token ]] && command -v gh >/dev/null; then token=$(gh auth token --hostname github.com 2>/dev/null) || token=; fi
if [[ -z $token ]]; then
  token=$(printf 'protocol=https\nhost=github.com\n\n' | GIT_TERMINAL_PROMPT=0 git credential fill 2>/dev/null | sed -n 's/^password=//p') || token=
fi
test -n "$token" || { echo '需要节点已有的 GitHub 下载与回执身份'; exit 2; }
export GH_TOKEN=$token
cd "$grid"
revision=a566e48730746d78fb029a20c7e150680efc4f86
blob=1ebb7b990740e3abadfe49977720ef9dc3100a60
if [[ ! -d repo ]]; then
  printf 'Authorization: Bearer %s\n' "$GH_TOKEN" |
    curl -fsS --retry 3 --connect-timeout 10 --max-time 90 -H @- -H 'Accept: application/vnd.github+json' \
    "https://api.github.com/repos/ehdbdns/gcmoe-sm90/git/blobs/$blob" -o bundle.json
  python3 - "$blob" <<'VERIFY'
import base64, hashlib, json, pathlib, sys
obj = json.loads(pathlib.Path("bundle.json").read_text())
assert obj["sha"] == sys.argv[1] and obj["encoding"] == "base64"
data = base64.b64decode(obj["content"])
assert hashlib.sha256(data).hexdigest() == "d228c88c7c9a0f80278ff1baf60ed30695a99e817105d4cf130fa22d42b00fb5"
pathlib.Path("executor.tar.gz").write_bytes(data)
VERIFY
  unpack=$(mktemp -d "$grid/unpack-XXXXXXXX")
  tar xzf executor.tar.gz -C "$unpack"
  test "$(cat "$unpack/SOURCE_REVISION")" = "$revision"
  mv "$unpack" repo
fi
test "$(cat repo/SOURCE_REVISION)" = "$revision"
export GLM_BS64_HISTORY=${GLM_BS64_HISTORY:-"$work/formal.b64-fjrShEpV/results"}
bash repo/scripts/sm100/glm53_grid.sh "$grid" --ports-bs64
)
~~~

## 回执

1. 在 `docs/sm100_megamoe/REPLY_SM100_GLM53_BS64_ISOLATED_PORTS.md` 公布作业目录、代码 revision、卡序、两臂退出码、运行与放卡时间。回执列出每个 rank 的实际角色。combine 臂应为 1/2/4/3，融合臂为 1/2/3，融合臂的 plan 时间戳位于 role 1 内。
2. 用 `main.csv` 和 `ports-comparison.json` 并列历史 ECO8 与两臂完整 MoE、带符号差值和百分比、每 50 步窗口 delta 及更快的窗口数。分项列首 pull、首 routed CTA、routed 跨度、combine 尾段、plan 时长、token IR、总/峰 M 块、激活槽、拍卖次数和 routed 预测误差。标明历史对照的不同批次。
3. 附 replay 2 的第 8、20、32 层 kernel 和 absolute Perfetto 的 GitHub 文件地址，以及各 rank 的 token、M 块数。附 `sampled-pulls.json` 与两份 `port-output.json`。程序检查每层 4,096 条源坐标与目标专家、逐槽计数和历史一致；每臂计时结束后，重用已加载的第 77 层做三次单层回放（控制、控制、候选），检查 BF16 输出、槽数和拍卖状态。这三次调用不占正式测量窗口。
4. 提交已完成的结果、首个错误与释放记录。按完整 MoE 单独判断 combine 的收益，并用尾段与窗口差值解释。B300 combine 单项正确且比历史更快时，由仓库维护者继续 H20 移植；本任务的八卡资源仅用于上述两个 SM100 实验。结束后退出本任务启动的进程并释放预约，保留本批归档及共享缓存。
