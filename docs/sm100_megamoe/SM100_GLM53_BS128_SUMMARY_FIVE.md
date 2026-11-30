# SM100 · B300 · GLM‑5.3 EP8 · 每卡 BS128 五臂主表

本批在同一组八张 B300 上新测五臂。每卡 128 条独立流，全局 1,024 条，top‑8，每层共 8,192 条路由。主指标为完整 MoE 的设备时间，五臂均按上游的 combine warp 退出边界计时。执行器版本 `90882a36093167c3e66a176bd3e903593d3bc320`。

| 顺序 | 主表标识 | 每卡冗余槽 | 每卡物理槽 | 实现 |
|---|---|---:|---:|---|
| 1 | vanilla | 0 | 32 | 原生 GC，记录本批原生路由与反馈 |
| 2 | rr | 1 | 33 | 逐层 DeepInfer EPLB 放置 + RR |
| 3 | rr8 | 8 | 40 | 逐层 DeepInfer EPLB 放置 + RR |
| 4 | eco8_upstream | 8 | 40 | Natureal `64a95643`，上游 self-route、Hydro、dispatch 内 plan 及按写入方就绪读取的 combine |
| 5 | eco8_combine | 8 | 40 | 自研分段推 source index、独立 plan、两笔峰值修正、shared L1 描述符预取和按写入方就绪读取的 combine |

自研臂采用此前 BS128 最快底座，再加入 BS64 单项实测胜出的 combine。本批是这个组合在每卡 128 流下的首次测量。自研拍卖使用 `T + 249M + 89A`、slack 402；上游使用自身 M64 配置 `T + 260M + 111A`。M 为该 rank 上各物理槽的 M 块数之和，A 为有 token 的物理槽数。

## 负载与采集

- GLM‑5.3 FP4 MoE / FP8 UE8M0，TP8/EP8，M64，同一批 prompts、同一卡序。每臂 1,000 步统计、1,000 步测量；正式段每步 75 个 MoE 层，共 75,000 次满批调用。
- 原生臂一次生成两个阶段的源 rank 路由 ID、gate 权重及反馈。执行器依据本批原生统计独立生成 1 槽和 8 槽的逐层 EPLB 放置。RR8、上游 ECO8、自研 ECO8 共用同一个 `placement-extra8.npy`。四个消费臂装载相应放置并回放相同输入。每臂使用本进程连续的 KV，沿用每卡 184 GiB KV、预填充备用专家权重与尺度的 UVA offload、按 EP 读取 GC 权重、分页预读和已编译 DeepGEMM 缓存。
- 计时起点为各 rank 本次调用的 dispatch、compute 和存在时的 plan 三者中最早的设备入口。终点取该 rank 最后一个 combine 数学 warp 的退出戳，记录在其最后一笔输出 TMA 提交之后。计时点前省去额外的输出写回等待，内核循环中保护共享内存复用的等待继续执行。每次先算八卡各自的跨度、取最大值，再平均 75,000 次。所有相对百分比只用本批实测值作分母。
- 全程 trace 1。自研和对照使用摘要时钟，事件容量为 0。Natureal 沿用上游入口和退出戳，摘要补充 routed 首个 MMA 与末个 L2 epilogue 时间，用于计算预测误差。执行器跳过 Kineto、逐 CTA 事件、Perfetto、采样回放和 KV 快照读回。
- 交付 `main.csv`。列出各臂 MoE µs/层，相对原生、RR1、RR8 的带符号耗时变化，token IR、M 块 IR、总 M 块与单 rank 峰值 M、总激活槽与单 rank 峰值。两条 ECO 均记录 routed MAE、预测最慢 rank 前二命中率和距实际最慢 rank 的时间差。上游用该次已发布的逐槽 quota 和配置系数计算线性成本，逐槽核对实际接收数。自研同时给出报价、接受、成交率、零成交调用和两笔修正统计。Hydro 采用水位均衡，拍卖与自研修正字段留空，在回执标为“不适用”。

## 执行

SM100 执行者在节点 `e01-cn-il24rbk1805` 的 tmux 内运行下方整段。先取得调度器授予的八卡会话，并确认这组卡的预约允许本批实验。整组空闲时启动，每臂前持协作锁，两次核查利用率、显存、进程和设备句柄。若任一卡在用，留在 CPU 等待。权重分片所在的 3FS 暂时不可读时也在 CPU 等待。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
test -n "${CUDA_VISIBLE_DEVICES:-${SM100_GPU_UUIDS:-}}" || { echo '需要站点分配的八卡会话'; exit 2; }
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
batch="$work/bs128-summary-five-90882a36"
mkdir -p "$batch"
exec 6>"$batch/bootstrap.lock"
flock -n 6 || { echo "本批已在运行 $batch"; exit 0; }
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
token=${GH_TOKEN:-${GITHUB_TOKEN:-}}
if [[ -z $token ]] && command -v gh >/dev/null; then token=$(gh auth token --hostname github.com 2>/dev/null) || token=; fi
if [[ -z $token ]]; then
  token=$(printf 'protocol=https\nhost=github.com\n\n' | GIT_TERMINAL_PROMPT=0 git credential fill 2>/dev/null | sed -n 's/^password=//p') || token=
fi
test -n "$token" || { echo '需要节点已有的 GitHub 下载与回执身份'; exit 2; }
export GH_TOKEN=$token
cd "$batch"
rev=90882a36093167c3e66a176bd3e903593d3bc320
blob=0805df6d33badcd9513bd4c50a53d5093ec24648
if [[ ! -d repo ]]; then
  printf 'Authorization: Bearer %s\n' "$GH_TOKEN" |
    curl -fsS --retry 3 --connect-timeout 10 --max-time 90 -H @- -H 'Accept: application/vnd.github+json' \
    "https://api.github.com/repos/ehdbdns/gcmoe-sm90/git/blobs/$blob" -o bundle.json
  python3 - "$blob" <<'VERIFY'
import base64, hashlib, json, pathlib, sys
obj = json.loads(pathlib.Path("bundle.json").read_text())
assert obj["sha"] == sys.argv[1] and obj["encoding"] == "base64"
data = base64.b64decode(obj["content"])
assert hashlib.sha256(data).hexdigest() == "b02dcf623515a1068558414431450fb9b41a549e3daf59d20cd7baa42841c7a2"
pathlib.Path("executor.tar.gz").write_bytes(data)
VERIFY
  stage=$(mktemp -d "$batch/unpack-XXXXXXXX")
  tar xzf executor.tar.gz -C "$stage"
  test "$(cat "$stage/SOURCE_REVISION")" = "$rev"
  mv "$stage" repo
fi
test "$(cat repo/SOURCE_REVISION)" = "$rev"
if [[ ! -s job-path ]]; then mktemp -d "$work/formal.b128-XXXXXXXX" > job-path; fi
job=$(cat job-path)
receipt="$job/receipt/$(basename "$job")"
if [[ -s "$job/published-sha" ]]; then cat "$job/published-sha"; exit 0; fi
if [[ -s "$receipt/receipt.json" ]]; then
  python3 repo/scripts/sm100/glm53_publish.py "$receipt" > "$job/published-sha.tmp"
  mv "$job/published-sha.tmp" "$job/published-sha"
  cat "$job/published-sha"
  exit 0
fi
if [[ -e "$job/results" ]]; then
  echo "已有中断现场，保留已完成臂并提交部分回执：$job/results"
  GLM_FIVE_SUMMARY=1 GLM_FAST_GRID=1 python3 repo/scripts/sm100/glm53_receipt.py "$job/results" "$receipt" 1
  python3 repo/scripts/sm100/glm53_publish.py "$receipt" > "$job/published-sha.tmp"
  mv "$job/published-sha.tmp" "$job/published-sha"
  cat "$job/published-sha"
  exit 1
fi
for key in ${!GC_MOE_@}; do unset "$key"; done
unset GLM_GRID_ROOT
export GLM_MODEL=${GLM_MODEL:-/mnt/hf3fs/3fs/models/GLM-5.3-FP4Moe-FP8ue8m0}
CUDA_VISIBLE_DEVICES='' python3 repo/scripts/sm100/glm53_wait_model.py "$GLM_MODEL"
bash repo/scripts/sm100/glm53_execute.sh "$job" --summary-five-bs128
)
~~~

执行者只负责运行与回执。仅可处理编译器明确报告且能保留语义的兼容性错误，记录完整诊断、最小 diff、修前修后版本及受影响臂。保持 batch、冗余、输入、M64、trace 和计时边界。原生成功后，若单个后续臂失败，启动器保留已完成数据，继续其余臂。若原生失败，后续臂缺本批路由和统计，直接回传首个错误。每臂退出即放卡，全批结束后清理本任务遗留进程并归还预约，保留共享环境、缓存与本批归档。

## 回执

启动器自动发布 `docs/sm100_megamoe/glm53_formal_results/formal.b128-<本批标识>/`。另在 `docs/sm100_megamoe/REPLY_SM100_GLM53_BS128_SUMMARY_FIVE.md` 提交简短回执，链接 `main.csv` 和 `receipt.json`，打印五臂主表、实际 trace 设置、卡序与放卡状态。对于部分成功，列出完成臂、每个失败臂的首个错误和本机归档路径。归档中的路由 bank、权重及 KV 仅留在执行机。
