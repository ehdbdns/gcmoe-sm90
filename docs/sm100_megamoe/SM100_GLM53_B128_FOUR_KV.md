# SM100 · GLM-5.3 EP8 · 每卡 128 个独立流 · 四臂重跑

在上次的八张 SM103 GPU 上新跑 vanilla、RR1、ECO8、ECO12。每个源 rank 持有 128 个不同请求，全集 1,024 流，每步每 MoE 层有 8,192 个路由项。每臂先统计 1,000 个满批 decode 步，安装本臂放置后再测 1,000 步 × 75 层。新的 vanilla 会发布本轮请求、反馈、路由和两个 KV 快照，全部消费者复用。旧 BS128 两行仅作历史记录。

| 臂 | 每卡额外槽 | 物理槽/rank | routed M | 价格 |
|---|---:|---:|---:|---|
| vanilla | 0 | 32 | 64 | 原生 GC |
| rr | 1 | 33 | 64 | 逐层 EPLB 与 RR |
| eco8 | 8 | 40 | 64 | T + 249M + 89A |
| eco12 | 12 | 44 | 64 | T + 249M + 89A |

价格中的 M 是 rank 的 M 块数，A 为非空物理槽数。两条 ECO 的 slack 都是 402，最多六轮冷拍卖、一轮暖拍卖。使用同版 GLM-5.3 FP4 MoE / FP8 UE8M0 权重和数据类型，TP8/EP8、top-8、FULL_DECODE_ONLY、trace 2、shared 优先，136 个计算 SM 和 12 个通信 SM，ECO plan 从通信分区分配。保持原配置的 2,048 prefill chunk 和 2,464 最大序列长度。权重开启同一节点的 mmap、EP 过滤和重新加载前的预读。

## 显存处理

上次 ECO12 在装权重后还剩 187.49 GiB，却要一次申请 192 GiB KV；ECO8 在 FlashInfer 预热时需要 766 MiB，只剩约 395 MiB。本轮每臂统一使用 184 GiB/卡 KV，精度沿用原设置。原生 prefill 使用的两个 routed 权重及其 block scale 都纳入 vLLM 的 64 GiB/卡 UVA 预算，正式 decode 使用原 GPU GC 权重。实现另在准备 KV 前释放打包留下的空闲缓存，在放置时及时释放传输暂存，并在计时外分块验证路由。

每个 rank 在全部请求完成 prefill 后，按该请求当时实际长度加 2,000 步，逐请求逐组向上取整，核对已建 KV 池的实际块数。回传 `memory.json` 内的可用块、所需块、block size、最长起始长度、读回的 KV 预算、剩余显存及实际 UVA scale 字节。观察到 KV 不足、空卡自身 OOM 或公平性失败时，保留最早的错误和现场，按实际退出码回执。维持每卡 128 流、75 层、两个窗口及各臂槽数。

## 从执行节点启动

在 `e01-cn-il24rbk1805` 取得上轮八卡的站点预约。保留分配给你的 `CUDA_VISIBLE_DEVICES` 或 `SM100_GPU_UUIDS`。机器共用，每臂只使用这八卡，取得协作锁后连续两次核对设备进程、句柄、显存及利用率，有其他租户时等待。节点需有可锁页主存和可写结果盘，可沿用先前的 vLLM 0.31.0、torch 2.13.0+cu130、DSL 与本地 JIT 工具链。KV 快照在新私有目录中稀疏保存，旧作业保留。

从持久 bash 会话整段执行一次。下面的 GitHub 小包包含固定版本代码。脚本从节点已有的 GitHub 登录读取授权；保留打印的 job 路径。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
mkdir -p "$work"
job=$(mktemp -d "$work/formal.b128kv-XXXXXXXX")
echo "job=$job"
cd "$job"
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
token=${GH_TOKEN:-${GITHUB_TOKEN:-}}
if [[ -z $token ]] && command -v gh >/dev/null; then token=$(gh auth token --hostname github.com 2>/dev/null) || token=; fi
if [[ -z $token ]]; then
  token=$(printf 'protocol=https\nhost=github.com\n\n' | GIT_TERMINAL_PROMPT=0 git credential fill 2>/dev/null | sed -n 's/^password=//p') || token=
fi
test -n "$token" || { echo '需要节点授权的 GitHub 下载与回执身份'; exit 2; }
export GH_TOKEN=$token
mkdir repo
blob=99521b21a151721901209ce5319b3faf33193e45
printf 'Authorization: Bearer %s\n' "$GH_TOKEN" |
  curl -fsS --retry 3 --connect-timeout 10 --max-time 90 -H @- \
    -H 'Accept: application/vnd.github+json' \
    "https://api.github.com/repos/ehdbdns/gcmoe-sm90/git/blobs/$blob" -o bundle.json
python3 - "$blob" <<'PY'
import base64, hashlib, json, pathlib, sys
data = json.loads(pathlib.Path("bundle.json").read_text())
assert data["encoding"] == "base64" and data["sha"] == sys.argv[1]
payload = base64.b64decode(data["content"])
assert hashlib.sha256(payload).hexdigest() == "6891361bf8ed102c155e33d191e2abb7dedab9a095858aaa00bb165a6e1c6737"
pathlib.Path("executor.tar.gz").write_bytes(payload)
PY
tar xzf executor.tar.gz -C repo
echo af85ed9bc6d7864cc2516510d6688e2da25ea194 > repo/SOURCE_REVISION
bash repo/scripts/sm100/glm53_execute.sh "$job" --compact-b128
)
~~~

## 验收和交付

- 每臂检查八个 rank、满批计数、1,000 次正式 CUDA Graph 回放、请求顺序、原生 greedy top‑1、两个窗口的 KV 恢复、路由 ID/weight、逐层逻辑路由行守恒及配额。四行均须 `full_native_match=True`，KV 预算、块池、组块大小与本轮原生对应 rank 一致。
- 报告完整 MoE µs/层、相对本轮 vanilla/RR 的带符号变化、token IR、总及峰值 M 块、活跃槽、M 块 IR，ECO 另报 routed MAE、前二命中率、预测 rank 距实测最慢的时间差、报价/成交/零成交调用。保留测量步 2、层 8/20/32 的阶段和 absolute Perfetto 以及各 rank 的 token/M 块。
- 完成后启动器会把主表、setup/result、memory 记录、价格报告及三层 trace 打包到 `docs/sm100_megamoe/glm53_formal_results/formal.b128kv-…/` 并推送。在 `docs/sm100_megamoe/REPLY_SM100_GLM53_B128_FOUR_KV.md` 留下结果目录与提交、四臂状态、显存及容量余量、八卡退还情况。若仅上传失败，使用同一 job 的 `python3 repo/scripts/sm100/glm53_publish.py "$job/receipt/$(basename "$job")"` 补传。
- 执行者只可修保持语义的编译问题，保留首错、修补 diff、实际 SHA 与再验证结果。发生外部抢占时等共享卡空闲，任务自有进程及临时文件按站点规则清理，保留回执与本轮的私有可核验数据。
