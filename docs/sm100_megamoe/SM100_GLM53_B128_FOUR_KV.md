# SM100 · GLM-5.3 EP8 · 每卡 128 个独立流 · 四臂重跑

**已有 BS128 作业时，在原 job 上执行下方的原地更新。** 已完成的臂直接计入本轮，正在执行的臂继续运行，后续臂由同一启动器接着跑。

在上次的八张 SM103 GPU 上新跑 vanilla、RR1、ECO8、ECO12。每个源 rank 持有 128 个不同请求，全集 1,024 流，每步每 MoE 层有 8,192 个路由项。每臂先统计 1,000 个满批 decode 步，安装本臂放置后再测 1,000 步 × 75 层。vanilla 发布本轮的请求、反馈 token 和逻辑路由供其余臂复用；各臂使用各自 vLLM 进程 GPU 上的 KV。旧 BS128 两行仅作历史记录。

| 臂 | 每卡额外槽 | 物理槽/rank | routed M | 价格 |
|---|---:|---:|---:|---|
| vanilla | 0 | 32 | 64 | 原生 GC |
| rr | 1 | 33 | 64 | 逐层 EPLB 与 RR |
| eco8 | 8 | 40 | 64 | T + 249M + 89A |
| eco12 | 12 | 44 | 64 | T + 249M + 89A |

价格中的 M 是 rank 的 M 块数，A 为非空物理槽数。两条 ECO 的 slack 都是 402，最多六轮冷拍卖、一轮暖拍卖。使用同版 GLM-5.3 FP4 MoE / FP8 UE8M0 权重和数据类型，TP8/EP8、top-8、FULL_DECODE_ONLY、trace 2、shared 优先，136 个计算 SM 和 12 个通信 SM，ECO plan 从通信分区分配。保持原配置的 2,048 prefill chunk 和 2,464 最大序列长度。权重开启同一节点的 mmap、EP 过滤和重新加载前的预读。

## 显存处理

上次 ECO12 在装权重后还剩 187.49 GiB，却要一次申请 192 GiB KV；ECO8 在 FlashInfer 预热时需要 766 MiB，只剩约 395 MiB。本轮每臂统一使用 184 GiB/卡 KV，精度沿用原设置。原生 prefill 使用的两个 routed 权重及其 block scale 都纳入 vLLM 的 64 GiB/卡 UVA 预算，正式 decode 使用原 GPU GC 权重。实现另在准备 KV 前释放打包留下的空闲缓存，在放置时及时释放传输暂存，并在计时外分块验证路由。

每个 rank 在全部请求完成 prefill 后，按该请求当时实际长度加 2,000 步，逐请求逐组向上取整，核对已建 KV 池的实际块数。回传 `memory.json` 内的可用块、所需块、block size、最长起始长度、读回的 KV 预算、剩余显存及实际 UVA scale 字节。观察到 KV 容量不足、空卡自身 OOM 或路由计数缺失时，保留最早的错误和现场，按实际退出码回执。维持每卡 128 流、75 层、两个窗口及各臂槽数。

## 沿用 GPU 上的 KV

后续 SM100 GLM 性能实验统一采用进程内 KV。每臂仅启动一次模型：prefill 填好本臂的缓存后直接开始统计，完成 1,000 步并安装专家放置后，继续使用同一批请求、同一份 GPU KV 测量后 1,000 步。两个边界都跳过 KV 文件写入、恢复、读回和内容哈希。184 GiB/卡是推理容量预算。回执分别记录各臂与各阶段实际采用的 KV 方式。

## 在执行节点运行

**已有正在跑的作业，立即在原 job 上更新。** 在该节点另开 bash，进入原启动器打印的 job 根目录，执行 `export GLM_B128_ACTION=update`，再执行下方整段命令。保留原启动器、已完成臂、正在运行的进程和已有文件。已经加载旧模块的 worker 会按旧流程完成该臂；本次更新后新启动的 worker 自动使用进程内 KV。若整轮已出回执，直接提交原结果。

首次启动时，执行 `export GLM_B128_ACTION=new`，再从持久 bash 会话运行下方命令，并保留打印的 job 路径。在 `e01-cn-il24rbk1805` 取得八卡预约，保留分配的 `CUDA_VISIBLE_DEVICES` 或 `SM100_GPU_UUIDS`。机器共用，每臂只使用这八卡，取得协作锁后连续两次核对设备进程、句柄、显存及利用率，有其他租户时等待。沿用先前的 vLLM 0.31.0、torch 2.13.0+cu130、DSL、本地 JIT 工具链和权重预读。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
case ${GLM_B128_ACTION:?请先按上文选择 update 或 new} in
  update)
    job=$(pwd -P)
    test "$(cat "$job/results/streams-per-rank")" = 128
    case $(cat "$job/results/revision") in
      af85ed9bc6d7864cc2516510d6688e2da25ea194|c972691ddac0513fdf55ba09ab5f1ad459e09d85|33b50d9d1184744c01e745adf75bbea4d847354f) ;;
      *) echo "请进入本次 184 GiB 四臂作业的 job 根目录"; exit 2 ;;
    esac
    if [[ -s "$job/receipt/$(basename "$job")/receipt.json" ]]; then
      echo "已有本轮回执，可直接查看"; exit 0
    fi ;;
  new)
    work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
    mkdir -p "$work"
    job=$(mktemp -d "$work/formal.b128kv-XXXXXXXX") ;;
  *) exit 2 ;;
esac
echo "job=$job"
stage=$(mktemp -d "$job/kv-executor-XXXXXXXX")
cd "$stage"
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
token=${GH_TOKEN:-${GITHUB_TOKEN:-}}
if [[ -z $token ]] && command -v gh >/dev/null; then token=$(gh auth token --hostname github.com 2>/dev/null) || token=; fi
if [[ -z $token ]]; then
  token=$(printf 'protocol=https\nhost=github.com\n\n' | GIT_TERMINAL_PROMPT=0 git credential fill 2>/dev/null | sed -n 's/^password=//p') || token=
fi
test -n "$token" || { echo '需要节点授权的 GitHub 下载与回执身份'; exit 2; }
export GH_TOKEN=$token
blob=f3e55ed9953cdea0133e87e1d3eb33ef10c169ef
revision=33b50d9d1184744c01e745adf75bbea4d847354f
printf 'Authorization: Bearer %s\n' "$GH_TOKEN" |
  curl -fsS --retry 3 --connect-timeout 10 --max-time 90 -H @- \
    -H 'Accept: application/vnd.github+json' \
    "https://api.github.com/repos/ehdbdns/gcmoe-sm90/git/blobs/$blob" -o bundle.json
python3 - "$blob" <<'PY'
import base64, hashlib, json, pathlib, sys
data = json.loads(pathlib.Path("bundle.json").read_text())
assert data["encoding"] == "base64" and data["sha"] == sys.argv[1]
payload = base64.b64decode(data["content"])
assert hashlib.sha256(payload).hexdigest() == "5dfa9f25d2a3e3c1dcf738a4ea26cae862867a7290edc0c2279c768e3449fce4"
pathlib.Path("executor.tar.gz").write_bytes(payload)
PY
if [[ $GLM_B128_ACTION == update ]]; then
  files=(scripts/sm100/glm53_matrix.py scripts/sm100/glm53_receipt.py scripts/sm100/glm53_decode_worker.py)
  tar xzf executor.tar.gz "${files[@]}"
  for file in "${files[@]}"; do
    if cmp -s "$file" "$job/repo/$file"; then continue; fi
    old=$(git hash-object --no-filters "$job/repo/$file")
    case "$file:$old" in
      scripts/sm100/glm53_matrix.py:0f0159ce6f412e4f92b013ba5be32b583ddbf25c|scripts/sm100/glm53_matrix.py:ce43c1fa6e4ac3f054750cea95001a07ff4c39df) ;;
      scripts/sm100/glm53_receipt.py:35365d93dd8590c53fdb942ad588580852ac3631) ;;
      scripts/sm100/glm53_decode_worker.py:f9e9e8b61c634b14158f29df2202443bc970917e|scripts/sm100/glm53_decode_worker.py:7089883f665a1f0b74964ad567b27336f6382c29) ;;
      *) echo "现有文件有本地改动，保留现场并回报 $file"; exit 2 ;;
    esac
  done
  for file in "${files[@]}"; do
    if ! cmp -s "$file" "$job/repo/$file"; then mv -f "$file" "$job/repo/$file"; fi
  done
  echo "$revision" > "$job/results/in-process-kv-revision"
  echo "更新完成。原启动器继续运行，下一臂直接使用 GPU 上的 KV。"
else
  mkdir "$job/repo"
  tar xzf executor.tar.gz -C "$job/repo"
  echo "$revision" > "$job/repo/SOURCE_REVISION"
  cd "$job"
  bash repo/scripts/sm100/glm53_execute.sh "$job" --compact-b128
fi
)
~~~

## 验收和交付

- `main.csv` 的 `stats_kv_mode`、`measure_kv_mode` 分别标注两个阶段。新版为 `in_process`，对应各 rank 的 `result.json` 中 `boundary.kv_mode`。旧臂用 `restored_readback` 或 `restored_stream`。回执列实际模式、原作业 SHA 及原地更新代码 SHA `33b50d9`。已完成臂直接并入主表。
- 检查相同请求/反馈和实际投喂路由、各 rank 的请求分片、满批步数、1,000 次正式 CUDA Graph 回放、路由行守恒、配额和设备时钟。保留逐臂 greedy top‑1 与原始 gate 的差异计数，`full_native_match` 表示这些观测值是否一致。此项有偏差也照实交付耗时、百分比和全部主表指标。每臂仍检查 184 GiB/卡预算和实际容量。
- 报告完整 MoE µs/层、相对本轮 vanilla/RR 的带符号变化、token IR、总及峰值 M 块、活跃槽、M 块 IR，ECO 另报 routed MAE、前二命中率、预测 rank 距实测最慢的时间差、报价/成交/零成交调用。保留测量步 2、层 8/20/32 的阶段和 absolute Perfetto 以及各 rank 的 token/M 块。
- 完成后启动器会把主表、setup/result、memory 记录、价格报告及三层 trace 打包到 `docs/sm100_megamoe/glm53_formal_results/formal.b128kv-…/` 并推送。在 `docs/sm100_megamoe/REPLY_SM100_GLM53_B128_FOUR_KV.md` 留下结果目录与提交、四臂状态、显存及容量余量、八卡退还情况。若仅上传失败，使用同一 job 的 `python3 repo/scripts/sm100/glm53_publish.py "$job/receipt/$(basename "$job")"` 补传。
- 执行者只可修保持语义的编译问题，保留首错、修补 diff、实际 SHA 与再验证结果。发生外部抢占时等共享卡空闲，任务自有进程及临时文件按站点规则清理，保留回执与本轮的私有可核验数据。
