# SM100 执行任务 · GLM-5.3 EP8 · 每卡 128 流 · ECO8 分两批发送 source index

只新跑一臂 `eco8`。同一节点上已完成的 `formal.b128kv-qA0BJQCg/eco8` 是改前对照，历史 RR1 只用于给出相对位置。旧 ECO8 完整 MoE 为 161.298 µs/层，RR1 为 161.132 µs/层。两臂在各层最慢 rank 上，从首个角色进入到首次 routed MMA 分别为 25.164 和 20.634 µs。本轮要分辨这 4.530 µs 中有多少能通过更早发出单副本索引收回，以及副本补发是否推迟最后一次 pull 或 combine。

## 唯一改动与实验配置

1. Dispatch 在统计路由时先把单活跃副本专家的 source index 写给其唯一槽。对有多个活跃副本的专家，暂存源 rank 内的序号。原有计数交换和单副本 pull 可以继续进行。
2. Plan 发布配额后，同一 plan CTA 按原有各源轮转顺序和配额区间，确定每个路由项的归属，只向选中的副本槽补发索引。接收端在取副本索引前等待该来源当前轮的就绪标记。两批发送的内容均为 source index，激活向量继续通过原 TMA pull 取回。
3. 沿用同一八卡的同一 rank 顺序，GLM-5.3 FP4 MoE / FP8 UE8M0，TP8/EP8，每卡 128 个独立流，全局 1,024 流，top‑8。每卡额外 8 槽、共 40 物理槽，M64。线性价格 `T + 249M + 89A`、slack 402、六轮冷拍卖和一轮暖拍卖。shared 优先，136 个计算 SM，通信侧分给 dispatch 11 个、plan 1 个；三个角色可重叠。
4. 正式窗口为 1,000 步统计 + 1,000 步测量，每步 75 个 MoE 层。使用历史放置、同一批请求、相同反馈 token 和各 rank 的 gate ID/权重。沿用 FULL_DECODE_ONLY、184 GiB/卡 KV、64 GiB/卡原生 prefill 权重 UVA、权重 mmap/EP 过滤和预读。两个窗口沿用本进程的 GPU KV。trace 级别 2，第 2 个测量步采第 8、20、32 层。

## 在共享节点执行

请在 `e01-cn-il24rbk1805` 的持久 bash 会话中执行整段命令。先取得预留的八卡分配，保留调度器设置的 `CUDA_VISIBLE_DEVICES` 或管理员给出的 `SM100_GPU_UUIDS`。启动器会核对卡的 UUID 与历史顺序，取得协作锁后间隔五秒检查两次进程、设备句柄、利用率和显存。八卡中任一卡忙就继续等。每个作业使用独立目录。历史结果原样保留。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
test -n "${CUDA_VISIBLE_DEVICES:-${SM100_GPU_UUIDS:-}}" || { echo '请在已分配的八卡会话中运行'; exit 2; }
previous=${GLM_PREVIOUS_B128_RESULTS:-/data0/home/admin/workspace/glm53-work/formal.b128kv-qA0BJQCg/results}
previous=$(realpath -e "$previous")
test -s "$previous/eco8/result.json"
test -s "$previous/measure-reference-7.pt"
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
mkdir -p "$work"
job=$(mktemp -d "$work/formal.split-XXXXXXXX")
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
blob=7bc57ff64295915f507e065bd31f224ce8a33bdd
revision=678d587895dca3881e45c510acd1c1d8f0bf8aac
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
assert hashlib.sha256(payload).hexdigest() == "fc5921a6cbedb7042ff8c9c50ff2a6e41e033c6411ec26b46434c9dc5283d59e"
pathlib.Path("executor.tar.gz").write_bytes(payload)
PY
tar xzf executor.tar.gz -C "$job/repo"
echo "$revision" > "$job/repo/SOURCE_REVISION"
bash "$job/repo/scripts/sm100/glm53_execute.sh" "$job" --split-index "$previous"
)
~~~

启动器在申请用于测量的 GPU 前校验历史原始数据及 placement。历史数据若已迁移，`GLM_PREVIOUS_B128_RESULTS` 可指向同一作业的归档；缺失则记录缺项。执行者仅可修复不改变实现语义的编译问题，回执附首个错误、最小 diff、实际编译版本与复验结果。遇到配置、输入、运行时或精度异常，保留原始数据并报告。遇到外部占用按启动器的空闲规则等待。

## 比较与回执

- 交付 `main.csv` 的一条新 ECO8 记录、`reference-main.csv`、`split-comparison.json` 和 `eco8/result.json`。回执列改前 ECO8、改后 ECO8、历史 RR1，完整 MoE 按每步每层八 rank 中最大跨度取 1,000 × 75 次均值。变化量用“改后减改前”，百分比用 `100 × (改后/改前 − 1)`。附每 50 步一组的 20 组完整 MoE 耗时。
- 对每次调用的同一个完整 MoE 最慢 rank，列 dispatch 进入到首个 pull（Perfetto 的 count exchange 口径）、graph 起点到首个 routed MMA、首至末 routed、末 routed 到 combine 结束。单独列完整 MoE 变化。采样层再按 rank 对照首个 M 块 ready、首个 routed MMA、最后一次 pull，以及新臂单副本阶段结束和副本补发起止时间。这样能区分首块提前和耗时转移到副本阶段。
- 每层交付 `eco8/perfetto/step0002-layer{08,20,32}.perfetto.json`、同名 `.absolute.perfetto.json` 和 `.ranks.json`，附 GitHub 地址。阶段图保留 count exchange、pull token、wait token、shared、routed GEMM、plan 和 combine，另外显示两批索引各自的时间。absolute 保留逐 CTA/warp 的 pull、M 块 ready、routed L1/L2 和 L2 push；各 rank 表列 token、M 块、活跃槽和拍卖指标。
- `sampled_source_indices_verified` 应为三层各 8,192 条，逐条核对 GPU 实际读取的源 rank、token/top‑k 序号及目的槽对应的逻辑专家。`workload_differences` 列改前后计数、输出或拍卖的差异；同时报 `reference_native_match`。发现差异时逐项列出，保留实测时间，并标明归因限制。
- 脚本在 GPU 阶段结束就释放锁，随后离线汇总，自动发布到 `docs/sm100_megamoe/glm53_formal_results/formal.split-…/`。发布失败可在具备同一 GitHub 身份的会话运行 `python3 "$job/repo/scripts/sm100/glm53_publish.py" "$job/receipt/$(basename "$job")"` 补传。若失败仅在报表，先保留 NPZ、Kineto、路由 bank 和日志，用同一批数据离线排查。
- 在 `docs/sm100_megamoe/REPLY_SM100_GLM53_B128_ECO8_SPLIT_INDEX.md` 提交状态、实际 SHA、前后表、三层地址和八卡释放情况。运行结束清理本作业残留进程与临时编译文件，保留历史和本次私有可核验归档。
