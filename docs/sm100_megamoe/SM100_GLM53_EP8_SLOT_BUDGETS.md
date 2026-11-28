# SM100 · GLM-5.3 EP8 · 每卡 32、64、128 流，RR1 与 ECO8/12

在原八卡节点执行 **11 个新实验**，最终主表 12 行。每个源 rank 持有互不重叠的请求，每步每个请求贡献一个 decode token。8 卡全局每步分别生成 256、512、1024 个 token。沿用 GLM-5.3 FP4 MoE / FP8 UE8M0、TP8/EP8、top-8 和完整模型。此书接替原来只跑每卡 32 流、使用 66/74 的四臂指令。已经启动的旧作业保留现场，完成当前臂后交回并释放本任务预约。

| 每卡流数 | 全局流数 | 每层全局路由行 | 上游 routed M | ECO slack | 原生 GC | EPLB + RR | EPLB + ECO | EPLB + ECO |
|---:|---:|---:|---:|---:|---|---|---|---|
| 32 | 256 | 2,048 | 16 | 354 | 复用已完成原生 | 新跑，每卡 +1 槽 | 新跑，每卡 +8 槽 | 新跑，每卡 +12 槽 |
| 64 | 512 | 4,096 | 32 | 370 | 新跑 | 新跑，每卡 +1 槽 | 新跑，每卡 +8 槽 | 新跑，每卡 +12 槽 |
| 128 | 1,024 | 8,192 | 64 | 402 | 新跑 | 新跑，每卡 +1 槽 | 新跑，每卡 +8 槽 | 新跑，每卡 +12 槽 |

**32 档原生**取自 `formal.aR8JB7wm/vanilla`，测量代码为 `79514e6`，已发布的完整 MoE 为 144.36075648 µs/层。启动器在 CPU 上核对已发布文件摘要、原始反馈和两套 KV 清单，在独立作业目录链接输入、路由带和两阶段 KV。先前的 RR4、ECO4 使用不同预算。32 档 GPU 执行顺序只有 rr → eco8 → eco12。64 和 128 档各由本档原生发布输入、反馈、逐步逐层路由和 KV，随后运行三条消费者。每档用自己的原生作分母，32 档须在表中标记原生跨次采集。[原生测量与回执](https://github.com/ehdbdns/gcmoe-sm90/tree/b3a4a7d/docs/sm100_megamoe/glm53_formal_results/formal.aR8JB7wm)

## 固定设置与测量范围

- 所有正式臂先统计 1000 个满批步，完成放置后再测 1000 个满批步，每步覆盖第 3–77 层的 75 个 MoE。原生每卡 32 个基础专家槽。三个策略按同档原生统计分别做逐层 DeepInfer 放置，每卡物理槽依次为 33、40、44。ECO 两臂的唯一指定差异为冗余预算及由此得出的放置。
- 两条 ECO 的 rank 代价均为 **T + 249 × M块数 + 89 × 非空物理槽数**。T 为实收路由行数，M 块按各槽分别向上取整；slack = routed M + 249 + 89。沿用一轮暖拍卖、最多六轮冷拍卖、关闭双跳。上游为本档实际行数选 M，运行中逐 rank 读回 M、价格及角色。M32、M64 下的耗时与预测准确度以本轮数据判定。
- 使用 FULL_DECODE_ONLY CUDA Graph、trace 2、shared 优先提交。计算分区 136 个 SM，通信分区 12 个 SM，ECO 从通信分区取一个给 plan。开启 EP 权重过滤、节点本地 safetensors mmap 和 readahead。每档四臂使用同一 KV 格式和容量，每卡分别为 48、96、192 GiB。128 档四臂统一启用 vLLM UVA，最多每卡 64 GiB，仅存放 stock prefill 的两组 routed 权重；正式 decode 仍使用 GPU 上的 GC 专家权重。每 rank 的 setup 记录实际 UVA 字节数。节点需有足够的可锁页主存及私有结果盘空间，按稀疏文件保留两处 KV。
- 每档检查请求归属、逐步路由 ID/weight、反馈、模型原生 greedy top-1、KV 边界、1000 次完整 replay、逐层逻辑行守恒和 ECO 实收配额。按每次层调用先取跨 rank 最大的 graph 起点至 combine 结束时间，再平均。routed 的实测边界从第一个 compute CTA 开始 routed 到最后一个结束，包含末尾 push。

## 在执行节点启动

使用已授权的 `e01-cn-il24rbk1805` 和上次原生的八个 GPU UUID，保留站点给的设备掩码。先取得该节点和八卡预约。启动器在每臂前取得协作锁，连续两次检查进程、利用率、显存和设备句柄。任一卡被他人使用就等待，全程最多使用这八卡。执行者只可修复保持语义的编译问题，并提交首错、修补 diff、前后 SHA 和验证。实测版本、预算或公平性条件发生偏离的档次须记录为失败。

首次在持久 bash 会话执行以下整段。原生私有归档若已迁移，设置 `GLM_NATIVE32` 指向含 `vanilla/result.json`、原始参考带和 KV 的 results 目录。只有 GitHub 上的主表时，32 档不能据此补做一致性检查，保存失败回执并继续两个大档；不自动重跑 32 档原生。将命令打印的 grid 路径保留下来。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
export GLM_WORK_ROOT=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
token=${GH_TOKEN:-${GITHUB_TOKEN:-}}
if [[ -z $token ]] && command -v gh >/dev/null; then token=$(gh auth token --hostname github.com 2>/dev/null) || token=; fi
if [[ -z $token ]]; then
  token=$(printf 'protocol=https\nhost=github.com\n\n' | GIT_TERMINAL_PROMPT=0 git credential fill 2>/dev/null | sed -n 's/^password=//p') || token=
fi
test -n "$token" || { echo '需要本站授权的 GitHub 下载与回执身份'; exit 2; }
export GH_TOKEN=$token
mkdir -p "$GLM_WORK_ROOT"
grid=${GLM_GRID_DIR:-$(mktemp -d "$GLM_WORK_ROOT/glm-grid-XXXXXXXX")}
cd "$grid"
echo "本轮目录 $PWD"
revision=cd8e3aba10137b437ebcb8278d9cccdab520af83
if [[ ! -s repo/SOURCE_REVISION ]]; then
  mkdir -p repo
  blob=7bca043e101f84880d19887ca5b2bc6acdcbf209
  printf 'Authorization: Bearer %s\n' "$GH_TOKEN" |
    curl -fsS --connect-timeout 10 --max-time 90 --retry 3 -H @- \
      -H 'Accept: application/vnd.github+json' \
      "https://api.github.com/repos/ehdbdns/gcmoe-sm90/git/blobs/$blob" -o bundle.json
  python3 - "$blob" <<'PY'
import base64, hashlib, json, pathlib, sys
obj = json.loads(pathlib.Path("bundle.json").read_text())
if obj["encoding"] != "base64" or obj["sha"] != sys.argv[1]:
    raise SystemExit("GitHub blob mismatch")
payload = base64.b64decode(obj["content"])
if hashlib.sha256(payload).hexdigest() != "3657583ab3730524c984499b000193f2aec65e772cd148f34ae1c8a934239439":
    raise SystemExit("executor archive SHA256 mismatch")
pathlib.Path("executor.tar.gz").write_bytes(payload)
PY
  tar xzf executor.tar.gz -C repo
  echo "$revision" > repo/SOURCE_REVISION
fi
test "$(cat repo/SOURCE_REVISION)" = "$revision"
bash repo/scripts/sm100/glm53_grid.sh "$PWD" "${GLM_NATIVE32:-/data0/home/admin/workspace/glm53-work/formal.aR8JB7wm/results}"
)
~~~

## 回执和清理

1. 三个 BS 各自发布一个 `formal.b<每卡流数>-<编号>` 回执，保存 `main.csv`、每臂 setup/result、三个放置文件、拍卖与耗时预测记录、第 2 个测量步 L8/L20/L32 的阶段 Perfetto、absolute Perfetto 和各 rank 的 token、M 块。三个档均成功时最后一个回执还带 12 行的 `grid-main.csv`。32 档回执的 `resume.json` 注明复用来源，`resume-attempts.txt` 只有三条新测臂。
2. 主表记录完整 MoE µs/层、相对本档原生和 RR 的带符号变化、token IR、总/峰值 M 块、活跃槽和 M 块 IR。两条 ECO 各记录 routed MAE、预测最慢 rank 命中实测前两名的比例、和真正最慢 rank 的平均时间差、报价、成交与零成交调用。预测并列时平分权重。ECO12 另列相对 ECO8 的变化。公布结论前核实四行 `full_native_match=True`。
3. 在同一个 grid 续传时，将 `GLM_GRID_DIR` 设为首次打印的目录，再执行原命令。已发布的档次直接跳过，已有回执而发布失败的只重试上传。进程中断且只留下部分结果时保留现场，记录已完成臂和首错；空闲卡 OOM 时报告 BS、臂、rank、失败阶段、可用显存及 KV 配置。保持固定 BS、1000+1000 和槽位预算，继续可独立运行的档次。
4. 每臂结束释放本任务 GPU 锁，整组结束归还站点预约，确认本任务进程退出。保留原生参考、两窗口原始数据和三份回执，只清理本轮可再生成的缓存和下载件。
