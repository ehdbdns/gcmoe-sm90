# SM90 执行任务 · 八卡 H20 · 每卡 BS32 至 BS1024 · 五臂 · 逐 BS 回执

在共享的八卡 H20 节点上运行 DeepSeek-V4.1-Flash 的 30 个完整模型实验。以每个 rank 初始持有的独立流数定义 BS。每做完一个 BS 的五臂，立刻将该 BS 的表和回执推到 GitHub，再继续下一档。GPU 测量代码沿用 `180c1be887f8f395e358141eb42969e0c4e3e8ea`。

## 实验矩阵

| BS / rank | 全局独立流 | routed M | routed CTA | 依次执行的臂 |
|---:|---:|---:|---:|---|
| 32 | 256 | 16 | 144 | 原生、EPLB1、EPLB8、ECO8、ECO12 |
| 64 | 512 | 16 | 144 | 同上 |
| 128 | 1024 | 32 | 144 | 同上 |
| 256 | 2048 | 64 | 72 | 同上 |
| 512 | 4096 | 64 | 72 | 同上 |
| 1024 | 8192 | 64 | 72 | 同上 |

五臂的运行名依次为 `vanilla`、`rr`、`rr8`、`eco8`、`eco12`。原生 GC 使用原始放置。EPLB1 和 EPLB8 均按各自前 1,000 步的统计做逐层 EPLB 放置，使用 RR 路由，关闭 ECO 和两笔峰值修正。每卡分别配 1 和 8 个额外专家槽。EPLB8 与 ECO8 均为每卡 48 个基础槽加 8 个额外槽，EP8 合计 448 个物理槽。ECO12 为每卡 12 个额外槽。模型有 384 个逻辑专家，top‑6。五臂均启用 split shared、TMA pull、逐 M 块发布、满批 CUDA Graph。ECO plan 使用通信侧的 1 个 SM，保留 72 个计算 SM。

两条 ECO 臂都使用线性代价 `T + 26M + A`。T 是本 rank 的 routed token 数，M 是各槽 M 块数之和，A 是活跃槽数。用整块拍卖，slack 为 `27 + block_m`。第一笔峰值修正选择能降低八卡最高价格的合法搬移。成交后重算峰值，第二笔须使峰值再下降至少 7 才成交。代码保留尾部 L1 优先领号，继续逐个领取同一 M 块上的各个 N tile。

ECO 图中优先提交 shared L1、dispatch 的 count/source-index exchange、ECO plan。三者为并列根节点。exchange 可先写索引；pull 启动前只需确认 plan CTA 已驻留，需要配额的工作仍依赖配额发布。硬件实际开始时间和三者重叠用设备时钟记录。

## 接续已开跑的四臂任务

继续使用原任务的 job 目录和测量 SHA。已推四臂回执的 BS 只补 EPLB8，然后更新为五臂回执。若旧执行器正跑，可以立即在另一个 tmux 会话启动下方命令，两者共用八卡空闲锁。新执行器等旧执行器发布当前 BS 的回执后补该档，发布用独立 worktree。旧执行器退出后，新执行器接手后续未完成的 BS。已完成的测量和 OOM 记录按臂复用。

## 在共享节点执行

在可持续运行的 tmux 会话运行以下整段命令。使用站点分配的八张 H20，保留调度器的设备掩码。启动器在每臂前取得 H20 协作锁，间隔 5 秒确认两次全部八卡空闲；有占用就等待。节点原有 env3、模型目录和本机权重页缓存沿用。若示例 checkout 已清理，把 `checkout` 指向本机任一该仓库的 Git checkout；若上一轮使用了自定义 job 路径，应把下方 job 指向该目录。若模型或数据移位，可在运行命令前导出 `SM90_LOCAL_MODEL` 或 `SM90_LIVE_DATASET`，后者为两个 JSONL 的逗号分隔路径。发布 worktree 应保持干净，并能 push 到 origin/main。

~~~bash
set -eo pipefail
rev=180c1be887f8f395e358141eb42969e0c4e3e8ea
control=1a5ec82136f007e98a66a161acf3352dfcdee444
job="/mnt/fuse/sm90-shared-dispatch-24-${rev:0:8}"
checkout=/mnt/fuse/sm90-live15-t9vRu0Y/code
mkdir -p "$job"
git -C "$checkout" fetch origin main
if [[ ! -e "$job/code/.git" ]]; then
  git -C "$checkout" worktree add --detach "$job/code" "$rev"
fi
if [[ ! -e "$job/driver30/.git" ]]; then
  git -C "$checkout" worktree add --detach "$job/driver30" "$control"
fi
if [[ ! -e "$job/publish30/.git" ]]; then
  git -C "$checkout" worktree add --detach "$job/publish30" origin/main
fi
cd "$job/code"
test "$(git rev-parse HEAD)" = "$rev"
test "$(git -C "$job/driver30" rev-parse HEAD)" = "$control"
OPENBLAS_NUM_THREADS=1 bash "$job/driver30/scripts/sm90/run_live30_receipts.sh" "$job" "$job/publish30" 2>&1 | tee -a "$job/series30.log"
~~~

**执行速度优先。** 每个臂独立生成，用自己的原生 KV，一次装载模型，只为当前满批尺寸捕获图。沿用权重预读。每臂跑 1,000 个满批 decode 步做统计，EPLB/ECO 随后安装该臂的逐层放置，再测 1,000 个满批步、每步 40 层。禁用跨臂输出、路由、top‑1、KV 快照、读回比对和历史复现。无需先跑 smoke、公平性基线或额外 profiler 臂。启动器会排除 prefill 和不满批步，较大 BS 必要时用同样的流数刷新 KV，并在 run.json 记录上下文变化。

**显存不足只结束当前臂。** 按原 BS 和槽数试每个臂。OOM 留下首个错误和末段日志；例如 BS512 的 ECO12 OOM 后，继续 BS1024 的全部五臂。其他失败也记录后继续。保留成功的 `run.json`、逐 rank NPZ 和未完成臂的日志。诊断失败单列，已完成正式测量的臂直接离线汇总。断线后重跑同一命令、使用同一 job，已完成或标记 OOM 的臂会跳过。仅可修复保持语义的编译错误，如需此类修复，在回执附上首错、补丁和对应实测版本；调度参数和算法由任务发起方维护。清理限于本作业自己的 GPU 进程，保留原始数据和机器共享缓存。

## 每个 BS 的交付

启动器按 BS 分别提交 `docs/trace_handover_20261119/REPLY_SM90_SHARED_DISPATCH_BS<BS>.md`。对应目录 `docs/trace_executor_20261119/sm90_shared_dispatch_live24_results/bs<BS>/` 包含主表 CSV、五臂状态、代码版本、八卡型号、成功臂的 run.json 和 row.json，以及当档诊断结果或错误依据。单次推送失败时，脚本保留回执、继续实验，最后重试发布。独立发布 worktree 跟随 main，计算 worktree 始终固定到上面的 SHA。

- 完整 MoE 按每次调用八个 rank 中的最大耗时取均值，单位 µs/层。CSV 分别以原生、EPLB1 和 EPLB8 为参照。回执并排显示相对 EPLB1 和 EPLB8 的耗时变化。百分比为 `100 × (本臂 / 参照臂 − 1)`，负值代表更快。另报每步 MoE 及整步、token IR、总 M 块和峰值 M 块、M 块 IR、活跃槽、graph 至首个 routed CTA、首至末 CTA、末 CTA 至 combine、routed 峰值相对均值。ECO 加报 routed MAE、预测最慢 rank 命中实际前二的比例、与实际最慢的时间差、拍卖提议和成交以及两笔修正次数。参照臂 OOM 时相应百分比留空。
- 每个正式完成的臂，在测量窗口外用同一已加载模型多做一次完整 decode，采样编号为 8 的层和全部八个 rank。每臂的 sample.json 按 rank 记录 shared、exchange、plan 的设备端相对起止，dispatch 相对 shared 和 plan 相对 exchange 的启动差，及三者重叠 µs。两个启动差为正表示符合优先顺序。三段 kernel 的驻留重叠还包含 kernel 内部等待。
- 以最后一个本地 pull 完成为界，检查每个 routed CTA 相邻真实计算 tile 之间的内部空挡；同时合并所有 CTA 的计算区间，单独报告全体都没有 tile 在算的最长内部间隔。回执表给出出现单 CTA 空挡 ≥10 µs 的 rank 数，以及八个 rank 中全 CTA 同时空闲的最大值。逐 rank 文件另给受影响 CTA 数、最长单 CTA 空挡、token 和 M 块数。缺失 tile、epoch 错位或采样失败记为 INCOMPLETE。采样结论仅适用于该层该步。
