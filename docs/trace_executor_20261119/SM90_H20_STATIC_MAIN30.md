# SM90 执行任务 · H20 EP8 · 静态副本表 ECO · 六档五臂主表

本任务交给共享八卡 H20 节点的执行者。用 DeepSeek-V4.1-Flash 和固定测量提交 `7837c43c396060dd5003a839535fb35d5dc70f18` 实跑全部 30 臂。按 BS 从小到大，每完成五臂就发布该档回执。主要比较完整 MoE 的 µs/层。

## 实验矩阵

BS 为每个 rank 的独立流数。满批 decode 每个流生成一个 token，八个 rank 的源 token 来自不同的流。

| 每卡 BS | 全局流数 | routed M | routed 计算 CTA | 每档顺序 |
|---:|---:|---:|---:|---|
| 32 | 256 | 16 | 144 | 原生 GC、EPLB1、EPLB8、ECO8、ECO12 |
| 64 | 512 | 16 | 144 | 同上 |
| 128 | 1024 | 32 | 144 | 同上 |
| 256 | 2048 | 64 | 72 | 同上 |
| 512 | 4096 | 64 | 72 | 同上 |
| 1024 | 8192 | 64 | 72 | 同上 |

- `vanilla` 使用原始放置和 48 个基础槽/rank。`rr`、`rr8` 使用逐层 DeepInfer EPLB 和 RR，各加 1、8 个槽/rank。`eco8`、`eco12` 使用逐层 EPLB 放置和 ECO，各加 8、12 个槽/rank。后两者分别有 56、60 个总槽/rank。
- 使用 split shared、TMA pull、逐 M 块发布、满批 CUDA Graph。ECO 使用静态副本表、原版 combine、整 M 块拍卖和最多两笔峰值修正。代价为 `T + 26M + A`，slack 为 `27 + block_m`，第二笔要求峰值至少再降低 7。ECO plan 从 dispatch 分区取 1 个 SM。shared L1、dispatch exchange、plan 按此顺序提交并允许重叠。
- 每臂独立生成，使用该臂的原生 KV。先统计 1000 个满批 decode 步，EPLB/ECO 安装本臂的逐层放置，再测 1000 个满批步，每步 40 层。每个 BS 的五臂均取本轮新数据。关闭跨臂路由回放、输出/top-1 对齐、KV 快照及读回。保留满批、槽数、设备时钟和样本完整性检查。
- 只采集主表。关闭 torch profiler、Perfetto、absolute/tile trace、pull 和 plan 时间线、逐阶段 profile、层 8 诊断 replay。保留 graph 起点、首个 routed CTA 开工、末个 routed CTA 完工及 combine 结束四个设备时间戳，以及负载和 ECO 预测/拍卖/修正计数。

## 启动与接续

在本机已有项目 checkout 里打开 tmux，执行整段命令。可用现有 `/mnt/fuse/sm90-live15-t9vRu0Y/code`，也可用这个仓库的其他 checkout。使用本机 env3、CUDA、数据集和权重页缓存。若权重或数据集已经迁移，先设置 `SM90_LOCAL_MODEL` 和 `SM90_LIVE_DATASET`（两个 JSONL 路径以逗号分隔）。保留站点分配的 GPU 掩码。

~~~bash
set -eo pipefail
checkout=$(git rev-parse --show-toplevel)
rev=7837c43c396060dd5003a839535fb35d5dc70f18
job="/mnt/fuse/sm90-h20-static-main30-${rev:0:8}"
mkdir -p "$job"
git -C "$checkout" fetch origin main
if [[ ! -e "$job/code/.git" ]]; then
  git -C "$checkout" worktree add --detach "$job/code" "$rev"
fi
if [[ ! -e "$job/publish/.git" ]]; then
  git -C "$checkout" worktree add --detach "$job/publish" origin/main
fi
test "$(git -C "$job/code" rev-parse HEAD)" = "$rev"
cd "$job/code"
OPENBLAS_NUM_THREADS=1 bash scripts/sm90/run_live30_receipts.sh "$job" "$job/publish" --main-table30 2>&1 | tee -a "$job/series.log"
~~~

启动器每臂及每次重试前持有共享节点的八卡协调锁。两次检查间隔 5 秒，八张 H20 均无计算进程、利用率为零且显存处于空闲阈值时才开始；有人使用就等待。每臂单独装载模型，预读权重分片，统计与测量共用进程。每次完成或失败后只清理该次启动的进程组并释放锁。断线用相同 job 重启，成功臂和已发布的 BS 自动跳过。保持本次 job 与历史作业目录分开。

## BS512 和 BS1024 的处理

上次 BS1024 的 EPLB8、ECO8、ECO12 在 vLLM 创建 KV cache 时失败，ECO12 报可用 KV 预算 −7.01 GiB。原生和 EPLB1 在 prefill 未能凑齐 8192 个流。BS512 的三个多副本臂留有 NCCL proxy 段错误，历史尾日志无法单独确定首因。[BS512 失败记录](../trace_executor_20261119/sm90_shared_dispatch_live24_results/bs512/) · [BS1024 失败记录](../trace_executor_20261119/sm90_shared_dispatch_live24_results/bs1024/)

1. 五臂在这两档保留完整 4096/8192 个流，GC 对称工作区按 512/1024 行每卡分配。超过本地容量的未满批 prefill 也按源行切分，最后一个不整齐的分片补有效行，gather 后裁回真实行数。正式满批 decode 沿用连续分片。按 DS 形状计算，BS1024 ECO12 的每卡 GC 工作区约从 **28.8 GiB 降到 3.6 GiB**。该数值是布局大小，实际 KV 容量记录在 run.json。
2. 为尽快让全部流进入 decode，这两档取互不相同的 8-token 真实 prompt 片段。上下文增长遇到 KV 容量上限时，按同样流数刷新 KV，保留已完成的满批测量段。prefill、刷新、失败的不满批段均排除出计时。run.json 记录 KV token 容量、prompt 长度、cohort 和测量段。
3. 启动器默认使用 0.90 显存预算；大 BS 如明确缺 KV blocks 或无法凑齐 prefill，自动以 0.94 重试；CUDA 分配 OOM 则以 0.85 给 KV 外分配留余量重试。NCCL proxy 错误允许单节点禁用 NCCL IB 后再试一次。两种重试各限一次，均保持 BS、槽数及步数。每次尝试保留 resources.env 和 runner.log，成功运行的资源配置也写入 run.json。若同档不同臂使用了不同资源参数，请在回执注明。
4. 尝试耗尽就记录当前臂的首错和末段日志，继续剩余实验。执行者只可修复保持语义的编译错误，记录补丁和实测 SHA。测量定义、kernel 调度和实验预算由发起方维护。

## 回执和主表

结果目录为 `docs/trace_executor_20261119/sm90_h20_static_main30_results/bs<BS>/`，回执为 `docs/trace_handover_20261119/REPLY_SM90_H20_STATIC_MAIN30_BS<BS>.md`。每档提交 main_table.csv、五臂 status.json、测量 SHA 和每个成功臂的 row.json、run.json。原始设备计数和完整日志保留在 H20 节点，便于离线复算。

- **主耗时**按每次调用八卡中最大的 graph 起点至 combine 结束跨度求 40,000 次均值。百分比均为 `100 × (本臂耗时 / 参照耗时 − 1)`，分别列对原生、EPLB1、EPLB8 的结果。失败参照留空。同时记录 MoE ms/步及实测整步 ms。
- **分段和负载**包括同次 graph 最慢 rank 的 pre-routed、routed、post-routed，八卡 routed 峰值、均值及峰值超均值百分比，token IR、总/峰值 M 块、M 块 IR、活跃物理槽和单 rank 峰值活跃槽。
- **ECO 专属列**包括按 routed 耗时比例计算的 MAE、预测最慢 rank 命中实际前二比例、与实测第一名的时间差，以及提议数、成交数、每调用成交数、零成交调用数和两笔峰值修正计数。报告中保留所有失败臂的状态。

## H20 内核采用的上游特性

| 来源与特性 | SM90 上的实现及本轮状态 |
|---|---|
| GC-MoE / SM100 的 token 数据搬运 | 将 token pull 的 TMA 批量读取移植到 Hopper，配合 H20 的 WGMMA 计算。五臂开启 TMA pull。 |
| Natureal 原始 SM100 ECO 单元规划器 | 移植冷启动、跨步 warm start、基于配额的出价/接受，按副本次序发布 quota 和起始偏移。计数按 epoch 双缓冲，plan CTA 内分 warp 并行处理副本信息、计数与广播。两条 ECO 臂启用这一路径。 |
| 上游利用静态副本信息的优化 | H20 在每次逐层放置安装时预建专家、副本槽、活跃映射及多副本专家列表，plan 直接读表。H20 BS64 配对中，plan 峰值均值从 137.905 降至 43.414 µs，完整 MoE 降 0.71%。两条 ECO 臂固定开启。 |
| 上游 self-route、writer-aware combine，以及 dispatch 表布局试验 | H20 已实现接收端构造路由索引、按潜在写入 rank 提前 combine，以及紧凑副本描述与按源合并读计数的试验开关。BS64 完整 MoE 分别变化 +0.129%、+0.045%、+1.003%，本轮全部关闭。使用源端 push index、目的端 pull token 及原版 combine。 |
| DeepInfer EPLB | 在 host 侧按逐层需求统计决定复制和放置，再搬移专家权重。RR 和 ECO 均使用该放置算法，各自承担相应的路由策略。 |
| H20 本地改进 | 分区中取 1 个 dispatch SM 给 plan、H20 的 split shared 与提交顺序、逐 M 块发布和 N tile 领号、尾部 L1 优先、线性价格与两笔峰值修正沿用 H20 实测配置。本轮 ECO 使用拍卖规划器；Hydro 和 oracle 均未启用。 |

[初版 ECO 移植说明](../ECO_SM90_PORT.md) · [静态副本表配对](../trace_handover_20261119/REPLY_SM90_H20_STATIC_REPLICA_PAIR.md) · [self-route 配对](../trace_handover_20261119/REPLY_SM90_H20_SELF_ROUTE_PAIR.md) · [dispatch 表配对](../trace_handover_20261119/REPLY_SM90_H20_DISPATCH_TABLES_PAIR.md) · [combine 配对](../trace_handover_20261119/REPLY_SM90_H20_EAGER_COMBINE.md)
