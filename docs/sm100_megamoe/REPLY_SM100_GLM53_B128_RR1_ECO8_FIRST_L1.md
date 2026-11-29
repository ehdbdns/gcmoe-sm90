# SM100 · GLM-5.3 EP8 · EPLB+RR1 与 EPLB+ECO8 首个 routed L1 两臂回执

**状态：2/2 完成，`exit=0`。本轮 ECO8 比 RR1 慢 0.062 µs/层（+0.036 %），即两臂在误差内持平，改动没有兑现收益。** 但在给结论前必须说明：本轮的 RR1 为 **174.440** µs/层，而历史 RR1 是 161.132 —— 同一节点整机比历史慢约 8.3 %，两臂的 50 步分组数据还出现单调交叉。因此本轮只能给「同一时段内 ECO8 ≈ RR1」这个结论，不能把它与历史绝对水平直接相比。

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_B128_RR1_ECO8_FIRST_L1.md`（`32a170af8c`） |
| 执行器 revision | `474b894daedd65b20610858621fd35cd9029cf85`（bundle `f97e14c1`，sha256 已核） |
| `fairness_audit` | **`skipped`**（两臂一致，按任务书跳过历史归档哈希、请求归属、原生 top-1、路由与 gate 回读） |
| `scheduled_arms` / `complete_arms` | 两臂 / 两臂 |
| 两臂退出状态 | RR1 `exit=0`（20:56:20），ECO8 `exit=0`（21:08:20） |
| 结果目录 | `docs/sm100_megamoe/glm53_formal_results/formal.firstl1pair-Z95G7F3g/`（提交 `d99516646a`） |
| 自动回执路径 | `formal.firstl1pair-Z95G7F3g/receipt/formal.firstl1pair-Z95G7F3g/receipt.json` |
| 本次作业目录 | `/data0/home/admin/workspace/glm53-work/formal.firstl1pair-Z95G7F3g` |
| 八卡 | **已释放**，21:08:20 两臂结束后解锁；`nvidia-smi` compute-apps 为空、显存 5–12 MiB、利用率 0 %，`gpu-admission.csv` 末行 `busy=0` |

## 两臂主结果

| 臂 | 额外槽 | 物理槽 | MoE µs/层 | vs RR1 | token IR | 总 M | 峰值 M | 活跃槽 | 峰值活跃槽 | M 块 IR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EPLB+RR1 | 1 | 33 | **174.440** | 0.00 % | 1.0778 | 298.437 | 39.149 | 262.095 | 32.9997 | 1.0492 |
| EPLB+ECO8 | 8 | 40 | **174.503** | **+0.036 %** | 1.1184 | 294.708 | 37.570 | 261.447 | 34.4095 | 1.0198 |

ECO 减 RR：**+0.062 µs/层**。按任务书口径（各 rank 取最早角色入口到 combine 完成跨度 → 取八卡最大 → 对 75,000 次调用求均值）计算，两臂差 0.036 %，远小于这台机器本轮观测到的组间漂移（见下）。

ECO 拍卖：报价 323,472 / 成交 185,842 / 零成交 874 次调用（成交率 57.452 %），`routed_mae_pp=0.1621`，价格 `T+249M+89A`、`wb=249`、`wa=89`、`slack=402`。容量两臂同为可用 33,326 / 所需 32,769（余 557 块）；prefill 后最小剩余显存 RR 21.51 GiB、ECO8 10.49 GiB。

## 慢 rank 分解

| 指标 | RR1 | ECO8 | ECO8−RR1 |
|---|---:|---:|---:|
| 完整 MoE | 174.440 | 174.503 | +0.062 |
| dispatch→首 pull | 13.593 | 16.249 | +2.656 |
| MoE 起点→首次 routed MMA | 20.254 | 23.087 | +2.834 |
| 首至末 routed | 135.229 | 134.832 | −0.398 |
| 末 routed→combine | 18.958 | 16.584 | −2.374 |
| 八卡 routed 最大跨度（`peak_routed_us`） | 143.151 | 139.892 | −3.259 |
| compute − dispatch | 0.362 | 0.019 | −0.343 |
| 首块 shared MMA − 首角色 | 4.162 | 4.483 | +0.321 |
| dispatch 早于 plan 占比 | — | 48.061 % | — |
| shared L1 与 dispatch/plan 重叠 | — | 13.549 | — |

ECO8 的结构是「首段让出、尾段收回」：首个 routed MMA 晚 2.83 µs、dispatch→首 pull 晚 2.66 µs，但首至末 routed 少 0.40 µs、末 routed 到 combine 少 2.37 µs，`peak_routed_us` 还低 3.26 µs。两头基本抵消，净差 0.06 µs。

## 20 组 × 50 步（µs/层）——本轮数据存在单调交叉

| 组 | RR1 | ECO8 | 差 | 组 | RR1 | ECO8 | 差 |
|---|---:|---:|---:|---|---:|---:|---:|
| 1 | 171.40 | 173.04 | +1.64 | 11 | 174.77 | 174.64 | −0.13 |
| 2 | 171.76 | 173.19 | +1.43 | 12 | 174.96 | 174.73 | −0.23 |
| 3 | 172.23 | 173.36 | +1.13 | 13 | 175.08 | 174.90 | −0.18 |
| 4 | 172.62 | 173.70 | +1.08 | 14 | 175.47 | 175.00 | −0.47 |
| 5 | 173.07 | 173.97 | +0.90 | 15 | 175.68 | 174.98 | −0.70 |
| 6 | 173.33 | 174.03 | +0.70 | 16 | 176.01 | 175.22 | −0.79 |
| 7 | 173.59 | 174.15 | +0.56 | 17 | 176.42 | 175.41 | −1.01 |
| 8 | 173.84 | 174.31 | +0.47 | 18 | 176.48 | 175.40 | −1.08 |
| 9 | 174.12 | 174.46 | +0.34 | 19 | 176.61 | 175.43 | −1.18 |
| 10 | 174.47 | 174.54 | +0.07 | 20 | 176.90 | 175.58 | −1.32 |

**这是本轮最重要的观察，也是结论的限制条件。** 差值从 +1.64 单调降到 −1.32，前 10 组 ECO8 平均慢 0.832 µs、后 10 组反快 0.709 µs。RR1 的组内漂移 5.50 µs、ECO8 是 2.54 µs，两条曲线斜率差 2.96 µs——ECO8 后跑、漂移更缓，把早期的劣势追平并反超。

因此 0.062 µs 的全窗口均值**不能**解释成「ECO8 与 RR1 等价」：更可能是「ECO8 的稳态比 RR1 略快，但起手阶段更慢」。按后 10 组看 ECO8 快约 0.71 µs（−0.41 %）；按前 10 组看 ECO8 慢约 0.83 µs。**两臂交叉且顺序固定（RR1 先、ECO8 后），没有做顺序对调，无法从本轮数据中剥离时间漂移与臂本身的差异。** 这一点任务书未要求顺序对调，执行者按原样交付并在此标明限制。

## 采样层（measure 步 2，第 8/20/32 层）

各层 8 rank 的最慢值（µs）：

| 层 | 臂 | MoE | count exchange | 到首个 ready | 到首个 routed | 到末次 pull |
|---|---|---:|---:|---:|---:|---:|
| 8 | RR1 | 171.74 | 15.01 | 19.90 | 21.02 | 72.48 |
| 8 | ECO8 | 166.66 | 17.41 | 21.73 | 22.85 | **106.30** |
| 20 | RR1 | 178.11 | 12.10 | 16.77 | 19.42 | 73.66 |
| 20 | ECO8 | 180.00 | 19.84 | 26.37 | 27.30 | **117.66** |
| 32 | RR1 | 178.78 | 12.10 | 18.27 | 19.81 | 72.51 |
| 32 | ECO8 | 177.44 | 16.93 | 23.17 | 24.45 | **110.91** |

ECO8 新增三段（慢 rank / 均值）：`dispatch_to_singletons_sent_us` 5.18/3.97、5.31/3.92、5.12/4.12；`graph_to_replica_push_begin_us` 32.48/23.58、31.46/24.90、32.00/26.37；`graph_to_replica_push_end_us` 41.92/33.77、41.70/35.44、43.58/36.81；`dispatch_to_fixed_counts_seen_us` 16.22/12.16、18.66/15.70、15.65/12.51；`fixed_counts_seen_to_its_pull_us` 2.21/1.52、2.62/1.50、2.24/1.40。

**采样层的形态与整臂均值不一致，需分别看待。** 采样层里 ECO8 的 `graph_to_last_pull` 比 RR1 多 26–44 µs，这是 ECO8 与 RR1 在 routed 结构上的真实差别（ECO8 单副本走固定计数、多副本走配额补发，两条路径并行）。但整臂 75,000 次聚合后 `peak_routed_us` 反而 ECO8 更低。采样只有单步单层，且两臂采样步在各自时间轴上的漂移相位不同，不能直接当作结论；此处按要求如实并列。

## 交付与清理

- 结果目录 `docs/sm100_megamoe/glm53_formal_results/formal.firstl1pair-Z95G7F3g/`，提交 `d99516646a`（`[SM100] GLM-5.3 global BS1024 2/2 arms (exit 0)`），含 `main.csv`、`pair-phases.json`、两臂 `setup.json`/`result.json`/`memory.json`/npz、`placement-extra{1,8}.npy`、`gpu-admission.csv`、`receipt.json`、`resume-attempts.txt`、`revision`。
- 三层 trace（measure 步 2，层 8/20/32）：
  - RR1：`…/formal.firstl1pair-Z95G7F3g/rr/perfetto/step0002-layer{08,20,32}.perfetto.json`、同名 `.absolute.perfetto.json`
  - ECO8：`…/formal.firstl1pair-Z95G7F3g/eco8/perfetto/step0002-layer{08,20,32}.perfetto.json`、同名 `.absolute.perfetto.json` 与 `.ranks.json`（逐 rank token / M 块 / 活跃槽 / 拍卖指标）
  - 首块 ready 与首次 routed MMA 的逐 rank 值见 `pair-phases.json` 的 `replay2_rank_timings`。
- 内核版本：CUDA 13.0.48 编译 + ptxas 13.5.37，与上一轮一致（`arch-proof.json`、`deepgemm-proof.json` 随目录推送）。
- 两臂窗口：RR1 stats 78.0 s / measure 100.3 s；ECO8 stats 78.4 s / measure 97.6 s。两臂均 `stats_kv_mode=measure_kv_mode=in_process`、各 8 rank × `full_replays=1000`。
- 配置核对：RR1 `roles` 为 compute 136 / dispatch 12 / plan 0、33 槽；ECO8 为 compute 136 / dispatch 11 / plan 1、40 槽，与任务书表格一致。
- 私有原始数据与任务日志保留在 `/data0/home/admin/workspace/glm53-work/formal.firstl1pair-Z95G7F3g`；本轮临时编译文件未清理残留，无残留 GPU 进程；两臂各一行 `exit=0`，无重试。
- 未修改实现语义：按任务书 bundle 原样运行，无本地补丁，未扩大实验臂数。

## 等卡过程（影响解读）

20:21 与 20:32 两次出现其他租户（root 的 `rtp_llm_rank-0..3`，两组共 8 进程）占满八卡，本作业全程在队列中等待、未占卡（`gpu-admission.csv` 连续记录 `busy=1`）。20:40:49 取得真实空窗后起跑 RR1，20:56:20 释放并交棒 ECO8。两次抢占都是我按「卡忙则等待、保留其他用户作业」的规则让出的，没有干预其他作业。
