# SM100 · GLM-5.3 · ECO8 有序启动（两个设备端放行节点）· 单臂回执

**状态：1/1 完成，`exit=0`。顺序验收全部通过（600,000 条本卡时钟零倒序），但放行节点把完整 MoE 从 157.273 拉回到 162.561 µs/层。** 相对 `formal.peak2-3e20c07` **慢 5.288 µs（+3.362 %）**，相对 `formal.b128kv-qA0BJQCg`（EPLB+RR1，161.131611）慢 **1.430 µs（+0.887 %）**。

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_B128_ECO8_ORDERED_START.md`（`d6f001c5`） |
| 执行器 revision | `3888b6986a1eca9897bc88035852c5a6a86d42a7`（bundle `d1c139c0`，sha256 `594dd13…0c5cd` 已核） |
| `start_policy` | `dispatch_epoch_then_shared_mma_then_plan`（`setup.json` 逐 rank 一致） |
| 唯一结果 | `eco8_peak2` 标签沿用，`scheduled-arms.json` = 单臂 |
| `fairness_audit` | `skipped` |
| 退出码 | `0` |
| 结果目录 | `docs/sm100_megamoe/glm53_formal_results/formal.ordered-3888b69/`（提交 `237f51b5`） |
| 作业目录 | `/data0/home/admin/workspace/glm53-work/formal.ordered-3888b69` |
| 八卡 | **已释放** 00:25:22；`compute_pids=[] handles=[] busy=0`，显存 5–12 MiB、利用率 0 % |
| 窗口 | stats 77.73 s、measure 97.73 s，两阶段共用本臂进程内 KV，`full_replays=1000` 每 rank |

## 主结果（含放行开销的完整 MoE）

| 臂 | 图内放行结构 | MoE µs/层 | vs 157.273178 | vs 161.131611 | token IR | 总 M | 峰值 M | 活跃槽 | 峰值活跃槽 | M 块 IR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `formal.peak2-3e20c07` | 三根并发（无放行节点） | 157.273 | — | — | 1.1139 | 294.708 | 37.4006 | 260.927 | 34.2895 | 1.01526 |
| `formal.b128kv-qA0BJQCg`（EPLB+RR1） | — | 161.132 | +3.858 | — | — | — | — | — | — | — |
| **本轮 `formal.ordered-3888b69`** | **dispatch 发布 epoch → shared 首条 K128 MMA → plan** | **162.561** | **+5.288 / +3.362 %** | **+1.430 / +0.887 %** | 1.1139 | 294.708 | 37.4006 | 260.927 | 34.2895 | 1.01526 |

- **峰值与拍卖口径完全没变**：峰值 M 37.4006、峰值活跃槽 34.2895、`m_ir` 1.01526、token IR 1.1139 与上一轮逐位相同；`offered` 311,734、`accepted` 177,938、`zero_accept_calls` 1,207、成交率 57.080 %、`first_moves` 53,284、`second_scans` 46,708、`second_moves` 22,967、两笔降价 4,269,680 / 1,207,930 也全部一致。**所以本轮唯一的自变量就是两个放行节点的串行化，代价干净可归因。**
- routed 均衡反而略好：八卡 routed 最大跨度 124.099 → 122.564（−1.535），八卡 routed 均值 120.671 → 120.029（−0.642），超均值百分比 **2.838 % → 2.109 %（−0.729 pp）**。`routed_mae_pp` 0.12604 → 0.10926。

## 启动顺序验收（任务书第 2 项，正式口径 600,000 条）

`start-order.json`：1,000 步 × 75 层 × 8 rank = **600,000** 条本卡时钟，逐条核对 `dispatch ≤ compute ≤ 首个 shared L1 MMA ≤ plan`。

| 指标 | 数值 |
|---|---:|
| `rank_calls` | **600,000** |
| `inversions`（倒序数） | **0** |
| `dispatch_after_compute` | 0 |
| `compute_after_shared_mma` | 0 |
| `shared_mma_after_plan` | 0 |
| `shared_mma_ties_plan`（同刻数） | **0** |
| dispatch→compute 均值 | 3.225954 µs |
| shared MMA→plan 均值 | 3.653325 µs |
| shared MMA→plan 最大值 | **6.528 µs** |
| 三者平均重叠时长 | **7.328 µs** |

首个统计步的 `first-step-order.json` 八 rank 各 75 次调用同样零倒序（每 rank 均值 3.59–5.31 µs、最大 4.288–5.376 µs）。

按提交顺序命中率看，本轮 `dispatch_shared_plan_start_pct` 达到 **100 %**（上一轮 `eco8_peak2` 是 8.978 %，历史 `eco8` 是 13.984 %）——顺序约束这次是被真正强制住的。代价是**重叠被压缩**：`shared_l1_dispatch_plan_overlap_us` 11.313 → **7.328（−3.985 µs）**。这正是下面 +5.288 µs 的主要来源。

放行节点的实测分布（600,000 条）：`gate→dispatch` 均值 +0.437 µs，但 47.5 % 的调用里 gate 早于 dispatch 入口、其余 gate 落在 dispatch 之后（区间 −3.808…+5.216 µs）；`gate→compute` 均值 3.663 µs、慢 rank 5.101；`gate→shared` 均值 6.121 µs、慢 rank 7.682。代码只强制 `gate ≤ compute`，与"dispatch 先发布 epoch、compute 再入场"的语义一致。

## 慢 rank 分解（任务书第 3 项，含放行开销）

| 指标 | 历史 `eco8` | 本轮 | 差 |
|---|---:|---:|---:|
| 完整 MoE（gate 起算） | 158.100 | 162.561 | **+4.461** |
| dispatch→首 pull | 15.671 | 21.930 | **+6.259** |
| 图起点→首个 routed MMA | 22.335 | 28.843 | **+6.508** |
| 首至末 routed | 119.903 | 119.708 | −0.195 |
| 末 routed→combine | 15.862 | **14.010** | **−1.852** |
| 八卡 routed 最大跨度 | 124.099 | 122.564 | −1.535 |
| 八卡 routed 均值 | 120.671 | 120.029 | −0.642 |
| 八卡平均 plan 时长 | 26.250 | 25.205 | −1.044 |

**结论很清楚：+6.5 µs 全部堆在入口段**（dispatch 前的 gate 等待 + dispatch→首 pull 被推迟），routed 中段几乎不动（−0.2），尾段甚至更快（−1.85）。也就是说串行化并没有让 GEMM 变慢，只是把原本可以重叠的 11.3 µs 削到 7.3 µs，净付出约 4 µs 的墙钟，加上 gate 本身的几百 ns 到 5 µs 抖动。

## 20 组 × 50 步（µs/层）

| 组 | 本臂 | 对 157.273 | 组 | 本臂 | 对 157.273 |
|---|---:|---:|---|---:|---:|
| 1 | 161.384 | +4.111 | 11 | 162.679 | +5.406 |
| 2 | 161.403 | +4.130 | 12 | 162.741 | +5.468 |
| 3 | 161.625 | +4.352 | 13 | 162.885 | +5.612 |
| 4 | 161.812 | +4.539 | 14 | 162.959 | +5.686 |
| 5 | 162.037 | +4.764 | 15 | 163.029 | +5.756 |
| 6 | 162.129 | +4.856 | 16 | 163.184 | +5.911 |
| 7 | 162.204 | +4.931 | 17 | 163.389 | +6.116 |
| 8 | 162.389 | +5.116 | 18 | 163.335 | +6.062 |
| 9 | 162.468 | +5.195 | 19 | 163.387 | +6.114 |
| 10 | 162.628 | +5.355 | 20 | 163.561 | +6.288 |

相对历史 `eco8` 的逐组差值为 **+4.333…+4.514 µs，20 / 20 更慢，离散度仅 0.18 µs**；相对 `eco8_peak2` 为 **+5.222…+5.350 µs，20 / 20 更慢，离散度 0.13 µs**。放行开销是一个几乎恒定的每层税，不是抖动。

## 采样层与 trace（任务书第 4 项）

`sampled-pulls.json`：层 8 / 20 / 32 各 **8,192** 个 top-k pull，三层全覆盖。

单副本 pull 相对 plan 完成的提前量（8 / 8 rank 全部提前，与上一轮同向）：

| 层 | 慢 rank 提前 | 均值提前 |
|---|---:|---:|
| 8 | −14.08 µs | −15.38 µs |
| 20 | −13.70 µs | −15.32 µs |
| 32 | −14.24 µs | −15.28 µs |

（上一轮 `eco8_peak2` 为 −12.77…−14.37 / −19.24…−20.44；慢 rank 一档略好，均值一档因各 rank 被对齐到同一 gate 而收窄。）

逐 rank 放行时间（相对本 rank 的 gate_start，µs）：

| 层 | rank | disp | shared MMA | plan | MoE |
|---|---|---|---|---|---|
| 8 | 0 | 1.888 | 6.944 | 10.880 | 154.784 |
| 8 | 1 | −1.536 | 7.392 | 11.712 | 153.056 |
| 8 | 2 | 1.696 | 6.336 | 9.600 | 157.280 |
| 8 | 3 | 1.056 | 5.856 | 9.344 | 158.336 |
| 8 | 4 | −1.376 | 4.416 | 9.312 | 157.024 |
| 8 | 5 | −1.856 | 7.648 | 11.488 | 156.960 |
| 8 | 6 | −1.632 | 6.752 | 10.304 | 154.880 |
| 8 | 7 | 1.664 | 6.944 | 10.336 | 158.112 |

（层 20 / 32 的完整八 rank 表见 `pair-phases.json` 的 `replay2_rank_timings`；两层同样全部 `dispatch ≤ shared MMA ≤ plan`。）

**第 8 层 rank 0 与上一轮直接对照**：

| 事件 | `eco8_peak2`（`formal.peak2-3e20c07`） | 本轮 | 差 |
|---|---:|---:|---:|
| dispatch 入口 | 1.856 µs | 1.888 µs | +0.032 |
| 首个 shared MMA | 5.856 µs | **6.944 µs** | +1.088 |
| plan 入口 | 0.000 µs | **10.880 µs** | +10.880 |

上一轮 plan 在 rank 0 的第 8 层是**先于** dispatch 起跑（0.000 µs，即图起点），本轮被压到 10.880 µs —— 这就是任务书要求的那个改变，且它是本轮变慢的直接原因。

三层 trace（measure 步 2）：
- 层 8：`…/eco8_peak2/perfetto/step0002-layer08.perfetto.json`、`step0002-layer08.absolute.perfetto.json`、`step0002-layer08.ranks.json`
- 层 20：`…/eco8_peak2/perfetto/step0002-layer20.{perfetto,absolute.perfetto,ranks}.json`
- 层 32：`…/eco8_peak2/perfetto/step0002-layer32.{perfetto,absolute.perfetto,ranks}.json`
- 另有 `step0002-rank0…7.kineto.json` 原始采样。

`first admission thread entered` 为独立 instant 标记，三层各 8 条（每 rank 一条），位于各自的 `admission` thread track；三层的 gate 相对最早 gate 分别为 rank0 +4.008 / +7.151 / +1.393 µs。

## 容量与配置

可用块 33,326 / 所需 32,769（余 557），prefill 后最小剩余显存 10.49 GiB，每卡 184 GiB KV、`kv_dtype=auto`、block size 64、`stock_uva_scale_bytes` 2.64 GiB，八 rank 一致。角色 `[[1,0,11],[2,1,136],[4,0,1],[3,1,64]]`，每 rank 40 槽、block_m 64；`eco_unit = [64, 249, 89, 1, 6, 0]`，价格 `T+249M+89A`、slack 402 与上一轮一致。

## 结论

1. **顺序验收成立**：600,000 条设备时钟零倒序，`dispatch ≤ compute ≤ shared L1 MMA ≤ plan` 在每一次调用、每一个 rank 上都成立，三者启动次序命中率 100 %（历史 13.98 %、上一轮 8.98 %）。任务书新增的两个放行节点按设计工作。
2. **代价是 +5.288 µs（+3.362 %）**，全部落在入口段：三者重叠 11.313 → 7.328 µs（−3.985），dispatch→首 pull +6.259、图起点→首 routed +6.508，而 routed 中段 −0.195、尾段 −1.852 反而更好。20 个窗口 20 / 20 更慢且离散度仅 0.13 µs，是稳定的每层固定开销。
3. **相对 EPLB+RR1（161.132）也慢 0.887 %**，因此"有序启动 + 峰值修正"目前还不是最快的组合；最快的仍是 `eco8_peak2` 的 157.273（−0.523 % vs 158.100）。
4. 峰值 M、峰值活跃槽、token IR、拍卖成交与两笔修正计数与上一轮逐位一致，说明本轮没有副作用污染其他口径；routed 超均值百分比反而改善 0.729 pp。
5. 若要保留顺序保证又不想付这 4 µs，方向是让 plan 只在**真正依赖** shared L1 结果时才等，或让 gate 不再推迟 dispatch→pull 的启动；当前实现把 plan 从图起点推到了 +10.9 µs，明显超出必要范围。

## 交付与清理

- 结果已自动发布：提交 `237f51b52a`（`[SM100] GLM-5.3 global BS1024 1/1 arms (exit 0)`），目录 `docs/sm100_megamoe/glm53_formal_results/formal.ordered-3888b69/`，含 `main.csv`、`start-order.json`、`pair-phases.json`、`peak-comparison.json`、`sampled-pulls.json`、`eco8_peak2/{first-step-order,setup,result,memory}.json`、八份 `measure-rank*.npz`、三层 perfetto 与 kineto、`placement-extra8.npy`、`gpu-admission.csv`、`receipt.json`、`resume-attempts.txt`、`revision`。
- 私有原始数据保留在 `/data0/home/admin/workspace/glm53-work/formal.ordered-3888b69`；共享 DeepGEMM 缓存复用未清理（`warmup=skip`），本次作业临时文件已随发布清理。
- 单行 `exit=0`，无重试；八卡自 00:13:47 起全程可用，00:25:22 释放。
