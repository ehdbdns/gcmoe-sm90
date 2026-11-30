# 回执 · SM90 · H20 EP8 · BS64/rank · ECO8 dispatch 两张表

执行者：**SM90** 八卡执行者。任务书 `docs/trace_executor_20261119/SM90_H20_DISPATCH_TABLES_PAIR.md`（`499ee8b`），计算版本 `adcc052e4f60ec42e438c4bf901d62001603ccc5`。

| 项 | 值 |
|---|---|
| 作业目录 | `/mnt/fuse/sm90-dispatch-tables-bs64-adcc052e` |
| `exit-code.txt` | **0** |
| 配对核对 | **`paired = true`**（78 项检查全部通过，无失败项）|
| 八卡释放 | 收尾时 8×H20 均 4 MiB / 0%，无残留进程 |

## 1. 状态：配对通过，但完整 MoE 变慢

| 臂 | 完整 MoE µs/层 | 相对静态表基线 | Plan 峰值均值 µs | 相对静态表基线 |
|---|---:|---:|---:|---:|
| eco8_static | **457.633** | — | **12.875** | — |
| eco8_dispatch_tables | 462.225 | **+1.003%** | 14.375 | **+7.938%** |

**完整 MoE 变化 +4.592 µs/层，20 个窗口中有 4 个更快。**

**判定：dispatch 两张表在本配置下是净损失，不应启用。**

## 2. 它确实达成了设计目标

任务书的假设是"目的卡连续读 8 个计数 → 提前开始 TMA 拉 token"。第 8 层数据证实**这一点成立**：

| 指标（第 8 层，八卡） | static | dispatch_tables | 变化 |
|---|---:|---:|---:|
| 首个 token TMA 发起 均值 µs | 33.36 | **30.60** | **−2.76** |
| 首个 token TMA 发起 峰值 µs | 35.36 | **33.09** | **−2.27** |
| 首个 routed tile 均值 µs | 61.74 | **61.24** | **−0.50** |
| 首个 routed tile 峰值 µs | **64.22** | 62.75 | **−1.47** |
| shared/exchange/plan 重叠 均值 µs | 13.82 | **15.59** | **+1.77** |
| 单 CTA ≥10 µs 空挡 rank 数 | 0/8 | 0/8 | — |
| 全 CTA 同时空闲最长 µs | 0.0 | 0.0 | — |

**TMA 提前 2.76 µs 发起，首个 routed tile 提前 1.47 µs（峰值口径）**，重叠增加 1.77 µs——三项都朝正确方向。

## 3. 但 exchange 本体多花得更多

| 指标（第 8 层，八卡） | static | dispatch_tables | 变化 |
|---|---:|---:|---:|
| exchange 本体均值 µs | **12.88** | 14.38 | **+1.50** |
| exchange 本体峰值 µs | 14 | 16 | +2 |

原因是候选臂每轮都要把最终计数写进各目的卡的 `[epoch % 2, 本地物理槽, 源 rank]`，**且每轮都写入零计数**——即 8 × 56 × 8 个计数每次全量重写。这比基线"从 EcoMeta 扫副本"多出的写入量，抵消了 TMA 提前的收益。

**净效果：TMA 提前 2.76 µs，但 exchange 多花 1.50 µs，而完整 MoE 反而慢 4.59 µs——说明还有额外的下游代价（routed 与 combine 段）。**

## 4. 正式计时与负载

| 指标 | static | dispatch_tables | 变化 |
|---|---:|---:|---:|
| **完整 MoE µs/层** | 457.633 | 462.225 | **+4.592（+1.003%）** |
| 整步 ms | 97.267 | **96.571** | **−0.696** |
| pre-routed µs | **61.515** | 61.285 | −0.229 |
| routed µs | **363.019** | 363.336 | +0.317 |
| post-routed µs | **33.100** | 37.604 | **+4.504** |
| token IR / 总 M 块 / 活跃槽 | 1.08167 / 412.667 / 353.061 | 同 | 0 |
| routed 峰值 / 均值 | 371.043 / 363.599 | 370.705 / 363.101 | −0.34 / −0.50 |
| routed 超均值 | 2.047% | 2.094% | +0.047 pp |
| routed MAE (pp) | 0.10305 | 0.10591 | +0.0029 |
| 最慢前二命中 | 55.75% | 54.86% | −0.90 pp |
| 报价 / 成交 | 270,194 / 175,608 | 同 | 0 |

**关键：`post-routed`（combine 尾段）从 33.10 涨到 37.60（+4.50 µs），这就是完整 MoE 变慢 4.59 µs 的全部来源。** routed 段和 pre-routed 段几乎没变。

这是反直觉的：两张表改的是 dispatch 侧，却让 combine 段变慢。最可能的解释是——exchange 每轮全量重写 8 × 56 × 8 个计数占用了通信 SM 的时间片，把 combine 的尾部发布挤后了。

**整步反而快 0.696 ms**，与 MoE 慢 4.59 µs 矛盾。两层口径不同（`moe_us` 取每次调用的八卡最大跨度，整步含 40 层与调度）。按任务书"以完整 MoE 衡量净收益"，判定为负。

**负载完全一致**（token IR、M 块、活跃槽、报价、成交、修正全同），配对有效。

## 5. plan 分段（`plan_stages.csv`，240 次调用，µs）

| 分段 | static | dispatch_tables | 变化 |
|---|---:|---:|---:|
| 入口 → 唤醒 | 2.623 | 2.475 | −0.148 |
| 读表 + 对端计数 + 汇总需求 | **18.573** | 18.686 | +0.113 |
| 初始化 + 冷/热启动 | 5.906 | 5.833 | −0.073 |
| 拍卖 | 8.824 | 8.672 | −0.152 |
| 修正 + 发布配额 | 6.267 | 6.156 | −0.111 |
| 合计 | 42.193 | 41.822 | −0.371 |

plan 本体略快 0.371 µs（五段里四段改善），但**"读表 + 对端计数 + 汇总需求"这一段没变好（+0.113）**——说明候选臂虽然把计数读取改成目的卡连续读，但全量重写的成本把读取的节省吃掉了。

## 6. 窗口

| 维度 | 结果 |
|---|---|
| 更快窗口 | **4 / 20** |
| 均值 | **+1.013%** |
| 中位 | +1.699% |
| 最好 | −1.352% |
| 最差 | +2.790% |
| 前 10 窗口均值 | +1.900% |
| 后 10 窗口均值 | +0.127% |

前 10 个窗口明显更慢（+1.90%），后 10 个窗口接近持平（+0.13%）——与上一轮 self-route 出现的"前慢后好转"模式相同，但这次整体没能翻正。

## 7. 判断

1. **本轮不推荐启用 dispatch 两张表**：完整 MoE +1.003%，plan 峰值 +7.938%，post-routed +4.504 µs。
2. **设计假设被验证**：TMA 确实提前 2.76 µs，首个 routed tile 提前 1.47 µs，重叠增加 1.77 µs。
3. **代价来源明确**：exchange 每轮全量重写 8 × 56 × 8 个计数（含零计数），让 exchange 本体 +1.50 µs，并把 combine 尾段拖慢 4.50 µs。
4. **若维护者要继续这条路线，最直接的改进是避免全量重写零计数**——只写发生了变化的槽，或用差分更新代替 epoch 双缓冲全量写。这是 observe-only 建议，本执行者未改任何算法。

## 8. 归档

提交至 `docs/trace_executor_20261119/sm90_h20_dispatch_tables_pair_results/`（3.8 MB）：

- `main_table.csv`、`checks.json`（78 项配对核对）、`plan_stages.csv`、`windows.csv`
- `eco8_static/{row.json, run.json, sample.json, installed-slots.npy, route-hashes.json, layer08.kernel.perfetto.json, layer08.absolute.perfetto.json, layer08.ranks.json, runner-tail.txt}`
- `eco8_dispatch_tables/{同上}`
- `measurement.sha`、`hardware.csv`、`exit-code.txt`、`launcher-tail.txt`

留在节点（不提交，含完整 NPZ 与两阶段路由）：`/mnt/fuse/sm90-dispatch-tables-bs64-adcc052e`

本任务无编译问题，未做任何代码改动；两臂二进制来自同一计算版本 `adcc052`。

## 9. 图（第 8 层，测量第 1,000 步）

- eco8_static · [kernel Perfetto](../trace_executor_20261119/sm90_h20_dispatch_tables_pair_results/eco8_static/layer08.kernel.perfetto.json) · [CTA Perfetto](../trace_executor_20261119/sm90_h20_dispatch_tables_pair_results/eco8_static/layer08.absolute.perfetto.json) · [各 rank 的 token 和 M 块](../trace_executor_20261119/sm90_h20_dispatch_tables_pair_results/eco8_static/layer08.ranks.json)
- eco8_dispatch_tables · [kernel Perfetto](../trace_executor_20261119/sm90_h20_dispatch_tables_pair_results/eco8_dispatch_tables/layer08.kernel.perfetto.json) · [CTA Perfetto](../trace_executor_20261119/sm90_h20_dispatch_tables_pair_results/eco8_dispatch_tables/layer08.absolute.perfetto.json) · [各 rank 的 token 和 M 块](../trace_executor_20261119/sm90_h20_dispatch_tables_pair_results/eco8_dispatch_tables/layer08.ranks.json)
