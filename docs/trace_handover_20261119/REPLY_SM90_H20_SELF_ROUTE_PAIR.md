# 回执 · SM90 · H20 EP8 · BS64/rank · 静态表 ECO8 对比 self-route

执行者：**SM90** 八卡执行者。任务书 `docs/trace_executor_20261119/SM90_H20_SELF_ROUTE_PAIR.md`（`dfd42ca`），计算版本 `63476493991d40d351390d022312d963e64afc78`。

| 项 | 值 |
|---|---|
| 作业目录 | `/mnt/fuse/sm90-self-route-bs64-63476493` |
| `exit-code.txt` | **0** |
| 配对核对 | **`paired = true`**（77 项检查全部通过，无失败项）|
| 八卡释放 | 收尾时 8×H20 均 4 MiB / 0%，无残留进程 |

## 1. 状态：配对通过

| 臂 | 完整 MoE µs/层 | 相对静态表基线 | Plan 峰值均值 µs | 相对静态表基线 |
|---|---:|---:|---:|---:|
| eco8_static | 455.741 | — | **12.875** | — |
| eco8_selfroute | **456.326** | **+0.129%** | 15.500 | **+1.405%** |

**完整 MoE 变化 +0.585 µs/层，20 个窗口中有 10 个更快。**

**判定：self-route 在当前几何（M16、144 CTA、BS64）下没有净收益，且 plan 峰值反而变差。**

## 2. 关键观察：前半段慢、后半段快的翻转

20 个连续 50 步窗口（`windows.csv`）呈现明显的时间结构：

| 窗口 | vs 静态表 |
|---|---|
| 1–50 | +0.76% |
| 51–100 | **+3.52%** |
| 101–150 | +2.36% |
| 151–200 | +2.21% |
| 201–250 | +1.87% |
| 251–300 | +1.02% |
| 301–350 | −0.14% |
| 351–400 | −0.15% |
| 401–450 | −0.14% |
| 451–500 | −0.13% |
| 501–550 | **−1.76%** |
| 551–600 | **−2.87%** |
| 601–650 | −2.81% |
| 651–700 | −2.09% |
| 701–750 | −0.61% |
| 751–800 | +0.22% |
| 801–850 | +0.19% |
| 851–900 | +0.63% |
| 901–950 | +0.74% |
| 951–1000 | −0.00% |

- **前 10 个窗口均值 +1.118%**（4/10 更快）
- **后 10 个窗口均值 −0.836%**（6/10 更快）

均值 +0.141%、中位 +0.093%，但**两个半段方向相反**。这不是随机噪声（前半段连续 6 个窗口一致变慢，中段连续 5 个窗口一致变快），更像 self-route 的索引路径存在**状态相关的性能切换**（例如 TMA 描述符缓存、slot 分布收敛、或 gate 权重的数值分布变化导致 ID 读取模式改变）。

**因为翻转存在，本轮的 ±0.129% 不能当作稳定结论。** 需要更长的测量或分段对照才能判定。

## 3. plan 分段（`plan_stages.csv`，240 次调用，µs）

| 分段 | static 均值 | selfroute 均值 | 变化 | static 峰值 | selfroute 峰值 |
|---|---:|---:|---:|---:|---:|
| 入口 → 唤醒 | 2.636 | 2.496 | −0.140 | 5.308 | 5.117 |
| 读表 + 对端计数 + 汇总需求 | 11.820 | 11.496 | −0.323 | 13.129 | 12.713 |
| 初始化 + 冷/热启动 | 6.058 | 5.867 | −0.191 | 7.875 | 7.408 |
| 拍卖 | 8.797 | 8.759 | −0.038 | 11.138 | 10.825 |
| 修正 + 发布配额 | 6.267 | 6.446 | **+0.179** | 6.958 | 7.104 |
| **合计** | 35.578 | 35.065 | **−0.513** | | |

**plan 本体其实略快（−0.513 µs）**，五段里有四段改善。但正式窗口的 `plan_peak_us` 从 12.875 涨到 15.500（+1.405%）。两者不矛盾：分段统计用最后 6 步、共 240 次调用；`plan_peak_us` 是全 40,000 次调用的八卡峰值均值。说明 self-route 在**长尾调用**上更差——索引建好后单副本才能 pull，多副本要等配额，这个依赖在个别步会拉长 plan。

## 4. 第 8 层诊断（`sample.json` + `layer08.ranks.json`）

| 指标 | eco8_static | eco8_selfroute | 变化 |
|---|---:|---:|---:|
| exchange 八卡均值 µs | **12.88** | 15.50 | **+2.62** |
| exchange 八卡峰值 µs | 14 | 17 | +3 |
| 首个 routed tile 八卡均值 µs | **60.30** | 61.04 | **+0.74** |
| 首个 routed tile 八卡峰值 µs | 61.312 | 62.496 | **+1.184** |
| shared/exchange/plan 重叠均值 µs | 14.76 | **16.62** | **+1.86** |
| `dispatch_minus_shared` 范围 | −2.34 … +2.24 | −2.11 … +3.71 | |
| `plan_minus_exchange` 范围 | −3.39 … +4.10 | −3.78 … +4.26 | |
| 单 CTA ≥10 µs 空挡的 rank 数 | 0/8 | 0/8 | |
| 全 CTA 同时空闲最长 µs | 0.0 | 0.0 | |

**exchange 本体慢 2.62 µs**：self-route 让每个目的 rank 从 8 个源各读一次 64×6 int64（共 24 KiB/rank），比静态表的"源端推、目的端读计数"多出实际的数据搬运。

**重叠增加 1.86 µs**（14.76 → 16.62），说明三者并行窗口变宽了——这正是 self-route 的设计意图（让 exchange 和 plan 更好地重叠）。但因为 exchange 本身变慢，重叠的收益被抵消。

**两臂的 token/M 块完全一致**：tokens `[394,398,357,395,363,389,393,383]`、m_blocks `[52,52,54,52,54,52,53,53]`，配对有效。

## 5. 正式计时与负载

| 指标 | static | selfroute | 变化 |
|---|---:|---:|---:|
| **完整 MoE µs/层** | 455.741 | 456.326 | **+0.585（+0.129%）** |
| 整步 ms | 96.917 | **96.753** | **−0.164** |
| pre-routed µs | 61.257 | 61.371 | +0.114 |
| routed µs | **363.111** | 363.070 | −0.041 |
| post-routed µs | **31.373** | 31.885 | +0.512 |
| token IR / 总 M 块 / 活跃槽 | 1.08023 / 412.636 / 353.191 | 同 | 0 |
| routed 峰值 / 均值 | 371.115 / 363.644 | 371.392 / 363.578 | +0.28 / −0.07 |
| routed 超均值 | 2.054% | 2.149% | +0.095 pp |
| routed MAE (pp) | 0.10247 | 0.10531 | +0.0028 |
| 最慢前二命中 | 55.55% | 55.64% | +0.09 pp |
| 报价 / 成交 | 270,280 / 176,396 | 同 | 0 |

**整步反而快 0.164 ms**，与 MoE 微升 0.585 µs 矛盾。两层口径不同：`moe_us` 取每次调用八卡最大跨度再平均，整步含 40 层与调度开销。按任务书"以完整 MoE 判定"，**结论是不值得保留**；但整步的改善提示这条路线上可能有未被 MoE 口径捕捉的重叠收益。

**负载完全一致**（token IR、M 块、活跃槽、报价、成交、修正全同），配对有效。

## 6. 判断

1. **本轮不推荐启用 self-route**：完整 MoE +0.129%，plan 峰值 +1.405%，exchange 本体 +2.62 µs。
2. **但结论不稳**：20 个窗口前后半段方向相反（前 +1.12% / 后 −0.84%），存在状态相关切换。若要判定，应在更长窗口或不同 BS（M32/M64，exchange 载荷更大）复测。
3. **重叠确实变好了（+1.86 µs）**，说明设计方向正确，瓶颈在 exchange 本体的 24 KiB/rank 额外读取。
4. **可考虑的方向（仅供维护者参考，本执行者不改算法）**：减少每源读取量（如只读 ID 不读权重）、或让单副本路径更早 pull；或只在多副本比例高的层启用。

## 7. 归档

提交至 `docs/trace_executor_20261119/sm90_h20_self_route_pair_results/`（3.9 MB）：

- `main_table.csv`、`checks.json`（77 项配对核对）、`plan_stages.csv`、`windows.csv`
- `eco8_static/{row.json, run.json, sample.json, installed-slots.npy, route-hashes.json, layer08.kernel.perfetto.json, layer08.absolute.perfetto.json, layer08.ranks.json, runner-tail.txt}`
- `eco8_selfroute/{同上}`
- `measurement.sha`、`hardware.csv`、`exit-code.txt`、`launcher-tail.txt`

留在节点（不提交，含完整 NPZ 与两阶段路由）：`/mnt/fuse/sm90-self-route-bs64-63476493`

本任务无编译问题，未做任何代码改动；两臂二进制来自同一计算版本 `6347649`。

## 8. 图（第 8 层，测量第 1,000 步）

- eco8_static · [kernel Perfetto](../trace_executor_20261119/sm90_h20_self_route_pair_results/eco8_static/layer08.kernel.perfetto.json) · [CTA Perfetto](../trace_executor_20261119/sm90_h20_self_route_pair_results/eco8_static/layer08.absolute.perfetto.json) · [各 rank 的 token 和 M 块](../trace_executor_20261119/sm90_h20_self_route_pair_results/eco8_static/layer08.ranks.json)
- eco8_selfroute · [kernel Perfetto](../trace_executor_20261119/sm90_h20_self_route_pair_results/eco8_selfroute/layer08.kernel.perfetto.json) · [CTA Perfetto](../trace_executor_20261119/sm90_h20_self_route_pair_results/eco8_selfroute/layer08.absolute.perfetto.json) · [各 rank 的 token 和 M 块](../trace_executor_20261119/sm90_h20_self_route_pair_results/eco8_selfroute/layer08.ranks.json)
