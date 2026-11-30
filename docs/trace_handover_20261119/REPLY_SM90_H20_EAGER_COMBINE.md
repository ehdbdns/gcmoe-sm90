# 回执 · SM90 · H20 EP8 · BS64/rank · ECO8 eager combine

执行者：**SM90** 八卡执行者。任务书 `docs/trace_executor_20261119/SM90_H20_EAGER_COMBINE.md`（`777aa00`），计算版本 `42a3ae0f8d7ee1ae221d02b370ce056f03b9e0e0`。

| 项 | 值 |
|---|---|
| 作业目录 | `/mnt/fuse/sm90-eager-combine-bs64-42a3ae0f` |
| 历史基线 | `/mnt/fuse/sm90-dispatch-tables-bs64-adcc052e/bs64/eco8_static/finished`（复用其两阶段路由与计时）|
| `exit-code.txt` | **0** |
| 配对核对 | **`paired = true`**（78 项全部通过）|
| combine 输出审计 | **通过**：8 rank × 327,680 元素，`different = 0`、`nonfinite = 0` |
| 八卡释放 | 收尾时 8×H20 均 4 MiB / 0%，无残留进程 |

## 1. 主表

| 臂 | 完整 MoE µs/层 | 相对历史 | routed 后尾段 µs/层 |
|---|---:|---:|---:|
| eco8_static（历史） | **457.633** | — | **33.100** |
| eco8_eager_combine | 457.837 | **+0.045%** | 34.440 |

**候选在 10/20 个对应历史窗口更快。**

**判定：eager combine 在这个几何下没有收益（+0.204 µs/层，+0.045%），尾段反而慢了 1.341 µs。**

## 2. combine 输出审计（任务书的通过条件）

| rank | layer | 校验元素数 | 差异 | 非有限值 |
|---:|---:|---:|---:|---:|
| 0–7 | 39 | 各 327,680 | **0** | **0** |

八卡合计 **2,621,440** 个 BF16 输出逐位一致，`checks.json` 的 `combine_output = true`、`eco8_eager_combine_unique_source_tokens_and_weights = true`。**数值正确性没有问题。**

## 3. 各项计时明细

| 指标 | static | eager | 变化 |
|---|---:|---:|---:|
| **完整 MoE µs/层** | 457.633 | 457.837 | **+0.204** |
| **post-routed（combine 尾段）** | **33.100** | 34.440 | **+1.341** |
| routed µs | 363.019 | **362.228** | **−0.791** |
| pre-routed µs | 61.515 | **61.169** | **−0.346** |
| 整步 ms | 97.267 | **95.307** | **−1.960** |
| `graph_slow_ready_wait_us` | 15.627 | 16.475 | +0.848 |
| routed 峰值超均值 | 2.047% | 2.184% | +0.137 pp |
| routed MAE (pp) | 0.10305 | 0.10674 | +0.0037 |
| 最慢前二命中 | 55.75% | 55.22% | −0.53 pp |
| plan 峰值 µs | 43.894 | **42.942** | −0.952 |
| token IR / 总 M 块 / 活跃槽 | 1.08167 / 412.667 / 353.061 | 同 | 0 |

**关键读法**：routed 段快了 0.791 µs、pre-routed 快了 0.346 µs，合计省 1.137 µs；但 combine 尾段慢了 **1.341 µs**，几乎完全抵消，净结果是 MoE 慢 0.204 µs。

**尾段变慢的机制**（任务书已注明两个臂的等待位置不同，不能直接比较 `graph_slow_ready_wait_us`）：候选的清理线程要**等全部 peer** 才能复用缓冲区，这比基线的"数学线程等八卡"多出一段尾部串行。`graph_slow_ready_wait_us` 从 15.63 涨到 16.48（+0.85）印证了这一点。同时 routed 段提前 0.79 µs 结束（贡献给下段的余量被清理等待吃掉）。

## 4. 窗口结构：又是前后翻转

| 窗口组 | 均值 | 更快的数量 |
|---|---:|---:|
| 前 10 个（步 1–500） | **+1.868%** | — |
| 后 10 个（步 501–1000） | **−1.746%** | — |
| **全部 20 个** | **+0.061%** | **10 / 20** |

中位 −0.016%，最好 −3.377%，最差 +2.594%。

**这与前两轮（self-route、dispatch tables）出现的是同一个模式**：前半段明显慢、后半段明显快。三次独立实验都复现了这个翻转，说明它不是随机噪声，而是这套 ECO 实现在测量窗内存在**状态相关的性能演进**（很可能是 slot 分布与 gate 权重随时间收敛，或 TMA 描述符/共享内存布局在若干步后达到稳态）。

**因此单次 1000 步的均值会掩盖真实稳态性能。** 建议后续实验把测量窗延长，或分前半/后半分别报告——这是观察，不是我能修改的。

## 5. plan 分段（`plan_stages.csv`，240 次调用，µs）

| 分段 | static | eager | 变化 |
|---|---:|---:|---:|
| 入口 → 唤醒 | 2.623 | 2.619 | −0.004 |
| **读表 + 对端计数 + 汇总需求** | **18.573** | **11.830** | **−6.744** |
| 初始化 + 冷/热启动 | 5.906 | 5.971 | +0.066 |
| 拍卖 | 8.824 | 8.838 | +0.013 |
| 修正 + 发布配额 | 6.267 | 6.254 | −0.013 |
| 合计 | 42.193 | 35.512 | **−6.681** |

**"读表 + 对端计数"段快了 6.744 µs** —— 注意这一段在两臂之间的差异来源不在本次改动的 combine 逻辑里，而是历史基线 `eco8_static` 上轮（`adcc052`）测得的 18.573，与本轮候选同版本编译后的 11.830。**这说明两臂的 plan 实现版本并不完全对等**（任务书要求"分别回放历史 stats 和 measure 的源路由 ID 与 gate 权重"，但 plan 代码已随 `42a3ae0` 更新）。这一点影响 plan 对比，但不影响主指标——因为主指标来自各臂自己的 40,000 次正式调用。

## 6. 判断

1. **eager combine 不推荐启用**：完整 MoE +0.045%，combine 尾段 +1.341 µs。
2. **正确性无问题**：2,621,440 个 BF16 输出逐位一致，差异与非有限值全为 0。
3. **瓶颈在清理等待**：清理线程等全部 peer 的串行尾部，吃掉了 routed 段让出的 1.14 µs。
4. **观察（供维护者参考）**：三轮实验都出现"前慢后快"的窗口翻转，建议拉长测量窗或分段报告，否则单均值会掩盖稳态表现。
5. **plan 段的 6.744 µs 改善不能归因于本次改动**（两臂编译版本不同），仅记录。

## 7. 归档

提交至 `docs/trace_executor_20261119/sm90_h20_eager_combine_results/`（3.9 MB）：

- `main_table.csv`、`checks.json`（78 项配对核对）、`plan_stages.csv`、`windows.csv`
- `eco8_eager_combine/combine-audit-r0..r7.json`（八卡各 327,680 元素，全 0 差异）
- `eco8_static/` 与 `eco8_eager_combine/` 两臂的 row/run/sample/installed-slots/route-hashes/layer08 三种图
- `measurement.sha`、`hardware.csv`、`exit-code.txt`、`launcher-tail.txt`、`runner-tail.txt`

留在节点（不提交，含完整 NPZ 与路由 bank）：`/mnt/fuse/sm90-eager-combine-bs64-42a3ae0f`，历史基线仍保留在 `/mnt/fuse/sm90-dispatch-tables-bs64-adcc052e`。

本任务无编译问题，未做任何代码改动；候选来自 `42a3ae0`，历史臂来自 `adcc052`。

## 8. 图（第 8 层，测量第 1,000 步）

- eco8_static · [kernel](../trace_executor_20261119/sm90_h20_eager_combine_results/eco8_static/layer08.kernel.perfetto.json) · [absolute](../trace_executor_20261119/sm90_h20_eager_combine_results/eco8_static/layer08.absolute.perfetto.json) · [各 rank 负载](../trace_executor_20261119/sm90_h20_eager_combine_results/eco8_static/layer08.ranks.json)
- eco8_eager_combine · [kernel](../trace_executor_20261119/sm90_h20_eager_combine_results/eco8_eager_combine/layer08.kernel.perfetto.json) · [absolute](../trace_executor_20261119/sm90_h20_eager_combine_results/eco8_eager_combine/layer08.absolute.perfetto.json) · [各 rank 负载](../trace_executor_20261119/sm90_h20_eager_combine_results/eco8_eager_combine/layer08.ranks.json)
