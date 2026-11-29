# SM100 · GLM-5.3 EP8 · ECO8 最快版与 dispatch 提前发计数两臂回执

**状态：2/2 完成，`exit=0`。新方案没有兑现已得到的提前量：`eco8_dispatch` 160.540 比本轮重测的最快版 `eco8` 158.100 慢 2.440 µs/层（+1.54 %）。** 但提前量本身是真实发生的——全部 24 个（层 × rank）样本里，首个单副本 pull 都早于 plan 完成，提前 3.87…18.94 µs。也就是说「让 pull 早于 plan」这一步做成了，收益却落在别处被吃掉。

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_B128_ECO8_DISPATCH_COUNTS_PAIR.md`（`0f7d4a259a`） |
| 执行器 revision | `12a62392dfd05cfbb4a1f8617c4d1f62c99265ca`（bundle `d38217c5`，sha256 已核） |
| `fairness_audit` | `skipped`（两臂一致） |
| 两臂退出码 | `eco8` = 0（22:42:19）、`eco8_dispatch` = 0（22:54:21） |
| 结果目录 | `docs/sm100_megamoe/glm53_formal_results/formal.dispatchpair-WpTafy5p/`（提交 `1622997518`） |
| 自动回执 | `formal.dispatchpair-WpTafy5p/receipt/formal.dispatchpair-WpTafy5p/receipt.json` |
| 作业目录 | `/data0/home/admin/workspace/glm53-work/formal.dispatchpair-WpTafy5p` |
| 八卡 | **已释放**，22:54:21 两臂结束后解锁；compute-apps 为空、显存 5–12 MiB、利用率 0 % |

## 两臂主结果

| 臂 | 图内根顺序 | MoE µs/层 | 相对最快版 | token IR | 总 M | 峰值 M | 活跃槽 | 峰值活跃槽 | M 块 IR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `eco8`（最快版重测） | compute → dispatch → plan | **158.100** | — | 1.1184 | 294.708 | 37.570 | 261.447 | 34.4095 | 1.0198 |
| `eco8_dispatch`（dispatch 提前发计数） | dispatch → compute → plan | **160.540** | **+2.440 µs / +1.54 %** | 1.1184 | 294.708 | 37.570 | 261.447 | 34.4095 | 1.0198 |

两臂的 token IR、M 块与活跃槽逐位相同（同 placement、同 prompts、同反馈 token、同 gate 权重），差异只在计数发布路径。本轮重测的 158.100 与历史最快值 158.508 相差 −0.41 µs，说明最快版的复现稳定，可作为本轮分母。

ECO 拍卖两臂同源：报价 323,472 / 成交 185,842 / 零成交 874 次调用。`routed_mae_pp` 分别为 0.14620（`eco8`）与 0.12324（`eco8_dispatch`）——新方案 MAE 反而更低 0.023 pp，这是计数由 dispatch 直发、少一次中转带来的附带效果，但它没转化成耗时收益。价格 `T+249M+89A`、slack 402、40 物理槽、M64、136 compute + 11 dispatch + 1 plan。容量两臂同为可用 33,326 / 所需 32,769（余 557 块），prefill 后余 10.49 GiB。

## 慢 rank 分解

| 指标 | `eco8` | `eco8_dispatch` | 差 |
|---|---:|---:|---:|
| 完整 MoE | 158.100 | 160.540 | +2.440 |
| dispatch→首 pull | 15.671 | 17.639 | **+1.968** |
| MoE 起点→首次 routed MMA | 22.335 | 24.651 | **+2.316** |
| 首至末 routed | 119.903 | 119.652 | −0.251 |
| 末 routed→combine | 15.862 | 16.237 | +0.376 |
| 八卡 routed 最大跨度（`peak_routed_us`） | 124.099 | 123.144 | −0.955 |
| compute − dispatch | −0.009 | −0.320 | −0.311 |
| dispatch 早于 plan 占比 | 46.867 % | **35.748 %** | −11.12 pp |
| shared L1 与 dispatch/plan 重叠 | 11.313 | 11.212 | −0.101 |
| 首块 shared MMA − 首角色 | 4.522 | 4.435 | −0.086 |

**退化集中在首块路径**：+2.440 µs 里 +2.316 µs 是首个 routed MMA 推迟，+1.968 µs 是 dispatch→首 pull 推迟。routed 中段和峰值都还略有改善（−0.251 / −0.955 µs），说明不是算力或搬运变差，而是**起点更晚**。

**最关键的矛盾就在这里**：`dispatch_before_plan_pct` 从 46.87 % 掉到 35.75 %（−11.12 pp）。把计数发布搬进 dispatch 后，dispatch 段承担了写入计数行（`dispatch_to_count_row_stores_us`，均值 3.96 / 4.12 / 4.42 µs）和发布固定槽总数（`dispatch_to_fixed_totals_us`，均值 11.67 / 12.54 / 12.36 µs）两项新工作，**dispatch 本身变长，于是「dispatch 早于 plan」的比例下降**，首 pull 要等 dispatch 走完这段才发生，反而比原来更晚。原本的收益（单副本 pull 早于 plan）虽然成立，但它是相对于 plan 而言的；绝对时间上首 pull 后移了。

## 20 组 × 50 步（µs/层）

| 组 | `eco8` | `eco8_dispatch` | 差 | 组 | `eco8` | `eco8_dispatch` | 差 |
|---|---:|---:|---:|---|---:|---:|---:|
| 1 | 157.05 | 159.51 | +2.46 | 11 | 158.19 | 160.64 | +2.45 |
| 2 | 156.96 | 159.46 | +2.50 | 12 | 158.27 | 160.75 | +2.48 |
| 3 | 157.18 | 159.68 | +2.50 | 13 | 158.38 | 160.82 | +2.44 |
| 4 | 157.38 | 159.83 | +2.45 | 14 | 158.44 | 160.91 | +2.47 |
| 5 | 157.56 | 160.04 | +2.48 | 15 | 158.54 | 160.95 | +2.41 |
| 6 | 157.70 | 160.10 | +2.40 | 16 | 158.76 | 161.06 | +2.30 |
| 7 | 157.77 | 160.28 | +2.51 | 17 | 158.89 | 161.30 | +2.41 |
| 8 | 157.92 | 160.39 | +2.47 | 18 | 158.84 | 161.26 | +2.42 |
| 9 | 157.98 | 160.43 | +2.45 | 19 | 158.92 | 161.38 | +2.46 |
| 10 | 158.12 | 160.53 | +2.41 | 20 | 159.13 | 161.48 | +2.35 |

**这一轮的分组数据比上一轮干净得多**：20 组全部为正，区间 +2.30…+2.51 µs，离散度 0.21 µs，没有出现上一轮那种单调交叉。两臂的组内漂移也接近（1.08 与 1.82 µs 量级）。因此 +2.44 µs 是稳定的确定性差异，不是时序混淆。

## 首个单副本 pull 是否早于 plan 完成

按任务书要求的判据（首个单副本 pull 时刻 − plan 完成时刻，负值代表提前），逐层逐 rank：

| 层 | 臂 | 提前 rank 数 / 分母 | 提前量区间（µs） |
|---|---|---|---|
| 8 | `eco8` | **8 / 8** | −7.10 … −17.95 |
| 8 | `eco8_dispatch` | **8 / 8** | −6.94 … −18.94 |
| 20 | `eco8` | **8 / 8** | −8.06 … −17.73 |
| 20 | `eco8_dispatch` | **8 / 8** | −4.51 … −14.66 |
| 32 | `eco8` | **8 / 8** | −6.21 … −14.11 |
| 32 | `eco8_dispatch` | **8 / 8** | −3.87 … −16.74 |

两臂全部 48 个样本（3 层 × 8 rank × 2 臂）都有单副本 pull 样本，无缺样本。新方案的提前量中位区间与旧方案相当（层 8 甚至更深），**「让 pull 早于 plan」这个目标在两臂上都已经达成**——旧方案通过 compute 先起跑、新方案通过 dispatch 先发计数，殊途同归。所以本轮的差别不在这个判据上，而在绝对首 pull 时刻（新方案晚 1.97 µs）。

采样层的阶段时间（慢 rank，µs）：

| 层 | 臂 | 到 dispatch | 到 shared MMA | 到 plan | count exchange | 到首 routed |
|---|---|---:|---:|---:|---:|---:|
| 8 | `eco8` | 3.26 | 7.71 | 1.98 | 16.03 | 23.36 |
| 8 | `eco8_dispatch` | 2.88 | 5.06 | 3.33 | 16.70 | 22.72 |
| 20 | `eco8` | 3.01 | 7.39 | 2.24 | 17.22 | 22.75 |
| 20 | `eco8_dispatch` | 2.94 | 5.15 | 2.88 | 20.48 | 27.23 |
| 32 | `eco8` | 2.50 | 7.10 | 1.79 | 16.74 | 25.06 |
| 32 | `eco8_dispatch` | 2.85 | 4.99 | 2.82 | 22.27 | 29.44 |

新方案确实把 shared MMA 提前了（5.0–5.2 vs 7.1–7.7 µs，因为 dispatch 抢在最前），但 plan 被推后（2.8–3.3 vs 1.8–2.2 µs），层 20、32 的 count exchange 明显变长（+3.3 / +5.5 µs），首 routed 也因此后移。层 8 反而略快——与整臂均值方向不一致，说明层间行为仍有差异。

## 采样 pull 覆盖核对（CPU，GPU 释放后）

`sampled-pulls.json`：两臂各三层，每层覆盖 **8,192** 个 top-k 项。

| 臂 | 层 8 | 层 20 | 层 32 |
|---|---:|---:|---:|
| `eco8` | 8,192 | 8,192 | 8,192 |
| `eco8_dispatch` | 8,192 | 8,192 | 8,192 |

六份采样全部达标，没有缺项。

## 交付与清理

- 结果目录 `docs/sm100_megamoe/glm53_formal_results/formal.dispatchpair-WpTafy5p/`，提交 `1622997518`（`[SM100] GLM-5.3 global BS1024 2/2 arms (exit 0)`），含 `main.csv`、`pair-phases.json`、`sampled-pulls.json`、两臂 `setup.json`/`result.json`/`memory.json`/npz、`placement-extra8.npy`、`gpu-admission.csv`、`receipt.json`、`resume-attempts.txt`、`revision`。
- 三层 trace 地址（measure 步 2）：
  - `eco8`：`…/formal.dispatchpair-WpTafy5p/eco8/perfetto/step0002-layer{08,20,32}.perfetto.json`、同名 `.absolute.perfetto.json`
  - `eco8_dispatch`：`…/formal.dispatchpair-WpTafy5p/eco8_dispatch/perfetto/step0002-layer{08,20,32}.perfetto.json`、同名 `.absolute.perfetto.json` 与 `.ranks.json`
  - 阶段图里 count exchange 的右端为首次任意 token pull；新方案另标本源计数行写指令（`dispatch_to_count_row_stores_us`）与目的端即将发布固定槽总数（`dispatch_to_fixed_totals_us`）的时间点，前者不代表远端已全部接收。
- 逐层逐 rank 的 dispatch 入口、首个单副本 pull、plan 结束、多副本补发区间、首块 ready、首次 routed MMA 均在 `pair-phases.json` 的 `replay2_rank_timings` 中。
- 窗口：`eco8` stats 76.67 s / measure 96.95 s；`eco8_dispatch` stats 76.91 s / measure 96.50 s。两臂均 `stats_kv_mode=measure_kv_mode=in_process`、8 rank × `full_replays=1000`。
- 内核版本 CUDA 13.0.48 编译 + ptxas 13.5.37（`arch-proof.json`、`deepgemm-proof.json` 随目录推送）。
- 私有采样与原始日志保留在 `/data0/home/admin/workspace/glm53-work/formal.dispatchpair-WpTafy5p`；两臂各一行 `exit=0`，无重试、无外部抢占（本轮八卡从 22:25 起全程空闲可用）。未修改实现语义，仅按任务书 bundle 运行。

## 结论

dispatch 提前发计数**做到了它承诺的时序目标**（首单副本 pull 早于 plan 完成，8/8 rank，提前最多 18.94 µs），但**代价是 dispatch 段自身变长**（新增计数行写入与固定槽总数发布，均值 12–13 µs 量级），导致 `dispatch_before_plan_pct` 下降 11 pp、绝对首 pull 后移 1.97 µs、首个 routed MMA 后移 2.32 µs，端到端净慢 1.54 %。若要保留 MAE 改善（0.146 → 0.123 pp）同时不损失耗时，需要把计数行写入移出关键路径（例如改用独立小 CTA 或提前到 prefill 后立即发布），而不是塞进 dispatch 的主序列。
