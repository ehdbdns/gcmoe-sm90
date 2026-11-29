# SM100 · GLM-5.3 EP8 · BS128 ECO8 单副本计数一轮交换 回执

**状态：1/1 完成，`exit=0`，但结果是明确退化。** 完整 MoE 从改前 **158.508 → 174.728 µs/层（+16.220 µs，+10.23 %）**。首块路径反而更快，退化全部落在 routed 段（+14.852 µs），`graph_to_last_pull` 三层分别后移 14.01 / 5.98 / 10.56 µs（最慢 rank）。20 组 × 50 步全部为 +16.1…+16.4 µs，是稳定退化而非抖动。`sampled_source_indices_verified` 三层各 8,192 条通过，`workload_differences` 为空，`reference_native_match=True`——**慢是真实的，不是工作量变化造成的**。

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_B128_ECO8_SINGLETON_COUNTS.md`（`4a2efa42fc`） |
| 执行器 revision | `fbd55ef620a251c22b6fa7c9e9e00f34bd7420c5`（bundle `a7a86586`，sha256 已核） |
| `scheduled_arms` / `complete_arms` | `["eco8"]` / `["eco8"]` |
| 退出码 | `0` |
| 结果目录 | `docs/sm100_megamoe/glm53_formal_results/formal.fixedcounts-Gpu0QuJX/`（提交 `f68f62651c`） |
| 改前参照 | `formal.split-QsWcz1zZ/eco8`（分批发送版） |
| 本次作业目录 | `/data0/home/admin/workspace/glm53-work/formal.fixedcounts-Gpu0QuJX` |
| 八卡 | **已释放**，18:48:31 结束、18:49 解锁；`nvidia-smi` compute-apps 为空、显存 5–12 MiB、利用率 0 %，`gpu-admission.csv` 末行 `busy=0` |

## 四臂对照

| 臂 | 完整 MoE µs/层 | dispatch→首 pull | graph→首 routed | 首至末 routed | 末 routed→combine |
|---|---:|---:|---:|---:|---:|
| 原生 vanilla | 171.292 | 21.429 | 27.527 | 116.013 | 27.752 |
| 历史 RR1 | 161.132 | 14.141 | 20.634 | 122.597 | 17.901 |
| 改前 ECO8（分批发送） | 158.508 | 16.183 | 22.980 | 119.863 | 15.665 |
| **改后 ECO8（单副本计数）** | **174.728** | 16.427 | 23.386 | **134.714** | 16.628 |

| 指标 | 改后 − 改前 | 百分比 |
|---|---:|---:|
| 完整 MoE | **+16.220 µs** | **+10.23 %** |
| dispatch→首 pull | +0.244 µs | +1.51 % |
| graph 起点→首 routed MMA | +0.406 µs | +1.76 % |
| 首至末 routed（含 push） | **+14.852 µs** | **+12.39 %** |
| 末 routed→combine 结束 | +0.963 µs | +6.15 % |
| compute − dispatch | 0.027 → 0.032 µs | — |

**退化定位**：首块路径和 dispatch→首 pull 基本持平（+0.24 / +0.41 µs），收益完全没有兑现；16.22 µs 里 14.85 µs 全在 routed 段，说明新的计数发布协议没有加快首块，却拖长了 routed 的取数/搬运区间。

## 独立取八卡最大 routed 跨度（75,000 次均值，`peak_routed_us`）

| 臂 | peak_routed_us |
|---|---:|
| 原生 vanilla | 132.796 |
| 历史 RR1 | 129.355 |
| 改前 ECO8 | 123.955 |
| 改后 ECO8 | **139.852** |

这与 `slow_rank_routed_us`（按完整 MoE 选最慢 rank 后分解）是两把不同的尺子：前者每步每层独立取八卡最大 routed，改后比改前多 15.897 µs（+12.83 %）；后者取完整 MoE 最慢的那个 rank，改后多 14.852 µs。两者同向、幅度接近，说明 routed 变慢在全 rank 上普遍存在，不是某一个 rank 的离群。

## 20 组 × 50 步完整 MoE（µs/层）

| 组 | 改前 | 改后 | 差 | 组 | 改前 | 改后 | 差 |
|---|---:|---:|---:|---|---:|---:|---:|
| 1 | 157.42 | 173.27 | +15.85 | 11 | 158.63 | 174.88 | +16.25 |
| 2 | 157.35 | 173.41 | +16.07 | 12 | 158.79 | 174.99 | +16.20 |
| 3 | 157.56 | 173.71 | +16.16 | 13 | 158.80 | 175.04 | +16.24 |
| 4 | 157.78 | 173.91 | +16.13 | 14 | 158.86 | 175.22 | +16.36 |
| 5 | 157.97 | 174.21 | +16.24 | 15 | 158.95 | 175.20 | +16.25 |
| 6 | 158.04 | 174.31 | +16.27 | 16 | 159.13 | 175.42 | +16.30 |
| 7 | 158.17 | 174.40 | +16.24 | 17 | 159.32 | 175.56 | +16.23 |
| 8 | 158.36 | 174.55 | +16.18 | 18 | 159.29 | 175.60 | +16.31 |
| 9 | 158.33 | 174.65 | +16.32 | 19 | 159.36 | 175.63 | +16.27 |
| 10 | 158.52 | 174.80 | +16.28 | 20 | 159.53 | 175.79 | +16.25 |

20 组无一例外为正，区间 +15.85…+16.36 µs，离散度只有 0.5 µs，两条曲线的漂移斜率一致。这说明退化是内核行为的确定性变化，不是噪声或热漂移。

## 采样层：新计数协议的实际落点

三层各 8 rank 的最慢值（µs）：

| 层 | 臂 | MoE | count exchange | 到首 ready | 到首 routed | 到末次 pull |
|---|---|---:|---:|---:|---:|---:|
| 8 | 改前 | 154.02 | 16.99 | 23.52 | 24.45 | 97.22 |
| 8 | 改后 | 165.57 | 15.17 | 22.02 | 23.17 | **111.23** |
| 20 | 改前 | 163.71 | 19.49 | 24.86 | 25.98 | 106.34 |
| 20 | 改后 | 177.76 | 16.80 | 22.85 | 23.97 | **112.32** |
| 32 | 改前 | 162.34 | 16.83 | 24.06 | 25.38 | 101.70 |
| 32 | 改后 | 178.75 | 17.95 | 24.48 | 25.60 | **112.26** |

改后新增三列（慢 rank / 均值）：

| 层 | dispatch→fixed counts seen | fixed counts seen→其 pull | dispatch→首个 fixed pull |
|---|---:|---:|---:|
| 8 | 13.60 / 11.64 | 2.05 / 1.36 | 15.17 / 13.00 |
| 20 | 15.90 / 12.56 | 2.24 / 1.05 | 16.80 / 13.61 |
| 32 | 16.96 / 13.84 | 2.08 / 1.24 | 17.95 / 15.08 |

层 8、20 的 `dispatch_to_first_fixed_pull_us` 比改前 `count_exchange_us` 快（15.17 vs 16.99，−10.7 %；16.80 vs 19.49，−13.8 %），但**层 32 反而慢了 6.7 %**（17.95 vs 16.83）。接收 warp 从观察到计数到发起 pull 只要 1.05–1.36 µs（均值），所以接收端本身是快的，差异出在计数被看到之前的那一段（`dispatch_to_fixed_counts_seen_us` 均值 11.64 / 12.56 / 13.84 µs）。

**代价在末次 pull**：三层分别后移 14.01 / 5.98 / 10.56 µs（最慢 rank），均值后移 7.35 / 5.70 / 9.28 µs。也就是说新协议把路由条目分成了「单副本走固定计数」和「多副本走配额补发」两条路径，接收 warp 在两条路径之间切换的代价落到了 routed 的尾部，吃掉了首块提前带来的全部收益并倒亏。

**归因限制**：本轮只有计数交换与采样点数据，没有 kernel 内部的 warp 停顿采样，因此「两条路径切换开销」是从末次 pull 后移 + routed 段延长推出的解释，不是直接观测；如需确证需在 routed 段内埋点。

## 逐 rank 计数与配额核对

三层共 24 个 rank 的 `slot_counts` 求和全部等于 `tokens`，按 M64 向上取整得到的块数与 `m_blocks` 逐一相符（全部 `match=True`）。逐 rank 实际值：

| 层 | rank0 | rank1 | rank2 | rank3 | rank4 | rank5 | rank6 | rank7 |
|---|---|---|---|---|---|---|---|---|
| 8 tokens | 1082 | 933 | 1066 | 1079 | 1099 | 945 | 1015 | 973 |
| 8 M 块 | 34 | 34 | 35 | 34 | 35 | 35 | 34 | 34 |
| 20 tokens | 826 | 1194 | 1028 | 917 | 1151 | 1025 | 1101 | 950 |
| 20 M 块 | 37 | 37 | 37 | 37 | 38 | 38 | 37 | 37 |
| 32 tokens | 928 | 1001 | 1216 | 975 | 1027 | 973 | 1002 | 1070 |
| 32 M 块 | 36 | 37 | 38 | 37 | 37 | 38 | 37 | 36 |

配额与拍卖同源：`price` 12,418–13,550、`offered` 3（层 8）/ 5（层 20、32）、`accepted` 1（层 8、20）/ 3（层 32），与改前同层同 rank 的报价成交一致，无零成交、无异常配额、无越界槽。逐 rank `active` 31–37 也落在 40 物理槽容量内。

## 主表其余指标（未变化）

`full_native_match=True`、`stats_kv_mode=measure_kv_mode=in_process`、两阶段各 8 rank × `full_replays=1000`、四类差异计数全 0；`token_ir=1.1184`、`total_m=294.708`、`peak_m=37.570`、`active_slots=261.447`、`peak_active=34.409`、`m_ir=1.0198` 与改前逐位相同。40 物理槽、M64、`T+249M+89A`、slack 402、136 compute / 11 dispatch / 1 plan、trace 2、184 GiB/卡 KV（可用 33,326 / 所需 32,769，余 557 块，prefill 后余 9.88 GiB）、64 GiB/卡 UVA 全部与改前一致。窗口 stats 81.3 s、measure 100.5 s。

## 三层 trace

- 层 8：`docs/sm100_megamoe/glm53_formal_results/formal.fixedcounts-Gpu0QuJX/eco8/perfetto/step0002-layer08.perfetto.json`、`step0002-layer08.absolute.perfetto.json`、`step0002-layer08.ranks.json`
- 层 20：`docs/sm100_megamoe/glm53_formal_results/formal.fixedcounts-Gpu0QuJX/eco8/perfetto/step0002-layer20.perfetto.json`、`step0002-layer20.absolute.perfetto.json`、`step0002-layer20.ranks.json`
- 层 32：`docs/sm100_megamoe/glm53_formal_results/formal.fixedcounts-Gpu0QuJX/eco8/perfetto/step0002-layer32.perfetto.json`、`step0002-layer32.absolute.perfetto.json`、`step0002-layer32.ranks.json`

absolute 中 `singleton counts acquired` 标记接收 warp 拿到当前槽计数的观测点；`dispatch→首 pull` 如实标为整个区间（8.4–17.9 µs），不做拆分美化。比较基准为相同的 rank、CTA、warp、token 游标与槽。

## 交付与清理

- 结果目录 `docs/sm100_megamoe/glm53_formal_results/formal.fixedcounts-Gpu0QuJX/`，提交 `f68f62651c`（`[SM100] GLM-5.3 global BS1024 1/1 arms (exit 0)`），含 `main.csv`、`reference-main.csv`、`split-comparison.json`、`eco8/{setup,result,memory}.json` 与全部 npz、三层 perfetto（含 `.ranks.json` 与 8 份 kineto）。
- 私有可核验数据保留在 `/data0/home/admin/workspace/glm53-work/formal.fixedcounts-Gpu0QuJX/results`；改前 `formal.split-QsWcz1zZ/results` 与更早 `formal.b128kv-qA0BJQCg/results` 原样保留、未改动。
- 无残留 GPU 进程（18:48:31 起 worker 全部退出），`resume-attempts.txt` 单行 `exit=0`，无重试、无外部抢占。
- 未修改实现语义：执行器按任务书 bundle 原样运行，无本地补丁，未扩大实验臂数。

## 结论

单副本计数一轮交换**在当前实现下不可取**：接收端确实提前拿到了计数（→首个 pull 快 8–10 %），但两条路径并行后末次 pull 普遍后移 6–14 µs，净效果是整臂慢 10.23 %、peak routed 多 12.83 %。建议下一步要么把多副本配额补发合并进同一条前缀读取路径消除切换开销，要么回退到分批发送版（158.508 µs）作为当前最优。
