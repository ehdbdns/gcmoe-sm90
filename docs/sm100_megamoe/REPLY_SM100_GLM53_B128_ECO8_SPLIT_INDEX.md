# SM100 · GLM-5.3 EP8 · BS128 ECO8 分两批发送 source index 回执

**状态：1/1 完成，`exit=0`。** 只新跑了一臂 `eco8`，改前对照是 `formal.b128kv-qA0BJQCg/eco8`，历史 RR1 仅用于给出相对位置。完整 MoE 从 **161.298 → 158.508 µs/层（−2.790 µs，−1.73 %）**；`sampled_source_indices_verified` 三层各 8,192 条全部通过，`workload_differences` 为空，`reference_native_match=True`。

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_B128_ECO8_SPLIT_INDEX.md`（`8ad51729cf`） |
| 执行器提交 | `678d587895dca3881e45c510acd1c1d8f0bf8aac`（bundle `7bc57ff6`，sha256 已核） |
| 结果目录 | `docs/sm100_megamoe/glm53_formal_results/formal.split-QsWcz1zZ/`（提交 `8cb4b71340`） |
| 机器 | `e01-cn-il24rbk1805`，八卡 UUID 与历史顺序一致 |
| 改前基线 | `/data0/home/admin/workspace/glm53-work/formal.b128kv-qA0BJQCg/results` |
| 本次作业目录 | `/data0/home/admin/workspace/glm53-work/formal.split-QsWcz1zZ` |
| 八卡释放 | 已释放，作业结束 17:37:48 释放锁，`nvidia-smi` 8 卡 compute-apps 为空、显存 5–12 MiB、利用率 0 % |

## 三臂对照

| 臂 | 完整 MoE µs/层 | 相对改前 | 相对 RR1 | 说明 |
|---|---:|---:|---:|---|
| 改前 ECO8 | 161.298 | — | +0.10 % | `formal.b128kv-qA0BJQCg`，进程内 KV |
| **改后 ECO8** | **158.508** | **−2.790 µs / −1.73 %** | **−1.63 %** | 本轮 split-index |
| 历史 RR1 | 161.132 | −5.93 %（vs 本轮 vanilla） | — | 仅作相对位置 |

改后 ECO8 比历史 RR1 快 2.624 µs/层（−1.63 %），比改前 ECO8 快 2.790 µs/层。改前的 ECO8 与 RR1 相差 +0.166 µs（ECO8 略慢 0.10 %），本轮把这 0.166 µs 的劣势翻成 2.624 µs 的优势。

## 最慢 rank 的分解（每步每层八 rank 取最大跨度，1,000 × 75 次均值）

| 指标 | 改前 | 改后 | 改后−改前 | 百分比 |
|---|---:|---:|---:|---:|
| 完整 MoE | 161.298 | 158.508 | −2.790 | −1.73 % |
| dispatch 进入到首个 pull（count exchange 口径） | 18.293 | 16.183 | **−2.110** | −11.5 % |
| graph 起点到首个 routed MMA | 25.164 | 22.980 | −2.184 | −8.68 % |
| 首至末 routed | 120.393 | 119.863 | −0.531 | −0.44 % |
| 末 routed 到 combine 结束 | 15.740 | 15.665 | −0.075 | −0.48 % |
| compute − dispatch | +0.027 | −0.007 | −0.034 | — |
| 首个 M 块 ready − 首个角色进入 | 4.563 | 4.520 | −0.043 | — |
| 首块 shared MMA − 首角色 | 3.487 | 3.429 | −0.058 | — |
| dispatch 早于 plan 的占比 | 47.259 % | 46.667 % | −0.59 pp | — |
| shared L1 与 dispatch/plan 重叠 | 11.334 | 11.306 | −0.028 | — |

**收益全部落在首块路径上**：−2.790 µs 里 −2.110 µs 是 dispatch→首个 pull 提前（单副本索引先发），−0.531 µs 是 routed 段缩短，尾段只让出 0.075 µs。`first_shared_mma_before_dispatch_pct` 从 0.086 % 降到 0.052 %，说明首块 shared MMA 更少地落在 dispatch 之后。

## 20 组 × 50 步完整 MoE（µs/层）

| 组 | 改前 | 改后 | 差 |
|---|---:|---:|---:|
| 1 | 160.23 | 157.42 | −2.81 |
| 2 | 160.20 | 157.35 | −2.85 |
| 3 | 160.39 | 157.56 | −2.83 |
| 4 | 160.60 | 157.78 | −2.82 |
| 5 | 160.77 | 157.97 | −2.80 |
| 6 | 160.85 | 158.04 | −2.81 |
| 7 | 161.01 | 158.17 | −2.84 |
| 8 | 161.06 | 158.36 | −2.70 |
| 9 | 161.12 | 158.33 | −2.79 |
| 10 | 161.24 | 158.52 | −2.72 |
| 11 | 161.36 | 158.63 | −2.73 |
| 12 | 161.52 | 158.79 | −2.73 |
| 13 | 161.57 | 158.80 | −2.77 |
| 14 | 161.61 | 158.86 | −2.75 |
| 15 | 161.71 | 158.95 | −2.76 |
| 16 | 161.93 | 159.13 | −2.80 |
| 17 | 162.06 | 159.32 | −2.74 |
| 18 | 162.19 | 159.29 | −2.90 |
| 19 | 162.16 | 159.36 | −2.80 |
| 20 | 162.38 | 159.53 | −2.85 |

20 组全部为负，区间 −2.70 至 −2.90 µs，没有一组出现回退；两组数据都呈单调上升（热漂移），斜率基本一致，说明提升是结构性的而非采样偏差。

## 采样层：分界在“首块提前”而非“尾段转移”

三层各 8 rank 的最慢值（µs）：

| 层 | 臂 | MoE | count exchange | 到首个 ready | 到首个 routed | 到末次 pull |
|---|---|---:|---:|---:|---:|---:|
| 8 | 改前 | 157.248 | 19.968 | 27.008 | 28.384 | 95.872 |
| 8 | 改后 | 154.016 | 16.992 | 23.520 | 24.448 | **97.216** |
| 20 | 改前 | 163.584 | 16.352 | 22.304 | 23.040 | 101.408 |
| 20 | 改后 | 163.712 | 19.488 | 24.864 | 25.984 | **106.336** |
| 32 | 改前 | 164.288 | 19.328 | 26.400 | 27.488 | 101.952 |
| 32 | 改后 | 162.336 | 16.832 | 24.064 | 25.376 | 101.696 |

改后新增三段（慢 rank / 均值）：`dispatch_to_singletons_sent_us` 5.22/3.97、5.22/3.74、5.44/4.42 µs；`graph_to_replica_push_begin_us` 35.65/24.82、35.65/27.38、32.96/27.13 µs；`graph_to_replica_push_end_us` 46.11/35.54、48.26/39.02、45.22/38.17 µs。三层副本补发最晚 46–48 µs 结束，早于末次 pull（97–106 µs），可与 pull 重叠。

- 层 8：首个 routed 慢 rank 28.38 → 24.45（−3.93 µs，−13.8 %），末次 pull 慢 rank 95.87 → 97.22（+1.35 µs，均值 89.34 → 91.45）。
- 层 20：首个 routed 慢 rank 23.04 → 25.98（**+2.94 µs**，均值 20.86 → 22.80），末次 pull 慢 rank 101.41 → 106.34（+4.93 µs，均值 87.31 → 92.66）——本层单 rank 上是退化。
- 层 32：首个 routed 慢 rank 27.49 → 25.38（−2.11 µs，−7.7 %），末次 pull 慢 rank 101.95 → 101.70（−0.25 µs，均值 88.51 → 90.89）。

**归因限制**：收益**不是**在每一层都成立。层 8 与 32 首块路径提前 7.7–13.8 %，层 20 单 rank 上首个 routed 与末次 pull 都后移，说明两层发送序列在该层与 shared/plan 时序不对齐。整臂 −2.790 µs 是 1,000 × 75 次聚合的结果，掩盖了层间差异；下结论时应看分组而不是单层。层 20 的 MoE 均值仍从 161.82 降到 160.56（快 1.26 µs），只有最慢 rank 从 163.58 变成 163.71（慢 0.13 µs），属层内 rank 抖动。

## 索引与一致性核对

- `sampled_source_indices_verified`：层 8 / 20 / 32 各 **8,192** 条，逐条核对 GPU 实际读取的源 rank、token/top-k 序号与目的槽的逻辑专家，全部通过。
- `workload_differences`：空列表。改前后计数、输出、拍卖均无差异。
- `reference_native_match`：`True`。请求/反馈 token 与历史 vanilla 一致。
- `main.csv`：`full_native_match=True`、`stats_kv_mode=measure_kv_mode=in_process`、两阶段各 8 rank × `full_replays=1000`；`raw_gate_id_diff`/`raw_gate_weight_diff`/`native_top1_diff`/`prefill_native_diff` 全 0。
- 负载与配置跟改前同源：40 物理槽、M64、`T+249M+89A`、slack 402、136 计算 SM、`roles` 为 dispatch 11 + plan 1（合计 12 通信 SM）、trace 2、184 GiB/卡 KV、64 GiB/卡 UVA。
- 容量：可用块 33,326 / 所需 32,769，余 557 块；prefill 后最小剩余显存 9.89 GiB，与改前一致。
- 窗口：stats 79.9 s、measure 99.9 s，两窗口共用同一进程的 GPU KV。

## 三层 trace 地址

- 层 8：`docs/sm100_megamoe/glm53_formal_results/formal.split-QsWcz1zZ/eco8/perfetto/step0002-layer08.perfetto.json`、`step0002-layer08.absolute.perfetto.json`、`step0002-layer08.ranks.json`
- 层 20：`docs/sm100_megamoe/glm53_formal_results/formal.split-QsWcz1zZ/eco8/perfetto/step0002-layer20.perfetto.json`、`step0002-layer20.absolute.perfetto.json`、`step0002-layer20.ranks.json`
- 层 32：`docs/sm100_megamoe/glm53_formal_results/formal.split-QsWcz1zZ/eco8/perfetto/step0002-layer32.perfetto.json`、`step0002-layer32.absolute.perfetto.json`、`step0002-layer32.ranks.json`

阶段图保留 count exchange、pull token、wait token、shared、routed GEMM、plan 与 combine，并单独给出两批索引（`singletons sent`、`replica push begin`、`replica push end`）；absolute 保留逐 CTA/warp 的 pull、M 块 ready、routed L1/L2 与 L2 push；`ranks.json` 含各 rank 的 token、M 块、活跃槽与拍卖指标。

## 交付与清理

- 结果目录 `docs/sm100_megamoe/glm53_formal_results/formal.split-QsWcz1zZ/`，提交 `8cb4b71340`（`[SM100] GLM-5.3 global BS1024 1/1 arms (exit 0)`），内含 `main.csv`、`reference-main.csv`、`split-comparison.json`、`eco8/{setup,result,memory}.json` 与全部 npz、三层 perfetto（含 8 份 kineto）等。
- 私有可核验数据保留在 `/data0/home/admin/workspace/glm53-work/formal.split-QsWcz1zZ/results`，历史 `formal.b128kv-qA0BJQCg/results` 原样保留、未改动。
- 本作业的 8 个 worker 进程已在 17:37:48 前退出（SIGTERM/SIGKILL 正常回收），未残留进程；`resume-attempts.txt` 单行 `exit=0`，无重试、无外部抢占。
- 未修改实现语义：执行器按任务书 bundle 原样运行，无本地补丁。
