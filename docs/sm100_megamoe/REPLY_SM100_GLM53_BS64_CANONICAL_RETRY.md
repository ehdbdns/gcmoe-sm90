# SM100 · B300 · GLM‑5.3 EP8 · BS64/rank · canonical 主副本索引补跑 · 回执

**状态：`exit=0`，2/2 臂齐全，八卡 19:01:43 释放。候选臂 `eco8_canonical` 实测 **146.1466 µs/层**，比同批控制臂 `eco8` 的 145.9446 慢 **0.2021 µs（+0.138 %）**，20 / 20 窗口全部更慢。上次的编译错误已由任务书作者修好，本次一次通过。**

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_BS64_CANONICAL_RETRY.md`（`c0991cd94f`） |
| 执行器 revision | `2c8f18e7c60466287537db07cffd75fc3ff444bb`（bundle `64ccf937`，sha256 `f44d3d38…e2832c` 已核） |
| 控制臂来源 | `formal.b64-0RI5xmbt/results`（`canonical-control.json`：`reused_arm=eco8`，`revision=cffd495e7e`） |
| `resume-attempts.txt` | 仅 `arm=eco8_canonical extra=8 retry=0 exit=0` |
| 退出码 | **`0`** |
| 作业目录 | `/data0/home/admin/workspace/glm53-work/formal.b64-FCzbtyEK` |
| 结果目录 | `docs/sm100_megamoe/glm53_formal_results/formal.b64-FCzbtyEK/`（提交 `4403b16dbf`） |
| 八卡窗口 | 18:52:12 准入 → 18:52:58 独占启动 → 19:01:43 释放 |

## 一、两臂主表（同批，控制臂为分母）

| 指标 | `eco8`（控制） | `eco8_canonical`（候选） | 差 | 变化 |
|---|---:|---:|---:|---:|
| **完整 MoE** | **145.9446** | **146.1466** | **+0.2021 µs** | **+0.1384 %** |
| 慢 rank dispatch→首 pull | 15.8226 | 16.4427 | +0.6201 | +3.92 % |
| 慢 rank 图起点→首 routed CTA | 22.3881 | 23.0178 | +0.6298 | +2.81 % |
| 慢 rank routed 跨度 | 110.3289 | 109.9553 | −0.3736 | −0.34 % |
| 慢 rank combine 尾段 | 13.2276 | 13.1735 | −0.0541 | −0.41 % |
| 八卡 routed 峰值 | 113.7070 | 112.9064 | −0.8006 | −0.70 % |
| plan 八卡均值 | 29.5136 | 35.5032 | **+5.9896** | **+20.3 %** |

**结论：净负收益 0.138 %。** 结构与上一轮 self-route 完全一致——routed 中段（−0.37）、尾段（−0.05）、峰值（−0.80）都略好，但入口多付 0.62 µs（dispatch→首 pull）和 0.63 µs（图起点→首 routed），同时 plan 均值多花 5.99 µs，倒挂后合计 +0.20 µs。

20 组 × 50 步窗口：**候选更快 0 / 20**，逐窗差 +0.148…+0.239 µs，离散仅 0.09 µs。

| 组 | 差 | 组 | 差 | 组 | 差 | 组 | 差 |
|---|---:|---|---:|---|---:|---|---:|
| 1 | +0.214 | 6 | +0.210 | 11 | +0.185 | 16 | +0.197 |
| 2 | +0.211 | 7 | +0.148 | 12 | +0.216 | 17 | +0.198 |
| 3 | +0.192 | 8 | +0.218 | 13 | +0.210 | 18 | +0.233 |
| 4 | +0.167 | 9 | +0.162 | 14 | +0.215 | 19 | +0.239 |
| 5 | +0.183 | 10 | +0.192 | 15 | +0.215 | 20 | +0.237 |

两臂计数与拍卖逐位一致：`offered=2,988,312`、`accepted=1,873,152`、`accept=62.683 %`、`zero_accept_calls=2,424`、`first_moves=60,906`、`second_scans=53,770`、`second_moves=30,870`；`total_m=290.318`、`peak_m=36.920`、`active_slots=257.272`、`token_ir=1.1276`、`m_ir=1.0173` 完全相同，说明两臂路由与配额语义等价。

质量差异只在调度侧：候选 `routed_mae_pp=0.1101`（控制 0.1138，**−3.3 %**）、`routed_top2_pct=58.535 %`（控制 57.574 %，**+0.96 pp**）、`routed_slowest_gap_us=1.209`（控制 1.257，**−3.8 %**）。即候选臂的负载预测更准，但没转化成时间收益。

配置：两臂均 `slots=40`、`block_m=32`、`trace_level=2`、角色 `[[1,0,11],[2,1,136],[4,0,1],[3,1,64]]`、`streams-per-rank=64`（全局 512）、`segment_steps=2000`、`kv_mode=in_process`、`min_spare_kv_blocks=1002`、`min_free_gib_after_prefill=54.504`。控制臂八 rank `self_route_active=false`，候选臂八 rank 均为 `true`，两臂 `shared_prefetch_active=true`、`start_policy=independent_roots_shared_l1_descriptor_prefetch`。

## 二、canonical 索引语义（第 8/20/32 层，24 个 rank 样本）

| 层 | 本地扫描耗时 min / 均值 / max (µs) | 跨 rank 读主副本索引的 pull 数 | 首次单副本 pull − 配额发布 (µs) |
|---|---|---:|---:|
| 8 | 8.832 / 10.920 / 13.440 | 809 | −23.552 … −14.016 |
| 20 | 8.320 / 12.290 / 15.936 | 1,381 | −28.480 … −15.808 |
| 32 | 7.232 / 10.740 / 12.640 | 1,328 | −19.840 … −14.176 |

三层合计 **3,518 次**跨 rank 主副本索引读取。**24/24 个样本的首次单副本 pull 都早于配额发布**（全部为负值），即单副本在配额之前就能拉激活，调度语义符合任务书预期——这也是入口能省下等待、却把成本转嫁给 plan 的原因。末个本地扫描 CTA 的发布时间允许与 pull 重叠，故未单列。

## 三、图与证据

- 第 8 层四张图已随结果发布到提交 `4403b16dbf`：
  - `eco8`：`docs/sm100_megamoe/glm53_formal_results/formal.b64-FCzbtyEK/eco8/perfetto/step0002-layer08.perfetto.json`、`.../step0002-layer08.absolute.perfetto.json`
  - `eco8_canonical`：`docs/sm100_megamoe/glm53_formal_results/formal.b64-FCzbtyEK/eco8_canonical/perfetto/step0002-layer08.perfetto.json`、`.../step0002-layer08.absolute.perfetto.json`
- 第 20、32 层同名文件同时发布；每层每 rank 的 `step0002-layer{08,20,32}-rank{0..7}.npz`（token / M 块 / 槽计数 / quota / pull 时间戳）齐全。
- 自动归档包含 `main.csv`、`pair-phases.json`、`canonical-pair.json`、两臂 `result.json` / `setup.json` / `memory.json`、`canonical-control.json`、`gpu-admission.csv`、`resume-attempts.txt`、`revision`、`receipt.json`。

## 四、八卡与清理

- 准入两次确认八卡 `compute_pids=[]`、`handles=[]`、利用率 0、显存 ≤12 MiB，18:52:58 独占启动，19:01:43 释放。
- 释放后查询：八卡 5–12 MiB、利用率 0 %，无本任务残留 GPU 进程。
- 复用共享 DeepGEMM / Triton / vLLM / eco 缓存；控制臂原始数据（`formal.b64-0RI5xmbt`）原样保留，未改动。

## 五、结论

canonical 主副本索引臂在同一批测量上比分段推索引慢 **0.138 %**；两轮独立实验（self-route +1.545 %、canonical +0.138 %）方向一致，**当前 BS64/rank 最优仍是分段推索引的 `eco8`：145.945 µs/层（历史归档 145.847）**。canonical 的收益点在调度质量（MAE、top-2、最慢 rank 差均改善约 3 %），代价点是 plan 均值 +20.3 % 与入口 +0.62 µs；若要继续这一方向，应优先压缩 plan 的扫描/发布路径，而不是再改 pull 时机。
