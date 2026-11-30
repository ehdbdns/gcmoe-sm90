# SM100 · B300 · GLM‑5.3 · BS64/rank · Natureal 原版 ECO8（抓取前预实例化）· 回执

**状态：`exit=0`，1/1 臂完成，八卡 20:18:37 释放。上游原版 ECO8 实测 **138.0603 µs/层**，比历史 ECO8 的 145.8467 快 **−7.7863 µs（−5.339 %）**，20 / 20 窗口全部更快。预实例化修复生效，CUDA Graph 捕获一次通过。**

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_BS64_NATUREAL_ONE.md`（`02fd35a814`，重发版） |
| 执行器 revision | `ce527d6cc4efa8c3a5cd93b957fd6b52260fcc16`（bundle `c5ce6514`，sha256 `219c43b7…12fa5b60` 已核） |
| 上游内核提交 | Natureal `push-dispatch` @ `64a95643adb15c1cc921c3d7e3ee48f35a4072a3`（未改动） |
| `scheduled_arms` | `["eco8"]` |
| `complete_arms` | **`["eco8"]`** |
| `resume-attempts.txt` | 仅 `arm=eco8 extra=8 retry=0 exit=0` |
| 退出码 | **`0`** |
| 作业目录 | `/data0/home/admin/workspace/glm53-work/formal.b64-7YHXTDmP` |
| 结果目录 | `docs/sm100_megamoe/glm53_formal_results/formal.b64-7YHXTDmP/`（提交 `23b33f42f3`） |
| 八卡窗口 | 20:08:56 准入两次确认空闲 → 20:09:01 独占启动 → 20:18:37 释放 |

## 一、主结果（`upstream-comparison.json`）

| 指标 | 本臂（上游 64a9564） | 历史 `eco8`（`formal.b64-fjrShEpV`） | 差 | 变化 |
|---|---:|---:|---:|---:|
| **完整 MoE** | **138.0603** | **145.8467** | **−7.7863 µs** | **−5.339 %** |
| 对比同批 vanilla 151.2322 | — | — | −13.1719 | −8.710 % |
| 对比同批 EPLB1 149.0589 | — | — | −10.9986 | −7.379 % |

形态指标（本臂 / 历史同口径）：

| 指标 | 本臂 | 历史 `eco8` |
|---|---:|---:|
| token IR | 1.1178 | 1.1276 |
| 总 M 块 | 290.3183 | 290.3183 |
| 峰值 M 块 | 36.7275 | 36.9202 |
| M 块 IR | 1.0121 | 1.0173 |
| 总活跃槽 | 264.4596 | 257.2715 |
| 峰值活跃槽 | 34.9419 | 33.8235 |

**20 个 50 步窗口：20 / 20 更快**，逐窗差 −7.414…−8.078 µs，后段（窗口 17–20）差值扩大到约 −8.0 µs，未见收敛。

| 窗口 | 差 | 窗口 | 差 | 窗口 | 差 | 窗口 | 差 |
|---|---:|---|---:|---|---:|---|---:|
| 1 | −7.414 | 6 | −7.758 | 11 | −7.844 | 16 | −7.944 |
| 2 | −7.479 | 7 | −7.749 | 12 | −7.800 | 17 | −8.001 |
| 3 | −7.452 | 8 | −7.767 | 13 | −7.813 | 18 | −7.980 |
| 4 | −7.555 | 9 | −7.781 | 14 | −7.915 | 19 | −8.053 |
| 5 | −7.608 | 10 | −7.897 | 15 | −7.837 | 20 | −8.078 |

**口径说明：这是跨批次对照。** 本臂用上游 `LEAN_PROBE`，历史 `eco8` 用我们的 trace 2；两套埋点的采样位置与开销不同，差值中包含埋点差异。任务书要求按实报告，故此处不做埋点开销修正。方向与幅度（7.8 µs、5.3 %）远大于历史上同一臂重复测量的波动。

## 二、配置与捕获证据

- 八 rank `prepared_layers` = `captured_layers` = `[3 … 77]`，**75 / 75 层全部预实例化并在父图内捕获**，任务书的验收条件满足。
- `loaded_roles=[1,2,3]`（dispatch / compute / plan 三个上游角色），`dispatch_sms=12`、`compute_sms=136`，40 槽/rank、`block_m=32`。
- 上游计价单位 `unit=[32, 272, 117, 1, 6, 0, 1]`，即 `T + 272M + 117A`；日志确认紧凑 Hydro 路径命中 0/75 层，实际运行普通 Hydro，与任务书描述一致。
- `GC_MOE_ECO_INTERLEAVE=1`、`GC_MOE_ECO_R3_EAGER_TMA=1`、`GC_MOE_ECO_COMBINE_COPIES=1`、`GC_MOE_ROUTING_WARPS=24`、`GC_MOE_ECO_OWNER_GATE=1`。
- 两窗口各 **1,000 次 full graph replay**：`calls=75,000`（1,000 步 × 75 层），`stats_wall_s=50.6`、`measure_wall_s=63.1`；`start_policy=upstream_role_graph`、`segment_steps=2000`。
- GPU 卡序：`729ae225 / 7828517a / 66f969b7 / ab5631f5 / 93beb6fd / 3152a86b / d50fd3e5 / 6ad27e1f`（与历史同组八卡）。

## 三、第 8 / 20 / 32 层采样

程序核验所有正式调用每层合计 **4,096 条路由**；三层逐 rank token 与 M 块如下：

| 层 | 逐 rank token | 合计 | M 块（合计 / 逐 rank） |
|---|---|---:|---|
| 8 | 510 / 551 / 517 / 517 / 551 / 528 / 431 / 491 | **4,096** | 278 / 35,35,35,35,35,35,34,34 |
| 20 | 452 / 476 / 524 / 547 / 539 / 553 / 500 / 505 | **4,096** | 285 / 36,36,36,36,36,35,35,35 |
| 32 | 526 / 518 / 479 / 489 / 497 / 474 / 556 / 557 | **4,096** | 290 / 37,37,36,36,36,36,36,36 |

各层槽计数之和同样为 4,096（与 token 合计一致）。逐槽计数与逻辑专家对照见发布目录下 `step0002-layer{08,20,32}.ranks.json`（每 rank 含 `tokens`、`m_blocks`、40 槽 `slot_counts`）。

图文件（提交 `23b33f42f3`）：
- `docs/sm100_megamoe/glm53_formal_results/formal.b64-7YHXTDmP/eco8/perfetto/step0002-layer08.perfetto.json`
- `docs/sm100_megamoe/glm53_formal_results/formal.b64-7YHXTDmP/eco8/perfetto/step0002-layer08.ranks.json`
- 同目录 `step0002-layer20.*`、`step0002-layer32.*`

原始 Kineto 与八份 `upstream-rank{0..7}.npz` 保留在私有作业目录 `formal.b64-7YHXTDmP/results/eco8/`。

## 四、与上次失败的差异

上次在 `Capturing CUDA graphs (FULL)` 阶段因 `cuGraphInstantiate` 返回 `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (900)` 中止。本次执行器 `ce527d6cc4` 在抓取前，用每层真实权重、放置表、输出与统计地址为 75 层分别实例化上游子图（日志 `[Natureal] rank=N preinstantiated 75 layer graphs`，八 rank 均出现），抓取时只做挂接。`Capturing CUDA graphs (FULL): 100%|██████████| 1/1 [00:00<00:00, 1.84it/s]`，一次通过，未再有驱动错误。

## 五、清理

- 八卡 20:09:01 独占启动、20:18:37 释放；释放后查询 5–12 MiB、利用率 0 %，无本任务残留进程。
- 两次准入均 `compute_pids=[]`、`handles=[]`、利用率 0、显存 ≤12 MiB（`gpu-admission.csv`）。
- 上游 `gc_moe/` 源码未改动（`kernel_revision=64a95643…` 原值，`imported_from` 指向本次解出的 `upstream/gc_moe/__init__.py`）；共享 DeepGEMM / Triton / vLLM / eco 缓存与历史归档（`formal.b64-fjrShEpV`）原样保留。

## 六、结论

上游原版 ECO8 在 B300 BS64/rank 上跑到 **138.060 µs/层**，比我们目前最好的分段推索引 `eco8`（145.945 同批 / 145.847 历史）快 **7.8 µs、5.3 %**，且 20 个窗口无一例外。该实现同时把 token IR（1.1178 vs 1.1276）与峰值 M 块（36.73 vs 36.92）压得更低，代价是活跃槽更多（264.5 vs 257.3）。这是跨批次、跨埋点的对照，正式定论前建议在**同一批**内重测一次自有 `eco8` 与上游臂以消除埋点差异。
