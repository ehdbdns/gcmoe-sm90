# SM100 · B300 · GLM‑5.3 EP8 · BS64/rank · 隔离端口双臂（writer-aware combine / fused dispatch-plan）· 回执

**状态：`exit=0`，2/2 臂齐全，八卡 21:30:14 释放。`eco8_combine` 实测 **145.4461 µs/层**，比历史最快 ECO8 `formal.b64-fjrShEpV` 的 **145.8467** 快 **0.4006 µs（−0.2747 %）**，20 / 20 个窗口全部更快；`eco8_fused_plan` 为 **147.2731 µs**，慢 **1.4264 µs（+0.9780 %）**，0 / 20 窗口更快。**

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_BS64_ISOLATED_PORTS.md`（`9e27d7d574`） |
| 执行器 revision | `a566e48730746d78fb029a20c7e150680efc4f86`（bundle blob `1ebb7b99…`，sha256 `d228c88c7c9a0f80278ff1baf60ed30695a99e817105d4cf130fa22d42b00fb5` 已核） |
| 启动策略 | `independent_roots_shared_l1_descriptor_prefetch` |
| 退出码 | `eco8_combine=0`，`eco8_fused_plan=0`，整体 `0` |
| 作业目录 | `/data0/home/admin/workspace/glm53-work/formal.b64-iHOi0tOf` |
| 结果目录 | `docs/sm100_megamoe/glm53_formal_results/formal.b64-iHOi0tOf/`（提交 `5dc08e1837`） |
| 八卡窗口 | 21:12:23 准入（八卡 `busy=0`）→ 21:12:29 `eco8_combine` 独占启动 → 21:21:14 释放；21:21:39 重新准入 → 21:21:45 `eco8_fused_plan` 启动 → 21:30:14 释放 |
| 卡序 | `729ae225 / 7828517a / 66f969b7 / ab5631f5 / 93beb6fd / 3152a86b / d50fd3e5 / 6ad27e1f`（rank 0…7，与历史一致） |

## 一、每 rank 实际角色（两臂八 rank 完全一致）

| 臂 | rank 0–7 角色 | `slots` | `block_m` | `eager_combine` | `fused_dispatch` | `shared_prefetch_active` |
|---|---|---|---|---|---|---|
| `eco8_combine` | `[[1,0,11],[2,1,136],[4,0,1],[3,1,64]]` | 40 | 32 | `true` | `false` | `true` |
| `eco8_fused_plan` | `[[1,0,12],[2,1,136],[3,1,64]]` | 40 | 32 | `false` | `true` | `true` |

融合臂的 plan 时间戳位于 role 1 内：`dispatch_before_plan_pct=100.0`、`first_shared_mma_before_plan_pct=52.076`，即全部 dispatch CTA 先于 plan 起点。两臂 `trace_level=2`、`streams-per-rank=64`（全局 512）、`segment_steps=2000`、`kv_mode=in_process`、`min_spare_kv_blocks=1002`、`min_free_gib_after_prefill≈54.5`。

## 二、完整 MoE 与分项（历史为不同批次，仅作背景分母）

历史对照 `formal.b64-fjrShEpV/results`（ECO8，145.84668544 µs）是 11 月 29 日另一批次的独占运行，不是同批控制；两臂各自与它比较。

| 指标 (µs) | 历史 ECO8 | `eco8_combine` | 差 | `eco8_fused_plan` | 差 |
|---|---:|---:|---:|---:|---:|
| **完整 MoE** | **145.8467** | **145.4461** | **−0.4006（−0.2747 %）** | **147.2731** | **+1.4264（+0.9780 %）** |
| 慢 rank dispatch→首 pull | 15.3945 | 15.4230 | +0.0284 | 18.0045 | +2.6100 |
| 慢 rank 图起点→首 routed CTA | 22.2888 | 21.9821 | −0.3067 | 25.3534 | +3.0645 |
| 慢 rank routed 跨度 | 110.4170 | 110.4792 | +0.0621 | 109.6832 | −0.7338 |
| 慢 rank combine 尾段 | 13.1408 | 12.9848 | −0.1560 | 12.2366 | −0.9043 |
| 八卡 routed 峰值 | 113.6463 | 113.7591 | +0.1128 | 111.8281 | −1.8182 |
| plan 八卡均值 | 29.1151 | 29.7750 | +0.6599 | 30.0367 | +0.9216 |

| 计数 | 历史 ECO8 | `eco8_combine` | `eco8_fused_plan` |
|---|---:|---:|---:|
| token IR | 1.12764 | 1.12764 | 1.12764 |
| 总 M 块 / 峰 M 块 | 290.318 / 36.920 | 290.318 / 36.920 | 290.318 / 36.920 |
| 激活槽 / 峰激活 | 257.272 / 33.823 | 257.272 / 33.823 | 257.272 / 33.823 |
| 拍卖 offered / accepted / zero | 373539 / 234144 / 303 | 同左 | 同左 |
| accept | 62.6826 % | 62.6826 % | 62.6826 % |
| routed 预测误差 `routed_mae_pp` | 0.11140 | 0.11282 | 0.07597 |
| `routed_top2_pct` / 最慢 gap (µs) | — | 58.309 / 1.174 | 69.401 / 0.559 |

全部计数字段逐位相同，说明两臂与历史的路由与配额语义等价；差异只在调度时序。`combine` 的 `routed_mae_pp` 与历史差 0.0014 pp（同一随机流下的正常探针抖动），拍卖统计完全一致。

## 三、20 × 50 步窗口（对照历史全 1000 步）

| 臂 | 更快窗口 | 逐窗 delta (µs) |
|---|---:|---|
| `eco8_combine` | **20 / 20** | −0.378, −0.433, −0.318, −0.446, −0.377, −0.420, −0.420, −0.382, −0.410, −0.447, −0.409, −0.368, −0.359, −0.397, −0.378, −0.419, −0.417, −0.437, −0.415, −0.383 |
| `eco8_fused_plan` | 0 / 20 | +1.549, +1.490, +1.530, +1.395, +1.456, +1.395, +1.418, +1.444, +1.393, +1.346, +1.411, +1.447, +1.450, +1.381, +1.366, +1.471, +1.407, +1.407, +1.386, +1.385 |

combine 的 20 个窗口全部落在 −0.32…−0.45 µs，与整段 −0.4006 一致，无漂移；融合臂 20 个窗口全部落在 +1.35…+1.55，同样稳定。

## 四、解释：combine 单项成立，融合 plan 不成立

- **combine 端到端成立。** 收益来自两处：首 routed CTA 提前 0.3067 µs（历史的分段推索引在 writer-aware TMA combine 下更早放行 routed），combine 尾段缩短 0.1560 µs（慢 rank 13.1408 → 12.9848）。代价是 routed 跨度 +0.0621 µs、峰值 +0.1128 µs、plan 均值 +0.6599 µs，合计后仍净赚 0.4006 µs。20/20 窗口全快且离散仅 0.13 µs，属真实收益而非噪声。
- **融合 plan 为净负。** routed 跨度（−0.7338）、峰值（−1.8182）、尾段（−0.9043）三项都更快，说明中段计算本身有改善；但入口多付：dispatch→首 pull +2.6100、图起点→首 routed +3.0645，即 12 个 CTA × 24 warp 的拍卖被压到最后一个 CTA 的 18 个 warp 后，routed 放行被推迟约 3 µs。plan 均值还多 0.9216 µs。窗口 delta 稳定在 +1.4 µs，倒挂无法用噪声解释。
- 结论：B300 上 **writer-aware combine 单项正确且比历史更快**，可由维护者继续 H20 移植；**fused dispatch-plan 不采纳**。

## 五、正确性证据

`sampled-pulls.json`：两臂第 8 / 20 / 32 层各 **4096** 条源坐标全部采到，与历史逐槽计数一致。

| 层 | `eco8_combine` 各 rank token | 各 rank M 块 |
|---|---|---|
| 8 | 478, 584, 533, 528, 494, 554, 453, 472 | 35, 35, 35, 35, 34, 35, 34, 35 |
| 20 | 457, 519, 495, 526, 546, 526, 477, 550 | 36, 36, 35, 35, 36, 35, 36, 36 |
| 32 | 519, 470, 502, 546, 509, 445, 542, 563 | 36, 37, 36, 36, 36, 36, 36, 37 |

`eco8_fused_plan` 第 8 / 20 / 32 层的 token 与 M 块逐 rank 完全相同。

**第 77 层三次单层回放（控制、控制、候选，不占正式窗口）**：两臂八 rank 全部 `routes_match=true`、`counts_match=true`、`plan_state_match=true`，BF16 `output_diff=[0,0]`，`nonfinite=[0,0,0]`，每 rank 393216 元素。详见两份 `port-output.json`。

## 六、GitHub 文件

结果根：`docs/sm100_megamoe/glm53_formal_results/formal.b64-iHOi0tOf/`

- 主表与对照：`main.csv`、`ports-comparison.json`、`pair-phases.json`、`sampled-pulls.json`
- 单层回放：`eco8_combine/port-output.json`、`eco8_fused_plan/port-output.json`
- Perfetto（replay 2，两臂各有 layer 08 / 20 / 32 的 kernel 与 absolute 两份）：
  - `eco8_combine/perfetto/step0002-layer08.perfetto.json`、`step0002-layer08.absolute.perfetto.json`
  - `eco8_combine/perfetto/step0002-layer20.perfetto.json`、`step0002-layer20.absolute.perfetto.json`
  - `eco8_combine/perfetto/step0002-layer32.perfetto.json`、`step0002-layer32.absolute.perfetto.json`
  - `eco8_fused_plan/perfetto/` 同名六份
- 准入与释放：`gpu-admission.csv`（21:12:23、21:12:29、21:21:39、21:21:45 四次八卡 `busy=0` 检查）、`resume-attempts.txt`

## 七、错误与释放

- **首个错误：无。** 两臂均一次通过，`resume-attempts.txt` 仅两行 `arm=eco8_combine … exit=0`、`arm=eco8_fused_plan … exit=0`，无重试、无编译补丁。
- **释放记录：** `21:21:14 released eco8_combine`、`21:30:14 released eco8_fused_plan`；21:30:14 后 `nvidia-smi` 八卡计算进程为空（每卡 5–12 MiB 显存，0 % 利用率）。
- 本批归档与共享缓存保留，未启动其他租户进程。
