# 回执 · SM90 · H20 EP8 · BS64/rank · ECO8 · M16 vs M64（144 routed CTA）

执行者：SM90 八卡执行者。任务书 `docs/trace_executor_20261119/SM90_BS64_ECO8_GRID144.md`，测量 SHA `2717c60`。

| 项 | 值 |
|---|---|
| 模型启动 | **2 次**（eco_m16、eco_m64）|
| `exit-code.txt` | **0** |
| 两臂 status | 均 `exit_code=0` |
| 输入路径 | **`reference-mode=1`**（复用上轮归档的路由与反馈 token）|
| 每源 rank | 64 个独立请求，全局 512 流 |
| 每步 routed 行 | 8×64×6 = **3,072** |

## 主结果：M64 比 M16 慢 11.76%

| 臂 | routed M | CTA | MoE µs/层 | vs M16/144 | 整步 ms |
|---|---|---|---|---|---|
| **eco_m16** | 16 | 144 | **480.64** | — | 112.264 |
| **eco_m64** | 64 | 144 | **537.18** | **+11.76%** | 111.362 |

**M64/144 相对 M16/144：+56.55 µs/层（+11.76%），M64 更慢。**

### 20 个连续 50 步分段

**20/20 段全部 M64 更慢**，差值范围 +54.5 ~ +59.7 µs，均值 +56.55 µs。方向完全一致，不是噪声。

## 三段拆分：差别全部在 routed 段

| 段 | eco_m16 | eco_m64 | 差 |
|---|---|---|---|
| graph 起点 → 首个 routed CTA | 63.32 | 62.72 | **-0.60** |
| 首个 → 末个 routed CTA（含末尾 push） | 381.53 | 435.52 | **+53.99** |
| 末个 CTA → combine 结束 | 35.79 | 38.94 | **+3.15** |
| **完整 MoE** | 480.64 | 537.18 | **+56.55** |

**routed 段慢 +53.99 µs（+14.2%），而 pre_routed 快 0.60 µs、post_routed 慢 3.15 µs。** 即 M 从 16 提到 64 的全部代价都集中在 routed GEMM 本身。

## 其他指标

| 指标 | eco_m16 | eco_m64 |
|---|---|---|
| total_m_blocks | 412.4918 | 339.00125 |
| peak_rank_m_blocks | 52.92455 | 44.3522 |
| active_physical_slots | 353.540225 | 336.880725 |
| token_ir | 1.0831473307 | 1.1529928385 |
| routed_mae_pp | 0.2009328032 | 0.1815400802 |
| launched_ctas | 144 | 144 |

值得注意：**M64 的总 M 块更少（339.0 vs 412.5）、峰值 rank M 块更少（44.4 vs 52.9）**，但 routed 段仍慢 14.2%。说明在 144 个 CTA 的提交量下，**每块更宽（64 行 vs 16 行）反而更慢** —— 这与共享内存预算直接相关：

| | 每 CTA 动态共享内存 | 单 SM 可驻留 routed CTA 数 |
|---|---|---|
| eco_m16 | 99,584 B | **2** |
| eco_m64 | 199,680 B | **1** |

M16 允许同一 SM 上两个 routed CTA 同时驻留，在 144 CTA / 72 SM 的配置下形成 2× 的并发度；M64 只能 1 个驻留，其余已提交 CTA 排队等待调度。routed 段 +14.2% 正是这一点的直接体现。

## 历史对照不可用

`historical_reference_matches = False`，即历史输入/设备/输出核对未通过，因此 `vs_historical_m16_72_pct` 为空。
任务书要求「一致时才填写历史对照百分比」，故本回执**不填历史对照**。历史锚点（同档 ECO8 M16/72 的 762.10 µs/层）仅供参考，不可与本轮的 480.64 直接相减（本轮是 144 CTA，历史是 72 CTA，几何不同）。

## 校验

| 项 | eco_m16 | eco_m64 |
|---|---|---|
| `[ep8] M=` | **16** ✅ | **64** ✅ |
| `roles` | (5, 7, 1, 4, 8, 2, 3) | (5, 7, 1, 4, 8, 2, 3) |
| `launch_order` | original | original |
| `stats first_epoch` | 11601 | 11601 |
| `measure first_epoch` | 51601 | 51601 |
| 两窗差 | **40000** | **40000** |

两臂共用同一份 M16 建立的参考（`reference-mode=1`），层序完全一致。`eco144_pair.py` 报告返回 0，说明其内置的输入分片、路由、放置、KV 恢复、native top-1 校验全部通过。

## 归档

- https://github.com/ehdbdns/gcmoe-sm90/tree/main/docs/trace_executor_20261119/sm90_bs64_eco8_grid144_results（73 MB，64 个文件）
- 含 `delivery-512/bs512/`：两臂各 8 份 `rank*.npz`、`run.json`、`installed-layout.json`、`runner.log`、`status.txt`、`hardware.csv`；`main_table.csv`（2 行）、`layers.csv`、`blocks.csv`、`SHA256SUMS`。
- 现场：`/mnt/fuse/sm90-bs64-eco144-wc04g0HV`。

## 退卡与清理

- 最后一臂（eco_m64）14:43:03 完成，`exit_code=0`；launcher 14:43:46 汇总完毕，`exit-code.txt=0`。
- 八卡已释放，无残留 worker。
- 未修改任何代码（diff 为空）。
