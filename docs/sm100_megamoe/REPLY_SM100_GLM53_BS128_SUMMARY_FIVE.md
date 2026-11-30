# SM100 · B300 · GLM‑5.3 EP8 · 每卡 BS128 五臂主表 · 回执

**状态：五臂全部跑完、退出码均为 `0`、八卡 23:35:22 释放；但汇总阶段整体 `exit=1`，`main.csv` 未生成。首个错误是汇总自检 `glm53_matrix.py:674 ValueError: invalid routed cost or timestamp span`：`eco8_upstream` 的 600,000 个采样中有 15 个 routed 时间戳略微超过本层 span。按任务书“其他错误按原样回执”处理，未改代码。以下 Δ 值由各臂 `result.json` 与 `measure-rank*.npz` 用同一公式离线重算。**

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_BS128_SUMMARY_FIVE.md`（`f68fbd7f92`） |
| 执行器 revision | `90882a36093167c3e66a176bd3e903593d3bc320`（bundle `0805df6d`，sha256 `b02dcf62…41c7a2` 已核） |
| 作业目录 | `/data0/home/admin/workspace/glm53-work/formal.b128-YT5jats8` |
| 结果目录 | `docs/sm100_megamoe/glm53_formal_results/formal.b128-YT5jats8/`（提交 `89478ed2c1`，部分发布） |
| 整体退出码 | **`1`**（汇总自检）；五臂各自 `exit=0` |
| trace | **trace 1 全程**，摘要时钟，事件容量 0，无 Kineto / Perfetto / 采样回放 |
| 卡序 | `729ae225 / 7828517a / 66f969b7 / ab5631f5 / 93beb6fd / 3152a86b / d50fd3e5 / 6ad27e1f`（rank 0…7） |

## 一、五臂主表（同批，原生臂为分母）

BS128/rank，全局 1,024 流，top‑8，M64，每卡 184 GiB KV，计时边界为 combine 数学 warp 退出。

| 顺序 | 臂 | 冗余槽 / 物理槽 | MoE µs/层 | 对 vanilla | 对 rr | 对 rr8 | token IR | 总 M | 峰 M | 激活槽 / 峰 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `vanilla` | 0 / 32 | **155.063** | 0 | −1.30 % | −7.44 % | 1.3313 | 294.7 | 41.72 | 254.1 / 32.00 |
| 2 | `rr` | 1 / 33 | 157.082 | +1.30 % | 0 | −6.23 % | 1.0778 | 298.4 | 39.15 | 262.1 / 33.00 |
| 3 | `rr8` | 8 / 40 | 167.534 | +8.04 % | +6.64 % | 0 | 1.0623 | 340.0 | 43.98 | 318.1 / 40.00 |
| 4 | `eco8_upstream` | 8 / 40 | **149.635** | **−3.50 %** | −4.74 % | −10.68 % | 1.1141 | 294.7 | 37.29 | 268.6 / 35.35 |
| 5 | `eco8_combine` | 8 / 40 | 149.778 | −3.41 % | −4.65 % | −10.60 % | 1.1139 | 294.7 | 37.40 | 260.9 / 34.29 |

带符号差值（µs）：`rr − vanilla = +2.019`、`rr8 − vanilla = +12.471`、`eco8_upstream − vanilla = −5.428`、`eco8_combine − vanilla = −5.285`；`eco8_combine − eco8_upstream = +0.143`（+0.096 %）。

采购与预测：

| 臂 | 系数 | routed MAE (pp) | 报价 / 成交 / 零成交 |
|---|---|---:|---|
| `eco8_upstream` | `T+260M+111A`（M64） | 0.25652 | 不适用（Hydro 水位均衡，逐槽 quota=`counts` 已核对一致） |
| `eco8_combine` | `T+249M+89A`，slack 402 | 0.14115 | 311,734 / 177,938 / 1,207（成交 57.08 %） |

其余字段：两 ECO 臂 `total_m=294.7`、`peak_m≈37.3`，与 vanilla 相同，说明二者的放置未改变总 M 块；`rr8` 因 40 槽把 `total_m` 抬到 340.0，反而更慢。

## 二、实际 trace 与配置

- 五臂 `trace_level=1`；`slots` 分别为 32 / 33 / 40 / 40 / 40；`block_m=64`；`max_num_seqs=1024`、`max_num_batched_tokens=2048`、`kv_cache_memory_bytes=197568495616`（184 GiB）、`cudagraph_capture_sizes=[1024]`、`cpu_offload_gb=64`。
- `eco8_upstream` 采用 Natureal `64a95643` 的 self-route、Hydro、dispatch 内 plan、按写入方就绪读取的 combine；`eco8_combine` 采用自研分段推 source index、独立 plan、两笔峰值修正、shared L1 描述符预取与 writer-aware combine。
- 四消费臂共用同一 `placement-extra8.npy`；`rr` 用 `placement-extra1.npy`；均由本批原生统计生成。

## 三、首个错误与放卡

- **首个错误**：五臂测量结束后，reduce 阶段 `glm53_matrix.py:674` 抛 `ValueError: invalid routed cost or timestamp span`。离线复算定位为 `eco8_upstream` 触发 `SUMMARY_FIVE and np.any(routed > span)`：`routed>span` 共 **15 / 600,000**（2.5×10⁻⁵），`routed<=0` 为 0；`eco8_combine` 两项均为 0。属于上游两笔时间戳的边界抖动，不是路由或计时缺失。
- **失败影响**：`main.csv`、`pair-phases.json` 未生成；各臂 `result.json`、`setup.json`、`memory.json`、8 个 `measure-rank*.npz` 均已落盘并发布。上表数值由这些原始文件重算，与本批实测同源。
- **放卡记录**：`22:48:53 released vanilla`、`23:00:09 released rr`、`23:11:54 released rr8`、`23:23:17 released eco8_upstream`、`23:35:22 released eco8_combine`；之后八卡每卡 5–12 MiB、0 %、无计算进程。`resume-attempts.txt` 五臂均 `retry=0 exit=0`，无编译补丁。

## 四、结论

BS128 下两个 ECO8 臂都明显优于原生（−3.4…−3.5 %），且自研 combine 与上游 Natureal 基本持平（仅 +0.14 µs，+0.10 %）。冗余 8 槽在 RR 上纯亏（+8.0 %），价值只在 ECO 的放置与拍卖里体现。汇总脚本的 15 个越界时间戳需要任务书作者裁决是否放宽该自检，再重生成 `main.csv`。
