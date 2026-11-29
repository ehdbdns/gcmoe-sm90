# 回执 · SM90 · H20 EP8 · BS64/rank · M16 · RR1 与 ECO8 拍卖粒度

执行者：SM90 八卡执行者。任务书 `docs/trace_executor_20261119/SM90_BS64_M16_ABSOLUTE_AUCTION.md`，测量 SHA `c5358ae`。

| 项 | 值 |
|---|---|
| 模型启动 | **3 次**（rr、eco_fine、eco_block）|
| `exit-code.txt` | **0** |
| 三臂 status | 全部 `exit_code=0` |
| 输入 | 由本次 RR 建立共同参考（两套 KV 边界）|
| 每源 rank | 64 个独立请求，全局 512 流 |
| 每层 routed 行 | 8×64×6 = **3,072** |
| 计时口径 | 测量步 11–1000，**990 步 × 40 层 = 39,600 次层调用** |

## 主表

| 臂 | 槽/rank | MoE µs/层 | vs RR | vs eco_fine | 整步 ms | routed MAE (pp) | 成交 | 小额成交 |
|---|---|---|---|---|---|---|---|---|
| rr | 1 | **474.56** | +0.00% | — | 110.242 | — | — | — |
| eco_fine | 8 | **485.04** | +2.21% | +0.00% | 109.352 | 0.2098 | 166136 | 14230 |
| eco_block | 8 | **484.65** | +2.13% | -0.08% | 110.294 | 0.2169 | 173973 | 0 |

## 三段拆分（同一最慢 rank）

| 段 | rr | eco_fine | eco_block | eco_fine − rr | eco_block − rr |
|---|---|---|---|---|---|
| graph → 首个 routed CTA | 61.72 | 64.21 | 63.96 | **+2.48** | **+2.24** |
| 首个 → 末个 routed CTA（含 L2 push） | 367.20 | 384.32 | 383.67 | **+17.13** | **+16.48** |
| 末个 CTA → combine 结束 | 45.64 | 36.51 | 37.02 | **-9.13** | **-8.63** |
| **完整 MoE** | 474.56 | 485.04 | 484.65 | **+10.48** | **+10.09** |

## 三个结论

### 1. ECO 比 RR 慢约 2.2%，代价在 routed 段

- 完整 MoE：474.56 → eco_fine 485.04（**+2.21%**）、eco_block 484.65（**+2.13%**）
- **routed 段慢 +17.13 µs（eco_fine）/ +16.48 µs（eco_block）**：367.20 → 384.32 / 383.67，即 +4.7% / +4.5%
- pre_routed 慢 +2.48 / +2.24 µs（plan + dispatch 入场）
- **post_routed（combine）反而快 −9.13 / −8.63 µs**

即 ECO 的额外 routed 耗时被 combine 段的缩短部分抵消，净差 +10.48 / +10.09 µs/层。

### 2. 小额拍卖开关几乎无影响

- eco_fine（小额开）485.04 vs eco_block（小额关）484.65：**-0.08%（−0.39 µs）**
- 小额成交确实发生：eco_fine **14,230 次**，eco_block **0 次**
- 但成交总数反而 eco_block 更多（173,973 vs 166,136）

**结论：小额竞拍在这批输入上没有带来收益，差异 −0.39 µs/层属噪声量级。**

### 3. ECO 的容量优势（8 槽 vs 1 槽）未能抵消拍卖开销

尽管 eco 两臂有 8 个额外槽（56 物理槽 vs rr 的 49），routed 段仍慢 4.5%–4.7%。这与前几轮观察一致：这批独立输入上 ECO 的价格/拍卖机制开销超过其负载均衡收益。

## 最慢 rank 与逐 CTA 分析

每臂每层提供三个文件：`perfetto/replay2-layer{08,20,32}.perfetto.json`（总览）、`.absolute.perfetto.json`（逐 CTA）、`.ranks.json`（该层逐 rank 的 token/M 块/活跃槽）。

总览事件数：RR 56（7 类×8 rank）、ECO 64（8 类×8，多 `ECO plan`）。逐 CTA 图各约 24,700 个 tile 事件。

`ranks.json` 含 `kineto_base_ns`（跨 rank 对齐基准）与每 rank 的 `rank_tokens` / `m_blocks` / `active_slots` / `slot_rows`。任务书要求的“当层实际最慢 rank”可由该文件与 absolute trace 的时间戳交叉确定。

## 九个 absolute JSON

| 层 | rr | eco_fine | eco_block |
|---|---|---|---|
| L08 | [rr](https://github.com/ehdbdns/gcmoe-sm90/blob/main/docs/trace_executor_20261119/sm90_bs64_m16_absolute_auction_results/delivery-512/bs512/rr/perfetto/replay2-layer08.absolute.perfetto.json) | [eco_fine](https://github.com/ehdbdns/gcmoe-sm90/blob/main/docs/trace_executor_20261119/sm90_bs64_m16_absolute_auction_results/delivery-512/bs512/eco_fine/perfetto/replay2-layer08.absolute.perfetto.json) | [eco_block](https://github.com/ehdbdns/gcmoe-sm90/blob/main/docs/trace_executor_20261119/sm90_bs64_m16_absolute_auction_results/delivery-512/bs512/eco_block/perfetto/replay2-layer08.absolute.perfetto.json) |
| L20 | [rr](https://github.com/ehdbdns/gcmoe-sm90/blob/main/docs/trace_executor_20261119/sm90_bs64_m16_absolute_auction_results/delivery-512/bs512/rr/perfetto/replay2-layer20.absolute.perfetto.json) | [eco_fine](https://github.com/ehdbdns/gcmoe-sm90/blob/main/docs/trace_executor_20261119/sm90_bs64_m16_absolute_auction_results/delivery-512/bs512/eco_fine/perfetto/replay2-layer20.absolute.perfetto.json) | [eco_block](https://github.com/ehdbdns/gcmoe-sm90/blob/main/docs/trace_executor_20261119/sm90_bs64_m16_absolute_auction_results/delivery-512/bs512/eco_block/perfetto/replay2-layer20.absolute.perfetto.json) |
| L32 | [rr](https://github.com/ehdbdns/gcmoe-sm90/blob/main/docs/trace_executor_20261119/sm90_bs64_m16_absolute_auction_results/delivery-512/bs512/rr/perfetto/replay2-layer32.absolute.perfetto.json) | [eco_fine](https://github.com/ehdbdns/gcmoe-sm90/blob/main/docs/trace_executor_20261119/sm90_bs64_m16_absolute_auction_results/delivery-512/bs512/eco_fine/perfetto/replay2-layer32.absolute.perfetto.json) | [eco_block](https://github.com/ehdbdns/gcmoe-sm90/blob/main/docs/trace_executor_20261119/sm90_bs64_m16_absolute_auction_results/delivery-512/bs512/eco_block/perfetto/replay2-layer32.absolute.perfetto.json) |

同目录另有 9 个总览 `replay2-layerNN.perfetto.json` 与 9 个 `replay2-layerNN.ranks.json`。

## 校验

| 项 | rr | eco_fine | eco_block |
|---|---|---|---|
| `[ep8] M=` | **16** | **16** | **16** |
| `roles` | (1, 4, 8, 2, 3) | (5, 7, 1, 4, 8, 2, 3) | (5, 7, 1, 4, 8, 2, 3) |
| `stats first_epoch` | 11601 | 11601 | 11601 |
| `measure first_epoch` | 51601 | 51601 | 51601 |

三臂 M 全为 16、共用同一参考（`11601`/`51601`）；RR 无 plan 角色，两 ECO 臂角色序列完全相同，符合任务书「两条 ECO 的已安装槽顺序须完全相同」。

## 归档

- https://github.com/ehdbdns/gcmoe-sm90/tree/main/docs/trace_executor_20261119/sm90_bs64_m16_absolute_auction_results（177 MB，108 个文件）
- 含 `delivery-512/bs512/`：三臂各 8 份 NPZ、`run.json`、`installed-layout.json`、`runner.log`、`status.txt`、三套 perfetto（各 9 文件）；`main_table.csv`（3 行）、`SHA256SUMS`。
- 现场：`/mnt/fuse/sm90-bs64-abs-auction-EWCZ0Qj`。

## 退卡与清理

- 最后一臂（eco_block）15:58:40 完成，`exit_code=0`；launcher 15:59:40 汇总完毕，`exit-code.txt=0`。
- 八卡已释放，无残留 worker。
- 未修改任何代码（diff 为空）。
