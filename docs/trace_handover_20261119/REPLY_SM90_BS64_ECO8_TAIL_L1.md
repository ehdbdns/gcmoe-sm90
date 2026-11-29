# 回执 · SM90 · H20 EP8 · BS64/rank · ECO8 尾段 L1 领号优先

执行者：SM90 八卡执行者。任务书 `docs/trace_executor_20261119/SM90_BS64_ECO8_TAIL_L1.md`。

| 项 | 值 |
|---|---|
| 本次测量 SHA | `c8f47bcba11eea0d67aa66433e9b8b42320c5bf6` |
| 历史对照 SHA | `c5358ae17675d40fa9f89ad54ffaa0bdd44e2cbf`（上轮 eco_fine）|
| 模型启动 | **1 次**（仅 eco_fine）|
| `exit-code.txt` | **0** |
| 唯一实验变量 | `GC_MOE_SM90_TAIL_L1=1` ✅（run.json controls 已确认）|
| 输入复用 | `restore-kv.txt` 已写出；历史 replay 与 KV 均复用 |

## 主表（单行）

| 臂 | 槽/rank | 步数 | MoE µs/层 | 整步 ms | graph→首 CTA | 首→末 CTA | 末 CTA→combine | routed MAE (pp) | 成交 | 小额成交 |
|---|---|---|---|---|---|---|---|---|---|---|
| eco_fine | 8 | 990 | **463.78** | 108.758 | 64.10 | 367.99 | 31.68 | 0.1017 | 166136 | 14230 |

## 观察值（历史 → 本次）

**注意：`reference-check.json` 的 `complete_match=false`，唯一差异是 KV 字节哈希（prefill 与 measure 各 8 个 rank）。按任务书第 1 条「若重建 KV 或其他工作负载证据与历史不同……仅报告观察值，不填因果提速百分比」，下表只列观察值。**

| 段 | 历史 (c5358ae) | 本次 (c8f47bc) | 差值 | 变化 |
|---|---|---|---|---|
| **完整 MoE** | 485.04 | 463.78 | **-21.27** | -4.38% |
| graph → 首个 routed CTA | 64.21 | 64.10 | **-0.10** | -0.16% |
| 首个 → 末个 routed CTA | 384.32 | 367.99 | **-16.33** | -4.25% |
| 末个 CTA → combine | 36.51 | 31.68 | **-4.83** | -13.23% |
| 整步（ms） | 109.35 | 108.76 | **-0.59** | -0.54% |

`reference-check.json` 差异明细：

```json
{"complete_match": false, "historical_arm": "eco_fine", "differences": {"prefill_kv.sha256": [0, 1, 2, 3, 4, 5, 6, 7], "measure_kv.sha256": [0, 1, 2, 3, 4, 5, 6, 7]}}
```

即 `prefill_kv.sha256` 与 `measure_kv.sha256` 在 8 个 rank 上都不同，其余（路由 ID/权重、需求、放置、拍卖、native top-1）全部一致。任务书已注明「历史上独立作业使用相同路由时也出现过完整 KV 字节哈希不同」。

## 尾段空挡：核心观察

`tail.csv` 共 48 行（2 版 × 3 层 × 8 rank）。任务书要求“仅计前后都还有 tile 的内部空挡，已完工 CTA 不计”，脚本已按此统计：

| 指标 | 历史 before | 本次 after |
|---|---|---|
| 有 ≥10 µs 内部空挡的样本 | **24/24** | **2/24** |
| 空挡 CTA 总数 | **1591** | **2** |
| 最长空挡中位数 (µs) | **37.5** | **6.0** |
| 最长空挡范围 (µs) | 29 ~ 49 | 5 ~ 12 |

任务书给出的历史基准是「pull 后至少一个 CTA 有 ≥10 µs 内部空挡的样本为 RR 0/24、细粒度 ECO 24/24」。本回执的 **before 正是 24/24**（与任务书一致），**after 降到 2/24**。

## L20 rank 0 明细

| 字段 | before | after |
|---|---|---|
| routed_us | 383.936 | 368.8 |
| 末次 pull (µs) | 181 | 176 |
| 末次 L1 领号 (µs) | 371 | 265 |
| 末批 L2 发布 (µs) | 415 | 321 |
| pull→末次 L1 领号 (µs) | 190 | 89 |
| L2 发布跨度 (µs) | 242 | 146 |
| pull 与末 L1 领号之间的 L2 领号数 | 795 | 0 |
| 在工作 CTA 数 | 144 | 144 |
| ≥10 µs 空挡 CTA 数 | 86 | 1 |
| 最长空挡 (µs) | 40 | 12 |

**机制观察**：pull 之后到末次 L1 领号之间，历史有 **795 次 L2 领号插队**，把 L1 领号拖到 371 µs（pull 后 190 µs）；本次为 **0 次**，L1 领号提前到 265 µs（pull 后 89 µs），该 rank 的 ≥10 µs 空挡 CTA 从 86 降到 1。

## 三层实际最慢 rank

| 层 | before 最慢 rank | after 最慢 rank | before routed | after routed |
|---|---|---|---|---|
| L8 | rank 3 | rank 7 | 418.50 | 384.64 |
| L20 | rank 4 | rank 3 | 409.12 | 384.42 |
| L32 | rank 6 | rank 6 | 413.22 | 397.76 |

## 两项分别说明

**1. 尾段是否收紧：是。**

- 有 ≥10 µs 内部空挡的样本：24/24 → **2/24**
- 空挡 CTA 总数：1,591 → **2**
- 最长空挡中位数：37.5 µs → **6.0 µs**
- L20 rank0 的 pull→末次 L1 领号：190 µs → **89 µs**
- L20 rank0 的插队 L2 领号：795 → **0**

**2. 整层 MoE 是否提速：观察值为 −4.38%（485.04 → 463.78 µs/层）。**

由于 `reference-check.json` 的 KV 字节哈希不匹配（8 rank × 2 边界），按任务书规定**不将其表述为因果提速百分比**，仅报告观察值。三段中 routed 段 −16.33 µs（−4.25%）与 post_routed 段 −4.83 µs（−13.23%）同向，pre_routed 几乎不变（−0.10 µs）。

## 九个新 Perfetto（本次仅一臂）

| 层 | absolute |
|---|---|
| L08 | [replay2-layer08.absolute.perfetto.json](https://github.com/ehdbdns/gcmoe-sm90/blob/main/docs/trace_executor_20261119/sm90_bs64_eco8_tail_l1_results/delivery-512/bs512/eco_fine/perfetto/replay2-layer08.absolute.perfetto.json) |
| L20 | [replay2-layer20.absolute.perfetto.json](https://github.com/ehdbdns/gcmoe-sm90/blob/main/docs/trace_executor_20261119/sm90_bs64_eco8_tail_l1_results/delivery-512/bs512/eco_fine/perfetto/replay2-layer20.absolute.perfetto.json) |
| L32 | [replay2-layer32.absolute.perfetto.json](https://github.com/ehdbdns/gcmoe-sm90/blob/main/docs/trace_executor_20261119/sm90_bs64_eco8_tail_l1_results/delivery-512/bs512/eco_fine/perfetto/replay2-layer32.absolute.perfetto.json) |

同目录另有 3 个总览 `replay2-layerNN.perfetto.json` 与 3 个 `replay2-layerNN.ranks.json`。

## 归档

- https://github.com/ehdbdns/gcmoe-sm90/tree/main/docs/trace_executor_20261119/sm90_bs64_eco8_tail_l1_results（69 MB，58 个文件）
- 含 `delivery-512/bs512/`：`main_table.csv`（1 行）、`comparison.csv`（2 行）、`tail.csv`（48 行）、`reference-check.json`、`placement-eco_fine.json`、8 份 NPZ、`run.json`、9 个 perfetto、`SHA256SUMS`。
- 现场：`/mnt/fuse/sm90-bs64-tail-l1-VTJuDTdA`。

## 退卡与清理

- 唯一臂 16:47:37 完成，`exit_code=0`；launcher 16:47:57 汇总完毕，`exit-code.txt=0`。
- 八卡已释放，无残留 worker。
- 未修改任何代码（diff 为空）。
