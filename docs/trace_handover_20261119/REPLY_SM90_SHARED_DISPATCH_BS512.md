# SM90 H20 EP8 · BS512/rank · 4096 个独立流

测量版本 `180c1be887f8f395e358141eb42969e0c4e3e8ea`。完整主表见同目录 main_table.csv。

| 臂 | 状态 | MoE µs/层 | 相对 EPLB1 | 相对 EPLB8 | 层 8 诊断 | 有单 CTA ≥10 µs 空挡的 rank 数 | 全 CTA 同时空闲最长 µs |
|---|---|---:|---:|---:|---|---:|---:|
| vanilla | OK | 1798.798 | +21.48% | — | OK | 0 | 0.000 |
| rr | OK | 1480.754 | +0.00% | — | OK | 0 | 0.000 |
| rr8 | FAILED | — | — | — | — | — | — |
| eco8 | FAILED | — | — | — | — | — | — |
| eco12 | FAILED | — | — | — | — | — | — |

[该档完整主表、状态和逐 rank 诊断](../../docs/trace_executor_20261119/sm90_shared_dispatch_live24_results/bs512/)
