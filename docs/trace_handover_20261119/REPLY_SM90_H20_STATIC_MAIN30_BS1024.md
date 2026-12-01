# 回执 · SM90 · H20 EP8 · BS1024/rank（第五档部分完成，后续臂按指示停止）

执行者：**SM90**。任务书 `docs/trace_executor_20261119/SM90_H20_STATIC_MAIN30.md`（`a5333f9`），测量提交 `7837c43c396060dd5003a839535fb35d5dc70f18`。

| 项 | 值 |
|---|---|
| 作业目录 | `/mnt/fuse/sm90-h20-static-main30-7837c43c` |
| 前置五档 | BS32/64/128/256/512 各五臂全部成功，回执已推送 |
| 本档状态 | **vanilla 完成；rr 跑到 measure 760/1000 时按执行者指示终止；rr8/eco8/eco12 未开始** |
| 八卡释放 | 收尾时 8×H20 均 4 MiB / 0%，无残留进程 |

## 1. 上一轮的全线失败已被修复

上一轮 BS1024 五臂全部失败（`prefill did not reach 8192 live streams within 512 steps`，最多到 1700–4700 流；EPLB8/ECO8/ECO12 还叠加 KV 预算不足）。本轮同一档、同一槽数：

| 臂 | 上一轮 | 本轮 |
|---|---|---|
| vanilla | FAILED | **OK**，`cohort 1: 8192 live requests, prefill=72 steps` |
| rr | FAILED | **prefill 成功**，跑到 measure 760/1000 后被终止 |
| rr8 / eco8 / eco12 | OOM / FAILED | 未开始 |

关键修复生效：按源行分配的 GC 对称 workspace（ECO12 每卡 28.8 → 3.6 GiB）、互不相同的 8-token prompt、按源行切分的未满批 prefill。

## 2. vanilla 实测（唯一完整臂）

| 指标 | 值 |
|---|---:|
| 完整 MoE | **3387.349 µs/层** |
| 整步 | 1050.005 ms |
| pre / routed / post | 306.09 / 2197.59 / 883.66 µs |
| token IR | 1.3676 |
| 活跃物理槽 | 383.58 |
| cohorts | **57** |
| continuous_kv | False |

## 3. 必须注明的限制

**vanilla 的 57 个 cohort 是容量约束下的强制刷新**：上下文每增长 36 步就触及 KV 上限，进程按任务书第 2 条以同样 8192 流刷新 KV 并保留已完成的满批段。因此：

1. 该臂的 1000 步统计与 1000 步测量由 57 段拼接而成，**每段仅约 17–18 步有效 decode**；
2. 绝对耗时 3387.349 µs/层**包含大量 KV 重建与重新 prefill 的开销摊销**，与 BS512 及以下各档不同口径，**不可跨档直接比较**；
3. 与上一轮 BS512 的 3-cohort 数据相比，本档的刷新频率高一个量级（57 vs 3），说明 BS1024 已贴近 H20 的显存边界。

## 4. 为什么按指示停止

rr 臂已验证 prefill 可以通过（`cohort 1: 8192 live requests, prefill=72 steps`），但其 cohort 数同样在 60 量级，单臂需约 2 小时、四臂合计约 8 小时，且测量结果受刷新开销主导。执行者按要求在 measure 760/1000 处终止，只提交已完成证据。

## 5. 归档

- `docs/trace_executor_20261119/sm90_h20_static_main30_results/bs1024/vanilla/{row.json,run.json}`
- `.../bs1024/rr/runner-tail.log`（终止前的末段日志，含 cohort 与 measure 进度）
- `.../bs1024/{measurement.sha,hardware.csv}`

留在节点：完整 NPZ 与路由 bank 在 `/mnt/fuse/sm90-h20-static-main30-7837c43c`。

## 6. 六档汇总（本轮，vs 原生）

| BS | rr | rr8 | eco8 | eco12 | 备注 |
|---:|---:|---:|---:|---:|---|
| 32 | −2.36% | +4.50% | −7.60% | −7.67% | 5/5 OK |
| 64 | −8.86% | −3.99% | −11.47% | −11.63% | 5/5 OK |
| 128 | −10.09% | −6.32% | −12.07% | −12.34% | 5/5 OK |
| 256 | −15.90% | −14.25% | −16.91% | −16.96% | 5/5 OK |
| 512 | −22.85% | −22.57% | −24.67% | **−25.06%** | **5/5 OK（上轮 3/5 失败）** |
| 1024 | 未完成 | 未开始 | 未开始 | 未开始 | vanilla OK（57 cohort）|

eco12 在 BS512 首次明确快于 eco8（1472.51 vs 1480.20，−7.7 µs），说明 M64 档下第 9–12 个额外槽能产生实际价值。
