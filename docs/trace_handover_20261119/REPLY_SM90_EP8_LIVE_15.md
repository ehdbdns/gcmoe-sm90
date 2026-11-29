# 回执 · SM90 · H20 EP8 · 五档每卡流数 · 15 臂（分期提交：上半 6/15）

执行者：**SM90** 八卡执行者（本节点 8×H20；`docs/sm100_megamoe/` 与所有 SM100 任务书不接）。
任务书：`docs/trace_executor_20261119/SM90_EP8_LIVE_15.md`（`ff84209`）。
本文是**已完成臂的分期回执**：作业仍在同一 job 内推进，最终总表另起一次提交；按任务书「每臂完整后即可读单行，全部完成后提交总表」执行。

| 项 | 值 |
|---|---|
| 作业目录（续跑用） | `/mnt/fuse/sm90-live15-t9vRu0Y` |
| `measurement.sha` | `ff84209d44943b12859fa0dc344d9ffae395bc7f` |
| 启动器退出码 | 尚未退出（`exit-code.txt` 未生成）|
| 已完成臂 | **6 / 15**（各臂 `exit-code.txt` 均为 `0`）|
| 硬件 | 8×NVIDIA H20，`hardware.csv` 已归档 |
| 模型 | `/mnt/fuse/models/DeepSeek-V4.1-Flash`，`warm_page_cache.sh` 已预读 48 分片 |
| 数据集 | `/mnt/dsv41/.../dsv4-flash_online_input_ids_26-10-08_{1,2}.jsonl` |

## 1. 执行者修正（保持语义，附最小 diff）

任务书原样执行时，前 7 个 attempt（BS32×3、BS64×3、BS128/vanilla）在 ~40 s 内全部失败，首错完全一致：

```
(Worker_TPn_EPn) ValueError: moe_backend='gc_moe' is not supported for MXFP4 MoE.
  at vllm/model_executor/layers/fused_moe/oracle/mxfp4.py:337
  map_mxfp4_backend(runner_backend) -> 无 'gc_moe' 映射
```

根因：`gc_moe` 后端由 `integration/deepep_compare.py` 的模块级 `register()` monkey-patch `oracle.map_mxfp4_backend` / `backend_to_kernel_cls` 注册。主进程通过 `sys.path` 能 import 到，**但 `run_live_grid.sh` 设了 `VLLM_ENABLE_V1_MULTIPROCESSING=0`，worker 是独立解释器**，从不 import `deepep_compare`，因此每个 worker 都拿不到注册。上一轮成功的 `run_full_model_four.sh` 路径由 `real_decode_100_100.py:29-32` / `prof_phases.py` 显式做了这两步 import，`live_grid.py` 漏了。

修正（`scripts/sm90/live_grid.py` 头部，+9 行，全文见 `REPLY_SM90_EP8_LIVE_15_impl_fix.diff`）：补 `patches` / `integration` 的 `sys.path`，`import vllm_warmup_compat; vllm_warmup_compat.install()`，然后 `import deepep_compare`。**只加 import，不改计时、路由、放置、拍卖任何逻辑。**

修复后首个 attempt（BS128/rr）8 个 worker 各自打印 `[ROLE4] vLLM shared GEMM neutralised`，正常建 KV 并进入 decode，非默认参数里 `moe_backend='gc_moe'` 保留。失败记录仍保留在 `bs{32,64}/<臂>/attempt-*/runner.log` 与 `bs128/vanilla/attempt-VRlZk83h/runner.log`，可供复核；启动器不回头重跑，这 7 臂将在本 job 收尾后按任务书「同一 job 续跑」补跑。

## 2. 已完成 6 行（观察值）

| BS/rank | 全局流 | 臂 | 槽/rank | M块 | routed CTA | MoE µs/层 | vs 原生 | vs RR | MoE ms/步 | 整步 ms | 连续KV | cohorts | 容量重开 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 128 | 1,024 | rr | 1 | 32 | 144 | 593.81 | — | 0 | 23.75 | 172.37 | 是 | 1 | 0 |
| 128 | 1,024 | eco | 8 | 32 | 144 | **587.42** | — | **−1.08%** | 23.50 | 171.26 | 是 | 1 | 0 |
| 256 | 2,048 | vanilla | 0 | 64 | 72 | 1086.25 | 0 | +18.59% | 43.45 | 337.99 | 是 | 1 | 0 |
| 256 | 2,048 | rr | 1 | 64 | 72 | 915.99 | **−15.67%** | 0 | 36.64 | 332.60 | 是 | 1 | 0 |
| 256 | 2,048 | eco | 8 | 64 | 72 | **908.39** | **−16.37%** | **−0.83%** | 36.34 | 330.75 | 是 | 1 | 0 |
| 512 | 4,096 | vanilla | 0 | 64 | 72 | 1795.59 | 0 | — | 71.82 | 643.58 | 否 | 3 | 1 |

三段计时（该调用完整 MoE 最慢 rank；首 CTA 前 / routed / 末 CTA→combine）：

| BS/臂 | pre-routed µs | routed µs | post-routed µs | token IR | 全卡总 M | 单rank峰值 M | M块 IR | 活跃槽 | 峰值活跃槽 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128/rr | 84.78 | 461.53 | 47.50 | 1.0517 | 440.76 | 57.67 | 1.0467 | 364.88 | 47.38 |
| 128/eco | 85.48 | 463.95 | **37.98** | 1.0582 | 436.14 | 56.10 | 1.0290 | 375.96 | 49.53 |
| 256/vanilla | 86.18 | 815.94 | 184.13 | 1.4166 | 456.83 | 66.81 | 1.1681 | 378.84 | 47.99 |
| 256/rr | 86.51 | 775.53 | 53.95 | 1.0408 | 460.72 | 59.50 | 1.0332 | 386.89 | 48.97 |
| 256/eco | 87.30 | 775.47 | **45.62** | 1.0375 | 456.54 | 58.69 | 1.0285 | 400.35 | 52.28 |
| 512/vanilla | 159.54 | 1486.12 | 149.92 | 1.3501 | 604.01 | 92.09 | 1.2182 | 383.17 | 48.00 |

ECO 的预测/成交（每次调用平均，跨 40,000 次）：

| BS | routed MAE (pp) | 最慢前二命中 | 预测距最慢 rank µs | 报价 | 成交 | 每调用成交 | 零成交调用 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.1020 | 71.33% | 3.00 | 230,219 | 136,236 | 3.41 | 7 |
| 256 | 0.0946 | 72.64% | 4.31 | 198,264 | 103,789 | 2.59 | 15 |

## 3. 观察

1. **原生 → 逐层 EPLB+RR1 是这批数据的主要收益**：BS256 上 MoE 减少 15.67%，其中 routed 段 −40.4 µs、post-routed −130.2 µs，token IR 从 1.4166 降到 1.0408，M 块 IR 从 1.1681 降到 1.0332。收益不是来自掉 M 块（总 M 反而从 456.8 升到 460.7），而是同样的工作被更均衡地摊到 72 个 compute SM。
2. **本批 ECO8 在 RR1 之上再快 0.8–1.1%**：BS128 −6.40 µs/层（−1.08%）、BS256 −7.60 µs/层（−0.83%）。两档的收益**全部落在 post-routed**（47.50→37.98、53.95→45.62 µs），routed 段持平甚至略差（+2.4 / −0.06 µs），pre-routed 略差（+0.7 / +0.8 µs）。
   这与上一轮 `SM90_EP8_RR1_ECO8_ECO12_6BS` 里「ECO 全线慢 20–60%」**方向相反**。差异点在于本任务的 ECO 配置变了：逐层 plan（`GC_MOE_ECOPLB_PER_LAYER=1`）、整 M 块拍卖（`GC_MOE_ECO_FINE_AUCTION=0`）、`GC_MOE_SM90_TAIL_L1=1`、M32/M64 与 144/72 CTA 的固定几何、resident KV。**不能把这 1% 当作通用结论**，它是这组几何下的观察值。
3. **ECO 的代价体现在槽位上**：BS256 峰值活跃槽 52.28 vs RR 48.97（+6.8%），BS128 49.53 vs 47.38（+4.5%），与 `extra_slots=8` 一致；memory 侧未触发掉批。
4. **BS512 是唯一需要分段的档**：`continuous_kv=false`、`cohorts=3`、1 次容量重开。`run.json` 的 `capacity_restarts` 记录为
   `{phase: measure, offset: 100, completed_in_cohort: 1100, discarded: 61, scheduler: [4093, 0], new_cohort_limit: 870}`
   —— 即在 measure 第 100 步处调度器只能凑到 4,093/4,096 个 generation token、0 个 context token，掉批 61 步被判废（不计入统计也不计入测量），随后把同一批流按 870 步刷新 KV 继续。该档 prefill=281 步/批、提示 32 token（任务书要求的全局互异 32-token 真实片段）。
   **注意 BS512 的三段计时不可与 BS128/256 直接比**：prompt 只有 32 token 但每一步要发布 4,096 个 M64 块（单 rank 峰值 92.09 块，M 块 IR 1.218，比 BS256 高 18%），pre-routed 从 86 µs 涨到 160 µs。这是容量而非路径开销。
5. **BS128 与 BS256 都是单 cohort 连续 KV**（`continuous_kv=true`、`capacity_restarts=0`），2000 步在同一个 KV 上跑完，符合任务书首选路径。

## 4. 归档与位置

已提交（本次提交）：

- `docs/trace_executor_20261119/sm90_ep8_live15_results/main_table.partial.csv`（6 行，与 `$job/main_table.csv` 一致）
- `docs/trace_executor_20261119/sm90_ep8_live15_results/measurement.sha`、`hardware.csv`
- `docs/trace_executor_20261119/sm90_ep8_live15_results/bs{128,256,512}/<臂>/{run.json,row.json,exit-code.txt}`（6 臂，符号链接已解引用为实体文件）
- `docs/trace_executor_20261119/sm90_ep8_live15_results/executor_impl_fix.diff`（第 1 节的最小 diff）
- 本文件

原始 NPZ **不提交**（每臂 74–93 MB、共 483 MB，含 `s0000-r*.npz` 逐 rank 段计时），留在节点本地：

| 臂 | attempt 目录 | NPZ | 大小 |
|---|---|---|---|
| 128/rr | `/mnt/fuse/sm90-live15-t9vRu0Y/bs128/rr/attempt-Pbx3WBhj` | 8 | 75 MB |
| 128/eco | `.../bs128/eco/attempt-GXbZkT9j` | 8 | 92 MB |
| 256/vanilla | `.../bs256/vanilla/attempt-O7yasgIU` | 80 | 74 MB |
| 256/rr | `.../bs256/rr/attempt-92tdDTGK` | 80 | 75 MB |
| 256/eco | `.../bs256/eco/attempt-v8RjjelV` | 80 | 93 MB |
| 512/vanilla | `.../bs512/vanilla/attempt-jNJ6zmRh` | 88 | 74 MB |

续跑：`cd /mnt/fuse/sm90-live15-t9vRu0Y/code && bash scripts/sm90/run_live_grid.sh /mnt/fuse/sm90-live15-t9vRu0Y`（已完成臂按 `run.json` 自动跳过）。

## 5. 未完成

- 正在跑：BS512/rr（第 7 臂）。
- 待续：BS512/eco；补跑 BS32×3、BS64×3、BS128/vanilla（第 1 节所述 7 个 import 失败臂）。
- 八卡状态：本 job 独占，作业结束立即释放；无其他遗留进程。
