# SM100 · B300 · GLM‑5.3 EP8 · BS64/rank · ECO8 两臂（静态推送 ∥ canonical 扫描）· 回执

**状态：`exit=1`，1/2 完成。首臂 `eco8` 完整跑通（同批新测 **145.9446 µs/层**），第二臂 `eco8_canonical` 在 CuTe DSL 前端编译阶段失败，八卡已于 18:29:13 释放，现为完全空闲。按任务书约定，编译失败未做语义修改，原始错误与现场完整保留。**

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_BS64_CANONICAL_PAIR.md`（`4bbfb78e87`） |
| 执行器 revision | `cffd495e7e0ac36c0c7dfed86f783b9e0df32dd6`（bundle `c26b8462`，sha256 `01a59930…db85b` 已核） |
| `scheduled_arms` | `["eco8","eco8_canonical"]` |
| `complete_arms` | **`["eco8"]`** |
| 退出码 | **`1`** |
| 作业目录 | `/data0/home/admin/workspace/glm53-work/formal.b64-0RI5xmbt` |
| 结果目录 | `docs/sm100_megamoe/glm53_formal_results/formal.b64-0RI5xmbt/`（提交 `fe43767814`） |
| 八卡窗口 | 18:14:26 准入两次确认空闲 → 18:23:07 首臂释放 → 18:29:13 次臂释放 |
| 历史最快参照 | `formal.b64-fjrShEpV` / `7459b68ccf` 的 `eco8` = 145.8467 µs/层 |

## 一、首臂 `eco8`（静态推送，任务书第 1 臂）

同批新测与历史同版本对照（口径一致：1,000 测量步 × 75 MoE 层的八卡完整 MoE 跨度）：

| 指标 | 本臂（同批新测） | 历史 145.8467 | 差 | 变化 |
|---|---:|---:|---:|---:|
| **完整 MoE** | **145.9446** | 145.8467 | +0.0979 µs | **+0.067 %** |
| 慢 rank dispatch→首 pull | 22.388 | 22.289 | +0.099 | +0.44 % |
| 慢 rank 首至末 routed | 110.329 | 110.417 | −0.088 | −0.08 % |
| 慢 rank 末 routed→combine | 13.228 | 13.141 | +0.087 | +0.66 % |
| 八卡 routed 最大跨度 | 113.707 | 113.646 | +0.061 | +0.05 % |
| 八卡平均 plan 时长 | 10.161 | 10.126 | +0.035 | +0.35 % |

**结论：首臂复现历史最快版，偏差 +0.068 %，可用作本批同臂分母。** 20 组 × 50 步窗口 **0/20 更快**，逐窗差 +0.026…+0.179 µs，说明这不是窗口噪声而是系统性 0.1 µs 级偏移。

| 组 | 本臂 | 历史 | 差 | 组 | 本臂 | 历史 | 差 |
|---|---:|---:|---:|---|---:|---:|---:|
| 1 | 145.059 | 144.956 | +0.103 | 11 | 146.053 | 145.981 | +0.072 |
| 2 | 145.103 | 144.992 | +0.110 | 12 | 146.157 | 146.040 | +0.117 |
| 3 | 145.305 | 145.126 | +0.179 | 13 | 146.172 | 146.050 | +0.122 |
| 4 | 145.258 | 145.151 | +0.106 | 14 | 146.252 | 146.190 | +0.062 |
| 5 | 145.381 | 145.252 | +0.129 | 15 | 146.405 | 146.273 | +0.132 |
| 6 | 145.488 | 145.433 | +0.055 | 16 | 146.559 | 146.432 | +0.127 |
| 7 | 145.626 | 145.527 | +0.098 | 17 | 146.609 | 146.524 | +0.085 |
| 8 | 145.710 | 145.611 | +0.099 | 18 | 146.684 | 146.600 | +0.084 |
| 9 | 145.851 | 145.744 | +0.107 | 19 | 146.673 | 146.630 | +0.043 |
| 10 | 145.874 | 145.848 | +0.026 | 20 | 146.674 | 146.573 | +0.101 |

逐 rank 完整 MoE（µs/层）：`148.196 / 148.646 / 151.188 / 149.688 / 151.707 / 150.017 / 151.366 / 150.484`；历史同序 `148.194 / 148.929 / 150.550 / 149.564 / 151.249 / 150.144 / 151.371 / 150.685`。rank 2 是本臂最慢者（151.188）。

拍卖与计数（与历史逐位一致）：`offered=2,988,312`、`accepted=1,873,152`、`accept=62.683 %`、`zero_accept_calls=2,424`、每 rank 每秒报价 373,539 / 成交 234,144 / 第二笔 30,870、`first_moves=60,906`、`second_scans=53,770`、`second_moves=30,870`。`routed_mae_pp=0.1138`（历史 0.1114），`routed_top2_pct=57.574 %`（历史 58.000 %），`routed_slowest_gap_us=1.257`（历史 1.204）。

配置证据：八 rank `self_route_active=false`、`shared_prefetch_active=true`、`slots=40`、`block_m=32`、`trace_level=2`、角色 `[[1,0,11],[2,1,136],[4,0,1],[3,1,64]]`、`streams-per-rank=64`（全局 512）、`segment_steps=2000`（1,000 统计 + 1,000 测量）、`fairness_audit=skipped`、`stats/measure kv_mode=in_process`（每臂独立持有的连续 KV，96 GiB/卡）、`min_spare_kv_blocks=1002`、`min_free_gib_after_prefill=54.504`。启动策略 `independent_roots_shared_l1_descriptor_prefetch`。

## 二、第二臂 `eco8_canonical`（失败）

- 失败阶段：Warmup 期首次 `fp8_fp4_gc_moe` 调用的 JIT 编译，非运行期、非显存问题。
- 报错原文（`cuobjdump` 无关，来自 CuTe DSL 前端）：

```
error[CONTAINER_STRUCTURE_CHANGED]: `owner_rows` has a different structure at the end of this `if`
than at the start (`owner_rows[0]` changed from type `!cute.ptr<i32, gmem>`
to type `!cute.ptr<i32, gmem, align<16>>`).
A value carried through a `if` must keep the same shape (same fields and the same number ...)
  --> .../canonical-upstream/gc_moe/impls/sm100_fp8_fp4_gc_moe.py:1318
1316 |             while current_expert < Int32(self.local_experts):
1317 |                 if cutlass.const_expr(self.eco):
1318 |                     if cached_rank_expert != current_expert:
suggestion: Give `owner_rows` the same structure on every branch and every pass of the `if`.
```

- 定位：`canonical_scan` 补丁在 `owner_rows = source_idx.iterator`（`align 4`）之后，于动态 `if` 内把它重绑为 `cute.make_ptr(..., assumed_align=16)`，两个分支汇合时指针类型不一致；`self_route` 补丁原版能编过，是因为它把 `owner_rows` 定义在同一层 `if` 内。
- 现场：`eco8_canonical-extra8-try0.log`（507 KB，含八 rank 完整回溯）、`failure-tail.txt`、`eco8_canonical-extra8-try0-errors.txt` 均已随结果发布（`fe43767814`）。`eco8_canonical/` 目录只剩空 `perfetto/`，无测量数据。

**按指示未做修复、未重试**：源码补丁保持任务书原样（`bruce_sm100_canonical_scan.patch` sha256 `3d1513a7…af959cd`，与执行前一致），未改动内核语义、SM 分配、trace 或显存配置。

## 三、八卡释放与残留检查

- 首臂 18:11:31 独占启动、18:23:07 释放；次臂 18:23:12 独占启动、18:29:13 释放。
- 两次准入均连续两次确认 `compute_pids=[]`、`handles=[]`、八卡利用率 0、显存 ≤12 MiB（见 `gpu-admission.csv`）。
- 18:29 之后查询八卡：`memory.used` 5–12 MiB、利用率 0 %，无本任务 GPU 进程残留。
- 保留共享 DeepGEMM / Triton / vLLM / eco 缓存与历史输入；原始 NPZ、Kineto 与源码树留在作业目录。

## 四、下一步建议

`eco8_canonical` 只需一处编译期修正即可复跑：把 `owner_rows` 改由整数地址携带（`owner_rows_addr = Uint64(...)`），在 `ld_volatile_u32` 调用处再 `cute.make_ptr`，即可让两个分支的类型一致，且不改变任何访存语义。是否按此修正重发第二臂，请任务书作者决定。
