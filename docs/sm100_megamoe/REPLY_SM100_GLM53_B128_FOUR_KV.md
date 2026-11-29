# SM100 · GLM-5.3 EP8 · 每卡 128 流 · BS1024 四臂回执（含进程内 KV）

**状态：四臂 4/4 完成，`main.csv` 全部 `full_native_match=True`。** 本轮在共享 SM103 八卡上跑完 vanilla、RR1、ECO8、ECO12，每卡 128 个独立请求、全集 1,024 流、75 层 MoE、1,000 个满批 decode 步 × 2 个窗口。执行者未改模型配置、权重或测量口径。

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_B128_FOUR_KV.md` |
| 任务书提交 | `4b17cfa608`（原地更新代码 `33b50d9d1184744c01e745adf75bbea4d847354f`） |
| 原作业 SHA | `af85ed9bc6d7864cc2516510d6688e2da25ea194` |
| 原地更新后 `results/in-process-kv-revision` | `33b50d9d1184744c01e745adf75bbea4d847354f` |
| 已完成臂 | 4 / 4（vanilla、rr、eco8、eco12，全部 `exit=0`） |
| 结果目录 | `docs/sm100_megamoe/glm53_formal_results/formal.b128kv-qA0BJQCg/`（提交 `85b8b4df65`） |
| 机器 | `e01-cn-il24rbk1805` |
| 私有作业目录 | `/data0/home/admin/workspace/glm53-work/formal.b128kv-qA0BJQCg` |
| 八卡退还 | 已退还，`nvidia-smi` 8 卡 compute-apps 为空、显存 5–12 MiB、利用率 0 %，`gpu-admission.csv` 末行 `busy=0` |

## 本轮 KV 方式：从快照恢复改为进程内 KV

任务书要求后续臂直接复用本臂 vLLM 进程内的 KV。执行者按 `GLM_B128_ACTION=update` 在原 job 上原地替换了 `glm53_matrix.py`、`glm53_receipt.py`、`glm53_decode_worker.py` 三个文件（旧 blob 摘要 `ce43c1fa`、`35365d93`、`7089883f` 全部命中任务书白名单，无本地改动），并写入 `results/in-process-kv-revision`。

| 臂 | `stats_kv_mode` | `measure_kv_mode` | 说明 |
|---|---|---|---|
| vanilla | `restored_readback` | `restored_readback` | 更新前已加载旧模块的 worker，按旧流程做完并读回校验 |
| rr | `restored_stream` | `restored_stream` | 更新后新起 worker，仅校验恢复流摘要，跳过第二次 GPU 读回 |
| eco8 | `in_process` | `in_process` | 进程内 KV，两个阶段同一引擎、同一批请求、同一份 GPU KV |
| eco12 | `in_process` | `in_process` | 同上 |

`result.json` 中 `boundary` 与主表一致：vanilla/rr 保留 `source_sha256` 与 `readback_sha256`/`restore_stream_sha256`（逐 rank 相等），eco8/eco12 为 `{"kv_mode": "in_process"}`。两种记录按任务书要求同表汇总，`reduce` 对混合边界放行但不放宽请求顺序、步数与路由守恒检查。

更新带来的直接差别（同机、同臂、同数据）：恢复流版本每臂仍要读回 184 GiB/卡快照，实测单卡 0.3–1.6 GiB/s，rr 的 `kv-stats` 恢复耗 19 分钟；eco8、eco12 改进程内 KV 后两阶段之间无任何快照 IO，stats 结束立即进入 measure。

## 主表（`main.csv`）

| 臂 | 额外槽/rank | 物理槽/rank | MoE µs/层 | vs vanilla | vs RR | token IR | M 块 IR | 总 M | 峰值 M | 活跃槽 | 峰值活跃槽 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vanilla | 0 | 32 | 171.292 | 0.00 % | +6.31 % | 1.3313 | 1.1315 | 294.708 | 41.725 | 254.108 | 32.000 |
| rr | 1 | 33 | 161.132 | −5.93 % | 0.00 % | 1.0778 | 1.0492 | 298.437 | 39.149 | 262.095 | 32.999 |
| eco8 | 8 | 40 | 161.298 | −5.83 % | +0.10 % | 1.1184 | 1.0198 | 294.708 | 37.570 | 261.447 | 34.409 |
| eco12 | 12 | 44 | 159.184 | −7.07 % | −1.21 % | 1.1404 | 1.0205 | 294.708 | 37.594 | 261.854 | 34.744 |

- 相对本轮 vanilla，RR 省 5.93 %，ECO8 省 5.83 %，ECO12 省 7.07 %；ECO12 比 RR 再快 1.21 %，ECO8 比 RR 慢 0.10 %（`vs_eco8_pct` = −1.31 % 即 eco12 对 eco8）。
- 三条非原生臂都严格守住 1,024 流 × 8,192 路由项/层/步的总量，`total_m` 与原生逐位相等（294.708），差异只体现在 token IR、M 块 IR 和峰值 M。
- 配置：`shared_first=True`、`block_m=64`、trace 2、136 计算 SM + 12 通信 SM、2,048 prefill chunk、2,464 最大序列长度、权重同节点 mmap + EP 过滤 + 预读，ECO 价格 `wb=249`、`wa=89`、`slack=402`，最多六轮冷拍卖加一轮暖拍卖。

## 慢 rank 归因（`new-price/scores.json`）

| 臂 | 最慢 rank 到 routed µs | routed µs | tail µs | compute−dispatch µs |
|---|---:|---:|---:|---:|
| vanilla | 27.527 | 116.013 | 27.752 | 0.654 |
| rr | 20.634 | 122.597 | 17.901 | 0.581 |
| eco8 | 25.164 | 120.393 | 15.740 | 0.027 |
| eco12 | 24.417 | 119.196 | 15.571 | 0.032 |

ECO 两臂的 `compute_minus_dispatch_us` 只有 0.03 µs 量级，比 RR 的 0.58 µs 低一个数量级，说明 ECO 的传播已经把 dispatch 与 compute 基本压齐；ECO12 的 tail 也是四臂最小（15.571 µs）。

## ECO 预测质量

| 臂 | routed MAE（旧码/新码） | 前二命中率 | 预测最慢 rank 距实测 µs | 报价 | 成交 | 零成交调用 | 成交率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| eco8 | 0.14986 / 0.14983 pp | 58.525 % | 1.498 | 323,472 | 185,842 | 874 | 57.452 % |
| eco12 | 0.13955 / 0.13983 pp | 60.204 % | 1.363 | 334,455 | 180,966 | 682 | 54.108 % |

两臂新码 MAE 与旧码持平（eco8 差 −0.00003 pp、eco12 差 +0.00028 pp），前二命中率 58.5 % / 60.2 %。每臂按 75 层 × 1,000 步计 75,000 次报价调用。

## 显存与容量

每卡统一 184 GiB KV 预算、`kv_dtype=auto`、block size 64、UVA scale 2.64 GiB/卡，八 rank 一致。

| 臂 | 可用块 | 所需块 | 余量块 | prefill 后最小剩余显存 |
|---|---:|---:|---:|---:|
| vanilla | 33,326 | 32,769 | 557 | 23.11 GiB |
| rr | 33,326 | 32,769 | 557 | 20.92 GiB |
| eco8 | 33,326 | 32,769 | 557 | 9.88 GiB |
| eco12 | 33,326 | 32,769 | 557 | 4.45 GiB |

上一轮 ECO12 装权重后只剩 187.49 GiB，需要一次申请 192 GiB KV 而 OOM；本轮 184 GiB 预算下 ECO12 仍余 4.45 GiB、ECO8 余 9.88 GiB，四臂全部装进 KV 池并通过预热，未出现 OOM。最长起始长度 31，共 1,024 个请求、75 层。

## 验收核对

- 每臂两阶段各 8 个 rank，`full_replays` 全为 1,000；`stats_wall_s_with_audit` / `measure_wall_s_with_audit` 分别为 vanilla 82.9/99.5 s、rr 80.0/102.9 s、eco8 82.5/100.4 s、eco12 85.7/106.7 s。
- `raw_gate_id_diff`、`raw_gate_weight_diff`、`native_top1_diff`、`prefill_native_diff` 四臂全为 0，故 `full_native_match=True`。
- 请求/反馈 token 与 vanilla 完全一致（`prompt_sha256=11c219b5…`），各 rank 请求分片、`batch_order` 一致；ECO 的物理槽计数按放置矩阵聚合后与原生逻辑 dispatch 逐位相等。
- 设备时钟与路由行守恒检查全部通过；ECO plan 从通信分区分配，两条 ECO 的 `slack` 均为 402。
- 测量步 2 的层 8/20/32 阶段 trace、absolute Perfetto 与各 rank token/M 块已随结果目录推送。

## 交付与可核验数据

- 结果目录：`docs/sm100_megamoe/glm53_formal_results/formal.b128kv-qA0BJQCg/`，提交 `85b8b4df6577ca92fa21cd550fdef835417aebf1`（`[SM100] GLM-5.3 global BS1024 4/4 arms (exit 0)`）。
- 目录内含 `main.csv`、四臂 `setup.json`/`result.json`/`memory.json`/`measure-*.npz`/`stats-*.npz`、`perfetto/`（层 8/20/32 各三份）、`new-price/`（四臂 npz 与 `scores.json`）、三份 `placement-extra*.npy`、`gpu-admission.csv`、`receipt.json`、`resume-attempts.txt`、`revision`、`in-process-kv-revision`、`arch-proof.json`、`deepgemm-proof.json`。
- 私有可核验数据保留在 `/data0/home/admin/workspace/glm53-work/formal.b128kv-qA0BJQCg/results`，未清理。
- 全程无外部抢占、无重试：`resume-attempts.txt` 四行 `exit=0`，`gpu-admission.csv` 显示每臂都在两次空闲快照后才取得协作锁，结束后立即释放。
