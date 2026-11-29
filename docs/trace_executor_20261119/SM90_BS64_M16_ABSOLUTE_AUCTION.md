# SM90 执行任务 · H20 EP8 · BS64/rank · M16 · RR1 与 ECO8 拍卖粒度

在同一次作业中完成下表三个完整模型进程。目标是测出这批独立输入上 ECO 相对 RR 的完整 MoE 差值，并用 absolute trace 判断差值发生在进入 routed 前、routed 计算中，还是末尾 combine。第二、三臂检验小额拍卖本身的影响。

| 次序 | 交付目录 | 放置与路由 | 额外槽/rank | 小额拍卖 |
|---|---|---|---:|---|
| 1 | rr | 逐层 DeepInfer EPLB + RR | 1 | 无拍卖 |
| 2 | eco_fine | 逐层 DeepInfer EPLB + ECO | 8 | 开 |
| 3 | eco_block | 同第二臂 | 8 | 关 |

每源 rank 的 64 个请求独立，八卡合计 512 个不同流，每层 top‑6 合计 3,072 条 routed 行。使用 DeepSeek-V4.1-Flash、TP8/EP8、完整 decode CUDA Graph、1000 步统计、重排后 1000 步测量。routed 三臂统一 M16、144 CTA，shared split 为 M32、L1/L2 各 40 CTA。保留原提交顺序、TMA pull、逐 M 块发布与逐 N tile 领号、关闭 SM reuse。RR 的 dispatch 为 24 CTA。ECO 的通信分区提供 1 个 SM 给 plan，dispatch 为 20 CTA。两条 ECO 臂均使用线性 T + 26M + A、slack 43、同一权重放置。关闭细粒度后仍可按原规则整体迁移一个已有尾块；逐块发布计算任务保持开启。

## 执行

1. 使用上一轮 SM90 的 H20 节点、站点预约及 env3，保留分配给本作业的八卡掩码。共用节点，每臂都须等这八卡全部空闲。启动器持协作锁检查现存 GPU 进程，有人使用就释放锁并等待；每臂完成即释放。模型默认使用本机缓存的 `/mnt/fuse/models/DeepSeek-V4.1-Flash`，同版本本地权重可用 `SM90_LOCAL_MODEL` 指定。启动器校验权重、数据集、checkpoint 所需磁盘空间，并预热权重页缓存。
2. 在仓库执行下面命令。保留打印的 job 路径。一次启动器调用完成三臂，包括采样、验收和导出。

~~~bash
set -eo pipefail
git fetch origin main
book=docs/trace_executor_20261119/SM90_BS64_M16_ABSOLUTE_AUCTION.md
rev=$(git log -1 --format=%H origin/main -- "$book")
test -n "$rev"
job=$(mktemp -d /mnt/fuse/sm90-bs64-abs-auction-XXXXXXXX)
echo "$job"
git worktree add --detach "$job/code" "$rev"
cd "$job/code"
rc=0
bash scripts/sm90/run_full_model_four.sh --absolute-bs64 "$job" > "$job/launcher.log" 2>&1 || rc=$?
echo "$rc" > "$job/exit-code.txt"
exit "$rc"
~~~

3. 查看 `$job/bs512.log` 与各臂 `runner.log`。历史路由和反馈输入库可用时，校验哈希后复用；已清理时，由本次 RR 正式运行建立共同参考。两套 KV 边界由本次 RR 发布。三臂必须通过相同请求分片、路由 ID/权重、逻辑专家需求、两套 KV、逻辑权重、预热与正式 native top‑1 校验。独立核对实际 prepared graph 的 grid 与 M。RR 与 ECO 按各自的 1/8 槽政策核对实际放置；两条 ECO 的已安装槽顺序须完全相同。记录运行提交及环境。执行者仅可修保持语义的编译故障，附首错、修复 diff 和实际 SHA。遇到其他故障保留已完成臂、原始输入、raw 和日志并回执。

## 采样和比较

- 每臂仅在重排后第 2 个正式 replay 开 torch.profiler 和逐 CTA 采样。层编号从 0 开始，交付第 8、20、32 层，每个文件含八个 rank。总览保留同轨的 count exchange / pull token、shared L1、shared L2、wait token、routed GEMM、combine，以及 ECO 的 plan。routed 开始与结束取自首个有效 routed CTA 和末个 CTA 的设备时钟，包含 L2 尾部 push。逐 CTA absolute 图在此基础上显示逐槽 pull、等待 plan、逐 M 块发布、领号、各 CTA 的 L1/L2 tile 和 L2 push。用各 rank 的 Kineto baseTimeNanoseconds 对齐并保留跨 rank 启动偏差。
- 各臂的 trace 代码相同口径编译。主表统一取测量步 11–1000，共 990 步、39,600 个层调用，完整避开含 profiler 启停、RPC、回读、导出在内的首个 10 步计时桶。逐调用取八 rank 最大的 graph 起点至 combine 结束，再对调用取均值。三段拆分取该调用同一个最慢 rank。回执列完整 MoE、三段耗时、整步、token IR、总/峰值 M 块、活跃槽、M 块 IR、ECO routed MAE、成交及小额成交次数。与 RR 比较两臂，再比较 ECO 关相对开的变化，正号为耗时增加。
- 各采样层列当层实际最慢 rank 及其 token、M 块、活跃槽。对照该 rank 的 plan/dispatch、首个就绪块、首次领号、最长 tile 空挡和其中有已发布未领取任务的时长。区分单 CTA 空挡、所有计算 CTA 同时无记录 tile，以及已经被预领的 tile。说明三层的现象是否与 39,600 个调用的分段均值同方向，按实测报告。

## 交付

`$job/delivery-512/bs512/main_table.csv` 应有三行。每臂 `perfetto/` 有 3 个 `replay2-layerNN.perfetto.json`、3 个 `replay2-layerNN.absolute.perfetto.json` 和 3 个 `replay2-layerNN.ranks.json`。八 rank 的物理槽计数、设备 epoch、逐 tile 发布/领取和 L2 push 均通过校验后，归档 delivery 与 SHA256SUMS 至 `docs/trace_executor_20261119/sm90_bs64_m16_absolute_auction_results/`。回执推送至 `docs/trace_handover_20261119/REPLY_SM90_BS64_M16_ABSOLUTE_AUCTION.md`，直接列九个 absolute JSON 的 GitHub 页面地址，附主表、最慢 rank 分析、三臂状态与清理结果。

若三个模型进程均成功、仅离线导出失败，保留 `bs512/state-path.txt` 指向的原始 Kineto、fine 记录及各臂 NPZ。修复解析后可在原 worktree 加载 `scripts/env.sh`，运行 `"$GC_ENV/bin/python" scripts/sm90/bs64_absolute.py "$job/delivery-512/bs512"` 重建交付。回执验收后清理本作业私有 KV、临时 profile 与进程，保留已引用的历史输入库以及归档结果。
