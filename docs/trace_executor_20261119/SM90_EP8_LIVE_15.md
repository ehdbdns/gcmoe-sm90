# SM90 执行任务 · H20 EP8 · 五档每卡流数 · 15 臂完整模型

在原共享 H20 八卡节点用本地 DeepSeek‑V4.1‑Flash 和 env3。按下表跑 15 个新结果，单机串行，每臂加载模型一次。每档的原生 GC、逐层 EPLB+RR1、逐层 EPLB+ECO8 各跑一次。BS 指每个源 rank 的独立请求数。每个完整 decode 步的 top‑6 路由项总数应为全局流数乘六。

| BS/rank | 全局流数 | routed M | 每臂 routed CTA | ECO slack |
|---:|---:|---:|---:|---:|
| 32 | 256 | 16 | 144 | 43 |
| 64 | 512 | 16 | 144 | 43 |
| 128 | 1,024 | 32 | 144 | 59 |
| 256 | 2,048 | 64 | 72 | 91 |
| 512 | 4,096 | 64 | 72 | 91 |

## 内核和计时

- 三臂使用完整模型、TP8/EP8、FULL_DECODE_ONLY、split shared M32、流式 M 块发布、按 M 块和 N tile 领号、TMA pull、原有 count exchange、72 个 compute SM 和 6 个通信 SM。沿用原来的 graph 角色提交顺序，关闭 SM reuse。三臂每卡额外专家槽分别为 0、1、8。
- ECO 使用线性价格 `T + 26M + A`，slack 为 `M块高度 + 27`。以整 M 块拍卖，`GC_MOE_ECO_FINE_AUCTION=0`。保留 `GC_MOE_SM90_TAIL_L1=1`，pull 结束后优先领取剩余 L1 任务。Plan 从通信分区占 1 SM。M16/M32 的 decode 采用每 compute SM 两个 routed CTA，M64 采用一个。启动后从已编译的实际图读取几何和价格。
- 每臂跑满 1,000 步统计 + 1,000 步正式测量，每步 40 个 MoE 层。RR、ECO 分别从本臂 1,000 步的逐步、逐层专家需求运行 DeepInfer，安装一次放置；原生保留原始放置。各臂用自身的 greedy 输出、实时 gate 和驻留 GPU 的 KV。使用本地权重预读、单个全批图尺寸；跳过跨臂 route/反馈回放、KV 落盘恢复、权重哈希、top‑1 对账及 torch.profiler/absolute trace。
- 每卡 32/64/128 档使用原数据中的 256–2,048 token 提示。每卡 256/512 档各取全局互异的 32-token 真实文本片段，以缩短上次造成请求提前退出的 prefill。每卡 512 采用 4,096 个调度 token 的上限，保证一整步可容纳 4,096 个流。KV 由 vLLM 根据实际剩余显存分配。只统计全部请求同时 decode、零 prefill token、八 rank 均执行完整图的步。
- 首选同一批请求和连续 KV 跑完两窗。若每卡 256/512 档实际出现掉批，驱动丢弃受影响的整段，在同一个模型进程按观察到的容量分段，换回同样数量的独立请求后继续。DeepInfer 仍使用共 1,000 个完整统计步，每层保存时间顺序；正式结果仍取共 1,000 个完整测量步。回执用 `continuous_kv`、`cohorts`、`capacity_restarts` 标明实际情况。一个新批次自身也无法满足全批时，记录失败和最后的 scheduler 计数。

## 执行命令

在 H20 的持久 bash 会话中，从原仓库 checkout 执行。先取得本节点八卡的使用分配，保留站点给出的设备可见性。脚本每臂都取得已有协作锁，再间隔五秒连续检查两次八卡的进程、显存和利用率；任一卡被使用就等待。进程退出后立即解锁，离线汇总在锁外进行。

~~~bash
set -eo pipefail
git fetch origin main
book=docs/trace_executor_20261119/SM90_EP8_LIVE_15.md
rev=$(git log -1 --format=%H origin/main -- "$book")
test -n "$rev"
job=$(mktemp -d /mnt/fuse/sm90-live15-XXXXXXXX)
echo "保留此路径用于续跑 $job"
git worktree add --detach "$job/code" "$rev"
cd "$job/code"
rc=0
bash scripts/sm90/run_live_grid.sh "$job" > "$job/launcher.log" 2>&1 || rc=$?
echo "$rc" > "$job/exit-code.txt"
echo "job=$job exit=$rc"
~~~

使用同一 job 和原 worktree 重新执行 `bash scripts/sm90/run_live_grid.sh "$job"` 即可续跑。已有完整记录的臂自动跳过，已有原始数据而报表失败的臂先离线重新导出。单个运行失败时，启动器保留 `bs*/臂名/attempt-*/runner.log` 并继续后面的独立臂。执行者仅可修正保持语义的编译问题，回传首错、最小 diff 和实际版本。其他故障保留首错、实际完成行数以及卡释放情况。

## 主表与回执

`$job/main_table.csv` 在每臂成功后更新。按 BS 打印完整 MoE µs/层、相对原生与 RR 的有符号百分比（负值更快）、MoE ms/步、整步 ms、token IR、全卡总 M、单 rank 峰值 M、M 块 IR、活跃槽总数及单 rank 峰值。首 CTA 前、routed、末 CTA 至 combine 三段均在该调用的完整 MoE 最慢 rank 上计时。ECO 另列 routed MAE、最慢预测前二命中率、预测 rank 距最慢 rank 的时间差、报价/成交/零成交调用。整层取每次调用的八卡最大跨度再平均，完整 40,000 次调用均纳入。百分比属于各臂独立真实生成的观察值。

将以下文件复制到一个干净的发布 worktree，提交至 `main`；发布时先同步远端的新回执，使用正常快进推送。

- 结果目录为 `docs/trace_executor_20261119/sm90_ep8_live15_results/`，包括 `main_table.csv`、`measurement.sha`、`hardware.csv`、退出状态，以及每个成功臂的 `bs{每卡流数}/{vanilla,rr,eco}/run.json` 和 `row.json`。复制符号链接所指向的实际文件。未完成臂另附首错和日志末尾。
- 在 `docs/trace_handover_20261119/REPLY_SM90_EP8_LIVE_15.md` 写明完成数、15 行观察值、各档是否连续 KV、实际分段数、原始 NPZ 的节点归档位置和结果链接。每臂完整后即可读单行，全部完成后提交总表。
- 整步耗时只含有效 decode，注明大 BS 的提示长度以及任何分段。退出时释放八卡并清理本作业遗留的进程，保留原始 NPZ、日志和测量版本供复核。
