# SM90 执行任务 · H20 EP8 · ECO 均衡收益与单次峰值修正

由正在运行 live15 的 H20 执行者接手。先用 CPU 分析已完成的真实 decode，立即提交第一份回执。原 15 臂及其失败重试优先。原任务结束后，选一个 BS 在空闲的同一组八卡上串行做三个对照。测量代码固定为 `0bfd3f6048acd61cf7cee36b42b61227634851d2`。

## 为什么测这三臂

原回执每次先选完整 MoE 最慢的 rank，再报告它的 routed 跨度。历史每卡 BS64、M16、排除前 10 步后，RR1 的这个 rank 只有 6.92% 的调用也是 routed 最慢 rank。RR1 的八卡 routed 最大值/均值是 391.53/369.26 µs，开启尾部 L1 优先的历史 ECO 是 378.00/369.03 µs。这两次独立生成的工作量可以分别从自己的八卡记录重建。当前 live15 的相同指标由第一阶段直接计算。

ECO 采用线性价格 `P = T + 26 M + A`。现有整块拍卖在源槽同时持有满块和尾块时优先报尾块。新开关在正常 warm 拍卖结束后，对唯一价格最高的 rank 枚举可达副本，比较搬一个满块或该专家唯一尾块，每次最多成交一笔。只有八卡最大价格严格下降、接收 rank 在原 slack 内才成交。尾块作为整体迁移，现有细粒度拍卖开关保持 0。

历史每卡 BS128 的 ECO8 留有实际槽表和每槽 token。在 40,000 次调用中，29,084 次满足当前整块配额约束。按本次规则在这些调用上重算，平均价格峰值 2283.555，单次搬移可平均下降 14.316（0.627%），有下降的调用占 91.834%。固定放置的子集下界为 2238.857，意味着这个子样本的价格峰值至多再降 1.957%。本轮用实际的 plan 和完整 MoE 时间判断支付这笔计算开销是否值得。

## 第一步　立即用 CPU 读取原作业

在 H20 节点的持久 bash 会话执行以下命令。独立 worktree 用于本次分析和三臂，原作业继续使用它自己的代码、进程和输出目录。

~~~bash
set -eo pipefail
live=/mnt/fuse/sm90-live15-t9vRu0Y
rev=0bfd3f6048acd61cf7cee36b42b61227634851d2
diag="${live}-headroom-${rev:0:8}"
py=/home/admin/workspace/aop_lab/app_source/gc_moe_rtp_ep8_20261031/env3/bin/python
mkdir -p "$diag"
git -C "$live/code" fetch origin main
if [[ ! -e "$diag/code/.git" ]]; then
  git -C "$live/code" worktree add --detach "$diag/code" "$rev"
fi
test "$(git -C "$diag/code" rev-parse HEAD)" = "$rev"
cd "$diag/code"
cpu() { env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 "$py" "$@"; }
cpu scripts/sm90/live_headroom.py "$live" "$diag/interim" | tee "$diag/interim.log"
test -s "$diag/interim/study-bs.txt"
if [[ ! -s "$diag/bs.txt" ]]; then cp "$diag/interim/study-bs.txt" "$diag/bs.txt"; fi
bs=$(cat "$diag/bs.txt")
[[ $bs == 128 || $bs == 256 ]]
~~~

脚本读取 `bs*/{rr,eco}/finished/s*-r*.npz` 和相应元数据。每臂覆盖 1,000 测量步 × 40 层。将 `interim/{summary,layers,windows50,rank_layers,differences}.csv` 和选中的 `bs.txt` 立即提交至下方回执位置。两档 BS128/256 都已有 RR 与 ECO 配对。选择当前 ECO 的 `routed_gap_us / moe_us` 较大的一档，写入 `bs.txt` 后固定。若原始目录缺失，在已有 `finished` 和原回执列出的 attempt 中定位真实文件，回报实际路径；保留现有测量。

## 第二步　原任务结束后启动单档三臂

在上述会话继续。先确认原 15 臂和它自己的续跑均正常收尾。如有未完成臂，先依原任务书续跑。读表等待期间让出 GPU。下列检查只读原作业。原数据齐全后，离线导出全量对照到新目录。

~~~bash
all_rows_present() {
  local n arm
  for n in 32 64 128 256 512; do
    for arm in vanilla rr eco; do
      [[ -s "$live/bs$n/$arm/row.json" ]] || return 1
    done
  done
}
until all_rows_present; do sleep 60; done
cpu scripts/sm90/live_headroom.py "$live" "$diag/live15-final" | tee "$diag/live15-final.log"
trial="$diag/trial"
mkdir -p "$trial"
rc=0
OPENBLAS_NUM_THREADS=1 bash scripts/sm90/run_live_grid.sh "$trial" --peak-study "$bs" 2>&1 | tee -a "$diag/trial.log" || rc=$?
echo "$rc" > "$diag/trial-exit-code.txt"
~~~

仅在站点已分配这八张 H20、且无人使用时开始。保留调度器提供的设备可见性。启动器每臂拿协作锁，对全部八卡的其他计算进程、利用率和显存做间隔五秒的两次检查，忙时释放锁等待；每臂进程退出即释放锁，汇总在 CPU 上运行。使用已验证的本机 env3、DeepSeek‑V4.1‑Flash 权重预读和驻留 KV。

| 输出目录 | 放置与调度 | 每卡额外槽 | 峰值修正 | ready 计时 |
|---|---|---:|---:|---:|
| `rr` | 逐层 DeepInfer EPLB + RR | 1 | 关 | 开 |
| `eco` | 逐层 EPLB + 当前整块 ECO | 8 | 关 | 开 |
| `eco_peak` | 逐层 EPLB + 整块 ECO，追加至多一笔修正 | 8 | 开 | 开 |

三臂均为每卡独立流、真实 greedy decode、1,000 步统计 + 1,000 步测量、40 层、每个 BS 使用原任务的 prompt。每卡 BS128 用 M32、144 routed CTA，每卡 BS256 用 M64、72 routed CTA。ECO 使用尾部 L1 优先，plan 从 dispatch 占 1 SM。沿用原任务的 split shared、TMA pull、stream、CUDA Graph 和当前提交顺序。开关由脚本逐臂设置，报告使用 JIT 实际配置。沿用独立生成口径，跳过跨臂 KV/路由回放和公平性读回。

若断线，按第一段命令恢复变量和工作目录，使用同一个 `trial`、同一个 BS 续跑。脚本跳过已有 `row.json` 的臂。若数据齐全而报表失败，先在 CPU 上执行 `cpu scripts/sm90/live_grid_report.py arm "$trial/bs$bs/臂名/finished"`；各臂已有 `finished/row.json` 后执行下列命令即可重新导出。发布时用目录名区分两个 ECO 配置，二者的原始 `run.json` 中基础臂名都是 `eco`。

~~~bash
cpu scripts/sm90/live_headroom.py "$trial" "$trial/analysis" --study "$bs"
~~~

## 回执与判断口径

回执写入 `docs/trace_handover_20261119/REPLY_SM90_EP8_LIVE_HEADROOM_PEAK_MOVE.md`，聚合文件放到 `docs/trace_executor_20261119/sm90_ep8_live_headroom_peak_move_results/`。用独立的发布 worktree 同步最新 main，先提交 CPU 阶段，再追加三臂。提交 `interim/`、`live15-final/`、`trial/analysis/` 的 CSV、选用 BS、三臂的 `run.json` 和 `row.json`、测量 SHA、硬件、退出码及原始文件所在目录。NPZ 与安装后的实际槽表留在节点，回执注明路径。结束时核对本次八卡进程已退出，保留可供复算的作业目录。

1. 主表列出每臂完整 MoE µs/层、八卡 routed 最大/平均/两者差值、整层最慢 rank 与 routed 最慢 rank 的重合比例、token IR、总 M 块/峰值 M 块、峰值活跃槽。列出新 ECO 相对当前 ECO、相对 RR 的有符号 µs 和百分比，负值表示耗时下降。给出 20 个连续 50 步窗口及 40 层的分布，尤其是改善和退化最大的层。各臂独立生成，窗口统计用于观察方向的一致性。
2. 每次用各 rank 自己的时钟先求跨度，再求八卡最大/平均；不同 GPU 的绝对时间戳不能直接相减。`routed_gap_us` 是当前调用保持平均工作时长时、理想均摊可消除的 routed 差值。它是一个参考上限，GPU 空挡、额外工作和阶段重叠会改变完整 MoE 的收益。`placement_lower_price` 用实际安装槽表、专家需求和所有非空 rank 子集计算固定放置下的价格下界；这个下界可能无法取到，单位是价格。
3. 打印 `ready_publish_local_peak_us`（各 rank 自己从 graph 起点到 combine CTA0 的 lane 0 发出 ready 的最大本地跨度）、`graph_slow_ready_wait_us`（完整 MoE 最慢 rank 的 CTA0 数学线程从进入等待至八卡 ready 且同步通过）、`graph_slow_after_ready_us`。这三个数有重叠。上一次回执的 post-routed 含整段 combine，用本次直接记录的 ready 等待判断可归因的部分。
4. ECO 另列原拍卖成交数、新修正评估率/成交率/每调用平均降价（`repair_evaluated`、`repair_moved`、`repair_gain`）、各 rank 中最长的 plan 时间 `plan_peak_us`、实际峰值价格、下界和从最终配额再做一次合法搬移的剩余收益 `available_one_move_gain`。修正只要发生，脚本会核验八卡一致，且修正前价格减降价量等于最终真实配额的峰值。原拍卖和追加修正分别计数。
5. 结论先写新 ECO 的完整 MoE 是否比原 ECO、RR 都快，再说明 routed 峰值、ready 等待或 plan 改变了多少。若只降价格或差异落在窗口波动内，按实回报。算法与配置由仓库维护者修改。执行者只可修保持语义的编译错误，附首错、最小 diff 和实际 revision。其他失败记录出错的命令、已完成臂和可复用的数据目录。
