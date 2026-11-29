# SM90 执行任务 · H20 EP8 · BS256/rank · ECO8 第二笔峰值修正

本次只在 H20 跑 **一臂**，即 `eco_peak2`。使用已有的 `0975926` 回执作为一次修正对照。执行代码固定在 `91f375701f3eb7ef61779ca613d8de453cf24586`。原 15 臂、RR1、普通 ECO8 和一次修正 ECO8 均无本次 GPU 任务。

| 指标 | 历史对照 · 最多一笔 | 本次 · 最多两笔 |
|---|---:|---|
| 完整 MoE，µs/层 | 904.980693 | 实测 |
| 八卡 routed 最大 / 均值，µs | 792.012407 / 777.300812 | 实测 |
| routed 最慢高于八卡均值 | 1.892651% | 实测 |
| 完整 MoE 最慢 rank 的 ready 等待，µs | 20.965218 | 实测 |
| 八卡最长 plan，µs/层 | 129.990990 | 实测 |
| 整步，ms | 330.874394 | 实测 |

第一笔保留原规则。第一笔成交后，plan 从更新后的八个 rank 价格重新选最重 rank；最高与第二高的价格差达到 7 才搜索第二笔。接收槽必须是同专家的现有副本，只可转一个满块或唯一尾块，满足原 slack，且转移后八卡最高价格至少降低 7。7 是基于上轮每调用平均剩余降价 6.84 取整的实验门槛。启动器设置 `GC_MOE_SM90_PEAK_MOVE=1` 和 `GC_MOE_SM90_PEAK_SECOND_MIN_GAIN=7`，每个调用最多再尝试这一笔。

## 执行

在原共享 H20 节点的持久 bash 会话运行。一次仅用站点分配的八张 H20，保留分配的设备掩码。在有其他用户占卡时等待。启动器每臂持协作锁并做间隔五秒的两次空闲检查，进程退出后先释放八卡再做 CPU 汇总。保留本机权重预读和原有 env3。

~~~bash
set -eo pipefail
rev=91f375701f3eb7ef61779ca613d8de453cf24586
job="/mnt/fuse/sm90-bs256-eco8-second-${rev:0:8}"
checkout=/mnt/fuse/sm90-live15-t9vRu0Y/code
mkdir -p "$job"
git -C "$checkout" fetch origin main
if [[ ! -e "$job/code/.git" ]]; then
  git -C "$checkout" worktree add --detach "$job/code" "$rev"
fi
cd "$job/code"
test "$(git rev-parse HEAD)" = "$rev"
control=docs/trace_executor_20261119/sm90_ep8_live_headroom_peak_move_results/trial
test -s "$control/analysis/windows50.csv"
test -s "$control/bs256/eco_peak/row.json"
test "$(cat "$control/measurement.sha")" = 0bfd3f6048acd61cf7cee36b42b61227634851d2
rc=0
OPENBLAS_NUM_THREADS=1 bash scripts/sm90/run_live_grid.sh "$job" --second-peak 2>&1 | tee -a "$job/launcher.log" || rc=$?
echo "$rc" > "$job/exit-code.txt"
test "$rc" = 0
~~~

如旧 worktree 已清理，`checkout` 可指向节点上任一此仓库的 Git checkout。比较所需的历史聚合数据已随代码提交。使用相同 job 目录恢复断线。若本臂已有 `run.json`，启动器会复用已完成测量；若仅导出或上传失败，直接复用该 attempt 的 NPZ。以下命令在 CPU 上重新生成两份报告。

~~~bash
cd "$job/code"
py=/home/admin/workspace/aop_lab/app_source/gc_moe_rtp_ep8_20261031/env3/bin/python
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" scripts/sm90/live_grid_report.py arm "$job/bs256/eco_peak2/finished"
"$py" scripts/sm90/live_headroom.py "$job" "$job/analysis" --second-peak
~~~

每卡 256 个独立流，全局 2,048，DeepSeek‑V4.1‑Flash，EP8、top‑6、M64、72 routed CTA，逐层 EPLB 放置、每 rank 8 个额外槽。维持线性价格 `T+26M+A`、slack 91、整块拍卖、尾部 L1 优先、split shared、plan 从 dispatch 占 1 SM、CUDA Graph、stream 和同样的 ready 计时。与一次修正臂相同，正式运行是 1,000 步统计 + 1,000 步测量，每步 40 层，独立 greedy 生成、32-token 提示、进程内 KV。跳过跨臂输入输出审计。执行者仅可修保持语义的编译错误，附首错、最小 diff 和实际代码版本。其他失败保留原始日志与已完成数据并回执。

## 回执

写入 `docs/trace_handover_20261119/REPLY_SM90_BS256_ECO8_SECOND_PEAK.md`，把新结果存入 `docs/trace_executor_20261119/sm90_bs256_eco8_second_peak_results/`，从单独发布 worktree 推到 GitHub main。提交五份 analysis CSV、该臂的 run.json / row.json、hardware.csv、measurement.sha、退出码、节点 job 路径和八卡释放状态。逐 rank NPZ 与安装槽表保留在节点。

1. 并列历史一次与新二次修正的完整 MoE µs/层、routed 最大/均值/超均值百分比、最慢 rank 的 ready 等待、plan 最长时间、整步 ms、token IR、总 M/峰值 M、活跃槽、拍卖与 routed MAE。两项主要判据分别是完整 MoE 低于 904.980693 µs 和 routed 超均值低于 1.892651%。`comparison.csv` 已给出有符号变化，百分比的差用百分点表示。列出相对历史同编号的 20 个窗口、40 层分别有多少更快，保留独立运行的限制。
2. 新臂列出 `repair_moved`、`repair_gain`（第一笔）、`second_scanned`、`second_moved`、`second_gain`（第二笔）。比例分母为全部 40,000 次调用，降价单位为价格。原始 ready 记录沿用六个 64 位字，软件解开两笔的独立计数，检查八卡一致、实际峰值与两笔降价之和吻合；CPU 还会检查 warm 调用若第二笔未成交，最终配额上确实没有收益至少为 7 的合法单笔搬移。
3. 直接用 `second_moved` 报实际第二笔成交率。`calls_with_move` 表示从最终配额出发仍可再降价的比例。plan 时间按层报告，其变化可与 routed 峰值、ready 等待和整层时间分别对照。
