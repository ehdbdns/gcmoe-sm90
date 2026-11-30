# SM90 任务 · H20 EP8 · BS64/rank · ECO8 dispatch 两张表

在同一组空闲 H20 上依次重测下面两臂。判断目的卡连续读取来源计数、dispatch 复用静态副本描述后，能否提前开始拉 token，并降低完整 MoE 耗时。计算提交为 `adcc052e4f60ec42e438c4bf901d62001603ccc5`。最近一次同配置的旧实现为 455.741 µs/层，可用于检查数量级。结论采用本轮实测基线。[历史回执](../trace_handover_20261119/REPLY_SM90_H20_SELF_ROUTE_PAIR.md)

| 顺序 | 臂 | `GC_MOE_SM90_DISPATCH_TABLES` | dispatch 取得信息的方式 |
|---|---|---:|---|
| 1 | eco8_static | 0 | 从 EcoMeta 扫副本，拉一个槽前分别向 8 个源 rank 读计数 |
| 2 | eco8_dispatch_tables | 1 | 从按层紧凑索引直接枚举活跃副本，拉一个槽前在目的卡连续读 8 个计数 |

两臂均启用优化后的静态表 plan，关闭 receiver self-route。保持源端推送 source index 和目的端 TMA 拉 token。候选臂在每个源 rank 的 exchange 汇齐本地 CTA 后，把最终计数写进各目的卡的 `[epoch % 2, 本地物理槽, 源 rank]`，再发布原有的 source-ready 信号。每轮都写入零计数。新表的写入和发布均计入 exchange 与完整 MoE。

### 配置与测量

- DeepSeek‑V4.1‑Flash，EP8，每 rank 64 条独立流，全局 512 条，top‑6。每 rank 有 8 个冗余槽，共 56 个物理槽。每臂统计 1,000 步，安装逐层 EPLB placement 后连续测量 1,000 步 × 40 层，沿用完整 decode CUDA Graph 和连续 KV。
- Routed M=16，shared M=32，144 个 routed compute CTA。通信分区 6 个 SM，1 个 plan CTA 取自通信分区，3 个 exchange CTA。保留 shared L1 → exchange → plan 的入图顺序、整 M 块拍卖、价格 `T + 26M + A`、slack 43 和两笔峰值修正。
- 第一臂记录两个阶段逐 rank 的路由 ID 和 gate 权重，第二臂按步、层和源 rank 回放。脚本检查逐层 placement、实际槽计数、拍卖及修正、预测成本、最终 quota 及起点。最后一个测量步的最后一层核对 3,072 个实际来源坐标及其权重，并逐元素核对候选臂的 8 × 56 × 8 个来源计数。
- 保留主表各项指标。完整 MoE 对每次调用取八卡最大 graph 起点到 combine 结束跨度，再在 40,000 次调用上取均值。列出两臂绝对值、相对基线的带符号变化及 20 个连续 50 步窗口中候选更快的窗口数。百分比为 `100 × (候选 / 基线 − 1)`。
- 计时结束后，两臂用测量第 1,000 步的路由再回放一次，采第 8 层（从 0 起）kernel 和逐 CTA 的绝对时间 Perfetto。每个 rank 以本次 graph 的设备起点为零，单独标记发出首个 token 激活 TMA 的时刻，routed 跨度从第一个 CTA 领取并开始执行的 tile 计起。回执列 exchange 本体、首个 TMA、首个 routed tile、正式窗口 routed 跨度。逐 rank JSON 同时列 token 数、M 块数和活跃槽数。
- 这两项表改动合在同一个开关内。以完整 MoE 衡量净收益，第 8 层用于解释时间变化。

### 在共享节点执行

由 SM90 执行者在原 H20 节点的 tmux 中运行。先确认预约或调度器授予这八张卡。启动器在每臂前持协作锁，两次确认无计算进程、每卡利用率为零且显存占用 ≤1 GiB；忙时在 CPU 侧等待。沿用上轮 env3、模型、两个输入数据集，开启权重预读。沿用节点上可容纳上轮两臂原始文件的磁盘。可设置 `H20_CHECKOUT`、`SM90_LOCAL_MODEL`、`SM90_LIVE_DATASET` 指向同一版本的现有文件。

~~~bash
set -eo pipefail
rev=adcc052e4f60ec42e438c4bf901d62001603ccc5
checkout=${H20_CHECKOUT:-/mnt/fuse/sm90-self-route-bs64-63476493/code}
job="/mnt/fuse/sm90-dispatch-tables-bs64-${rev:0:8}"
mkdir -p "$job"
git -C "$checkout" fetch origin main
if [[ ! -e "$job/code/.git" ]]; then
  git -C "$checkout" worktree add --detach "$job/code" "$rev"
fi
if [[ ! -e "$job/publish/.git" ]]; then
  git -C "$checkout" worktree add --detach "$job/publish" origin/main
fi
cd "$job/code"
test "$(git rev-parse HEAD)" = "$rev"
test -z "$(git status --porcelain)"
rc=0
OPENBLAS_NUM_THREADS=1 bash scripts/sm90/run_live_grid.sh "$job" --dispatch-table-pair 2>&1 | tee -a "$job/launcher.log" || rc=$?
echo "$rc" > "$job/exit-code.txt"
~~~

启动器会续用同一 job 中已完成的臂。执行者只负责执行和提交回执。仅在编译失败时可作不改变语义的最小修复，记录原始报错、完整 diff 和两臂的实际代码版本。其余失败保留日志和现场，按下方命令提交。GPU 工作结束即释放本任务的进程和预约，保留共享环境、缓存和私有测量数据。

### 上传回执

在刚才的 shell 继续执行。原始 NPZ 和路由 bank 保留在 H20 本机，公开两行主表、20 个 50 步窗口、plan 分段、配对检查与两臂的图。

~~~bash
set -eo pipefail
pub="$job/publish"
archive=docs/trace_executor_20261119/sm90_h20_dispatch_tables_pair_results
reply=docs/trace_handover_20261119/REPLY_SM90_H20_DISPATCH_TABLES_PAIR.md
git -C "$pub" fetch origin main
git -C "$pub" rebase origin/main
mkdir -p "$pub/$archive"
if [[ -d "$job/comparison" ]]; then cp -a "$job/comparison/." "$pub/$archive/"; fi
for f in measurement.sha hardware.csv exit-code.txt; do
  if [[ -f "$job/$f" ]]; then cp "$job/$f" "$pub/$archive/"; fi
done
tail -60 "$job/launcher.log" > "$pub/$archive/launcher-tail.txt"
for arm in eco8_static eco8_dispatch_tables; do
  src="$job/bs64/$arm"
  mkdir -p "$pub/$archive/$arm"
  for f in row.json run.json; do
    if [[ -f "$src/$f" ]]; then cp -L "$src/$f" "$pub/$archive/$arm/"; fi
  done
  if [[ -f "$src/last-attempt/runner.log" ]]; then
    tail -80 "$src/last-attempt/runner.log" > "$pub/$archive/$arm/runner-tail.txt"
  fi
done
python3 - "$pub/$archive" "$pub/$reply" "$job" <<'PY'
import csv, json, sys
from pathlib import Path
data, reply, job = map(Path, sys.argv[1:])
checks = data / "checks.json"
ok = (job / "exit-code.txt").read_text().strip() == "0" and checks.is_file() and json.loads(checks.read_text())["paired"]
rows = []
if (data / "main_table.csv").is_file():
    with (data / "main_table.csv").open() as f:
        rows = list(csv.DictReader(f))
ok = ok and len(rows) == 2
text = ["# SM90 · H20 ECO8 dispatch 两张表对比回执", "", "状态 " + ("配对通过" if ok else "未完成或配对未通过"),
        "", f"原始文件保存在 H20 的 `{job}`。", ""]
if rows:
    text += ["| 臂 | 完整 MoE µs/层 | 相对静态表基线 | Plan 峰值均值 µs | 相对静态表基线 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        def delta(key):
            return f"{float(r[key]):+.2f}%" if ok else "待核对"
        text.append(f"| {r['arm']} | {float(r['moe_us']):.3f} | {delta('vs_static_moe_pct')} | "
                    f"{float(r['plan_peak_us']):.3f} | {delta('vs_static_plan_pct')} |")
text += ["", "[主表、配对核对、分阶段时间和运行日志](../trace_executor_20261119/sm90_h20_dispatch_tables_pair_results/)"]
if ok:
    before, after = rows
    with (data / "windows.csv").open() as f:
        windows = list(csv.DictReader(f))
    wins = sum(float(w["vs_static_moe_pct"]) < 0 for w in windows)
    delta = lambda k: float(after[k]) - float(before[k])
    text += ["", f"完整 MoE 变化 {delta('moe_us'):+.3f} µs/层，20 个窗口中有 {wins} 个更快。",
             f"第 8 层 exchange 八卡均值变化 {delta('layer8_exchange_mean_us'):+.3f} µs，"
             f"八卡最晚首个 token TMA 发起变化 {delta('layer8_peak_graph_to_first_pull_us'):+.3f} µs，"
             f"八卡最晚首个 routed tile 的相对起点变化 {delta('layer8_peak_graph_to_first_routed_us'):+.3f} µs。",
             f"正式窗口最慢 rank 的 routed 跨度变化 {delta('routed_us'):+.3f} µs。", ""]
    for arm in ("eco8_static", "eco8_dispatch_tables"):
        prefix = "../trace_executor_20261119/sm90_h20_dispatch_tables_pair_results/" + arm + "/layer08."
        text.append(f"- {arm} · [kernel Perfetto]({prefix}kernel.perfetto.json) · [CTA Perfetto]({prefix}absolute.perfetto.json) · [各 rank 的 token 和 M 块]({prefix}ranks.json)")
reply.write_text("\n".join(text) + "\n")
PY
cd "$pub"
git add -f -- "$archive" "$reply"
if ! git diff --cached --quiet; then git commit -m "[SM90] Report BS64 H20 ECO8 dispatch table pair"; fi
git fetch origin main
git rebase origin/main
git push origin HEAD:main
~~~
