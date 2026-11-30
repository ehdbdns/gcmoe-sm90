# SM90 任务 · H20 EP8 · 每卡 BS64 · ECO8 combine

只新增一臂 `eco8_eager_combine`。复用上一轮静态副本表基线 `eco8_static` 的两阶段路由和计时，比较完整 MoE 以及 routed 结束到 combine 结束的尾段。历史基线分别为 **457.633 µs/层**和 **33.100 µs/层**。计算版本为 `42a3ae0f8d7ee1ae221d02b370ce056f03b9e0e0`。[H20 基线回执](../trace_handover_20261119/REPLY_SM90_H20_DISPATCH_TABLES_PAIR.md)

| 项目 | 固定设置 |
|---|---|
| 负载 | DeepSeek‑V4.1‑Flash，八张 H20，每 rank 64 条不同流，全局 512，top‑6 |
| 路由和计算 | 每 rank 8 个冗余槽，逐层 EPLB 放置，ECO 静态副本表，整 M 块拍卖，价格 T + 26M + A，slack 43，两笔峰值修正 |
| 调度 | Routed M16，shared M32，144 个 routed CTA，通信分区 6 SM，plan 从通信分区取 1 个 CTA，沿用基线 split shared 和 graph |
| 测量 | 1,000 步统计 + 1,000 步正式测量，连续 KV，40,000 次 MoE；分别回放历史 stats 和 measure 的源路由 ID 与 gate 权重 |
| 开关 | 候选仅打开 `GC_MOE_SM90_EAGER_COMBINE=1`；self-route 和 dispatch 的两张表均为 0 |

每个 combine warp 处理一条 token 的 256 个隐藏维度。共享分支和对应写入 rank 已就绪的 routed 槽可以先用 TMA 读取；其余有效槽等待其可能写入的 rank。八卡都已就绪时走直接向量求和。按原 top‑k 顺序在 FP32 累加，routed 转 BF16 后加 shared。负责清理的线程仍会等待全部 peer，随后才允许下一轮复用缓冲区。

### 1. 执行

由 SM90 执行者在上轮 H20 节点的 tmux 运行。先确认调度器或预约系统已授予同一组八张空闲 H20。若任一卡被占用或已有预约，在 CPU 端等待，保留其他用户进程。启动器核对卡序、持八卡协作锁、两次检查占用并预读权重。沿用上轮 env3、模型和数据集。可用 `H20_STATIC_ARM` 指定同一基线归档的新位置；启动器会核对公开的 run、row 及回放所需的本地文件。若缺归档，按第 2 节回传缺失路径。保留历史归档以便复核。

~~~bash
set -eo pipefail
rev=42a3ae0f8d7ee1ae221d02b370ce056f03b9e0e0
previous=/mnt/fuse/sm90-dispatch-tables-bs64-adcc052e
checkout=${H20_CHECKOUT:-"$previous/code"}
history=${H20_STATIC_ARM:-"$previous/bs64/eco8_static/finished"}
job="/mnt/fuse/sm90-eager-combine-bs64-${rev:0:8}"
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
OPENBLAS_NUM_THREADS=1 bash scripts/sm90/run_live_grid.sh "$job" --combine-port "$history" 2>&1 | tee -a "$job/launcher.log" || rc=$?
echo "$rc" > "$job/exit-code.txt"
~~~

执行者仅可处理编译失败引起的最小兼容修复。如需修复，在独立提交记录原始报错、修改 diff 和新 SHA，用新 SHA 对应的作业目录重跑候选一次。其他故障保留日志和现场并回执。作业结束或失败时释放本任务的八卡进程和预约；共享环境、权重缓存和历史归档留在原处。

### 2. 回传

主指标为每次 MoE 调用八卡中最大的 graph 起点到 combine 结束耗时，在 40,000 次调用上取均值。另列同一慢 rank 的 routed 后尾段。20 个窗口各覆盖连续 50 个 decode 步，与历史相同步段对比。表内 `graph_slow_ready_wait_us` 在基线记录数学线程等八卡的时间，在候选记录清理线程等八卡的时间，两者的等待位置已随算法改变。

测量后回放相同末步路由一次。第 8 层输出 kernel Perfetto、逐 CTA absolute Perfetto 和各 rank 的 token、M 块数。第 39 层用原顺序重新求和，强制覆盖分批 TMA 路径，逐位校验每 rank 的 327,680 个 BF16 输出，八卡总计 2,621,440 个。候选通过条件为八卡计数齐全、差异与非有限值均为零，且统计与测量路由、放置、逐槽行数、拍卖及两笔修正、最终 quota 与起点校验通过。耗时快慢只在校验通过后发布。

在同一 shell 执行下列命令提交回执。原始路由和权重保存在执行机。若运行失败，保留首个错误、退出码、可用的输出审计和日志。

~~~bash
set -eo pipefail
pub="$job/publish"
archive=docs/trace_executor_20261119/sm90_h20_eager_combine_results
reply=docs/trace_handover_20261119/REPLY_SM90_H20_EAGER_COMBINE.md
git -C "$pub" fetch origin main
git -C "$pub" rebase origin/main
mkdir -p "$pub/$archive"
if [[ -d "$job/comparison" ]]; then cp -a "$job/comparison/." "$pub/$archive/"; fi
for f in measurement.sha hardware.csv exit-code.txt; do
  if [[ -f "$job/$f" ]]; then cp "$job/$f" "$pub/$archive/"; fi
done
tail -80 "$job/launcher.log" > "$pub/$archive/launcher-tail.txt"
src="$job/bs64/eco8_eager_combine/last-attempt"
if [[ -d "$src" ]]; then
  mkdir -p "$pub/$archive/eco8_eager_combine"
  for f in "$src"/combine-audit-r*.json; do
    if [[ -f "$f" ]]; then cp "$f" "$pub/$archive/eco8_eager_combine/"; fi
  done
  if [[ -f "$src/runner.log" ]]; then
    tail -80 "$src/runner.log" > "$pub/$archive/runner-tail.txt"
    if [[ $(cat "$job/exit-code.txt") != 0 ]]; then
      rg -n -m 5 -i 'error|exception|traceback|assert|failed' "$src/runner.log" > "$pub/$archive/first-errors.txt" || true
    fi
  fi
fi
python3 - "$job" "$pub/$archive" "$pub/$reply" <<'PY'
import csv, json, sys
from pathlib import Path
job, data, reply = map(Path, sys.argv[1:])
rc = (job / "exit-code.txt").read_text().strip()
checks = data / "checks.json"
ok = rc == "0" and checks.is_file() and json.loads(checks.read_text())["paired"]
arms = ["eco8_static", "eco8_eager_combine"]
rows = []
if (data / "main_table.csv").exists():
    with (data / "main_table.csv").open() as f:
        rows = list(csv.DictReader(f))
ok = ok and [r["arm"] for r in rows] == arms
url = "../trace_executor_20261119/" + data.name
lines = ["# SM90 · H20 EP8 · ECO8 combine 回执", "",
         f"状态 {'通过' if ok else '未通过'}。退出码 {rc}。原始文件位于 `{job}`。", "",
         f"[主表、检查与日志]({url}/)"]
if ok:
    lines += ["", "| 臂 | 完整 MoE µs/层 | 相对历史 | routed 后尾段 µs/层 |",
              "|---|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['arm']} | {float(r['moe_us']):.3f} | {float(r['vs_static_moe_pct']):+.3f}% | {float(r['post_routed_us']):.3f} |")
    with (data / "windows.csv").open() as f:
        wins = sum(float(w["vs_static_moe_pct"]) < 0 for w in csv.DictReader(f))
    lines += ["", f"候选在 {wins}/20 个对应历史窗口更快。旧臂复用上批实测；本批只测候选。",
              f"[八卡 BF16 输出核对]({url}/eco8_eager_combine/combine-audit.json)", ""]
    for arm in arms:
        base = f"{url}/{arm}/layer08"
        lines.append(f"- {arm} · [kernel]({base}.kernel.perfetto.json) · [absolute]({base}.absolute.perfetto.json) · [各 rank 负载]({base}.ranks.json)")
else:
    lines += ["", f"[启动与预检日志]({url}/launcher-tail.txt)"]
    for name in ("first-errors.txt", "runner-tail.txt", "checks.json"):
        if (data / name).exists():
            lines.append(f"- [{name}]({url}/{name})")
reply.write_text("\n".join(lines) + "\n")
PY
cd "$pub"
git add -f -- "$archive" "$reply"
if ! git diff --cached --quiet; then git commit -m "[SM90] Report H20 BS64 ECO8 combine port"; fi
git fetch origin main
git rebase origin/main
git push origin HEAD:main
~~~
