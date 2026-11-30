# SM90 执行任务 · H20 EP8 · BS64/rank · 静态表 ECO8 对比 self-route

新测两臂，用同批重测的静态表 ECO8 判断 self-route 对完整 MoE 的净收益。上轮扫描版 **460.171 µs/层**、静态表版 **456.905 µs/层**，plan 的八卡峰值均值分别为 **137.905 µs** 和 **43.414 µs**。H20 EP8 ECO 现已默认使用按层预建的静态副本表。计算版本为 `63476493991d40d351390d022312d963e64afc78`。[上轮回执](../trace_handover_20261119/REPLY_SM90_H20_STATIC_REPLICA_PAIR.md)

| 次序 | 臂 | 静态副本表 | self-route | 索引如何到达目的 rank |
|---|---|---:|---:|---|
| 1 | eco8_static | 开 | 关 | 源端向各活跃副本推索引，目的端读取来源计数 |
| 2 | eco8_selfroute | 开 | 开 | 目的端用 TMA 从各源读取 top‑6 ID，在本地生成各槽的来源索引和计数 |

### 固定配置与观测口径

- DeepSeek‑V4.1‑Flash，8 张 H20。每 rank 64 条独立流，全局 512 条，top‑6，每层 3,072 个路由。EPLB 8 个冗余槽/rank，共 56 槽/rank。每臂先统计 1,000 步，逐层安装 placement，再测 1,000 步 × 40 层，连续 KV、完整 decode CUDA Graph。
- Routed M=16、shared M=32、144 个 routed compute CTA、6 个通信 SM，1 个 plan CTA 从 dispatch 分区取得。两臂保持 shared L1 → exchange → plan 的入图顺序和相同的角色网格。whole-block 拍卖，线性价格 `T + 26M + A`，slack=43，沿用两笔峰值修正。
- 唯一实验开关为 `GC_MOE_SM90_SELF_ROUTE`。同样的 3 个 exchange CTA 轮流负责 8 个源。新臂每个目的 rank 从每个源读取一次 64 × 6 个 int64 ID，即 3 KiB，按源 token/gate 的顺序编号。单副本在本地索引建好后可 pull；多副本需等自己的配额。plan 继续交换拍卖需要的计数。两臂的 payload 都沿用原来的 TMA pull。
- 第一臂记录统计和测量两个窗口的源端路由 ID、顺序和权重。第二臂按相同的步、层、rank、token 回放。核对 placement、40,000 次各槽收 token 数、拍卖、修正、最终 quota/起点/状态。在最后一个测量步的最后一层，根据实际 pull 元数据逐条核对 3,072 个来源坐标、目的专家和 gate 权重。
- 两臂均在计时后用**测量第 1,000 步的路由**原地再采一次第 8 层（层号从零起）。输出 kernel 与逐 CTA Perfetto、每 rank 的 token/M 块/活跃槽，以及 exchange 本体耗时和至首个 routed tile 的时间。图的时间零点是各 rank 自己的 graph 起点。exchange 的角色跨度还可能包含等 plan CTA 入场，单独读取的 exchange 本体打点用于解释索引阶段。

### 在共享节点执行

由 SM90 执行者在原 H20 节点的 tmux 中运行。先确认预约或调度器授予这八张卡。启动器在每臂前持协作锁，两次确认无计算进程、每卡利用率为零且显存占用 ≤1 GiB；忙时在 CPU 侧等待。沿用上轮 env3、模型、两个输入数据集，开启权重预读。新作业建议预留至少 5 GiB 空间存放路由和测量结果，另计 worktree。可设置 `H20_CHECKOUT`、`SM90_LOCAL_MODEL`、`SM90_LIVE_DATASET` 指向同一版本的现有文件。

~~~bash
set -eo pipefail
rev=63476493991d40d351390d022312d963e64afc78
checkout=${H20_CHECKOUT:-/mnt/fuse/sm90-live15-t9vRu0Y/code}
job="/mnt/fuse/sm90-self-route-bs64-${rev:0:8}"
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
OPENBLAS_NUM_THREADS=1 bash scripts/sm90/run_live_grid.sh "$job" --self-route-pair 2>&1 | tee -a "$job/launcher.log" || rc=$?
echo "$rc" > "$job/exit-code.txt"
~~~

启动器会续用同一 job 中已完成的臂。执行者只负责执行和提交回执。仅在编译失败时可作不改变语义的最小修复，记录原始报错、完整 diff 和两臂的实际代码版本。其余失败保留日志和现场，按下方命令提交。GPU 工作结束即释放本任务的进程和预约，保留共享环境、缓存和私有测量数据。

### 上传回执

在刚才的 shell 继续执行。原始 NPZ 和路由 bank 保留在 H20 本机，公开两行主表、20 个 50 步窗口、plan 分段、配对检查与两臂的图。

~~~bash
set -eo pipefail
pub="$job/publish"
archive=docs/trace_executor_20261119/sm90_h20_self_route_pair_results
reply=docs/trace_handover_20261119/REPLY_SM90_H20_SELF_ROUTE_PAIR.md
git -C "$pub" fetch origin main
git -C "$pub" rebase origin/main
mkdir -p "$pub/$archive"
if [[ -d "$job/comparison" ]]; then cp -a "$job/comparison/." "$pub/$archive/"; fi
for f in measurement.sha hardware.csv exit-code.txt; do
  if [[ -f "$job/$f" ]]; then cp "$job/$f" "$pub/$archive/"; fi
done
tail -60 "$job/launcher.log" > "$pub/$archive/launcher-tail.txt"
for arm in eco8_static eco8_selfroute; do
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
text = ["# SM90 · H20 ECO8 self-route 两臂回执", "", "状态 " + ("配对通过" if ok else "未完成或配对未通过"),
        "", f"原始文件保存在 H20 的 `{job}`。", ""]
if rows:
    text += ["| 臂 | 完整 MoE µs/层 | 相对静态表基线 | Plan 峰值均值 µs | 相对静态表基线 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        def delta(key):
            return f"{float(r[key]):+.2f}%" if ok else "待核对"
        text.append(f"| {r['arm']} | {float(r['moe_us']):.3f} | {delta('vs_static_moe_pct')} | "
                    f"{float(r['plan_peak_us']):.3f} | {delta('vs_static_plan_pct')} |")
text += ["", "[主表、配对核对、分阶段时间和运行日志](../trace_executor_20261119/sm90_h20_self_route_pair_results/)"]
if ok:
    before, after = rows
    with (data / "windows.csv").open() as f:
        windows = list(csv.DictReader(f))
    wins = sum(float(w["vs_static_moe_pct"]) < 0 for w in windows)
    delta = lambda k: float(after[k]) - float(before[k])
    text += ["", f"完整 MoE 变化 {delta('moe_us'):+.3f} µs/层，20 个窗口中有 {wins} 个更快。",
             f"第 8 层 exchange 八卡均值变化 {delta('layer8_exchange_mean_us'):+.3f} µs，"
             f"八卡最晚首个 routed tile 的相对起点变化 {delta('layer8_peak_graph_to_first_routed_us'):+.3f} µs。",
             f"正式窗口最慢 rank 的 routed 跨度变化 {delta('routed_us'):+.3f} µs。", ""]
    for arm in ("eco8_static", "eco8_selfroute"):
        prefix = "../trace_executor_20261119/sm90_h20_self_route_pair_results/" + arm + "/layer08."
        text.append(f"- {arm} · [kernel Perfetto]({prefix}kernel.perfetto.json) · [CTA Perfetto]({prefix}absolute.perfetto.json) · [各 rank 的 token 和 M 块]({prefix}ranks.json)")
reply.write_text("\n".join(text) + "\n")
PY
cd "$pub"
git add -f -- "$archive" "$reply"
if ! git diff --cached --quiet; then git commit -m "[SM90] Report BS64 H20 ECO8 self-route pair"; fi
git fetch origin main
git rebase origin/main
git push origin HEAD:main
~~~

以 40,000 次调用逐次取八个 rank 的最大 graph→combine 耗时，再求均值。相对变化按 `100 × (self-route / 同批基线 − 1)` 计算，负数表示提速。回执给出绝对差、百分比、20 个窗口中快了几个，同时列出 exchange、首个 routed tile 和 routed 跨度的变化。配对失败则报告失败项；保留两臂原始值供排查。
