# SM90 执行任务书 · H20 EP8 静态副本表两臂

本轮测量在 DeepSeek‑V4.1‑Flash 的 EPLB + ECO8 中，按层预建副本表能省多少 plan 时间，以及完整 MoE 是否随之提速。计算版本固定为 `6087adb953fbbfce00241c5df07fb4094606e198`。完成条件为两条新测量、配对核对和一份 GitHub 回执。

| 顺序 | 臂 | `GC_MOE_SM90_STATIC_REPLICAS` | GPU plan 如何找到有效副本 |
| --- | --- | --- | --- |
| 1 | eco8_scan | 0 | 每次调用扫描当前层的副本记录 |
| 2 | eco8_static | 1 | 安装 EPLB placement 时建表，plan 的首个 warp 把这一层的索引载入共享内存 |

两臂均为每卡 64 条独立流、8 卡共 512 条、每卡额外 8 个槽，384 个逻辑专家、448 个物理槽、top‑6。使用主表的 M16、144 个 routed compute CTA、split shared、shared → dispatch → plan 提交顺序，plan 在 dispatch 分区占 1 个 SM。线性代价为 `T + 26M + A`，整块竞价，保留两笔峰值修正，第二笔最低收益为 7。每臂做 1,000 个满批 decode 步收集统计、安装逐层 EPLB，再测 1,000 步 × 40 层。

## 在共享 H20 节点执行

先核对调度器分配或预约的八张 H20 及 UUID。八卡均可用时才占用，有他人作业或预约时在 CPU 侧等待。启动器在每臂前持协作锁，并间隔 5 秒复查两次八卡无计算进程、利用率为零且每张占用显存 ≤1 GiB。使用本机 env3、模型和权重预读。作业目录需能容纳两阶段的基线路由约 1.83 GiB 和测量文件，建议至少有 5 GiB 空余，另计两个 Git worktree。

在可持续的 tmux 会话运行以下整段。默认 checkout、模型、数据集沿用上轮；路径有变可先导出 `H20_CHECKOUT`、`SM90_LOCAL_MODEL`、`SM90_LIVE_DATASET`。后者为两个 JSONL 路径，以逗号分隔。

~~~bash
set -eo pipefail
rev=6087adb953fbbfce00241c5df07fb4094606e198
checkout=${H20_CHECKOUT:-/mnt/fuse/sm90-live15-t9vRu0Y/code}
job="/mnt/fuse/sm90-static-replicas-bs64-${rev:0:8}"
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
OPENBLAS_NUM_THREADS=1 bash scripts/sm90/run_live_grid.sh "$job" --static-replica-pair 2>&1 | tee -a "$job/launcher.log" || rc=$?
echo "$rc" > "$job/exit-code.txt"
~~~

第一臂保存本 rank 输入的逻辑 top‑k ID、顺序和权重，第二臂在统计和测量两个阶段都按相同步、层、rank 和源 token 顺序回放。两边 CUDA Graph 执行相同的选取操作，测量各自使用连续 KV。路由文件保存、装入和摘要计算位于正式计时窗口外。每臂测完后原地多采一次第 8 层，不用重启。断线后对同一 job 重跑上述命令可续接已经写入 row.json 的臂。仅可处理保持语义的编译问题，有修改时先回传首错及补丁，确保用于比较的两个二进制来自同一计算版本。运行时错误、OOM 或配对不通过均按下面的流程交失败依据，保留原始数据。

## 上传回执

仍在同一 shell 运行以下整段。完整 NPZ 和两阶段路由保留在 H20 的 job 目录，GitHub 上传汇总、逐 rank 摘要和精简证据。只释放本任务创建的 GPU 进程及预约，保留共享环境、权重缓存和其他用户作业。

~~~bash
set -eo pipefail
pub="$job/publish"
archive=docs/trace_executor_20261119/sm90_h20_static_replica_pair_results
reply=docs/trace_handover_20261119/REPLY_SM90_H20_STATIC_REPLICA_PAIR.md
git -C "$pub" fetch origin main
git -C "$pub" rebase origin/main
mkdir -p "$pub/$archive"
if [[ -d "$job/comparison" ]]; then cp -a "$job/comparison/." "$pub/$archive/"; fi
for f in measurement.sha hardware.csv exit-code.txt; do
  if [[ -f "$job/$f" ]]; then cp "$job/$f" "$pub/$archive/"; fi
done
tail -60 "$job/launcher.log" > "$pub/$archive/launcher-tail.txt"
for arm in eco8_scan eco8_static; do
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
text = ["# SM90 · H20 静态副本表两臂回执", "", "状态 " + ("配对通过" if ok else "未完成或配对未通过"),
        "", f"原始文件保存在 H20 的 `{job}`。", ""]
if rows:
    text += ["| 臂 | 完整 MoE µs/层 | 相对扫描 | Plan 峰值均值 µs | 相对扫描 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        def delta(key):
            return f"{float(r[key]):+.2f}%" if ok else "待核对"
        text.append(f"| {r['arm']} | {float(r['moe_us']):.3f} | {delta('vs_scan_moe_pct')} | "
                    f"{float(r['plan_peak_us']):.3f} | {delta('vs_scan_plan_pct')} |")
text += ["", "[主表、配对核对、分阶段时间和运行日志](../trace_executor_20261119/sm90_h20_static_replica_pair_results/)"]
reply.write_text("\n".join(text) + "\n")
PY
cd "$pub"
git add -f -- "$archive" "$reply"
if ! git diff --cached --quiet; then git commit -m "[SM90] Report BS64 H20 ECO8 static replica pair"; fi
git fetch origin main
git rebase origin/main
git push origin HEAD:main
~~~

## 读数口径

- 主指标为完整 MoE。每次调用取八个 rank 中最大的本地 graph 起点至 combine 结束时长，再对 40,000 次调用取均值。同时报告 plan 从入口打点至发布 quota 前的八卡峰值均值和 P95、routed 跨度、整步、主表负载和拍卖指标。耗时变化为 `100 × (静态 / 扫描 − 1)`，负值表示提速。
- `checks.json` 核对两阶段各源 rank 的路由摘要、逐层 placement、40,000 次调用的各槽实际收 token 数、代价、拍卖及修正记录，以及各 rank 最后一次直接读回的 quota、起点和逐层热启动状态。配对通过才发布百分比。
- `windows.csv` 给出 20 个连续 50 步窗口。另用 `plan_stages.csv` 查看最后 6 步、共 240 次调用的 plan 分段，单位为 µs。其中“静态表、等待其他 rank 计数、汇总需求”是一个打点区间；每个分段的八卡峰值可能取自不同 rank。用完整 MoE 的结果判定是否值得保留此优化。
