# SM90 执行任务 · H20 EP8 · BS64/rank · ECO8 尾段领号

只启动 **一个**完整模型进程。对照直接读取上轮 `c5358ae` 测量的 `eco_fine`，回执与数据在 `42622d1`。该臂完整 MoE 为 485.04 µs/层，最慢 rank 的 routed 段平均为 384.32 µs。此次唯一实验变量为 `GC_MOE_SM90_TAIL_L1=1`。在 pull 关闭后优先领完已发布块的 L1 票，再继续领就绪 L2 票。最后一批 L1 计算和之前就绪的 L2 仍可重叠。

此前 Word 的 BS64 在 72 个 compute SM 上发射 72 个 routed CTA，使用 M64。本次保持最近同配置采样的 144 CTA。三层共 24 个 rank 样本，pull 后至少一个 CTA 有 ≥10 µs 内部空挡的样本为 RR 0/24、细粒度 ECO 24/24。此次检验固定 144 CTA 后，改变领号顺序能消掉多少空挡。

## 运行条件

用原八卡 H20、原驱动和 env3、本机缓存 DeepSeek-V4.1-Flash。同一份历史反馈 token、两阶段八份逐层 top-6 路由、权重放置和 KV 边界。每 rank 的 64 条请求互异，EP8 全局 512 个不同流，每层合计 3,072 条分配。1000 步统计，重排后 1000 步测量。完整模型、TP8/EP8、完整 decode CUDA Graph。ECO8，细粒度拍卖开，线性 T + 26M + A，slack 43，routed M16，144 CTA × 384 threads；shared split M32，L1/L2 各 40 CTA。沿用原图提交顺序，plan 从 dispatch 划 1 SM，compute 72 SM，关闭 SM reuse。

共用节点，只在预约的八卡全部空闲后开始，由启动器持协作锁复查；有人在用就等待并保留其进程。使用原站点分配的 8 卡和原环境。脚本自动预热本地权重，校验源数据和 checkpoint 空间。

~~~bash
set -eo pipefail
git fetch origin main
book=docs/trace_executor_20261119/SM90_BS64_ECO8_TAIL_L1.md
rev=$(git log -1 --format=%H origin/main -- "$book")
test -n "$rev"
job=$(mktemp -d /mnt/fuse/sm90-bs64-tail-l1-XXXXXXXX)
echo "$job"
git worktree add --detach "$job/code" "$rev"
cd "$job/code"
rc=0
bash scripts/sm90/run_full_model_four.sh --tail-bs64 "$job" > "$job/launcher.log" 2>&1 || rc=$?
echo "$rc" > "$job/exit-code.txt"
exit "$rc"
~~~

`delivery-512/bs512` 使用全局流数命名。启动器只选择 `eco_fine`。它校验上轮 SHA256 后链接已有的 17 个输入文件，原位置搬迁可设 `SM90_TAIL_REPLAY_DIR` 指向完整的原 replay 目录。若原 KV 完整则复用（已移至其他目录可设 `SM90_TAIL_KV_DIR`）；旧二进制已清理时，同一模型进程重建两套边界并逐 rank 核对历史清单与 readback。两种路径均沿用上轮统计/解码输入。输入库缺失时先找同校验和的本机存档。保留失败现场并回执，无须另跑 RR、旧 ECO、粗粒度或 72 CTA。

## 验收及回执

1. 检查八个 rank 在统计和测量阶段的实际 role-2 均为 `[144,384]`，`tail_l1_priority=true`。`bs64_tail.py report` 对照历史检查模型与运行配置、两套 KV、路由 ID/权重、专家需求、物理放置、每次每槽 token、拍卖记录、预热和正式 native top-1。历史上独立作业使用相同路由时也出现过完整 KV 字节哈希不同。提交 `reference-check.json`；若重建 KV 或其他工作负载证据与历史不同，照常导出本次主表和 trace，将差异所在边界、rank 和字段写入回执，仅报告观察值，不填因果提速百分比。执行者只可修不改变语义的编译故障，记录首错、diff 和实际测量提交。其他异常保留日志、原始 profile 和 NPZ。
2. 重排后正式 replay 2 同时抓 torch.profiler 与设备逐 CTA trace。交付层号从 0 起的 8、20、32 层，每层八 rank 的阶段总览 Perfetto、absolute Perfetto、每 rank 的 token / M 块 / 活跃槽 JSON。正式主指标沿用上轮，剔除包含 profiler 的首个 10 步桶，以 990 步 × 40 层逐调用取八 rank 最大的完整 MoE；三段分解取同一个最慢 rank。
3. 归档 `main_table.csv`（本次仅一行）、`comparison.csv`（历史及新值）、`tail.csv`（两版各 24 个层/rank 样本）、八份 NPZ、run.json、Perfetto 和清单。在回执中列完整 MoE、routed、整步、token IR、M 块和其余原主表指标，相对变化按（新/旧 − 1）×100%。单列 L20 rank 0 的末次 pull、末次 L1 领号、末批 L2 发布、pull 后发生 ≥10 µs 内部空挡的 CTA 数。同时给 24 个样本的中位数及三层实际最慢 rank。仅计前后都还有 tile 的内部空挡，已完工 CTA 不计。分别说明尾段是否收紧以及整层 MoE 是否提速。新旧是跨作业比较。
4. 若模型成功、离线报告失败，保留原始数据，可在本 worktree 加载 `scripts/env.sh` 后运行 `"$GC_ENV/bin/python" scripts/sm90/bs64_tail.py report "$job/delivery-512/bs512"` 重新导出，不重启模型。手动导出成功后按原启动器规则重建 delivery/SHA256SUMS 并校验。
5. 将 delivery、measurement.sha、退出状态和日志归档至 `docs/trace_executor_20261119/sm90_bs64_eco8_tail_l1_results/`。回执推至 `docs/trace_handover_20261119/REPLY_SM90_BS64_ECO8_TAIL_L1.md`，附三份新 absolute Perfetto 的 GitHub 页面。结束即退卡；归档验收后清理本作业的临时进程、KV 和 profile，保留原输入库与归档。
