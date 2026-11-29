# SM90 执行任务书 · H20 EP8 · BS64/rank · ECO8 · M16 与 M64

在同一台 8×H20 上执行两次整模实验。每个源 rank 处理 64 个独立请求，全局 512 个流。每步 40 层，每层 top‑6，共 3,072 个 routed 行。每臂先统计 1,000 步，安装逐层 EPLB 放置，再测量 1,000 步。

| 执行顺序 | 每卡额外槽 | routed M | 每卡提交 routed CTA | 每 CTA 动态共享内存 | ECO slack | 细粒度候选 token |
|---|---:|---:|---:|---:|---:|---|
| eco_m16 | 8 | 16 | 144 | 99,584 B | 43 | 2、4、8 |
| eco_m64 | 8 | 64 | 144 | 199,680 B | 91 | 8、16、32 |

每卡 72 个计算 SM。表中 CTA 数是 CUDA Graph 节点的 gridDimX。M64 单 SM 的共享内存只够一个 routed CTA，其余已提交 CTA 等待调度。M16 的共享内存预算允许两个，实际驻留还取决于硬件调度。M 的变化同时影响 GEMM、逐槽取整的块数、按块发号、ECO 的 slack 和小额出价，两臂比较衡量这些变化对完整 MoE 的共同影响。

共同设置为 DeepSeek‑V4.1‑Flash、TP8/EP8、线性 T + 26 × M块数 + A、每卡 56 个物理槽、ECO 暖轮 1、冷轮最多 6、TMA pull、按 M 块就绪发号、关闭 SM reuse、CUDA Graph 和历史原始提交顺序。plan 从通信分区 6 个 SM 中取 1 个。shared L1/L2 均用 M32，各提交 40 个 CTA；dispatch、combine 分别为 20、160 个 CTA。实验开关只改 bound 为 64 的 ECO 图，其他 bucket 沿用原来的几何。两臂使用同一份已归档的 ECO8 放置作校验。

## 运行

1. 获得站点对这台 H20 节点的预约，保留分配的八卡设备掩码。节点共用，每臂都须等八卡空闲。启动器取得协作锁并检查八张 H20、已有 GPU 进程，繁忙时等待。模型默认位于节点本地的 `/mnt/fuse/models/DeepSeek-V4.1-Flash`，可通过 `SM90_LOCAL_MODEL` 指向同一版本的本地权重。使用原 env3、原数据集和权重页缓存预热；结果盘为两套 20 GiB/rank 的 KV 及输入库预留空间，启动器会检查。
2. 在现有仓库执行以下命令。记录打印的 job 路径。脚本自动跑两臂。M16 优先复用上轮保留的、通过 SHA256 校验的路由及反馈 token。旧机器已清理该输入库时，由本次 M16 在其正式运行内建立参考，两臂共用本次 KV 边界。无需额外启动原生或 RR。已有成员不符、哈希错误、挂起或 OOM 时保留首错和已完成的臂；执行者仅可修保持语义的编译问题，回执附修复 diff 与测量 SHA。

~~~bash
set -eo pipefail
git fetch origin main
book=docs/trace_executor_20261119/SM90_BS64_ECO8_GRID144.md
rev=$(git log -1 --format=%H origin/main -- "$book")
test -n "$rev"
job=$(mktemp -d /mnt/fuse/sm90-bs64-eco144-XXXXXXXX)
echo "$job"
git worktree add --detach "$job/code" "$rev"
cd "$job/code"
rc=0
bash scripts/sm90/run_full_model_four.sh --eco144-bs64 "$job" > "$job/launcher.log" 2>&1 || rc=$?
echo "$rc" > "$job/exit-code.txt"
exit "$rc"
~~~

3. 查看 `$job/bs512.log` 及 `$job/delivery-512/bs512/{eco_m16,eco_m64}/runner.log`。驱动在每个进程结束后释放八卡锁，每臂设有 90 分钟超时。退出时确认本作业进程已释放八卡。成功验收后清理本作业私有的可再生负载文件；旧归档及其引用的源文件由原作业持有。

## 验收和回执

- 八 rank 均从实际 prepared graph 核对 M、角色 grid 和线程数。每臂两个窗口各 40,000 次层调用，测量窗口 1,000 次完整 CUDA Graph 回放。逐项对照输入请求分片与顺序、两窗口路由 ID/weight 和逻辑需求、已安装 ECO8 权重放置、KV 恢复、预热和正式 native greedy top‑1。M64 允许同一逻辑需求在副本间采用不同的拍卖配额；各逻辑专家的接收量仍须等于源端需求。遇到一致性错误时记录阶段、rank 及第一处差异。
- 主结果为 `delivery-512/bs512/main_table.csv` 两行。每次层调用先取八 rank 最大 graph 开始至 combine 结束跨度，再求 40,000 次均值。对同一最慢 rank，分别列 graph 至首个 routed CTA、首至末 routed CTA（含末尾 push）、末 CTA 至 combine 结束。附 token IR、总/峰值 M 块、活跃槽、M 块 IR、routed MAE、拍卖成交次数、整步耗时、40 层均值和 20 个连续 50 步分段。
- 回执先给 M64/144 相对 M16/144 的耗时变化。历史锚点为同档 ECO8 M16/72 的 762.10 µs/层。报告核对历史输入、设备/运行时、native 输出、逐 rank 逐调用物理槽计数和成交计数，一致时才填写历史对照百分比；历史臂属于跨轮参考。负号表示耗时降低。两臂的 MoE 耗时不含外侧 TP all-gather。
- 把本作业的 delivery、校验清单、状态、关键日志归档至 `docs/trace_executor_20261119/sm90_bs64_eco8_grid144_results/`。将回执推送至 `docs/trace_handover_20261119/REPLY_SM90_BS64_ECO8_GRID144.md`，注明测量提交、机器、两个退出码或失败位置、清理状态。
