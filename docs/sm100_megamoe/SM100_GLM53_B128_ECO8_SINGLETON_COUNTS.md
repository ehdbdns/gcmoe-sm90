# SM100 执行任务 · GLM-5.3 EP8 · 每卡 128 流 · 单副本计数与索引一轮交换

只执行新 ECO8 一臂。直接对照同节点已完成的分批发送版 `formal.split-QsWcz1zZ/eco8`。该版在完整 MoE 最慢的 rank 上，dispatch 到首次 pull 平均为 16.183 µs，完整 MoE 为 158.508 µs/层。历史 RR1 对应 14.141 和 161.132 µs。原生、RR1 和旧 ECO8 的数据均从已有归档读取。

## 内核与测量

每个来源 rank 写完本轮的单副本索引后，通过一次 system-scope release 为每个单副本槽发布 epoch 和 token 数。零 token 来源同样发布。接收 warp 按现有紧凑 M 块布局，只读取定位当前 token 所需的单副本槽前缀，取得该槽各来源计数后即可寻址并发起 TMA。计算调度器从 dispatch 读取单副本计数。多副本延用原有配额、源顺序和补发索引协议。

沿用 GLM-5.3 FP4 MoE / FP8 UE8M0、EP8/TP8、8 × 128 个独立流、top‑8、M64、每卡额外 8 槽、40 个物理槽。线性价格 `T + 249M + 89A`，slack 402。shared 优先，136 compute、11 dispatch、1 plan。沿用权重 mmap/EP 过滤和预读、184 GiB/卡进程内 KV、64 GiB/卡原生 prefill 权重 UVA。1,000 步统计后测 1,000 步，每步 75 个 MoE 层。沿用上一臂的请求、placement、路由和反馈 token。trace 级别 2，在第 2 个测量步采第 8、20、32 层。

## 执行

在 `e01-cn-il24rbk1805` 获得已分配八卡的持久 bash 会话后执行下面整段。只在这八张卡全部空闲时开始。启动器核对历史 UUID，取得锁后两次检查卡上进程、句柄、利用率和显存。任何一张卡忙就在队列里等。历史目录迁移时，将 `GLM_PREVIOUS_SPLIT_RESULTS` 指向同一次分批发送实验的原始 results 目录，保留它引用的历史数据。

~~~bash
(
set -euo pipefail
set +x
umask 077
test "$(hostname -s)" = e01-cn-il24rbk1805
test -n "${CUDA_VISIBLE_DEVICES:-${SM100_GPU_UUIDS:-}}" || { echo '请在已分配的八卡会话中运行'; exit 2; }
previous=${GLM_PREVIOUS_SPLIT_RESULTS:-/data0/home/admin/workspace/glm53-work/formal.split-QsWcz1zZ/results}
previous=$(realpath -e "$previous")
test -s "$previous/eco8/result.json"
test -s "$previous/split-comparison.json"
test -s "$previous/measure-reference-7.pt"
work=${GLM_WORK_ROOT:-/data0/home/$(id -un)/workspace/glm53-work}
mkdir -p "$work"
job=$(mktemp -d "$work/formal.fixedcounts-XXXXXXXX")
mkdir "$job/repo"
echo "job=$job"
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
token=${GH_TOKEN:-${GITHUB_TOKEN:-}}
if [[ -z $token ]] && command -v gh >/dev/null; then token=$(gh auth token --hostname github.com 2>/dev/null) || token=; fi
if [[ -z $token ]]; then
  token=$(printf 'protocol=https\nhost=github.com\n\n' | GIT_TERMINAL_PROMPT=0 git credential fill 2>/dev/null | sed -n 's/^password=//p') || token=
fi
test -n "$token" || { echo '需要节点已有的 GitHub 下载与回执身份'; exit 2; }
export GH_TOKEN=$token
blob=a7a86586dcc3dd239bc113aa6ea461eb8218c4ab
revision=fbd55ef620a251c22b6fa7c9e9e00f34bd7420c5
cd "$job"
printf 'Authorization: Bearer %s\n' "$GH_TOKEN" |
  curl -fsS --retry 3 --connect-timeout 10 --max-time 90 -H @- \
    -H 'Accept: application/vnd.github+json' \
    "https://api.github.com/repos/ehdbdns/gcmoe-sm90/git/blobs/$blob" -o bundle.json
python3 - "$blob" <<'PY'
import base64, hashlib, json, pathlib, sys
data = json.loads(pathlib.Path("bundle.json").read_text())
assert data["encoding"] == "base64" and data["sha"] == sys.argv[1]
payload = base64.b64decode(data["content"])
assert hashlib.sha256(payload).hexdigest() == "0cdda8b890a262dd18ae0961560ccbb10cf3028b154d1431597af460998b7f73"
pathlib.Path("executor.tar.gz").write_bytes(payload)
PY
tar xzf executor.tar.gz -C "$job/repo"
echo "$revision" > "$job/repo/SOURCE_REVISION"
bash "$job/repo/scripts/sm100/glm53_execute.sh" "$job" --singleton-counts "$previous"
)
~~~

## 回执

1. 运行完成后以 `scheduled_arms=["eco8"]`、`complete_arms=["eco8"]`、退出码和实际 revision 确认状态。启动器会释放卡、离线汇总，并把结果发布到 `docs/sm100_megamoe/glm53_formal_results/formal.fixedcounts-…/`。将结果、任务 SHA 和是否释放八卡写入 `docs/sm100_megamoe/REPLY_SM100_GLM53_B128_ECO8_SINGLETON_COUNTS.md` 并推送。发布失败可以用同一作业的 `glm53_publish.py` 离线补传。
2. 打印改前、改后、历史 RR1 的完整 MoE、dispatch 到首次 pull、graph 起点到首次 routed MMA、首至末 routed（含 push）、末 routed 到 combine 结束，列差值和百分比；附 20 组 × 50 步的完整 MoE。单列原生、RR1、改前和改后在每步每层**独立取八卡最大 routed 跨度**的 75,000 次均值，读取 `peak_routed_us`。该列与按完整 MoE 选最慢 rank 后分解的 `slow_rank_routed_us` 分开列。主表保留 token IR、M 块、活跃槽和拍卖指标。
3. 附三层阶段 Perfetto、absolute Perfetto 和逐 rank token/M 块表的 GitHub 地址。每层每卡列从 dispatch 进入到首个单副本 pull 所在 warp 观察到计数的时间、该 warp 从观察到计数到这次 pull 的时间、首个 M 块 ready、首次 routed、末次 pull。absolute 中 `singleton counts acquired` 是接收 warp 已拿到其当前槽计数的观测点。比较必须匹配相同的 rank、CTA、warp、token 游标和槽。把 dispatch 到首个 pull 如实标为整个区间。
4. 核实 `sampled_source_indices_verified` 为三层各 8,192，报告 `workload_differences`、`reference_native_match` 及每层逐 rank 的实际计数与配额核对结果。保留变慢、错序或工作量变化的实测值。若运行失败，回执列出首个错误、命令、日志和作业路径。执行者仅修不改变语义的编译问题，记录最小 diff。不扩大实验臂数。若只在离线汇总失败，用本次 NPZ、Kineto 和路由归档恢复报表，保留原始归档。退出时清理本作业残留的 GPU 进程和临时编译文件。
