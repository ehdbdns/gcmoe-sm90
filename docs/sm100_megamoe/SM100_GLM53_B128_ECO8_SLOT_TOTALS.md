# SM100 · GLM-5.3 EP8 · 单副本计数汇总与首个 routed L1 · 单臂任务书

**本单已被本轮两臂任务替代。** 执行者直接使用新的入口。[SM100 · EPLB+RR1 与 EPLB+ECO8 两臂任务书](SM100_GLM53_B128_RR1_ECO8_FIRST_L1.md)

只新跑 ECO8。主指标为完整 MoE。历史 EPLB+RR1 为 161.132 µs/层，较快的分批发送 ECO8 为 158.508 µs/层，上一次逐来源轮询的 ECO8 为 174.728 µs/层。分别报告新臂相对三者的差值和百分比，另报 20 组各 50 步的趋势。分批发送版是本次复用原始数据的直接基线。

每个来源 rank 写好单副本索引和来源计数后，向目的槽的 64 位计数器提交一次贡献，包括零 token 来源。第八个贡献完成该槽的计数发布。dispatch 与 compute 共用槽总数，单副本直接 pull；数据仍按原有来源轮转顺序写入 M 块。计算调度器取得第一张 L1 任务票后，只等待定位该 M 块所需的槽前缀，发布给 compute CTA 后再补齐后续槽信息。多副本使用原有拍卖和配额。

## 环境和执行

在共享节点 `e01-cn-il24rbk1805` 预留的八卡会话中，用持久 bash 执行整段命令。保留调度器的 GPU 掩码。启动器取得协作锁，检查历史八张卡的 UUID、已有进程、设备句柄、显存和利用率，两次确认均空闲后才开始。如果有其他人在用卡，继续等待。

使用 GLM-5.3 FP4 MoE / FP8 UE8M0，TP8/EP8，每卡 128 个独立流，全局 1,024 流，top‑8。M64，8 个额外槽/卡，136 compute、11 dispatch、1 plan，shared 优先，价格 `T + 249M + 89A`、slack 402。保留原 placement、请求、路由、反馈 token、权重 mmap/过滤/预读和进程内 KV。正式窗口 1,000 步统计加 1,000 步测量，每步 75 个 MoE 层，trace 级别 2。第 2 个测量步采第 8、20、32 层。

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
job=$(mktemp -d "$work/formal.slottotals-XXXXXXXX")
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
blob=b007932ef3fe6a878f850a9eafa8dab2c012ad1d
revision=9bbfff2dde5901108e70ffae5c00e67c98d8e65c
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
assert hashlib.sha256(payload).hexdigest() == "bc7369c65e6c6538b79bdc062eaad211f3205e506b3b2305d6760778ee63f2b9"
pathlib.Path("executor.tar.gz").write_bytes(payload)
PY
tar xzf executor.tar.gz -C "$job/repo"
echo "$revision" > "$job/repo/SOURCE_REVISION"
bash "$job/repo/scripts/sm100/glm53_execute.sh" "$job" --slot-totals "$previous"
)
~~~

## 回执

- 记录 `scheduled_arms`、`complete_arms`、退出码、实际内核 SHA、作业目录和卡释放情况。用自动生成的 `main.csv`、`reference-main.csv` 和 `split-comparison.json` 填写完整 MoE、独立八卡 routed 峰值、完整 MoE 最慢 rank 的 dispatch 到首 pull、起点到首次 routed MMA、首至末 routed 和末 routed 到 combine。主表同时列 token IR、总和峰值 M 块、激活槽、预测误差和拍卖接受数。所有差值用“本轮减历史”，百分比为 `100 × (本轮 / 历史 − 1)`。
- 三个采样层各交付阶段 Perfetto、absolute Perfetto 和逐 rank 数据的 GitHub 地址。列出首个单副本 pull、首个 M 块 ready、首次 routed MMA、末次 pull 和完整 MoE。阶段图的 `local singleton indices staged` 是本地源索引写入阶段；接收侧 `counts acquired to first singleton pull` 在同一 warp 的时钟上配对。absolute 中 `last singleton contribution acknowledged` 位于最后一个提交者的 GPU 上，事件参数含目的 rank、槽和总数。跨卡比较应计入时钟校准误差。
- 核对三层每层 8,192 条源索引、`reference_native_match` 和 `workload_differences`。报出 `sampled_slot_and_tile_coverage`，它按目的槽验证唯一一次最终计数发布（含空槽），并逐 M 块、N tile 核对 L1、L2 的两条 CTA 记录及 valid 行数。若校验失败，保留数据并写出具体差异。
- 执行者只可修复不改变语义的编译问题，回执附首个错误、最小 diff 和实测版本。若只在离线处理或上传时失败，复用本次 NPZ、Kineto 和归档补报。GPU 阶段结束立即释放八卡，清理本作业的临时编译文件和残留进程，保留私有原始归档。将人工回执提交到 `docs/sm100_megamoe/REPLY_SM100_GLM53_B128_ECO8_SLOT_TOTALS.md`。
