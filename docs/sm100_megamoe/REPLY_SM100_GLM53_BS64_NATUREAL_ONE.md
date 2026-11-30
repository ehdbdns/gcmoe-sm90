# SM100 · B300 · GLM‑5.3 · BS64/rank · Natureal 原版 ECO8 单臂 · 回执

**状态：`exit=1`，0 臂完成。上游原版 `gc_moe` 的 CuTe 子图在 vLLM 的 stream capture 内实例化，驱动返回 `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (900)`；八卡已于 20:00:14 释放，现为完全空闲。未取得任何测量数据，失败现场已自动归档。**

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_BS64_NATUREAL_ONE.md`（`83ab084265`） |
| 执行器 revision | `04984f8d471d5a97f0a541efd5b15b5fe20f6e79`（bundle `a7fee2d7`，sha256 `cc1aaef9…20aa82ae` 已核） |
| 上游内核提交 | Natureal `push-dispatch` @ `64a95643adb15c1cc921c3d7e3ee48f35a4072a3`（`scripts/sm100/natureal-64a9564.sha256` 已核） |
| `scheduled_arms` | `["eco8"]` |
| `complete_arms` | **`[]`** |
| 退出码 | **`1`** |
| 作业目录 | `/data0/home/admin/workspace/glm53-work/formal.b64-G8J29YNH` |
| 结果目录 | `docs/sm100_megamoe/glm53_formal_results/formal.b64-G8J29YNH/`（提交 `07aca0742f`） |
| 八卡窗口 | 19:52:12 准入两次确认空闲 → 19:52:54 独占启动 → 20:00:14 释放 |

## 一、失败点与根因

失败发生在 **CUDA Graph 捕获阶段**，不是统计/测量阶段，也不是显存或输入问题：

```
File .../glm53_decode_worker.py:240 → fp8_fp4_gc_moe(...)
File .../upstream/gc_moe/gc/__init__.py:256 → launch(...)
File .../upstream/gc_moe/apis/gc_moe.py:258 → launch_gc_moe(...)
File .../upstream/gc_moe/jit_kernels/impls/sm100_fp8_fp4_gc_moe.py:1155 → context.launch(binaries, arguments)
File .../upstream/gc_moe/runtime/gc_moe.py:457 → graph = _ChildGraph(self, binaries, args)
File .../upstream/gc_moe/runtime/gc_moe.py:308 → self.instantiate()
File .../upstream/gc_moe/runtime/gc_moe.py:321 → self.executable = _ok(cu.cuGraphInstantiate(self.graph, 0))
File .../upstream/gc_moe/runtime/gc_moe.py:25  → raise RuntimeError(...)
RuntimeError: CUDA driver call failed: <CUresult.CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED: 900>
```

外层表现为八 rank 同时报 `torch.AcceleratorError: CUDA error: operation failed due to a previous error during capture` / `cudaErrorStreamCaptureInvalidated`，发生在 `Capturing CUDA graphs (FULL)` 的 `torch.cuda.graph(...).capture_end()`。

**原因**：上游 `runtime/gc_moe.py` 自己构造设备子图，并在每次首次 `context.launch()` 时调用 `cuGraphInstantiate`。我们的执行环境让整个 decode 步在 `torch.cuda.graph()` 的 stream capture 中进行，而 `cuGraphInstantiate` 在 stream capture 期间被驱动禁止（错误码 900）。上游默认在 eager 流程里首次调用后复用子图，因此不会撞上这条限制；在我们的 full-graph 抓取路径里，第一次调用就发生在捕获窗口内。

对比：本项目自有 ECO8 实现（`eco8` / `eco8_canonical`）在同样环境下都能完成捕获与测量，说明这不是环境或驱动故障，而是上游子图 API 与 full-graph 抓取的兼容性问题。

## 二、已确认的正常项（失败前）

- 执行器与上游内核校验通过：`SOURCE_REVISION=04984f8d471d`、bundle sha256 与任务书一致、上游 `gc_moe/` 树取自 `64a9564`。
- 模型：GLM‑5.3 FP4 MoE / FP8 UE8M0，TP8 / EP8，权重按 rank 正确装入（八 rank `read 256/256 routed expert IDs`），`Model loading took 110.2 GiB`。
- 放置与 KV：`placement-extra8.npy`、`prompts.json`、16 份路由 bank 均复用历史归档；`kv_cache_memory_bytes=96 GiB`，`GPU KV cache size = 1,098,501 tokens`，`LBNHC` 布局。
- 轮次：`resume-attempts.txt` 仅一条 `arm=eco8 extra=8 retry=0 exit=1`；`scheduled-arms.json=["eco8"]`，未跑其他臂。
- JIT warmup 正常：八 rank `JIT kernel warmup finished in 1.68–1.69s`；TRT‑LLM fused MoE 报告 `140 SMs for MoE, 8 reserved`。

即：**除 full-graph 抓取外，输入、模型、放置、KV、SM 分配全部就绪**；阻塞点单一且明确。

## 三、未取得的指标

任务书要求的主表项全部缺失：完整 MoE、相对历史 ECO8（145.84668544 µs/层）的差值、20 个 50 步窗口中更快的个数、token IR、总/峰值 M 块、M 块 IR、总/峰值活跃槽，以及第 8/20/32 层的 Perfetto 与各 rank token/M 块 JSON。`eco8/` 目录只剩空的 `perfetto/`，无 `result.json`、无 `upstream-rank*.npz`。

## 四、现场与清理

- 归档内容：`eco8-extra8-try0.log`（完整八 rank 回溯）、`failure-tail.txt`、`gpu-admission.csv`、`resume-attempts.txt`、`revision`、`scheduled-arms.json`、`receipt.json`、`placement-extra8.npy`，以及未改动过的 `upstream/gc_moe/` 源码树与 `LICENSE`。
- 未改动任何上游源码：失败前后 `upstream/gc_moe` 与执行包解出一致，不计入“改过源码的产物”。
- 八卡：19:52:54 独占启动，20:00:14 释放；释放后查询八卡 5–12 MiB、利用率 0 %，无本任务残留进程。
- 共享 DeepGEMM / Triton / vLLM / eco 缓存与历史归档（`formal.b64-fjrShEpV`）原样保留。

## 五、结论与可选下一步

上游原版 ECO8 在当前 full-graph 抓取路径下无法启动，阻塞点是 `cuGraphInstantiate` 不允许出现在 stream capture 内。要拿到这一臂的数据，需要任务书作者选择其一：

- 让上游子图在抓取前完成实例化（例如在 warmup 的 eager 步里先调用一次并缓存），再进入 full-graph 抓取；
- 或该臂改用 eager / `cudagraph_mode=NONE` 运行并单独标注口径（这会改变测量定义，需作者确认可比性）。

两者都会触碰上游源码或运行口径，均超出“执行者只负责运行”的授权，因此本次按失败回执交付，未做任何改动。
