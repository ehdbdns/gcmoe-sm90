"""Run one GLM-5.3 BS256 full-model arm, or reduce its matched EP8 cohort."""

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

ARMS = ("vanilla", "rr", "eco")
SUMMARY_FIVE = os.getenv("GLM_FIVE_SUMMARY") == "1"
FAST_GRID = os.getenv("GLM_FAST_GRID") == "1"
DISPATCH_PAIR = os.getenv("GLM_DISPATCH_PAIR") == "1"
COUNT_FIRST = os.getenv("GLM_COUNT_FIRST") == "1"
SHARED_PREFETCH = os.getenv("GLM_SHARED_PREFETCH") == "1"
ORDERED_START = os.getenv("GLM_ORDERED_START") == "1"
PEAK_TWO = os.getenv("GLM_PEAK_TWO") == "1"
PERFORMANCE_PAIR = FAST_GRID or PEAK_TWO or DISPATCH_PAIR or os.getenv("GLM_FIRST_L1_PAIR") == "1"
PAIR_ARMS = ("eco8", "eco8_dispatch") if DISPATCH_PAIR else ("rr", "eco8")
if PEAK_TWO:
    PAIR_ARMS = ("eco8_prefetch",) if SHARED_PREFETCH else ("eco8_peak2",)
if COUNT_FIRST:
    if not (SHARED_PREFETCH and PEAK_TWO) or ORDERED_START:
        raise ValueError("count-first requires the concurrent prefetch ECO8 base")
    PAIR_ARMS = ("eco8_count_first",)
PORT_PAIR = os.getenv("GLM_PORT_PAIR") == "1"
CANONICAL_PAIR = os.getenv("GLM_CANONICAL_PAIR") == "1"
SELF_ROUTE = bool(os.getenv("GLM_SELF_ROUTE_REFERENCE"))
if FAST_GRID:
    if PEAK_TWO or DISPATCH_PAIR or SHARED_PREFETCH or ORDERED_START or COUNT_FIRST:
        raise ValueError("select the three-arm grid independently of historical single-arm modes")
    PAIR_ARMS = ("eco8",) if SELF_ROUTE else ("vanilla", "rr", "eco8")
if CANONICAL_PAIR:
    if not (FAST_GRID and SELF_ROUTE):
        raise ValueError("canonical pair requires BS64 history")
    PAIR_ARMS = ("eco8", "eco8_canonical")
if PORT_PAIR:
    if not (SELF_ROUTE and FAST_GRID) or CANONICAL_PAIR:
        raise ValueError("isolated ports need the historical ECO8 route banks")
    PAIR_ARMS = ("eco8_combine", "eco8_fused_plan")
if SUMMARY_FIVE:
    if not FAST_GRID or SELF_ROUTE or PORT_PAIR or os.getenv("GLM_GRID_SOURCE") != "128":
        raise ValueError("the five-arm summary requires a fresh BS128 fast-grid cohort")
    PAIR_ARMS = ("vanilla", "rr", "rr8", "eco8_upstream", "eco8_combine")
LAYERS = (8, 20, 32)
SOURCE = int(os.getenv("GLM_GRID_SOURCE", "32"))
if SOURCE not in ((64, 128, 256) if FAST_GRID else (32, 64, 128)):
    raise ValueError(f"unsupported source batch {SOURCE} for this schedule")
BS = 8 * SOURCE
# Pinned upstream EP8 selector with GLM top-8, 256 logical experts or 264 RR slots.
BLOCK_M = {32: 16, 64: 32, 128: 64, 256: 96}[SOURCE]
COMPACT_B128 = os.getenv("GLM_COMPACT_B128") == "1"
if COMPACT_B128 and (SOURCE != 128 or os.getenv("GLM_SLOT_BUDGETS") != "1"):
    raise ValueError("compact KV requires the four-arm BS128 cohort")
SEGMENT_STEPS = 500 if FAST_GRID and SOURCE == 256 else 2000
KV_GIB = {64: 96, 128: 184, 256: 128}[SOURCE] if FAST_GRID else (184 if COMPACT_B128 else 48 * (SOURCE // 32))
OFFLOAD_GIB = 64 if SOURCE >= 128 else 0
STOCK_OFFLOAD = {"w13_weight", "w2_weight"} if OFFLOAD_GIB else set()
if COMPACT_B128 or (FAST_GRID and OFFLOAD_GIB):
    STOCK_OFFLOAD.update(("w13_weight_scale", "w2_weight_scale"))
SLOT_PRICE = (249, 89)
NATIVE32 = Path(__file__).resolve().parents[2] / "docs/sm100_megamoe/glm53_formal_results/formal.aR8JB7wm"
SLOT_BUDGETS = {"vanilla": 0, "rr": 1, "eco8": 8, "eco12": 12}
if SUMMARY_FIVE:
    SLOT_BUDGETS.update(rr8=8, eco8_upstream=8, eco8_combine=8)
if PEAK_TWO:
    SLOT_BUDGETS[PAIR_ARMS[0]] = 8
if PORT_PAIR:
    SLOT_BUDGETS.update(dict.fromkeys(PAIR_ARMS, 8))
if CANONICAL_PAIR:
    SLOT_BUDGETS["eco8_canonical"] = 8
if DISPATCH_PAIR:
    SLOT_BUDGETS["eco8_dispatch"] = 8


def required_kv_blocks(lengths, group_block_sizes, future_steps):
    if not lengths or not group_block_sizes or min(lengths) <= 0 or min(group_block_sizes) <= 0:
        raise ValueError("invalid KV lengths or group block sizes")
    # One null block in the shared vLLM block pool. Round per request, per group.
    return 1 + sum((n + future_steps + b - 1) // b for b in group_block_sizes for n in lengths)


def placement_file(root, extra):
    if os.getenv("GLM_SLOT_BUDGETS") == "1":
        return root / f"placement-extra{extra}.npy"
    return root / "placement.npy"


def prepare(root, model):
    from transformers import AutoTokenizer

    root.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((model / "config.json").read_text())
    q = cfg["quantization_config"]
    if (q.get("expert_dtype"), q.get("scale_fmt"), cfg["num_hidden_layers"]) != ("fp4", "ue8m0", 78):
        raise ValueError("unexpected GLM checkpoint")
    # Local HF view: explicitly select vLLM's MXFP4 routed method while
    # preserving the 128x128 FP8 method for every other quantized linear.
    q["store_dtype"] = "mxfp4"
    overlay = root / "model"
    overlay.mkdir()
    for src in model.iterdir():
        if src.name != "config.json":
            (overlay / src.name).symlink_to(src.resolve())
    (overlay / "config.json").write_text(json.dumps(cfg))
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    topics = [
        "交通",
        "物流",
        "仓储",
        "气象",
        "地质",
        "土壤",
        "城市",
        "河流",
        "森林",
        "能源",
        "电网",
        "桥梁",
        "语言",
        "历史",
        "音乐",
        "教育",
    ]
    tasks = [
        "测量方法",
        "发展过程",
        "数据来源",
        "典型应用",
        "成本构成",
        "评价标准",
        "设计思路",
        "季节变化",
        "观察误差",
        "数学模型",
        "历史案例",
        "比较方法",
        "资源分配",
        "实验设计",
        "研究现状",
        "长期影响",
    ]
    if SOURCE >= 64:
        topics.extend("水文 航空 航运 建筑 通信 地图 海洋 农业 冶金 材料 化工 天文 大气 生物 医学 公路".split())
    if SOURCE >= 128:
        topics.extend("铁路 港口 食品 陶瓷 考古 力学 光学 声学 热学 矿业 电子 纺织 造纸 印刷 环境 测绘 冰川 湖泊 沼泽 草原 沙漠 湿地 岛屿 潮汐 风能 水能 农机 气候 建材 船舶 档案 文学".split())
    if SOURCE == 256:
        tasks += ["常见问题", "实际案例", "关键参数", "发展趋势", "技术路线", "典型故障", "设计目标", "评价方法",
                  "风险评估", "测试步骤", "材料选择", "数据处理", "控制方法", "工作原理", "应用条件", "经济效益"]
    prompts = [
        tok.encode(f"请结合具体实例，解释{topic}研究中的{task}，并说明你的推理过程。")
        for topic in topics
        for task in tasks
    ]
    if len(set(map(tuple, prompts))) != BS:
        raise ValueError("prompt rows are not unique")
    (root / "prompts.json").write_text(json.dumps(prompts, separators=(",", ":")))


def plan(root, extra=8):
    import torch
    from gc_moe.eco.meta_sm90 import reorder_single_copy_first
    from gc_moe.eplb.deepinfer_periodic.policy import rebalance_experts_global

    slots = 32 + extra
    counts = [load(root, "vanilla", "stats", r, "counts") for r in range(8)]
    logical = torch.from_numpy(np.concatenate(counts, axis=-1))
    if not torch.all(logical.sum(-1) == BS * 8):
        raise ValueError("native dispatch lost or duplicated tokens")
    # Independent layer problems bound the packer's CPU working set.
    torch.set_num_threads(4)
    rows = []
    for j in range(75):
        placed, _, _ = rebalance_experts_global(logical[:, j : j + 1], 8 * slots, slots)
        rows.append(reorder_single_copy_first(placed[0].numpy(), 8)[0])
    np.save(placement_file(root, extra), np.stack(rows))


def load(root, arm, phase, rank, key):
    with np.load(root / arm / f"{phase}-rank{rank}.npz") as v:
        return v[key]


def validate_refit_setup(arm, setup, native_setup=None):
    from glm53_price import NEW

    eco = arm.startswith("eco")
    if SUMMARY_FIVE and arm == "eco8_upstream":
        from glm53_natureal import verify_setup
        verify_setup(setup, block_m=BLOCK_M)
        if native_setup and [r["gpu"] for r in setup] != [r["gpu"] for r in native_setup]:
            raise ValueError("upstream GPU order differs")
        return
    slots = 32 + SLOT_BUDGETS[arm] if os.getenv("GLM_SLOT_BUDGETS") == "1" else (32 if arm == "vanilla" else 36)
    roles = [[2, 1, 136], [1, 0, 11 if eco else 12]]
    if eco:
        roles.append([4, 0, 1])
    if arm in ("eco8_dispatch", "eco8_peak2", "eco8_prefetch") or (FAST_GRID and eco):
        roles[0], roles[1] = roles[1], roles[0]
    if arm == "eco8_count_first":
        roles.insert(0, [6, 0, 1])
    if arm == "eco8_fused_plan":
        roles = [[1, 0, 12], [2, 1, 136]]
    roles.append([3, 1, 128 if SOURCE == 256 else 64])
    if len(setup) != 8 or (native_setup is not None and len(native_setup) != 8):
        raise ValueError(f"{arm}: expected eight current and eight reference ranks")
    for rank, worker in enumerate(setup):
        expected = dict(rank=rank, slots=slots,
                        block_m=BLOCK_M, trace_level=1 if SUMMARY_FIVE else 2, dispatch_sms=12, compute_sms=136, roles=roles,
                        eco_unit=[BLOCK_M, *(SLOT_PRICE if os.getenv("GLM_GRID_SOURCE") else NEW), 1, 6, 0] if eco else None)
        if SUMMARY_FIVE:
            expected["trace_capacity"] = 0
        if PORT_PAIR or (SUMMARY_FIVE and eco):
            expected.update(eager_combine=arm == "eco8_combine", fused_dispatch=arm == "eco8_fused_plan")
        if COUNT_FIRST:
            expected["count_first_active"] = True
        if SHARED_PREFETCH or (FAST_GRID and eco):
            expected["shared_prefetch_active"] = True
        if native_setup is not None:
            expected["gpu"] = native_setup[rank]["gpu"]
        for field, want in expected.items():
            actual = worker[field]
            if field == "roles":
                actual = [list(node) for node in actual]
            elif field == "eco_unit" and actual is not None:
                actual = list(actual)
            if actual != want:
                raise ValueError(f"{arm} rank{rank} {field}: observed {actual!r}, expected {want!r}")


def arm_run(root, arm):
    import torch
    from eco_trace import export
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    if torch.cuda.device_count() != 8 or any(
        torch.cuda.get_device_capability(r)[0] != 10 for r in range(8)
    ):
        raise ValueError("need exactly eight allocated Blackwell GPUs")
    if os.getenv("GLM_RESUME_FROM") and arm == "vanilla":
        raise ValueError("resume runs only RR and ECO")
    if os.getenv("GLM_ECO_ONLY") == "1" and arm != "eco":
        raise ValueError("only ECO may start for the completed RR cohort")
    if os.getenv("GLM_RESUME_FROM"):
        native = json.loads((root / "vanilla/result.json").read_text())
        expected = [str(x["gpu"]).lower().removeprefix("gpu-") for x in native["setup"]]
        actual = [str(torch.cuda.get_device_properties(r).uuid).lower().removeprefix("gpu-") for r in range(8)]
        if actual != expected:
            raise ValueError(f"GPU rank order differs from the completed vanilla arm: {actual}")
    os.environ.update(
        GLM_ARM="eco" if arm.startswith("eco") else "rr" if arm == "rr8" else arm,
        GLM_ARM_LABEL=arm,
        GLM_RUN=str(root),
        GC_MOE_MATRIX_ARM="vanilla" if arm == "vanilla" else "consumer",
        GC_MOE_MATRIX_BS=str(BS),
    )
    from vllm.v1.engine.core_client import InprocClient

    prompts = json.loads((root / "prompts.json").read_text())
    if len(prompts) != BS or len(set(map(tuple, prompts))) != BS:
        raise ValueError("incorrect number of independent prompts")
    folder = root / arm
    (folder if SUMMARY_FIVE else folder / "perfetto").mkdir(parents=True)
    llm = LLM(
        model=str(root / "model"),
        tokenizer=os.environ["GLM_MODEL"],
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        enable_ep_weight_filter=True,
        load_format="safetensors",
        safetensors_load_strategy="lazy",
        enable_prefix_caching=False,
        enforce_eager=False,
        worker_extension_cls="glm53_decode_worker.GlmWorker",
        max_num_seqs=BS,
        max_num_batched_tokens=4096 if SEGMENT_STEPS == 500 else 2048,
        max_model_len=2464,
        kv_cache_memory_bytes=KV_GIB << 30,
        # Native vLLM MXFP4 weights serve prefill. Measured dispatch/GEMM uses the separate GC bank.
        cpu_offload_gb=OFFLOAD_GIB,
        cpu_offload_params=STOCK_OFFLOAD,
        seed=0,
        dtype="bfloat16",
        async_scheduling=False,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [BS],
            "max_cudagraph_capture_size": BS,
            "cudagraph_num_of_warmups": 2,
        },
        kernel_config={"enable_flashinfer_autotune": False, "sparse_indexer_topk_backend": "torch"},
    )
    engine = llm.llm_engine
    if not isinstance(engine.engine_core, InprocClient):
        raise TypeError("expected V2 in-process engine client")

    def rpc(method, *args):
        values = engine.collective_rpc(method, args=args)
        if len(values) != 8:
            raise RuntimeError("missing worker")
        return values

    result = {
        "arm": arm,
        "setup": rpc("glm_setup"),
    }
    if SHARED_PREFETCH:
        result["start_policy"] = "independent_roots_shared_l1_descriptor_prefetch"
    if COUNT_FIRST:
        result["start_policy"] = "count_row_fanout_then_independent_shared_dispatch_plan"
    if ORDERED_START:
        result["start_policy"] = "dispatch_epoch_then_shared_mma_then_plan"
    if FAST_GRID:
        result.update(start_policy=("independent_roots_shared_l1_descriptor_prefetch" if arm.startswith("eco")
                                    else "native_shared_first"), segment_steps=SEGMENT_STEPS)
    if os.getenv("GLM_RAW_NATUREAL") == "1":
        from glm53_natureal import verify_setup
        verify_setup(result["setup"], block_m=BLOCK_M)
        result["start_policy"] = "upstream_role_graph"
    elif FAST_GRID or DISPATCH_PAIR or PEAK_TWO:
        # Verify the four graph roles, SM partition, trace level, BM and cost before timing.
        validate_refit_setup(arm, result["setup"])
        if PORT_PAIR and arm == "eco8_fused_plan":
            result["start_policy"] = "dispatch_with_embedded_plan_and_independent_compute"
        if SELF_ROUTE:
            expected_scan = arm == "eco8_canonical" if CANONICAL_PAIR else not PORT_PAIR
            if any(w.get("self_route_active") is not expected_scan for w in result["setup"]):
                raise ValueError(f"{arm}: unexpected dispatch binary on one or more ranks")
    if PERFORMANCE_PAIR:
        result["fairness_audit"] = "skipped"
        (folder / "setup.json").write_text(json.dumps(result, indent=2) + "\n")
    else:
        result["prompt_sha256"] = hashlib.sha256((root / "prompts.json").read_bytes()).hexdigest()
    if os.environ.get("GLM_LAUNCH_REFERENCE") and any(
        [role[0] for role in worker["roles"]] != [2, 1, 4, 3] for worker in result["setup"]
    ):
        raise ValueError("shared-first ECO graph was not installed on every rank")
    if not PERFORMANCE_PAIR and os.getenv("GLM_REFIT4") == "1":
        from glm53_price import PUBLIC
        (folder / "setup.json").write_text(json.dumps(result, indent=2) + "\n")
        if os.getenv("GLM_GRID_SOURCE"):
            assigned = json.loads((NATIVE32 / "vanilla/result.json").read_text())
            if SOURCE == 32 or arm != "vanilla":
                reference = (NATIVE32 if SOURCE == 32 else root) / "vanilla/result.json"
                if result["prompt_sha256"] != json.loads(reference.read_text())["prompt_sha256"]:
                    raise ValueError("prompt cohort differs from this batch's native arm")
            native = assigned
        else:
            old = json.loads((PUBLIC / "receipt.json").read_text())
            reference = Path(os.environ["GLM_PRICE_REFERENCE"])
            if (reference / "revision").read_text().strip() != old["revision"]:
                raise ValueError("wrong previous cohort")
            native = json.loads((reference / "vanilla/result.json").read_text())
            if result["prompt_sha256"] != native["prompt_sha256"]:
                raise ValueError("prompt cohort changed")
        validate_refit_setup(arm, result["setup"], native["setup"])
    tokens = {f"req{i}": [] for i in range(BS)}
    params = SamplingParams(
        temperature=0, max_tokens=2400, ignore_eos=True, output_kind=RequestOutputKind.DELTA
    )
    active = {}

    def step(collect=True):
        outputs = engine.step()
        if collect:
            for out in outputs:
                tokens[active[out.request_id]].extend(out.outputs[0].token_ids)
        return sum(len(out.outputs[0].token_ids) for out in outputs)

    def prefill(segment):
        if active:
            engine.abort_request(list(active))
            if engine.has_unfinished_requests():
                raise ValueError("previous request set was not retired")
        active.clear()
        before = [len(v) for v in tokens.values()]
        for key, prompt in zip(tokens, prompts):
            request = f"{key}-s{segment}" if segment else key
            active[request] = key
            context = prompt + tokens[key][-16:] if segment else prompt
            engine.add_request(request, {"prompt_token_ids": context}, params)
        while any(len(v) == n for v, n in zip(tokens.values(), before)):
            step()
            if max(len(v)-n for v, n in zip(tokens.values(), before)) >= 400:
                raise ValueError("prefill exceeds capacity")

    def check_segment_memory(segment):
        memory = rpc("glm_kv_capacity")
        result.setdefault("segment_memory", {})[str(segment)] = memory
        if any(r["kv_budget_bytes"] != KV_GIB << 30 or r["available_blocks"] < r["required_blocks"]
               for r in memory):
            raise ValueError(f"insufficient KV blocks for segment {segment}: {memory}")

    prefill(0)
    for phase in ("stats", "measure"):
        if SEGMENT_STEPS == 500 and phase == "measure":
            prefill(2)
            check_segment_memory(2)
        if (COMPACT_B128 or FAST_GRID) and phase == "stats":
            memory = rpc("glm_kv_capacity")
            (folder / "memory.json").write_text(json.dumps(memory, indent=2) + "\n")
            if any(r["kv_budget_bytes"] != KV_GIB << 30 for r in memory):
                raise ValueError(f"worker did not install the common {KV_GIB} GiB KV budget")
            if any(r["available_blocks"] < r["required_blocks"] for r in memory):
                raise ValueError(f"KV pool cannot retain the full batch for the scheduled context window: {memory}")
            result["memory"] = memory
        rpc("glm_begin", phase)
        t = time.monotonic()
        for i in range(1000):
            if SEGMENT_STEPS == 500 and i == 500:
                paused = time.monotonic()
                rpc("glm_segment_pause")
                segment = 1 if phase == "stats" else 3
                prefill(segment)
                check_segment_memory(segment)
                rpc("glm_segment_resume", phase)
                t += time.monotonic() - paused
            sample = not SUMMARY_FIVE and phase == "measure" and i == 1
            if sample:
                rpc("glm_profile", True)
            if step(collect=not PERFORMANCE_PAIR or (FAST_GRID and (arm == "vanilla" or SEGMENT_STEPS == 500))) != BS:
                raise ValueError(f"{phase} step {i + 1} is not a full decode batch")
            if os.getenv("GLM_RAW_NATUREAL") == "1" and phase == "stats" and i == 0:
                probe = rpc("glm_check_upstream")
                if not np.all(np.array([r["tokens"] for r in probe]).sum(0) == BS * 8):
                    raise ValueError("first upstream replay lost routes")
            if (COUNT_FIRST or ORDERED_START) and phase == "stats" and i == 0:
                probe = rpc("glm_check_start")
                (folder / "first-step-order.json").write_text(json.dumps(probe, indent=2) + "\n")
                if COUNT_FIRST and any(r["rank_calls"] != 75 or r["violations"] for r in probe):
                    raise ValueError("count-first failed on the first replay; see first-step-order.json")
            if sample:
                rpc("glm_profile", False)
        result[phase] = rpc("glm_end")
        if FAST_GRID:
            windows = 2 if SEGMENT_STEPS == 500 else 1
            for segment in range(windows):
                slices = [v["source_slices"][segment] for v in result[phase]]
                if any(len(ids) != SOURCE for ids in slices) or sorted(i for ids in slices for i in ids) != list(range(BS)):
                    raise ValueError(f"{arm} {phase} has overlapping or missing source streams")
        elapsed_key = phase + ("_wall_s" if PERFORMANCE_PAIR else "_wall_s_with_audit")
        result[elapsed_key] = time.monotonic() - t
        print(f"{arm} {phase} complete", flush=True)
    if SHARED_PREFETCH or PORT_PAIR:
        # All timed replays and timing snapshots are complete. Reuse the loaded layer.
        pending = folder / "timing-result.json"
        pending.write_text(json.dumps(result, indent=2))
        checks = rpc("glm_check_shared_prefetch")
        output_name = "port-output.json" if PORT_PAIR else "count-first-output.json" if COUNT_FIRST else "prefetch-output.json"
        (folder / output_name).write_text(json.dumps(checks, indent=2) + "\n")
        from glm53_shared_prefetch import check_outputs
        check_outputs(checks, rows=SOURCE if PORT_PAIR else 128)
        pending.replace(folder / "result.json")
        return
    if arm == "vanilla":
        (root / "tokens.json").write_text(json.dumps({"tokens": tokens}))
    elif not PERFORMANCE_PAIR and tokens != json.loads((root / "tokens.json").read_text())["tokens"]:
        raise ValueError("returned feedback differs")
    if not PERFORMANCE_PAIR:
        for layer in LAYERS:
            export(folder / "perfetto", f"step0002-layer{layer:02d}")
    (folder / "result.json").write_text(json.dumps(result, indent=2))


def checked_boundary(record):
    if record == {"kv_mode": "in_process"}:
        return None
    boundary = record.copy()
    live = boundary.pop("readback_sha256")
    if live is None:
        digest = boundary.pop("restore_stream_sha256")
    else:
        digest = live
    if not digest or digest != boundary["source_sha256"]:
        raise ValueError("KV evidence differs from the reference digest")
    return boundary


def kv_mode(record):
    if record == {"kv_mode": "in_process"}:
        return "in_process"
    return "restored_stream" if record["readback_sha256"] is None else "restored_readback"


def audit_cohort(arm, data, native):
    if data["prompt_sha256"] != native["prompt_sha256"]:
        raise ValueError(f"{arm}: a different request batch was measured")
    paired = True
    kv_modes = {}
    for phase in ("stats", "measure"):
        if os.getenv("GLM_REFIT4") == "1":
            owners = [v["source_requests"] for v in data[phase]]
            if (len(owners) != 8 or any(len(s) != SOURCE for s in owners)
                    or sorted(i for s in owners for i in s) != list(range(BS))
                    or owners != [v["source_requests"] for v in native["stats"]]
                    or any(v["source_steps"] != 1000 for v in data[phase])):
                raise ValueError(f"{arm}: source assignment differs in {phase}")
        if len(data[phase]) != 8 or len(native[phase]) != 8:
            raise ValueError(f"{arm} {phase}: missing rank results")
        modes = sorted({kv_mode(w["boundary"]) for w in data[phase]})
        kv_modes[f"{phase}_kv_mode"] = "+".join(modes)
        for r, recv in enumerate(data[phase]):
            ref = native[phase][r]
            observed, baseline = (checked_boundary(w["boundary"]) for w in (recv, ref))
            if observed is not None and baseline is not None and observed != baseline:
                raise ValueError(f"{arm} {phase} rank{r}: archived checkpoint evidence differs")
            if recv["batch_order"] != ref["batch_order"]:
                raise ValueError(f"{arm} {phase} rank{r}: request order differs")
            paired &= not any(
                recv[k]
                for k in (
                    "raw_gate_id_diff",
                    "raw_gate_weight_diff",
                    "native_top1_diff",
                    "prefill_native_diff",
                )
            )
    return paired, kv_modes


def reduce(root, arms=ARMS, filename="main.csv", report_dir=None):
    output = root if report_dir is None else report_dir
    output.mkdir(parents=True, exist_ok=True)
    slot_budgets = os.getenv("GLM_SLOT_BUDGETS") == "1"
    native = (json.loads((root / "vanilla/result.json").read_text())
              if FAST_GRID or not PERFORMANCE_PAIR else None)
    summaries = []
    moe_by_arm = {}
    hydro_calls = None
    phases = {}
    for arm in arms:
        data = json.loads((root / arm / "result.json").read_text())
        if slot_budgets and data["arm"] != arm:
            raise ValueError(f"{arm}: wrong result label")
        if arm != "vanilla":
            extra = SLOT_BUDGETS[arm] if slot_budgets else None
            plan_rows = np.load(placement_file(root, extra), allow_pickle=False)
            if slot_budgets and plan_rows.shape != (75, 8 * (32 + extra)):
                raise ValueError(f"{arm}: wrong policy capacity")
        if PERFORMANCE_PAIR:
            kv_modes = {f"{p}_kv_mode": "+".join(sorted({kv_mode(r["boundary"]) for r in data[p]}))
                        for p in ("stats", "measure")}
            pairing = {"fairness_audit": "skipped"}
        else:
            paired, kv_modes = audit_cohort(arm, data, native)
            pairing = {"full_native_match": paired}
        counts = np.stack([load(root, arm, "measure", r, "counts") for r in range(8)], axis=2)
        hydro = SUMMARY_FIVE and arm == "eco8_upstream"
        if not hydro:
            clocks = np.stack([load(root, arm, "measure", r, "clocks") for r in range(8)], axis=2)
        bm_values = {x["block_m"] for x in data["setup"]}
        width = 32 if arm == "vanilla" else plan_rows.shape[1] // 8
        if FAST_GRID:
            validate_refit_setup(arm, data["setup"], native["setup"])
            for phase in ("stats", "measure"):
                if ([w["source_slices"] for w in data[phase]] != [w["source_slices"] for w in native[phase]]):
                    raise ValueError(f"{arm} {phase}: logical streams differ from native route-bank rows")
        if counts.shape != (1000, 75, 8, width) or any(s["slots"] != width for s in data["setup"]):
            raise ValueError(f"{arm}: measured slots differ from installed placement")
        if len(bm_values) != 1 or np.any(counts < 0):
            raise ValueError("invalid physical counts or block M")
        bm = bm_values.pop()
        if arm == "vanilla":
            ref_counts = counts.reshape(1000, 75, 256)
        elif not PERFORMANCE_PAIR:
            for j, row in enumerate(plan_rows):
                totals = np.zeros((256, 1000), np.int32)
                np.add.at(totals, row, counts[:, j].reshape(1000, plan_rows.shape[1]).T)
                if not np.array_equal(totals.T, ref_counts[:, j]):
                    raise ValueError(f"{arm} decoder layer {j + 3} logical dispatch differs")
        t = counts.sum(-1)
        m = ((counts + bm - 1) // bm).sum(-1)
        a = (counts > 0).sum(-1)
        if hydro:
            from glm53_natureal import rank_span_ns, summary_routed
            ticks = np.stack([load(root, arm, "measure", r, "ticks") for r in range(8)], axis=2)
            if ticks.shape != (*t.shape, 4):
                raise ValueError("invalid Hydro entry/exit probe shape")
            span = rank_span_ns(ticks)
            marks = np.stack([load(root, arm, "measure", r, "routed_ticks") for r in range(8)], axis=2)
            routed, hydro_calls, hydro_audit = summary_routed(ticks, marks, t > 0, span)
            (output / "hydro-clock-audit.json").write_text(json.dumps(hydro_audit, indent=2) + "\n")
        else:
            starts = [0, 1, 15] if arm.startswith("eco") else [0, 1]
            entries = clocks[..., starts]
            if SUMMARY_FIVE and np.any(entries <= 0):
                raise ValueError("missing role entry timestamp")
            start = entries.min(-1)
        gate = None
        if COUNT_FIRST:
            from glm53_count_first import summarize
            ticks = np.stack([load(root, arm, "measure", r, "count_row_ticks") for r in range(8)], axis=2)
            start_order = summarize(clocks, ticks)
            gate = ticks[..., 0]
            start = np.minimum(start, gate)
        if ORDERED_START:
            from glm53_ordered_start import check_order
            gate = np.stack([load(root, arm, "measure", r, "gate_start_ns") for r in range(8)], axis=2)
            if gate.shape != (1000, 75, 8):
                raise ValueError("incomplete ordered-start measurements")
            start_order = check_order(clocks, gate, fail=False)
            start = np.minimum(start, gate)
        if not hydro:
            span = clocks[:, :, :, 13] - start
            if np.any(start <= 0):
                raise ValueError("invalid role entry")
        if not np.all(t.sum(-1) == BS * 8) or np.any(span <= 0):
            raise ValueError("invalid graph timing or incomplete dispatch")
        row = {
            "arm": arm,
            "bs": BS,
            "extra_slots_per_rank": width - 32,
            "bm": bm,
            **pairing,
            **kv_modes,
            "moe_us": span.max(-1).mean() / 1000,
            "token_ir": (t.max(-1) / t.mean(-1)).mean(),
            "total_m": m.sum(-1).mean(),
            "peak_m": m.max(-1).mean(),
            "active_slots": a.sum(-1).mean(),
            "peak_active": a.max(-1).mean(),
            "m_ir": (m.max(-1) / m.mean(-1)).mean(),
        }
        if os.getenv("GLM_REFIT4") == "1":
            row.update(bs=SOURCE, streams_per_source_rank=SOURCE, global_streams=BS,
                       shared_first=not (FAST_GRID and arm.startswith("eco")) and arm not in
                       ("eco8_dispatch", "eco8_peak2", "eco8_prefetch", "eco8_count_first"))
        if os.getenv("GLM_GRID_SOURCE"):
            if not PERFORMANCE_PAIR:
                validate_refit_setup(arm, data["setup"], native["setup"])
            row.update(native_reused=arm == "vanilla" and SOURCE == 32,
                       kv_gib_per_rank=KV_GIB, stock_offload_gib=OFFLOAD_GIB)
        if COMPACT_B128 or FAST_GRID:
            memory = data["memory"]
            if len(memory) != 8 or [r["rank"] for r in memory] != list(range(8)):
                raise ValueError("incomplete KV budget evidence")
            fields = ("kv_budget_bytes", "kv_dtype", "available_blocks", "required_blocks", "group_block_sizes")
            for rank, entry in enumerate(memory):
                if ((not PERFORMANCE_PAIR and any(entry[k] != native["memory"][rank][k] for k in fields))
                        or entry["kv_budget_bytes"] != KV_GIB << 30
                        or entry["required_blocks"] > entry["available_blocks"]):
                    raise ValueError("four arms must use the same sufficient KV pool")
            row.update(min_spare_kv_blocks=min(r["available_blocks"]-r["required_blocks"] for r in memory),
                       min_free_gib_after_prefill=min(r["free_bytes"] for r in memory)/2**30)
        if arm.startswith("eco"):
            if hydro:
                prices = {tuple(w["unit"]) for w in data["setup"]}
                if len(prices) != 1:
                    raise ValueError("inconsistent upstream cost coefficients")
                _, wb, wa, *_ = prices.pop()
                quotas = np.stack([load(root, arm, "measure", r, "quotas") for r in range(8)], axis=2)
                if not np.array_equal(quotas, counts):
                    raise ValueError("Hydro plan quotas differ from the received slot counts")
                score = quotas.sum(-1) + wb * ((quotas + bm - 1) // bm).sum(-1) + wa * (quotas > 0).sum(-1)
                row.update(wb=wb, wa=wa)
            else:
                score = clocks[:, :, :, 19]
            if not hydro and os.getenv("GLM_GRID_SOURCE"):
                wb, wa = SLOT_PRICE
                if not PERFORMANCE_PAIR or PEAK_TWO or FAST_GRID:
                    np.testing.assert_array_equal(score, t + wb * m + wa * a)
                row.update(wb=wb, wa=wa, slack=bm + wb + wa)
            if not hydro:
                routed = np.where(t > 0, clocks[:, :, :, 7] - clocks[:, :, :, 4], 0)
                accepted, offered = (clocks[:, :, :, k] for k in (17, 18))
                if (np.any(accepted < 0) or np.any(accepted > offered)
                        or np.any(accepted != accepted[:, :, :1]) or np.any(offered != offered[:, :, :1])):
                    raise ValueError("invalid auction counters")
                row.update(accepted_per_call=accepted[:, :, 0].mean(), accepted=int(accepted[:, :, 0].sum()),
                           offered=int(offered[:, :, 0].sum()), zero_accept_calls=int((accepted[:, :, 0] == 0).sum()))
                row["accept_pct"] = 100 * row["accepted"] / row["offered"] if row["offered"] else None
            if np.any(score.sum(-1) <= 0):
                raise ValueError("invalid routed cost")
            if hydro:
                if not hydro_calls.any():
                    raise ValueError("no complete Hydro EP8 calls for routed prediction metrics")
                # One bad rank affects all eight normalized shares and the top-two ranking.
                # Quota/dispatch checks and whole-MoE metrics above still use every call.
                row["routed_valid_calls"] = int(hydro_calls.sum())
                row["routed_excluded_calls"] = int((~hydro_calls).sum())
                score, routed = score[hydro_calls], routed[hydro_calls]
            elif np.any(routed[t > 0] <= 0) or (SUMMARY_FIVE and np.any(routed > span)):
                raise ValueError("invalid routed cost or timestamp span")
            row.update(
                routed_mae_pp=100
                * np.abs(
                    score / score.sum(-1, keepdims=True) - routed / routed.sum(-1, keepdims=True)
                ).mean(),
            )
            if os.getenv("GLM_GRID_SOURCE"):
                predicted = score == score.max(-1, keepdims=True)
                tied_weight = predicted / predicted.sum(-1, keepdims=True)
                second = np.partition(routed, -2, axis=-1)[..., -2, None]
                gap = routed.max(-1, keepdims=True) - routed
                row["routed_top2_pct"] = 100 * (tied_weight * (routed >= second)).sum(-1).mean()
                row["routed_slowest_gap_us"] = (tied_weight * gap).sum(-1).mean() / 1000
        if SUMMARY_FIVE:
            moe_by_arm[arm] = span.max(-1) / 1000
            row.update(trace_level=1, endpoint="combine_warp_exit", planner="Hydro" if hydro else
                       "auction" if arm.startswith("eco") else None)
            if arm == "eco8_combine":
                from glm53_peak_repair import repair_totals
                row.update(repair_totals(root / arm))
        if PERFORMANCE_PAIR and not SUMMARY_FIVE:
            from glm53_launch_compare import phase_summary
            from glm53_split_index import sample_times
            phases[arm] = phase_summary(clocks, arm.startswith("eco"), gate)
            if ORDERED_START or COUNT_FIRST:
                phases[arm]["start_order"] = start_order
            slow = span.argmax(-1)[..., None]
            phases[arm].update(
                replay2_rank_timings={
                    layer: sample_times(root / arm / "perfetto", layer, eco=arm.startswith("eco"),
                                        placement=plan_rows[layer - 3].reshape(8, -1) if DISPATCH_PAIR or PEAK_TWO or (FAST_GRID and arm.startswith("eco")) else None,
                                        dispatch_counts=arm == "eco8_dispatch")
                    for layer in LAYERS},
                slow_rank_dispatch_to_first_pull_us=np.take_along_axis(
                    clocks[..., 2] - clocks[..., 0], slow, axis=2).mean() / 1000,
                peak_routed_us=(clocks[..., 7] - clocks[..., 4]).max(-1).mean() / 1000,
                moe_us_by_50_steps=(span.max(-1) / 1000).reshape(20, 50, 75).mean((1, 2)).tolist())
            if PEAK_TWO or (FAST_GRID and arm.startswith("eco")):
                from glm53_peak_repair import launch_metrics, repair_totals, routed_balance
                phases[arm].update(routed_balance(routed), **launch_metrics(clocks))
                row.update(repair_totals(root / arm))
        summaries.append(row)
    if SUMMARY_FIVE and hydro_calls is not None:
        for row in summaries:
            row["moe_us_on_hydro_valid_calls"] = float(moe_by_arm[row["arm"]][hydro_calls].mean())
    if PERFORMANCE_PAIR and not SUMMARY_FIVE:
        if not FAST_GRID and tuple(arms) != PAIR_ARMS:
            raise ValueError("unexpected performance-pair schedule")
        (root / "pair-phases.json").write_text(json.dumps(phases, indent=2) + "\n")
    refs = {r["arm"]: r["moe_us"] for r in summaries} if FAST_GRID else {}
    if SELF_ROUTE:
        from glm53_self_route import baseline_rows
        refs.update({k: float(v["moe_us"]) for k, v in baseline_rows().items() if k in ("vanilla", "rr")})
    for row in summaries:
        if SELF_ROUTE:
            row.update(self_route=not PORT_PAIR and (not CANONICAL_PAIR or row["arm"] == "eco8_canonical"),
                       comparison_source="historical formal.b64-fjrShEpV" if not CANONICAL_PAIR else "paired eco8")
            if CANONICAL_PAIR:
                row["vs_paired_eco8_pct"] = 100 * (row["moe_us"] / refs["eco8"] - 1)
        if FAST_GRID:
            if SUMMARY_FIVE and "rr8" in refs:
                row["vs_rr8_pct"] = 100 * (row["moe_us"] / refs["rr8"] - 1)
            row["segment_steps"] = SEGMENT_STEPS
            row["vs_native_pct"] = 100 * (row["moe_us"]/refs["vanilla"]-1)
            if "rr" in refs:
                row["vs_rr_pct"] = 100 * (row["moe_us"]/refs["rr"]-1)
            continue
        if COUNT_FIRST:
            from glm53_count_first import baseline
            reference = baseline()
            row.update(vs_prefetch_us=row["moe_us"]-reference, vs_prefetch_pct=100*(row["moe_us"]/reference-1))
            continue
        if SHARED_PREFETCH:
            from glm53_shared_prefetch import historical_moe
            baseline = historical_moe()
            row.update(vs_peak2_us=row["moe_us"]-baseline,
                       vs_peak2_pct=100*(row["moe_us"]/baseline-1))
            continue
        if PEAK_TWO:
            from glm53_peak_repair import historical_row
            baseline = float(historical_row()["moe_us"])
            row.update(vs_historical_eco8_us=row["moe_us"]-baseline,
                       vs_historical_eco8_pct=100*(row["moe_us"]/baseline-1))
            continue
        if PERFORMANCE_PAIR:
            reference = PAIR_ARMS[0]
            delta = row["moe_us"] - summaries[0]["moe_us"]
            row[f"vs_{reference}_us"] = delta
            row[f"vs_{reference}_pct"] = 100 * delta / summaries[0]["moe_us"]
            continue
        for key, ref in (("vs_native_pct", summaries[0]), ("vs_rr_pct", summaries[1])):
            row[key] = 100 * (row["moe_us"] / ref["moe_us"] - 1)
    if os.getenv("GLM_GRID_SOURCE"):
        by_arm = {row["arm"]: row for row in summaries}
        if "eco12" in by_arm and "eco8" in by_arm:
            by_arm["eco12"]["vs_eco8_pct"] = 100 * (by_arm["eco12"]["moe_us"] / by_arm["eco8"]["moe_us"] - 1)
    with (output / filename).open("w") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for row in summaries for k in row)))
        writer.writeheader()
        writer.writerows(summaries)
    return summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "plan", "report", *(SLOT_BUDGETS if os.getenv("GLM_SLOT_BUDGETS") == "1" else ARMS)))
    p.add_argument("root", type=Path)
    p.add_argument("--extra", type=int, choices=(1, 4, 8, 12), default=8)
    p.add_argument("--report-dir", type=Path, help="separate output directory for the five-arm CPU reduction")
    args = p.parse_args()
    if args.report_dir is not None and (args.action != "report" or not SUMMARY_FIVE):
        p.error("--report-dir requires the five-arm summary report")
    root = args.root.resolve()
    if args.action == "prepare":
        prepare(root, Path(os.environ["GLM_MODEL"]))
    elif args.action == "plan":
        plan(root, args.extra)
    elif args.action == "report" and SUMMARY_FIVE:
        completed = tuple(a for a in PAIR_ARMS if (root / a / "result.json").is_file())
        if not completed or completed[0] != "vanilla":
            raise ValueError("missing native arm and reference banks")
        reduce(root, completed, report_dir=args.report_dir)
        if completed != PAIR_ARMS:
            raise SystemExit(f"incomplete five-arm cohort: {completed}")
    elif args.action == "report" and PERFORMANCE_PAIR:
        measured = (tuple(a for a in PAIR_ARMS if (root / a / "result.json").is_file())
                    if FAST_GRID else PAIR_ARMS)
        if not measured or (FAST_GRID and not SELF_ROUTE and measured[0] != "vanilla"):
            raise ValueError("missing fresh native result")
        recovered_control_only = (measured == ("eco8",) and (root / "canonical-control.json").is_file())
        if CANONICAL_PAIR and measured != PAIR_ARMS and not recovered_control_only:
            raise ValueError("canonical comparison requires both measured arms")
        reduce(root, measured)
        from eco_trace import export
        for arm in measured:
            for layer in LAYERS:
                export(root / arm / "perfetto", f"step0002-layer{layer:02d}", check_quota=False)
        if PORT_PAIR:
            from glm53_split_index import check_dispatch_pair_samples
            from glm53_self_route import port_report
            check_dispatch_pair_samples(root, measured, LAYERS)
            port_report(root, measured)
        if FAST_GRID and "eco8" in measured:
            from glm53_split_index import check_dispatch_pair_samples
            check_dispatch_pair_samples(root, measured if CANONICAL_PAIR else ("eco8",), LAYERS)
            if CANONICAL_PAIR and measured == PAIR_ARMS:
                from glm53_self_route import canonical_report
                canonical_report(root)
            elif SELF_ROUTE and not CANONICAL_PAIR:
                from glm53_self_route import report
                report(root)
        if DISPATCH_PAIR or PEAK_TWO:
            from glm53_split_index import check_dispatch_pair_samples
            check_dispatch_pair_samples(root, PAIR_ARMS, LAYERS)
        if COUNT_FIRST:
            from glm53_count_first import report
            report(root, PAIR_ARMS[0])
        elif SHARED_PREFETCH:
            from glm53_shared_prefetch import report
            report(root, PAIR_ARMS[0])
        elif PEAK_TWO:
            from glm53_peak_repair import compare
            compare(root, Path(os.environ["GLM_SPLIT_INDEX_REFERENCE"]))
            if ORDERED_START:
                from glm53_ordered_start import report
                report(root, PAIR_ARMS[0])
    elif args.action == "report":
        reduce(root, tuple(SLOT_BUDGETS) if os.getenv("GLM_SLOT_BUDGETS") == "1" else ARMS)
    else:
        arm_run(root, args.action)
