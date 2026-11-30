"""One native H20 EP8 arm, with resident KV and no reference replay."""
import json
import os
import sys
import time
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / "scripts"))
if os.environ.get("SM90_LIVE_GRID") == "1":
    # Spawned vLLM workers import this entry point in a fresh interpreter.
    sys.path[:0] = [str(repo / "patches"), str(repo / "integration")]
    import vllm_warmup_compat
    vllm_warmup_compat.install()
    import deepep_compare  # noqa: F401  registers the GC backend


def short_prompts(records, count, width=32):
    # Keep distinct real token sequences even when several prompts share a system prefix.
    result = {}
    longest = max(map(len, records), default=0)
    # Keep the original non-overlapping fragments first. A large batch may
    # need other distinct contiguous slices from the same real records.
    for start in range(width):
        for offset in range(start, longest - width + 1, width):
            for row in records:
                part = tuple(row[offset:offset + width])
                if len(part) == width:
                    result.setdefault(part, None)
                if len(result) == count:
                    return list(map(list, result))
    raise ValueError(f"dataset supplies only {len(result)} distinct {width}-token prompts")


def run(folder):
    from real_decode_100_100 import DATASET, _compilation_config, _read_prompts, select_decode_prompts
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    size = int(os.environ["GC_MOE_SOURCE_BATCH"])
    total = 8 * size
    arm = os.environ["GC_MOE_MATRIX_ARM"]
    chunk = int(os.environ["MAX_BATCHED"])
    compact = os.getenv("SM90_MAIN_TABLE_ONLY") == "1" and size >= 512
    if size >= 256:
        records = [p for path in DATASET.split(",") for p in _read_prompts(path, 256, 2048)]
        prompts = short_prompts(records, total, width=8 if compact else 32)
    else:
        prompts = select_decode_prompts(total, 256, 2048)
    if len(set(map(tuple, prompts))) != total:
        raise ValueError("expected distinct prompts for all EP8 streams")
    # Includes generation by early requests while the last requests prefill.
    # Leave room for that tail even when the decode grid fills the scheduler.
    prefill_allowance = max(512, 4 * ((sum(map(len, prompts)) + chunk - 1) // chunk) + 256)
    output_budget = 2000 + prefill_allowance + 8
    llm = LLM(model=os.environ["MODEL"], tensor_parallel_size=8, enable_expert_parallel=True,
              enable_prefix_caching=False, max_num_seqs=total, max_num_batched_tokens=chunk,
              max_model_len=max(map(len, prompts)) + output_budget, dtype="bfloat16",
              gpu_memory_utilization=float(os.environ["GPU_UTIL"]), trust_remote_code=True,
              moe_backend="gc_moe", all2all_backend="allgather_reducescatter",
              disable_log_stats=False, enable_logging_iteration_details=True, async_scheduling=False,
              compilation_config=_compilation_config(), enforce_eager=False)
    engine = llm.llm_engine
    params = SamplingParams(max_tokens=output_budget, temperature=0, ignore_eos=True,
                            detokenize=False, output_kind=RequestOutputKind.DELTA)
    original = engine.engine_core.get_output
    scheduled = []

    def get_output():
        out = original()
        details = getattr(out.scheduler_stats, "iteration_details", None)
        if details is not None:
            scheduled.append((details.num_generation_tokens, details.num_ctx_tokens))
        return out

    engine.engine_core.get_output = get_output
    serial = 0
    ids = []
    prefill = []

    def start_cohort():
        nonlocal serial, ids
        if ids:
            engine.abort_request(ids)
        serial += 1
        ids = [f"c{serial}-req{i}" for i in range(total)]
        for rid, tokens in zip(ids, prompts):
            engine.add_request(rid, {"prompt_token_ids": tokens}, params)
        seen = set()
        steps = 0
        while len(seen) < total:
            for o in engine.step():
                if o.finished:
                    raise RuntimeError("a stream finished before the full batch became active")
                if o.outputs and o.outputs[0].token_ids:
                    seen.add(o.request_id)
            steps += 1
            if steps >= prefill_allowance:
                raise RuntimeError(f"prefill did not reach {total} live streams within {steps} steps")
        # First pure-decode entry may finalize the graph. Exclude it from both windows.
        scheduled.clear()
        output = engine.step()
        if scheduled != [(total, 0)] or len(output) != total:
            raise RuntimeError(f"full decode unavailable after prefill: {scheduled}")
        prefill.append(steps)
        print(f"cohort {serial}: {total} live requests, prefill={steps} steps", flush=True)

    start_cohort()
    meta = dict(bs_per_rank=size, global_streams=total, arm=arm, setup=engine.collective_rpc("_gc_live_setup"),
                prompt_min=min(map(len, prompts)), prompt_max=max(map(len, prompts)), segments=[],
                kv_tokens=engine.engine_core.engine_core.vllm_config.cache_config.kv_cache_size_tokens)
    if os.getenv("SM90_MAIN_TABLE_ONLY") == "1":
        meta.update(main_table_only=True, source_capacity=int(os.environ["GC_MOE_CAPACITY"]),
                    gpu_utilization=float(os.environ["GPU_UTIL"]), nccl_ib_disable=os.getenv("NCCL_IB_DISABLE"))
    if os.getenv("SM90_REPLICA_PAIR") == "1":
        import hashlib
        meta["prompts_sha256"] = hashlib.sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()
    cohort_steps = 0
    limit = 2000
    for phase in ("stats", "measure"):
        step = 0
        while step < 1000:
            if cohort_steps >= limit:
                start_cohort()
                cohort_steps = 0
            # Until large-BS capacity is known, preserve completed blocks on a preemption.
            n = min(100 if size >= 256 else 1000, 1000-step, limit-cohort_steps)
            epochs = engine.collective_rpc("_gc_live_begin", args=(phase,))
            if len(epochs) != 8 or len(set(epochs)) != 1:
                raise RuntimeError("ranks disagree on the opening epoch")
            engine.collective_rpc("_gc_moe_sync")
            scheduled.clear()
            start = time.perf_counter()
            good = 0
            for _ in range(n):
                out = engine.step()
                if len(scheduled) != good + 1 or scheduled[-1] != (total, 0) or len(out) != total:
                    break
                good += 1
            engine.collective_rpc("_gc_moe_sync")
            elapsed = time.perf_counter() - start
            if good != n or len(scheduled) != n:
                engine.collective_rpc("_gc_live_end", args=(phase, 0, str(folder), step))
                if not scheduled:
                    raise ValueError("missing scheduler generation/context counters")
                if size < 256 or cohort_steps + good < 2:
                    raise RuntimeError(f"full decode unavailable: {phase} step {step}, last={scheduled[-1:]}")
                # Only a shorter context can salvage an actual capacity-limited batch.
                # The attempted block contributes neither statistics nor measurements.
                previous = limit
                limit = min(limit, max(1, (cohort_steps + good) * 3 // 4))
                if limit >= previous:
                    raise RuntimeError("repeated loss of the full batch at the reduced context length")
                meta.setdefault("capacity_restarts", []).append(dict(phase=phase, offset=step,
                    completed_in_cohort=cohort_steps, discarded=good, scheduler=scheduled[-1],
                    new_cohort_limit=limit))
                print(f"full batch lost; retaining BS{size}/rank and refreshing KV every {limit} decode steps", flush=True)
                start_cohort()
                cohort_steps = 0
                continue
            engine.collective_rpc("_gc_live_end", args=(phase, n, str(folder), step))
            meta["segments"].append(dict(phase=phase, offset=step, steps=n, cohort=serial,
                                         elapsed_s=elapsed, first_epoch=epochs[0]))
            cohort_steps += n
            step += n
            print(f"{phase}: {step}/1000", flush=True)
        if phase == "stats" and arm != "vanilla":
            if engine.collective_rpc("_gc_moe_rearrange") != [True] * 8:
                raise ValueError("EPLB did not install the learned per-layer placement")
    meta.update(prefill_steps=list(prefill), continuous_kv=serial == 1)
    if os.environ.get("SM90_LIVE_24") == "1":
        meta["variant"] = os.environ["SM90_LIVE_ARM"]
    with (folder/"run.json.tmp").open("w") as f:
        json.dump(meta, f, indent=2)
    (folder/"run.json.tmp").replace(folder/"run.json")
    if "variant" in meta and os.getenv("SM90_MAIN_TABLE_ONLY") != "1":
        # The timed row is durable before the extra decode. Sample the resident
        # cohort if possible, or refresh once on the same placement and batch.
        for attempt in range(2):
            if attempt:
                start_cohort()
            epochs = engine.collective_rpc("_gc_live_sample_start")
            if len(epochs) != 8 or len(set(epochs)) != 1:
                raise ValueError("ranks disagree on the sample epoch")
            scheduled.clear()
            try:
                output = engine.step()
            finally:
                replays = engine.collective_rpc("_gc_live_sample_stop")
            if scheduled == [(total, 0)] and len(output) == total and replays == [1] * 8:
                engine.collective_rpc("_gc_live_sample_end", args=(epochs[0], str(folder)))
                (folder/"sample.json").write_text(json.dumps(dict(layer=8, epoch=epochs[0],
                    refreshed_cohort=bool(attempt), after_measured_steps=1000)))
                break
        else:
            raise ValueError("post-measurement diagnostic could not capture a full batch")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
