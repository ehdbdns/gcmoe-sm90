"""Exercise the native-window driver across preemption and KV cohort replacement."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sm90"))
from live_grid import run


def exercise(size, capacity, table_only=False):
    total = size * 8

    class Engine:
        def __init__(self):
            self.engine_core = NS(get_output=self.output, engine_core=NS(
                vllm_config=NS(cache_config=NS(kv_cache_size_tokens=capacity*total))))
            self.ids = []
            self.age = 0
            self.accepted = {"stats": 0, "measure": 0}
            self.placements = 0

        def add_request(self, rid, prompt, params):
            self.ids.append(rid)

        def abort_request(self, requests):
            assert requests == self.ids
            self.ids = []
            self.age = 0

        def output(self):
            valid = self.age < capacity
            return NS(scheduler_stats=NS(iteration_details=NS(num_generation_tokens=total if valid else total-1,
                                                               num_ctx_tokens=0 if valid else 1)))

        def step(self):
            self.engine_core.get_output()
            self.age += 1
            if self.age == 1:
                return [NS(request_id=i, finished=False, outputs=[NS(token_ids=[1])]) for i in self.ids]
            return range(total)

        def collective_rpc(self, method, args=()):
            if method == "_gc_live_begin":
                return [1] * 8
            if method == "_gc_live_end":
                phase, n, _, start = args
                assert start == self.accepted[phase]
                self.accepted[phase] += n
            if method == "_gc_moe_rearrange":
                assert self.accepted["stats"] == 1000
                self.placements += 1
            return [True] * 8

    engine = Engine()
    decode = NS(DATASET="dataset", _compilation_config=lambda: {},
                _read_prompts=lambda *_: ([i]*256 for i in range(total)),
                select_decode_prompts=lambda *_: [[i]*256 for i in range(total)])
    modules = {"real_decode_100_100": decode, "vllm": NS(LLM=lambda **k: NS(llm_engine=engine),
                                                        SamplingParams=lambda **k: None),
               "vllm.sampling_params": NS(RequestOutputKind=NS(DELTA=1))}
    env = dict(GC_MOE_SOURCE_BATCH=str(size), MODEL="model", GPU_UTIL=".9", MAX_BATCHED=str(max(2048,total)),
               GC_MOE_MATRIX_ARM="eco")
    if table_only:
        env.update(SM90_MAIN_TABLE_ONLY="1", SM90_LIVE_24="1", SM90_LIVE_ARM="eco12", GC_MOE_CAPACITY=str(size))
    with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), patch.dict(os.environ, env):
        run(Path(tmp))
        data = json.loads((Path(tmp)/"run.json").read_text())
        if table_only:
            assert data["main_table_only"] and data["variant"] == "eco12" and data["prompt_max"] == 8
            assert not (Path(tmp)/"sample.json").exists()
    assert engine.accepted == {"stats": 1000, "measure": 1000} and engine.placements == 1
    assert data["continuous_kv"] == (capacity > 2002)
    if not data["continuous_kv"]:
        assert len(data["prefill_steps"]) > 1 and data["capacity_restarts"]


if __name__ == "__main__":
    exercise(32, 3000)
    exercise(256, 235)
    exercise(1024, 235, table_only=True)
    print("live grid continuous and capacity-limited windows passed")
