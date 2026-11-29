import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sm100"))
import glm53_matrix as matrix
from glm53_peak_repair import unpack_repairs
from glm53_receipt import collect_grid


class SegmentEngine:
    def __init__(self):
        self.active, self.starts, self.windows = {}, [], []
        self.engine_core = object()
        self.step_in_phase = 0
        self.phase = None
        self.renewals = 0

    def add_request(self, key, prompt, params):
        if not self.active:
            self.starts.append(len(prompt["prompt_token_ids"]))
        self.active[key] = len(self.active)

    def abort_request(self, keys):
        assert set(keys) == self.active.keys()
        self.active.clear()

    def has_unfinished_requests(self):
        return bool(self.active)

    def step(self):
        self.step_in_phase += int(self.phase is not None)
        return [SimpleNamespace(request_id=k, outputs=[SimpleNamespace(token_ids=[v])])
                for k, v in self.active.items()]

    def collective_rpc(self, method, args):
        if method == "glm_setup":
            return [{}] * 8
        if method == "glm_kv_capacity":
            return [dict(kv_budget_bytes=128 << 30, available_blocks=10, required_blocks=9)] * 8
        if method == "glm_begin":
            self.phase, = args
            self.step_in_phase = 0
        if method == "glm_segment_pause":
            assert self.step_in_phase == 500
            self.phase = None
            self.renewals += 1
        if method == "glm_segment_resume":
            self.phase, = args
            assert self.step_in_phase == 500
        if method == "glm_profile" and args[0]:
            assert self.phase == "measure" and self.step_in_phase == 1
        if method == "glm_end":
            self.windows.append((self.phase, self.step_in_phase))
            self.phase = None
            return [dict(source_slices=[[i], [i]]) for i in range(8)]
        return [None] * 8


class FastGridTest(unittest.TestCase):
    def test_segments_keep_1000_full_replays_per_phase(self):
        engine = SegmentEngine()
        vllm = SimpleNamespace(LLM=lambda **kw: SimpleNamespace(llm_engine=engine),
                               SamplingParams=lambda **kw: kw)
        fake = {"vllm": vllm, "vllm.sampling_params": SimpleNamespace(RequestOutputKind=SimpleNamespace(DELTA=0)),
                "vllm.v1.engine.core_client": SimpleNamespace(InprocClient=object),
                "torch": SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 8, get_device_capability=lambda r: (10, 3)))}
        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, fake), patch.dict(matrix.os.environ,
                {"GLM_MODEL": "/test"}, clear=True), patch.multiple(matrix, FAST_GRID=True, PERFORMANCE_PAIR=True,
                BS=8, SOURCE=1, KV_GIB=128, SEGMENT_STEPS=500, validate_refit_setup=lambda *a: None):
            root = Path(td)
            (root / "prompts.json").write_text(json.dumps([[i, 1] for i in range(8)]))
            matrix.arm_run(root, "vanilla")
            self.assertEqual(engine.windows, [("stats", 1000), ("measure", 1000)])
            self.assertEqual(engine.renewals, 2)
            self.assertEqual(engine.starts, [2, 18, 18, 18])
            self.assertEqual(len(json.loads((root / "tokens.json").read_text())["tokens"]["req0"]), 2004)

    def test_b96_repair_gain_and_nine_row_receipt(self):
        c = np.zeros((1, 21), np.int64)
        c[0, 19] = (1 << 52) | (435 << 42) | (434 << 32) | 2000
        with self.assertRaises(ValueError):
            unpack_repairs(c, 402)
        np.testing.assert_array_equal(unpack_repairs(c, 434), [[434, 435]])
        with tempfile.TemporaryDirectory() as td:
            grid = Path(td)
            for n in (64, 128, 256):
                job = grid / f"formal.test{n}"
                out = job / "results"
                out.mkdir(parents=True)
                (grid / f"job-{n}").write_text(str(job))
                receipt = job / "receipt" / job.name
                receipt.mkdir(parents=True)
                (receipt / "receipt.json").write_text('{"exit_code":0}')
                with (out / "main.csv").open("w") as f:
                    writer = csv.writer(f)
                    writer.writerow(("arm", "extra_slots_per_rank", "bs", "global_streams", "native_reused"))
                    for arm, extra in zip(("vanilla", "rr", "eco8"), (0, 1, 8)):
                        writer.writerow((arm, extra, n, n*8, False))
            collect_grid(grid, out, grid, fast=True)
            with (grid / "grid-main.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 9)
