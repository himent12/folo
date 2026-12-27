"""Tests for render_tables.py (pure Python, no torch)."""

from __future__ import annotations

import contextlib, copy, io, sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_tables as rt  # noqa: E402

ENV = {"gpu": "GPU-A", "nvidia_smi": {"memory.total": "16376", "driver_version": "1.0"}, "cpu": "CPU-A", "cpu_physical": 20,
       "cpu_logical": 28, "os": "OS", "python": "3.12", "torch": "2.11", "torch_cuda": "12.8", "cudnn": 1, "ultralytics": "8.4"}
CFG = {"synthetic_dataset": {"train": 256, "val": 32}, "epochs": 3, "quick": False}
train_row = lambda **kw: {"model": "yolo26n", "amp": True, "repeat": 0, "batch": 16, "steady_images_per_s": 120.0,
                          "epochs": [{"images_per_s": 100.0, "median_batch_ms": 80.0, "cpu_cores_busy": {"ours": 2.0, "others": 1.0}}], **kw}


def render(d: dict) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): rt.render(d)
    return buf.getvalue()


class ContentionLabelTest(unittest.TestCase):
    def test_labels(self):
        for row, want in (
            ({"contention_samples": 0, "contention_errors": 3}, "unobserved (3 failed queries)"),
            ({"contention_samples": 0}, "unobserved"),
            ({"contention_samples": 4, "other_gpu_load_pct": {}}, "none"),
            ({"other_gpu_load_pct": {}}, "none seen (legacy sampler)"),
            ({"contention_samples": 2, "contention_errors": 1, "other_gpu_load_pct": {"pid 9 x": 7.0}}, "pid 9 x 7.0% (1 failed queries)"),
        ):
            self.assertEqual(rt.contention_label(row), want)


class RenderTest(unittest.TestCase):
    doc = lambda self, rows, meta_env=None: {"date": "today", "environment": ENV, "config": CFG,
                                             "sections_meta": {"train": {"environment": meta_env or ENV, "config": CFG}}, "train": rows}

    def test_trainer_table_uses_effective_batch_config_and_unknown_contention(self):
        out = render(self.doc([train_row(effective_batch=8, contention_samples=0, contention_errors=3), train_row()]))
        for s in ("synthetic 256-image set, batch 16 requested", "epoch-3 img/s"): self.assertIn(s, out)
        lines = [ln for ln in out.splitlines() if ln.startswith("| yolo26n")]
        for ln, parts in ((lines[0], ("| 8 |", "unobserved (3 failed queries)")), (lines[1], ("| 16 |", "none seen (legacy sampler)"))):
            for p in parts: self.assertIn(p, ln)

    def test_mixed_environments_are_not_merged(self):
        d = {**self.doc([train_row()], meta_env={**ENV, "gpu": "GPU-B"}), "train_step": []}
        d["sections_meta"]["train_step"] = {"environment": ENV, "config": CFG}
        out = render(d)
        for s in ("`train`:", "`train_step`:", "GPU-B"): self.assertIn(s, out)

    def test_single_environment_is_one_table(self):
        out = render(self.doc([train_row()]))
        self.assertEqual(out.count("| GPU |"), 1); self.assertNotIn("`train`:", out)

    def test_schema1_falls_back_to_top_level(self):
        d = self.doc([train_row()]); del d["sections_meta"]
        self.assertIn("GPU-A", render(copy.deepcopy(d)))


if __name__ == "__main__":
    unittest.main()
