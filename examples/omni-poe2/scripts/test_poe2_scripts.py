#!/usr/bin/env python3
"""CPU-only unit tests for `examples/omni-poe2/scripts/` (v3 pipeline & review invariants).

Runs cleanly without a GPU, PyTorch, or OpenCV installed (stubs `cv2` only if absent so tests
verify both pure-Python helpers and real PyAV/PIL encoding/decoding paths).
"""

from __future__ import annotations

import contextlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import av
import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _ensure_cv2_stub() -> None:
    """Install a lightweight NumPy/PIL stub for `cv2` when OpenCV is not installed in CPU CI."""
    if "cv2" in sys.modules:
        return
    try:
        import cv2  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    stub = types.ModuleType("cv2")
    stub.INTER_AREA = 3
    stub.COLOR_RGB2GRAY = 7
    stub.COLOR_RGB2HSV = 41

    def _resize(arr: np.ndarray, dsize: tuple[int, int], interpolation=None) -> np.ndarray:
        w, h = int(dsize[0]), int(dsize[1])
        im = Image.fromarray(arr)
        return np.asarray(im.resize((w, h), Image.Resampling.BILINEAR))

    def _cvt_color(arr: np.ndarray, code: int) -> np.ndarray:
        if code == stub.COLOR_RGB2GRAY:
            return np.asarray(Image.fromarray(arr).convert("L"))
        return arr

    def _phase_correlate(a: np.ndarray, b: np.ndarray):
        return (0.0, 0.0), 0.25

    stub.resize = _resize
    stub.cvtColor = _cvt_color
    stub.phaseCorrelate = _phase_correlate
    sys.modules["cv2"] = stub


_ensure_cv2_stub()

import download_poe2  # noqa: E402
import label_poe2_colab  # noqa: E402
import label_poe2_post  # noqa: E402
import render_poe2_hud  # noqa: E402


class _FakeDevice:
    def __init__(self, spec: str):
        if ":" in spec:
            tp, idx = spec.split(":", 1)
            self.type = tp
            self.index = int(idx)
        else:
            self.type = spec
            self.index = None


class _FakeTorch:
    bfloat16 = "bf16"
    float16 = "fp16"

    def __init__(
        self,
        caps: dict[int, tuple[int, int]],
        *,
        native_bf16_by_dev: dict[int, bool] | None = None,
        supports_emul_kw: bool = True,
        default_idx: int = 0,
    ):
        self._caps = caps
        self._native_bf16_by_dev = native_bf16_by_dev or {}
        self._current = default_idx
        self.cap_calls: list[object] = []
        self.bf16_calls: list[tuple[int, bool | None]] = []

        cuda = types.SimpleNamespace()

        def _get_cap(dev):
            self.cap_calls.append(dev)
            idx = self._current if getattr(dev, "index", None) is None else dev.index
            return self._caps[idx]

        @contextlib.contextmanager
        def _dev_ctx(dev):
            prev = self._current
            if getattr(dev, "index", None) is not None:
                self._current = dev.index
            try:
                yield
            finally:
                self._current = prev

        if supports_emul_kw:
            def _is_bf16(including_emulation: bool = True) -> bool:
                self.bf16_calls.append((self._current, including_emulation))
                if including_emulation:
                    return True  # Simulate PyTorch returning True for emulated BF16 on T4!
                return self._native_bf16_by_dev.get(self._current, self._caps[self._current][0] >= 8)
        else:
            def _is_bf16() -> bool:
                self.bf16_calls.append((self._current, None))
                return True

        cuda.get_device_capability = _get_cap
        cuda.is_bf16_supported = _is_bf16
        cuda.device = _dev_ctx
        self.cuda = cuda

    @staticmethod
    def device(spec: str) -> _FakeDevice:
        return _FakeDevice(spec)


class _StrictBf16Tensor:
    """Mimics PyTorch BF16 tensor that crashes on `.numpy()` unless cast via `.float()` first."""

    def __init__(self, arr: np.ndarray, dtype: str = "bf16"):
        self._arr = np.asarray(arr, dtype=np.float32)
        self.dtype = dtype
        self.detached = False

    def detach(self) -> "_StrictBf16Tensor":
        out = _StrictBf16Tensor(self._arr, dtype=self.dtype)
        out.detached = True
        return out

    def float(self) -> "_StrictBf16Tensor":
        out = _StrictBf16Tensor(self._arr, dtype="fp32")
        out.detached = self.detached
        return out

    def cpu(self) -> "_StrictBf16Tensor":
        return self

    def numpy(self) -> np.ndarray:
        if self.dtype == "bf16":
            raise TypeError("Got unsupported ScalarType BFloat16")
        return self._arr


class TestLabelerCudaAndBf16(unittest.TestCase):
    def test_select_cuda_autocast_dtype_rejects_emulated_t4_and_probes_target_index(self):
        # Single T4 (SM 7.5): emulated is_bf16_supported() is True, native is False -> must pick float16.
        t4 = _FakeTorch({0: (7, 5)}, native_bf16_by_dev={0: False}, supports_emul_kw=True)
        self.assertEqual(label_poe2_post.select_cuda_autocast_dtype(t4, "cuda:0"), _FakeTorch.float16)
        self.assertIsNone(label_poe2_post.select_cuda_autocast_dtype(t4, "cpu"))

        # Multi-GPU: GPU 0 = A100 (8, 0), GPU 1 = T4 (7, 5). Probing cuda:1 MUST probe GPU 1 -> float16!
        mixed_a = _FakeTorch({0: (8, 0), 1: (7, 5)}, supports_emul_kw=True, default_idx=0)
        self.assertEqual(label_poe2_post.select_cuda_autocast_dtype(mixed_a, "cuda:0"), _FakeTorch.bfloat16)
        self.assertEqual(label_poe2_post.select_cuda_autocast_dtype(mixed_a, "cuda:1"), _FakeTorch.float16)
        self.assertEqual(mixed_a.cap_calls[-1].index, 1)

        # Multi-GPU reversed: GPU 0 = T4 (7, 5), GPU 1 = A100 (8, 0). Probing cuda:1 or "1" -> bfloat16!
        mixed_b = _FakeTorch(
            {0: (7, 5), 1: (8, 0)},
            native_bf16_by_dev={0: False, 1: True},
            supports_emul_kw=True,
            default_idx=0,
        )
        self.assertEqual(label_poe2_post.select_cuda_autocast_dtype(mixed_b, "cuda:1"), _FakeTorch.bfloat16)
        self.assertEqual(mixed_b.bf16_calls[-1], (1, False))
        self.assertEqual(label_poe2_post.select_cuda_autocast_dtype(mixed_b, "1"), _FakeTorch.bfloat16)

        # Older PyTorch without `including_emulation` param relies on capability >= 8 check alone.
        old_t4 = _FakeTorch({0: (7, 5)}, supports_emul_kw=False)
        old_a100 = _FakeTorch({0: (8, 0)}, supports_emul_kw=False)
        self.assertEqual(label_poe2_post.select_cuda_autocast_dtype(old_t4, "cuda:0"), _FakeTorch.float16)
        self.assertEqual(label_poe2_post.select_cuda_autocast_dtype(old_a100, "cuda:0"), _FakeTorch.bfloat16)

        # SM 8.0 where driver reports native bf16 unsupported -> falls back to float16.
        no_native = _FakeTorch({0: (8, 0)}, native_bf16_by_dev={0: False}, supports_emul_kw=True)
        self.assertEqual(label_poe2_post.select_cuda_autocast_dtype(no_native, "cuda:0"), _FakeTorch.float16)

    def test_bf16_outputs_cast_to_fp32_before_post_process_and_numpy(self):
        seen_dtypes: list[tuple[str, str]] = []

        class _FakeOutputs:
            def __init__(self):
                self.logits = _StrictBf16Tensor(np.zeros((1, 1, 2), dtype=np.float32), dtype="bf16")
                self.pred_boxes = _StrictBf16Tensor(np.zeros((1, 1, 4), dtype=np.float32), dtype="bf16")

        class _FakeInputs(dict):
            input_ids = "ids"

            def to(self, _dev):
                return self

        class _FakeProcessor:
            def __call__(self, images, text, return_tensors):
                return _FakeInputs()

            def post_process_grounded_object_detection(
                self, outputs, input_ids, threshold, text_threshold, target_sizes
            ):
                seen_dtypes.append((outputs.logits.dtype, outputs.pred_boxes.dtype))
                # Return BF16 tensors to ensure `.detach().float().cpu().numpy()` handles them too.
                return [
                    {
                        "boxes": _StrictBf16Tensor(np.array([[100.0, 100.0, 200.0, 200.0]]), dtype="bf16"),
                        "scores": _StrictBf16Tensor(np.array([0.75]), dtype="bf16"),
                        "text_labels": ["monster"],
                    }
                ]

        fake_torch = types.SimpleNamespace(
            inference_mode=contextlib.nullcontext,
            amp=types.SimpleNamespace(autocast=lambda *_a, **_kw: contextlib.nullcontext()),
        )
        det = label_poe2_colab.GroundingDinoDetector.__new__(label_poe2_colab.GroundingDinoDetector)
        det.torch = fake_torch
        det.device = "cuda:0"
        det.box_thresh = 0.22
        det.text_thresh = 0.18
        det.split_prompts = False
        det.amp_dtype = "bf16"
        det.processor = _FakeProcessor()
        det.model = lambda **_kw: _FakeOutputs()

        im = Image.new("RGB", (640, 360), (20, 20, 20))
        out = det._predict_prompt_batch([im], label_poe2_colab.GDINO_PROMPT_ENTITIES, batch_size=1)
        self.assertEqual(seen_dtypes, [("fp32", "fp32")])
        self.assertEqual(len(out), 1)
        self.assertEqual(len(out[0]), 1)
        self.assertEqual(out[0][0]["class_id"], 1)
        self.assertAlmostEqual(out[0][0]["score"], 0.75, places=4)

    def test_gdino_prompts_end_with_dot_separator(self):
        for p in (
            label_poe2_colab.GDINO_PROMPT,
            label_poe2_colab.GDINO_PROMPT_ENTITIES,
            label_poe2_colab.GDINO_PROMPT_EFFECTS,
        ):
            self.assertTrue(p.endswith(" ."), f"prompt must end with ' .': {p!r}")


class TestPersistenceOrderingAndMonotonicity(unittest.TestCase):
    def test_sol_two_frame_scenario_isolated_motion_blobs_never_crowd_out_tracked_gdino_enemy(self):
        # Frame 0: 8 isolated non-overlapping comp_diff motion blobs (score 0.44) + 1 real GDINO enemy (score 0.40).
        motion_blobs = [
            {
                "class_id": 1,
                "cx": 0.15 + 0.08 * i,
                "cy": 0.25 if i < 4 else 0.62,
                "w": 0.05,
                "h": 0.08,
                "score": 0.44,
                "_source": "comp_diff",
            }
            for i in range(8)
        ]
        real_enemy = {
            "class_id": 1,
            "cx": 0.50,
            "cy": 0.40,
            "w": 0.08,
            "h": 0.12,
            "score": 0.40,
            "_source": "gdino",
        }
        frame0 = list(motion_blobs) + [dict(real_enemy)]
        frame1 = [dict(real_enemy)]

        out, persist_dropped, bridged = label_poe2_post.postprocess_clip_boxes(
            [frame0, frame1],
            temporal_persist=True,
            temporal_smooth=False,
        )
        self.assertEqual(bridged, 0)
        self.assertEqual(persist_dropped, 8)
        self.assertEqual(len(out[0]), 1, "tracked 0.40 GDINO enemy must survive in frame 0")
        self.assertEqual(len(out[1]), 1, "tracked 0.40 GDINO enemy must survive in frame 1")
        self.assertAlmostEqual(out[0][0]["cx"], 0.50, places=4)
        self.assertAlmostEqual(out[0][0]["cy"], 0.40, places=4)

        # When > 8 real tracked enemies survive persistence, max_per_cls cap (8) is still enforced afterwards.
        many_tracked = [
            {
                "class_id": 1,
                "cx": 0.12 + 0.08 * (i % 5),
                "cy": 0.24 if i < 5 else 0.58,
                "w": 0.05,
                "h": 0.08,
                "score": 0.40 + 0.01 * i,
                "_source": "gdino",
            }
            for i in range(10)
        ]
        capped_out, _, _ = label_poe2_post.postprocess_clip_boxes(
            [list(many_tracked), [dict(b) for b in many_tracked]],
            temporal_persist=True,
            temporal_smooth=False,
        )
        self.assertEqual(len(capped_out[0]), label_poe2_post.DEFAULT_MAX_PER_CLS[1])

    def test_score_monotonicity_with_motion_corroboration(self):
        # Single-frame enemy corroborated by overlapping comp_diff motion blob must survive
        # monotonically whether GDINO score is weaker (0.30) or stronger (0.45) than comp_diff (0.44).
        for gdino_score in (0.30, 0.44, 0.45, 0.47, 0.55):
            gdino_box = {
                "class_id": 1,
                "cx": 0.35,
                "cy": 0.45,
                "w": 0.10,
                "h": 0.14,
                "score": gdino_score,
                "_source": "gdino",
            }
            mot_box = {
                "class_id": 1,
                "cx": 0.35,
                "cy": 0.45,
                "w": 0.10,
                "h": 0.14,
                "score": 0.44,
                "_source": "comp_diff",
            }
            gdino_list = [gdino_box]
            tagged_mot = label_poe2_post.corroborate_enemy_candidates(gdino_list, [mot_box], [])
            self.assertTrue(gdino_box.get("_motion_corroborated", False))
            self.assertTrue(tagged_mot[0]["_gdino_corroborated"])

            out, dropped, _ = label_poe2_post.postprocess_clip_boxes(
                [gdino_list + tagged_mot, []],
                temporal_persist=True,
                temporal_smooth=False,
            )
            self.assertEqual(dropped, 0, f"corroborated enemy at score={gdino_score} should not drop")
            self.assertEqual(len(out[0]), 1, f"corroborated enemy at score={gdino_score} must survive")

        # Conversely, an UNCORROBORATED single-frame 0.45 GDINO box with no temporal match MUST drop.
        uncorr = {
            "class_id": 1,
            "cx": 0.35,
            "cy": 0.45,
            "w": 0.10,
            "h": 0.14,
            "score": 0.45,
            "_source": "gdino",
        }
        out_u, dropped_u, _ = label_poe2_post.postprocess_clip_boxes(
            [[uncorr], []],
            temporal_persist=True,
            temporal_smooth=False,
        )
        self.assertEqual(dropped_u, 1)
        self.assertEqual(out_u[0], [])


class TestFrames640IsolationAndDownloader(unittest.TestCase):
    def test_frames_640_subdir_resolution_and_validation(self):
        self.assertEqual(download_poe2.resolve_frames_640_subdir(None, False), "frames_640")
        self.assertEqual(download_poe2.resolve_frames_640_subdir(None, True), "frames_640_v3")
        self.assertEqual(download_poe2.resolve_frames_640_subdir("custom_640", True), "custom_640")

        self.assertEqual(label_poe2_post.resolve_frames_640_subdir(None, {}), "frames_640")
        self.assertEqual(
            label_poe2_post.resolve_frames_640_subdir(None, {"frames_640_subdir": "frames_640_v3"}),
            "frames_640_v3",
        )
        self.assertEqual(
            label_poe2_post.resolve_frames_640_subdir("override_640", {"frames_640_subdir": "frames_640_v3"}),
            "override_640",
        )

        for bad in ("", ".", "..", "../escape", "a/b", r"a\b", "C:foo", "bad\x00name"):
            with self.assertRaises(ValueError):
                download_poe2.resolve_frames_640_subdir(bad, True)
            with self.assertRaises(ValueError):
                label_poe2_post.resolve_frames_640_subdir(bad, {})
            with self.assertRaises(ValueError):
                label_poe2_post.resolve_frames_640_subdir(None, {"frames_640_subdir": bad})
        with self.assertRaises(ValueError):
            label_poe2_post.resolve_frames_640_subdir(None, {"frames_640_subdir": 123})

    def test_v3_temporal_gaps_match_documented_per_source_values(self):
        by_arch: dict[str, dict[str, list[tuple[int, int]]]] = {}
        for _src_id, split, _scen, _title, arch_id, _fname, segs in download_poe2.V3_EXPANDED_SOURCES:
            by_arch.setdefault(arch_id, {"train": [], "val": []})[split].extend(segs)

        exile_train_end = max(s + d for s, d in by_arch["youtube-6-NcZw_Rh1Q"]["train"])
        exile_val_start = min(s for s, _ in by_arch["youtube-6-NcZw_Rh1Q"]["val"])
        self.assertEqual(exile_train_end, 1490)
        self.assertEqual(exile_val_start - exile_train_end, 50)

        jerma_train_end = max(s + d for s, d in by_arch["jerma-streams-path-of-exile-2-with-ster"]["train"])
        jerma_val_start = min(s for s, _ in by_arch["jerma-streams-path-of-exile-2-with-ster"]["val"])
        self.assertEqual(jerma_train_end, 12620)
        self.assertEqual(jerma_val_start - jerma_train_end, 1180)

        self.assertEqual(by_arch["youtube-hZMpdgHb75U"]["train"], [])
        self.assertTrue(len(by_arch["youtube-hZMpdgHb75U"]["val"]) >= 1)

    def test_cache_reuse_and_scoped_segment_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            seg_dir = Path(td) / "_segments"
            seg_dir.mkdir(parents=True)
            other_pipeline_seg = seg_dir / "exilecon_walkthrough_train_s0.mp4"
            reused_seg = seg_dir / "jerma_coop_train_v3_s0_800_520.mp4"
            fresh_seg = seg_dir / "jerma_coop_train_v3_s1_1600_520.mp4"
            other_pipeline_seg.write_bytes(b"x" * 600_000)
            reused_seg.write_bytes(b"y" * 600_000)
            fresh_seg.write_bytes(b"z" * 600_000)

            # download_segment with default skip_existing=True reuses existing >500KB segment without ffmpeg.
            with mock.patch.object(download_poe2.subprocess, "run", side_effect=AssertionError("must not invoke ffmpeg")):
                ok = download_poe2.download_segment("arch", "f.mp4", 800, 520, reused_seg)
                self.assertTrue(ok)

            # keep_segments=True removes nothing.
            removed_keep = download_poe2.cleanup_run_segments(
                [reused_seg, fresh_seg], {reused_seg}, keep_segments=True
            )
            self.assertEqual(removed_keep, [])
            self.assertTrue(fresh_seg.is_file() and reused_seg.is_file() and other_pipeline_seg.is_file())

            # keep_segments=False removes ONLY newly downloaded task segments, preserving reused & other-pipeline files.
            removed = download_poe2.cleanup_run_segments(
                [reused_seg, fresh_seg],
                {reused_seg},
                keep_segments=False,
                skip_existing_segments=True,
            )
            self.assertEqual(removed, [fresh_seg])
            self.assertFalse(fresh_seg.exists())
            self.assertTrue(reused_seg.is_file(), "reused segment must not be deleted")
            self.assertTrue(other_pipeline_seg.is_file(), "another pipeline's cached segment must never be deleted")

    def test_bounded_ram_extract_and_single_pass_export(self):
        with tempfile.TemporaryDirectory() as td:
            work_dir = Path(td)
            mp4 = work_dir / "synth.mp4"
            # Write a tiny 20 FPS synthetic MP4 with 240 frames (48 ticks at 4 Hz -> >= 2 clips,
            # exercising both clip_start_idx == 0 and non-zero clip_start_idx alignment!).
            with av.open(str(mp4), mode="w") as container:
                stream = container.add_stream("mpeg4", rate=20)
                stream.width = 640
                stream.height = 360
                stream.pix_fmt = "yuv420p"
                for fi in range(240):
                    img = np.zeros((360, 640, 3), dtype=np.uint8)
                    # Draw bottom-left crimson Life Orb & bottom-right sapphire Mana Orb so HUD check passes.
                    img[300:355, 24:48] = (220, 20, 20)
                    img[300:355, 588:614] = (20, 40, 220)
                    # Moving high-contrast arena pattern so right_diff and activity score pass.
                    shift = (fi * 17) % 500
                    img[60:260, shift : min(640, shift + 120)] = (40 + (fi * 3) % 180, 180, 90)
                    img[60:260, 460:630] = ((fi * 23) % 255, 110, 140)
                    frame = av.VideoFrame.from_ndarray(img, format="rgb24")
                    for pkt in stream.encode(frame):
                        container.mux(pkt)
                for pkt in stream.encode():
                    container.mux(pkt)

            cands = download_poe2.extract_clips_from_mp4(
                mp4, "src_test", "train", "boss", "Test", stride_sec=5.5, min_activity=0.05
            )
            self.assertGreaterEqual(len(cands), 2, "240-frame MP4 must yield >= 2 clips including non-zero offset")
            self.assertGreater(cands[1]["clip_start_idx"], 0)
            for c in cands:
                self.assertNotIn("frames_4hz", c, "candidate descriptors must not retain RGB frames in RAM")
                self.assertIn("clip_start_idx", c)
                self.assertEqual(c["mp4_path"], mp4)
                self.assertEqual(len(c["hp_pct"]), download_poe2.NUM_FRAMES)

            with mock.patch.object(download_poe2.av, "open", wraps=av.open) as mock_open:
                tr_meta, va_meta = download_poe2.export_selected_dataset_clips(
                    work_dir,
                    [cands[0], cands[1]],
                    [cands[1]],
                    img_size=256,
                    frames_640_subdir="frames_640_v3",
                )
            self.assertEqual(mock_open.call_count, 1, "selected clips from the same MP4 must decode in a single pass")
            self.assertEqual(len(tr_meta), 2)
            self.assertEqual(len(va_meta), 1)
            self.assertFalse((work_dir / "frames_640").exists(), "v3 export must not touch legacy frames_640/")
            f_model = work_dir / "frames_256" / "train" / "train_001" / "f000.png"
            f_640 = work_dir / "frames_640_v3" / "train" / "train_001" / "f019.jpg"
            self.assertTrue(f_model.is_file())
            self.assertTrue(f_640.is_file())
            with Image.open(f_model) as im_m:
                self.assertEqual(im_m.size, (256, 256))
            with Image.open(f_640) as im_6:
                self.assertEqual(im_6.size, (640, 360))

    def test_postprocess_confidence_increase_never_erases_neighbor_match(self):
        # Repro: Frame 0 has overlapping GDINO (shifted slightly) + motion box (matching Frame 1).
        # Increasing GDINO confidence from 0.43 -> 0.45 must NOT erase Frame 1's tracked detection!
        mot0 = {"class_id": 1, "cx": 0.50, "cy": 0.50, "w": 0.10, "h": 0.14, "score": 0.44, "_source": "comp_diff"}
        f1_box = {"class_id": 1, "cx": 0.535, "cy": 0.50, "w": 0.10, "h": 0.14, "score": 0.40, "_source": "gdino"}
        for gdino_score in (0.43, 0.45):
            gd0 = {"class_id": 1, "cx": 0.47, "cy": 0.50, "w": 0.10, "h": 0.14, "score": gdino_score, "_source": "gdino"}
            tagged_mot = label_poe2_post.corroborate_enemy_candidates([gd0], [dict(mot0)], [])
            f0 = [gd0] + tagged_mot
            out, _, _ = label_poe2_post.postprocess_clip_boxes(
                [f0, [dict(f1_box)]], temporal_persist=True, temporal_smooth=False
            )
            self.assertEqual(len(out[1]), 1, f"Frame 1 detection dropped when GDINO score={gdino_score}")

    def test_label_clip_frames_end_to_end_returns_persist_dropped_and_monotonic_corroboration(self):
        with tempfile.TemporaryDirectory() as td:
            p0 = Path(td) / "f000.jpg"
            p1 = Path(td) / "f001.jpg"
            Image.new("RGB", (64, 36), (10, 10, 10)).save(p0)
            Image.new("RGB", (64, 36), (10, 10, 10)).save(p1)

            class _FakeDet:
                def __init__(self, batches):
                    self._batches = batches

                def predict_batch(self, _pils, batch_size=4):
                    return self._batches

            mot_frame0 = [
                {
                    "class_id": 1,
                    "cx": 0.14 + 0.08 * i,
                    "cy": 0.25 if i < 4 else 0.62,
                    "w": 0.05,
                    "h": 0.08,
                    "score": 0.44,
                    "_source": "comp_diff",
                }
                for i in range(8)
            ]
            # Extra motion blob overlapping a 0.45 GDINO enemy on frame 0 only (tests monotonicity in label_clip_frames).
            corr_mot = {
                "class_id": 1,
                "cx": 0.65,
                "cy": 0.50,
                "w": 0.08,
                "h": 0.12,
                "score": 0.44,
                "_source": "comp_diff",
            }
            tracked_gdino = {"class_id": 1, "cx": 0.50, "cy": 0.35, "w": 0.08, "h": 0.12, "score": 0.40, "_source": "gdino"}
            corr_gdino = {"class_id": 1, "cx": 0.65, "cy": 0.50, "w": 0.08, "h": 0.12, "score": 0.45, "_source": "gdino"}

            det = _FakeDet([[dict(tracked_gdino), dict(corr_gdino)], [dict(tracked_gdino)]])
            mot_seq = iter([(mot_frame0 + [corr_mot], []), ([], [])])

            with (
                mock.patch.object(label_poe2_colab, "detect_enemy_hp_bars", return_value=[]),
                mock.patch.object(label_poe2_colab, "detect_aoe_hazards", return_value=[]),
                mock.patch.object(label_poe2_colab, "detect_loot_plates", return_value=[]),
                mock.patch.object(label_poe2_colab, "compute_compensated_diff", return_value=(None, 0.0, False)),
                mock.patch.object(
                    label_poe2_colab,
                    "detect_compensated_motion_entities",
                    side_effect=lambda *_a, **_kw: next(mot_seq),
                ),
            ):
                boxes, ruins_d, persist_d, bridged = label_poe2_colab.label_clip_frames(
                    [p0, p1],
                    det,
                    batch_size=2,
                    use_clahe=False,
                    filter_static_ruins=False,
                    temporal_persist=True,
                    temporal_smooth=False,
                )

            self.assertEqual(ruins_d, 0)
            self.assertEqual(persist_d, 8)
            self.assertEqual(bridged, 0)
            f0_enemies = [b for b in boxes[0] if b["class_id"] == 1]
            f1_enemies = [b for b in boxes[1] if b["class_id"] == 1]
            self.assertEqual(len(f0_enemies), 2, "tracked 0.40 + motion-corroborated 0.45 GDINO enemies must both survive")
            self.assertEqual(len(f1_enemies), 1)
            self.assertAlmostEqual(f1_enemies[0]["cx"], 0.50, places=3)


class TestRenderHudValidation(unittest.TestCase):
    def test_format_resolution_and_memory_reject_non_finite_bool_and_non_positive(self):
        bad_vals = [float("inf"), float("-inf"), float("nan"), 1e999, True, False, 0, -1, 0.5, "inf", "nan", None]
        for bad in bad_vals:
            self.assertEqual(
                render_poe2_hud.format_resolution_label({"resolution": [bad, 256]}),
                "",
                f"expected resolution [{bad!r}, 256] to be rejected",
            )
            self.assertEqual(
                render_poe2_hud.format_resolution_label({"resolution": [256, bad]}),
                "",
                f"expected resolution [256, {bad!r}] to be rejected",
            )
            self.assertEqual(
                render_poe2_hud.format_memory_badge({"memory_channels": bad}),
                "",
                f"expected memory_channels={bad!r} to be rejected",
            )

        self.assertEqual(render_poe2_hud.format_resolution_label({"resolution": [256, 256]}), "256×256")
        self.assertEqual(render_poe2_hud.format_resolution_label({"resolution": [192.0, 192.0]}), "192×192")
        self.assertEqual(render_poe2_hud.format_memory_badge({"memory_channels": 16}), "MEM 16")
        self.assertEqual(render_poe2_hud.format_memory_badge({"memory_channels": 16.0}), "MEM 16")


if __name__ == "__main__":
    unittest.main()
