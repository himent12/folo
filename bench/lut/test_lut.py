"""Unit tests for bench/lut/{packing,fit,initialize}.py covering FOLO v2 Frontier blocks."""

import contextlib
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit  # noqa: E402
import initialize  # noqa: E402
import packing  # noqa: E402


def _temp_dir():
    base = os.environ.get("FOLO_TEST_TMP")
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=base or None, prefix="folo-lut-")


def _write_safetensors(path: Path, meta: dict, tensors: dict[str, np.ndarray]):
    header = {"__metadata__": meta}
    body = bytearray()
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        dtype_tag = {
            np.dtype("<f2"): "F16",
            np.dtype("<f4"): "F32",
            np.dtype("u1"): "U8",
        }[arr.dtype]
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [len(body), len(body) + arr.nbytes],
        }
        body.extend(arr.tobytes())
    js = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 8)
    path.write_bytes(struct.pack("<Q", len(js)) + js + body)


def _frontier_meta(arch="folo2-s", fused=True, dtype="F16", include_null_defaults=False):
    scale = arch.split("-")[1]
    max_ch = {"n": 1024, "s": 1024, "m": 896, "l": 512, "x": 768}[scale]
    width = {"n": 0.25, "s": 0.50, "m": 0.75, "l": 1.00, "x": 1.25}[scale]
    cfg = {
        "family": "folo2",
        "spec": 3,
        "scale": scale,
        "depth": 1.0,
        "width": width,
        "max_channels": max_ch,
        "num_classes": 80,
        "in_channels": 3,
        "strides": [8, 16, 32],
        "reg_max": 16,
        "head": "o2m",
        "bn_eps": 1e-3,
        "bn_momentum": 0.03,
        "iou_head": True,
        "spd_stem": True,
        "plus": False,
        "fullpad": True,
        "mal_bias_prior": False,
        "fdr_loops": 1,
        "mhc_neck": True,
        "wide_p5": True,
        "spatial_pe": True,
        "area_attn": True,
        "aifi_layers": 1,
        "fdr_cls_ctx": True,
    }
    if include_null_defaults:
        cfg["dfl_margin"] = 0
        cfg["compact_box"] = False
    meta = {
        "folo.format": "1",
        "folo.kind": "weights",
        "folo.arch": arch,
        "folo.config": json.dumps(cfg, separators=(",", ":")),
        "folo.classes": json.dumps([f"c{i}" for i in range(80)], separators=(",", ":")),
        "folo.imgsz": "640",
        "folo.dtype": dtype,
    }
    if fused:
        meta["folo.fused"] = "true"
    return meta


def _make_lut_desc(arr: np.ndarray, bits: int):
    w = arr.reshape(arr.shape[0], -1).astype("f")
    m, k = w.shape
    gs = next(t for t in range(min(128, k), 0, -1) if k % t == 0)
    x = w.reshape(-1, gs)
    spill = bits <= 5
    levels = (1 << bits) - int(spill)
    sig = np.sqrt((x * x).mean(1, keepdims=True)).clip(min=1e-4).astype("<f2")
    book = np.linspace(-1.5, 1.5, levels, dtype=np.float32).astype("<f2")
    z = x / sig.astype("f")
    if spill:
        cut = np.quantile(np.abs(z), 0.992)
        rare = np.abs(z) > cut
    else:
        rare = np.zeros_like(x, dtype=bool)
    bf = book.astype("f")
    idx = np.searchsorted((bf[:-1] + bf[1:]) * 0.5, z).astype("i")
    idx[rare] = levels
    q = np.where(rare, x.astype("<f2"), (np.append(bf, 0.0)[idx] * sig.astype("f")).astype("<f2"))
    return q.reshape(arr.shape).astype("<f2"), (
        bits,
        book,
        sig.ravel(),
        idx.reshape(-1),
        x[rare].astype("<f2"),
    )


class TestLutFrontier(unittest.TestCase):
    def test_nbits_policy_for_frontier_tensors(self):
        # Depthwise PE convs stay uncompressed F16 even when size >= 4096.
        for name, shape in [
            ("backbone.hyper.pe.conv.weight", (256, 1, 5, 5)),
            ("backbone.area_attn.pe.conv.weight", (128, 1, 7, 7)),
            ("backbone.area_attn.pe.conv.weight", (512, 1, 7, 7)),
            ("head.fdr.dw_conv.weight", (64, 1, 3, 3)),
        ]:
            w = np.zeros(shape, dtype="<f2")
            self.assertTrue(packing.is_depthwise(w), name)
            self.assertEqual(packing.nbits(name, w, nano=False), 16, name)
            self.assertEqual(packing.nbits(name, w, nano=True), 16, name)

        # 1-D LayerScale / LayerNorm / biases stay uncompressed F16.
        for name, shape in [
            ("backbone.area_attn.gamma1", (256,)),
            ("backbone.area_attn.gamma2", (256,)),
            ("backbone.aifi0.norm1.weight", (512,)),
            ("backbone.aifi0.norm2.bias", (512,)),
            ("backbone.aifi0.gamma1", (512,)),
            ("neck.mhc_mix.mix_logits", (9,)),
        ]:
            self.assertEqual(packing.nbits(name, np.zeros(shape, dtype="<f2"), nano=False), 16, name)

        # Iterative FDR head weights (including cls_proj) stay uncompressed F16 even on folo2-l.
        for name, shape in [
            ("head.fdr.in_proj.weight", (64, 72, 1, 1)),
            ("head.fdr.cls_proj.weight", (64, 128, 1, 1)),
            ("head.fdr.box_delta.weight", (64, 64, 1, 1)),
            ("head.fdr.cls_delta.weight", (80, 64, 1, 1)),
        ]:
            self.assertEqual(packing.nbits(name, np.zeros(shape, dtype="<f2"), nano=False), 16, name)

        # Dense 4-D AreaAttention and 2-D AIFI projections are packed.
        cases = [
            ("backbone.area_attn.qkv.conv.weight", (384, 128, 1, 1), 6),
            ("backbone.area_attn.proj.conv.weight", (128, 128, 1, 1), 8),
            ("backbone.area_attn.ffn1.conv.weight", (512, 256, 1, 1), 4),
            ("backbone.area_attn.ffn2.conv.weight", (256, 512, 1, 1), 4),
            ("backbone.aifi0.qkv.weight", (768, 256), 4),
            ("backbone.aifi0.proj.weight", (256, 256), 5),
            ("backbone.aifi0.ffn1.weight", (1024, 512), 4),
            ("backbone.aifi0.ffn2.weight", (512, 1024), 4),
            ("head.cls.p3.out.weight", (80, 128, 1, 1), 8),
            ("head.box.p3.conv0.conv.weight", (64, 256, 3, 3), 6),
        ]
        for name, shape, expected_bits in cases:
            self.assertEqual(
                packing.nbits(name, np.zeros(shape, dtype="<f2"), nano=False), expected_bits, name
            )

        # Legacy v1 folo-n allocation stays unchanged.
        self.assertEqual(
            packing.nbits("backbone.down2.conv.weight", np.zeros((32, 16, 3, 3), dtype="<f2"), nano=True),
            8,
        )
        self.assertEqual(
            packing.nbits("backbone.stage5.cv1.conv.weight", np.zeros((256, 256, 1, 1), dtype="<f2"), nano=True),
            6,
        )
        self.assertEqual(
            packing.nbits("backbone.down5.conv.weight", np.zeros((256, 128, 3, 3), dtype="<f2"), nano=True),
            5,
        )

    def test_fit_load_accepts_frontier_scales(self):
        with _temp_dir() as tmp:
            tmp_path = Path(tmp)
            for arch in ("folo2-n", "folo2-s", "folo2-l", "folo2-x"):
                src = tmp_path / f"{arch}.folo"
                obs = tmp_path / f"obs_{arch}"
                obs.mkdir()
                tensors = {
                    "backbone.aifi0.qkv.weight": np.zeros((192, 64), dtype="<f2"),
                    "backbone.area_attn.pe.conv.weight": np.zeros((64, 1, 7, 7), dtype="<f2"),
                    "head.fdr.cls_proj.weight": np.zeros((32, 64, 1, 1), dtype="<f2"),
                }
                _write_safetensors(src, _frontier_meta(arch=arch), tensors)
                (obs / "source.sha256").write_text(
                    hashlib.sha256(src.read_bytes()).hexdigest(), encoding="ascii"
                )
                meta, loaded = fit.load(src, obs)
                self.assertEqual(meta["folo.arch"], arch)
                self.assertEqual(set(loaded), set(tensors))

    def test_fit_solve_weight_only_and_smem_fallback(self):
        # Frontier folo2-x (K=8640) and legacy spec=2 folo2-x (K=11520) fit within 48 KiB smem.
        self.assertGreaterEqual(fit.MAX_SMEM_K, 8640)
        self.assertGreaterEqual(fit.MAX_SMEM_K, 11520)
        self.assertLessEqual(4 * (fit.MAX_SMEM_K + 1), 49152)

        rng = np.random.default_rng(123)
        with _temp_dir() as tmp:
            tmp_path = Path(tmp)
            for idx, (shape, bits) in enumerate(
                [((64, 64), 4), ((64, 128), 5), ((64, 64, 1, 1), 6), ((32, 16, 3, 3), 8)]
            ):
                w = rng.normal(0.0, 0.25, shape).astype("<f2")
                q, db, e0, e1, desc = fit.solve(w, bits, hpath=None)
                self.assertEqual(q.shape, shape)
                self.assertEqual(db.shape, (shape[0],))
                self.assertTrue(np.isfinite(q).all() and np.all(db == 0.0))
                self.assertEqual((e0, e1), (0, 0))
                rmse = float(np.sqrt(np.mean((w.astype("f") - q.astype("f")) ** 2)))
                self.assertLess(rmse, 0.05, f"shape={shape} bits={bits} rmse={rmse}")
                out_path = tmp_path / f"solve_{idx}.folo"
                meta = _frontier_meta(arch="folo2-n")
                weights = {"layer.weight": q.copy(), "layer.bias": np.zeros((shape[0],), dtype="<f2")}
                packing.export(meta, weights, {"layer.weight": desc}, out_path)
                decoded = packing.unpack(out_path.read_bytes())
                np.testing.assert_array_equal(decoded["layer.weight"].view("u2"), q.view("u2"))

            # All-zero tensors (step-0 zero-init projections) round-trip to exact zeros.
            for bits in (4, 6, 8):
                zeros = np.zeros((64, 64), dtype="<f2")
                q, _, _, _, desc = fit.solve(zeros, bits, hpath=None)
                self.assertTrue(np.all(q == 0.0), f"bits={bits}")
                self.assertTrue(np.all(np.diff(desc[1].astype("f")) >= 0.0), f"bits={bits}")

            # K exceeding the 48 KiB shared-memory limit warns and falls back to weight-only.
            oversized = rng.normal(0.0, 0.1, (2, fit.MAX_SMEM_K + 129)).astype("<f2")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                q, db, e0, e1, _ = fit.solve(oversized, 4, hpath=tmp_path / "unused.x")
            self.assertIn("falling back to weight-only", stderr.getvalue())
            self.assertEqual((e0, e1), (0, 0))
            self.assertTrue(np.isfinite(q).all() and np.all(db == 0.0))

    def test_export_unpack_and_initialize_frontier_round_trip(self):
        rng = np.random.default_rng(42)
        with _temp_dir() as tmp:
            tmp_path = Path(tmp)
            fused_meta = _frontier_meta(arch="folo2-s", fused=True, dtype="F16")
            raw_meta = _frontier_meta(
                arch="folo2-s", fused=False, dtype="F32", include_null_defaults=True
            )
            self.assertEqual(initialize.model_config(fused_meta), initialize.model_config(raw_meta))

            # Build representative fused F16 Frontier weights covering all 5 extensions + WS-QARep.
            fused_weights = {
                "backbone.stage5.rep0.conv.weight": rng.normal(0, 0.1, (64, 64, 3, 3)).astype("<f2"),
                "backbone.stage5.rep0.conv.bias": rng.normal(0, 0.1, (64,)).astype("<f2"),
                "backbone.hyper.pe.conv.weight": rng.normal(0, 0.1, (256, 1, 5, 5)).astype("<f2"),
                "backbone.hyper.pe.conv.bias": rng.normal(0, 0.1, (256,)).astype("<f2"),
                "backbone.area_attn.qkv.conv.weight": rng.normal(0, 0.1, (192, 64, 1, 1)).astype("<f2"),
                "backbone.area_attn.qkv.conv.bias": rng.normal(0, 0.1, (192,)).astype("<f2"),
                "backbone.area_attn.pe.conv.weight": rng.normal(0, 0.1, (256, 1, 7, 7)).astype("<f2"),
                "backbone.area_attn.pe.conv.bias": rng.normal(0, 0.1, (256,)).astype("<f2"),
                "backbone.area_attn.gamma1": rng.normal(0, 0.05, (256,)).astype("<f2"),
                "backbone.aifi0.norm1.weight": np.ones((128,), dtype="<f2"),
                "backbone.aifi0.qkv.weight": rng.normal(0, 0.1, (384, 128)).astype("<f2"),
                "backbone.aifi0.qkv.bias": rng.normal(0, 0.1, (384,)).astype("<f2"),
                "backbone.aifi0.gamma1": rng.normal(0, 0.05, (128,)).astype("<f2"),
                "head.fdr.cls_proj.weight": rng.normal(0, 0.05, (64, 128, 1, 1)).astype("<f2"),
            }

            qstate = {}
            for k, arr in list(fused_weights.items()):
                bits = packing.nbits(k, arr, nano=False)
                if bits < 16:
                    q, desc = _make_lut_desc(arr, bits)
                    fused_weights[k] = q
                    qstate[k] = desc

            self.assertEqual(
                set(qstate),
                {
                    "backbone.stage5.rep0.conv.weight",
                    "backbone.area_attn.qkv.conv.weight",
                    "backbone.aifi0.qkv.weight",
                },
            )

            packed_path = tmp_path / "frontier-lut1.folo"
            packing.export(fused_meta, fused_weights, qstate, packed_path)
            decoded = packing.unpack(packed_path.read_bytes())
            self.assertEqual(decoded.keys(), fused_weights.keys())
            for k, arr in fused_weights.items():
                np.testing.assert_array_equal(decoded[k].view("u2"), arr.view("u2"))

            # Build matching unfused F32 source weights and verify initialize.py produces lut1-init.
            raw_weights = {
                "backbone.stage5.rep0.w3x3": np.zeros((64, 64, 3, 3), dtype="<f4"),
                "backbone.stage5.rep0.w1x3": np.zeros((64, 64, 1, 3), dtype="<f4"),
                "backbone.stage5.rep0.w3x1": np.zeros((64, 64, 3, 1), dtype="<f4"),
                "backbone.stage5.rep0.w1x1": np.zeros((64, 64, 1, 1), dtype="<f4"),
                "backbone.stage5.rep0.gamma_id": np.ones((64,), dtype="<f4"),
                "backbone.hyper.pe.conv.weight": np.zeros((256, 1, 5, 5), dtype="<f4"),
                "backbone.area_attn.qkv.conv.weight": np.zeros((192, 64, 1, 1), dtype="<f4"),
                "backbone.area_attn.pe.conv.weight": np.zeros((256, 1, 7, 7), dtype="<f4"),
                "backbone.area_attn.gamma1": np.zeros((256,), dtype="<f4"),
                "backbone.aifi0.norm1.weight": np.ones((128,), dtype="<f4"),
                "backbone.aifi0.qkv.weight": np.zeros((384, 128), dtype="<f4"),
                "backbone.aifi0.qkv.bias": np.zeros((384,), dtype="<f4"),
                "backbone.aifi0.gamma1": np.zeros((128,), dtype="<f4"),
                "head.fdr.cls_proj.weight": np.zeros((64, 128, 1, 1), dtype="<f4"),
            }
            for prefix, c in [
                ("backbone.stage5.rep0.", 64),
                ("backbone.hyper.pe.", 256),
                ("backbone.area_attn.qkv.", 192),
                ("backbone.area_attn.pe.", 256),
            ]:
                raw_weights[prefix + "bn.weight"] = np.ones((c,), dtype="<f4")
                raw_weights[prefix + "bn.bias"] = np.zeros((c,), dtype="<f4")
                raw_weights[prefix + "bn.running_mean"] = np.zeros((c,), dtype="<f4")
                raw_weights[prefix + "bn.running_var"] = np.ones((c,), dtype="<f4")

            source_path = tmp_path / "frontier-source-f32.folo"
            init_path = tmp_path / "frontier-lut1-init.folo"
            _write_safetensors(source_path, raw_meta, raw_weights)
            initialize.initialize(SimpleNamespace(packed=packed_path, source=source_path, dest=init_path))

            init_md, init_tensors = initialize.read(init_path)
            self.assertEqual(init_md["folo.packing"], "lut1-init")
            self.assertNotIn("folo.fused", init_md)
            self.assertEqual(init_tensors["backbone.stage5.rep0.w3x3"].dtype, np.uint8)
            for strip in ("w1x1", "w1x3", "w3x1"):
                self.assertEqual(init_tensors[f"backbone.stage5.rep0.{strip}"].shape, (0,))
            self.assertEqual(init_tensors["backbone.area_attn.qkv.conv.weight"].dtype, np.uint8)
            self.assertEqual(init_tensors["backbone.aifi0.qkv.weight"].dtype, np.uint8)
            self.assertEqual(init_tensors["backbone.hyper.pe.conv.weight"].dtype, np.float16)
            self.assertEqual(init_tensors["backbone.area_attn.pe.conv.weight"].dtype, np.float16)
            self.assertEqual(init_tensors["head.fdr.cls_proj.weight"].dtype, np.float16)


if __name__ == "__main__":
    unittest.main()
