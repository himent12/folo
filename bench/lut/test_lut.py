"""Unit tests for bench/lut/{packing,fit,initialize}.py covering FOLO v2 Frontier blocks."""

import contextlib, hashlib, io, json, sys, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from _test_support import TempDirCase  # noqa: E402
import fit, initialize, packing  # noqa: E402


def _frontier_meta(arch="folo2-s", fused=True, dtype="F16", include_null_defaults=False):
    scale = arch.split("-")[1]
    cfg = {
        "family": "folo2", "spec": 3, "scale": scale, "depth": 1.0,
        "width": {"n": 0.25, "s": 0.50, "m": 0.75, "l": 1.00, "x": 1.25}[scale],
        "max_channels": {"n": 1024, "s": 1024, "m": 896, "l": 512, "x": 768}[scale],
        "num_classes": 80, "in_channels": 3, "strides": [8, 16, 32], "reg_max": 16, "head": "o2m",
        "bn_eps": 1e-3, "bn_momentum": 0.03, "iou_head": True, "spd_stem": True, "plus": False,
        "fullpad": True, "mal_bias_prior": False, "fdr_loops": 1, "mhc_neck": True, "wide_p5": True,
        "spatial_pe": True, "area_attn": True, "aifi_layers": 1, "fdr_cls_ctx": True,
        **({"dfl_margin": 0, "compact_box": False} if include_null_defaults else {}),
    }
    return {
        "folo.format": "1", "folo.kind": "weights", "folo.arch": arch,
        "folo.config": json.dumps(cfg, separators=(",", ":")),
        "folo.classes": json.dumps([f"c{i}" for i in range(80)], separators=(",", ":")),
        "folo.imgsz": "640", "folo.dtype": dtype, **({"folo.fused": "true"} if fused else {}),
    }


class TestLutFrontier(TempDirCase):
    prefix = "folo-lut-"

    def test_nbits_policy_for_frontier_tensors(self):
        for name, shape in (("backbone.hyper.pe.conv.weight", (256, 1, 5, 5)), ("backbone.area_attn.pe.conv.weight", (128, 1, 7, 7)),
                            ("backbone.area_attn.pe.conv.weight", (512, 1, 7, 7)), ("head.fdr.dw_conv.weight", (64, 1, 3, 3))):
            w = np.zeros(shape, dtype="<f2")
            self.assertTrue(packing.is_depthwise(w), name)
            self.assertEqual((packing.nbits(name, w, nano=False), packing.nbits(name, w, nano=True)), (16, 16), name)

        for name, shape in (("backbone.area_attn.gamma1", (256,)), ("backbone.area_attn.gamma2", (256,)),
                            ("backbone.aifi0.norm1.weight", (512,)), ("backbone.aifi0.norm2.bias", (512,)),
                            ("backbone.aifi0.gamma1", (512,)), ("neck.mhc_mix.mix_logits", (9,)),
                            ("head.fdr.in_proj.weight", (64, 72, 1, 1)), ("head.fdr.cls_proj.weight", (64, 128, 1, 1)),
                            ("head.fdr.box_delta.weight", (64, 64, 1, 1)), ("head.fdr.cls_delta.weight", (80, 64, 1, 1))):
            self.assertEqual(packing.nbits(name, np.zeros(shape, dtype="<f2"), nano=False), 16, name)

        for name, shape, expected in (
            ("backbone.area_attn.qkv.conv.weight", (384, 128, 1, 1), 6), ("backbone.area_attn.proj.conv.weight", (128, 128, 1, 1), 8),
            ("backbone.area_attn.ffn1.conv.weight", (512, 256, 1, 1), 4), ("backbone.area_attn.ffn2.conv.weight", (256, 512, 1, 1), 4),
            ("backbone.aifi0.qkv.weight", (768, 256), 4), ("backbone.aifi0.proj.weight", (256, 256), 5),
            ("backbone.aifi0.ffn1.weight", (1024, 512), 4), ("backbone.aifi0.ffn2.weight", (512, 1024), 4),
            ("head.cls.p3.out.weight", (80, 128, 1, 1), 8), ("head.box.p3.conv0.conv.weight", (64, 256, 3, 3), 6),
        ):
            self.assertEqual(packing.nbits(name, np.zeros(shape, dtype="<f2"), nano=False), expected, name)

        for name, shape, expected in (
            ("backbone.down2.conv.weight", (32, 16, 3, 3), 8),
            ("backbone.stage5.cv1.conv.weight", (256, 256, 1, 1), 6),
            ("backbone.down5.conv.weight", (256, 128, 3, 3), 5),
        ):
            self.assertEqual(packing.nbits(name, np.zeros(shape, dtype="<f2"), nano=True), expected, name)

    def test_fit_load_accepts_frontier_scales(self):
        for arch in ("folo2-n", "folo2-s", "folo2-l", "folo2-x"):
            src, obs = self.root / f"{arch}.folo", self.root / f"obs_{arch}"
            obs.mkdir()
            tensors = {"backbone.aifi0.qkv.weight": np.zeros((192, 64), dtype="<f2"),
                       "backbone.area_attn.pe.conv.weight": np.zeros((64, 1, 7, 7), dtype="<f2"),
                       "head.fdr.cls_proj.weight": np.zeros((32, 64, 1, 1), dtype="<f2")}
            packing.write_safetensors(src, _frontier_meta(arch=arch), tensors)
            (obs / "source.sha256").write_text(hashlib.sha256(src.read_bytes()).hexdigest(), encoding="ascii")
            meta, loaded = fit.load(src, obs)
            self.assertEqual((meta["folo.arch"], set(loaded)), (arch, set(tensors)))

    def test_fit_solve_weight_only_and_smem_fallback(self):
        self.assertTrue(fit.MAX_SMEM_K >= 11520 and 4 * (fit.MAX_SMEM_K + 1) <= 49152)
        rng = np.random.default_rng(123)
        for idx, (shape, bits) in enumerate((((64, 64), 4), ((64, 128), 5), ((64, 64, 1, 1), 6), ((32, 16, 3, 3), 8))):
            w = rng.normal(0.0, 0.25, shape).astype("<f2")
            q, db, e0, e1, desc = fit.solve(w, bits, hpath=None)
            self.assertEqual((q.shape, db.shape, e0, e1), (shape, (shape[0],), 0, 0))
            self.assertTrue(np.isfinite(q).all() and np.all(db == 0.0))
            self.assertLess(float(np.sqrt(np.mean((w.astype("f") - q.astype("f")) ** 2))), 0.05)
            out_path = self.root / f"solve_{idx}.folo"
            packing.export(_frontier_meta(arch="folo2-n"), {"layer.weight": q.copy(), "layer.bias": np.zeros((shape[0],), dtype="<f2")}, {"layer.weight": desc}, out_path)
            np.testing.assert_array_equal(packing.unpack(out_path.read_bytes())["layer.weight"].view("u2"), q.view("u2"))

        for bits in (4, 6, 8):
            q, _, _, _, desc = fit.solve(np.zeros((64, 64), dtype="<f2"), bits, hpath=None)
            self.assertTrue(np.all(q == 0.0) and np.all(np.diff(desc[1].astype("f")) >= 0.0), f"bits={bits}")

        oversized, stderr = rng.normal(0.0, 0.1, (2, fit.MAX_SMEM_K + 129)).astype("<f2"), io.StringIO()
        with contextlib.redirect_stderr(stderr):
            q, db, e0, e1, _ = fit.solve(oversized, 4, hpath=self.root / "unused.x")
        self.assertIn("falling back to weight-only", stderr.getvalue())
        self.assertTrue((e0, e1) == (0, 0) and np.isfinite(q).all() and np.all(db == 0.0))

    def test_export_unpack_and_initialize_frontier_round_trip(self):
        rng = np.random.default_rng(42)
        fused_meta = _frontier_meta(arch="folo2-s", fused=True, dtype="F16")
        raw_meta = _frontier_meta(arch="folo2-s", fused=False, dtype="F32", include_null_defaults=True)
        self.assertEqual(initialize.model_config(fused_meta), initialize.model_config(raw_meta))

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
            if (bits := packing.nbits(k, arr, nano=False)) < 16:
                q, _, _, _, desc = fit.solve(arr, bits, hpath=None)
                fused_weights[k], qstate[k] = q, desc
        self.assertEqual(set(qstate), {"backbone.stage5.rep0.conv.weight", "backbone.area_attn.qkv.conv.weight", "backbone.aifi0.qkv.weight"})

        packed_path = self.root / "frontier-lut1.folo"
        packing.export(fused_meta, fused_weights, qstate, packed_path)
        decoded = packing.unpack(packed_path.read_bytes())
        self.assertEqual(decoded.keys(), fused_weights.keys())
        for k, arr in fused_weights.items():
            np.testing.assert_array_equal(decoded[k].view("u2"), arr.view("u2"))

        raw_weights = {
            **{f"backbone.stage5.rep0.{k}": np.zeros((64, 64, *s), dtype="<f4") for k, s in (("w3x3", (3, 3)), ("w1x3", (1, 3)), ("w3x1", (3, 1)), ("w1x1", (1, 1)))},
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
        for prefix, c in (("backbone.stage5.rep0.", 64), ("backbone.hyper.pe.", 256), ("backbone.area_attn.qkv.", 192), ("backbone.area_attn.pe.", 256)):
            raw_weights.update({prefix + "bn.weight": np.ones((c,), "<f4"), prefix + "bn.bias": np.zeros((c,), "<f4"),
                                prefix + "bn.running_mean": np.zeros((c,), "<f4"), prefix + "bn.running_var": np.ones((c,), "<f4")})

        source_path, init_path = self.root / "frontier-source-f32.folo", self.root / "frontier-lut1-init.folo"
        packing.write_safetensors(source_path, raw_meta, raw_weights)
        initialize.initialize(SimpleNamespace(packed=packed_path, source=source_path, dest=init_path))
        init_md, init_t = initialize.read(init_path)
        self.assertEqual(init_md["folo.packing"], "lut1-init")
        self.assertNotIn("folo.fused", init_md)
        for k in ("backbone.stage5.rep0.w3x3", "backbone.area_attn.qkv.conv.weight", "backbone.aifi0.qkv.weight"):
            self.assertEqual(init_t[k].dtype, np.uint8)
        for strip in ("w1x1", "w1x3", "w3x1"):
            self.assertEqual(init_t[f"backbone.stage5.rep0.{strip}"].shape, (0,))
        for k in ("backbone.hyper.pe.conv.weight", "backbone.area_attn.pe.conv.weight", "head.fdr.cls_proj.weight"):
            self.assertEqual(init_t[k].dtype, np.float16)

    def test_write_safetensors_streams_noncontiguous_empty_and_exclusive(self):
        meta = {"folo.format": "1"}
        noncontig = np.arange(12, dtype="<f4").reshape(3, 4).T
        self.assertFalse(noncontig.flags["C_CONTIGUOUS"])
        tensors = {"b": noncontig, "a": np.empty(0, dtype="u1"), "c": np.array([1.0, -2.5], dtype="<f2")}
        out = self.root / "streamed.safetensors"
        packing.write_safetensors(out, meta, tensors, exclusive=True)
        expected = packing.build_safetensors(meta, [
            (k, packing.DTYPE_TO_TAG[tensors[k].dtype], list(tensors[k].shape), np.ascontiguousarray(tensors[k]).tobytes())
            for k in sorted(tensors)
        ])
        self.assertEqual(out.read_bytes(), expected)
        with self.assertRaises(FileExistsError):
            packing.write_safetensors(out, meta, tensors, exclusive=True)


if __name__ == "__main__":
    unittest.main()
