"""Offline unit tests for `convert_dinov2_backbone.py` (no network download or PyTorch required)."""

from __future__ import annotations

import json, sys, unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in (_HERE, _HERE.parent) if str(p) not in sys.path]

from _test_support import TempDirCase  # noqa: E402
import convert_dinov2_backbone as conv  # noqa: E402


def _make_state(
    fmt: str, *, dim: int = 16, depth: int = 2, mlp_ratio: int = 4, patch_size: int = 14, grid: int = 4,
    num_reg: int = 0, fast_fill: bool = False, num_classes: int = 1000,
) -> dict[str, np.ndarray]:
    """Build a synthetic ViT state_dict for `hf`, `timm`, or `hf_cls` (`ViTForImageClassification`, e.g. `WinKawaks/vit-tiny-patch16-224`)."""
    seeds = {"hf": 42 + num_reg, "timm": 77 + num_reg, "hf_cls": 1337}
    rng = np.random.default_rng(seeds[fmt])
    f = (lambda *s: np.full(s, 0.02, dtype="<f4")) if fast_fill else (lambda *s: rng.standard_normal(s).astype("<f4") * np.float32(0.1))
    hidden, ones, zeros = dim * mlp_ratio, lambda: np.ones((dim,), "<f4"), lambda: np.zeros((dim,), "<f4")
    if fmt == "timm":
        state: dict[str, np.ndarray] = {
            "patch_embed.proj.weight": f(dim, 3, patch_size, patch_size), "patch_embed.proj.bias": f(dim),
            "pos_embed": f(1, grid * grid, dim), "norm.weight": ones(), "norm.bias": zeros(),
            **({"reg_token": f(1, num_reg, dim)} if num_reg > 0 else {}),
        }
        for i in range(depth):
            p = f"blocks.{i}"
            state.update({
                f"{p}.norm1.weight": ones(), f"{p}.norm1.bias": f(dim),
                f"{p}.attn.qkv.weight": f(3 * dim, dim), f"{p}.attn.qkv.bias": f(3 * dim),
                f"{p}.attn.proj.weight": f(dim, dim), f"{p}.attn.proj.bias": f(dim),
                f"{p}.ls1.gamma": np.full((dim,), 0.03, "<f4"), f"{p}.norm2.weight": ones(), f"{p}.norm2.bias": f(dim),
                f"{p}.mlp.fc1.weight": f(hidden, dim), f"{p}.mlp.fc1.bias": f(hidden),
                f"{p}.mlp.fc2.weight": f(dim, hidden), f"{p}.mlp.fc2.bias": f(dim),
                f"{p}.ls2.gamma": np.full((dim,), 0.04, "<f4"),
            })
        return state

    pre = "vit." if fmt == "hf_cls" else ""
    state = {
        **({"vit.embeddings.cls_token": f(1, 1, dim), "classifier.weight": f(num_classes, dim), "classifier.bias": f(num_classes)} if fmt == "hf_cls" else {}),
        f"{pre}embeddings.patch_embeddings.projection.weight": f(dim, 3, patch_size, patch_size),
        f"{pre}embeddings.patch_embeddings.projection.bias": f(dim),
        f"{pre}embeddings.position_embeddings": f(1, 1 + grid * grid, dim),
        f"{pre}layernorm.weight": ones(), f"{pre}layernorm.bias": zeros(),
        **({f"{pre}embeddings.register_tokens": f(1, num_reg, dim)} if num_reg > 0 else {}),
    }
    n1, n2, fc1, fc2 = ("layernorm_before", "layernorm_after", "intermediate.dense", "output.dense") if fmt == "hf_cls" else ("norm1", "norm2", "mlp.fc1", "mlp.fc2")
    for i in range(depth):
        p = f"{pre}encoder.layer.{i}"
        state.update({
            f"{p}.{n1}.weight": ones(), f"{p}.{n1}.bias": f(dim),
            f"{p}.attention.attention.query.weight": f(dim, dim), f"{p}.attention.attention.query.bias": f(dim),
            f"{p}.attention.attention.key.weight": f(dim, dim), f"{p}.attention.attention.key.bias": f(dim),
            f"{p}.attention.attention.value.weight": f(dim, dim), f"{p}.attention.attention.value.bias": f(dim),
            f"{p}.attention.output.dense.weight": f(dim, dim), f"{p}.attention.output.dense.bias": f(dim),
            f"{p}.{n2}.weight": ones(), f"{p}.{n2}.bias": f(dim),
            f"{p}.{fc1}.weight": f(hidden, dim), f"{p}.{fc1}.bias": f(hidden),
            f"{p}.{fc2}.weight": f(dim, hidden), f"{p}.{fc2}.bias": f(dim),
            **({f"{p}.layer_scale1.lambda1": np.full((dim,), 0.05, "<f4"), f"{p}.layer_scale2.lambda1": np.full((dim,), 0.07, "<f4")} if fmt == "hf" else {}),
        })
    return state


class TestConvertDinov2Backbone(TempDirCase):
    prefix = "folo-dinov2-"

    def test_patch_embed_pi_resize_preserves_upsampled_patches_exactly(self) -> None:
        rng = np.random.default_rng(123)
        w14 = rng.standard_normal((8, 3, 14, 14)).astype("<f4")
        w16 = conv.resample_patch_embed(w14, 16)
        self.assertEqual((w16.shape, w16.dtype), ((8, 3, 16, 16), np.dtype("<f4")))
        # Exact FlexiViT PI-resize invariant: <w16, B_up X14 B_up^T> == <w14, X14>.
        b_up, x14 = conv.bicubic_matrix_1d(14, 16), rng.standard_normal((3, 14, 14)).astype(np.float64)
        x16 = np.einsum("ai,cij,bj->cab", b_up, x14, b_up)
        np.testing.assert_allclose(np.einsum("ocab,cab->o", w16.astype(np.float64), x16), np.einsum("ocij,cij->o", w14.astype(np.float64), x14), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(w16.sum(axis=(2, 3)), w14.sum(axis=(2, 3)), atol=1e-4, rtol=1e-4)
        np.testing.assert_array_equal(conv.resample_patch_embed(w16, 16), w16)

    def test_fold_imagenet_norm_exact_equivalence(self) -> None:
        rng = np.random.default_rng(321)
        w = rng.standard_normal((6, 3, 16, 16)).astype("<f4") * np.float32(0.2)
        b = rng.standard_normal((6,)).astype("<f4") * np.float32(0.1)
        w_f, b_f = conv.fold_imagenet_norm(w, b)
        x01 = rng.uniform(0.0, 1.0, size=(3, 16, 16)).astype(np.float64)
        x_norm = (x01 - np.asarray(conv.IMAGENET_MEAN).reshape(3, 1, 1)) / np.asarray(conv.IMAGENET_STD).reshape(3, 1, 1)
        y_ref = np.einsum("ocij,cij->o", w.astype(np.float64), x_norm) + b.astype(np.float64)
        y_folded = np.einsum("ocij,cij->o", w_f.astype(np.float64), x01) + b_f.astype(np.float64)
        np.testing.assert_allclose(y_folded, y_ref, atol=1e-5, rtol=1e-5)

    def test_pos_embed_bilinear_interpolation_strips_cls_and_preserves_affine_planes(self) -> None:
        g = 6
        ys, xs = np.arange(g, dtype=np.float32)[:, None], np.arange(g, dtype=np.float32)[None, :]
        plane = np.stack([ys + 0.0 * xs, 0.0 * ys + xs, 2.0 * ys - xs + 5.0], axis=-1).reshape(1, g * g, 3)
        with_cls = np.concatenate([np.full((1, 1, 3), 999.0, dtype=np.float32), plane], axis=1)
        out_same = conv.resample_pos_embed(with_cls, g, g)
        self.assertEqual(out_same.shape, (1, g * g, 3))
        np.testing.assert_allclose(out_same, plane, atol=1e-6)
        out_10 = conv.resample_pos_embed(with_cls, 10, 10)
        self.assertTrue(out_10.shape == (1, 100, 3) and np.all(np.isfinite(out_10)) and float(np.max(np.abs(out_10))) < 50.0)
        np.testing.assert_allclose(conv.resample_pos_embed(plane, 10, 10), out_10, atol=1e-6)
        with self.assertRaises(ValueError):
            conv.resample_pos_embed(np.zeros((1, 7, 3), dtype=np.float32), 4, 4)

    def test_hf_and_timm_key_mapping_and_folo_safetensors_roundtrip(self) -> None:
        for fmt in ("hf", "timm"):
            for vit_name, n_reg in [("dinov2_s", 0), ("dinov2_s_reg4", 4)]:
                raw = _make_state(fmt, dim=16, depth=2, mlp_ratio=4, patch_size=14, grid=4, num_reg=n_reg)
                converted = conv.convert_state_dict(raw, vit_backbone=vit_name, dim=16, depth=2, mlp_ratio=4, patch_size=16, base_grid=6, num_register_tokens=n_reg, fold_norm=True)
                self.assertEqual(len(converted), 5 + int(n_reg > 0) + 2 * 14, f"{fmt}/{vit_name}")
                self.assertEqual(
                    (converted["backbone.patch_embed.weight"].shape, converted["backbone.pos_embed"].shape,
                     converted["backbone.block0.qkv.weight"].shape, converted["backbone.block1.fc1.weight"].shape,
                     converted["backbone.block1.fc2.weight"].shape, converted["backbone.block0.ls1"].shape),
                    ((16, 3, 16, 16), (1, 36, 16), (48, 16), (64, 16), (16, 64), (16,)),
                )
                if n_reg > 0: self.assertEqual(converted["backbone.register_tokens"].shape, (1, 4, 16))
                else: self.assertNotIn("backbone.register_tokens", converted)
                if fmt == "hf":
                    for sl, part in ((slice(None, 16), "query"), (slice(16, 32), "key"), (slice(32, None), "value")):
                        np.testing.assert_array_equal(converted["backbone.block0.qkv.weight"][sl], raw[f"encoder.layer.0.attention.attention.{part}.weight"])

        src_path, out_path = self.root / "synthetic_dinov2_s.safetensors", self.root / "dinov2_s.folo"
        conv.write_folo_safetensors(src_path, {"source": "synthetic"}, _make_state("hf", dim=384, depth=12, patch_size=14, grid=4, fast_fill=True))
        self.assertEqual(conv.main(["--vit-backbone", "dinov2_s", "--checkpoint", str(src_path), "--output", str(out_path)]), 0)
        self.assertTrue(out_path.is_file())
        meta, loaded = conv.read_safetensors_numpy(out_path)
        cfg = json.loads(meta["folo.config"])
        self.assertEqual(
            (meta["folo.format"], meta["folo.kind"], meta["folo.arch"], meta["folo.dtype"], meta["folo.source_license"], meta["folo.imagenet_norm_folded"],
             cfg["family"], cfg["spec"], cfg["scale"], cfg["vit_backbone"], len(loaded),
             loaded["backbone.patch_embed.weight"].shape, loaded["backbone.pos_embed"].shape,
             json.loads(meta["folo.norm_mean"]), json.loads(meta["folo.norm_std"])),
            ("1", "weights", "folo2-l", "F32", "Apache-2.0", "true", "folo2", 3, "l", "dinov2_s", 5 + 12 * 14,
             (384, 3, 16, 16), (1, 1600, 384), list(conv.IMAGENET_MEAN), list(conv.IMAGENET_STD)),
        )

    def test_hf_vit_classifier_layout_per_spec_norm_and_preprocessor_override(self) -> None:
        raw = _make_state("hf_cls", dim=16, depth=2, patch_size=16, grid=14)
        converted = conv.convert_state_dict(raw, vit_backbone="vit_t", dim=16, depth=2, mlp_ratio=4, patch_size=16, base_grid=8, fold_norm=True)
        self.assertEqual((len(converted), converted["backbone.pos_embed"].shape), (5 + 2 * 14, (1, 64, 16)))
        for dst, src_k in (
            ("backbone.block0.norm1.bias", "vit.encoder.layer.0.layernorm_before.bias"),
            ("backbone.block0.norm2.bias", "vit.encoder.layer.0.layernorm_after.bias"),
            ("backbone.block0.fc1.weight", "vit.encoder.layer.0.intermediate.dense.weight"),
            ("backbone.block0.fc2.weight", "vit.encoder.layer.0.output.dense.weight"),
        ):
            np.testing.assert_array_equal(converted[dst], raw[src_k])
        for k in ("backbone.block0.ls1", "backbone.block1.ls2"):
            np.testing.assert_array_equal(converted[k], np.ones((16,), "<f4"))

        w_exp, b_exp = conv.fold_imagenet_norm(raw["vit.embeddings.patch_embeddings.projection.weight"], raw["vit.embeddings.patch_embeddings.projection.bias"], mean=conv.VIT_DEFAULT_MEAN, std=conv.VIT_DEFAULT_STD)
        np.testing.assert_allclose(converted["backbone.patch_embed.weight"], w_exp, atol=1e-6)
        np.testing.assert_allclose(converted["backbone.patch_embed.bias"], b_exp, atol=1e-6)

        dino_raw = _make_state("hf", dim=16, depth=2, patch_size=16, grid=4)
        dino_conv = conv.convert_state_dict(dino_raw, vit_backbone="dinov2_s", dim=16, depth=2, patch_size=16, base_grid=4, fold_norm=True)
        dw_exp, db_exp = conv.fold_imagenet_norm(dino_raw["embeddings.patch_embeddings.projection.weight"], dino_raw["embeddings.patch_embeddings.projection.bias"], mean=conv.IMAGENET_MEAN, std=conv.IMAGENET_STD)
        np.testing.assert_allclose(dino_conv["backbone.patch_embed.weight"], dw_exp, atol=1e-6)
        np.testing.assert_allclose(dino_conv["backbone.patch_embed.bias"], db_exp, atol=1e-6)

        # CLI auto-reads sibling preprocessor_config.json only for standard HF checkpoint names.
        hf_dir = self.root / "hf_repo"; hf_dir.mkdir()
        src_path, out_pre, out_cli = hf_dir / "model.safetensors", self.root / "vit_t_pre.folo", self.root / "vit_t_cli.folo"
        conv.write_folo_safetensors(src_path, {"source": "synthetic"}, _make_state("hf_cls", dim=192, depth=12, patch_size=16, grid=14))
        (hf_dir / "preprocessor_config.json").write_text(json.dumps({"image_mean": [0.4, 0.5, 0.6], "image_std": [0.2, 0.25, 0.3]}), encoding="utf-8")
        self.assertEqual(conv.main(["--vit-backbone", "vit_t", "--checkpoint", str(src_path), "--output", str(out_pre)]), 0)
        meta_pre, _ = conv.read_safetensors_numpy(out_pre)
        self.assertEqual((meta_pre["folo.arch"], json.loads(meta_pre["folo.norm_mean"]), json.loads(meta_pre["folo.norm_std"])), ("folo2-s", [0.4, 0.5, 0.6], [0.2, 0.25, 0.3]))

        self.assertEqual(conv.main(["--vit-backbone", "vit_t", "--checkpoint", str(src_path), "--norm-mean", "0.5,0.5,0.5", "--norm-std", "0.5,0.5,0.5", "--output", str(out_cli)]), 0)
        meta_cli, _ = conv.read_safetensors_numpy(out_cli)
        self.assertEqual((json.loads(meta_cli["folo.norm_mean"]), json.loads(meta_cli["folo.norm_std"])), ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]))

        shared_dir = self.root / "shared"; shared_dir.mkdir()
        (shared_dir / "preprocessor_config.json").write_text(json.dumps({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}), encoding="utf-8")
        custom_dino, out_dino = shared_dir / "dinov2_s.safetensors", self.root / "dinov2_s_shared.folo"
        full_dino = _make_state("hf", dim=384, depth=12, patch_size=14, grid=4, fast_fill=True)
        conv.write_folo_safetensors(custom_dino, {"source": "synthetic"}, full_dino)
        self.assertEqual(conv.main(["--vit-backbone", "dinov2_s", "--checkpoint", str(custom_dino), "--output", str(out_dino)]), 0)
        meta_dino, loaded_dino = conv.read_safetensors_numpy(out_dino)
        self.assertEqual((json.loads(meta_dino["folo.norm_mean"]), json.loads(meta_dino["folo.norm_std"])), (list(conv.IMAGENET_MEAN), list(conv.IMAGENET_STD)))
        pw_exp, pb_exp = conv.fold_imagenet_norm(conv.resample_patch_embed(full_dino["embeddings.patch_embeddings.projection.weight"], 16), full_dino["embeddings.patch_embeddings.projection.bias"], mean=conv.IMAGENET_MEAN, std=conv.IMAGENET_STD)
        np.testing.assert_allclose(loaded_dino["backbone.patch_embed.weight"], pw_exp, atol=1e-6)
        np.testing.assert_allclose(loaded_dino["backbone.patch_embed.bias"], pb_exp, atol=1e-6)

    def test_dinov2_requires_layer_scale_while_vit_t_defaults_to_ones(self) -> None:
        for fmt, ls1_key, ls2_key in (
            ("hf", "encoder.layer.0.layer_scale1.lambda1", "encoder.layer.1.layer_scale2.lambda1"),
            ("timm", "blocks.0.ls1.gamma", "blocks.1.ls2.gamma"),
        ):
            for drop_key in (ls1_key, ls2_key):
                raw = _make_state(fmt, dim=16, depth=2, patch_size=14, grid=4)
                del raw[drop_key]
                with self.assertRaises(KeyError, msg=f"{fmt} missing {drop_key} must fail for dinov2_s"):
                    conv.convert_state_dict(raw, vit_backbone="dinov2_s", dim=16, depth=2, patch_size=16, base_grid=4)
                ok = conv.convert_state_dict(raw, vit_backbone="vit_t", dim=16, depth=2, patch_size=16, base_grid=4)
                np.testing.assert_array_equal(ok["backbone.block0.ls1" if drop_key == ls1_key else "backbone.block1.ls2"], np.ones((16,), "<f4"))

    def test_dinov2_base_and_large_specs_mapping_and_metadata(self) -> None:
        expected_specs = {
            "dinov2_b": (768, 12, 12, 0, "l", "facebook/dinov2-base", "vit_base_patch14_dinov2.lvd142m"),
            "dinov2_b_reg4": (768, 12, 12, 4, "l", "facebook/dinov2-with-registers-base", "vit_base_patch14_reg4_dinov2.lvd142m"),
            "dinov2_l_reg4": (1024, 24, 16, 4, "x", "facebook/dinov2-with-registers-large", "vit_large_patch14_reg4_dinov2.lvd142m"),
        }
        for name, (dim, depth, heads, n_reg, scale, hf_id, timm_id) in expected_specs.items():
            spec = conv.VIT_SPECS[name]
            self.assertEqual(
                (spec["dim"], spec["depth"], spec["heads"], spec["mlp_ratio"], spec["patch_size"], spec["base_grid"],
                 spec["num_register_tokens"], spec["requires_layer_scale"], spec["default_scale"], spec["default_hf"], spec["default_timm"], spec["license"]),
                (dim, depth, heads, 4, 16, 40, n_reg, True, scale, hf_id, timm_id, "Apache-2.0"),
            )
            meta = conv.build_folo_metadata(vit_backbone=name, source_model=hf_id, source_license=spec["license"])
            cfg = json.loads(meta["folo.config"])
            self.assertEqual(
                (meta["folo.arch"], meta["folo.source_license"], meta["folo.source_model"], meta["folo.imagenet_norm_folded"], cfg["vit_backbone"], cfg["scale"]),
                (f"folo2-{scale}", "Apache-2.0", hf_id, "true", name, scale),
            )
            for fmt in ("hf", "timm"):
                raw = _make_state(fmt, dim=16, depth=depth, patch_size=14, grid=4, num_reg=n_reg)
                converted = conv.convert_state_dict(raw, vit_backbone=name, dim=16, depth=depth, mlp_ratio=4, patch_size=16, base_grid=6, num_register_tokens=n_reg, fold_norm=True)
                self.assertEqual(len(converted), 5 + int(n_reg > 0) + depth * 14, f"{fmt}/{name}")
                self.assertEqual(
                    (converted["backbone.patch_embed.weight"].shape, converted["backbone.pos_embed"].shape,
                     converted[f"backbone.block{depth - 1}.qkv.weight"].shape, converted[f"backbone.block{depth - 1}.ls2"].shape),
                    ((16, 3, 16, 16), (1, 36, 16), (48, 16), (16,)),
                )
                if n_reg > 0: self.assertEqual(converted["backbone.register_tokens"].shape, (1, 4, 16))
                else: self.assertNotIn("backbone.register_tokens", converted)
            if n_reg > 0:
                with self.assertRaises(KeyError):
                    conv.convert_state_dict(_make_state("hf", dim=16, depth=depth, patch_size=14, grid=4, num_reg=0), vit_backbone=name, dim=16, depth=depth, base_grid=6)

        src_path, out_path = self.root / "dinov2_b_reg4_src.safetensors", self.root / "dinov2_b_reg4.folo"
        conv.write_folo_safetensors(src_path, {"source": "synthetic"}, _make_state("hf", dim=768, depth=12, patch_size=14, grid=4, num_reg=4, fast_fill=True))
        self.assertEqual(conv.main(["--vit-backbone", "dinov2_b_reg4", "--checkpoint", str(src_path), "--output", str(out_path)]), 0)
        meta_b, loaded_b = conv.read_safetensors_numpy(out_path)
        self.assertEqual(
            (meta_b["folo.arch"], meta_b["folo.source_license"], json.loads(meta_b["folo.config"])["vit_backbone"], len(loaded_b),
             loaded_b["backbone.patch_embed.weight"].shape, loaded_b["backbone.pos_embed"].shape,
             loaded_b["backbone.register_tokens"].shape, loaded_b["backbone.block11.fc1.weight"].shape),
            ("folo2-l", "Apache-2.0", "dinov2_b_reg4", 6 + 12 * 14, (768, 3, 16, 16), (1, 1600, 768), (1, 4, 768), (3072, 768)),
        )


if __name__ == "__main__":
    unittest.main()
