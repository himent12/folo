"""Offline unit tests for `convert_dinov2_backbone.py` (no network download or PyTorch required)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import convert_dinov2_backbone as conv  # noqa: E402


def _make_synthetic_hf_state(
    *,
    dim: int = 16,
    depth: int = 2,
    mlp_ratio: int = 4,
    patch_size: int = 14,
    grid: int = 4,
    num_reg: int = 0,
    fast_fill: bool = False,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42 + num_reg)
    if fast_fill:
        f = lambda *shape: np.full(shape, 0.02, dtype="<f4")
    else:
        f = lambda *shape: rng.standard_normal(shape).astype("<f4") * np.float32(0.1)
    hidden = dim * mlp_ratio
    state: dict[str, np.ndarray] = {
        "embeddings.patch_embeddings.projection.weight": f(dim, 3, patch_size, patch_size),
        "embeddings.patch_embeddings.projection.bias": f(dim),
        "embeddings.position_embeddings": f(1, 1 + grid * grid, dim),
        "layernorm.weight": np.ones((dim,), "<f4"),
        "layernorm.bias": np.zeros((dim,), "<f4"),
    }
    if num_reg > 0:
        state["embeddings.register_tokens"] = f(1, num_reg, dim)
    for i in range(depth):
        p = f"encoder.layer.{i}"
        state.update(
            {
                f"{p}.norm1.weight": np.ones((dim,), "<f4"),
                f"{p}.norm1.bias": f(dim),
                f"{p}.attention.attention.query.weight": f(dim, dim),
                f"{p}.attention.attention.query.bias": f(dim),
                f"{p}.attention.attention.key.weight": f(dim, dim),
                f"{p}.attention.attention.key.bias": f(dim),
                f"{p}.attention.attention.value.weight": f(dim, dim),
                f"{p}.attention.attention.value.bias": f(dim),
                f"{p}.attention.output.dense.weight": f(dim, dim),
                f"{p}.attention.output.dense.bias": f(dim),
                f"{p}.layer_scale1.lambda1": np.full((dim,), 0.05, "<f4"),
                f"{p}.norm2.weight": np.ones((dim,), "<f4"),
                f"{p}.norm2.bias": f(dim),
                f"{p}.mlp.fc1.weight": f(hidden, dim),
                f"{p}.mlp.fc1.bias": f(hidden),
                f"{p}.mlp.fc2.weight": f(dim, hidden),
                f"{p}.mlp.fc2.bias": f(dim),
                f"{p}.layer_scale2.lambda1": np.full((dim,), 0.07, "<f4"),
            }
        )
    return state


def _make_synthetic_timm_state(
    *, dim: int = 16, depth: int = 2, mlp_ratio: int = 4, patch_size: int = 14, grid: int = 4, num_reg: int = 0
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(77 + num_reg)
    f = lambda *shape: rng.standard_normal(shape).astype("<f4") * np.float32(0.1)
    hidden = dim * mlp_ratio
    state: dict[str, np.ndarray] = {
        "patch_embed.proj.weight": f(dim, 3, patch_size, patch_size),
        "patch_embed.proj.bias": f(dim),
        "pos_embed": f(1, grid * grid, dim),  # timm DINOv2 `no_embed_class=True` layout (G*G without CLS)
        "norm.weight": np.ones((dim,), "<f4"),
        "norm.bias": np.zeros((dim,), "<f4"),
    }
    if num_reg > 0:
        state["reg_token"] = f(1, num_reg, dim)
    for i in range(depth):
        p = f"blocks.{i}"
        state.update(
            {
                f"{p}.norm1.weight": np.ones((dim,), "<f4"),
                f"{p}.norm1.bias": f(dim),
                f"{p}.attn.qkv.weight": f(3 * dim, dim),
                f"{p}.attn.qkv.bias": f(3 * dim),
                f"{p}.attn.proj.weight": f(dim, dim),
                f"{p}.attn.proj.bias": f(dim),
                f"{p}.ls1.gamma": np.full((dim,), 0.03, "<f4"),
                f"{p}.norm2.weight": np.ones((dim,), "<f4"),
                f"{p}.norm2.bias": f(dim),
                f"{p}.mlp.fc1.weight": f(hidden, dim),
                f"{p}.mlp.fc1.bias": f(hidden),
                f"{p}.mlp.fc2.weight": f(dim, hidden),
                f"{p}.mlp.fc2.bias": f(dim),
                f"{p}.ls2.gamma": np.full((dim,), 0.04, "<f4"),
            }
        )
    return state


class TestConvertDinov2Backbone(unittest.TestCase):
    def test_patch_embed_pi_resize_preserves_upsampled_patches_exactly(self) -> None:
        rng = np.random.default_rng(123)
        w14 = rng.standard_normal((8, 3, 14, 14)).astype("<f4")
        w16 = conv.resample_patch_embed(w14, 16)
        self.assertEqual(w16.shape, (8, 3, 16, 16))
        self.assertEqual(w16.dtype, np.dtype("<f4"))

        # Exact FlexiViT PI-resize invariant: for any 14x14 patch X14 upsampled via bicubic B_up to X16,
        # <w16, X16> == <w14, X14> to float32 precision!
        b_up = conv.bicubic_matrix_1d(14, 16)
        x14 = rng.standard_normal((3, 14, 14)).astype(np.float64)
        x16 = np.einsum("ai,cij,bj->cab", b_up, x14, b_up)
        y14 = np.einsum("ocij,cij->o", w14.astype(np.float64), x14)
        y16 = np.einsum("ocab,cab->o", w16.astype(np.float64), x16)
        np.testing.assert_allclose(y16, y14, atol=1e-5, rtol=1e-5)

        # Constant patch invariance: sum over spatial axes is conserved.
        np.testing.assert_allclose(w16.sum(axis=(2, 3)), w14.sum(axis=(2, 3)), atol=1e-4, rtol=1e-4)

        # Identity when size already matches.
        np.testing.assert_array_equal(conv.resample_patch_embed(w16, 16), w16)

    def test_fold_imagenet_norm_exact_equivalence(self) -> None:
        rng = np.random.default_rng(321)
        w = rng.standard_normal((6, 3, 16, 16)).astype("<f4") * np.float32(0.2)
        b = rng.standard_normal((6,)).astype("<f4") * np.float32(0.1)
        w_f, b_f = conv.fold_imagenet_norm(w, b)

        x01 = rng.uniform(0.0, 1.0, size=(3, 16, 16)).astype(np.float64)
        mean = np.asarray(conv.IMAGENET_MEAN).reshape(3, 1, 1)
        std = np.asarray(conv.IMAGENET_STD).reshape(3, 1, 1)
        x_norm = (x01 - mean) / std
        y_ref = np.einsum("ocij,cij->o", w.astype(np.float64), x_norm) + b.astype(np.float64)
        y_folded = np.einsum("ocij,cij->o", w_f.astype(np.float64), x01) + b_f.astype(np.float64)
        np.testing.assert_allclose(y_folded, y_ref, atol=1e-5, rtol=1e-5)

    def test_pos_embed_bilinear_interpolation_strips_cls_and_preserves_affine_planes(self) -> None:
        # Linear ramp f(y, x) = 2*y + 3*x + 1 should stay linear inside the interior under bilinear interp.
        g = 6
        ys = np.arange(g, dtype=np.float32)[:, None]
        xs = np.arange(g, dtype=np.float32)[None, :]
        plane = np.stack([ys + 0.0 * xs, 0.0 * ys + xs, 2.0 * ys - xs + 5.0], axis=-1).reshape(1, g * g, 3)
        cls_tok = np.full((1, 1, 3), 999.0, dtype=np.float32)
        with_cls = np.concatenate([cls_tok, plane], axis=1)

        out_same = conv.resample_pos_embed(with_cls, g, g)
        self.assertEqual(out_same.shape, (1, g * g, 3))
        np.testing.assert_allclose(out_same, plane, atol=1e-6)

        out_10 = conv.resample_pos_embed(with_cls, 10, 10)
        self.assertEqual(out_10.shape, (1, 100, 3))
        self.assertTrue(np.all(np.isfinite(out_10)))
        self.assertLess(float(np.max(np.abs(out_10))), 50.0, "CLS token 999.0 must be stripped before resize")
        # Also works without CLS prefix (timm no_embed_class=True).
        np.testing.assert_allclose(conv.resample_pos_embed(plane, 10, 10), out_10, atol=1e-6)

        with self.assertRaises(ValueError):
            conv.resample_pos_embed(np.zeros((1, 7, 3), dtype=np.float32), 4, 4)

    def test_hf_and_timm_key_mapping_and_folo_safetensors_roundtrip(self) -> None:
        for fmt, mk in [("hf", _make_synthetic_hf_state), ("timm", _make_synthetic_timm_state)]:
            for vit_name, n_reg in [("dinov2_s", 0), ("dinov2_s_reg4", 4)]:
                raw = mk(dim=16, depth=2, mlp_ratio=4, patch_size=14, grid=4, num_reg=n_reg)
                converted = conv.convert_state_dict(
                    raw,
                    vit_backbone=vit_name,
                    dim=16,
                    depth=2,
                    mlp_ratio=4,
                    patch_size=16,
                    base_grid=6,
                    num_register_tokens=n_reg,
                    fold_norm=True,
                )
                expected_count = 5 + int(n_reg > 0) + 2 * 14
                self.assertEqual(len(converted), expected_count, f"{fmt}/{vit_name}")
                self.assertEqual(converted["backbone.patch_embed.weight"].shape, (16, 3, 16, 16))
                self.assertEqual(converted["backbone.pos_embed"].shape, (1, 36, 16))
                self.assertEqual(converted["backbone.block0.qkv.weight"].shape, (48, 16))
                self.assertEqual(converted["backbone.block1.fc1.weight"].shape, (64, 16))
                self.assertEqual(converted["backbone.block1.fc2.weight"].shape, (16, 64))
                self.assertEqual(converted["backbone.block0.ls1"].shape, (16,))
                if n_reg > 0:
                    self.assertEqual(converted["backbone.register_tokens"].shape, (1, 4, 16))
                else:
                    self.assertNotIn("backbone.register_tokens", converted)
                if fmt == "hf":
                    # Verify Q/K/V concatenation order matches VitBlock narrow(0, c, 2*c).
                    np.testing.assert_array_equal(
                        converted["backbone.block0.qkv.weight"][:16],
                        raw["encoder.layer.0.attention.attention.query.weight"],
                    )
                    np.testing.assert_array_equal(
                        converted["backbone.block0.qkv.weight"][16:32],
                        raw["encoder.layer.0.attention.attention.key.weight"],
                    )
                    np.testing.assert_array_equal(
                        converted["backbone.block0.qkv.weight"][32:],
                        raw["encoder.layer.0.attention.attention.value.weight"],
                    )

        # End-to-end CLI round-trip from a local .safetensors checkpoint -> `.folo` weights file.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_path = tmp_dir / "synthetic_dinov2_s.safetensors"
            out_path = tmp_dir / "dinov2_s.folo"
            # Full-dim synthetic dinov2_s state (14x14 patches, 4x4 pos grid -> resampled to 16x16 & 40x40).
            full_raw = _make_synthetic_hf_state(
                dim=384, depth=12, mlp_ratio=4, patch_size=14, grid=4, num_reg=0, fast_fill=True
            )
            conv.write_folo_safetensors(src_path, {"source": "synthetic"}, full_raw)
            rc = conv.main(
                [
                    "--vit-backbone",
                    "dinov2_s",
                    "--checkpoint",
                    str(src_path),
                    "--output",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            meta, loaded = conv.read_safetensors_numpy(out_path)
            self.assertEqual(meta["folo.format"], "1")
            self.assertEqual(meta["folo.kind"], "weights")
            self.assertEqual(meta["folo.arch"], "folo2-l")
            self.assertEqual(meta["folo.dtype"], "F32")
            self.assertEqual(meta["folo.source_license"], "Apache-2.0")
            self.assertEqual(meta["folo.imagenet_norm_folded"], "true")
            cfg = json.loads(meta["folo.config"])
            self.assertEqual(cfg["family"], "folo2")
            self.assertEqual(cfg["spec"], 3)
            self.assertEqual(cfg["scale"], "l")
            self.assertEqual(cfg["vit_backbone"], "dinov2_s")
            self.assertEqual(len(loaded), 5 + 12 * 14)
            self.assertEqual(loaded["backbone.patch_embed.weight"].shape, (384, 3, 16, 16))
            self.assertEqual(loaded["backbone.pos_embed"].shape, (1, 1600, 384))


if __name__ == "__main__":
    unittest.main()
