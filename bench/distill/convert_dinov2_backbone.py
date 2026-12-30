"""Convert Apache-2.0 pretrained DINOv2 / ViT weights into a FOLO `.folo` weights file for `folo train --weights`."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VIT_DEFAULT_MEAN = (0.5, 0.5, 0.5)
VIT_DEFAULT_STD = (0.5, 0.5, 0.5)

SCALE_ROWS_V2_SPEC3: dict[str, tuple[float, float, int]] = {
    "n": (1.0, 0.25, 768),
    "s": (1.0, 0.50, 768),
    "m": (1.0, 0.75, 768),
    "l": (1.0, 1.00, 512),
    "x": (1.0, 1.25, 640),
}

VIT_SPECS: dict[str, dict[str, Any]] = {
    "dinov2_s": {
        "dim": 384,
        "depth": 12,
        "heads": 6,
        "mlp_ratio": 4,
        "patch_size": 16,
        "base_grid": 40,
        "num_register_tokens": 0,
        "requires_layer_scale": True,
        "norm_mean": IMAGENET_MEAN,
        "norm_std": IMAGENET_STD,
        "default_scale": "l",
        "default_hf": "facebook/dinov2-small",
        "default_timm": "vit_small_patch14_dinov2.lvd142m",
        "license": "Apache-2.0",
    },
    "dinov2_s_reg4": {
        "dim": 384,
        "depth": 12,
        "heads": 6,
        "mlp_ratio": 4,
        "patch_size": 16,
        "base_grid": 40,
        "num_register_tokens": 4,
        "requires_layer_scale": True,
        "norm_mean": IMAGENET_MEAN,
        "norm_std": IMAGENET_STD,
        "default_scale": "l",
        "default_hf": "facebook/dinov2-with-registers-small",
        "default_timm": "vit_small_patch14_reg4_dinov2.lvd142m",
        "license": "Apache-2.0",
    },
    "dinov2_b": {
        "dim": 768,
        "depth": 12,
        "heads": 12,
        "mlp_ratio": 4,
        "patch_size": 16,
        "base_grid": 40,
        "num_register_tokens": 0,
        "requires_layer_scale": True,
        "norm_mean": IMAGENET_MEAN,
        "norm_std": IMAGENET_STD,
        "default_scale": "l",
        "default_hf": "facebook/dinov2-base",
        "default_timm": "vit_base_patch14_dinov2.lvd142m",
        "license": "Apache-2.0",
    },
    "dinov2_b_reg4": {
        "dim": 768,
        "depth": 12,
        "heads": 12,
        "mlp_ratio": 4,
        "patch_size": 16,
        "base_grid": 40,
        "num_register_tokens": 4,
        "requires_layer_scale": True,
        "norm_mean": IMAGENET_MEAN,
        "norm_std": IMAGENET_STD,
        "default_scale": "l",
        "default_hf": "facebook/dinov2-with-registers-base",
        "default_timm": "vit_base_patch14_reg4_dinov2.lvd142m",
        "license": "Apache-2.0",
    },
    "dinov2_l_reg4": {
        "dim": 1024,
        "depth": 24,
        "heads": 16,
        "mlp_ratio": 4,
        "patch_size": 16,
        "base_grid": 40,
        "num_register_tokens": 4,
        "requires_layer_scale": True,
        "norm_mean": IMAGENET_MEAN,
        "norm_std": IMAGENET_STD,
        "default_scale": "x",
        "default_hf": "facebook/dinov2-with-registers-large",
        "default_timm": "vit_large_patch14_reg4_dinov2.lvd142m",
        "license": "Apache-2.0",
    },
    "vit_t": {
        "dim": 192,
        "depth": 12,
        "heads": 3,
        "mlp_ratio": 4,
        "patch_size": 16,
        "base_grid": 40,
        "num_register_tokens": 0,
        "requires_layer_scale": False,
        "norm_mean": VIT_DEFAULT_MEAN,
        "norm_std": VIT_DEFAULT_STD,
        "default_scale": "s",
        "default_hf": "WinKawaks/vit-tiny-patch16-224",
        "default_timm": "vit_tiny_patch16_224",
        "license": "Apache-2.0",
    },
}

_SAFETENSORS_DTYPE = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "F64": np.dtype("<f8"),
    "BF16": None,
}


def _to_f32_array(x: Any) -> np.ndarray:
    """Convert a NumPy array or torch.Tensor into a contiguous little-endian float32 ndarray."""
    if not isinstance(x, np.ndarray) and hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    arr = np.asarray(x, dtype="<f4")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input tensor contains NaN or Inf values")
    return np.ascontiguousarray(arr, dtype="<f4")


def _cubic_keys_weight(t: np.ndarray, a: float = -0.5) -> np.ndarray:
    at = np.abs(t)
    out = np.zeros_like(at, dtype=np.float64)
    m1 = at <= 1.0
    m2 = (at > 1.0) & (at < 2.0)
    out[m1] = (a + 2.0) * at[m1] ** 3 - (a + 3.0) * at[m1] ** 2 + 1.0
    out[m2] = a * at[m2] ** 3 - 5.0 * a * at[m2] ** 2 + 8.0 * a * at[m2] - 4.0 * a
    return out


def bicubic_matrix_1d(src_len: int, dst_len: int) -> np.ndarray:
    """1-D bicubic (`align_corners=False`, Keys `a=-0.5`) resampling matrix `[dst_len, src_len]`."""
    if src_len < 1 or dst_len < 1:
        raise ValueError(f"Invalid lengths ({src_len}, {dst_len})")
    if src_len == dst_len:
        return np.eye(src_len, dtype=np.float64)
    mat = np.zeros((dst_len, src_len), dtype=np.float64)
    scale = src_len / float(dst_len)
    for y in range(dst_len):
        pos = (y + 0.5) * scale - 0.5
        center = math.floor(pos)
        ks = np.array([center - 1, center, center + 1, center + 2], dtype=np.int64)
        ws = _cubic_keys_weight(pos - ks)
        ws /= ws.sum()
        for k, w in zip(ks, ws):
            idx = int(min(max(k, 0), src_len - 1))
            mat[y, idx] += float(w)
    return mat


def resample_patch_embed(weight: np.ndarray, target_size: int | tuple[int, int]) -> np.ndarray:
    """Resample `[Cout, Cin, kh, kw]` patch-embed kernel via FlexiViT bicubic pseudo-inverse (`PI-resize`).

    When upsampling (e.g. DINOv2 `14×14 -> 16×16`), uses the exact Moore-Penrose pseudo-inverse
    `P = pinv(B_up)` of the separable bicubic upsampler `B_up` so `<W_new, B_up X B_up^T> == <W_old, X>`
    for every `14×14` patch `X`.
    """
    w = _to_f32_array(weight)
    if w.ndim != 4:
        raise ValueError(f"patch_embed weight must be 4-D [Cout, Cin, kh, kw], got {w.shape}")
    th, tw = (target_size, target_size) if isinstance(target_size, int) else target_size
    if th < 1 or tw < 1:
        raise ValueError(f"Target patch size must be positive, got {(th, tw)}")
    _, _, kh, kw = w.shape
    if (kh, kw) == (th, tw):
        return w

    def _op(src: int, dst: int) -> np.ndarray:
        if dst == src:
            return np.eye(src, dtype=np.float64)
        if dst > src:
            # Upsample patches src -> dst via B_up [dst, src]; dual kernel operator is pinv(B_up)^T [dst, src].
            return np.linalg.pinv(bicubic_matrix_1d(src, dst)).T
        # Downsample patches dst -> src via B_up [src, dst]; exact adjoint is B_up^T [dst, src].
        return bicubic_matrix_1d(dst, src).T

    mh, mw = _op(kh, th), _op(kw, tw)
    out = np.einsum("ai,ocij,bj->ocab", mh, w.astype(np.float64), mw)
    return np.ascontiguousarray(out, dtype="<f4")


def bilinear_matrix_1d(src_len: int, dst_len: int) -> np.ndarray:
    """1-D bilinear (`align_corners=False`) interpolation matrix `[dst_len, src_len]` matching FOLO Rust."""
    if src_len < 1 or dst_len < 1:
        raise ValueError(f"Invalid lengths ({src_len}, {dst_len})")
    if src_len == dst_len:
        return np.eye(src_len, dtype=np.float64)
    mat = np.zeros((dst_len, src_len), dtype=np.float64)
    scale = src_len / float(dst_len)
    max_src = float(src_len - 1)
    for y in range(dst_len):
        pos = min(max((y + 0.5) * scale - 0.5, 0.0), max_src)
        i0 = int(math.floor(pos))
        i1 = min(i0 + 1, src_len - 1)
        w1 = pos - i0
        mat[y, i0] += 1.0 - w1
        mat[y, i1] += w1
    return mat


def resample_pos_embed(pos_embed: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Strip optional leading CLS token from `[1, N, D]` `pos_embed` and bilinearly resize to `[1, target_h*target_w, D]`."""
    pe = _to_f32_array(pos_embed)
    if pe.ndim == 2:
        pe = pe[None, :, :]
    if pe.ndim != 3 or pe.shape[0] != 1:
        raise ValueError(f"pos_embed must have shape [1, N, D] or [N, D], got {pe.shape}")
    _, n, dim = pe.shape
    g_exact = math.isqrt(n)
    g_minus1 = math.isqrt(n - 1) if n > 1 else 0
    if g_exact * g_exact == n:
        spatial = pe[0]
        src_g = g_exact
    elif g_minus1 * g_minus1 == n - 1:
        spatial = pe[0, 1:, :]
        src_g = g_minus1
    else:
        raise ValueError(
            f"pos_embed token count {n} is neither a square grid G*G nor 1 + G*G (CLS + patch grid)"
        )
    if (src_g, src_g) == (target_h, target_w):
        return np.ascontiguousarray(spatial.reshape(1, target_h * target_w, dim), dtype="<f4")
    mh = bilinear_matrix_1d(src_g, target_h)
    mw = bilinear_matrix_1d(src_g, target_w)
    grid = spatial.reshape(src_g, src_g, dim).astype(np.float64)
    resized = np.einsum("yh,xw,hwd->yxd", mh, mw, grid)
    return np.ascontiguousarray(resized.reshape(1, target_h * target_w, dim), dtype="<f4")


def fold_imagenet_norm(
    weight: np.ndarray,
    bias: np.ndarray,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold `(x - mean) / std` directly into `patch_embed` `(weight, bias)` for `[0, 1]` RGB FOLO inputs."""
    w = _to_f32_array(weight).astype(np.float64)
    b = _to_f32_array(bias).astype(np.float64)
    if w.ndim != 4 or w.shape[1] != len(mean) or len(mean) != len(std):
        raise ValueError(f"Expected weight [Cout, {len(mean)}, kh, kw], got {w.shape}")
    if b.shape != (w.shape[0],):
        raise ValueError(f"Expected bias [{w.shape[0]}], got {b.shape}")
    mean_arr = np.asarray(mean, dtype=np.float64).reshape(1, -1, 1, 1)
    std_arr = np.asarray(std, dtype=np.float64).reshape(1, -1, 1, 1)
    if np.any(std_arr <= 0.0):
        raise ValueError(f"std must be strictly positive, got {std}")
    w_folded = w / std_arr
    b_folded = b - np.sum(w * (mean_arr / std_arr), axis=(1, 2, 3))
    return np.ascontiguousarray(w_folded, dtype="<f4"), np.ascontiguousarray(b_folded, dtype="<f4")


_BACKBONE_MARKERS = (
    "embeddings.patch_embeddings.",
    "encoder.layer.",
    "patch_embed.",
    "blocks.",
)
_WRAPPER_PREFIXES = ("dinov2.", "vit.", "backbone.", "model.", "encoder_model.")


def _has_direct_backbone(keys: Iterable[str]) -> bool:
    return any(k.startswith(_BACKBONE_MARKERS) for k in keys)


def _strip_prefix(state: Mapping[str, Any]) -> dict[str, Any]:
    """Strip wrapper prefixes (e.g. `vit.`, `dinov2.`, `model.`) around backbone keys, dropping classifier heads."""
    out = dict(state)
    while out and not _has_direct_backbone(out.keys()):
        best: dict[str, Any] | None = None
        for prefix in _WRAPPER_PREFIXES:
            sub = {k[len(prefix) :]: v for k, v in out.items() if k.startswith(prefix)}
            if sub and _has_direct_backbone(sub.keys()):
                best = sub
                break
        if best is None:
            for prefix in _WRAPPER_PREFIXES:
                sub = {k[len(prefix) :]: v for k, v in out.items() if k.startswith(prefix)}
                if sub and any(k.startswith(_WRAPPER_PREFIXES) for k in sub.keys()):
                    best = sub
                    break
        if best is None:
            break
        out = best
    return out


def _parse_rgb_triple(val: Any, *, positive: bool = False) -> tuple[float, float, float] | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        vals = (float(val), float(val), float(val))
    elif isinstance(val, (list, tuple)) and len(val) == 3:
        if any(isinstance(v, bool) for v in val):
            return None
        try:
            vals = (float(val[0]), float(val[1]), float(val[2]))
        except (TypeError, ValueError):
            return None
    else:
        return None
    if not all(math.isfinite(x) for x in vals):
        return None
    if positive and any(x <= 0.0 for x in vals):
        return None
    return vals


def _parse_cli_triple(raw: str, *, name: str, positive: bool = False) -> tuple[float, float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--{name} expects 3 comma-separated floats (R,G,B), got `{raw}`")
    parsed = _parse_rgb_triple(parts, positive=positive)
    if parsed is None:
        kind = "strictly positive finite" if positive else "finite"
        raise ValueError(f"--{name} expects 3 {kind} floats, got `{raw}`")
    return parsed


def read_hf_preprocessor_norm(
    path: Path,
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    """Read `(image_mean, image_std)` from a HuggingFace `preprocessor_config.json` when present."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(data, dict):
        return None, None
    if data.get("do_normalize") is False:
        return (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    mean = _parse_rgb_triple(data.get("image_mean"), positive=False)
    std = _parse_rgb_triple(data.get("image_std"), positive=True)
    return mean, std


def _detect_format(keys: set[str]) -> str:
    if any(k.startswith("embeddings.patch_embeddings.") or k.startswith("encoder.layer.") for k in keys):
        return "hf"
    if any(k.startswith("patch_embed.") or k.startswith("blocks.") for k in keys):
        return "timm"
    raise ValueError(
        "Unrecognized ViT state_dict key layout (expected HuggingFace `embeddings.*`/`encoder.layer.*` "
        "or timm/DINOv2 `patch_embed.*`/`blocks.*`)"
    )


def convert_state_dict(
    state: Mapping[str, Any],
    *,
    vit_backbone: str = "dinov2_s",
    dim: int | None = None,
    depth: int | None = None,
    mlp_ratio: int | None = None,
    patch_size: int | None = None,
    base_grid: int | None = None,
    num_register_tokens: int | None = None,
    requires_layer_scale: bool | None = None,
    fold_norm: bool = True,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
) -> dict[str, np.ndarray]:
    """Map a HuggingFace (`Dinov2Model`/`ViTModel`/`ViTForImageClassification`) or timm ViT state_dict into FOLO."""
    if vit_backbone not in VIT_SPECS:
        raise ValueError(f"Unknown vit_backbone `{vit_backbone}` (expected {sorted(VIT_SPECS)})")
    spec = VIT_SPECS[vit_backbone]
    d = spec["dim"] if dim is None else int(dim)
    n_blocks = spec["depth"] if depth is None else int(depth)
    ratio = spec["mlp_ratio"] if mlp_ratio is None else int(mlp_ratio)
    ps = spec["patch_size"] if patch_size is None else int(patch_size)
    grid = spec["base_grid"] if base_grid is None else int(base_grid)
    n_reg = spec["num_register_tokens"] if num_register_tokens is None else int(num_register_tokens)
    require_ls = bool(spec["requires_layer_scale"]) if requires_layer_scale is None else bool(requires_layer_scale)
    eff_mean = tuple(spec["norm_mean"]) if mean is None else mean
    eff_std = tuple(spec["norm_std"]) if std is None else std
    hidden = d * ratio

    src = _strip_prefix(state)
    fmt = _detect_format(set(src.keys()))

    def req(key: str) -> np.ndarray:
        if key not in src:
            raise KeyError(f"Missing expected {fmt} tensor `{key}`")
        return _to_f32_array(src[key])

    def req_any(*keys: str) -> np.ndarray:
        for key in keys:
            if key in src:
                return _to_f32_array(src[key])
        joined = "` or `".join(keys)
        raise KeyError(f"Missing expected {fmt} tensor `{joined}`")

    def opt_ls(*keys: str) -> np.ndarray:
        if require_ls:
            return req_any(*keys)
        for key in keys:
            if key in src:
                return _to_f32_array(src[key])
        return np.ones((d,), "<f4")

    out: dict[str, np.ndarray] = {}
    if fmt == "hf":
        pw = req("embeddings.patch_embeddings.projection.weight")
        pb = req("embeddings.patch_embeddings.projection.bias")
        pe = req("embeddings.position_embeddings")
        reg_key = "embeddings.register_tokens" if "embeddings.register_tokens" in src else None
    else:
        pw = req("patch_embed.proj.weight")
        pb = req("patch_embed.proj.bias")
        pe = req("pos_embed")
        reg_key = "reg_token" if "reg_token" in src else ("register_tokens" if "register_tokens" in src else None)

    pw = resample_patch_embed(pw, ps)
    if fold_norm:
        pw, pb = fold_imagenet_norm(pw, pb, mean=eff_mean, std=eff_std)
    out["backbone.patch_embed.weight"] = pw
    out["backbone.patch_embed.bias"] = pb
    out["backbone.pos_embed"] = resample_pos_embed(pe, grid, grid)

    if n_reg > 0:
        if reg_key is None:
            raise KeyError(
                f"vit_backbone `{vit_backbone}` requires {n_reg} register tokens, but source checkpoint has none"
            )
        reg = req(reg_key)
        if reg.ndim == 4 and reg.shape[:2] == (1, 1):
            reg = reg.reshape(1, reg.shape[2], reg.shape[3])
        if reg.ndim == 2:
            reg = reg[None, :, :]
        if reg.shape != (1, n_reg, d):
            raise ValueError(f"register_tokens shape {reg.shape} != expected {(1, n_reg, d)}")
        out["backbone.register_tokens"] = np.ascontiguousarray(reg, dtype="<f4")

    for i in range(n_blocks):
        dst = f"backbone.block{i}"
        if fmt == "hf":
            p = f"encoder.layer.{i}"
            out[f"{dst}.norm1.weight"] = req_any(f"{p}.norm1.weight", f"{p}.layernorm_before.weight")
            out[f"{dst}.norm1.bias"] = req_any(f"{p}.norm1.bias", f"{p}.layernorm_before.bias")
            q_w = req(f"{p}.attention.attention.query.weight")
            k_w = req(f"{p}.attention.attention.key.weight")
            v_w = req(f"{p}.attention.attention.value.weight")
            q_b = req(f"{p}.attention.attention.query.bias")
            k_b = req(f"{p}.attention.attention.key.bias")
            v_b = req(f"{p}.attention.attention.value.bias")
            out[f"{dst}.qkv.weight"] = np.ascontiguousarray(np.concatenate([q_w, k_w, v_w], axis=0), dtype="<f4")
            out[f"{dst}.qkv.bias"] = np.ascontiguousarray(np.concatenate([q_b, k_b, v_b], axis=0), dtype="<f4")
            out[f"{dst}.proj.weight"] = req(f"{p}.attention.output.dense.weight")
            out[f"{dst}.proj.bias"] = req(f"{p}.attention.output.dense.bias")
            out[f"{dst}.ls1"] = opt_ls(f"{p}.layer_scale1.lambda1")
            out[f"{dst}.norm2.weight"] = req_any(f"{p}.norm2.weight", f"{p}.layernorm_after.weight")
            out[f"{dst}.norm2.bias"] = req_any(f"{p}.norm2.bias", f"{p}.layernorm_after.bias")
            out[f"{dst}.fc1.weight"] = req_any(f"{p}.mlp.fc1.weight", f"{p}.intermediate.dense.weight")
            out[f"{dst}.fc1.bias"] = req_any(f"{p}.mlp.fc1.bias", f"{p}.intermediate.dense.bias")
            out[f"{dst}.fc2.weight"] = req_any(f"{p}.mlp.fc2.weight", f"{p}.output.dense.weight")
            out[f"{dst}.fc2.bias"] = req_any(f"{p}.mlp.fc2.bias", f"{p}.output.dense.bias")
            out[f"{dst}.ls2"] = opt_ls(f"{p}.layer_scale2.lambda1")
        else:
            p = f"blocks.{i}"
            out[f"{dst}.norm1.weight"] = req(f"{p}.norm1.weight")
            out[f"{dst}.norm1.bias"] = req(f"{p}.norm1.bias")
            out[f"{dst}.qkv.weight"] = req(f"{p}.attn.qkv.weight")
            out[f"{dst}.qkv.bias"] = req(f"{p}.attn.qkv.bias")
            out[f"{dst}.proj.weight"] = req(f"{p}.attn.proj.weight")
            out[f"{dst}.proj.bias"] = req(f"{p}.attn.proj.bias")
            out[f"{dst}.ls1"] = opt_ls(f"{p}.ls1.gamma", f"{p}.gamma_1")
            out[f"{dst}.norm2.weight"] = req(f"{p}.norm2.weight")
            out[f"{dst}.norm2.bias"] = req(f"{p}.norm2.bias")
            out[f"{dst}.fc1.weight"] = req(f"{p}.mlp.fc1.weight")
            out[f"{dst}.fc1.bias"] = req(f"{p}.mlp.fc1.bias")
            out[f"{dst}.fc2.weight"] = req(f"{p}.mlp.fc2.weight")
            out[f"{dst}.fc2.bias"] = req(f"{p}.mlp.fc2.bias")
            out[f"{dst}.ls2"] = opt_ls(f"{p}.ls2.gamma", f"{p}.gamma_2")

    if fmt == "hf":
        out["backbone.norm.weight"] = req_any("layernorm.weight", "norm.weight")
        out["backbone.norm.bias"] = req_any("layernorm.bias", "norm.bias")
    else:
        out["backbone.norm.weight"] = req("norm.weight")
        out["backbone.norm.bias"] = req("norm.bias")

    # Strict shape verification against VitStaBackbone contract.
    expected_shapes: dict[str, tuple[int, ...]] = {
        "backbone.patch_embed.weight": (d, 3, ps, ps),
        "backbone.patch_embed.bias": (d,),
        "backbone.pos_embed": (1, grid * grid, d),
        "backbone.norm.weight": (d,),
        "backbone.norm.bias": (d,),
    }
    if n_reg > 0:
        expected_shapes["backbone.register_tokens"] = (1, n_reg, d)
    for i in range(n_blocks):
        dst = f"backbone.block{i}"
        expected_shapes.update(
            {
                f"{dst}.norm1.weight": (d,),
                f"{dst}.norm1.bias": (d,),
                f"{dst}.qkv.weight": (3 * d, d),
                f"{dst}.qkv.bias": (3 * d,),
                f"{dst}.proj.weight": (d, d),
                f"{dst}.proj.bias": (d,),
                f"{dst}.ls1": (d,),
                f"{dst}.norm2.weight": (d,),
                f"{dst}.norm2.bias": (d,),
                f"{dst}.fc1.weight": (hidden, d),
                f"{dst}.fc1.bias": (hidden,),
                f"{dst}.fc2.weight": (d, hidden),
                f"{dst}.fc2.bias": (d,),
                f"{dst}.ls2": (d,),
            }
        )
    for name, want in expected_shapes.items():
        got = tuple(out[name].shape)
        if got != want:
            raise ValueError(f"Converted tensor `{name}` has shape {got}, expected {want}")
    return out


def build_folo_metadata(
    *,
    vit_backbone: str,
    scale: str | None = None,
    num_classes: int = 80,
    imgsz: int = 640,
    source_model: str = "",
    source_license: str = "Apache-2.0",
    fold_norm: bool = True,
    norm_mean: tuple[float, float, float] | None = None,
    norm_std: tuple[float, float, float] | None = None,
) -> dict[str, str]:
    """Build `.folo` `__metadata__` compatible with `folo-nn::io::ModelFile::open` and `folo train --weights`."""
    if vit_backbone not in VIT_SPECS:
        raise ValueError(f"Unknown vit_backbone `{vit_backbone}`")
    spec = VIT_SPECS[vit_backbone]
    sc = scale or spec["default_scale"]
    if sc not in SCALE_ROWS_V2_SPEC3:
        raise ValueError(f"Unknown folo2 scale `{sc}` (expected {sorted(SCALE_ROWS_V2_SPEC3)})")
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    if imgsz < 32 or imgsz % 32 != 0:
        raise ValueError(f"imgsz must be a positive multiple of 32, got {imgsz}")
    depth, width, max_ch = SCALE_ROWS_V2_SPEC3[sc]
    cfg = {
        "family": "folo2",
        "spec": 3,
        "scale": sc,
        "depth": depth,
        "width": width,
        "max_channels": max_ch,
        "num_classes": num_classes,
        "in_channels": 3,
        "strides": [8, 16, 32],
        "reg_max": 16,
        "head": "o2m",
        "bn_eps": 0.001,
        "bn_momentum": 0.03,
        "iou_head": False,
        "spd_stem": True,
        "plus": False,
        "fullpad": True,
        "mal_bias_prior": False,
        "vit_backbone": vit_backbone,
    }
    classes = [f"class{k}" for k in range(num_classes)]
    eff_mean = tuple(spec["norm_mean"]) if norm_mean is None else norm_mean
    eff_std = tuple(spec["norm_std"]) if norm_std is None else norm_std
    meta = {
        "folo.format": "1",
        "folo.kind": "weights",
        "folo.arch": f"folo2-{sc}",
        "folo.config": json.dumps(cfg, separators=(",", ":")),
        "folo.classes": json.dumps(classes, separators=(",", ":")),
        "folo.imgsz": str(imgsz),
        "folo.dtype": "F32",
        "folo.source_license": source_license,
        "folo.imagenet_norm_folded": "true" if fold_norm else "false",
    }
    if fold_norm:
        meta["folo.norm_mean"] = json.dumps(list(eff_mean), separators=(",", ":"))
        meta["folo.norm_std"] = json.dumps(list(eff_std), separators=(",", ":"))
    if source_model:
        meta["folo.source_model"] = source_model
    return meta


def read_safetensors_numpy(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    """Read a `.safetensors` file (F32/F16/BF16/F64) using only stdlib + NumPy."""
    buf = Path(path).read_bytes()
    header_len = struct.unpack_from("<Q", buf, 0)[0]
    start = 8 + header_len
    header = json.loads(buf[8:start].decode("utf-8"))
    meta = header.pop("__metadata__", {})
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        dtype_tag = info["dtype"]
        shape = tuple(info["shape"])
        a, b = info["data_offsets"]
        raw = buf[start + a : start + b]
        if dtype_tag == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            u32 = u16.astype(np.uint32) << 16
            tensors[name] = u32.view("<f4").reshape(shape).copy()
        elif dtype_tag in _SAFETENSORS_DTYPE:
            tensors[name] = np.frombuffer(raw, dtype=_SAFETENSORS_DTYPE[dtype_tag]).reshape(shape).astype("<f4")
        else:
            raise ValueError(f"Unsupported safetensors dtype `{dtype_tag}` for `{name}`")
    return meta, tensors


def write_folo_safetensors(
    path: Path,
    meta: Mapping[str, str],
    tensors: Mapping[str, np.ndarray],
    *,
    overwrite: bool = False,
) -> None:
    """Atomically write a `.folo` safetensors weights file (`F32`, pure stdlib + NumPy)."""
    out_path = Path(path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {out_path} (pass --overwrite to replace)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(tensors)
    header: dict[str, Any] = {"__metadata__": dict(meta)}
    offset = 0
    ordered: list[np.ndarray] = []
    for name in names:
        arr = np.ascontiguousarray(tensors[name], dtype="<f4")
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + arr.nbytes],
        }
        offset += arr.nbytes
        ordered.append(arr)
    js = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 8)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp_path.open("wb") as f:
            f.write(struct.pack("<Q", len(js)))
            f.write(js)
            for arr in ordered:
                if arr.nbytes:
                    f.write(memoryview(arr.ravel()).cast("B"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


_HF_STANDARD_CHECKPOINT_NAMES = frozenset({"model.safetensors", "pytorch_model.bin"})


def _load_source_state(
    args: argparse.Namespace,
) -> tuple[
    dict[str, Any],
    str,
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
]:
    spec = VIT_SPECS[args.vit_backbone]
    if args.checkpoint is not None:
        cp = Path(args.checkpoint)
        preproc_path = cp.parent / "preprocessor_config.json"
        det_mean, det_std = (
            read_hf_preprocessor_norm(preproc_path)
            if cp.name in _HF_STANDARD_CHECKPOINT_NAMES and preproc_path.is_file()
            else (None, None)
        )
        if cp.suffix.lower() in (".safetensors", ".folo"):
            _, state = read_safetensors_numpy(cp)
            return state, str(cp), det_mean, det_std
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Loading .pt/.pth/.bin checkpoints requires PyTorch (`pip install torch`).") from exc
        raw = torch.load(cp, map_location="cpu", weights_only=True)
        if isinstance(raw, dict):
            for key in ("model", "state_dict", "teacher", "student"):
                if key in raw and isinstance(raw[key], dict):
                    raw = raw[key]
                    break
        return dict(raw), str(cp), det_mean, det_std

    source = args.source
    model_id = args.model or (spec["default_timm"] if source == "timm" else spec["default_hf"])
    if source in ("auto", "hf"):
        try:
            from huggingface_hub import hf_hub_download

            sf_path = Path(hf_hub_download(repo_id=model_id, filename="model.safetensors"))
            _, state = read_safetensors_numpy(sf_path)
            det_mean, det_std = None, None
            try:
                pre_path = Path(hf_hub_download(repo_id=model_id, filename="preprocessor_config.json"))
                det_mean, det_std = read_hf_preprocessor_norm(pre_path)
            except Exception:
                pass
            return state, model_id, det_mean, det_std
        except Exception as hf_err:
            try:
                from transformers import AutoModel

                model = AutoModel.from_pretrained(model_id)
                det_mean, det_std = None, None
                try:
                    from transformers import AutoImageProcessor

                    proc = AutoImageProcessor.from_pretrained(model_id)
                    if getattr(proc, "do_normalize", True) is False:
                        det_mean, det_std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
                    else:
                        det_mean = _parse_rgb_triple(getattr(proc, "image_mean", None), positive=False)
                        det_std = _parse_rgb_triple(getattr(proc, "image_std", None), positive=True)
                except Exception:
                    pass
                return dict(model.state_dict()), model_id, det_mean, det_std
            except Exception as tr_err:
                if source == "hf":
                    raise RuntimeError(
                        f"Failed to load `{model_id}` via huggingface_hub ({hf_err}) or transformers ({tr_err})"
                    ) from tr_err

    if source in ("auto", "timm"):
        timm_id = args.model or spec["default_timm"]
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError(
                "Loading pretrained weights requires `huggingface_hub` / `transformers` or `timm` + `torch`."
            ) from exc
        model = timm.create_model(timm_id, pretrained=True, num_classes=0)
        data_cfg: dict[str, Any] = {}
        try:
            data_cfg = timm.data.resolve_model_data_config(model)
        except Exception:
            data_cfg = getattr(model, "default_cfg", {}) or {}
        det_mean = _parse_rgb_triple(data_cfg.get("mean"), positive=False)
        det_std = _parse_rgb_triple(data_cfg.get("std"), positive=True)
        return dict(model.state_dict()), timm_id, det_mean, det_std

    raise ValueError(f"Unsupported --source `{source}`")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--vit-backbone",
        choices=tuple(VIT_SPECS.keys()),
        default="dinov2_s",
        help="target FOLO v2 vit_backbone spec (default: dinov2_s)",
    )
    p.add_argument(
        "--scale",
        choices=tuple(SCALE_ROWS_V2_SPEC3.keys()),
        default=None,
        help="target folo2 scale recorded in metadata (default: l for dinov2_s*/b*, x for dinov2_l_reg4, s for vit_t)",
    )
    p.add_argument(
        "--source",
        choices=("auto", "hf", "timm"),
        default="auto",
        help="pretrained weight source: HuggingFace Hub (`hf`), `timm`, or `auto` (default: auto)",
    )
    p.add_argument(
        "--model",
        type=str,
        default=None,
        help="override HuggingFace repo id (e.g. facebook/dinov2-small) or timm model name",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="optional local .safetensors or .pth checkpoint instead of downloading",
    )
    p.add_argument("--output", type=Path, required=True, help="destination `.folo` weights path")
    p.add_argument("--num-classes", type=int, default=80, help="class count stored in metadata (default: 80)")
    p.add_argument("--imgsz", type=int, default=640, help="base image size stored in metadata (default: 640)")
    p.add_argument(
        "--norm-mean",
        type=str,
        default=None,
        help="override RGB normalization mean as R,G,B (default: checkpoint config or spec default)",
    )
    p.add_argument(
        "--norm-std",
        type=str,
        default=None,
        help="override RGB normalization std as R,G,B (default: checkpoint config or spec default)",
    )
    p.add_argument(
        "--no-fold-imagenet-norm",
        action="store_true",
        help="keep raw normalized patch_embed weights instead of folding (x - mean) / std for [0, 1] RGB",
    )
    p.add_argument("--overwrite", action="store_true", help="overwrite an existing --output file")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    spec = VIT_SPECS[args.vit_backbone]
    cli_mean = _parse_cli_triple(args.norm_mean, name="norm-mean") if args.norm_mean is not None else None
    cli_std = _parse_cli_triple(args.norm_std, name="norm-std", positive=True) if args.norm_std is not None else None
    raw_state, source_id, det_mean, det_std = _load_source_state(args)
    eff_mean = cli_mean if cli_mean is not None else (det_mean if det_mean is not None else tuple(spec["norm_mean"]))
    eff_std = cli_std if cli_std is not None else (det_std if det_std is not None else tuple(spec["norm_std"]))
    fold_norm = not args.no_fold_imagenet_norm
    tensors = convert_state_dict(
        raw_state,
        vit_backbone=args.vit_backbone,
        fold_norm=fold_norm,
        mean=eff_mean,
        std=eff_std,
    )
    meta = build_folo_metadata(
        vit_backbone=args.vit_backbone,
        scale=args.scale,
        num_classes=args.num_classes,
        imgsz=args.imgsz,
        source_model=source_id,
        source_license=spec["license"],
        fold_norm=fold_norm,
        norm_mean=eff_mean,
        norm_std=eff_std,
    )
    write_folo_safetensors(args.output, meta, tensors, overwrite=args.overwrite)
    total_params = sum(arr.size for arr in tensors.values())
    print(
        f"wrote {len(tensors)} tensors ({total_params:,} params, {args.vit_backbone}, "
        f"fold_norm={fold_norm}, mean={eff_mean}, std={eff_std}) from {source_id} to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
