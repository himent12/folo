"""Convert Apache-2.0 pretrained DINOv2 / ViT weights into a FOLO `.folo` weights file for `folo train --weights`."""

from __future__ import annotations

import argparse, contextlib, json, math, os, struct, sys, uuid
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

_BENCH = str(Path(__file__).resolve().parents[1])
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)
from _common import cli  # noqa: E402

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
VIT_DEFAULT_MEAN, VIT_DEFAULT_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)

SCALE_ROWS_V2_SPEC3: dict[str, tuple[float, float, int]] = {
    "n": (1.0, 0.25, 768), "s": (1.0, 0.50, 768), "m": (1.0, 0.75, 768), "l": (1.0, 1.00, 512), "x": (1.0, 1.25, 640),
}


def _vit_spec(dim: int, heads: int, hf: str, timm: str, *, depth: int = 12, reg: int = 0, ls: bool = True,
              mean: tuple[float, float, float] = IMAGENET_MEAN, std: tuple[float, float, float] = IMAGENET_STD,
              scale: str = "l") -> dict[str, Any]:
    return {
        "dim": dim, "depth": depth, "heads": heads, "mlp_ratio": 4, "patch_size": 16, "base_grid": 40,
        "num_register_tokens": reg, "requires_layer_scale": ls, "norm_mean": mean, "norm_std": std,
        "default_scale": scale, "default_hf": hf, "default_timm": timm, "license": "Apache-2.0",
    }


VIT_SPECS: dict[str, dict[str, Any]] = {
    "dinov2_s": _vit_spec(384, 6, "facebook/dinov2-small", "vit_small_patch14_dinov2.lvd142m"),
    "dinov2_s_reg4": _vit_spec(384, 6, "facebook/dinov2-with-registers-small", "vit_small_patch14_reg4_dinov2.lvd142m", reg=4),
    "dinov2_b": _vit_spec(768, 12, "facebook/dinov2-base", "vit_base_patch14_dinov2.lvd142m"),
    "dinov2_b_reg4": _vit_spec(768, 12, "facebook/dinov2-with-registers-base", "vit_base_patch14_reg4_dinov2.lvd142m", reg=4),
    "dinov2_l_reg4": _vit_spec(1024, 16, "facebook/dinov2-with-registers-large", "vit_large_patch14_reg4_dinov2.lvd142m", depth=24, reg=4, scale="x"),
    "vit_t": _vit_spec(192, 3, "WinKawaks/vit-tiny-patch16-224", "vit_tiny_patch16_224", ls=False, mean=VIT_DEFAULT_MEAN, std=VIT_DEFAULT_STD, scale="s"),
}

_SAFETENSORS_DTYPE = {"F32": np.dtype("<f4"), "F16": np.dtype("<f2"), "F64": np.dtype("<f8"), "BF16": None}
_BACKBONE_MARKERS = ("embeddings.patch_embeddings.", "encoder.layer.", "patch_embed.", "blocks.")
_WRAPPER_PREFIXES = ("dinov2.", "vit.", "backbone.", "model.", "encoder_model.")
_HF_STANDARD_CHECKPOINT_NAMES = frozenset({"model.safetensors", "pytorch_model.bin"})

_HF_NORM1_KEYS = (
    ("norm1.weight", ("norm1.weight", "layernorm_before.weight")),
    ("norm1.bias", ("norm1.bias", "layernorm_before.bias")),
)
_HF_POST_KEYS = (
    ("norm2.weight", ("norm2.weight", "layernorm_after.weight")),
    ("norm2.bias", ("norm2.bias", "layernorm_after.bias")),
    ("fc1.weight", ("mlp.fc1.weight", "intermediate.dense.weight")),
    ("fc1.bias", ("mlp.fc1.bias", "intermediate.dense.bias")),
    ("fc2.weight", ("mlp.fc2.weight", "output.dense.weight")),
    ("fc2.bias", ("mlp.fc2.bias", "output.dense.bias")),
)
_TIMM_PRE_KEYS = (
    ("norm1.weight", "norm1.weight"), ("norm1.bias", "norm1.bias"),
    ("qkv.weight", "attn.qkv.weight"), ("qkv.bias", "attn.qkv.bias"),
    ("proj.weight", "attn.proj.weight"), ("proj.bias", "attn.proj.bias"),
)
_TIMM_POST_KEYS = (
    ("norm2.weight", "norm2.weight"), ("norm2.bias", "norm2.bias"),
    ("fc1.weight", "mlp.fc1.weight"), ("fc1.bias", "mlp.fc1.bias"),
    ("fc2.weight", "mlp.fc2.weight"), ("fc2.bias", "mlp.fc2.bias"),
)


def _to_f32_array(x: Any) -> np.ndarray:
    """Convert a NumPy array or torch.Tensor into a contiguous little-endian float32 ndarray."""
    if not isinstance(x, np.ndarray) and hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    arr = np.asarray(x, dtype="<f4")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input tensor contains NaN or Inf values")
    return np.ascontiguousarray(arr, dtype="<f4")


def _cubic_keys_weight(t: np.ndarray, a: float = -0.5) -> np.ndarray:
    at, out = np.abs(t), np.zeros_like(t, dtype=np.float64)
    m1, m2 = at <= 1.0, (at > 1.0) & (at < 2.0)
    out[m1] = (a + 2.0) * at[m1] ** 3 - (a + 3.0) * at[m1] ** 2 + 1.0
    out[m2] = a * at[m2] ** 3 - 5.0 * a * at[m2] ** 2 + 8.0 * a * at[m2] - 4.0 * a
    return out


def bicubic_matrix_1d(src_len: int, dst_len: int) -> np.ndarray:
    """1-D bicubic (`align_corners=False`, Keys `a=-0.5`) resampling matrix `[dst_len, src_len]`."""
    if src_len < 1 or dst_len < 1:
        raise ValueError(f"Invalid lengths ({src_len}, {dst_len})")
    if src_len == dst_len:
        return np.eye(src_len, dtype=np.float64)
    mat, scale = np.zeros((dst_len, src_len), dtype=np.float64), src_len / float(dst_len)
    for y in range(dst_len):
        pos = (y + 0.5) * scale - 0.5
        c = math.floor(pos)
        ks = np.array([c - 1, c, c + 1, c + 2], dtype=np.int64)
        ws = _cubic_keys_weight(pos - ks)
        ws /= ws.sum()
        for k, w in zip(ks, ws):
            mat[y, int(min(max(k, 0), src_len - 1))] += float(w)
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
        if dst == src: return np.eye(src, dtype=np.float64)
        return np.linalg.pinv(bicubic_matrix_1d(src, dst)).T if dst > src else bicubic_matrix_1d(dst, src).T

    return np.ascontiguousarray(np.einsum("ai,ocij,bj->ocab", _op(kh, th), w.astype(np.float64), _op(kw, tw)), dtype="<f4")


def bilinear_matrix_1d(src_len: int, dst_len: int) -> np.ndarray:
    """1-D bilinear (`align_corners=False`) interpolation matrix `[dst_len, src_len]` matching FOLO Rust."""
    if src_len < 1 or dst_len < 1:
        raise ValueError(f"Invalid lengths ({src_len}, {dst_len})")
    if src_len == dst_len:
        return np.eye(src_len, dtype=np.float64)
    mat, scale, max_src = np.zeros((dst_len, src_len), dtype=np.float64), src_len / float(dst_len), float(src_len - 1)
    for y in range(dst_len):
        pos = min(max((y + 0.5) * scale - 0.5, 0.0), max_src)
        i0 = int(math.floor(pos))
        w1 = pos - i0
        mat[y, i0] += 1.0 - w1
        mat[y, min(i0 + 1, src_len - 1)] += w1
    return mat


def resample_pos_embed(pos_embed: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Strip optional leading CLS token from `[1, N, D]` `pos_embed` and bilinearly resize to `[1, target_h*target_w, D]`."""
    pe = _to_f32_array(pos_embed)
    if pe.ndim == 2:
        pe = pe[None, :, :]
    if pe.ndim != 3 or pe.shape[0] != 1:
        raise ValueError(f"pos_embed must have shape [1, N, D] or [N, D], got {pe.shape}")
    _, n, dim = pe.shape
    g_exact, g_minus1 = math.isqrt(n), (math.isqrt(n - 1) if n > 1 else 0)
    if g_exact * g_exact == n:
        spatial, src_g = pe[0], g_exact
    elif g_minus1 * g_minus1 == n - 1:
        spatial, src_g = pe[0, 1:, :], g_minus1
    else:
        raise ValueError(f"pos_embed token count {n} is neither a square grid G*G nor 1 + G*G (CLS + patch grid)")
    if (src_g, src_g) == (target_h, target_w):
        return np.ascontiguousarray(spatial.reshape(1, target_h * target_w, dim), dtype="<f4")
    resized = np.einsum("yh,xw,hwd->yxd", bilinear_matrix_1d(src_g, target_h), bilinear_matrix_1d(src_g, target_w),
                        spatial.reshape(src_g, src_g, dim).astype(np.float64))
    return np.ascontiguousarray(resized.reshape(1, target_h * target_w, dim), dtype="<f4")


def fold_imagenet_norm(
    weight: np.ndarray, bias: np.ndarray,
    mean: tuple[float, float, float] = IMAGENET_MEAN, std: tuple[float, float, float] = IMAGENET_STD,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold `(x - mean) / std` directly into `patch_embed` `(weight, bias)` for `[0, 1]` RGB FOLO inputs."""
    w, b = _to_f32_array(weight).astype(np.float64), _to_f32_array(bias).astype(np.float64)
    if w.ndim != 4 or w.shape[1] != len(mean) or len(mean) != len(std):
        raise ValueError(f"Expected weight [Cout, {len(mean)}, kh, kw], got {w.shape}")
    if b.shape != (w.shape[0],):
        raise ValueError(f"Expected bias [{w.shape[0]}], got {b.shape}")
    mean_arr = np.asarray(mean, dtype=np.float64).reshape(1, -1, 1, 1)
    std_arr = np.asarray(std, dtype=np.float64).reshape(1, -1, 1, 1)
    if np.any(std_arr <= 0.0):
        raise ValueError(f"std must be strictly positive, got {std}")
    return (np.ascontiguousarray(w / std_arr, dtype="<f4"),
            np.ascontiguousarray(b - np.sum(w * (mean_arr / std_arr), axis=(1, 2, 3)), dtype="<f4"))


def _has_direct_backbone(keys: Iterable[str]) -> bool:
    return any(k.startswith(_BACKBONE_MARKERS) for k in keys)


def _strip_prefix(state: Mapping[str, Any]) -> dict[str, Any]:
    """Strip wrapper prefixes (e.g. `vit.`, `dinov2.`, `model.`) around backbone keys, dropping classifier heads."""
    out = dict(state)
    while out and not _has_direct_backbone(out):
        best = next(
            (sub for check in (_has_direct_backbone, lambda ks: any(k.startswith(_WRAPPER_PREFIXES) for k in ks))
             for prefix in _WRAPPER_PREFIXES
             if (sub := {k[len(prefix):]: v for k, v in out.items() if k.startswith(prefix)}) and check(sub)),
            None,
        )
        if best is None:
            break
        out = best
    return out


def _parse_rgb_triple(val: Any, *, positive: bool = False) -> tuple[float, float, float] | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        vals = (float(val),) * 3
    elif isinstance(val, (list, tuple)) and len(val) == 3 and not any(isinstance(v, bool) for v in val):
        try: vals = (float(val[0]), float(val[1]), float(val[2]))
        except (TypeError, ValueError): return None
    else:
        return None
    if not all(math.isfinite(x) for x in vals) or (positive and any(x <= 0.0 for x in vals)):
        return None
    return vals


def _parse_cli_triple(raw: str, *, name: str, positive: bool = False) -> tuple[float, float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--{name} expects 3 comma-separated floats (R,G,B), got `{raw}`")
    if (parsed := _parse_rgb_triple(parts, positive=positive)) is None:
        raise ValueError(f"--{name} expects 3 {'strictly positive finite' if positive else 'finite'} floats, got `{raw}`")
    return parsed


def read_hf_preprocessor_norm(
    path: Path,
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    """Read `(image_mean, image_std)` from a HuggingFace `preprocessor_config.json` when present."""
    try: data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError): return None, None
    if not isinstance(data, dict): return None, None
    if data.get("do_normalize") is False: return (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    return _parse_rgb_triple(data.get("image_mean")), _parse_rgb_triple(data.get("image_std"), positive=True)


def _detect_format(keys: set[str]) -> str:
    if any(k.startswith(("embeddings.patch_embeddings.", "encoder.layer.")) for k in keys): return "hf"
    if any(k.startswith(("patch_embed.", "blocks.")) for k in keys): return "timm"
    raise ValueError("Unrecognized ViT state_dict key layout (expected HuggingFace `embeddings.*`/`encoder.layer.*` or timm/DINOv2 `patch_embed.*`/`blocks.*`)")


def convert_state_dict(
    state: Mapping[str, Any], *, vit_backbone: str = "dinov2_s", dim: int | None = None, depth: int | None = None,
    mlp_ratio: int | None = None, patch_size: int | None = None, base_grid: int | None = None,
    num_register_tokens: int | None = None, requires_layer_scale: bool | None = None, fold_norm: bool = True,
    mean: tuple[float, float, float] | None = None, std: tuple[float, float, float] | None = None,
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
    fmt = _detect_format(set(src))

    def req_any(*keys: str) -> np.ndarray:
        for key in keys:
            if key in src: return _to_f32_array(src[key])
        raise KeyError(f"Missing expected {fmt} tensor `{'` or `'.join(keys)}`")

    def opt_ls(*keys: str) -> np.ndarray:
        if require_ls: return req_any(*keys)
        for key in keys:
            if key in src: return _to_f32_array(src[key])
        return np.ones((d,), "<f4")

    out: dict[str, np.ndarray] = {}
    if fmt == "hf":
        pw, pb, pe = (req_any(k) for k in ("embeddings.patch_embeddings.projection.weight", "embeddings.patch_embeddings.projection.bias", "embeddings.position_embeddings"))
        reg_key = "embeddings.register_tokens" if "embeddings.register_tokens" in src else None
    else:
        pw, pb, pe = (req_any(k) for k in ("patch_embed.proj.weight", "patch_embed.proj.bias", "pos_embed"))
        reg_key = next((k for k in ("reg_token", "register_tokens") if k in src), None)

    pw = resample_patch_embed(pw, ps)
    if fold_norm:
        pw, pb = fold_imagenet_norm(pw, pb, mean=eff_mean, std=eff_std)
    out["backbone.patch_embed.weight"], out["backbone.patch_embed.bias"] = pw, pb
    out["backbone.pos_embed"] = resample_pos_embed(pe, grid, grid)

    if n_reg > 0:
        if reg_key is None:
            raise KeyError(f"vit_backbone `{vit_backbone}` requires {n_reg} register tokens, but source checkpoint has none")
        reg = req_any(reg_key)
        if reg.ndim == 4 and reg.shape[:2] == (1, 1): reg = reg.reshape(1, reg.shape[2], reg.shape[3])
        if reg.ndim == 2: reg = reg[None, :, :]
        if reg.shape != (1, n_reg, d):
            raise ValueError(f"register_tokens shape {reg.shape} != expected {(1, n_reg, d)}")
        out["backbone.register_tokens"] = np.ascontiguousarray(reg, dtype="<f4")

    for i in range(n_blocks):
        dst = f"backbone.block{i}"
        if fmt == "hf":
            p = f"encoder.layer.{i}"
            for suffix, cands in _HF_NORM1_KEYS:
                out[f"{dst}.{suffix}"] = req_any(*(f"{p}.{c}" for c in cands))
            for kind in ("weight", "bias"):
                out[f"{dst}.qkv.{kind}"] = np.ascontiguousarray(
                    np.concatenate([req_any(f"{p}.attention.attention.{part}.{kind}") for part in ("query", "key", "value")], axis=0), dtype="<f4"
                )
            for kind in ("weight", "bias"):
                out[f"{dst}.proj.{kind}"] = req_any(f"{p}.attention.output.dense.{kind}")
            out[f"{dst}.ls1"] = opt_ls(f"{p}.layer_scale1.lambda1")
            for suffix, cands in _HF_POST_KEYS:
                out[f"{dst}.{suffix}"] = req_any(*(f"{p}.{c}" for c in cands))
            out[f"{dst}.ls2"] = opt_ls(f"{p}.layer_scale2.lambda1")
        else:
            p = f"blocks.{i}"
            for suffix, key in _TIMM_PRE_KEYS:
                out[f"{dst}.{suffix}"] = req_any(f"{p}.{key}")
            out[f"{dst}.ls1"] = opt_ls(f"{p}.ls1.gamma", f"{p}.gamma_1")
            for suffix, key in _TIMM_POST_KEYS:
                out[f"{dst}.{suffix}"] = req_any(f"{p}.{key}")
            out[f"{dst}.ls2"] = opt_ls(f"{p}.ls2.gamma", f"{p}.gamma_2")

    for kind in ("weight", "bias"):
        out[f"backbone.norm.{kind}"] = req_any(f"layernorm.{kind}", f"norm.{kind}") if fmt == "hf" else req_any(f"norm.{kind}")

    # Strict shape verification against VitStaBackbone contract.
    expected_shapes: dict[str, tuple[int, ...]] = {
        "backbone.patch_embed.weight": (d, 3, ps, ps), "backbone.patch_embed.bias": (d,),
        "backbone.pos_embed": (1, grid * grid, d), "backbone.norm.weight": (d,), "backbone.norm.bias": (d,),
        **({"backbone.register_tokens": (1, n_reg, d)} if n_reg > 0 else {}),
    }
    block_shapes = (
        ("norm1.weight", (d,)), ("norm1.bias", (d,)), ("qkv.weight", (3 * d, d)), ("qkv.bias", (3 * d,)),
        ("proj.weight", (d, d)), ("proj.bias", (d,)), ("ls1", (d,)), ("norm2.weight", (d,)), ("norm2.bias", (d,)),
        ("fc1.weight", (hidden, d)), ("fc1.bias", (hidden,)), ("fc2.weight", (d, hidden)), ("fc2.bias", (d,)), ("ls2", (d,)),
    )
    for i in range(n_blocks):
        for suffix, want in block_shapes:
            expected_shapes[f"backbone.block{i}.{suffix}"] = want
    for name, want in expected_shapes.items():
        if (got := tuple(out[name].shape)) != want:
            raise ValueError(f"Converted tensor `{name}` has shape {got}, expected {want}")
    return out


def build_folo_metadata(
    *, vit_backbone: str, scale: str | None = None, num_classes: int = 80, imgsz: int = 640,
    source_model: str = "", source_license: str = "Apache-2.0", fold_norm: bool = True,
    norm_mean: tuple[float, float, float] | None = None, norm_std: tuple[float, float, float] | None = None,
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
        "family": "folo2", "spec": 3, "scale": sc, "depth": depth, "width": width, "max_channels": max_ch,
        "num_classes": num_classes, "in_channels": 3, "strides": [8, 16, 32], "reg_max": 16, "head": "o2m",
        "bn_eps": 0.001, "bn_momentum": 0.03, "iou_head": False, "spd_stem": True, "plus": False,
        "fullpad": True, "mal_bias_prior": False, "vit_backbone": vit_backbone,
    }
    def dump(obj): return json.dumps(obj, separators=(",", ":"))
    eff_mean = tuple(spec["norm_mean"]) if norm_mean is None else norm_mean
    eff_std = tuple(spec["norm_std"]) if norm_std is None else norm_std
    meta = {
        "folo.format": "1", "folo.kind": "weights", "folo.arch": f"folo2-{sc}",
        "folo.config": dump(cfg), "folo.classes": dump([f"class{k}" for k in range(num_classes)]),
        "folo.imgsz": str(imgsz), "folo.dtype": "F32", "folo.source_license": source_license,
        "folo.imagenet_norm_folded": "true" if fold_norm else "false",
    }
    if fold_norm:
        meta["folo.norm_mean"], meta["folo.norm_std"] = dump(list(eff_mean)), dump(list(eff_std))
    if source_model:
        meta["folo.source_model"] = source_model
    return meta


def read_safetensors_numpy(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    """Read a `.safetensors` file (F32/F16/BF16/F64) using only stdlib + NumPy."""
    buf = Path(path).read_bytes()
    start = 8 + struct.unpack_from("<Q", buf, 0)[0]
    header = json.loads(buf[8:start].decode("utf-8"))
    meta, tensors = header.pop("__metadata__", {}), {}
    for name, info in header.items():
        dtype_tag, shape, (a, b) = info["dtype"], tuple(info["shape"]), info["data_offsets"]
        raw = buf[start + a : start + b]
        if dtype_tag == "BF16":
            tensors[name] = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view("<f4").reshape(shape).copy()
        elif dtype_tag in _SAFETENSORS_DTYPE:
            tensors[name] = np.frombuffer(raw, dtype=_SAFETENSORS_DTYPE[dtype_tag]).reshape(shape).astype("<f4")
        else:
            raise ValueError(f"Unsupported safetensors dtype `{dtype_tag}` for `{name}`")
    return meta, tensors


def write_folo_safetensors(
    path: Path, meta: Mapping[str, str], tensors: Mapping[str, np.ndarray], *, overwrite: bool = False,
) -> None:
    """Atomically write a `.folo` safetensors weights file (`F32`, pure stdlib + NumPy)."""
    out_path = Path(path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {out_path} (pass --overwrite to replace)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {"__metadata__": dict(meta)}
    offset, ordered = 0, []
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype="<f4")
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [offset, offset + arr.nbytes]}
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
                if arr.nbytes: f.write(memoryview(arr.ravel()).cast("B"))
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_source_state(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], str, tuple[float, float, float] | None, tuple[float, float, float] | None]:
    spec = VIT_SPECS[args.vit_backbone]
    if args.checkpoint is not None:
        cp = Path(args.checkpoint)
        preproc_path = cp.parent / "preprocessor_config.json"
        det_mean, det_std = (read_hf_preprocessor_norm(preproc_path) if cp.name in _HF_STANDARD_CHECKPOINT_NAMES and preproc_path.is_file() else (None, None))
        if cp.suffix.lower() in (".safetensors", ".folo"):
            return read_safetensors_numpy(cp)[1], str(cp), det_mean, det_std
        try: import torch
        except ImportError as exc: raise RuntimeError("Loading .pt/.pth/.bin checkpoints requires PyTorch (`pip install torch`).") from exc
        raw = torch.load(cp, map_location="cpu", weights_only=True)
        if isinstance(raw, dict):
            raw = next((raw[k] for k in ("model", "state_dict", "teacher", "student") if isinstance(raw.get(k), dict)), raw)
        return dict(raw), str(cp), det_mean, det_std

    source = args.source
    model_id = args.model or (spec["default_timm"] if source == "timm" else spec["default_hf"])
    if source in ("auto", "hf"):
        try:
            from huggingface_hub import hf_hub_download
            _, state = read_safetensors_numpy(Path(hf_hub_download(repo_id=model_id, filename="model.safetensors")))
            det_mean = det_std = None
            with contextlib.suppress(Exception):
                det_mean, det_std = read_hf_preprocessor_norm(Path(hf_hub_download(repo_id=model_id, filename="preprocessor_config.json")))
            return state, model_id, det_mean, det_std
        except Exception as hf_err:
            try:
                from transformers import AutoModel
                model = AutoModel.from_pretrained(model_id)
                det_mean = det_std = None
                with contextlib.suppress(Exception):
                    from transformers import AutoImageProcessor
                    proc = AutoImageProcessor.from_pretrained(model_id)
                    if getattr(proc, "do_normalize", True) is False:
                        det_mean, det_std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
                    else:
                        det_mean = _parse_rgb_triple(getattr(proc, "image_mean", None))
                        det_std = _parse_rgb_triple(getattr(proc, "image_std", None), positive=True)
                return dict(model.state_dict()), model_id, det_mean, det_std
            except Exception as tr_err:
                if source == "hf":
                    raise RuntimeError(f"Failed to load `{model_id}` via huggingface_hub ({hf_err}) or transformers ({tr_err})") from tr_err

    if source in ("auto", "timm"):
        timm_id = args.model or spec["default_timm"]
        try: import timm
        except ImportError as exc: raise RuntimeError("Loading pretrained weights requires `huggingface_hub` / `transformers` or `timm` + `torch`.") from exc
        model = timm.create_model(timm_id, pretrained=True, num_classes=0)
        try: data_cfg: dict[str, Any] = timm.data.resolve_model_data_config(model)
        except Exception: data_cfg = getattr(model, "default_cfg", {}) or {}
        return dict(model.state_dict()), timm_id, _parse_rgb_triple(data_cfg.get("mean")), _parse_rgb_triple(data_cfg.get("std"), positive=True)

    raise ValueError(f"Unsupported --source `{source}`")


_CLI_SPEC = (
    ("--vit-backbone", {"choices": tuple(VIT_SPECS), "default": "dinov2_s", "help": "target FOLO v2 vit_backbone spec (default: dinov2_s)"}),
    ("--scale", {"choices": tuple(SCALE_ROWS_V2_SPEC3), "default": None, "help": "target folo2 scale recorded in metadata (default: l for dinov2_s*/b*, x for dinov2_l_reg4, s for vit_t)"}),
    ("--source", {"choices": ("auto", "hf", "timm"), "default": "auto", "help": "pretrained weight source: HuggingFace Hub (`hf`), `timm`, or `auto` (default: auto)"}),
    ("--model", {"type": str, "default": None, "help": "override HuggingFace repo id (e.g. facebook/dinov2-small) or timm model name"}),
    ("--checkpoint", {"type": Path, "default": None, "help": "optional local .safetensors or .pth checkpoint instead of downloading"}),
    ("--output", {"type": Path, "required": True, "help": "destination `.folo` weights path"}),
    ("--num-classes", {"type": int, "default": 80, "help": "class count stored in metadata (default: 80)"}),
    ("--imgsz", {"type": int, "default": 640, "help": "base image size stored in metadata (default: 640)"}),
    ("--norm-mean", {"type": str, "default": None, "help": "override RGB normalization mean as R,G,B (default: checkpoint config or spec default)"}),
    ("--norm-std", {"type": str, "default": None, "help": "override RGB normalization std as R,G,B (default: checkpoint config or spec default)"}),
    ("--no-fold-imagenet-norm", {"action": "store_true", "help": "keep raw normalized patch_embed weights instead of folding (x - mean) / std for [0, 1] RGB"}),
    ("--overwrite", {"action": "store_true", "help": "overwrite an existing --output file"}),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return cli(_CLI_SPEC, __doc__, argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    spec = VIT_SPECS[args.vit_backbone]
    cli_mean = _parse_cli_triple(args.norm_mean, name="norm-mean") if args.norm_mean is not None else None
    cli_std = _parse_cli_triple(args.norm_std, name="norm-std", positive=True) if args.norm_std is not None else None
    raw_state, source_id, det_mean, det_std = _load_source_state(args)
    eff_mean = cli_mean if cli_mean is not None else (det_mean if det_mean is not None else tuple(spec["norm_mean"]))
    eff_std = cli_std if cli_std is not None else (det_std if det_std is not None else tuple(spec["norm_std"]))
    fold_norm = not args.no_fold_imagenet_norm
    tensors = convert_state_dict(raw_state, vit_backbone=args.vit_backbone, fold_norm=fold_norm, mean=eff_mean, std=eff_std)
    meta = build_folo_metadata(
        vit_backbone=args.vit_backbone, scale=args.scale, num_classes=args.num_classes, imgsz=args.imgsz,
        source_model=source_id, source_license=spec["license"], fold_norm=fold_norm, norm_mean=eff_mean, norm_std=eff_std,
    )
    write_folo_safetensors(args.output, meta, tensors, overwrite=args.overwrite)
    print(f"wrote {len(tensors)} tensors ({sum(arr.size for arr in tensors.values()):,} params, {args.vit_backbone}, "
          f"fold_norm={fold_norm}, mean={eff_mean}, std={eff_std}) from {source_id} to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
