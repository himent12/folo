"""Convert a pretrained ConvNeXt or DINOv2 checkpoint into a FOLO `.folo` weights file for `folo train --weights`.

ConvNeXt checkpoints may use the HuggingFace `transformers` names (`facebook/convnext-*`) or the `timm` names
(`timm/convnext_*`). DINOv2 and ViT checkpoints go through `bench/distill/convert_dinov2_backbone.py`. Every converted
tensor must have the name and the shape that the FOLO backbone expects. A ConvNeXt checkpoint may have no other tensors
than those of the classifier head, and a ViT checkpoint must have the block count and register tokens of the backbone.

NumPy is the only requirement for a local `.safetensors` file. A download also needs `huggingface_hub`, and a `.bin` or
`.pth` file needs PyTorch.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_DISTILL = Path(__file__).resolve().parent.parent / "bench" / "distill"
if str(_DISTILL) not in sys.path:
    sys.path.insert(0, str(_DISTILL))

import convert_dinov2_backbone as vit  # noqa: E402

Triple = tuple[float, float, float]

CONVNEXT_SPECS: dict[str, dict[str, Any]] = {
    "convnext_t": {
        "dims": (96, 192, 384, 768),
        "depths": (3, 3, 9, 3),
        "default_scale": "s",
        "default_model": "timm/convnext_tiny.fb_in22k_ft_in1k_384",
    },
    "convnext_s": {
        "dims": (96, 192, 384, 768),
        "depths": (3, 3, 27, 3),
        "default_scale": "l",
        "default_model": "timm/convnext_small.fb_in22k_ft_in1k_384",
    },
    "convnext_b": {
        "dims": (128, 256, 512, 1024),
        "depths": (3, 3, 27, 3),
        "default_scale": "x",
        "default_model": "timm/convnext_base.fb_in22k_ft_in1k_384",
    },
}
BACKBONES = (*CONVNEXT_SPECS, *vit.VIT_SPECS)

# Licences that allow redistribution of the converted weights.
ALLOWED_LICENSES = {"apache-2.0": "Apache-2.0", "mit": "MIT"}

# FOLO leaf name -> source name, inside one block.
_HF_BLOCK = {
    "dwconv.weight": "dwconv.weight",
    "dwconv.bias": "dwconv.bias",
    "norm.weight": "layernorm.weight",
    "norm.bias": "layernorm.bias",
    "pwconv1.weight": "pwconv1.weight",
    "pwconv1.bias": "pwconv1.bias",
    "pwconv2.weight": "pwconv2.weight",
    "pwconv2.bias": "pwconv2.bias",
    "gamma": "layer_scale_parameter",
}
_TIMM_BLOCK = {
    "dwconv.weight": "conv_dw.weight",
    "dwconv.bias": "conv_dw.bias",
    "norm.weight": "norm.weight",
    "norm.bias": "norm.bias",
    "pwconv1.weight": "mlp.fc1.weight",
    "pwconv1.bias": "mlp.fc1.bias",
    "pwconv2.weight": "mlp.fc2.weight",
    "pwconv2.bias": "mlp.fc2.bias",
    "gamma": "gamma",
}


def expected_shapes(dims: tuple[int, ...], depths: tuple[int, ...]) -> dict[str, tuple[int, ...]]:
    """Names and shapes of the pretrained part of `ConvNeXtBackbone` (everything except the `cnx_p2..5` laterals)."""

    def pair(name: str, conv: tuple[int, ...], norm_dim: int) -> dict[str, tuple[int, ...]]:
        return {
            f"{name}.conv.weight": conv,
            f"{name}.conv.bias": (conv[0],),
            f"{name}.norm.weight": (norm_dim,),
            f"{name}.norm.bias": (norm_dim,),
        }

    out = pair("backbone.cnx_stem", (dims[0], 3, 4, 4), dims[0])
    for k in range(1, 4):
        out.update(pair(f"backbone.cnx_down{k}", (dims[k], dims[k - 1], 2, 2), dims[k - 1]))
    for k, (d, n) in enumerate(zip(dims, depths, strict=True)):
        for j in range(n):
            p = f"backbone.cnx_stage{k}.block{j}"
            out.update(
                {
                    f"{p}.gamma": (d,),
                    f"{p}.dwconv.weight": (d, 1, 7, 7),
                    f"{p}.dwconv.bias": (d,),
                    f"{p}.norm.weight": (d,),
                    f"{p}.norm.bias": (d,),
                    f"{p}.pwconv1.weight": (4 * d, d),
                    f"{p}.pwconv1.bias": (4 * d,),
                    f"{p}.pwconv2.weight": (d, 4 * d),
                    f"{p}.pwconv2.bias": (d,),
                }
            )
    out["backbone.cnx_norm.weight"] = (dims[3],)
    out["backbone.cnx_norm.bias"] = (dims[3],)
    return out


def _source_names(folo_names: list[str], fmt: str) -> dict[str, str]:
    """Map every FOLO tensor name to its name in an `hf` or `timm` ConvNeXt state dict."""
    fixed = {
        "hf": {
            "cnx_stem.conv": "embeddings.patch_embeddings",
            "cnx_stem.norm": "embeddings.layernorm",
            "cnx_norm": "layernorm",
        },
        "timm": {"cnx_stem.conv": "stem.0", "cnx_stem.norm": "stem.1", "cnx_norm": "head.norm"},
    }[fmt]
    for k in range(1, 4):
        prefix = f"encoder.stages.{k}.downsampling_layer" if fmt == "hf" else f"stages.{k}.downsample"
        fixed[f"cnx_down{k}.norm"] = f"{prefix}.0"
        fixed[f"cnx_down{k}.conv"] = f"{prefix}.1"

    def source(name: str) -> str:
        rest = name.removeprefix("backbone.")
        if rest.startswith("cnx_stage"):
            stage, block, leaf = rest.removeprefix("cnx_stage").split(".", 2)
            j = block.removeprefix("block")
            if fmt == "hf":
                return f"encoder.stages.{stage}.layers.{j}.{_HF_BLOCK[leaf]}"
            return f"stages.{stage}.blocks.{j}.{_TIMM_BLOCK[leaf]}"
        module, leaf = rest.rsplit(".", 1)
        return f"{fixed[module]}.{leaf}"

    return {name: source(name) for name in folo_names}


def convert_convnext_state_dict(
    state: Mapping[str, Any],
    *,
    backbone: str = "convnext_t",
    dims: tuple[int, ...] | None = None,
    depths: tuple[int, ...] | None = None,
    fold_norm: bool = True,
    mean: Triple = vit.IMAGENET_MEAN,
    std: Triple = vit.IMAGENET_STD,
) -> dict[str, np.ndarray]:
    """Map a HuggingFace or timm ConvNeXt state dict onto the FOLO names, checking every name and shape."""
    if backbone not in CONVNEXT_SPECS:
        raise ValueError(f"Unknown ConvNeXt backbone `{backbone}` (expected {sorted(CONVNEXT_SPECS)})")
    spec = CONVNEXT_SPECS[backbone]
    src: dict[str, Any] = {}
    for key, value in state.items():
        name = key.removeprefix("convnext.")
        if name in src:
            raise ValueError(f"The checkpoint has `{name}` twice, with and without the `convnext.` prefix")
        src[name] = value
    if "embeddings.patch_embeddings.weight" in src:
        fmt, head = "hf", ("classifier.",)
    elif "stem.0.weight" in src:
        fmt, head = "timm", ("head.fc.",)
    else:
        raise ValueError(
            "Unrecognized ConvNeXt key layout (expected HuggingFace `convnext.embeddings.*` or timm `stem.*`)"
        )
    shapes = expected_shapes(dims or spec["dims"], depths or spec["depths"])
    names = _source_names(list(shapes), fmt)

    missing = sorted(set(names.values()) - src.keys())
    unused = sorted(k for k in src.keys() - set(names.values()) if not k.startswith(head))
    if missing or unused:
        raise ValueError(
            f"The {fmt} checkpoint does not match `{backbone}`: missing {missing[:5]} ({len(missing)} in total), "
            f"unexpected {unused[:5]} ({len(unused)} in total)"
        )
    out: dict[str, np.ndarray] = {}
    for name, want in shapes.items():
        arr = vit._to_f32_array(src[names[name]])
        if arr.shape != want:
            raise ValueError(f"`{names[name]}` has shape {arr.shape}, but `{name}` of `{backbone}` needs {want}")
        out[name] = arr
    if fold_norm:
        w, b = "backbone.cnx_stem.conv.weight", "backbone.cnx_stem.conv.bias"
        out[w], out[b] = vit.fold_imagenet_norm(out[w], out[b], mean=mean, std=std)
    return out


def check_vit_source(state: Mapping[str, Any], backbone: str) -> None:
    """Reject a ViT checkpoint whose block count or register tokens differ from `backbone`."""
    spec = vit.VIT_SPECS[backbone]
    keys = vit._strip_prefix(state).keys()
    matches = (re.match(r"(?:encoder\.layer|blocks)\.(\d+)\.", k) for k in keys)
    depth = len({m[1] for m in matches if m})
    registers = any(k.endswith(("register_tokens", "reg_token")) for k in keys)
    if depth != spec["depth"] or registers != (spec["num_register_tokens"] > 0):
        raise ValueError(
            f"The checkpoint has {depth} blocks and {'' if registers else 'no '}register tokens, which does not match "
            f"`{backbone}` ({spec['depth']} blocks, {spec['num_register_tokens']} register tokens)"
        )


def build_metadata(backbone: str, *, scale: str | None = None, **kwargs: Any) -> dict[str, str]:
    """`.folo` metadata for `backbone`; the keyword arguments are those of `build_folo_metadata`."""
    if backbone in vit.VIT_SPECS:
        return vit.build_folo_metadata(vit_backbone=backbone, scale=scale, **kwargs)
    kwargs["norm_mean"] = kwargs.get("norm_mean") or vit.IMAGENET_MEAN
    kwargs["norm_std"] = kwargs.get("norm_std") or vit.IMAGENET_STD
    # The two backbones share every other field, so start from a ViT config and swap the key.
    meta = vit.build_folo_metadata(
        vit_backbone="dinov2_s_reg4", scale=scale or CONVNEXT_SPECS[backbone]["default_scale"], **kwargs
    )
    cfg = json.loads(meta["folo.config"])
    del cfg["vit_backbone"]
    cfg["convnext_backbone"] = backbone
    meta["folo.config"] = json.dumps(cfg, separators=(",", ":"))
    return meta


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_source_norm(checkpoint: Path) -> tuple[Triple | None, Triple | None]:
    """RGB mean and std from the `preprocessor_config.json` (HuggingFace) or `config.json` (timm) of `checkpoint`.

    Only a file with a standard name, such as `model.safetensors`, owns the configs in its folder. Next to any other
    file they may describe another model.
    """
    if checkpoint.name not in vit._HF_STANDARD_CHECKPOINT_NAMES:
        return None, None
    folder = checkpoint.parent
    mean, std = vit.read_hf_preprocessor_norm(folder / "preprocessor_config.json")
    timm_cfg = _read_json(folder / "config.json").get("pretrained_cfg")
    if isinstance(timm_cfg, dict):
        mean = mean or vit._parse_rgb_triple(timm_cfg.get("mean"))
        std = std or vit._parse_rgb_triple(timm_cfg.get("std"), positive=True)
    return mean, std


def read_checkpoint(path: Path) -> dict[str, Any]:
    """Read a state dict from `.safetensors` (NumPy only) or from a PyTorch file (needs `torch`)."""
    if path.suffix.lower() == ".safetensors":
        return vit.read_safetensors_numpy(path)[1]
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(f"Reading {path.name} requires PyTorch; use a `.safetensors` file instead") from exc
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name} holds a {type(raw).__name__}, not a dictionary of tensors")
    for key in ("model", "state_dict"):
        if isinstance(raw.get(key), dict):
            return raw[key]
    return raw


def download(model_id: str) -> tuple[Path, str]:
    """Download `model.safetensors` and its configs from the HuggingFace Hub; return the file and its licence."""
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise RuntimeError("Downloading needs `huggingface_hub`; or pass a local file with --checkpoint") from exc
    info = HfApi().model_info(model_id)
    if not info.sha:
        raise ValueError(f"The Hub gives no revision for `{model_id}`, so its licence cannot be tied to its weights")
    tags = [t.lower() for t in info.tags or []]
    licenses = {t.removeprefix("license:") for t in tags if t.startswith("license:")}
    # A second licence tag can restrict the first one, so a repo must have exactly one.
    if len(licenses) != 1 or not licenses <= ALLOWED_LICENSES.keys():
        found = ", ".join(sorted(licenses)) or "unknown"
        raise ValueError(
            f"`{model_id}` has licence `{found}`; exactly one of {sorted(ALLOWED_LICENSES.values())} is accepted"
        )
    patterns = ["model.safetensors", "config.json", "preprocessor_config.json"]
    # Pin the revision whose licence was read: the default branch can move between the two requests.
    path = Path(snapshot_download(model_id, revision=info.sha, allow_patterns=patterns)) / "model.safetensors"
    if not path.is_file():
        raise ValueError(f"`{model_id}` has no model.safetensors; download its PyTorch file and pass --checkpoint")
    return path, ALLOWED_LICENSES[licenses.pop()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbone", choices=BACKBONES, required=True, help="FOLO v2 backbone to convert to")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--checkpoint", type=Path, help="local .safetensors, .bin or .pth file")
    src.add_argument("--model", help="HuggingFace repo id (default: an Apache-2.0 checkpoint for the backbone)")
    p.add_argument("--output", type=Path, required=True, help="destination .folo file")
    p.add_argument(
        "--license",
        choices=sorted(ALLOWED_LICENSES.values()),
        help="licence of the --checkpoint file, stored in the metadata (default: unknown)",
    )
    p.add_argument(
        "--scale", choices=tuple(vit.SCALE_ROWS_V2_SPEC3), help="folo2 scale that `folo train --weights` builds"
    )
    p.add_argument("--num-classes", type=int, default=80, help="class count stored in the metadata")
    p.add_argument("--imgsz", type=int, default=640, help="image size stored in the metadata")
    p.add_argument("--norm-mean", help="RGB mean as R,G,B (default: from the checkpoint's config)")
    p.add_argument("--norm-std", help="RGB std as R,G,B (default: from the checkpoint's config)")
    p.add_argument(
        "--no-fold-imagenet-norm",
        action="store_true",
        help="keep the stem weights as they are instead of folding (x - mean) / std into them",
    )
    p.add_argument("--overwrite", action="store_true", help="replace an existing --output file")
    args = p.parse_args(argv)
    if args.license and args.checkpoint is None:
        p.error("--license describes a --checkpoint file; a download uses the licence of its model card")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    is_vit = args.backbone in vit.VIT_SPECS
    spec = vit.VIT_SPECS[args.backbone] if is_vit else CONVNEXT_SPECS[args.backbone]
    if args.checkpoint is not None:
        # The metadata travels with the weights, so it names the file but not the folder it was in.
        path, source_id, license_id = args.checkpoint, args.checkpoint.name, args.license or "unknown"
    else:
        source_id = args.model or spec["default_hf" if is_vit else "default_model"]
        path, license_id = download(source_id)

    mean, std = read_source_norm(path)
    mean_from, std_from = ("the checkpoint's config" if v else "the default" for v in (mean, std))
    if args.norm_mean is not None:
        mean, mean_from = vit._parse_cli_triple(args.norm_mean, name="norm-mean"), "--norm-mean"
    if args.norm_std is not None:
        std, std_from = vit._parse_cli_triple(args.norm_std, name="norm-std", positive=True), "--norm-std"
    mean = mean or tuple(spec.get("norm_mean", vit.IMAGENET_MEAN))
    std = std or tuple(spec.get("norm_std", vit.IMAGENET_STD))
    fold = not args.no_fold_imagenet_norm
    note = "" if fold else " (not folded into the stem)"
    print(f"normalisation: mean {list(mean)} from {mean_from}, std {list(std)} from {std_from}{note}")

    state = read_checkpoint(path)
    if is_vit:
        check_vit_source(state, args.backbone)
        tensors = vit.convert_state_dict(
            state, vit_backbone=args.backbone, fold_norm=fold, mean=mean, std=std
        )
    else:
        tensors = convert_convnext_state_dict(
            state, backbone=args.backbone, fold_norm=fold, mean=mean, std=std
        )
    meta = build_metadata(
        args.backbone,
        scale=args.scale,
        num_classes=args.num_classes,
        imgsz=args.imgsz,
        source_model=source_id,
        source_license=license_id,
        fold_norm=fold,
        norm_mean=mean,
        norm_std=std,
    )
    vit.write_folo_safetensors(args.output, meta, tensors, overwrite=args.overwrite)
    params = sum(a.size for a in tensors.values())
    print(f"wrote {len(tensors)} tensors ({params:,} parameters, {args.backbone}) from {source_id} to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
