"""Extract precomputed Apache-2.0 DINOv2-Large dense spatial features into FOLO's `.fvfm` v1 bank format.

Produces `<output>/meta.json` and `<output>/features.bin` for augmentation-aligned P5 dense feature
distillation (`folo train --vfm-dir <output> --set distill.vfm_gain=1.0`).

Geometry convention:
  Each source image `(W_orig, H_orig)` is resized directly to `(input_size, input_size)` without
  center-cropping or letterbox padding so normalized coordinates `(u, v) in [0, 1]^2` on the
  extracted `[grid_h, grid_w, channels]` patch grid align 1:1 with `(u, v)` on the original image
  expected by `folo-data`'s augmentation-aligned bilinear warper (`crates/folo-data/src/vfm/mod.rs`).

Zero-`val2017` leakage guard:
  Refuses any `--images-dir`, resolved symlink target, or discovered image path containing
  `val2017` (case-insensitive), plus optional `--val-annotations` / `--val-images-dir` stem
  blocklists, unless `--allow-val` is passed explicitly for non-COCO datasets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import uuid
from typing import Any, Iterable

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_MODEL = "vit_large_patch14_reg4_dinov2.lvd142m"
DEFAULT_LICENSE = "Apache-2.0"
DEFAULT_INPUT_SIZE = 518
DEFAULT_GRID_H = 20
DEFAULT_GRID_W = 20
DEFAULT_CHANNELS = 384
DEFAULT_PROJ_SEED = 0


def _contains_val2017(path: Path) -> bool:
    """Return True if `path` or its resolved symlink target contains `val2017` (case-insensitive)."""
    candidates = [path]
    try:
        resolved = path.resolve(strict=False)
        if resolved != path:
            candidates.append(resolved)
    except OSError:
        pass
    for p in candidates:
        if "val2017" in str(p).lower():
            return True
        if any("val2017" in part.lower() for part in p.parts):
            return True
    return False


def check_val2017_guard(paths: Iterable[Path], *, allow_val: bool = False) -> None:
    """Fail closed if any input directory or image path touches `val2017`, unless `allow_val=True`."""
    if allow_val:
        return
    for p in paths:
        if _contains_val2017(p):
            raise ValueError(
                f"Refusing path containing 'val2017' to prevent validation leakage: {p}. "
                f"Pass --allow-val explicitly only for non-COCO datasets."
            )


def load_val_blocklist(
    val_annotations: Path | None = None,
    val_images_dir: Path | None = None,
) -> set[str]:
    """Collect lowercase image filename stems from optional COCO val annotations or val image dir."""
    stems: set[str] = set()
    if val_annotations is not None:
        raw = json.loads(val_annotations.read_text(encoding="utf-8"))
        for im in raw.get("images", []):
            fn = im.get("file_name")
            if fn:
                stems.add(Path(str(fn)).stem.lower())
    if val_images_dir is not None:
        if not val_images_dir.is_dir():
            raise FileNotFoundError(f"--val-images-dir is not a directory: {val_images_dir}")
        for p in val_images_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                stems.add(p.stem.lower())
    return stems


def discover_images(
    images_dir: Path,
    *,
    recursive: bool = False,
    allow_val: bool = False,
    val_stems: set[str] | None = None,
    limit: int | None = None,
) -> list[tuple[str, Path]]:
    """Return deterministically sorted `(entry_name, path)` pairs under `images_dir`."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"--images-dir does not exist or is not a directory: {images_dir}")
    check_val2017_guard([images_dir], allow_val=allow_val)

    it = images_dir.rglob("*") if recursive else images_dir.iterdir()
    found: list[tuple[str, Path]] = []
    for p in it:
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        check_val2017_guard([p], allow_val=allow_val)
        rel = p.relative_to(images_dir).as_posix() if recursive else p.name
        if not allow_val and val_stems and p.stem.lower() in val_stems:
            raise ValueError(
                f"Refusing image overlapping validation blocklist: {rel} ({p}). "
                f"Remove validation images or pass --allow-val explicitly."
            )
        found.append((rel, p))

    found.sort(key=lambda item: item[0])
    if limit is not None:
        if limit < 1:
            raise ValueError(f"--limit must be >= 1, got {limit}")
        found = found[:limit]
    if not found:
        raise ValueError(f"No supported images found in {images_dir}")
    return found


def make_ortho_projection(in_dim: int, out_dim: int, seed: int = DEFAULT_PROJ_SEED) -> np.ndarray:
    """Deterministic orthonormal projection matrix `[in_dim, out_dim]` (`float32`).

    Shared across separate splits (e.g. `train2017` and `unlabeled2017`) whenever `(in_dim, out_dim, seed)`
    match, preserving pairwise cosine geometry without fitting split-dependent statistics.
    """
    if in_dim < 1 or out_dim < 1:
        raise ValueError(f"Projection dims must be positive, got ({in_dim}, {out_dim})")
    if out_dim > in_dim:
        raise ValueError(f"Cannot orthogonally project {in_dim} -> {out_dim} (out_dim > in_dim)")
    if out_dim == in_dim:
        return np.eye(in_dim, dtype=np.float32)
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((in_dim, out_dim), dtype=np.float64)
    q, r = np.linalg.qr(mat, mode="reduced")
    # Fix column signs deterministically from diag(R) so QR sign convention never varies across BLAS builds.
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q *= signs[None, :]
    return np.ascontiguousarray(q, dtype=np.float32)


def l2_normalize_hwc(feat_hwc: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """L2-normalize every spatial token along the last (channel) axis."""
    arr = np.asarray(feat_hwc, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D HWC array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.maximum(norms, np.float32(eps))
    return arr / norms


def resize_hwc_bilinear(feat_hwc: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Aligned-center bilinear resize of `[H, W, C]` float32 feature map to `[out_h, out_w, C]`."""
    arr = np.asarray(feat_hwc, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D HWC array, got shape {arr.shape}")
    in_h, in_w, _ = arr.shape
    if in_h == out_h and in_w == out_w:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if out_h < 1 or out_w < 1:
        raise ValueError(f"Output grid must be positive, got {out_h}x{out_w}")

    ys = (np.arange(out_h, dtype=np.float32) + 0.5) * (in_h / float(out_h)) - 0.5
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) * (in_w / float(out_w)) - 0.5
    ys = np.clip(ys, 0.0, max(in_h - 1, 0))
    xs = np.clip(xs, 0.0, max(in_w - 1, 0))

    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0).astype(np.float32)[:, None, None]
    wx = (xs - x0).astype(np.float32)[None, :, None]

    # Separable vertical then horizontal interpolation in float32.
    vert = (1.0 - wy) * arr[y0, :, :] + wy * arr[y1, :, :]
    out = (1.0 - wx) * vert[:, x0, :] + wx * vert[:, x1, :]
    return np.ascontiguousarray(out, dtype=np.float32)


def quantize_hwc_i8(feat_hwc: np.ndarray, *, normalize_tokens: bool = True) -> tuple[float, np.ndarray]:
    """Symmetric per-record `i8` quantization of `[grid_h, grid_w, channels]` HWC features.

    Returns `(scale_f32, q_i8)` where `scale_f32 > 0.0` is finite and `val_f32 ~= q_i8 * scale_f32`.
    """
    arr = np.asarray(feat_hwc, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D HWC array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Feature map contains NaN or Inf values")
    if normalize_tokens:
        arr = l2_normalize_hwc(arr)
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale_f32 = np.float32(max(max_abs / 127.0, 1e-6))
    if not math.isfinite(float(scale_f32)) or float(scale_f32) <= 0.0:
        raise ValueError(f"Invalid quantization scale: {scale_f32}")
    q = np.clip(np.rint(arr / scale_f32), -127.0, 127.0).astype(np.int8)
    return float(scale_f32), np.ascontiguousarray(q)


def encode_fvfm_record(feat_hwc: np.ndarray, *, normalize_tokens: bool = True) -> bytes:
    """Encode one `[grid_h, grid_w, channels]` array into a `.fvfm` v1 record (`f32 scale + i8 HWC`)."""
    scale, q = quantize_hwc_i8(feat_hwc, normalize_tokens=normalize_tokens)
    return struct.pack("<f", scale) + q.tobytes(order="C")


def decode_fvfm_record(record: bytes, grid_h: int, grid_w: int, channels: int) -> np.ndarray:
    """Decode one `.fvfm` v1 binary record back into `[grid_h, grid_w, channels]` `float32`."""
    expected = 4 + grid_h * grid_w * channels
    if len(record) != expected:
        raise ValueError(f"Record length mismatch: got {len(record)}, expected {expected}")
    (scale,) = struct.unpack("<f", record[:4])
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"Invalid record scale: {scale}")
    q = np.frombuffer(record, dtype=np.int8, offset=4).reshape((grid_h, grid_w, channels))
    return q.astype(np.float32) * np.float32(scale)


def _acquire_file_lock(fh: Any) -> None:
    """Acquire a non-blocking exclusive OS-held lock on `fh` (auto-released by kernel on crash)."""
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        if os.fstat(fh.fileno()).st_size == 0:
            fh.write(b"\x00")
            fh.flush()
            fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise BlockingIOError("file lock already held") from exc
    else:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _release_file_lock(fh: Any) -> None:
    """Release an OS-held lock on `fh`."""
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


class FvfmWriter:
    """Streaming writer for FOLO `.fvfm` v1 directories (`meta.json` + `features.bin`)."""

    def __init__(
        self,
        output_dir: Path,
        *,
        model: str,
        license_name: str,
        grid_h: int,
        grid_w: int,
        channels: int,
        overwrite: bool = False,
    ) -> None:
        if grid_h < 1 or grid_w < 1 or channels < 1:
            raise ValueError(f"Invalid grid/channels: ({grid_h}, {grid_w}, {channels})")
        self.output_dir = Path(output_dir)
        self.model = model
        self.license_name = license_name
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.channels = int(channels)
        self.record_bytes = 4 + self.grid_h * self.grid_w * self.channels
        self.files: list[str] = []

        if self.output_dir.exists() and not self.output_dir.is_dir():
            raise ValueError(f"--output exists and is not a directory: {self.output_dir}")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._lock_path = self.output_dir / ".fvfm.lock"
        self._lock_fh: Any | None = None
        lock_fh = self._lock_path.open("a+b")
        try:
            _acquire_file_lock(lock_fh)
        except (BlockingIOError, OSError) as exc:
            lock_fh.close()
            raise FileExistsError(
                f"Output bank {self.output_dir} is locked by another extraction ({self._lock_path})"
            ) from exc
        self._lock_fh = lock_fh
        try:
            if not overwrite and (
                (self.output_dir / "meta.json").exists()
                or (self.output_dir / "features.bin").exists()
            ):
                raise FileExistsError(
                    f"Output bank already exists in {self.output_dir}; pass --overwrite to replace it"
                )
            token = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
            self._bin_tmp = self.output_dir / f".features.bin.{token}.tmp"
            self._meta_tmp = self.output_dir / f".meta.json.{token}.tmp"
            self._fh = self._bin_tmp.open("wb")
            self._closed = False
        except BaseException:
            self._release_lock()
            raise

    def _release_lock(self) -> None:
        if self._lock_fh is not None:
            fh = self._lock_fh
            self._lock_fh = None
            _release_file_lock(fh)
            try:
                fh.close()
            except OSError:
                pass

    def write(self, entry_name: str, feat_hwc: np.ndarray, *, normalize_tokens: bool = True) -> None:
        if self._closed:
            raise RuntimeError("FvfmWriter is already closed")
        expected_shape = (self.grid_h, self.grid_w, self.channels)
        if tuple(feat_hwc.shape) != expected_shape:
            raise ValueError(f"Feature shape {feat_hwc.shape} != expected {expected_shape}")
        rec = encode_fvfm_record(feat_hwc, normalize_tokens=normalize_tokens)
        assert len(rec) == self.record_bytes
        self._fh.write(rec)
        self.files.append(entry_name)

    def finish(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("FvfmWriter is already finished")
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._fh.close()
        self._closed = True

        meta = {
            "version": 1,
            "model": self.model,
            "license": self.license_name,
            "grid_h": self.grid_h,
            "grid_w": self.grid_w,
            "channels": self.channels,
            "dtype": "i8",
            "layout": "hwc",
            "count": len(self.files),
            "record_bytes": self.record_bytes,
            "files": self.files,
        }
        self._meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
        try:
            # Remove any existing meta.json before replacing features.bin so an interruption
            # mid-overwrite cannot leave new features paired with an old file list.
            (self.output_dir / "meta.json").unlink(missing_ok=True)
            os.replace(self._bin_tmp, self.output_dir / "features.bin")
            os.replace(self._meta_tmp, self.output_dir / "meta.json")
        finally:
            self._release_lock()
        return meta

    def abort(self) -> None:
        if not self._closed:
            self._fh.close()
            self._closed = True
        for p in (self._bin_tmp, self._meta_tmp):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        self._release_lock()


def read_fvfm_record(bank_dir: Path, slot: int) -> np.ndarray:
    """Read and dequantize one slot from an on-disk `.fvfm` v1 directory (for verification/tests)."""
    meta = json.loads((Path(bank_dir) / "meta.json").read_text(encoding="utf-8"))
    if meta.get("version") != 1 or meta.get("dtype") != "i8" or meta.get("layout") != "hwc":
        raise ValueError(f"Unsupported .fvfm metadata in {bank_dir}")
    count = int(meta["count"])
    if not (0 <= slot < count):
        raise IndexError(f"Slot {slot} out of range [0, {count})")
    rec_bytes = int(meta["record_bytes"])
    with (Path(bank_dir) / "features.bin").open("rb") as f:
        f.seek(slot * rec_bytes)
        buf = f.read(rec_bytes)
    return decode_fvfm_record(buf, int(meta["grid_h"]), int(meta["grid_w"]), int(meta["channels"]))


class _ImageDataset:
    """Picklable map-style image dataset for `torch.utils.data.DataLoader` (`workers > 0` safe on Windows/macOS)."""

    def __init__(self, entries: list[tuple[str, Path]], input_size: int) -> None:
        self.entries = entries
        self.input_size = int(input_size)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> tuple[str, Any]:
        import torch

        rel, path = self.entries[idx]
        arr = _load_resized_rgb(path, self.input_size)
        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        return rel, tensor


def _load_resized_rgb(path: Path, input_size: int) -> np.ndarray:
    """Decode and direct-resize an image matching `folo-data::decode_with_path` EXIF semantics."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        # Match `folo-data::decode_with_path`, which applies EXIF orientation to JPEGs only.
        if im.format == "JPEG":
            im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        # Direct full-frame resize (no center crop, no letterbox) to match folo-data `(u, v)` alignment.
        im = im.resize((input_size, input_size), Image.BICUBIC)
        arr = np.array(im, dtype=np.uint8, copy=True)
    return np.ascontiguousarray(arr)


def validate_extract_args(args: argparse.Namespace) -> None:
    """Validate extraction CLI dimensions and loader bounds before loading pretrained weights."""
    if args.input_size < 1:
        raise ValueError(f"--input-size must be >= 1, got {args.input_size}")
    if args.grid_h < 1 or args.grid_w < 1:
        raise ValueError(f"--grid-h and --grid-w must be >= 1, got {args.grid_h}x{args.grid_w}")
    if args.channels < 1:
        raise ValueError(f"--channels must be >= 1, got {args.channels}")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.workers < 0:
        raise ValueError(f"--workers must be >= 0, got {args.workers}")
    if args.limit is not None and args.limit < 1:
        raise ValueError(f"--limit must be >= 1, got {args.limit}")


def _extract_with_timm(args: argparse.Namespace) -> dict[str, Any]:
    """Run batched DINOv2 extraction via PyTorch + timm and write the `.fvfm` bank."""
    validate_extract_args(args)
    try:
        import timm
        import torch
        import torch.nn.functional as F
        from PIL import Image as _Image  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Extraction requires PyTorch, timm, and Pillow (`pip install torch timm pillow numpy`)."
        ) from exc

    val_stems = load_val_blocklist(args.val_annotations, args.val_images_dir)
    entries = discover_images(
        args.images_dir,
        recursive=args.recursive,
        allow_val=args.allow_val,
        val_stems=val_stems,
        limit=args.limit,
    )

    device_str = args.device
    if device_str == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    model = timm.create_model(
        args.model,
        pretrained=True,
        num_classes=0,
        img_size=args.input_size,
        dynamic_img_size=True,
    )
    model.eval().to(device)

    patch_embed = getattr(model, "patch_embed", None)
    patch_size = getattr(patch_embed, "patch_size", (14, 14))
    patch_h, patch_w = (int(patch_size[0]), int(patch_size[1])) if isinstance(patch_size, (tuple, list)) else (int(patch_size), int(patch_size))
    if args.input_size % patch_h != 0 or args.input_size % patch_w != 0:
        raise ValueError(
            f"--input-size {args.input_size} must be divisible by patch size ({patch_h}, {patch_w})"
        )
    grid_in_h = args.input_size // patch_h
    grid_in_w = args.input_size // patch_w
    num_prefix = int(getattr(model, "num_prefix_tokens", 1))
    model_dim = int(getattr(model, "num_features", getattr(model, "embed_dim", 1024)))

    if args.channels > model_dim:
        raise ValueError(f"--channels {args.channels} exceeds model feature dim {model_dim}")

    proj_t: torch.Tensor | None = None
    if args.proj_matrix is not None:
        proj_np = np.asarray(np.load(args.proj_matrix), dtype=np.float32)
        if proj_np.shape != (model_dim, args.channels):
            raise ValueError(
                f"--proj-matrix shape {proj_np.shape} != expected ({model_dim}, {args.channels})"
            )
        proj_t = torch.from_numpy(proj_np).to(device=device, dtype=torch.float32)
    elif args.channels < model_dim:
        proj_np = make_ortho_projection(model_dim, args.channels, seed=args.proj_seed)
        proj_t = torch.from_numpy(proj_np).to(device=device, dtype=torch.float32)

    data_cfg = timm.data.resolve_model_data_config(model)
    mean = torch.tensor(data_cfg.get("mean", (0.485, 0.456, 0.406)), dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(data_cfg.get("std", (0.229, 0.224, 0.225)), dtype=torch.float32, device=device).view(1, 3, 1, 1)

    loader = torch.utils.data.DataLoader(
        _ImageDataset(entries, args.input_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    autocast_dtype = None
    if device.type == "cuda":
        if args.precision == "bf16":
            autocast_dtype = torch.bfloat16
        elif args.precision == "fp16":
            autocast_dtype = torch.float16

    writer = FvfmWriter(
        args.output,
        model=args.model,
        license_name=args.license,
        grid_h=args.grid_h,
        grid_w=args.grid_w,
        channels=args.channels,
        overwrite=args.overwrite,
    )
    t0 = time.perf_counter()
    done = 0
    try:
        with torch.inference_mode():
            for rels, imgs_u8 in loader:
                x = imgs_u8.to(device=device, non_blocking=True).to(torch.float32).div_(255.0)
                x = (x - mean) / std
                if autocast_dtype is not None:
                    with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                        tokens = model.forward_features(x)
                else:
                    tokens = model.forward_features(x)

                # Strip CLS + register prefix tokens and reshape spatial patch tokens `[B, Hp, Wp, D]`.
                patch_tokens = tokens[:, num_prefix:, :].to(torch.float32)
                if patch_tokens.shape[1] != grid_in_h * grid_in_w:
                    raise RuntimeError(
                        f"Unexpected spatial token count {patch_tokens.shape[1]} "
                        f"(expected {grid_in_h}*{grid_in_w} after stripping {num_prefix} prefix tokens)"
                    )
                if proj_t is not None:
                    patch_tokens = patch_tokens @ proj_t
                # L2-normalize before spatial interpolation so outlier tokens cannot dominate bilinear weights.
                patch_tokens = F.normalize(patch_tokens, p=2, dim=-1, eps=1e-6)
                b = patch_tokens.shape[0]
                feat_nchw = patch_tokens.view(b, grid_in_h, grid_in_w, args.channels).permute(0, 3, 1, 2)
                if (grid_in_h, grid_in_w) != (args.grid_h, args.grid_w):
                    feat_nchw = F.interpolate(
                        feat_nchw,
                        size=(args.grid_h, args.grid_w),
                        mode="bilinear",
                        align_corners=False,
                    )
                feat_nhwc = feat_nchw.permute(0, 2, 3, 1).contiguous().cpu().numpy()
                for rel, hw_c in zip(rels, feat_nhwc):
                    writer.write(str(rel), hw_c, normalize_tokens=True)
                done += len(rels)
                if done == len(entries) or done % max(args.batch_size * 10, 1) < len(rels):
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    print(
                        f"[extract_vfm] {done}/{len(entries)} ({done / elapsed:.1f} img/s)",
                        file=sys.stderr,
                    )
        return writer.finish()
    except BaseException:
        writer.abort()
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images-dir", type=Path, required=True, help="folder of training/unlabeled images")
    p.add_argument("--output", type=Path, required=True, help="destination `.fvfm` bank directory")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"timm model id (default: {DEFAULT_MODEL})")
    p.add_argument("--license", type=str, default=DEFAULT_LICENSE, help=f"license string stored in meta.json (default: {DEFAULT_LICENSE})")
    p.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE, help="square ViT input resolution (default: 518 = 37*14)")
    p.add_argument("--grid-h", type=int, default=DEFAULT_GRID_H, help="stored spatial grid height (default: 20)")
    p.add_argument("--grid-w", type=int, default=DEFAULT_GRID_W, help="stored spatial grid width (default: 20)")
    p.add_argument("--channels", type=int, default=DEFAULT_CHANNELS, help="stored feature channels (default: 384; <= model dim)")
    p.add_argument("--proj-seed", type=int, default=DEFAULT_PROJ_SEED, help="seed for deterministic orthonormal projection when channels < model dim")
    p.add_argument("--proj-matrix", type=Path, default=None, help="optional `.npy` `[model_dim, channels]` projection matrix overriding `--proj-seed`")
    p.add_argument("--batch-size", type=int, default=32, help="extraction batch size (default: 32)")
    p.add_argument("--workers", type=int, default=4, help="DataLoader image decode workers (default: 4)")
    p.add_argument("--device", type=str, default="auto", help="torch device: auto, cuda, cpu")
    p.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16", help="CUDA autocast precision (default: bf16)")
    p.add_argument("--recursive", action="store_true", help="recurse into subdirectories and record relative POSIX paths")
    p.add_argument("--val-annotations", type=Path, default=None, help="optional COCO val JSON whose image stems are refused")
    p.add_argument("--val-images-dir", type=Path, default=None, help="optional val image dir whose stems are refused")
    p.add_argument("--allow-val", action="store_true", help="override the zero-val2017 guard (only for non-COCO datasets)")
    p.add_argument("--overwrite", action="store_true", help="overwrite existing meta.json / features.bin in --output")
    p.add_argument("--limit", type=int, default=None, help="optional cap on image count (for smoke runs)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    meta = _extract_with_timm(args)
    print(
        f"wrote {meta['count']} records ({meta['grid_h']}x{meta['grid_w']}x{meta['channels']} i8, "
        f"{meta['record_bytes']} B/record) to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
