"""Safetensors codec and wrapper for per-layer LUT1 and its nonuniform bit stream."""

from __future__ import annotations

import json, struct
from pathlib import Path
import numpy as np

ALLOWED_ARCHS = frozenset(f"{fam}-{scale}" for fam in ("folo", "folo2") for scale in ("n", "s", "m", "l", "x"))
DTYPE_TO_TAG = {np.dtype("<f2"): "F16", np.dtype("<f4"): "F32", np.dtype("u1"): "U8"}
TAG_TO_DTYPE = {"F16": "<f2", "F32": "<f4", "U8": "u1"}


def parse_safetensors_header(buf) -> tuple[int, dict, dict]:
    """Parse a safetensors buffer, returning `(data_start, metadata, tensor_headers)`."""
    start = 8 + struct.unpack_from("<Q", buf)[0]
    header = json.loads(bytes(buf[8:start]))
    meta = header.pop("__metadata__")
    return start, meta, header


def build_safetensors(meta: dict, entries: list[tuple[str, str, list[int], bytes]]) -> bytes:
    """Serialize `(name, dtype_tag, shape, raw_bytes)` entries into safetensors bytes."""
    header = {"__metadata__": meta}
    body = bytearray()
    for name, dtype_tag, shape, raw in entries:
        header[name] = {"dtype": dtype_tag, "shape": shape, "data_offsets": [len(body), len(body) + len(raw)]}
        body.extend(raw)
    js = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 8)
    return struct.pack("<Q", len(js)) + js + body


def write_safetensors(path: Path, meta: dict, tensors: dict[str, np.ndarray], *, key=None, exclusive: bool = False) -> None:
    """Stream a mapping of NumPy arrays (`F16`/`F32`/`U8`) into a safetensors file without buffering a full copy."""
    names = sorted(tensors, key=key)
    header: dict[str, object] = {"__metadata__": meta}
    offset = 0
    for name in names:
        arr = tensors[name]
        header[name] = {"dtype": DTYPE_TO_TAG[arr.dtype], "shape": list(arr.shape), "data_offsets": [offset, offset + arr.nbytes]}
        offset += arr.nbytes
    js = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 8)
    with path.open("xb" if exclusive else "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for name in names:
            arr = np.ascontiguousarray(tensors[name])
            if arr.nbytes:
                f.write(memoryview(arr.ravel()).cast("B"))


def is_depthwise(weight) -> bool:
    """True for depthwise 2-D convolution kernels of shape `[C, 1, kH, kW]`."""
    return weight.ndim == 4 and weight.shape[1] == 1


def nbits(name, weight, nano, lean=None) -> int:
    """Select LUT1 bit width (`3..=8`), or `16` to leave the tensor uncompressed in F16."""
    if weight.ndim not in (2, 4) or weight.size < 4096 or is_depthwise(weight) or name.startswith("head.fdr."):
        return 16
    if lean is not None:
        return lean[name]
    if nano:
        return 8 if weight.size <= 8192 else (6 if weight.size < 120000 else 5)
    if weight.size < 32768:
        return 8
    if weight.size < 65536 or name.startswith("head."):
        return 6
    return 5 if weight.size <= 128000 else 4


def encode(shape, desc) -> bytes:
    """Pack one LUT1 descriptor `(bits, book, scales, idx, raw)` into its binary payload."""
    bits, book, scales, idx, raw = desc
    group, spill = len(idx) // len(scales), (1 << bits) - len(book)
    if spill not in (0, 1) or len(shape) not in (2, 4):
        raise ValueError("invalid matrix or codebook")
    if not np.isfinite(book).all() or not np.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError("invalid LUT1 scale or codebook")
    dims = list(shape) + [0] * (4 - len(shape))
    assert len(idx) % group == 0 and int(np.prod(shape)) == len(idx)
    assert np.all((idx >= 0) & (idx < (1 << bits))) and (idx == len(book)).sum() == len(raw)
    codes = np.packbits((idx.astype("u1")[:, None] >> np.arange(bits, dtype="u1")) & 1, axis=None, bitorder="little")
    return struct.pack("<BBHIIII", bits, spill, group, *dims) + book.tobytes() + scales.tobytes() + codes.tobytes() + raw.tobytes()


def export(meta, weights, qstate, path: Path) -> None:
    """Write a LUT1 `.folo` file after verifying a bit-exact unpack round trip."""
    md = {k: v for k, v in meta.items() if k not in ("folo.metrics", "folo.created", "folo.nonfinite_streak")}
    md["folo.packing"] = "lut1"
    entries = []
    for k in sorted(weights, key=lambda key: (key in qstate, key)):
        w = weights[k]
        if k in qstate:
            d = encode(w.shape, qstate[k])
            entries.append((k, "U8", [len(d)], d))
        else:
            entries.append((k, "F16", list(w.shape), w.tobytes()))
    buf = build_safetensors(md, entries)
    decoded = unpack(buf)
    if decoded.keys() != weights.keys() or any(not np.array_equal(v.view("u2"), weights[k].view("u2")) for k, v in decoded.items()):
        raise ValueError("LUT1 round trip changed a weight")
    with path.open("xb") as out:
        out.write(buf)


def unpack(buf) -> dict[str, np.ndarray]:
    """Independent bit-stream check on the bytes about to be written."""
    h, md, hdr = parse_safetensors_header(buf)
    assert md["folo.packing"] == "lut1"
    f16 = lambda b: np.frombuffer(b, dtype="<f2")
    out = {}
    for k, s in hdr.items():
        a, b = s["data_offsets"]
        r = buf[h + a : h + b]
        if s["dtype"] == "F16":
            out[k] = f16(r).reshape(s["shape"])
            continue
        bits, spill, group, m, n, hk, wk = struct.unpack_from("<BBHIIII", r)
        dims = (m, n, hk, wk) if hk else (m, n)
        count, L = int(np.prod(dims)), (1 << bits) - spill
        i = 20 + 2 * L
        j = i + 2 * (count // group)
        end = j + (bits * count + 7) // 8
        book, scales = f16(r[20:i]).astype("f"), f16(r[i:j]).astype("f")
        idx = np.unpackbits(np.frombuffer(r[j:end], "u1"), bitorder="little")[: count * bits].reshape(count, bits) @ (1 << np.arange(bits, dtype="i"))
        q = (np.append(book, np.float32(0))[idx].reshape(-1, group) * scales[:, None]).astype("<f2").ravel()
        q[idx == L] = f16(r[end:])
        out[k] = q.reshape(dims)
    return out
