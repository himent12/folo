"""Safetensors wrapper for the per-layer LUT and its nonuniform bit stream."""

import json
import struct
import numpy as np

ALLOWED_ARCHS = frozenset(
    f"{fam}-{scale}" for fam in ("folo", "folo2") for scale in ("n", "s", "m", "l", "x")
)


def is_depthwise(weight):
    """True for depthwise 2-D convolution kernels of shape [C, 1, kH, kW]."""
    return weight.ndim == 4 and weight.shape[1] == 1


def nbits(name, weight, nano, lean=None):
    """Select LUT1 bit width (3..=8), or 16 to leave the tensor uncompressed in F16.

    Depthwise convolutions (e.g. backbone.hyper.pe, backbone.area_attn.pe), 1-D
    parameters (biases, LayerNorm, LayerScale gamma1/gamma2), iterative FDR head
    weights (head.fdr.*), and small matrices (< 4096 elements) stay in F16.
    """
    if (
        weight.ndim not in (2, 4)
        or weight.size < 4096
        or is_depthwise(weight)
        or name.startswith("head.fdr.")
    ):
        return 16
    if lean is not None:
        return lean[name]
    if nano:
        if weight.size <= 8192:
            return 8
        return 6 if weight.size < 120000 else 5
    if weight.size < 32768:
        return 8
    if weight.size < 65536 or name.startswith("head."):
        return 6
    return 5 if weight.size <= 128000 else 4


def encode(shape, desc):
    bits, book, scales, idx, raw = desc
    group = len(idx) // len(scales)
    spill = (1 << bits) - len(book)
    if spill not in (0, 1) or len(shape) not in (2, 4):
        raise ValueError("invalid matrix or codebook")
    if (
        not np.isfinite(book).all()
        or not np.isfinite(scales).all()
        or not (scales > 0).all()
    ):
        raise ValueError("invalid LUT1 scale or codebook")
    dims = list(shape) + [0] * (4 - len(shape))
    assert len(idx) % group == 0 and int(np.prod(shape)) == len(idx)
    assert np.all((idx >= 0) & (idx < (1 << bits)))
    assert (idx == len(book)).sum() == len(raw)
    shifts = np.arange(bits, dtype="u1")
    codes = np.packbits(
        (idx.astype("u1")[:, None] >> shifts) & 1, axis=None, bitorder="little"
    )
    return (
        struct.pack("<BBHIIII", bits, spill, group, *dims)
        + book.tobytes()
        + scales.tobytes()
        + codes.tobytes()
        + raw.tobytes()
    )


def export(meta, weights, qstate, path):
    md = meta.copy()
    for k in ("folo.metrics", "folo.created", "folo.nonfinite_streak"):
        md.pop(k, None)
    md["folo.packing"] = "lut1"
    header = {"__metadata__": md}
    payload = bytearray()
    for k in sorted(weights, key=lambda key: (key in qstate, key)):
        w = weights[k]
        if k in qstate:
            d = encode(w.shape, qstate[k])
            dt = "U8"
            s = [len(d)]
        else:
            d = w.tobytes()
            dt = "F16"
            s = list(w.shape)
        header[k] = {
            "dtype": dt,
            "shape": s,
            "data_offsets": [len(payload), len(payload) + len(d)],
        }
        payload.extend(d)
    js = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 8)
    buf = struct.pack("<Q", len(js)) + js + payload
    decoded = unpack(buf)
    if decoded.keys() != weights.keys() or any(
        not np.array_equal(v.view("u2"), weights[k].view("u2"))
        for k, v in decoded.items()
    ):
        raise ValueError("LUT1 round trip changed a weight")
    with path.open("xb") as out:
        out.write(buf)


def unpack(buf):
    """Independent bit-stream check on the bytes about to be written."""
    h = 8 + int.from_bytes(buf[:8], "little")
    hdr = json.loads(buf[8:h])
    assert hdr.pop("__metadata__")["folo.packing"] == "lut1"

    def f16(b):
        return np.frombuffer(b, dtype="<f2")

    out = {}
    for k, s in hdr.items():
        a, b = s["data_offsets"]
        r = buf[h + a : h + b]
        if s["dtype"] == "F16":
            out[k] = f16(r).reshape(s["shape"])
            continue
        bits, spill, group, m, n, hk, wk = struct.unpack_from("<BBHIIII", r)
        dims = (m, n, hk, wk) if hk else (m, n)
        count = int(np.prod(dims))
        L = (1 << bits) - spill
        i = 20 + 2 * L
        book = f16(r[20:i]).astype("f")
        j = i + 2 * (count // group)
        scales = f16(r[i:j]).astype("f")
        end = j + (bits * count + 7) // 8
        idx = np.unpackbits(np.frombuffer(r[j:end], "u1"), bitorder="little")[
            : count * bits
        ].reshape(count, bits) @ (1 << np.arange(bits, dtype="i"))
        q = (
            (np.append(book, np.float32(0))[idx].reshape(-1, group) * scales[:, None])
            .astype("<f2")
            .ravel()
        )
        q[idx == L] = f16(r[end:])
        out[k] = q.reshape(dims)
    return out
