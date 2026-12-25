"""Turn a calibrated LUT1 model into a fine-tuning initializer with the same fused maps."""

import argparse
import struct
import json
from pathlib import Path
import numpy as np

EPS = 2**-10
STRIPS = ("w1x1", "w1x3", "w3x1")


def read(path):
    data = path.read_bytes()
    start = 8 + struct.unpack_from("<Q", data)[0]
    h = json.loads(data[8:start])
    md = h.pop("__metadata__")
    out = {}
    for name, info in h.items():
        a, b = info["data_offsets"]
        dtype = {"F16": "<f2", "F32": "<f4", "U8": "u1"}[info["dtype"]]
        out[name] = np.frombuffer(data[start + a : start + b], dtype).reshape(
            info["shape"]
        )
    return md, out


def write(path, md, out):
    head = {"__metadata__": md}
    body = bytearray()
    for name in sorted(out, key=lambda n: (out[n].dtype.itemsize == 1, n)):
        value = out[name]
        assert value.dtype in (np.float16, np.uint8), name
        head[name] = {
            "dtype": "F16" if value.dtype.itemsize == 2 else "U8",
            "shape": list(value.shape),
            "data_offsets": [len(body), len(body) + value.nbytes],
        }
        body.extend(value.tobytes())
    buf = json.dumps(head, ensure_ascii=False, separators=(",", ":")).encode()
    buf += b" " * (-len(buf) % 8)
    with path.open("xb") as f:
        f.write(struct.pack("<Q", len(buf)))
        f.write(buf)
        f.write(body)


def bn(bias, gamma, beta):
    # Use a dyadic epsilon, so the decoder in binary32 can fold each
    # channel with an exactly unit multiplier.
    rv = np.arange(1, 0x7C00, dtype="<u2").view("<f2").astype("f")
    g = np.sqrt(rv + EPS)
    ok = g == g.astype("<f2")
    g, rv = g[ok], rv[ok]
    ix = abs(g - abs(gamma[:, None])).argmin(axis=1)
    g = g[ix]
    rv = rv[ix]
    b = bias.astype("f")
    mean = np.zeros_like(b)
    target = beta - b
    # For each possible half ULP round either end of the translation.
    # The candidate must survive both the cast and the subtraction.
    for u in np.exp2(np.arange(-24, 6, dtype="f")):
        for m in (np.rint(target / u) * u, np.rint(beta / u) * u - b):
            t = m + b
            take = (
                (m == m.astype("<f2"))
                & (t == t.astype("<f2"))
                & (t - m == b)
                & (abs(target - m) < abs(target - mean))
            )
            mean[take] = m[take]
    y = [x.astype("<f2") for x in (g, mean + b, mean, rv)]
    g, be, mu, v = [x.astype("f") for x in y]
    assert (g / np.sqrt(v + EPS) == 1).all() and (be - mu == b).all()
    return y


def model_config(header):
    # ModelConfig fills these when reading older files. Re-export can write
    # them explicitly or omit default-valued fields again.
    cfg = {
        "bn_eps": 1e-3,
        "bn_momentum": 0.03,
        "dfl_margin": 0,
        "compact_box": False,
        "iou_head": None,
        "spd_stem": None,
        "plus": None,
        "fullpad": None,
        "mal_bias_prior": None,
        "fdr_loops": None,
        "mhc_neck": None,
        "wide_p5": None,
        "spatial_pe": None,
        "area_attn": None,
        "aifi_layers": None,
        "fdr_cls_ctx": None,
    }
    cfg.update(json.loads(header["folo.config"]))
    return cfg


def initialize(args):
    md, packed = read(args.packed)
    source, raw = read(args.source)
    for header in (md, source):
        if (
            header["folo.kind"] != "weights"
            or header.get("folo.task", "detect") != "detect"
        ):
            raise ValueError("expected detector weights without training state")
    if (
        md.get("folo.packing") != "lut1"
        or md.get("folo.fused") != "true"
        or md["folo.dtype"] != "F16"
    ):
        raise ValueError("expected fused LUT1 detector as first argument")
    if (
        source.get("folo.dtype", "F32") != "F32"
        or source.get("folo.fused", "false") != "false"
    ):
        raise ValueError("expected original unfused F32 weights as second argument")
    del md["folo.fused"]
    if model_config(source) != model_config(md):
        raise ValueError("mismatched folo.config")
    if json.loads(source["folo.classes"]) != json.loads(md["folo.classes"]):
        raise ValueError("mismatched folo.classes")
    cfg = json.loads(md["folo.config"])
    cfg["bn_eps"] = EPS
    md["folo.config"] = json.dumps(cfg, separators=(",", ":"))
    md["folo.packing"] = "lut1-init"
    dst = {}
    for k, value in packed.items():
        if k.endswith(".conv.bias") and k[: -len("conv.bias")] + "bn.weight" in raw:
            p = k[: -len("conv.bias")]
            conv = p + "conv.weight"
            if p + "w3x3" in raw:
                dst[p + "w3x3"] = packed[conv]
                for short in STRIPS:
                    dst[p + short] = np.empty(0, dtype="u1")
                if p + "gamma_id" in raw:
                    dst[p + "gamma_id"] = np.zeros_like(value)
            else:
                dst[conv] = packed[conv]
            w, b, mu, v = bn(value, raw[p + "bn.weight"], raw[p + "bn.bias"])
            for name, x in zip(
                ("weight", "bias", "running_mean", "running_var"), (w, b, mu, v)
            ):
                dst[p + "bn." + name] = x
        elif (
            k.endswith(".conv.weight") and k[: -len("conv.weight")] + "bn.weight" in raw
        ):
            continue
        else:
            if k not in raw:
                raise ValueError(f"unexpected weight {k}")
            dst[k] = value
    if dst.keys() != raw.keys():
        raise ValueError(f"mismatched weight names {set(dst) ^ set(raw)}")
    for k, v in dst.items():
        shape = v.shape
        if v.dtype == np.uint8:
            if v.size:
                shape = tuple(x for x in struct.unpack_from("<IIII", v, 4) if x)
            else:
                assert k.endswith(STRIPS)
                continue
        if shape != raw[k].shape:
            raise ValueError(f"mismatched shape for {k}")
    write(args.dest, md, dst)
    print(args.packed.stat().st_size, "to", args.dest.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("packed", "source", "dest"):
        p.add_argument(name, type=Path)
    initialize(p.parse_args())
