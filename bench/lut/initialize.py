"""Turn a calibrated LUT1 model into a fine-tuning initializer with the same fused maps."""

from __future__ import annotations

import argparse, json, struct, sys
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import packing  # noqa: E402

EPS = 2**-10
STRIPS = ("w1x1", "w1x3", "w3x1")


def read(path: Path):
    data = path.read_bytes()
    start, md, header = packing.parse_safetensors_header(data)
    return md, {name: np.frombuffer(data[start + info["data_offsets"][0] : start + info["data_offsets"][1]],
                                    packing.TAG_TO_DTYPE[info["dtype"]]).reshape(info["shape"])
                for name, info in header.items()}


def write(path: Path, md: dict, out: dict[str, np.ndarray]):
    for name, value in out.items():
        assert value.dtype in (np.float16, np.uint8), name
    packing.write_safetensors(path, md, out, key=lambda n: (out[n].dtype.itemsize == 1, n), exclusive=True)


def bn(bias, gamma, beta):
    rv = np.arange(1, 0x7C00, dtype="<u2").view("<f2").astype("f")
    g = np.sqrt(rv + EPS)
    ok = g == g.astype("<f2")
    g, rv = g[ok], rv[ok]
    ix = abs(g - abs(gamma[:, None])).argmin(axis=1)
    g, rv, b = g[ix], rv[ix], bias.astype("f")
    mean, target = np.zeros_like(b), beta - b
    for u in np.exp2(np.arange(-24, 6, dtype="f")):
        for m in (np.rint(target / u) * u, np.rint(beta / u) * u - b):
            t = m + b
            take = (m == m.astype("<f2")) & (t == t.astype("<f2")) & (t - m == b) & (abs(target - m) < abs(target - mean))
            mean[take] = m[take]
    y = [x.astype("<f2") for x in (g, mean + b, mean, rv)]
    g, be, mu, v = (x.astype("f") for x in y)
    assert (g / np.sqrt(v + EPS) == 1).all() and (be - mu == b).all()
    return y


def model_config(header):
    cfg = {
        "bn_eps": 1e-3, "bn_momentum": 0.03, "dfl_margin": 0, "compact_box": False,
        **dict.fromkeys(("iou_head", "spd_stem", "plus", "fullpad", "mal_bias_prior", "fdr_loops",
                         "mhc_neck", "wide_p5", "spatial_pe", "area_attn", "aifi_layers", "fdr_cls_ctx"), None),
    }
    cfg.update(json.loads(header["folo.config"]))
    return cfg


def initialize(args):
    md, packed = read(args.packed)
    source, raw = read(args.source)
    for header in (md, source):
        if header["folo.kind"] != "weights" or header.get("folo.task", "detect") != "detect":
            raise ValueError("expected detector weights without training state")
    if md.get("folo.packing") != "lut1" or md.get("folo.fused") != "true" or md["folo.dtype"] != "F16":
        raise ValueError("expected fused LUT1 detector as first argument")
    if source.get("folo.dtype", "F32") != "F32" or source.get("folo.fused", "false") != "false":
        raise ValueError("expected original unfused F32 weights as second argument")
    del md["folo.fused"]
    if model_config(source) != model_config(md):
        raise ValueError("mismatched folo.config")
    if json.loads(source["folo.classes"]) != json.loads(md["folo.classes"]):
        raise ValueError("mismatched folo.classes")
    cfg = json.loads(md["folo.config"])
    cfg["bn_eps"] = EPS
    md["folo.config"], md["folo.packing"] = json.dumps(cfg, separators=(",", ":")), "lut1-init"
    dst = {}
    for k, value in packed.items():
        if k.endswith(".conv.bias") and (p := k[: -len("conv.bias")]) + "bn.weight" in raw:
            conv = p + "conv.weight"
            if p + "w3x3" in raw:
                dst[p + "w3x3"] = packed[conv]
                for short in STRIPS:
                    dst[p + short] = np.empty(0, dtype="u1")
                if p + "gamma_id" in raw:
                    dst[p + "gamma_id"] = np.zeros_like(value)
            else:
                dst[conv] = packed[conv]
            for name, x in zip(("weight", "bias", "running_mean", "running_var"), bn(value, raw[p + "bn.weight"], raw[p + "bn.bias"])):
                dst[p + "bn." + name] = x
        elif k.endswith(".conv.weight") and k[: -len("conv.weight")] + "bn.weight" in raw:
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
