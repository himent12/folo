"""Calibrate mixed-bit LUT1 storage for one fused FOLO detector on a CUDA GPU.

Use the patch dump from the same F16 weights. Calibration uses only
unlabeled activation samples. See README.md.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

import packing

# Default per-block CUDA shared memory is 48 KiB (49,152 bytes) with zero opt-in
# extended smem. The kernel stores `width` gradient floats plus 1 broadcast float
# (`sm[width]`) in dynamic shared memory (0 static smem), so K <= 12287 fits cleanly
# inside 48 KiB — covering Frontier `folo2-x` (K=8640) and legacy `folo2-x` (K=11520).
MAX_SMEM_K = 12287

_KERNEL = None


def _cupy():
    import cupy as cp

    return cp


def _ndtri(x):
    try:
        from scipy.special import ndtri

        return ndtri(x)
    except ModuleNotFoundError:
        norm = statistics.NormalDist()
        return np.array([norm.inv_cdf(float(p)) for p in x], dtype=np.float32)


def load(path, observations):
    buf = bytearray(path.read_bytes())
    expected = (observations / "source.sha256").read_text(encoding="ascii").strip()
    if hashlib.sha256(buf).hexdigest() != expected:
        raise ValueError("calibration patches came from a different checkpoint")
    start = 8 + int.from_bytes(buf[:8], "little")
    header = json.loads(buf[8:start])
    meta = header.pop("__metadata__")
    cfg = json.loads(meta["folo.config"])
    if (
        meta.get("folo.task", "detect") != "detect"
        or meta.get("folo.fused") != "true"
        or meta.get("folo.dtype") != "F16"
        or meta.get("folo.kind") != "weights"
        or "folo.packing" in meta
        or "folo.quant" in meta
        or meta["folo.imgsz"] != "640"
        or cfg["head"] != "o2m"
        or cfg["num_classes"] != 80
        or meta["folo.arch"] not in packing.ALLOWED_ARCHS
    ):
        raise ValueError(
            "use ordinary fused F16 COCO weights for FOLO or FOLO2 at 640"
        )
    weights = {}
    prev = 0
    for key, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        if (
            info["dtype"] != "F16"
            or not key.isascii()
            or any(not p.isidentifier() and not p.isdecimal() for p in key.split("."))
        ):
            raise ValueError(f"unexpected weight {key!r}")
        a, b = info["data_offsets"]
        if a != prev or b < a or start + b > len(buf) or (b - a) % 2:
            raise ValueError(f"invalid offsets for {key}")
        prev = b
        arr = np.frombuffer(
            buf, offset=start + a, dtype="<f2", count=(b - a) // 2
        ).reshape(info["shape"])
        if not np.isfinite(arr).all():
            raise ValueError(f"non-finite input {key}")
        weights[key] = arr
    if start + prev != len(buf):
        raise ValueError("extra or missing data")
    return meta, weights


nbits = packing.nbits


# Each block owns one output filter. One lane chooses a replacement code,
# then the block updates the coupled residual gradient for all other taps.
def _adjust_kernel():
    global _KERNEL
    if _KERNEL is None:
        cp = _cupy()
        _KERNEL = cp.RawKernel(
            r"""
#include <cuda_fp16.h>
extern "C" __global__ void adjust(const float *H, float *Q, const float *g,
  const float *scale,const float *book, int *codes,const int *perm,int width,int group,int last,int rev) {
 extern __shared__ float sm[];
 int i=blockIdx.x*width, lane=threadIdx.x;
 for(int j=lane;j<width;j+=blockDim.x)sm[j]=g[i+j];
 __syncthreads();
 for(int k=0;k<width;k++){
    int j=perm[rev?width-1-k:k];
    if(!lane){
      int code=codes[i+j];
      float d=0.f;
      if (code<=last) {
       float c=scale[(i+j)/group];
       float old=Q[i+j];
       float tgt=old+sm[j]/H[j*width+j];
       int a=0,b=last;
       while(a<b){
         int m=(a+b)>>1;
         if(2.f*tgt>c*(book[m]+book[m+1]))a=m+1;
         else b=m;
       }
       if(code!=a){
         float z=__half2float(__float2half_rn(c*book[a]));
         if(fabsf(tgt-z)<fabsf(tgt-old)){
           d=z-old;
           codes[i+j]=a;Q[i+j]=z;
         }
       }
      }
      sm[width]=d;
    }
    __syncthreads();
    float delta=sm[width];
    if(delta!=0.f){
       for(int t=lane;t<width;t+=blockDim.x){
         sm[t]-=delta*H[j*width+t];
       }
    }
    __syncthreads();
 }
}""",
            "adjust",
        )
    return _KERNEL


def hstats(path, n):
    cp = _cupy()
    if path.stat().st_size % (2 * n):
        raise ValueError(f"incomplete sample in {path}")
    a = np.fromfile(path, "<f2").reshape(-1, n)
    if len(a) == 0 or not np.isfinite(a).all():
        raise ValueError(f"invalid samples in {path}")
    x = cp.array(a, dtype=cp.float32)
    mean = x.mean(0)
    x -= mean
    H = (x.T @ x) / x.shape[0]
    return H, mean


def solve(w, bits, hpath):
    gs, init, frac, tune = 128, 10, 0.008, 6
    W = w.reshape(len(w), -1).astype("f")
    M, K = W.shape
    if hpath is not None and K > MAX_SMEM_K:
        print(
            f"warning: kernel width K={K} exceeds 48 KiB shared gradient buffer "
            f"(max K={MAX_SMEM_K}); falling back to weight-only LUT1 fit",
            file=sys.stderr,
            flush=True,
        )
        hpath = None
    gs = next(t for t in range(min(gs, K), 0, -1) if K % t == 0)
    x = W.reshape(-1, gs)
    # Retain an exact residual for exceptional taps. The last code is reserved.
    spill = bits <= 5 and frac > 0
    L = (1 << bits) - int(spill)
    sig = np.sqrt((x * x).mean(1, keepdims=True)).clip(min=1e-7)
    z = x / sig
    if spill:
        # Reserve exact values for the largest standardized magnitudes across this layer.
        cut = np.quantile(abs(z), 1.0 - frac)
        rare = abs(z) > cut
        z[rare] = 0.0
        sig = np.sqrt(np.mean(np.where(rare, 0, x * x), 1, keepdims=True)).clip(
            min=1e-7
        )
    else:
        rare = np.zeros_like(x, dtype=bool)
    initbook = _ndtri((np.arange(L, dtype=np.float32) + 0.5) / L) * (
        1.50 if L <= 32 else 1.90
    )
    book = initbook.copy()
    for it in range(init):
        z = x / sig
        idx = np.searchsorted((book[:-1] + book[1:]) * 0.5, z)
        idx[rare] = L
        c = np.bincount(idx.ravel(), minlength=L + 1)[:L]
        cent = np.bincount(idx.ravel(), weights=z.ravel(), minlength=L + 1)[:L]
        book = np.where(c > 0, cent / np.maximum(c, 1), book).astype("<f2").astype("f")
        if not np.all(np.diff(book) >= 0.0):
            book = np.sort(book)
            idx = np.searchsorted((book[:-1] + book[1:]) * 0.5, z)
            idx[rare] = L
        y = np.append(book, np.float32(0.0))[idx]
        sig = (
            (
                (x * y).sum(1, keepdims=True)
                / (y * y).sum(1, keepdims=True).clip(min=1e-12)
            )
            .clip(min=1e-7)
            .astype("<f2")
            .astype("f")
        )
    if not np.all(np.diff(book) >= 0.0):
        raise ValueError("nonmonotone codebook")
    idx = np.searchsorted((book[:-1] + book[1:]) * 0.5, x / sig).astype("i")
    idx[rare] = L
    q = (
        np.where(rare, x, np.append(book, np.float32(0.0))[idx] * sig)
        .astype("<f2")
        .astype("f")
    )
    e0 = e1 = 0
    bias = np.zeros(M, "f")
    if hpath is not None:
        cp = _cupy()
        code = _adjust_kernel()
        W_g = cp.asarray(W)
        Q = cp.asarray(q.reshape(M, K))
        S = cp.asarray(sig)
        indices = cp.asarray(idx)
        B = cp.asarray(np.append(book, np.float32(0.0)))
        H, mu = hstats(hpath, K)
        diag = cp.diag(H).copy()
        order = cp.argsort(-diag).astype("i")
        H.ravel()[:: K + 1] += 0.013 * diag.mean() + 0.0000001
        levels = K // gs

        def err():
            diff = W_g - Q
            return (
                float(((diff @ H) * diff).sum() / ((W_g @ H) * W_g).sum().clip(min=1e-12))
                ** 0.5
            )

        e0 = err()
        # Propose a block-diagonal step for the scales. Accept it per output only
        # when the full damped covariance predicts an improvement.
        if tune:
            p = cp.arange(levels)[:, None] * gs + cp.arange(gs)[None, :]
            HH = H[p[:, :, None], p[:, None, :]]
            for it in range(tune):
                g = (W_g - Q) @ H
                code(
                    (M,),
                    (128,),
                    (
                        H,
                        Q,
                        g,
                        S,
                        B,
                        indices,
                        order,
                        np.int32(K),
                        np.int32(gs),
                        np.int32(L - 1),
                        np.int32(it % 2),
                    ),
                    shared_mem=4 * (K + 1),
                )
                if it + 1 == tune:
                    break
                g = (W_g - Q) @ H
                C = B[indices].reshape(M, levels, gs).transpose(1, 0, 2).copy()
                HC = (C @ HH).transpose(1, 0, 2).reshape(-1, gs)
                y = C.transpose(1, 0, 2).reshape(-1, gs)
                diff = (g.reshape(-1, gs) * y).sum(1, keepdims=True) / (HC * y).sum(
                    1, keepdims=True
                ).clip(min=1e-12)
                S2 = (S + diff * 0.8).clip(min=1e-7).astype("e").astype("f")
                Q2 = (
                    cp.where(indices == L, W_g.reshape(-1, gs), y * S2)
                    .reshape(M, K)
                    .astype("e")
                    .astype("f")
                )
                D = Q2 - Q
                select = (D * (D @ H - 2 * g)).sum(1) < 0
                Q = cp.where(select[:, None], Q2, Q)
                S = cp.where(
                    select[:, None, None],
                    S2.reshape(M, levels, 1),
                    S.reshape(M, levels, 1),
                ).reshape(-1, 1)
        e1 = err()
        bias = cp.asnumpy((W_g - Q) @ mu)
        out = cp.asnumpy(Q).reshape(w.shape).astype("<f2")
        ss = cp.asnumpy(S).ravel().astype("<f2")
        ii = cp.asnumpy(indices).reshape(-1)
    else:
        out = q.reshape(w.shape).astype("<f2")
        ss = sig.ravel().astype("<f2")
        ii = idx.reshape(-1)
    rr = x[rare].astype("<f2")
    return out, bias, e0, e1, (bits, book.astype("<f2"), ss, ii, rr)


def fit(src, observations, dest, lean=False):
    start = time.monotonic()
    meta, weights = load(src, observations)
    nano = meta["folo.arch"] == "folo-n"
    plan = None
    if lean:
        if meta["folo.arch"] not in ("folo-n", "folo2-s"):
            raise ValueError("--lean is only defined for compact FOLO-n and FOLO2-s")
        if nano and not json.loads(meta["folo.config"]).get("compact_box"):
            raise ValueError("--lean requires the compact box head for FOLO-n")
        name = "nano.json" if nano else "lean.json"
        plan = json.loads(Path(__file__).with_name(name).read_text())
        expected = {
            k
            for k, v in weights.items()
            if v.ndim in (2, 4)
            and v.size >= 4096
            and not packing.is_depthwise(v)
            and not k.startswith("head.fdr.")
        }
        if plan.keys() != expected or any(b not in range(3, 9) for b in plan.values()):
            raise ValueError(f"weight layout or bit count disagrees with {name}")
    state = {}
    for k, v in weights.items():
        bits = nbits(k, v, nano, plan)
        if bits == 16:
            continue
        if not k.endswith(".weight"):
            raise ValueError(f"unexpected matrix {k}")
        name = k.removesuffix(".weight").removesuffix(".conv")
        # Require observations for every packed 4-D convolution; use captured
        # observations for 2-D linear layers (e.g. AIFI) when present, else weight-only.
        cand = observations / (name + ".x")
        path = cand if (v.ndim == 4 or cand.exists()) else None
        q, db, initial, final, desc = solve(v, bits, path)
        if not np.isfinite(q).all() or not np.isfinite(db).all():
            raise ValueError(f"non-finite result for {k}")
        bias = k.removesuffix("weight") + "bias"
        if bias in weights:
            weights[bias][:] = weights[bias].astype("f") + db
            if not np.isfinite(weights[bias]).all():
                raise ValueError(f"bias overflow in {k}")
        v[:] = q
        state[k] = desc
        used_hessian = path is not None and (v.size // len(v)) <= MAX_SMEM_K
        error = f"{initial:.5f} -> {final:.5f}" if used_hessian else "weight-only"
        print(f"{k} {bits} bits {v.size} values {error}", flush=True)
    if not state:
        raise ValueError("no matrices to pack")
    packing.export(meta, weights, state, dest)
    print(
        dest,
        dest.stat().st_size,
        hashlib.sha256(dest.read_bytes()).hexdigest(),
        f"{time.monotonic() - start:.2f}s",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("weights", "observations", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--lean",
        action="store_true",
        help="use the smaller allocation for compact FOLO-n or FOLO2-s",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    fit(args.weights, args.observations, args.output, args.lean)
