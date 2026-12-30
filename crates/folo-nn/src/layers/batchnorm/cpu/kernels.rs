//! Per-plane kernels of the CPU training BatchNorm: portable code, and the dispatch to [`super::avx2`].
//!
//! Both sides produce the same bits. The `f32` arithmetic never contracts to FMA, sums keep fixed lanes, and the
//! `f64` accumulations add products of two `f32` values, which are exact in `f64` (48 significand bits), so one
//! fused rounding equals one rounding after the multiplication.

#[cfg(target_arch = "x86_64")]
use super::avx2;

pub(in super::super) const ACT_NONE: u8 = 0;
pub(in super::super) const ACT_SILU: u8 = 1;
pub(in super::super) const ACT_RELU: u8 = 2;

/// Lanes of a plane's sum of `x` (they fix the mean's bits) and of its sum of `x²`.
pub(super) const SUM_LANES: usize = 8;
pub(super) const SQ_LANES: usize = 16;
/// Lanes of the backward sums.
pub(super) const BWD_LANES: usize = 4;

/// One channel's coefficients: `y = act((x − m)·s + b)` with `i = 1/σ`, `s = γ·i`, and `k = γ·i / n`.
#[derive(Clone, Copy)]
pub(super) struct ChParams {
    pub m: f32,
    pub i: f32,
    pub s: f32,
    pub b: f32,
    pub k: f32,
}

/// Count, mean and sum of squared deviations of a set of values.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Moments {
    pub n: f64,
    pub mean: f64,
    pub m2: f64,
}

impl Moments {
    /// Chan's update: the moments of the union, without cancellation.
    pub fn merge(a: Self, b: Self) -> Self {
        if b.n == 0.0 {
            return a;
        }
        if a.n == 0.0 {
            return b;
        }
        let (n, d) = (a.n + b.n, b.mean - a.mean);
        Self { n, mean: a.mean + d * (b.n / n), m2: a.m2 + b.m2 + d * d * (a.n * b.n / n) }
    }
}

#[cfg(test)]
thread_local! {
    /// Makes this thread take the portable loops. Per thread, so tests running side by side do not see it: set it on
    /// the worker of a one-thread pool, where the whole kernel then runs.
    pub(in super::super) static FORCE_FALLBACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn use_avx2() -> bool {
    #[cfg(test)]
    if FORCE_FALLBACK.get() {
        return false;
    }
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

#[inline(always)]
fn act_fwd<const ACT: u8>(z: f32) -> f32 {
    match ACT {
        ACT_SILU => folo_core::cpu::silu(z),
        ACT_RELU => {
            if z > 0.0 {
                z
            } else {
                0.0
            }
        }
        _ => z,
    }
}

#[inline(always)]
fn act_bwd<const ACT: u8>(z: f32, g: f32) -> f32 {
    match ACT {
        ACT_SILU => folo_core::cpu::silu_backward(z, g),
        ACT_RELU => {
            if z > 0.0 {
                g
            } else {
                0.0
            }
        }
        _ => g,
    }
}

/// `Σx` and the moments of one plane.
///
/// One read takes `Σx` and `Σx²` (every `x²` is exact in `f64`), and `m2 = Σx² − (Σx)²/n`. Rounding moves `m2` by at
/// most `4·(n/8 + 16)·2⁻⁵³·Σx²`, so the difference is used only where that is below `2⁻³⁰` of it; this holds while
/// `|mean|/σ` stays under about 25 (large planes) to 180 (small ones), and for an all-zero plane, whose `m2 = 0` is
/// exact. Every other plane, any other constant or a non-finite one included, takes a second read around its block
/// means ([`two_pass_moments`]).
pub(super) fn plane_stats(p: &[f32]) -> (f64, Moments) {
    let (sum, sq) = sum_and_sq(p);
    let n = p.len() as f64;
    let m2 = sq - sum * sum / n;
    const MARGIN: f64 = 1.0 / (1u64 << 21) as f64;
    // False for NaN as well.
    if m2 >= (n / SUM_LANES as f64 + 16.0) * MARGIN * sq {
        (sum, Moments { n, mean: sum / n, m2 })
    } else {
        (sum, two_pass_moments(p))
    }
}

/// `(Σx, Σx²)`, reading `p` once.
fn sum_and_sq(p: &[f32]) -> (f64, f64) {
    let (mut acc, mut sq) = ([0f64; SUM_LANES], [0f64; SQ_LANES]);
    #[cfg(target_arch = "x86_64")]
    let done = if use_avx2() {
        // SAFETY: `use_avx2` detected AVX2 and FMA.
        unsafe { avx2::sum_and_sq(p, &mut acc, &mut sq) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    let (chunks, tail) = p[done..].as_chunks::<SUM_LANES>();
    for (c, ch) in chunks.iter().enumerate() {
        let sq = &mut sq[(c % 2) * SUM_LANES..][..SUM_LANES];
        for i in 0..SUM_LANES {
            let v = ch[i] as f64;
            acc[i] += v;
            sq[i] += v * v;
        }
    }
    let t = |f: fn(f64) -> f64| tail.iter().map(|&v| f(v as f64)).sum::<f64>();
    (acc.iter().sum::<f64>() + t(|v| v), sq.iter().sum::<f64>() + t(|v| v * v))
}

/// Moments of a plane from squared deviations around the mean of each block of 256 values, merged with Chan's
/// formula: no cancellation at any offset.
fn two_pass_moments(p: &[f32]) -> Moments {
    p.chunks(256).fold(Moments::default(), |m, blk| {
        let (chunks, rest) = blk.as_chunks::<8>();
        let bn = blk.len() as f64;
        let mut bs = [0f64; 8];
        for ch in chunks {
            for i in 0..8 {
                bs[i] += ch[i] as f64;
            }
        }
        let mean = (bs.iter().sum::<f64>() + rest.iter().map(|&v| v as f64).sum::<f64>()) / bn;
        let mut sq = [0f64; 8];
        for ch in chunks {
            for i in 0..8 {
                let d = ch[i] as f64 - mean;
                sq[i] += d * d;
            }
        }
        let m2 = sq.iter().sum::<f64>() + rest.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>();
        Moments::merge(m, Moments { n: bn, mean, m2 })
    })
}

/// `dst = act((src − m)·s + b)`.
pub(super) fn normalize<const ACT: u8>(dst: &mut [f32], src: &[f32], p: ChParams) {
    assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        // SAFETY: `use_avx2` detected AVX2 and FMA.
        return unsafe { avx2::normalize::<ACT>(dst, src, p) };
    }
    for (o, &v) in dst.iter_mut().zip(src) {
        *o = act_fwd::<ACT>((v - p.m) * p.s + p.b);
    }
}

/// `o = act'((x − m)·s + b)·g`.
fn activation_grad<const ACT: u8>(o: &mut [f32], g: &[f32], x: &[f32], p: ChParams) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2() {
        // SAFETY: `use_avx2` detected AVX2 and FMA.
        return unsafe { avx2::activation_grad::<ACT>(o, g, x, p) };
    }
    for ((o, &g), &v) in o.iter_mut().zip(g).zip(x) {
        *o = act_bwd::<ACT>((v - p.m) * p.s + p.b, g);
    }
}

/// First backward pass over a plane: `g' = act'(z)·g` into `o` (left alone without an activation, where `g' = g`),
/// returning `(Σg', Σg'·x̂)` with `x̂ = (x − m)·i`. Blocks of 256 values keep `g'` in L1 for its sums.
pub(super) fn backward_sums<const ACT: u8>(o: &mut [f32], g: &[f32], x: &[f32], p: ChParams) -> (f64, f64) {
    assert!(o.len() == x.len() && g.len() == x.len());
    let (mut s0, mut s1) = ([0f64; BWD_LANES], [0f64; BWD_LANES]);
    let mut tail = (0, 0);
    let terms = |d: f32, v: f32| (d as f64, d as f64 * ((v - p.m) * p.i) as f64);
    for start in (0..x.len()).step_by(256) {
        let r = start..(start + 256).min(x.len());
        let xb = &x[r.clone()];
        let d = if ACT == ACT_NONE {
            &g[r.clone()]
        } else {
            activation_grad::<ACT>(&mut o[r.clone()], &g[r.clone()], xb, p);
            &o[r.clone()]
        };
        #[cfg(target_arch = "x86_64")]
        let done = if use_avx2() {
            // SAFETY: `use_avx2` detected AVX2 and FMA.
            unsafe { avx2::grad_sums(d, xb, p, &mut s0, &mut s1) }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done = 0;
        let ((ds, _), (xs, _)) = (d[done..].as_chunks::<BWD_LANES>(), xb[done..].as_chunks::<BWD_LANES>());
        for (d, v) in ds.iter().zip(xs) {
            for i in 0..BWD_LANES {
                let (a, b) = terms(d[i], v[i]);
                s0[i] += a;
                s1[i] += b;
            }
        }
        tail = (start + done + BWD_LANES * xs.len(), r.end);
    }
    let d = if ACT == ACT_NONE { g } else { &*o };
    (tail.0..tail.1).fold((s0.iter().sum(), s1.iter().sum()), |(t0, t1), i| {
        let (a, b) = terms(d[i], x[i]);
        (t0 + a, t1 + b)
    })
}

/// Second backward pass: `dx = k·(n·g' − Σg' − x̂·Σg'x̂)`, reading `g'` from `o` when there is an activation.
pub(super) fn backward_dx<const ACT: u8>(
    o: &mut [f32],
    g: &[f32],
    x: &[f32],
    p: ChParams,
    n: f32,
    (sg, sgx): (f32, f32),
) {
    assert!(o.len() == x.len() && g.len() == x.len());
    #[cfg(target_arch = "x86_64")]
    let done = if use_avx2() {
        // SAFETY: `use_avx2` detected AVX2 and FMA.
        unsafe { avx2::backward_dx::<ACT>(o, g, x, p, n, (sg, sgx)) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for ((o, &g), &v) in o[done..].iter_mut().zip(&g[done..]).zip(&x[done..]) {
        let d = if ACT == ACT_NONE { g } else { *o };
        *o = p.k * (n * d - sg - (v - p.m) * p.i * sgx);
    }
}
