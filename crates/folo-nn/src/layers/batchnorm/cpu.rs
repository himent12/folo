//! Fused CPU training kernel for [`super::BatchNorm2d`] (identity, SiLU, and ReLU activations).

use folo_core::Tensor;
use rayon::prelude::*;

use crate::Result;

pub(super) const ACT_NONE: u8 = 0;
pub(super) const ACT_SILU: u8 = 1;
pub(super) const ACT_RELU: u8 = 2;

#[derive(Clone, Copy)]
struct ChParams {
    m: f32,
    i: f32,
    s: f32,
    b: f32,
    k: f32,
}

#[inline(always)]
fn act_fwd<const ACT: u8>(z: f32) -> f32 {
    match ACT {
        ACT_SILU => folo_core::cpu::silu(z),
        ACT_RELU => z.max(0.0),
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

#[inline(always)]
fn plane_range(b: usize, c: usize, ch: usize, hw: usize) -> std::ops::Range<usize> {
    let base = (b * c + ch) * hw;
    base..base + hw
}

#[inline(always)]
fn finish_channel(sum: f64, m2: f64, n: f64, eps: f64, g: f32, b: f32) -> (ChParams, f32) {
    let v = m2 / n;
    let i = (1.0 / (v + eps).sqrt()) as f32;
    let p = ChParams { m: (sum / n) as f32, i, s: i * g, b, k: g * i / n as f32 };
    (p, v as f32)
}

#[inline(always)]
fn fwd_norm_plane<const ACT: u8>(dst: &mut [f32], src: &[f32], p: ChParams) {
    for (o, &v) in dst.iter_mut().zip(src) {
        *o = act_fwd::<ACT>((v - p.m) * p.s + p.b);
    }
}

/// Train-mode BatchNorm + activation `ACT` on CPU: one-read Chan `f64` statistics, fused activation forward,
/// and hand-written backward. Returns `(y, mean, biased_var)`.
pub(super) fn train_cpu_raw<const ACT: u8>(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f64,
) -> Result<(Tensor, Vec<f32>, Vec<f32>)> {
    let (nb, c, h, w) = x.dims4()?;
    let (hw, n) = (h * w, (nb * h * w) as f64);
    let (g, bv) = (gamma.to_vec::<f32>()?, beta.to_vec::<f32>()?);
    let channel_par = hw > 0 && c >= 4 * rayon::current_num_threads() && nb.saturating_mul(hw) <= 32_768;

    let (y, params, var) = x.with_f32_slice(|xs| {
        let mut y = folo_core::cpu::take_buffer(xs.len());
        let ch_out: Vec<(ChParams, f32)> = if channel_par {
            split_planes_by_channel(&mut y, nb, c, hw)
                .into_par_iter()
                .enumerate()
                .map(|(ch, mut planes)| {
                    with_avx2(|| {
                        let (sum, mom) = (0..nb).fold((0.0, Moments::default()), |(s, m), b| {
                            let (ps, pm) = plane_stats(&xs[plane_range(b, c, ch, hw)]);
                            (s + ps, Moments::merge(m, pm))
                        });
                        let (p, v) = finish_channel(sum, mom.m2, n, eps, g[ch], bv[ch]);
                        for (b, o) in planes.iter_mut().enumerate() {
                            fwd_norm_plane::<ACT>(o, &xs[plane_range(b, c, ch, hw)], p);
                        }
                        (p, v)
                    })
                })
                .collect()
        } else {
            let planes: Vec<(f64, Moments)> = if hw == 0 {
                vec![(0.0, Moments::default()); nb * c]
            } else {
                xs.par_chunks(hw).map(|p| with_avx2(|| plane_stats(p))).collect()
            };
            let out: Vec<_> = (0..c)
                .map(|ch| {
                    let (sum, mom) = (0..nb)
                        .map(|b| planes[b * c + ch])
                        .fold((0.0, Moments::default()), |a, p| (a.0 + p.0, Moments::merge(a.1, p.1)));
                    finish_channel(sum, mom.m2, n, eps, g[ch], bv[ch])
                })
                .collect();
            if hw > 0 {
                y.par_chunks_mut(hw).zip(xs.par_chunks(hw)).enumerate().for_each(|(p, (o, xp))| {
                    with_avx2(|| fwd_norm_plane::<ACT>(o, xp, out[p % c].0));
                });
            }
            out
        };
        let (params, var): (Vec<_>, Vec<_>) = ch_out.into_iter().unzip();
        (y, params, var)
    })?;

    let mean: Vec<f32> = params.iter().map(|p| p.m).collect();
    let y = Tensor::from_vec(y, x.shape().clone())?;
    if !(folo_core::is_grad_enabled() && (x.requires_grad() || gamma.requires_grad() || beta.requires_grad()))
    {
        return Ok((y, mean, var));
    }
    let (xd, shape) = (x.detach(), x.shape().clone());
    let name = match ACT {
        ACT_SILU => "batch_norm2d_silu",
        ACT_RELU => "batch_norm2d_relu",
        _ => "batch_norm2d",
    };
    // γ and β are already copied into `params`, and the output is not read.
    let y = Tensor::custom_op_only_saved(name, &[x, gamma, beta], &[x], y, move |gy| {
        let gy = gy.contiguous()?;
        let (dx, dg, db) = gy.with_f32_slice(|gs| {
            xd.with_f32_slice(|xs| {
                let mut dx = folo_core::cpu::take_buffer(xs.len());
                let sums: Vec<(f64, f64)> = if channel_par {
                    split_planes_by_channel(&mut dx, nb, c, hw)
                        .into_par_iter()
                        .enumerate()
                        .map(|(ch, mut planes)| {
                            let cp = params[ch];
                            with_avx2(|| {
                                let (mut s0, mut s1) = (0.0f64, 0.0f64);
                                for (b, o) in planes.iter_mut().enumerate() {
                                    let r = plane_range(b, c, ch, hw);
                                    let (p0, p1) = bwd_plane_sum::<ACT>(o, &gs[r.clone()], &xs[r], cp);
                                    s0 += p0;
                                    s1 += p1;
                                }
                                for (b, o) in planes.iter_mut().enumerate() {
                                    let r = plane_range(b, c, ch, hw);
                                    bwd_write_dx::<ACT>(
                                        o,
                                        &gs[r.clone()],
                                        &xs[r],
                                        cp,
                                        n as f32,
                                        s0 as f32,
                                        s1 as f32,
                                    );
                                }
                                (s0, s1)
                            })
                        })
                        .collect()
                } else {
                    let planes: Vec<(f64, f64)> = if hw == 0 {
                        vec![(0.0, 0.0); nb * c]
                    } else {
                        dx.par_chunks_mut(hw)
                            .zip(gs.par_chunks(hw))
                            .zip(xs.par_chunks(hw))
                            .enumerate()
                            .map(|(p, ((o, gp), xp))| {
                                with_avx2(|| bwd_plane_sum::<ACT>(o, gp, xp, params[p % c]))
                            })
                            .collect()
                    };
                    let sums: Vec<(f64, f64)> = (0..c)
                        .map(|ch| {
                            (0..nb)
                                .map(|b| planes[b * c + ch])
                                .fold((0.0, 0.0), |a, v| (a.0 + v.0, a.1 + v.1))
                        })
                        .collect();
                    if hw > 0 {
                        dx.par_chunks_mut(hw).enumerate().for_each(|(p, o)| {
                            let (ch, r) = (p % c, p * hw..(p + 1) * hw);
                            let (sg, sgx) = (sums[ch].0 as f32, sums[ch].1 as f32);
                            with_avx2(|| {
                                bwd_write_dx::<ACT>(o, &gs[r.clone()], &xs[r], params[ch], n as f32, sg, sgx)
                            });
                        });
                    }
                    sums
                };
                let (db, dg): (Vec<f32>, Vec<f32>) =
                    sums.into_iter().map(|(a, b)| (a as f32, b as f32)).unzip();
                (dx, dg, db)
            })
        })??;
        Ok(vec![
            Some(Tensor::from_vec(dx, shape.clone())?),
            Some(Tensor::from_vec(dg, [c])?),
            Some(Tensor::from_vec(db, [c])?),
        ])
    })?;
    Ok((y, mean, var))
}

#[cfg(test)]
pub(super) fn train_cpu<const ACT: u8>(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let c = x.dims4()?.1;
    let (y, mean, var) = train_cpu_raw::<ACT>(x, gamma, beta, eps)?;
    Ok((y, Tensor::from_vec(mean, [c])?, Tensor::from_vec(var, [c])?))
}

#[inline(always)]
fn with_avx2<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn run<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        #[cfg(test)]
        let fallback = FORCE_FALLBACK.load(std::sync::atomic::Ordering::SeqCst);
        #[cfg(not(test))]
        let fallback = false;
        if !fallback && std::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU supports AVX2 (detected above).
            return unsafe { run(f) };
        }
    }
    f()
}

#[cfg(test)]
pub(super) static FORCE_FALLBACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Clone, Copy, Debug, Default)]
struct Moments {
    n: f64,
    mean: f64,
    m2: f64,
}

impl Moments {
    fn merge(a: Self, b: Self) -> Self {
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

#[inline]
fn plane_stats(p: &[f32]) -> (f64, Moments) {
    let (mut acc, mut m, mut tail) = ([0f64; 8], Moments::default(), &[][..]);
    for blk in p.chunks(256) {
        let (chunks, rest) = blk.as_chunks::<8>();
        let mut bs = [0f64; 8];
        for ch in chunks {
            for i in 0..8 {
                acc[i] += ch[i] as f64;
                bs[i] += ch[i] as f64;
            }
        }
        let bn = blk.len() as f64;
        let mean = (bs.iter().sum::<f64>() + rest.iter().map(|&v| v as f64).sum::<f64>()) / bn;
        let mut sq = [0f64; 8];
        for ch in chunks {
            for i in 0..8 {
                let d = ch[i] as f64 - mean;
                sq[i] += d * d;
            }
        }
        let m2 = sq.iter().sum::<f64>() + rest.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>();
        m = Moments::merge(m, Moments { n: bn, mean, m2 });
        tail = rest;
    }
    (acc.iter().sum::<f64>() + tail.iter().map(|&v| v as f64).sum::<f64>(), m)
}

fn split_planes_by_channel(buf: &mut [f32], nb: usize, c: usize, hw: usize) -> Vec<Vec<&mut [f32]>> {
    let mut by_ch: Vec<Vec<&mut [f32]>> = (0..c).map(|_| Vec::with_capacity(nb)).collect();
    for (p, plane) in buf.chunks_mut(hw).enumerate() {
        by_ch[p % c].push(plane);
    }
    by_ch
}

#[inline(always)]
fn acc4_bwd<'a>(
    g: &'a [f32],
    x: &'a [f32],
    p: ChParams,
    s0: &mut [f64; 4],
    s1: &mut [f64; 4],
) -> (&'a [f32], &'a [f32]) {
    let ((cg, rg), (cx, rx)) = (g.as_chunks::<4>(), x.as_chunks::<4>());
    for (g4, x4) in cg.iter().zip(cx) {
        for k in 0..4 {
            let gv = g4[k] as f64;
            s0[k] += gv;
            s1[k] += gv * ((x4[k] - p.m) * p.i) as f64;
        }
    }
    (rg, rx)
}

#[inline(always)]
fn finish_bwd_sum(s0: [f64; 4], s1: [f64; 4], rg: &[f32], rx: &[f32], p: ChParams) -> (f64, f64) {
    let (mut t0, mut t1) = (s0.iter().sum::<f64>(), s1.iter().sum::<f64>());
    for (&gv, &v) in rg.iter().zip(rx) {
        let g = gv as f64;
        t0 += g;
        t1 += g * ((v - p.m) * p.i) as f64;
    }
    (t0, t1)
}

#[inline]
fn bwd_plane_sum<const ACT: u8>(o: &mut [f32], gp: &[f32], xp: &[f32], p: ChParams) -> (f64, f64) {
    let (mut s0, mut s1) = ([0f64; 4], [0f64; 4]);
    if ACT == ACT_NONE {
        let (rg, rx) = acc4_bwd(gp, xp, p, &mut s0, &mut s1);
        return finish_bwd_sum(s0, s1, rg, rx, p);
    }
    let (mut tail_o, mut tail_x, mut tail_len) = ([0.0f32; 3], [0.0f32; 3], 0usize);
    for ((ob, gpb), xpb) in o.chunks_mut(256).zip(gp.chunks(256)).zip(xp.chunks(256)) {
        for ((dst, &gv), &v) in ob.iter_mut().zip(gpb).zip(xpb) {
            *dst = act_bwd::<ACT>((v - p.m) * p.s + p.b, gv);
        }
        let (ro, rx) = acc4_bwd(ob, xpb, p, &mut s0, &mut s1);
        if !ro.is_empty() {
            tail_len = ro.len();
            tail_o[..tail_len].copy_from_slice(ro);
            tail_x[..tail_len].copy_from_slice(rx);
        }
    }
    finish_bwd_sum(s0, s1, &tail_o[..tail_len], &tail_x[..tail_len], p)
}

#[inline]
fn bwd_write_dx<const ACT: u8>(
    o: &mut [f32],
    gp: &[f32],
    xp: &[f32],
    p: ChParams,
    n: f32,
    sg: f32,
    sgx: f32,
) {
    if ACT == ACT_NONE {
        for ((dst, &gv), &v) in o.iter_mut().zip(gp).zip(xp) {
            *dst = p.k * (n * gv - sg - (v - p.m) * p.i * sgx);
        }
    } else {
        for (dst, &v) in o.iter_mut().zip(xp) {
            *dst = p.k * (n * *dst - sg - (v - p.m) * p.i * sgx);
        }
    }
}
