//! Classification loss terms: BCE, Matchability-Aware Loss (MAL), Varifocal Loss (VFL, Zhang et al. 2021),
//! and Quality Focal Loss (QFL, Li et al. 2020), with both fused CPU custom ops and device-generic tensor
//! composites.

use folo_core::cpu::fast_exp;
use folo_core::{DType, Result, Tensor, no_grad};
use rayon::prelude::*;

use super::sum_fixed_order;
use crate::loss::{ClsLossKind, LossConfig};

/// Rows per parallel task of the CPU fused classification sums.
const PAR_ROWS: usize = 8;

/// `softplus(x) = max(x, 0) + ln(1 + e^-|x|)`, as folo-core computes it.
#[inline(always)]
fn softplus(x: f32) -> f32 {
    x.max(0.0) + fast_exp(-x.abs()).ln_1p()
}

/// `Σ softplus(x)` with 8 independent accumulators (vectorises).
fn softplus_sum(r: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (chunks, rest) = r.as_chunks::<8>();
    for ch in chunks {
        for (a, &x) in acc.iter_mut().zip(ch) {
            *a += softplus(x);
        }
    }
    acc.iter().sum::<f32>() + rest.iter().map(|&x| softplus(x)).sum::<f32>()
}

/// Stable sigmoid, as folo-core computes it.
#[inline(always)]
fn sigmoid_fast(x: f32) -> f32 {
    let e = fast_exp(-x.abs());
    let r = 1.0 / (1.0 + e);
    if x >= 0.0 { r } else { e * r }
}

#[inline(always)]
fn fold_xs(s: &mut f32, xs: &[f32], f: impl Fn(f32) -> f32) {
    for &x in xs {
        *s += f(x);
    }
}
#[inline(always)]
fn map_xs(out: &mut [f32], xs: &[f32], g: f32, f: impl Fn(f32) -> f32) {
    out.iter_mut().zip(xs).for_each(|(o, &x)| *o = g * f(x));
}

#[inline(always)]
fn focal_neg_loss_with(s: &mut f32, xs: &[f32], scale: f32, pow: impl Fn(f32) -> f32) {
    fold_xs(s, xs, |x| {
        let p = sigmoid_fast(x);
        if p <= 0.0 { 0.0 } else { scale * pow(p) * softplus(x) }
    });
}

#[inline]
fn focal_neg_loss_add(s: &mut f32, xs: &[f32], scale: f32, gamma: f32) {
    if gamma == 0.0 {
        fold_xs(s, xs, |x| scale * softplus(x));
    } else if gamma == 2.0 {
        focal_neg_loss_with(s, xs, scale, |p| p * p);
    } else if gamma == 1.0 {
        focal_neg_loss_with(s, xs, scale, |p| p);
    } else {
        focal_neg_loss_with(s, xs, scale, |p| p.powf(gamma));
    }
}

#[inline(always)]
fn focal_neg_grad_with(
    out: &mut [f32],
    xs: &[f32],
    g: f32,
    scale: f32,
    gamma: f32,
    pow: impl Fn(f32) -> f32,
) {
    map_xs(out, xs, g, |x| {
        let p = sigmoid_fast(x);
        if p <= 0.0 { 0.0 } else { scale * pow(p) * (gamma * sigmoid_fast(-x) * softplus(x) + p) }
    });
}

#[inline]
fn focal_neg_grad_slice(out: &mut [f32], xs: &[f32], g: f32, scale: f32, gamma: f32) {
    if gamma == 0.0 {
        map_xs(out, xs, g, |x| scale * sigmoid_fast(x));
    } else if gamma == 2.0 {
        focal_neg_grad_with(out, xs, g, scale, gamma, |p| p * p);
    } else if gamma == 1.0 {
        focal_neg_grad_with(out, xs, g, scale, gamma, |p| p);
    } else {
        focal_neg_grad_with(out, xs, g, scale, gamma, |p| p.powf(gamma));
    }
}

#[inline]
fn qfl_pos_f64(x: f32, p_f32: f32, t: f32, beta: f32) -> (f64, f64) {
    let (x64, t64, b64, p) = (x as f64, t as f64, beta as f64, p_f32 as f64);
    let bce = x64.max(0.0) + (-x64.abs()).exp().ln_1p() - x64 * t64;
    if b64 == 0.0 {
        return (bce, p - t64);
    }
    let (diff, d) = (p - t64, (p - t64).abs());
    if d == 0.0 && bce.is_finite() {
        return (0.0, 0.0);
    }
    let (pow_b, d_pow) = if b64 == 2.0 {
        (d * d, 2.0 * diff)
    } else if b64 == 1.0 {
        (d, if d == 0.0 { 0.0 } else { diff.signum() })
    } else {
        (d.powf(b64), b64 * d.powf(b64 - 1.0) * diff.signum())
    };
    (pow_b * bce, pow_b * diff + d_pow * p * (1.0 - p) * bce)
}

/// Sum of the background terms, each row (one class of one image) times its `weight`.
fn sum_bg_rows_excluding(
    v: &[f32],
    row: usize,
    pos: &[usize],
    weight: impl Fn(usize) -> f32,
    add_slice: impl Fn(&mut f32, &[f32]) + Sync,
) -> f64 {
    let rows: Vec<f32> = v
        .par_chunks(row * PAR_ROWS)
        .enumerate()
        .flat_map_iter(|(ci, c)| {
            let add_slice = &add_slice;
            c.chunks(row).enumerate().map(move |(ri, r)| {
                let start = (ci * PAR_ROWS + ri) * row;
                let (lo, hi) =
                    (pos.partition_point(|&p| p < start), pos.partition_point(|&p| p < start + r.len()));
                let (mut s, mut from) = (0f32, 0usize);
                for &p in &pos[lo..hi] {
                    add_slice(&mut s, &r[from..p - start]);
                    from = p - start + 1;
                }
                add_slice(&mut s, &r[from..]);
                s
            })
        })
        .collect();
    rows.iter().enumerate().map(|(i, &r)| r as f64 * weight(i) as f64).sum()
}

fn par_bg_grad(xs: &Tensor, row: usize, fill: impl Fn(&mut [f32], &[f32]) + Sync) -> Result<Vec<f32>> {
    xs.with_f32_slice(|v| {
        let mut out = vec![0f32; v.len()];
        out.par_chunks_mut(row * PAR_ROWS).zip(v.par_chunks(row * PAR_ROWS)).for_each(|(o, c)| fill(o, c));
        out
    })
}

#[derive(Clone, Copy)]
enum PosRule {
    PlainBce,
    UnweightedBce,
    Vfl,
    Qfl(f32),
}

#[allow(clippy::too_many_arguments)]
fn fused_cls_sum_cpu(
    x: &Tensor,
    idx: Vec<usize>,
    t: Vec<f32>,
    ign: Vec<usize>,
    neg_scale: f32,
    neg_gamma: f32,
    rule: PosRule,
    class_weights: Option<Vec<f32>>,
    op_name: &'static str,
) -> Result<Tensor> {
    // Row `i` holds class `i % nc` of image `i / nc`.
    let weight = move |i: usize| class_weights.as_ref().map(|w| w[i % w.len()]);
    let (row, plain) = (x.dims().last().copied().unwrap_or(1).max(1), matches!(rule, PosRule::PlainBce));
    let mut order: Vec<usize> = (0..idx.len()).filter(|&k| plain || t[k] > 0.0).collect();
    order.sort_unstable_by_key(|&k| idx[k]);
    let (pos, pos_t): (Vec<usize>, Vec<f32>) = order.iter().map(|&k| (idx[k], t[k])).unzip();
    let excl: std::borrow::Cow<'_, [usize]> = if ign.is_empty() {
        std::borrow::Cow::Borrowed(&pos)
    } else {
        let mut merged = Vec::with_capacity(pos.len() + ign.len());
        merged.extend_from_slice(&pos);
        merged.extend_from_slice(&ign);
        merged.sort_unstable();
        merged.dedup();
        std::borrow::Cow::Owned(merged)
    };
    let qfl_p: Vec<f32> = if matches!(rule, PosRule::Qfl(_)) && !pos.is_empty() {
        let fg_x: Vec<f32> = x.with_f32_slice(|v| pos.iter().map(|&i| v[i]).collect())?;
        let _g = no_grad();
        Tensor::from_vec(fg_x, [pos.len()])?.sigmoid()?.to_vec::<f32>()?
    } else {
        Vec::new()
    };
    let of_row = |i| weight(i).unwrap_or(1.0);
    let value = x.with_f32_slice(|v| {
        let dense = if plain {
            sum_bg_rows_excluding(v, row, &excl, of_row, |s, r| *s += softplus_sum(r))
        } else {
            sum_bg_rows_excluding(v, row, &excl, of_row, |s, r| {
                focal_neg_loss_add(s, r, neg_scale, neg_gamma)
            })
        };
        let fg: f64 = pos
            .iter()
            .zip(&pos_t)
            .enumerate()
            .map(|(m, (&i, &tk))| {
                let xv = v[i];
                let term = match rule {
                    PosRule::PlainBce | PosRule::UnweightedBce => softplus(xv) as f64 - xv as f64 * tk as f64,
                    PosRule::Vfl => tk as f64 * (softplus(xv) as f64 - xv as f64 * tk as f64),
                    PosRule::Qfl(beta) => qfl_pos_f64(xv, qfl_p[m], tk, beta).0,
                };
                term * of_row(i / row) as f64
            })
            .sum();
        (dense + fg) as f32
    })?;
    let xs = x.detach();
    Tensor::custom_op(op_name, &[x], Tensor::scalar(value), move |g| {
        let g = g.item::<f32>()?;
        let mut grad = if plain {
            par_bg_grad(&xs, row, |o, c| o.iter_mut().zip(c).for_each(|(o, &x)| *o = g * sigmoid_fast(x)))?
        } else {
            par_bg_grad(&xs, row, |o, c| focal_neg_grad_slice(o, c, g, neg_scale, neg_gamma))?
        };
        if plain {
            pos.iter().zip(&pos_t).for_each(|(&i, &tk)| grad[i] -= g * tk);
        } else {
            xs.with_f32_slice(|v| {
                for (m, (&i, &tk)) in pos.iter().zip(&pos_t).enumerate() {
                    let xv = v[i];
                    grad[i] = match rule {
                        PosRule::UnweightedBce => g * (sigmoid_fast(xv) - tk),
                        PosRule::Vfl => g * tk * (sigmoid_fast(xv) - tk),
                        PosRule::Qfl(beta) => (g as f64 * qfl_pos_f64(xv, qfl_p[m], tk, beta).1) as f32,
                        PosRule::PlainBce => unreachable!(),
                    };
                }
            })?;
        }
        for &i in &ign {
            grad[i] = 0.0;
        }
        for (i, r) in grad.chunks_mut(row).enumerate() {
            let Some(w) = weight(i) else { break };
            r.iter_mut().for_each(|g| *g *= w);
        }
        Ok(vec![Some(Tensor::from_vec(grad, xs.shape())?)])
    })
}

/// Sum of the classification terms of every class and anchor. `class_weights` (`[nc]`) multiplies those of its class.
pub(crate) fn cls_loss_sum(
    cls_raw: &Tensor,
    idx_cls: Vec<usize>,
    scores: &[f32],
    ign_cls: Vec<usize>,
    cfg: &LossConfig,
    class_weights: Option<&Tensor>,
    fused: bool,
) -> Result<Tensor> {
    let (b, nc, n_a) = cls_raw.dims3()?;
    loss_error_if!(
        class_weights.is_some_and(|w| w.dims() != [nc]),
        "class weights {:?} must be [{nc}], one per class",
        class_weights.map(|w| w.dims().to_vec())
    );
    if fused {
        let (sc, gm, rule, op) = match cfg.cls_loss {
            ClsLossKind::Bce if cfg.mal_gamma <= 0.0 => (1.0, 0.0, PosRule::PlainBce, "bce_with_logits_sum"),
            ClsLossKind::Bce => (1.0, cfg.mal_gamma, PosRule::UnweightedBce, "mal_with_logits_sum"),
            ClsLossKind::Vfl => (cfg.vfl_alpha, cfg.vfl_gamma, PosRule::Vfl, "vfl_with_logits_sum"),
            ClsLossKind::Qfl => (1.0, cfg.qfl_beta, PosRule::Qfl(cfg.qfl_beta), "qfl_with_logits_sum"),
        };
        let weights = class_weights.map(|w| w.to_vec::<f32>()).transpose()?;
        return fused_cls_sum_cpu(cls_raw, idx_cls, scores.to_vec(), ign_cls, sc, gm, rule, weights, op);
    }
    let dev = cls_raw.device();
    // Class sums `[B, nc]` to one number.
    let sum_rows = |rows: Tensor| match class_weights {
        Some(w) => sum_fixed_order(&rows.mul(w)?),
        None => sum_fixed_order(&rows),
    };
    let (neg_sc, neg_gm, filter_pos) = match cfg.cls_loss {
        ClsLossKind::Bce => (1.0f32, cfg.mal_gamma, cfg.mal_gamma > 0.0),
        ClsLossKind::Vfl => (cfg.vfl_alpha, cfg.vfl_gamma, true),
        ClsLossKind::Qfl => (1.0f32, cfg.qfl_beta, true),
    };
    let neg_comp = |x: &Tensor| -> Result<Tensor> {
        let base = if neg_gm == 2.0 {
            x.sigmoid()?.square()?.mul(&x.softplus()?)?
        } else if neg_gm == 1.0 {
            x.sigmoid()?.mul(&x.softplus()?)?
        } else if neg_gm > 0.0 {
            x.neg()?.softplus()?.mul_scalar(-neg_gm)?.exp()?.mul(&x.softplus()?)?
        } else {
            x.softplus()?
        };
        if neg_sc == 1.0 { Ok(base) } else { base.mul_scalar(neg_sc) }
    };
    let (fg_idx, fg_t): (Vec<usize>, Vec<f32>) = if filter_pos {
        idx_cls.into_iter().zip(scores.iter().copied()).filter(|&(_, s)| s > 0.0).unzip()
    } else {
        (idx_cls, scores.to_vec())
    };
    let n_pos = fg_idx.len();
    if n_pos == 0 && ign_cls.is_empty() {
        return sum_rows(neg_comp(cls_raw)?.sum(2, false)?);
    }
    let excl_idx = {
        let mut all: Vec<i64> = fg_idx.iter().chain(&ign_cls).map(|&i| i as i64).collect();
        all.sort_unstable();
        all.dedup();
        let n_excl = all.len();
        Tensor::from_vec(all, [n_excl])?.to_device(dev)?
    };
    let bg_mask = {
        let _g = no_grad();
        let n_excl = excl_idx.numel();
        Tensor::full_with([b * nc * n_a], 1.0, DType::F32, dev)?
            .index_add(0, &excl_idx, &Tensor::full_with([n_excl], -1.0, DType::F32, dev)?)?
            .reshape([b, nc, n_a])?
    };
    let dense = sum_rows(neg_comp(cls_raw)?.mul(&bg_mask)?.sum(2, false)?)?;
    if n_pos == 0 {
        return Ok(dense);
    }
    let w_fg = match class_weights {
        Some(w) => {
            let class = fg_idx.iter().map(|&i| (i / n_a % nc) as i64).collect();
            Some(w.index_select(0, &Tensor::from_vec(class, [n_pos])?.to_device(dev)?)?)
        }
        None => None,
    };
    let idx = Tensor::from_vec(fg_idx.into_iter().map(|i| i as i64).collect(), [n_pos])?.to_device(dev)?;
    let t_pos = Tensor::from_slice(&fg_t, [n_pos])?.to_device(dev)?;
    let x_fg = cls_raw.flatten_all()?.index_select(0, &idx)?;
    let bce_fg = x_fg.softplus()?.sub(&x_fg.mul(&t_pos)?)?;
    let pos_terms = match cfg.cls_loss {
        ClsLossKind::Bce => bce_fg,
        ClsLossKind::Vfl => bce_fg.mul(&t_pos)?,
        ClsLossKind::Qfl if cfg.qfl_beta == 0.0 => bce_fg,
        ClsLossKind::Qfl => {
            let d = x_fg.sigmoid()?.sub(&t_pos)?;
            let w = if cfg.qfl_beta == 2.0 {
                d.square()?
            } else if cfg.qfl_beta == 1.0 {
                d.abs()?
            } else {
                d.abs()?.powf(cfg.qfl_beta)?
            };
            w.mul(&bce_fg)?
        }
    };
    let pos_terms = match w_fg {
        Some(w) => pos_terms.mul(&w)?,
        None => pos_terms,
    };
    dense.add(&sum_fixed_order(&pos_terms)?)
}
