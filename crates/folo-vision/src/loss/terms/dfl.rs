//! 1D Optimal-Transport cumulative tail-barrier (`OT-DFL`) and closed-form 1D excess CRPS (`CRPS-DFL`) terms.

use folo_core::{DType, Result, Tensor};

/// Overflow/underflow-safe `exp(a - b)` in `f64` for `a <= b` down to `-700.0` (propagating `NaN`).
#[inline(always)]
pub(super) fn exp_neg_f64(a: f32, b: f32) -> f64 {
    let d = a as f64 - b as f64;
    if d <= -700.0 { 0.0 } else { d.exp() }
}

/// Update shifted log-sum-exp state `(max, sum_exp)` with one logit `x`.
#[inline(always)]
fn lse_push(m: &mut f32, a: &mut f64, x: f32) {
    if x > *m {
        *a = *a * exp_neg_f64(*m, x) + 1.0;
        *m = x;
    } else {
        *a += exp_neg_f64(x, *m);
    }
}

/// Wrap an `f64`-accumulated DFL auxiliary term and its unit logit gradients in a `Tensor::custom_op`.
fn dfl_custom_op(
    op: &'static str,
    logits: &Tensor,
    shape: [usize; 3],
    total: f64,
    grad_unit: Vec<f64>,
    (weight, tss, dfl_gain): (f32, f32, f32),
) -> Result<Tensor> {
    let dev = logits.device();
    let out_val = ((total / tss as f64) * weight as f64 * dfl_gain as f64) as f32;
    let out = Tensor::scalar(out_val).to_device(dev)?;
    Tensor::custom_op(op, &[logits], out, move |g| {
        let scale = g.item::<f32>()? as f64 * (dfl_gain as f64 / tss as f64) * weight as f64;
        let scaled: Vec<f32> = grad_unit.iter().map(|&u| (u * scale) as f32).collect();
        Ok(vec![Some(Tensor::from_vec(scaled, shape)?.to_device(dev)?)])
    })
}

/// Exact `O(R)` shifted `(max, sum_exp)` 1D optimal-transport cumulative tail-barrier DFL term:
/// `(dfl_gain * ot_weight / tss) * Σ_{n, side} side_wt * Σ_{k != j} softplus(log Z_excl(k) - log Z_ret(k))`
/// for `logits: [N, 4, R]`, accumulating retained and excluded masses separately in `f64`.
pub(super) fn ot_dfl_tail(
    logits: &Tensor,
    left_bins: &[usize],
    side_wt: &[f32],
    ot_weight: f32,
    tss: f32,
    dfl_gain: f32,
) -> Result<Tensor> {
    let (n, sides, r) = logits.dims3()?;
    debug_assert_eq!(sides, 4);
    if r <= 2 || ot_weight <= 0.0 || n == 0 {
        return Tensor::zeros_with([], DType::F32, logits.device());
    }
    let sp_sig = |m_e: f32, a_e: f64, m_r: f32, a_r: f64| {
        let d = (m_e as f64 - m_r as f64) + (a_e.ln() - a_r.ln());
        if d >= 0.0 {
            let e = (-d).exp();
            (d + e.ln_1p(), 1.0 / (1.0 + e))
        } else if d > -700.0 {
            let e = d.exp();
            (e.ln_1p(), e / (1.0 + e))
        } else {
            (0.0, 0.0)
        }
    };
    let (data, mut grad_unit, mut total) = (logits.to_vec::<f32>()?, vec![0.0f64; n * 4 * r], 0.0f64);
    let (mut pm_a, mut pa_a, mut m_ret, mut ret_m, mut m_exc, mut exc_m) =
        (vec![0f32; r], vec![0f64; r], vec![0f32; r], vec![0f64; r], vec![0f32; r], vec![0f64; r]);
    for idx in 0..n * 4 {
        let wt = side_wt[idx] as f64;
        if wt == 0.0 {
            continue;
        }
        let (j, row) = (left_bins[idx], &data[idx * r..(idx + 1) * r]);
        let (mut pm, mut pa) = (row[0], 1.0f64);
        (pm_a[0], pa_a[0]) = (pm, pa);
        for k in 1..r - 1 {
            lse_push(&mut pm, &mut pa, row[k]);
            (pm_a[k], pa_a[k]) = (pm, pa);
        }
        let (mut l_tail, mut sm, mut sa) = (0.0f64, row[r - 1], 1.0f64);
        for step in 0..r - 1 {
            let k = (r - 2) - step;
            if step > 0 {
                lse_push(&mut sm, &mut sa, row[k + 1]);
            }
            if k < j {
                let (sp, sig) = sp_sig(pm_a[k], pa_a[k], sm, sa);
                l_tail += sp;
                (m_exc[k], exc_m[k], m_ret[k], ret_m[k]) = (pm_a[k], sig / pa_a[k], sm, sig / sa);
            } else if k > j {
                let (sp, sig) = sp_sig(sm, sa, pm_a[k], pa_a[k]);
                l_tail += sp;
                (m_ret[k], ret_m[k], m_exc[k], exc_m[k]) = (pm_a[k], sig / pa_a[k], sm, sig / sa);
            }
        }
        if j > 0 {
            (1..j).for_each(|t| ret_m[t] += ret_m[t - 1] * exp_neg_f64(m_ret[t], m_ret[t - 1]));
            (0..j - 1).rev().for_each(|t| exc_m[t] += exc_m[t + 1] * exp_neg_f64(m_exc[t], m_exc[t + 1]));
        }
        if j + 2 < r {
            (j + 1..r - 2).rev().for_each(|t| ret_m[t] += ret_m[t + 1] * exp_neg_f64(m_ret[t], m_ret[t + 1]));
            (j + 2..r - 1).for_each(|t| exc_m[t] += exc_m[t - 1] * exp_neg_f64(m_exc[t], m_exc[t - 1]));
        }
        total += wt * l_tail;
        for (k, out_k) in grad_unit[idx * r..(idx + 1) * r].iter_mut().enumerate() {
            let (xk, mut d_ot) = (row[k], 0.0f64);
            if j > 0 {
                if k < j {
                    d_ot += exp_neg_f64(xk, m_exc[k]) * exc_m[k];
                }
                if k > 0 {
                    let ti = (k - 1).min(j - 1);
                    d_ot -= exp_neg_f64(xk, m_ret[ti]) * ret_m[ti];
                }
            }
            if j + 2 < r {
                if k + 1 < r {
                    let ti = k.max(j + 1);
                    d_ot -= exp_neg_f64(xk, m_ret[ti]) * ret_m[ti];
                }
                if k > j + 1 {
                    let ti = (k - 1).min(r - 2);
                    d_ot += exp_neg_f64(xk, m_exc[ti]) * exc_m[ti];
                }
            }
            *out_k = wt * d_ot;
        }
    }
    dfl_custom_op("ot_dfl_tail", logits, [n, 4, r], total, grad_unit, (ot_weight, tss, dfl_gain))
}

/// Closed-form 1D excess CRPS / squared Energy Distance DFL term (`CRPS-DFL`):
/// `(dfl_gain * crps_weight / tss) * Σ_{n, side} side_wt * Σ_{k=0..R-2} e_k²`
/// on `p = softmax(z)` with target bins `(j, w_l, w_r = 1 - w_l)`, computing cumulative masses from both sides
/// so tails never cancel. Works for any `R >= 2`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn crps_dfl(
    logits: &Tensor,
    left_bins: &[usize],
    left_w: &[f32],
    side_wt: &[f32],
    crps_weight: f32,
    tss: f32,
    dfl_gain: f32,
) -> Result<Tensor> {
    let (n, sides, r) = logits.dims3()?;
    debug_assert_eq!(sides, 4);
    if r < 2 || crps_weight <= 0.0 || n == 0 {
        return Tensor::zeros_with([], DType::F32, logits.device());
    }
    let data = logits.to_vec::<f32>()?;
    let mut grad_unit = vec![0.0f64; n * 4 * r];
    let mut total = 0.0f64;
    let (mut p_row, mut e_cdf, mut g_p) = (vec![0.0f64; r], vec![0.0f64; r - 1], vec![0.0f64; r]);
    for idx in 0..n * 4 {
        let wt = side_wt[idx] as f64;
        if wt == 0.0 {
            continue;
        }
        let (j, wl) = (left_bins[idx], left_w[idx] as f64);
        let row = &data[idx * r..(idx + 1) * r];
        let m = row.iter().copied().fold(row[0], f32::max);
        let mut z = 0.0f64;
        for (pk, &x) in p_row.iter_mut().zip(row) {
            let e = exp_neg_f64(x, m);
            *pk = e;
            z += e;
        }
        p_row.iter_mut().for_each(|pk| *pk /= z);
        let mut f_mass = 0.0f64;
        for k in 0..=j {
            f_mass += p_row[k];
            if k < j {
                e_cdf[k] = f_mass;
            }
        }
        let mut s_mass = 0.0f64;
        for k_rev in (j + 1..r).rev() {
            s_mass += p_row[k_rev];
            if k_rev - 1 > j {
                e_cdf[k_rev - 1] = -s_mass;
            }
        }
        e_cdf[j] = if wl > 0.5 { (1.0 - wl) - s_mass } else { f_mass - wl };
        total += wt * e_cdf.iter().map(|&e| e * e).sum::<f64>();

        g_p[r - 1] = 0.0;
        let (mut g_acc, mut gbar) = (0.0f64, 0.0f64);
        for k in (0..r - 1).rev() {
            g_acc += 2.0 * e_cdf[k];
            g_p[k] = g_acc;
            gbar += p_row[k] * g_acc;
        }
        for (out_k, (&pk, &gk)) in grad_unit[idx * r..(idx + 1) * r].iter_mut().zip(p_row.iter().zip(&g_p)) {
            *out_k = wt * pk * (gk - gbar);
        }
    }
    dfl_custom_op("crps_dfl", logits, [n, 4, r], total, grad_unit, (crps_weight, tss, dfl_gain))
}
