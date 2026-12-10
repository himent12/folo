//! Parity, edge-case, and dispatch tests for `det_box` specialization/register optimization,
//! `coop` small-`N` batched tile selection, split-K thresholds, and zero-permute `dx` weight loading.

use std::sync::{Mutex, MutexGuard};

use folo_core::rng::Rng;
use folo_core::{DType as CoreDType, Device, Tensor};
use folo_gpu::detect::{AnchorTable, BoxLossKind, ClsLossKind, ImageGt, LossSettings, TalSettings};
use folo_gpu::kernels::conv::{self, Conv2dDesc};
use folo_gpu::kernels::coop::{self, CoopConfig};
use folo_gpu::kernels::detect::{self as det_k, DetectDesc};
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::{DType, GpuContext, GpuTensor, UnaryOp};

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn gpu_dev() -> Option<(GpuContext, Device, MutexGuard<'static, ()>)> {
    let guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = match GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test (no adapter): {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    let dev = folo_gpu::init().ok()?;
    Some((ctx, dev, guard))
}

fn default_loss_settings(reg_max: usize) -> LossSettings {
    LossSettings {
        reg_max,
        gains: [7.5, 0.5, 1.5],
        tal: TalSettings {
            topk: 10,
            topk2: None,
            alpha: 0.5,
            beta: 6.0,
            eps: 1e-9,
            min_box_size: 0.0,
            eps_free: true,
            nwd_weight: 0.0,
        },
        mal_gamma: 0.0,
        cls_loss: ClsLossKind::Bce,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        nwd_weight: 0.0,
        box_loss: BoxLossKind::Ciou,
        rpiou_beta: 0.5,
        rpiou_kappa: 2.0,
        rpiou_delta: 0.5,
        dfl_ot_weight: 0.0,
        dfl_crps_weight: 0.0,
    }
}

fn make_grid_anchors(size: usize, strides: &[usize]) -> (Vec<[f32; 2]>, Vec<f32>) {
    let mut pts = Vec::new();
    let mut strs = Vec::new();
    for &st in strides {
        let g = size / st;
        for y in 0..g {
            for x in 0..g {
                pts.push([x as f32 + 0.5, y as f32 + 0.5]);
                strs.push(st as f32);
            }
        }
    }
    (pts, strs)
}

fn w_min(a: f64, b: f64) -> f64 {
    if a < b {
        1.0
    } else if a == b {
        0.5
    } else {
        0.0
    }
}

fn w_max(a: f64, b: f64) -> f64 {
    if a > b {
        1.0
    } else if a == b {
        0.5
    } else {
        0.0
    }
}

fn focal_iou_f64(a: [f64; 4], b: [f64; 4], beta: f64, scale_norm: bool) -> (f64, [f64; 4], f64, f64) {
    const EPS: f64 = 1e-7;
    let w1 = (a[2] - a[0]).max(0.0);
    let h1 = (a[3] - a[1]).max(0.0);
    let w2 = (b[2] - b[0]).max(0.0);
    let h2 = (b[3] - b[1]).max(0.0);
    let (inv_sx, inv_sy, eps_eff) = if scale_norm {
        let sx = if w1.max(w2) > 1e6 { 1.0 / w1.max(w2) } else { 1.0 };
        let sy = if h1.max(h2) > 1e6 { 1.0 / h1.max(h2) } else { 1.0 };
        (sx, sy, (EPS * sx * sy).max(1e-30))
    } else {
        (1.0, 1.0, EPS)
    };
    let (w1s, w2s, h1s, h2s) = (w1 * inv_sx, w2 * inv_sx, h1 * inv_sy, h2 * inv_sy);
    let ix = a[2].min(b[2]) - a[0].max(b[0]);
    let iy = a[3].min(b[3]) - a[1].max(b[1]);
    let (iws, ihs) = (ix.max(0.0) * inv_sx, iy.max(0.0) * inv_sy);
    let (area1, area2, inter) = (w1s * h1s, w2s * h2s, iws * ihs);
    let uni = area1 + area2 - inter + eps_eff;
    let iou = inter / uni;
    let deficit = (area1 - inter).max(0.0) + (area2 - inter).max(0.0) + eps_eff;
    let g_u = -(1.0 - beta + 2.0 * beta * iou);
    let (gx, gy) = ((g_u * inv_sx) / uni, (g_u * inv_sy) / uni);
    let (h1a, w1a) = (if a[2] > a[0] { h1s } else { 0.0 }, if a[3] > a[1] { w1s } else { 0.0 });
    let (cx1, cx2) = if ix > 0.0 { (w_max(a[0], b[0]), w_min(a[2], b[2])) } else { (0.0, 0.0) };
    let (cy1, cy2) = if iy > 0.0 { (w_max(a[1], b[1]), w_min(a[3], b[3])) } else { (0.0, 0.0) };
    // Derivatives w.r.t. xyxy [x1, y1, x2, y2]:
    let g_xyxy = [
        -gx * ((inter * (2.0 * cx1 * ihs - h1a) + deficit * (cx1 * ihs)) / uni),
        -gy * ((inter * (2.0 * cy1 * iws - w1a) + deficit * (cy1 * iws)) / uni),
        gx * ((inter * (2.0 * cx2 * ihs - h1a) + deficit * (cx2 * ihs)) / uni),
        gy * ((inter * (2.0 * cy2 * iws - w1a) + deficit * (cy2 * iws)) / uni),
    ];
    ((deficit / uni) * (1.0 + beta * iou), g_xyxy, w2, h2)
}

fn lse_range(xs: &[f64], range: std::ops::Range<usize>) -> (f64, f64) {
    let mx = range.clone().map(|i| xs[i]).fold(f64::NEG_INFINITY, f64::max);
    let sm: f64 = range.map(|i| (xs[i] - mx).exp()).sum();
    (mx, sm)
}

/// Independent f64 CPU reference for `det_box` given the GPU assigner's `picks` and `slots`.
/// Returns `(weighted_box_item, weighted_dfl_item, dbox [B * 4R * A])`.
#[allow(clippy::too_many_arguments)]
fn cpu_det_box_ref(
    box_raw: &[f32],
    pts: &[[f32; 2]],
    strides: &[f32],
    gts: &[(&[[f32; 4]], &[u32])],
    picks: &[u32],
    slots: &[u32],
    s: &LossSettings,
    g_up: f64,
) -> (f64, f64, Vec<f32>) {
    let (b_sz, a_sz, k_top, r) = (gts.len(), pts.len(), s.tal.topk, s.reg_max);
    let g_max = gts.iter().map(|(bx, _)| bx.len()).max().unwrap_or(0);
    let n_slots = b_sz * g_max * k_top;
    let tss: f64 = (0..n_slots)
        .filter(|&i| slots[2 * i + 1] == 1)
        .map(|i| f32::from_bits(slots[2 * i]) as f64)
        .sum::<f64>()
        .max(1.0);
    let (s_box, s_dfl) =
        ((b_sz as f64 / tss) * s.gains[0] as f64 * g_up, (b_sz as f64 / tss) * s.gains[2] as f64 * g_up);
    let (mut sum_box, mut sum_dfl_ce, mut sum_ot, mut sum_crps) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut dbox = vec![0.0f32; box_raw.len()];
    let (v_k, hi) = (4.0 / (std::f64::consts::PI * std::f64::consts::PI), r as f64 - 1.0 - 0.01);

    for slot_i in 0..n_slots {
        let t = f32::from_bits(slots[2 * slot_i]) as f64;
        if slots[2 * slot_i + 1] != 1 || t == 0.0 {
            continue;
        }
        let (gi, a) = (slot_i / k_top, picks[3 * slot_i] as usize);
        let (b, g_idx) = (gi / g_max, gi % g_max);
        let ((ax, ay), stride) = ((pts[a][0] as f64, pts[a][1] as f64), strides[a] as f64);
        let inv = 1.0 / stride;
        let gt = gts[b].0[g_idx];
        let tb = [gt[0] as f64 * inv, gt[1] as f64 * inv, gt[2] as f64 * inv, gt[3] as f64 * inv];
        let (base, wt) = (b * 4 * r * a_sz + a, t * 0.25);
        let ltrb = [ax - tb[0], ay - tb[1], tb[2] - ax, tb[3] - ay];
        let (mut x_raw, mut p) = ([[0.0f64; 32]; 4], [[0.0f64; 32]; 4]);
        let (mut side_kstar, mut d, mut jl, mut l_raw) = ([0usize; 4], [0.0f64; 4], [0usize; 4], [0.0f64; 4]);

        for side in 0..4 {
            let sb = side * r;
            let (mut m, mut ks) = (box_raw[base + sb * a_sz] as f64, 0usize);
            for k in 0..r {
                let x = box_raw[base + (sb + k) * a_sz] as f64;
                x_raw[side][k] = x;
                if x > m {
                    (m, ks) = (x, k);
                }
            }
            let mut z = 0.0f64;
            for k in 0..r {
                p[side][k] = (x_raw[side][k] - m).exp();
                z += p[side][k];
            }
            let mut dist = 0.0f64;
            for (k, pk) in p[side].iter_mut().enumerate().take(r) {
                *pk /= z;
                dist += *pk * k as f64;
            }
            (side_kstar[side], d[side]) = (ks, dist);
            let dt = ltrb[side].clamp(0.0, hi);
            let j = dt.max(0.0).floor();
            let (l, ju) = (j + 1.0 - dt, j as usize);
            (jl[side], l_raw[side]) = (ju, l);
            let lz = z.ln();
            sum_dfl_ce +=
                (((x_raw[side][ju] - m) - lz) * l + ((x_raw[side][ju + 1] - m) - lz) * (1.0 - l)) * wt;

            if s.dfl_crps_weight > 0.0 {
                let (mut f_m, mut s_m, mut c) = (0.0, 0.0, 0.0);
                for (k, &pk) in p[side].iter().enumerate().take(ju + 1) {
                    f_m += pk;
                    if k < ju {
                        c += f_m * f_m;
                    }
                }
                for k in (ju + 1..r).rev() {
                    s_m += p[side][k];
                    if k - 1 > ju {
                        c += s_m * s_m;
                    }
                }
                let e_j = if l > 0.5 { (1.0 - l) - s_m } else { f_m - l };
                sum_crps += wt * (c + e_j * e_j);
            }
            if s.dfl_ot_weight > 0.0 && r > 2 {
                let mut l_tail = 0.0f64;
                for k in (0..r - 1).filter(|&k| k != ju) {
                    let (pm, pa) = lse_range(&x_raw[side], 0..k + 1);
                    let (sm, sa) = lse_range(&x_raw[side], k + 1..r);
                    let delta = if k < ju { (pm - sm) + (pa / sa).ln() } else { (sm - pm) + (sa / pa).ln() };
                    l_tail += if delta >= 0.0 { delta + (-delta).exp().ln_1p() } else { delta.exp().ln_1p() };
                }
                sum_ot += wt * l_tail;
            }
        }

        let pd = [ax - d[0], ay - d[1], ax + d[2], ay + d[3]];
        let lam = if s.nwd_weight > 0.0 {
            let gw = ((tb[2] - tb[0]) * stride).max(0.0);
            let gh = ((tb[3] - tb[1]) * stride).max(0.0);
            s.nwd_weight as f64 * (-(gw * gh) / (24.0 * 24.0)).exp()
        } else {
            0.0
        };
        let c_s = 12.8 * inv;

        let (l_base, mut g_xyxy) = match s.box_loss {
            BoxLossKind::Ciou => {
                const EPS: f64 = 1e-7;
                let (w1_raw, h1_raw) = (pd[2] - pd[0], pd[3] - pd[1]);
                let (w1, h1) = (w1_raw.max(0.0), h1_raw.max(0.0) + EPS);
                let (w2, h2) = ((tb[2] - tb[0]).max(0.0), (tb[3] - tb[1]).max(0.0) + EPS);
                let (ix, iy) = (pd[2].min(tb[2]) - pd[0].max(tb[0]), pd[3].min(tb[3]) - pd[1].max(tb[1]));
                let (iw, ih) = (ix.max(0.0), iy.max(0.0));
                let inter = iw * ih;
                let uni_raw = w1 * h1 + w2 * h2 - inter;
                let uni = uni_raw.max(0.0) + EPS;
                let iou = inter / uni;
                let (cw_raw, ch_raw) =
                    (pd[2].max(tb[2]) - pd[0].min(tb[0]), pd[3].max(tb[3]) - pd[1].min(tb[1]));
                let (cw, ch) = (cw_raw.max(0.0), ch_raw.max(0.0));
                let c2 = cw * cw + ch * ch + EPS;
                let (dx, dy) = (tb[0] + tb[2] - pd[0] - pd[2], tb[1] + tb[3] - pd[1] - pd[3]);
                let (rho2, r1) = ((dx * dx + dy * dy) * 0.25, w1 / h1);
                let dd = (w2 / h2).atan() - r1.atan();
                let v = v_k * dd * dd;
                let alpha = v / (v - iou + (1.0 + EPS)).max(EPS);
                let loss = 1.0 - (iou - (rho2 / c2 + v * alpha));

                let (gc, g_rho2, g_c2, g_v) = (-1.0, 1.0 / c2, -rho2 / (c2 * c2), alpha);
                let g_uni = if uni_raw >= 0.0 { -gc * inter / (uni * uni) } else { 0.0 };
                let g_inter = gc / uni - g_uni;
                let g_r1 = -g_v * v_k * 2.0 * dd / (1.0 + r1 * r1);
                let g_w1 = if w1_raw >= 0.0 { g_uni * h1 + g_r1 / h1 } else { 0.0 };
                let g_h1 = if h1_raw >= 0.0 { g_uni * w1 - g_r1 * r1 / h1 } else { 0.0 };
                let (g_ix, g_iy) =
                    (if ix > 0.0 { g_inter * ih } else { 0.0 }, if iy > 0.0 { g_inter * iw } else { 0.0 });
                let (g_cw, g_ch) = (
                    if cw_raw >= 0.0 { g_c2 * 2.0 * cw } else { 0.0 },
                    if ch_raw >= 0.0 { g_c2 * 2.0 * ch } else { 0.0 },
                );
                let (g_dx, g_dy) = (g_rho2 * 0.5 * dx, g_rho2 * 0.5 * dy);
                (
                    loss,
                    [
                        -g_w1 - g_ix * w_max(pd[0], tb[0]) - g_cw * w_min(pd[0], tb[0]) - g_dx,
                        -g_h1 - g_iy * w_max(pd[1], tb[1]) - g_ch * w_min(pd[1], tb[1]) - g_dy,
                        g_w1 + g_ix * w_min(pd[2], tb[2]) + g_cw * w_max(pd[2], tb[2]) - g_dx,
                        g_h1 + g_iy * w_min(pd[3], tb[3]) + g_ch * w_max(pd[3], tb[3]) - g_dy,
                    ],
                )
            }
            BoxLossKind::Rpiou => {
                let (focal, mut g_xy, w2, h2) = focal_iou_f64(pd, tb, s.rpiou_beta as f64, false);
                let (k_p, d0) = (s.rpiou_kappa as f64, s.rpiou_delta as f64);
                let (dx_den, dy_den) = (w2 * w2 + d0 * d0, h2 * h2 + d0 * d0);
                let (dx1, dy1, dx2, dy2) = (pd[0] - tb[0], pd[1] - tb[1], pd[2] - tb[2], pd[3] - tb[3]);
                let ke2 = k_p * 0.25 * ((dx1 * dx1 + dx2 * dx2) / dx_den + (dy1 * dy1 + dy2 * dy2) / dy_den);
                let edge = if ke2.is_finite() { ke2.min(1e16) / (1.0 + ke2.min(1e16)) } else { 1.0 };
                if ke2.is_finite() && ke2 < 1e16 {
                    let inv1 = 1.0 / (1.0 + ke2);
                    let c = 0.5 * k_p * inv1 * inv1;
                    g_xy[0] += c * dx1 / dx_den;
                    g_xy[1] += c * dy1 / dy_den;
                    g_xy[2] += c * dx2 / dx_den;
                    g_xy[3] += c * dy2 / dy_den;
                }
                (focal + edge, g_xy)
            }
            BoxLossKind::Saeiou => {
                let (focal, mut g_xy, w2, h2) = focal_iou_f64(pd, tb, s.rpiou_beta as f64, true);
                let (rk, d0) = ((s.rpiou_kappa as f64).sqrt(), s.rpiou_delta as f64);
                let (sx, sy) = (w2 + d0, h2 + d0);
                let inv_sum = 1.0 / (sx + sy);
                let (wx, wy) = (2.0 * sx * inv_sum, 2.0 * sy * inv_sum);
                let qt = |u: f64| {
                    let q = 1.0 / (1.0 + u * u).sqrt();
                    (q, u * q)
                };
                let pairs = [
                    qt(rk * (pd[0] - tb[0]) / sx),
                    qt(rk * (pd[1] - tb[1]) / sy),
                    qt(rk * (pd[2] - tb[2]) / sx),
                    qt(rk * (pd[3] - tb[3]) / sy),
                ];
                let phi = |(q, t_v): (f64, f64)| (t_v * t_v) / (1.0 + q);
                let edge =
                    0.25 * (wx * (phi(pairs[0]) + phi(pairs[2])) + wy * (phi(pairs[1]) + phi(pairs[3])));
                let c = 0.5 * rk * inv_sum;
                for i in 0..4 {
                    g_xy[i] += c * pairs[i].1 * pairs[i].0 * pairs[i].0;
                }
                (focal + edge, g_xy)
            }
        };

        let mut l_box = l_base;
        for g in &mut g_xyxy {
            *g *= t * s_box * (1.0 - lam);
        }
        if lam > 0.0 {
            let dcx = 0.5 * (pd[0] + pd[2] - tb[0] - tb[2]);
            let dcy = 0.5 * (pd[1] + pd[3] - tb[1] - tb[3]);
            let dw = (pd[2] - pd[0]) - (tb[2] - tb[0]);
            let dh = (pd[3] - pd[1]) - (tb[3] - tb[1]);
            let dist = (dcx * dcx + dcy * dcy + 0.25 * (dw * dw + dh * dh) + 1e-6).sqrt();
            let nwd = (-dist / c_s).exp();
            l_box = (1.0 - lam) * l_base + lam * (1.0 - nwd);
            let gn = t * s_box * lam * nwd / (2.0 * c_s * dist);
            g_xyxy[0] += gn * (dcx - 0.5 * dw);
            g_xyxy[1] += gn * (dcy - 0.5 * dh);
            g_xyxy[2] += gn * (dcx + 0.5 * dw);
            g_xyxy[3] += gn * (dcy + 0.5 * dh);
        }
        sum_box += l_box * t;

        let g_d = [-g_xyxy[0], -g_xyxy[1], g_xyxy[2], g_xyxy[3]];
        for side in 0..4 {
            let sb = side * r;
            let ju = jl[side];
            let l_s = l_raw[side];
            let (wl_s, wr_s) = (l_s * wt, (1.0 - l_s) * wt);
            let k_star = side_kstar[side];
            let delta: f64 = (1..r)
                .map(|m| {
                    let pr = if k_star + m < r { p[side][k_star + m] } else { 0.0 };
                    let pl = if m <= k_star { p[side][k_star - m] } else { 0.0 };
                    m as f64 * (pr - pl)
                })
                .sum();

            let mut crps_g = vec![0.0f64; r];
            let mut crps_gbar = 0.0f64;
            if s.dfl_crps_weight > 0.0 {
                let mut crps_e = vec![0.0f64; r];
                let mut f_mass = 0.0;
                for k in 0..=ju {
                    f_mass += p[side][k];
                    if k < ju {
                        crps_e[k] = f_mass;
                    }
                }
                let mut s_mass = 0.0;
                for k in (ju + 1..r).rev() {
                    s_mass += p[side][k];
                    if k - 1 > ju {
                        crps_e[k - 1] = -s_mass;
                    }
                }
                crps_e[ju] = if l_s > 0.5 { (1.0 - l_s) - s_mass } else { f_mass - l_s };
                let mut g_acc = 0.0;
                for cm in (0..r - 1).rev() {
                    g_acc += 2.0 * crps_e[cm];
                    crps_g[cm] = g_acc;
                    crps_gbar += p[side][cm] * g_acc;
                }
            }

            let mut ot_grad = vec![0.0f64; r];
            if s.dfl_ot_weight > 0.0 && r > 2 {
                for cut in (0..r - 1).filter(|&c| c != ju) {
                    let ((pm, pa), (sm, sa)) =
                        (lse_range(&x_raw[side], 0..cut + 1), lse_range(&x_raw[side], cut + 1..r));
                    let dc = if cut < ju { (pm - sm) + (pa / sa).ln() } else { (sm - pm) + (sa / pa).ln() };
                    let sig = if dc >= 0.0 {
                        1.0 / (1.0 + (-dc).exp())
                    } else {
                        let e = dc.exp();
                        e / (1.0 + e)
                    };
                    let sgn = if cut < ju { 1.0 } else { -1.0 };
                    for i in 0..=cut {
                        ot_grad[i] += sgn * sig * (x_raw[side][i] - pm).exp() / pa;
                    }
                    for i in cut + 1..r {
                        ot_grad[i] -= sgn * sig * (x_raw[side][i] - sm).exp() / sa;
                    }
                }
            }

            for k in 0..r {
                let q = p[side][k];
                let k_minus_d =
                    if k == k_star { -delta } else { (k as isize - k_star as isize) as f64 - delta };
                let mut gk = g_d[side] * q * k_minus_d + s_dfl * (wl_s + wr_s) * q;
                if k == ju {
                    gk -= s_dfl * wl_s;
                }
                if k == ju + 1 {
                    gk -= s_dfl * wr_s;
                }
                if s.dfl_crps_weight > 0.0 {
                    gk += s_dfl * s.dfl_crps_weight as f64 * wt * q * (crps_g[k] - crps_gbar);
                }
                if s.dfl_ot_weight > 0.0 && r > 2 {
                    gk += s_dfl * s.dfl_ot_weight as f64 * wt * ot_grad[k];
                }
                dbox[base + (sb + k) * a_sz] = gk as f32;
            }
        }
    }

    let box_item = (sum_box / tss) * s.gains[0] as f64;
    let dfl_item = (-sum_dfl_ce / tss
        + (sum_ot * s.dfl_ot_weight as f64 + sum_crps * s.dfl_crps_weight as f64) / tss)
        * s.gains[2] as f64;
    (box_item, dfl_item, dbox)
}

#[test]
fn det_box_all_variants_parity_vs_cpu_f64() {
    let Some((_, dev, _guard)) = gpu_dev() else { return };
    let (pts, strides) = make_grid_anchors(64, &[8, 16, 32]);
    let a = pts.len();
    let b = 4;
    let nc = 4;

    let gt_data: Vec<(Vec<[f32; 4]>, Vec<u32>)> = vec![
        (vec![[6.0, 8.0, 26.0, 30.0], [32.0, 24.0, 58.0, 56.0]], vec![0, 2]),
        (vec![[10.0, 12.0, 22.0, 26.0], [40.0, 4.0, 60.0, 24.0], [18.0, 36.0, 44.0, 60.0]], vec![1, 3, 0]),
        (vec![], vec![]),
        (vec![[4.0, 4.0, 56.0, 52.0], [28.0, 28.0, 36.0, 38.0]], vec![2, 1]),
    ];
    let gts: Vec<ImageGt<'_>> = gt_data.iter().map(|(bx, lb)| ImageGt { boxes: bx, labels: lb }).collect();
    let gt_refs: Vec<(&[[f32; 4]], &[u32])> =
        gt_data.iter().map(|(bx, lb)| (bx.as_slice(), lb.as_slice())).collect();
    let anchors = AnchorTable { points: &pts, strides: &strides };

    let mut configs: Vec<(&str, LossSettings)> = Vec::new();
    for reg_max in [2usize, 4, 8, 16] {
        let base = default_loss_settings(reg_max);
        let rpiou = LossSettings { box_loss: BoxLossKind::Rpiou, ..base };
        let saeiou = LossSettings { box_loss: BoxLossKind::Saeiou, ..base };
        configs.extend([
            ("ciou", base),
            ("ciou+nwd", LossSettings { nwd_weight: 0.5, ..base }),
            ("rpiou", rpiou),
            ("rpiou+nwd+ot", LossSettings { nwd_weight: 0.5, dfl_ot_weight: 0.25, ..rpiou }),
            ("saeiou", saeiou),
            ("saeiou+nwd", LossSettings { nwd_weight: 0.5, ..saeiou }),
            ("ciou+crps", LossSettings { dfl_crps_weight: 0.5, ..base }),
            ("saeiou+nwd+crps", LossSettings { nwd_weight: 0.5, dfl_crps_weight: 0.5, ..saeiou }),
            ("ciou+ot+crps", LossSettings { dfl_ot_weight: 0.25, dfl_crps_weight: 0.5, ..base }),
            ("rpiou+ot+crps", LossSettings { dfl_ot_weight: 0.3, dfl_crps_weight: 0.4, ..rpiou }),
        ]);
    }

    for (idx, (tag, cfg)) in configs.iter().enumerate() {
        let mut rng = Rng::seed(1000 + idx as u64);
        let bx_cpu = Tensor::randn([b, 4 * cfg.reg_max, a], 0.0, 1.5, &mut rng);
        let cx_cpu = Tensor::rand_uniform([b, nc, a], -4.0, 1.5, &mut rng);
        let bx_vec = bx_cpu.to_vec::<f32>().unwrap();

        let bx = bx_cpu.to_device(dev).unwrap().requires_grad_();
        let cx = cx_cpu.to_device(dev).unwrap().requires_grad_();
        let (loss, asg) =
            folo_gpu::detect::detection_loss_with_assignment(&bx, &cx, &anchors, &gts, cfg).unwrap();
        let stats = loss.stats.to_vec::<f32>().unwrap();
        assert!(stats[4] > 0.0, "{tag} R={}: expected positives", cfg.reg_max);

        let picks = asg.picks.to_vec::<u32>().unwrap();
        let slots = asg.slots.to_vec::<u32>().unwrap();
        let grads = loss.total.backward().unwrap();
        let got_dbox = grads.get(&bx).unwrap().to_vec::<f32>().unwrap();

        let (want_box, want_dfl, want_dbox) =
            cpu_det_box_ref(&bx_vec, &pts, &strides, &gt_refs, &picks, &slots, cfg, 1.0);

        let box_err = (stats[1] as f64 - want_box).abs();
        let dfl_err = (stats[3] as f64 - want_dfl).abs();
        assert!(
            box_err <= 1e-5 + 1e-5 * want_box.abs(),
            "{tag} R={}: box got {} vs want {want_box} (err {box_err:e})",
            cfg.reg_max,
            stats[1]
        );
        assert!(
            dfl_err <= 1e-5 + 1e-5 * want_dfl.abs(),
            "{tag} R={}: dfl got {} vs want {want_dfl} (err {dfl_err:e})",
            cfg.reg_max,
            stats[3]
        );
        let scale = want_dbox.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0);
        for (i, (&g, &w)) in got_dbox.iter().zip(&want_dbox).enumerate() {
            let err = (g - w).abs();
            assert!(
                err <= 1e-5 * scale + 2e-5 * w.abs(),
                "{tag} R={} dbox[{i}]: got {g} vs want {w} (err {err:e}, scale {scale:e})",
                cfg.reg_max
            );
        }
    }
}

#[test]
fn det_box_extreme_logits_and_scales_parity() {
    let Some((ctx, dev, _guard)) = gpu_dev() else { return };
    let pts = vec![[3.5f32, 3.5]];
    let strides = vec![8.0f32];
    let anchors = AnchorTable { points: &pts, strides: &strides };
    let gt_boxes = vec![[16.0f32, 16.0, 40.0, 40.0]];
    let gt_labels = vec![0u32];
    let gts = [ImageGt { boxes: &gt_boxes, labels: &gt_labels }];
    let gt_refs = [(&gt_boxes[..], &gt_labels[..])];

    // 1. Sharp softmax + extreme OT-DFL tails + R=2 SAFE_SPLIT CRPS.
    let ext_cfg = |r, box_loss, gains, nwd, ot, crps| {
        let d = default_loss_settings(r);
        LossSettings {
            box_loss,
            gains,
            nwd_weight: nwd,
            dfl_ot_weight: ot,
            dfl_crps_weight: crps,
            tal: TalSettings { topk: 1, ..d.tal },
            ..d
        }
    };
    for (tag, pat, cfg) in [
        (
            "sharp_saeiou",
            vec![-89.0f32, 0.0, -1000.0, -1000.0],
            ext_cfg(4, BoxLossKind::Saeiou, [1e38, 0.0, 0.0], 0.0, 0.0, 0.0),
        ),
        (
            "sharp_rpiou",
            vec![-89.0, 0.0, 0.0, -1000.0],
            ext_cfg(4, BoxLossKind::Rpiou, [1e38, 0.0, 0.0], 0.0, 0.0, 0.0),
        ),
        (
            "extreme_ot_neg89",
            vec![-89.0, 0.0, 0.0, -1000.0],
            ext_cfg(4, BoxLossKind::Ciou, [0.0, 0.0, 1.0], 0.0, 1e38, 0.0),
        ),
        (
            "extreme_ot_neg1e38",
            vec![-1e38, -1e38, -1e38, -1e38, -1e38, 0.0],
            ext_cfg(6, BoxLossKind::Ciou, [0.0, 0.0, 1.0], 0.0, 0.25, 0.0),
        ),
        (
            "safe_split_r2_saeiou_crps",
            vec![0.35, -0.45],
            ext_cfg(2, BoxLossKind::Saeiou, [1e12, 0.0, 1.5], 0.5, 0.0, 0.5),
        ),
        (
            "safe_split_r2_rpiou_crps",
            vec![0.35, -0.45],
            ext_cfg(2, BoxLossKind::Rpiou, [1e12, 0.0, 1.5], 0.0, 0.0, 0.5),
        ),
    ] {
        let r = pat.len();
        let mut bx_data = Vec::with_capacity(4 * r);
        for _ in 0..4 {
            bx_data.extend_from_slice(&pat);
        }
        let bx = Tensor::from_vec(bx_data.clone(), [1, 4 * r, 1])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .requires_grad_();
        let cx = Tensor::zeros_with([1, 1, 1], CoreDType::F32, dev).unwrap().requires_grad_();
        let (loss, asg) =
            folo_gpu::detect::detection_loss_with_assignment(&bx, &cx, &anchors, &gts, &cfg).unwrap();
        let stats = loss.stats.to_vec::<f32>().unwrap();
        assert!(stats[0].is_finite() && stats[4] == 1.0, "{tag}: stats={stats:?}");
        let dbox = loss.total.backward().unwrap().get(&bx).unwrap().to_vec::<f32>().unwrap();
        assert!(dbox.iter().all(|v| v.is_finite()), "{tag}: non-finite dbox");
        assert!(dbox.iter().any(|v| v.abs() > 0.0), "{tag}: all-zero dbox");
        for side in 0..4 {
            let sum: f32 = (0..r).map(|k| dbox[side * r + k]).sum();
            let scale = (0..r).map(|k| dbox[side * r + k].abs()).fold(0.0f32, f32::max).max(1.0);
            assert!(sum.abs() <= 1e-3 * scale, "{tag} side {side}: softmax sum={sum} scale={scale}");
        }
        // For non-extreme `-1e38` case (where `exp(-1e38)` underflows f64 too), compare directly with f64 ref on `-89`.
        if tag != "extreme_ot_neg1e38" {
            let picks = asg.picks.to_vec::<u32>().unwrap();
            let slots = asg.slots.to_vec::<u32>().unwrap();
            let (_, _, want_dbox) =
                cpu_det_box_ref(&bx_data, &pts, &strides, &gt_refs, &picks, &slots, &cfg, 1.0);
            let scale = want_dbox.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0);
            for (i, (&g, &w)) in dbox.iter().zip(&want_dbox).enumerate() {
                assert!(
                    (g - w).abs() <= 2e-3 * scale + 2e-3 * w.abs(),
                    "{tag}[{i}]: got {g:e} vs want {w:e}"
                );
            }
        }
    }

    // Direct fixed-slot finite-difference gradient check on `kernels::detect::box_terms`
    // (isolates `det_box` from the TAL assigner's detached target score `t`).
    let mut rng = Rng::seed(7777);
    let bx0: Vec<f32> = (0..16).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let meta_u = [
        3.5f32.to_bits(),
        3.5f32.to_bits(),
        8.0f32.to_bits(),
        18.0f32.to_bits(),
        15.0f32.to_bits(),
        42.0f32.to_bits(),
        39.0f32.to_bits(),
        0u32,
        1u32,
    ];
    let meta_b = ctx.upload(bytemuck::cast_slice(&meta_u)).unwrap();
    let pick_b = ctx.upload(bytemuck::cast_slice(&[0u32, 0, 0])).unwrap();
    let slot_b = ctx.upload(bytemuck::cast_slice(&[0.75f32.to_bits(), 1u32])).unwrap();
    let grad_b = GpuTensor::from_slice(&ctx, &[1.0f32], &[1]).unwrap();
    for (tag, box_kind, nwd, ot, crps) in [
        ("fd_ciou_nwd", 0u32, 0.5f32, 0.0f32, 0.0f32),
        ("fd_rpiou_nwd_ot", 1, 0.5, 0.25, 0.0),
        ("fd_saeiou_crps", 2, 0.0, 0.0, 0.4),
    ] {
        let desc = DetectDesc {
            b: 1,
            a: 1,
            nc: 1,
            g: 1,
            k: 1,
            k2: 0,
            reg_max: 4,
            alpha: 0.5,
            beta: 6.0,
            eps: 1e-9,
            min_box_size: 0.0,
            eps_free: true,
            tal_nwd_weight: 0.0,
            mal_gamma: 0.0,
            cls_loss_kind: 0,
            cls_param0: 1.0,
            cls_param1: 1.0,
            box_nwd_weight: nwd,
            box_loss_kind: box_kind,
            rpiou_beta: 0.5,
            rpiou_kappa: 2.0,
            rpiou_delta: 0.5,
            dfl_ot_weight: ot,
            dfl_crps_weight: crps,
            box_gain: 7.5,
            dfl_gain: 1.5,
        };
        let mut st = [0.0f32; 12];
        (st[7], st[8], st[10], st[11]) = (1.0, desc.box_gain, desc.dfl_gain, 1.0);
        let stats_b = GpuTensor::from_slice(&ctx, &st, &[12]).unwrap();
        let bx_b = GpuTensor::from_slice(&ctx, &bx0, &[16]).unwrap();
        let dbox_b = GpuTensor::zeros(&ctx, &[16], DType::F32).unwrap();
        det_k::box_terms(
            &ctx,
            &desc,
            true,
            bx_b.raw(),
            meta_b.raw(),
            pick_b.raw(),
            slot_b.raw(),
            dbox_b.raw(),
            stats_b.raw(),
            grad_b.raw(),
        )
        .unwrap();
        let got = dbox_b.to_vec().unwrap();
        let eps = 2e-3f32;
        for idx in 0..16 {
            let eval = |delta: f32| -> f32 {
                let mut v = bx0.clone();
                v[idx] += delta;
                let tb = GpuTensor::from_slice(&ctx, &v, &[16]).unwrap();
                let out_b = GpuTensor::zeros(&ctx, &[5], DType::F32).unwrap();
                det_k::box_terms(
                    &ctx,
                    &desc,
                    false,
                    tb.raw(),
                    meta_b.raw(),
                    pick_b.raw(),
                    slot_b.raw(),
                    out_b.raw(),
                    stats_b.raw(),
                    grad_b.raw(),
                )
                .unwrap();
                let o = out_b.to_vec().unwrap();
                let ot_val = if o[2] == 0.0 { 0.0 } else { o[2] * 2.0f32.powf(o[3]) };
                desc.box_gain * o[0] + desc.dfl_gain * (-o[1] + ot * ot_val + crps * o[4])
            };
            let fd = (eval(eps) - eval(-eps)) / (2.0 * eps);
            assert!(
                (got[idx] - fd).abs() <= 5e-3 + 2e-2 * fd.abs(),
                "{tag} fd[{idx}]: got {} vs fd {fd}",
                got[idx]
            );
        }
    }
}

fn cpu_conv_ref(
    d: &Conv2dDesc,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    g: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let ((oh, ow), (kh, kw), (sh, sw)) = (d.output().unwrap(), d.win.kernel, d.win.stride);
    let ((ph, pw), (dh, dw), (cin_g, cout_g)) =
        (d.win.padding, d.win.dilation, (d.c_in / d.groups, d.c_out / d.groups));
    let mut y = vec![0.0f32; d.n * d.c_out * oh * ow];
    let (mut gx, mut gw) = (vec![0.0f64; x.len()], vec![0.0f64; w.len()]);
    for n in 0..d.n {
        for (co, &b_co) in b.iter().enumerate().take(d.c_out) {
            let grp = co / cout_g;
            for oy in 0..oh {
                for ox in 0..ow {
                    let yi = ((n * d.c_out + co) * oh + oy) * ow + ox;
                    let (mut acc, gv) = (b_co as f64, g[yi] as f64);
                    for ky in 0..kh {
                        let iy = (oy * sh + ky * dh) as isize - ph as isize;
                        if iy < 0 || iy >= d.h as isize {
                            continue;
                        }
                        for kx in 0..kw {
                            let ix = (ox * sw + kx * dw) as isize - pw as isize;
                            if ix < 0 || ix >= d.w as isize {
                                continue;
                            }
                            for ci in 0..cin_g {
                                let xi =
                                    ((n * d.c_in + grp * cin_g + ci) * d.h + iy as usize) * d.w + ix as usize;
                                let wi = ((co * cin_g + ci) * kh + ky) * kw + kx;
                                acc += x[xi] as f64 * w[wi] as f64;
                                gx[xi] += gv * w[wi] as f64;
                                gw[wi] += gv * x[xi] as f64;
                            }
                        }
                    }
                    y[yi] = acc as f32;
                }
            }
        }
    }
    (y, gx.into_iter().map(|v| v as f32).collect(), gw.into_iter().map(|v| v as f32).collect())
}

fn f16_round_slice(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect()
}

fn upload_dt(ctx: &GpuContext, data: &[f32], dt: DType) -> GpuTensor {
    let t = GpuTensor::from_slice(ctx, data, &[data.len()]).unwrap();
    if dt == DType::F16 { t.to_dtype(DType::F16).unwrap() } else { t }
}

#[test]
fn coop_conv_small_n_and_dx_parity_vs_cpu() {
    let Some((ctx, _, _guard)) = gpu_dev() else { return };
    if !ctx.caps().coop_f16 {
        eprintln!("skipping tensor-core conv test (coop_f16 unavailable)");
        return;
    }
    let prev_tc = ctx.tensor_cores();
    assert!(ctx.set_tensor_cores(true), "expected tensor cores to enable");

    let s1 = Window2d::square(3, 1, 1);
    let s2 = Window2d::square(3, 2, 1);
    let p1 = Window2d::square(1, 1, 0);
    let dil = Window2d { kernel: (3, 3), stride: (1, 1), padding: (2, 2), dilation: (2, 2) };
    let dil_s2 = Window2d { kernel: (3, 3), stride: (2, 2), padding: (2, 2), dilation: (2, 2) };
    let rect = Window2d { kernel: (1, 3), stride: (1, 1), padding: (0, 1), dilation: (1, 1) };
    let pad0 = Window2d::square(3, 1, 0);

    // P3 (8x8 n=64), P4 (4x4 n=16), P5 (2x2 n=4) at B=1,8,16 + 128x128 B=4 + groups/dilation/pad0/stride2/1x1/rect/ragged/split-K
    type ConvCase = (usize, usize, usize, usize, usize, usize, Window2d, DType);
    let cases: &[ConvCase] = &[
        (1, 64, 8, 8, 64, 1, s1, DType::F16),
        (8, 64, 8, 8, 64, 1, s1, DType::F16),
        (16, 64, 8, 8, 64, 1, s1, DType::F16),
        (1, 128, 4, 4, 128, 1, s1, DType::F16),
        (8, 128, 4, 4, 128, 1, s1, DType::F16),
        (16, 128, 4, 4, 128, 1, s1, DType::F16),
        (1, 128, 2, 2, 128, 1, s1, DType::F16),
        (8, 128, 2, 2, 128, 1, s1, DType::F16),
        (16, 128, 2, 2, 128, 1, s1, DType::F16),
        (8, 16, 4, 4, 16, 1, s1, DType::F16),
        (8, 32, 4, 4, 32, 1, s1, DType::F16),
        (8, 64, 4, 4, 128, 1, p1, DType::F16),
        (16, 128, 2, 2, 64, 1, p1, DType::F16),
        (8, 64, 8, 8, 128, 1, s2, DType::F16),
        (8, 128, 4, 4, 128, 1, s2, DType::F16),
        (4, 64, 16, 16, 64, 1, s1, DType::F16),
        (4, 128, 8, 8, 128, 1, s1, DType::F16),
        (4, 128, 4, 4, 128, 1, s1, DType::F16),
        (4, 64, 8, 8, 96, 2, s1, DType::F16),
        (4, 32, 8, 8, 48, 1, dil, DType::F16),
        (2, 19, 8, 8, 29, 1, dil_s2, DType::F16),
        (4, 35, 6, 6, 43, 1, rect, DType::F16),
        (4, 24, 6, 6, 36, 1, pad0, DType::F16),
        (1, 64, 20, 20, 128, 1, s1, DType::F16),
        (4, 32, 8, 8, 64, 1, s1, DType::F32),
        (4, 32, 8, 8, 64, 2, s2, DType::F32),
    ];

    for (i, &(n, c_in, h, w, c_out, groups, win, dt)) in cases.iter().enumerate() {
        let d = Conv2dDesc { n, c_in, h, w, c_out, groups, win, act: UnaryOp::Identity, dtype: dt };
        let (oh, ow) = d.output().unwrap();
        let mut rng = Rng::seed(2000 + i as u64);
        let mk = |len: usize, rng: &mut Rng| {
            let v: Vec<f32> = (0..len).map(|_| rng.uniform(-0.5, 0.5)).collect();
            if dt == DType::F16 { f16_round_slice(&v) } else { v }
        };
        let x = mk(n * c_in * h * w, &mut rng);
        let wt = mk(c_out * (c_in / groups) * win.kernel.0 * win.kernel.1, &mut rng);
        let bias = mk(c_out, &mut rng);
        let grad = mk(n * c_out * oh * ow, &mut rng);

        let (want_y, want_dx, want_dw) = cpu_conv_ref(&d, &x, &wt, &bias, &grad);

        let gx = upload_dt(&ctx, &x, dt);
        let gw = upload_dt(&ctx, &wt, dt);
        let gb = upload_dt(&ctx, &bias, dt);
        let gg = upload_dt(&ctx, &grad, dt);
        let gy = GpuTensor::zeros(&ctx, &[want_y.len()], dt).unwrap();
        let gdx = GpuTensor::zeros(&ctx, &[want_dx.len()], dt).unwrap();
        let gdw = GpuTensor::zeros(&ctx, &[want_dw.len()], DType::F32).unwrap();

        conv::conv2d(&ctx, &d, gx.raw(), gw.raw(), Some(gb.raw()), gy.raw()).unwrap();
        conv::conv2d_backward_input(&ctx, &d, gg.raw(), gw.raw(), gdx.raw()).unwrap();
        conv::conv2d_backward_weight_as(&ctx, &d, gx.raw(), gg.raw(), gdw.raw(), DType::F32).unwrap();

        let (atol, rtol) = if dt == DType::F16 { (2e-2, 2e-2) } else { (1e-3, 1e-4) };
        for (name, got, want) in [
            ("fwd", gy.to_vec().unwrap(), &want_y),
            ("dx", gdx.to_vec().unwrap(), &want_dx),
            ("dw", gdw.to_vec().unwrap(), &want_dw),
        ] {
            for (j, (&a, &b)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= atol + rtol * b.abs(),
                    "case {i} ({n}x{c_in}x{h}x{w}->{c_out} g={groups} {dt:?}) {name}[{j}]: got {a} want {b}"
                );
            }
        }
    }
    ctx.set_tensor_cores(prev_tc);
}

#[test]
fn coop_tile_selection_zero_permute_dx_and_split_threshold() {
    // 1. Batched & unbatched small-N tile selection.
    assert_eq!(coop::pick_config_conv_batched(16, 4, 8), CoopConfig::C16X32);
    assert_eq!(coop::pick_config_conv_batched(16, 16, 16), CoopConfig::C16X32);
    assert_eq!(coop::pick_config_conv_batched(16, 64, 8), CoopConfig::C16X64);
    assert_eq!(coop::pick_config_conv_batched(32, 16, 8), CoopConfig::C32X32);
    assert_eq!(coop::pick_config_conv_batched(32, 64, 8), CoopConfig::C32X64);
    assert_eq!(coop::pick_config_conv_batched(128, 4, 16), CoopConfig::C32X32);
    assert_eq!(coop::pick_config_conv_batched(128, 16, 8), CoopConfig::C32X32);
    assert_eq!(coop::pick_config_conv_batched(128, 64, 8), CoopConfig::C32X64);
    assert_eq!(coop::pick_config_conv_batched(128, 400, 1), CoopConfig::C32X32);
    assert_eq!(coop::pick_config_conv_batched(128, 400, 16), CoopConfig::C64X64);
    assert_eq!(coop::pick_config_conv_batched(128, 6400, 16), CoopConfig::C64X128);

    let Some((ctx, _, _guard)) = gpu_dev() else { return };
    if !ctx.caps().coop_f16 {
        return;
    }
    let prev_tc = ctx.tensor_cores();
    assert!(ctx.set_tensor_cores(true));
    let s1 = Window2d::square(3, 1, 1);

    // 2. Zero-permute dx + compact tiles on 64x64 B=8 P4 (n=16), P5 (n=4), P3 (n=64) and split-K 20x20.
    for (n, c_in, h, w, c_out, want_bm, want_bn, want_split) in [
        (1, 256, 2, 2, 256, 32, 32, false),
        (1, 128, 4, 4, 128, 32, 32, false),
        (8, 128, 4, 4, 128, 32, 32, true),
        (8, 64, 8, 8, 64, 32, 64, true),
        (8, 16, 4, 4, 16, 16, 32, false),
        (1, 64, 20, 20, 128, 32, 32, true),
    ] {
        let d = Conv2dDesc {
            n,
            c_in,
            h,
            w,
            c_out,
            groups: 1,
            win: s1,
            act: UnaryOp::Identity,
            dtype: DType::F16,
        };
        let x = GpuTensor::zeros(&ctx, &[n * c_in * h * w], DType::F16).unwrap();
        let wt = GpuTensor::zeros(&ctx, &[c_out * c_in * 9], DType::F16).unwrap();
        let y = GpuTensor::zeros(&ctx, &[n * c_out * h * w], DType::F16).unwrap();

        ctx.trace_begin();
        conv::conv2d(&ctx, &d, x.raw(), wt.raw(), None, y.raw()).unwrap();
        let fwd_ops = ctx.trace_end();
        let fwd_has_split = fwd_ops.iter().any(|o| o.name == "conv_split_finish");
        if n == 1 && c_out * h * w < 8_000 {
            assert!(!fwd_has_split, "tiny {n}x{c_out}x{h}x{w} fwd should not launch conv_split_finish");
        }

        ctx.trace_begin();
        conv::conv2d_backward_input(&ctx, &d, y.raw(), wt.raw(), x.raw()).unwrap();
        let dx_ops = ctx.trace_end();
        assert!(!dx_ops.iter().any(|o| o.name == "permute"), "coop dx {n}x{c_in}x{h}x{w} must not permute");
        let coop_op = dx_ops.iter().find(|o| o.name == "coop_gemm").expect("expected coop_gemm in dx");
        assert!(coop_op.spec.contains("DX_DIRECT_W=1"), "missing DX_DIRECT_W=1: {}", coop_op.spec);
        assert!(
            coop_op.spec.contains(&format!("BM={want_bm}"))
                && coop_op.spec.contains(&format!("BN={want_bn}")),
            "dx {n}x{c_in}x{h}x{w}->{c_out}: expected {want_bm}x{want_bn}, got {}",
            coop_op.spec
        );
        let dx_has_split = dx_ops.iter().any(|o| o.name == "conv_split_finish");
        assert_eq!(dx_has_split, want_split, "dx {n}x{c_in}x{h}x{w}->{c_out}: split mismatch");
    }
    ctx.set_tensor_cores(prev_tc);
}
