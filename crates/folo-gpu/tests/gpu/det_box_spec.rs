//! Parity, edge-case, and finite-difference gradient tests for `det_box` specialization, register-footprint
//! optimization, and OT-DFL / CRPS / R-PIoU / S-AEIoU fast-path and exponent-split safety.

use folo_core::rng::Rng;
use folo_core::{DType as CoreDType, Tensor};
use folo_gpu::detect::{AnchorTable, BoxLossKind, ImageGt, LossSettings, TalSettings};
use folo_gpu::kernels::detect::{self as det_k, DetectDesc};
use folo_gpu::{DType, GpuBuffer, GpuContext, GpuTensor};

use super::{
    TEST_LOCK, assert_slice_close, leaf_vec, loss_settings, make_grid_anchors, rand_u, shared_gpu_locked,
    zeros_on,
};

fn w_cmp(a: f64, b: f64, less: bool) -> f64 {
    if (less && a < b) || (!less && a > b) {
        1.0
    } else if a == b {
        0.5
    } else {
        0.0
    }
}

fn focal_iou(a: [f64; 4], b: [f64; 4], beta: f64, scale_norm: bool) -> (f64, [f64; 4], f64, f64) {
    const EPS: f64 = 1e-7;
    let (w1, h1) = ((a[2] - a[0]).max(0.0), (a[3] - a[1]).max(0.0));
    let (w2, h2) = ((b[2] - b[0]).max(0.0), (b[3] - b[1]).max(0.0));
    let (sx, sy, eps) = if scale_norm {
        let sx = if w1.max(w2) > 1e6 { 1.0 / w1.max(w2) } else { 1.0 };
        let sy = if h1.max(h2) > 1e6 { 1.0 / h1.max(h2) } else { 1.0 };
        (sx, sy, (EPS * sx * sy).max(1e-30))
    } else {
        (1.0, 1.0, EPS)
    };
    let (w1s, w2s, h1s, h2s) = (w1 * sx, w2 * sx, h1 * sy, h2 * sy);
    let (ix, iy) = (a[2].min(b[2]) - a[0].max(b[0]), a[3].min(b[3]) - a[1].max(b[1]));
    let (iws, ihs) = (ix.max(0.0) * sx, iy.max(0.0) * sy);
    let (a1, a2, inter) = (w1s * h1s, w2s * h2s, iws * ihs);
    let (uni, def) = (a1 + a2 - inter + eps, (a1 - inter).max(0.0) + (a2 - inter).max(0.0) + eps);
    let iou = inter / uni;
    let gu = -(1.0 - beta + 2.0 * beta * iou);
    let (gx, gy) = ((gu * sx) / uni, (gu * sy) / uni);
    let (h1a, w1a) = (if a[2] > a[0] { h1s } else { 0.0 }, if a[3] > a[1] { w1s } else { 0.0 });
    let (cx1, cx2) = if ix > 0.0 { (w_cmp(a[0], b[0], false), w_cmp(a[2], b[2], true)) } else { (0.0, 0.0) };
    let (cy1, cy2) = if iy > 0.0 { (w_cmp(a[1], b[1], false), w_cmp(a[3], b[3], true)) } else { (0.0, 0.0) };
    let g = [
        -gx * ((inter * (2.0 * cx1 * ihs - h1a) + def * cx1 * ihs) / uni),
        -gy * ((inter * (2.0 * cy1 * iws - w1a) + def * cy1 * iws) / uni),
        gx * ((inter * (2.0 * cx2 * ihs - h1a) + def * cx2 * ihs) / uni),
        gy * ((inter * (2.0 * cy2 * iws - w1a) + def * cy2 * iws) / uni),
    ];
    ((def / uni) * (1.0 + beta * iou), g, w2, h2)
}

fn lse_range(xs: &[f64], r: std::ops::Range<usize>) -> (f64, f64) {
    let mx = r.clone().map(|i| xs[i]).fold(f64::NEG_INFINITY, f64::max);
    (mx, r.map(|i| (xs[i] - mx).exp()).sum())
}

fn ot_cut(xs: &[f64], r: usize, cut: usize, ju: usize) -> (f64, (f64, f64), (f64, f64)) {
    let (p, s) = (lse_range(xs, 0..cut + 1), lse_range(xs, cut + 1..r));
    let dc = if cut < ju { (p.0 - s.0) + (p.1 / s.1).ln() } else { (s.0 - p.0) + (s.1 / p.1).ln() };
    (dc, p, s)
}

fn crps_errors(p: &[f64], r: usize, ju: usize, l: f64) -> (Vec<f64>, f64) {
    let (mut e, mut fm, mut sm) = (vec![0.0f64; r], 0.0, 0.0);
    for (k, &pk) in p.iter().enumerate().take(ju + 1) {
        fm += pk;
        if k < ju {
            e[k] = fm;
        }
    }
    for k in (ju + 1..r).rev() {
        sm += p[k];
        if k - 1 > ju {
            e[k - 1] = -sm;
        }
    }
    e[ju] = if l > 0.5 { (1.0 - l) - sm } else { fm - l };
    let loss = e[..r - 1].iter().map(|v| v * v).sum();
    (e, loss)
}

fn cpu_box_loss(kind: BoxLossKind, pd: [f64; 4], tb: [f64; 4], s: &LossSettings) -> (f64, [f64; 4]) {
    let vk = 4.0 / (std::f64::consts::PI * std::f64::consts::PI);
    match kind {
        BoxLossKind::Ciou => {
            const EPS: f64 = 1e-7;
            let (w1r, h1r) = (pd[2] - pd[0], pd[3] - pd[1]);
            let (w1, h1) = (w1r.max(0.0), h1r.max(0.0) + EPS);
            let (w2, h2) = ((tb[2] - tb[0]).max(0.0), (tb[3] - tb[1]).max(0.0) + EPS);
            let (ix, iy) = (pd[2].min(tb[2]) - pd[0].max(tb[0]), pd[3].min(tb[3]) - pd[1].max(tb[1]));
            let (iw, ih) = (ix.max(0.0), iy.max(0.0));
            let inter = iw * ih;
            let (unir, uni) = (w1 * h1 + w2 * h2 - inter, (w1 * h1 + w2 * h2 - inter).max(0.0) + EPS);
            let iou = inter / uni;
            let (cwr, chr) = (pd[2].max(tb[2]) - pd[0].min(tb[0]), pd[3].max(tb[3]) - pd[1].min(tb[1]));
            let (cw, ch) = (cwr.max(0.0), chr.max(0.0));
            let c2 = cw * cw + ch * ch + EPS;
            let (dx, dy) = (tb[0] + tb[2] - pd[0] - pd[2], tb[1] + tb[3] - pd[1] - pd[3]);
            let (rho2, r1) = ((dx * dx + dy * dy) * 0.25, w1 / h1);
            let dd = (w2 / h2).atan() - r1.atan();
            let v = vk * dd * dd;
            let alpha = v / (v - iou + (1.0 + EPS)).max(EPS);
            let gu = if unir >= 0.0 { inter / (uni * uni) } else { 0.0 };
            let (gi, gr1) = (-1.0 / uni - gu, -alpha * vk * 2.0 * dd / (1.0 + r1 * r1));
            let (gw1, gh1) = (
                if w1r >= 0.0 { gu * h1 + gr1 / h1 } else { 0.0 },
                if h1r >= 0.0 { gu * w1 - gr1 * r1 / h1 } else { 0.0 },
            );
            let (gix, giy) = (if ix > 0.0 { gi * ih } else { 0.0 }, if iy > 0.0 { gi * iw } else { 0.0 });
            let (gcw, gch) = (
                if cwr >= 0.0 { -rho2 / (c2 * c2) * 2.0 * cw } else { 0.0 },
                if chr >= 0.0 { -rho2 / (c2 * c2) * 2.0 * ch } else { 0.0 },
            );
            let (gdx, gdy) = (0.5 * dx / c2, 0.5 * dy / c2);
            let g = [
                -gw1 - gix * w_cmp(pd[0], tb[0], false) - gcw * w_cmp(pd[0], tb[0], true) - gdx,
                -gh1 - giy * w_cmp(pd[1], tb[1], false) - gch * w_cmp(pd[1], tb[1], true) - gdy,
                gw1 + gix * w_cmp(pd[2], tb[2], true) + gcw * w_cmp(pd[2], tb[2], false) - gdx,
                gh1 + giy * w_cmp(pd[3], tb[3], true) + gch * w_cmp(pd[3], tb[3], false) - gdy,
            ];
            (1.0 - (iou - (rho2 / c2 + v * alpha)), g)
        }
        BoxLossKind::Rpiou => {
            let (focal, mut g, w2, h2) = focal_iou(pd, tb, s.rpiou_beta as f64, false);
            let (kp, d0) = (s.rpiou_kappa as f64, s.rpiou_delta as f64);
            let (dxd, dyd) = (w2 * w2 + d0 * d0, h2 * h2 + d0 * d0);
            let (dx1, dy1, dx2, dy2) = (pd[0] - tb[0], pd[1] - tb[1], pd[2] - tb[2], pd[3] - tb[3]);
            let ke2 = kp * 0.25 * ((dx1 * dx1 + dx2 * dx2) / dxd + (dy1 * dy1 + dy2 * dy2) / dyd);
            let edge = if ke2.is_finite() { ke2.min(1e16) / (1.0 + ke2.min(1e16)) } else { 1.0 };
            if ke2.is_finite() && ke2 < 1e16 {
                let c = 0.5 * kp / ((1.0 + ke2) * (1.0 + ke2));
                for (i, (dv, den)) in [(dx1, dxd), (dy1, dyd), (dx2, dxd), (dy2, dyd)].into_iter().enumerate()
                {
                    g[i] += c * dv / den;
                }
            }
            (focal + edge, g)
        }
        BoxLossKind::Saeiou => {
            let (focal, mut g, w2, h2) = focal_iou(pd, tb, s.rpiou_beta as f64, true);
            let (rk, d0) = ((s.rpiou_kappa as f64).sqrt(), s.rpiou_delta as f64);
            let (sx, sy, inv) = (w2 + d0, h2 + d0, 1.0 / (w2 + h2 + 2.0 * d0));
            let qt = |u: f64| {
                let q = 1.0 / (1.0 + u * u).sqrt();
                (q, u * q)
            };
            let ps = [
                qt(rk * (pd[0] - tb[0]) / sx),
                qt(rk * (pd[1] - tb[1]) / sy),
                qt(rk * (pd[2] - tb[2]) / sx),
                qt(rk * (pd[3] - tb[3]) / sy),
            ];
            let phi = |(q, tv): (f64, f64)| (tv * tv) / (1.0 + q);
            let edge = 0.5 * inv * (sx * (phi(ps[0]) + phi(ps[2])) + sy * (phi(ps[1]) + phi(ps[3])));
            (0..4).for_each(|i| g[i] += 0.5 * rk * inv * ps[i].1 * ps[i].0 * ps[i].0);
            (focal + edge, g)
        }
    }
}

fn cpu_det_box_ref(
    raw: &[f32],
    (pts, strs): (&[[f32; 2]], &[f32]),
    gts: &[(&[[f32; 4]], &[u32])],
    (picks, slots): (&[u32], &[u32]),
    s: &LossSettings,
    g_up: f64,
) -> (f64, f64, Vec<f32>) {
    let (bsz, asz, kt, r) = (gts.len(), pts.len(), s.tal.topk, s.reg_max);
    let gm = gts.iter().map(|(bx, _)| bx.len()).max().unwrap_or(0);
    let nsl = bsz * gm * kt;
    let tss = (0..nsl)
        .filter(|&i| slots[2 * i + 1] == 1)
        .map(|i| f32::from_bits(slots[2 * i]) as f64)
        .sum::<f64>()
        .max(1.0);
    let (sbox, sdfl) =
        ((bsz as f64 / tss) * s.gains[0] as f64 * g_up, (bsz as f64 / tss) * s.gains[2] as f64 * g_up);
    let (mut s_bx, mut s_ce, mut s_ot, mut s_cr) = (0.0f64, 0.0, 0.0, 0.0);
    let (mut dbox, hi) = (vec![0.0f32; raw.len()], r as f64 - 1.01);

    for si in 0..nsl {
        let t = f32::from_bits(slots[2 * si]) as f64;
        if slots[2 * si + 1] != 1 || t == 0.0 {
            continue;
        }
        let (gi, a) = (si / kt, picks[3 * si] as usize);
        let (b, g_i) = (gi / gm, gi % gm);
        let ((ax, ay), st) = ((pts[a][0] as f64, pts[a][1] as f64), strs[a] as f64);
        let (inv, base, wt) = (1.0 / st, b * 4 * r * asz + a, t * 0.25);
        let tb = gts[b].0[g_i].map(|v| v as f64 * inv);
        let ltrb = [ax - tb[0], ay - tb[1], tb[2] - ax, tb[3] - ay];
        let (mut xr, mut p) = ([[0.0f64; 32]; 4], [[0.0f64; 32]; 4]);
        let (mut ks, mut d, mut jl, mut lraw) = ([0usize; 4], [0.0f64; 4], [0usize; 4], [0.0f64; 4]);
        let mut scrps: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::new());

        for side in 0..4 {
            let sb = side * r;
            let (mut m, mut kst) = (raw[base + sb * asz] as f64, 0usize);
            for k in 0..r {
                let x = raw[base + (sb + k) * asz] as f64;
                xr[side][k] = x;
                if x > m {
                    (m, kst) = (x, k);
                }
            }
            let mut z = 0.0f64;
            for k in 0..r {
                p[side][k] = (xr[side][k] - m).exp();
                z += p[side][k];
            }
            let mut dist = 0.0f64;
            for (k, pk) in p[side].iter_mut().enumerate().take(r) {
                *pk /= z;
                dist += *pk * k as f64;
            }
            (ks[side], d[side]) = (kst, dist);
            let dt = ltrb[side].clamp(0.0, hi);
            let j = dt.max(0.0).floor();
            let (l, ju, lz) = (j + 1.0 - dt, j as usize, z.ln());
            (jl[side], lraw[side]) = (ju, l);
            s_ce += (((xr[side][ju] - m) - lz) * l + ((xr[side][ju + 1] - m) - lz) * (1.0 - l)) * wt;
            if s.dfl_crps_weight > 0.0 {
                let (e, cl) = crps_errors(&p[side], r, ju, l);
                scrps[side] = e;
                s_cr += wt * cl;
            }
            if s.dfl_ot_weight > 0.0 && r > 2 {
                s_ot += wt
                    * (0..r - 1)
                        .filter(|&k| k != ju)
                        .map(|k| {
                            let dc = ot_cut(&xr[side], r, k, ju).0;
                            if dc >= 0.0 { dc + (-dc).exp().ln_1p() } else { dc.exp().ln_1p() }
                        })
                        .sum::<f64>();
            }
        }
        let pd = [ax - d[0], ay - d[1], ax + d[2], ay + d[3]];
        let lam = if s.nwd_weight > 0.0 {
            let (gw, gh) = (((tb[2] - tb[0]) * st).max(0.0), ((tb[3] - tb[1]) * st).max(0.0));
            s.nwd_weight as f64 * (-(gw * gh) / 576.0).exp()
        } else {
            0.0
        };
        let (lb, mut gxy) = cpu_box_loss(s.box_loss, pd, tb, s);
        gxy.iter_mut().for_each(|g| *g *= t * sbox * (1.0 - lam));
        let mut lbox = lb;
        if lam > 0.0 {
            let cs = 12.8 * inv;
            let (dcx, dcy) = (0.5 * (pd[0] + pd[2] - tb[0] - tb[2]), 0.5 * (pd[1] + pd[3] - tb[1] - tb[3]));
            let (dw, dh) = ((pd[2] - pd[0]) - (tb[2] - tb[0]), (pd[3] - pd[1]) - (tb[3] - tb[1]));
            let dist = (dcx * dcx + dcy * dcy + 0.25 * (dw * dw + dh * dh) + 1e-6).sqrt();
            let nwd = (-dist / cs).exp();
            lbox = (1.0 - lam) * lb + lam * (1.0 - nwd);
            let gn = t * sbox * lam * nwd / (2.0 * cs * dist);
            for (i, dv) in
                [dcx - 0.5 * dw, dcy - 0.5 * dh, dcx + 0.5 * dw, dcy + 0.5 * dh].into_iter().enumerate()
            {
                gxy[i] += gn * dv;
            }
        }
        s_bx += lbox * t;
        let gd = [-gxy[0], -gxy[1], gxy[2], gxy[3]];
        for side in 0..4 {
            let (sb, ju, ls, kst) = (side * r, jl[side], lraw[side], ks[side]);
            let (wl, wr) = (ls * wt, (1.0 - ls) * wt);
            let delta: f64 = (1..r)
                .map(|m| {
                    m as f64
                        * (if kst + m < r { p[side][kst + m] } else { 0.0 }
                            - if m <= kst { p[side][kst - m] } else { 0.0 })
                })
                .sum();
            let (mut cg, mut cgbar) = (vec![0.0f64; r], 0.0f64);
            if s.dfl_crps_weight > 0.0 {
                let mut acc = 0.0;
                for cm in (0..r - 1).rev() {
                    acc += 2.0 * scrps[side][cm];
                    cg[cm] = acc;
                    cgbar += p[side][cm] * acc;
                }
            }
            let mut otg = vec![0.0f64; r];
            if s.dfl_ot_weight > 0.0 && r > 2 {
                for cut in (0..r - 1).filter(|&c| c != ju) {
                    let (dc, (pm, pa), (sm, sa)) = ot_cut(&xr[side], r, cut, ju);
                    let sig = if dc >= 0.0 {
                        1.0 / (1.0 + (-dc).exp())
                    } else {
                        let e = dc.exp();
                        e / (1.0 + e)
                    };
                    let sgn = if cut < ju { 1.0 } else { -1.0 };
                    (0..=cut).for_each(|i| otg[i] += sgn * sig * (xr[side][i] - pm).exp() / pa);
                    (cut + 1..r).for_each(|i| otg[i] -= sgn * sig * (xr[side][i] - sm).exp() / sa);
                }
            }
            for k in 0..r {
                let q = p[side][k];
                let kd = if k == kst { -delta } else { (k as isize - kst as isize) as f64 - delta };
                let mut gk = gd[side] * q * kd + sdfl * (wl + wr) * q;
                if k == ju {
                    gk -= sdfl * wl;
                }
                if k == ju + 1 {
                    gk -= sdfl * wr;
                }
                if s.dfl_crps_weight > 0.0 {
                    gk += sdfl * s.dfl_crps_weight as f64 * wt * q * (cg[k] - cgbar);
                }
                if s.dfl_ot_weight > 0.0 && r > 2 {
                    gk += sdfl * s.dfl_ot_weight as f64 * wt * otg[k];
                }
                dbox[base + (sb + k) * asz] = gk as f32;
            }
        }
    }
    (
        (s_bx / tss) * s.gains[0] as f64,
        (-s_ce / tss + (s_ot * s.dfl_ot_weight as f64 + s_cr * s.dfl_crps_weight as f64) / tss)
            * s.gains[2] as f64,
        dbox,
    )
}

fn slot_desc(bk: u32, (nwd, ot, crps): (f32, f32, f32), (bg, dg): (f32, f32)) -> DetectDesc {
    DetectDesc {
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
        stal_min_px: 0.0,
        eps_free: true,
        tal_nwd_weight: 0.0,
        mal_gamma: 0.0,
        cls_loss_kind: 0,
        cls_param0: 1.0,
        cls_param1: 1.0,
        box_nwd_weight: nwd,
        box_loss_kind: bk,
        rpiou_beta: 0.5,
        rpiou_kappa: 2.0,
        rpiou_delta: 0.5,
        dfl_ot_weight: ot,
        dfl_crps_weight: crps,
        box_gain: bg,
        dfl_gain: dg,
        has_gt_weights: false,
        box_dtype: DType::F32,
        cls_dtype: DType::F32,
    }
}

fn slot_meta(anc: [f32; 2], st: f32, gt: [f32; 4]) -> [u32; 9] {
    let f = [anc[0], anc[1], st, gt[0], gt[1], gt[2], gt[3]].map(f32::to_bits);
    [f[0], f[1], f[2], f[3], f[4], f[5], f[6], 0, 1]
}

fn topk1(r: usize, box_loss: BoxLossKind, gains: [f32; 3], (nwd, ot, crps): (f32, f32, f32)) -> LossSettings {
    let d = loss_settings(r, 10, true);
    LossSettings {
        box_loss,
        gains,
        nwd_weight: nwd,
        dfl_ot_weight: ot,
        dfl_crps_weight: crps,
        tal: TalSettings { topk: 1, ..d.tal },
        ..d
    }
}

fn run_terms(
    ctx: &GpuContext,
    d: &DetectDesc,
    bwd: bool,
    bx: &GpuTensor,
    bufs: [&GpuBuffer; 3],
    ts: [&GpuTensor; 3],
) {
    det_k::box_terms(
        ctx,
        d,
        bwd,
        bx.raw(),
        bufs[0].raw(),
        bufs[1].raw(),
        bufs[2].raw(),
        ts[0].raw(),
        ts[1].raw(),
        ts[2].raw(),
    )
    .unwrap();
}

#[test]
fn det_box_all_variants_parity_vs_cpu_f64() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((_guard, _, dev)) = shared_gpu_locked() else { return };
    let (pts, strs) = make_grid_anchors(64, &[8, 16, 32]);
    let (a, b, nc) = (pts.len(), 4usize, 4usize);
    let gtd = [
        (vec![[6.0, 8.0, 26.0, 30.0], [32.0, 24.0, 58.0, 56.0]], vec![0u32, 2]),
        (vec![[10.0, 12.0, 22.0, 26.0], [40.0, 4.0, 60.0, 24.0], [18.0, 36.0, 44.0, 60.0]], vec![1, 3, 0]),
        (vec![], vec![]),
        (vec![[4.0, 4.0, 56.0, 52.0], [28.0, 28.0, 36.0, 38.0]], vec![2, 1]),
    ];
    let gts: Vec<_> =
        gtd.iter().map(|(bx, lb)| ImageGt { boxes: bx, labels: lb, ..Default::default() }).collect();
    let gtr: Vec<_> = gtd.iter().map(|(bx, lb)| (bx.as_slice(), lb.as_slice())).collect();
    let anc = AnchorTable { points: &pts, strides: &strs };

    let mut idx = 0u64;
    for rm in [2usize, 8, 16] {
        let base = loss_settings(rm, 10, true);
        let (rp, sa) = (
            LossSettings { box_loss: BoxLossKind::Rpiou, ..base },
            LossSettings { box_loss: BoxLossKind::Saeiou, ..base },
        );
        for (tag, cfg) in [
            ("ciou", base),
            ("ciou+nwd", LossSettings { nwd_weight: 0.5, ..base }),
            ("rpiou", rp),
            ("rpiou+nwd+ot", LossSettings { nwd_weight: 0.5, dfl_ot_weight: 0.25, ..rp }),
            ("saeiou", sa),
            ("saeiou+nwd+crps", LossSettings { nwd_weight: 0.5, dfl_crps_weight: 0.5, ..sa }),
            ("ciou+ot+crps", LossSettings { dfl_ot_weight: 0.25, dfl_crps_weight: 0.5, ..base }),
            ("rpiou+ot+crps", LossSettings { dfl_ot_weight: 0.3, dfl_crps_weight: 0.4, ..rp }),
        ] {
            let mut rng = Rng::seed(1000 + idx);
            idx += 1;
            let (bxc, cxc) =
                (Tensor::randn([b, 4 * rm, a], 0.0, 1.5, &mut rng), rand_u([b, nc, a], -4.0, 1.5, &mut rng));
            let bxv = bxc.to_vec::<f32>().unwrap();
            let (bx, cx) =
                (bxc.to_device(dev).unwrap().requires_grad_(), cxc.to_device(dev).unwrap().requires_grad_());
            let (loss, asg) =
                folo_gpu::detect::detection_loss_with_assignment(&bx, &cx, &anc, &gts, &cfg).unwrap();
            let st = loss.stats.to_vec::<f32>().unwrap();
            assert!(st[4] > 0.0, "{tag} R={rm}");
            let got = loss.total.backward().unwrap().get(&bx).unwrap().to_vec::<f32>().unwrap();
            let (pk, sl) = (asg.picks.to_vec::<u32>().unwrap(), asg.slots.to_vec::<u32>().unwrap());
            let (wb, wd, wdb) = cpu_det_box_ref(&bxv, (&pts, &strs), &gtr, (&pk, &sl), &cfg, 1.0);
            assert!((st[1] as f64 - wb).abs() <= 1e-5 + 1e-5 * wb.abs(), "{tag} box");
            assert!((st[3] as f64 - wd).abs() <= 1e-5 + 1e-5 * wd.abs(), "{tag} dfl");
            let sc = wdb.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0);
            assert_slice_close(&got, &wdb, 1e-5 * sc, 2e-5, tag);
        }
    }
}

#[test]
fn det_box_extreme_logits_fd_and_ot_split_regressions() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((_guard, ctx, dev)) = shared_gpu_locked() else { return };
    let (pts, strs, pku) = ([[3.5f32, 3.5]], [8.0f32], [0u32, 0, 0]);
    let (anc, gtb, gtl) =
        (AnchorTable { points: &pts, strides: &strs }, [[16.0f32, 16.0, 40.0, 40.0]], [0u32]);
    let (gts, gtr) = ([ImageGt { boxes: &gtb, labels: &gtl, ..Default::default() }], [(&gtb[..], &gtl[..])]);

    for (tag, pat, cfg) in [
        (
            "sharp_saeiou",
            &[-89.0f32, 0.0, -1000.0, -1000.0][..],
            topk1(4, BoxLossKind::Saeiou, [1e38, 0.0, 0.0], (0.0, 0.0, 0.0)),
        ),
        (
            "sharp_rpiou",
            &[-89.0, 0.0, 0.0, -1000.0],
            topk1(4, BoxLossKind::Rpiou, [1e38, 0.0, 0.0], (0.0, 0.0, 0.0)),
        ),
        (
            "ot_neg89",
            &[-89.0, 0.0, 0.0, -1000.0],
            topk1(4, BoxLossKind::Ciou, [0.0, 0.0, 1.0], (0.0, 1e38, 0.0)),
        ),
        (
            "ot_neg1e38",
            &[-1e38, -1e38, -1e38, -1e38, -1e38, 0.0],
            topk1(6, BoxLossKind::Ciou, [0.0, 0.0, 1.0], (0.0, 0.25, 0.0)),
        ),
        ("split_r2_sa", &[0.35, -0.45], topk1(2, BoxLossKind::Saeiou, [1e12, 0.0, 1.5], (0.5, 0.0, 0.5))),
        ("split_r2_rp", &[0.35, -0.45], topk1(2, BoxLossKind::Rpiou, [1e12, 0.0, 1.5], (0.0, 0.0, 0.5))),
    ] {
        let r = pat.len();
        let bxd: Vec<f32> = (0..4).flat_map(|_| pat.iter().copied()).collect();
        let bx = leaf_vec(bxd.clone(), [1, 4 * r, 1], dev, CoreDType::F32);
        let cx = zeros_on([1, 1, 1], CoreDType::F32, dev).requires_grad_();
        let (loss, asg) =
            folo_gpu::detect::detection_loss_with_assignment(&bx, &cx, &anc, &gts, &cfg).unwrap();
        let st = loss.stats.to_vec::<f32>().unwrap();
        assert!(st[0].is_finite() && st[4] == 1.0, "{tag}");
        let dbox = loss.total.backward().unwrap().get(&bx).unwrap().to_vec::<f32>().unwrap();
        assert!(dbox.iter().all(|v| v.is_finite()) && dbox.iter().any(|v| v.abs() > 0.0), "{tag}");
        for side in 0..4 {
            let sl = &dbox[side * r..(side + 1) * r];
            let sc = sl.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0);
            assert!(sl.iter().sum::<f32>().abs() <= 1e-3 * sc, "{tag}");
        }
        if tag != "ot_neg1e38" {
            let (pk, sl) = (asg.picks.to_vec::<u32>().unwrap(), asg.slots.to_vec::<u32>().unwrap());
            let (_, _, want) = cpu_det_box_ref(&bxd, (&pts, &strs), &gtr, (&pk, &sl), &cfg, 1.0);
            let sc = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1.0);
            assert_slice_close(&dbox, &want, 2e-3 * sc, 2e-3, tag);
        }
    }

    let (mut rng, pkb, g1) = (
        Rng::seed(7777),
        ctx.upload(bytemuck::cast_slice(&pku)).unwrap(),
        GpuTensor::from_slice(&ctx, &[1.0f32], &[1]).unwrap(),
    );
    let bx0: Vec<f32> = (0..16).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let mfd =
        ctx.upload(bytemuck::cast_slice(&slot_meta(pts[0], strs[0], [18.0, 15.0, 42.0, 39.0]))).unwrap();
    let sfd = ctx.upload(bytemuck::cast_slice(&[0.75f32.to_bits(), 1u32])).unwrap();
    for (tag, bk, nwd, ot, crps) in
        [("ciou", 0u32, 0.5f32, 0.0f32, 0.0f32), ("rpiou", 1, 0.5, 0.25, 0.0), ("saeiou", 2, 0.0, 0.0, 0.4)]
    {
        let d = slot_desc(bk, (nwd, ot, crps), (7.5, 1.5));
        let mut st = [0.0f32; 12];
        (st[7], st[8], st[10], st[11]) = (1.0, d.box_gain, d.dfl_gain, 1.0);
        let (stb, bxb, db) = (
            GpuTensor::from_slice(&ctx, &st, &[12]).unwrap(),
            GpuTensor::from_slice(&ctx, &bx0, &[16]).unwrap(),
            GpuTensor::zeros(&ctx, &[16], DType::F32).unwrap(),
        );
        run_terms(&ctx, &d, true, &bxb, [&mfd, &pkb, &sfd], [&db, &stb, &g1]);
        let (got, eps) = (db.to_vec().unwrap(), 2e-3f32);
        for i in 0..16 {
            let ev = |dl: f32| {
                let mut v = bx0.clone();
                v[i] += dl;
                let (tb, ob) = (
                    GpuTensor::from_slice(&ctx, &v, &[16]).unwrap(),
                    GpuTensor::zeros(&ctx, &[5], DType::F32).unwrap(),
                );
                run_terms(&ctx, &d, false, &tb, [&mfd, &pkb, &sfd], [&ob, &stb, &g1]);
                let o = ob.to_vec().unwrap();
                d.box_gain * o[0]
                    + d.dfl_gain
                        * (-o[1]
                            + ot * if o[2] == 0.0 { 0.0 } else { o[2] * 2.0f32.powf(o[3]) }
                            + crps * o[4])
            };
            let fd = (ev(eps) - ev(-eps)) / (2.0 * eps);
            assert!((got[i] - fd).abs() <= 5e-3 + 2e-2 * fd.abs(), "{tag} fd[{i}]");
        }
    }

    let run_bwd =
        |gt: [f32; 4], pat: [f32; 4], (t, gn, ot): (f32, f32, f32), (nb, tss, g): (f32, f32, f32)| {
            let bxd: Vec<f32> = (0..4).flat_map(|_| pat).collect();
            let mb = ctx.upload(bytemuck::cast_slice(&slot_meta(pts[0], strs[0], gt))).unwrap();
            let slu = [t.to_bits(), 1u32];
            let sb = ctx.upload(bytemuck::cast_slice(&slu)).unwrap();
            let d = slot_desc(0, (0.0, ot, 0.0), (0.0, gn));
            let mut st = [0.0f32; 12];
            (st[7], st[8], st[10], st[11]) = (tss, 0.0, (nb / tss) * gn, nb);
            let (stb, gb, bxb, db) = (
                GpuTensor::from_slice(&ctx, &st, &[12]).unwrap(),
                GpuTensor::from_slice(&ctx, &[g], &[1]).unwrap(),
                GpuTensor::from_slice(&ctx, &bxd, &[16]).unwrap(),
                GpuTensor::zeros(&ctx, &[16], DType::F32).unwrap(),
            );
            run_terms(&ctx, &d, true, &bxb, [&mb, &pkb, &sb], [&db, &stb, &gb]);
            let cfg = topk1(4, BoxLossKind::Ciou, [0.0, 0.0, gn], (0.0, ot, 0.0));
            let (ga, gl) = ([gt], [0u32]);
            let (_, _, want) = cpu_det_box_ref(
                &bxd,
                (&pts, &strs),
                &[(&ga[..], &gl[..])],
                (&pku, &slu),
                &cfg,
                (nb as f64 / tss as f64) * g as f64,
            );
            (db.to_vec().unwrap(), want)
        };
    let (gt2, sh34, mild) =
        ([8.0f32, 8.0, 48.0, 48.0], [0.0f32, 0.0, -34.0, -34.0], [0.0f32, 0.0, -2.0, -2.0]);
    for (tag, cfg, sc) in [
        ("tiny_t", (1e-26f32, 1.5f32, 0.25f32), (1.0f32, 1.0f32, 1.0f32)),
        ("fast_assoc", (4e-6, 1e-6, 1e-6), (1.0, 1.0, 1e-6)),
    ] {
        let (got, want) = run_bwd(gt2, sh34, cfg, sc);
        assert!(got.iter().all(|v| v.is_finite()), "{tag}");
        for side in 0..4 {
            let sl = &got[side * 4..(side + 1) * 4];
            let s = sl.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(
                sl[2].abs() > 0.0 && sl[3].abs() > 0.0 && s > 0.0 && sl.iter().sum::<f32>().abs() <= 1e-5 * s
            );
        }
        assert_slice_close(&got, &want, 1e-35, 2e-3, tag);
    }
    for (tag, g) in [("split_g1", 1.0f32), ("split_g1e20", 1e20f32)] {
        let (got, want) = run_bwd(gt2, [0.0, 0.0, -20.0, -20.0], (1.0, 1e-10, 1e-25), (1.0, 1.0, g));
        assert!(got.iter().all(|v| v.is_finite()) && got.iter().any(|v| v.abs() > 0.0));
        assert_slice_close(&got, &want, 1e-38, 2e-3, tag);
    }
    assert!(run_bwd(gt2, mild, (1.0, 1e10, 1e10), (1e10, 1e-10, 1e10)).0.iter().all(|v| !v.is_nan()));
    let (gf, wf) = run_bwd(gt2, mild, (1e-25, 1e10, 1e10), (1e10, 1e-10, 1e10));
    assert!(gf.iter().all(|v| v.is_finite()) && gf.iter().any(|v| v.abs() > 0.0));
    assert_slice_close(&gf, &wf, 1.0, 2e-3, "large_cancel");

    let (gt0, bxf, slu) = (
        [24.0f32, 24.0, 32.0, 32.0],
        (0..4).flat_map(|_| sh34).collect::<Vec<_>>(),
        [1e-30f32.to_bits(), 1u32],
    );
    let mb = ctx.upload(bytemuck::cast_slice(&slot_meta(pts[0], strs[0], gt0))).unwrap();
    let sb = ctx.upload(bytemuck::cast_slice(&slu)).unwrap();
    let (d, z) =
        (slot_desc(0, (0.0, 1e38, 0.0), (0.0, 1.0)), |n| GpuTensor::zeros(&ctx, &[n], DType::F32).unwrap());
    let (bxb, tb, stb, tot, pb, msc) =
        (GpuTensor::from_slice(&ctx, &bxf, &[16]).unwrap(), z(5), z(12), z(1), z(1), z(1));
    run_terms(&ctx, &d, false, &bxb, [&mb, &pkb, &sb], [&tb, &stb, &g1]);
    assert!(tb.to_vec().unwrap()[2] > 0.0);
    det_k::combine(&ctx, &d, [0.0, 0.0, 1.0], pb.raw(), tb.raw(), sb.raw(), msc.raw(), stb.raw(), tot.raw())
        .unwrap();
    let st = stb.to_vec().unwrap();
    let (ga, gl) = ([gt0], [0u32]);
    let (_, wdfl, _) = cpu_det_box_ref(
        &bxf,
        (&pts, &strs),
        &[(&ga[..], &gl[..])],
        (&pku, &slu),
        &topk1(4, BoxLossKind::Ciou, [0.0, 0.0, 1.0], (0.0, 1e38, 0.0)),
        1.0,
    );
    assert!(st[3].is_finite() && st[3] > 1e-7 && (st[3] as f64 - wdfl).abs() <= 2e-3 * wdfl.abs());
}
