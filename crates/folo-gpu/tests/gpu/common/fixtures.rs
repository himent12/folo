//! Domain-specific conv, detection, and FlashAttention test fixtures shared across `tests/gpu/`.

use std::cmp::Ordering;

use folo_core::Storage;
use folo_core::backend::{Backend, Conv2dParams, FlashAttnParams};
use folo_core::{ClassSites, DType, Device, Grads, Tensor, with_autocast};

use super::{
    TcDevs, assert_nan_pattern_matches, check_grad, check_unscaled_grads, close, f32s, gpu_vec, leaf,
    leaf_opt, quant_f16, rounded, rounded_leaf, to_dev,
};

pub(crate) struct ConvInput {
    pub raw: Tensor,
    pub slice: Option<(usize, usize)>,
}
impl ConvInput {
    pub(crate) fn dense(raw: Tensor) -> Self {
        Self { raw, slice: None }
    }
    pub(crate) fn channels(raw: Tensor, strided: bool, offset: usize, count: usize) -> Self {
        Self { raw, slice: strided.then_some((offset, count)) }
    }
    pub(crate) fn view(&self, t: &Tensor) -> Tensor {
        self.slice.map_or_else(|| t.clone(), |(off, cnt)| t.narrow(1, off, cnt).unwrap())
    }
}

pub(crate) struct ConvFixture {
    pub inputs: Vec<ConvInput>,
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub upstream: Tensor,
}
pub(crate) struct ConvPass {
    pub xs: Vec<Tensor>,
    pub w: Tensor,
    pub b: Option<Tensor>,
    pub go: Tensor,
}
impl ConvPass {
    pub(crate) fn refs(&self) -> Vec<&Tensor> {
        self.xs.iter().collect()
    }
}
impl ConvFixture {
    pub(crate) fn reference(&self, dt: DType) -> ConvPass {
        ConvPass {
            xs: self.inputs.iter().map(|x| rounded_leaf(&x.view(&x.raw), dt)).collect(),
            w: rounded_leaf(&self.weight, dt),
            b: self.bias.as_ref().map(|b| rounded_leaf(b, dt)),
            go: rounded(&self.upstream, dt),
        }
    }
    pub(crate) fn upload(&self, dev: Device, dt: DType, fallback: bool) -> ConvPass {
        let up = |x: &ConvInput| {
            if fallback {
                leaf(&x.view(&x.raw), dev, dt)
            } else if x.slice.is_some() {
                x.view(&to_dev(&x.raw, dev, dt)).requires_grad_()
            } else {
                leaf(&x.raw, dev, dt)
            }
        };
        ConvPass {
            xs: self.inputs.iter().map(up).collect(),
            w: leaf(&self.weight, dev, dt),
            b: leaf_opt(self.bias.as_ref(), dev, dt),
            go: to_dev(&self.upstream, dev, dt),
        }
    }
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_conv_nof16(
    case: &ConvFixture,
    dev_nof16: Device,
    yr: &Tensor,
    gr: &Grads,
    r: &ConvPass,
    fused: impl Fn(&ConvPass) -> Tensor,
    check_extra: impl Fn(&ConvPass, &Grads),
    tag: &str,
) {
    let v = case.upload(dev_nof16, DType::F32, true);
    let y = with_autocast(true, || fused(&v));
    assert_eq!(y.dtype(), DType::F32);
    let gg = y.backward_with(&v.go).unwrap();
    close(&y, yr, 5e-4, &format!("{tag} fwd"));
    check_grad(&gg, gr, &v.xs[0], &r.xs[0], 1e-3, 1e-3, &format!("{tag} dx"));
    check_extra(&v, &gg);
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_conv_amp_scaler(
    tc: &TcDevs,
    xs_c: &[Tensor],
    w_c: &Tensor,
    b_c: &Tensor,
    go_c: &Tensor,
    ref_fn: impl Fn(&[&Tensor], &Tensor, &Tensor) -> Tensor,
    gpu_fn: impl Fn(&[&Tensor], &Tensor, &Tensor) -> Tensor,
    tag: &str,
) {
    let xrs: Vec<_> = xs_c.iter().map(|t| rounded_leaf(t, DType::F16)).collect();
    let xrp: Vec<_> = xrs.iter().collect();
    let (wr, br) = (rounded_leaf(w_c, DType::F16), rounded_leaf(b_c, DType::F16));
    let gr_ref = ref_fn(&xrp, &wr, &br).backward_with(&quant_f16(go_c)).unwrap();
    let xgs: Vec<_> = xs_c.iter().map(|t| leaf(t, tc.dev_tc, DType::F32)).collect();
    let xgp: Vec<_> = xgs.iter().collect();
    let (wg, bg, scale) = (leaf(w_c, tc.dev_tc, DType::F32), leaf(b_c, tc.dev_tc, DType::F32), 65536.0f32);
    let y_amp = with_autocast(true, || gpu_fn(&xgp, &wg, &bg));
    assert_eq!(y_amp.dtype(), DType::F16);
    let g_amp =
        y_amp.backward_with(&to_dev(&go_c.mul_scalar(scale).unwrap(), tc.dev_tc, DType::F16)).unwrap();
    assert_eq!((g_amp.get(&wg).unwrap().dtype(), g_amp.get(&bg).unwrap().dtype()), (DType::F32, DType::F32));
    let mut pairs: Vec<(&str, &Tensor, &Tensor)> = xgs.iter().zip(&xrs).map(|(g, r)| ("dx", g, r)).collect();
    pairs.extend([("dw", &wg, &wr), ("db", &bg, &br)]);
    check_unscaled_grads(&g_amp, &gr_ref, scale, &pairs, 4e-2, tag);
}

#[track_caller]
pub(crate) fn check_conv_nan(
    tc: &TcDevs,
    xs_c: &[Tensor],
    w_c: &Tensor,
    ref_fn: impl Fn(&[Tensor], &Tensor) -> Tensor,
    gpu_fn: impl Fn(&[Tensor], &Tensor) -> Tensor,
    tag: &str,
) {
    let y_ref = ref_fn(xs_c, w_c);
    for (name, dev, dt, _, tol) in tc.parity_targets(1e-3, 4e-2) {
        let xs_g: Vec<_> = xs_c.iter().map(|t| to_dev(t, dev, dt)).collect();
        let yg = gpu_fn(&xs_g, &to_dev(w_c, dev, dt));
        assert_nan_pattern_matches(&yg, &y_ref, tol, tol, &format!("{tag} {name}"));
    }
}

pub(crate) fn conv_params(stride: usize, pad: usize, dilation: usize, groups: usize) -> Conv2dParams {
    Conv2dParams { stride: [stride, stride], padding: [pad, pad], dilation: [dilation, dilation], groups }
}

#[track_caller]
pub(crate) fn check_conv(
    v: &ConvPass,
    r: &ConvPass,
    y: &Tensor,
    yr: &Tensor,
    gg: &Grads,
    gr: &Grads,
    tag: &str,
) {
    let half = y.dtype() == DType::F16;
    close(y, yr, if half { 3e-2 } else { 5e-4 }, &format!("{tag} fwd"));
    let (atol, rtol) = if half { (6e-2, 5e-2) } else { (2e-3, 2e-3) };
    check_grad(gg, gr, &v.w, &r.w, atol, rtol, &format!("{tag} dw"));
    if !half && let (Some(b), Some(br)) = (&v.b, &r.b) {
        check_grad(gg, gr, b, br, 1e-3, 1e-3, &format!("{tag} db"));
    }
}

#[track_caller]
pub(crate) fn check_dx(gg: &Grads, gr: &Grads, x: &Tensor, xr: &Tensor, label: &str) {
    let (atol, rtol) = if x.dtype() == DType::F16 { (5e-2, 4e-2) } else { (1e-3, 1e-3) };
    check_grad(gg, gr, x, xr, atol, rtol, label);
}

pub(crate) fn loss_settings(reg_max: usize, topk: usize, eps_free: bool) -> folo_gpu::detect::LossSettings {
    use folo_gpu::detect::{BoxLossKind, ClsLossKind, LossSettings, TalSettings};
    LossSettings {
        reg_max,
        gains: [7.5, 0.5, 1.5],
        tal: TalSettings {
            topk,
            topk2: None,
            alpha: 0.5,
            beta: 6.0,
            eps: 1e-9,
            min_box_size: 0.0,
            eps_free,
            nwd_weight: 0.0,
            stal_min_px: 0.0,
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

pub(crate) fn sigmoid_cpu(x: f32) -> f32 {
    match x {
        v if v.is_nan() => v,
        v if v <= -88.722_84 => 0.0,
        v if v >= 0.0 => 1.0 / (1.0 + (-v).exp()),
        v => v.exp() / (1.0 + v.exp()),
    }
}

pub(crate) fn fuse_cls_iou_cpu(p_cls: f32, p_iou: f32, alpha: f32) -> f32 {
    if alpha == 0.0 {
        return p_cls;
    }
    if alpha == 1.0 {
        return p_iou;
    }
    let s = if p_cls.is_nan() { f32::NAN } else { p_cls.clamp(0.0, 1.0) };
    if alpha == 0.5 { (s * p_iou).sqrt() } else { s.powf(1.0 - alpha) * p_iou.powf(alpha) }
}

/// CPU reference for DFL side `(mean, second_moment, entropy)` on one side's `rm` logits.
pub(crate) fn cpu_dfl_side(logits: &[f32]) -> (f32, f32, f32) {
    let m = logits.iter().copied().fold(logits[0], f32::max);
    if logits.iter().any(|v| v.is_nan()) || !m.is_finite() {
        return (f32::NAN, f32::NAN, f32::NAN);
    }
    let (mut z, mut e, mut e2, mut su) = (0.0f64, 0.0, 0.0, 0.0);
    for (k, &v) in logits.iter().enumerate() {
        let (u, kf) = ((v - m) as f64, k as f64);
        let p = u.exp();
        (z, e, e2, su) = (z + p, e + p * kf, e2 + p * kf * kf, su + if p > 0.0 { p * u } else { 0.0 });
    }
    ((e / z) as f32, (e2 / z) as f32, (z.ln() - su / z).max(0.0) as f32)
}

pub(crate) fn make_anchors(levels: &[(usize, usize, f32)]) -> (Tensor, Vec<f32>, usize) {
    let a: usize = levels.iter().map(|&(h, w, _)| h * w).sum();
    let mut anc = Vec::with_capacity(3 * a);
    for k in 0..3 {
        for &(h, w, s) in levels {
            anc.extend((0..h * w).map(|p| [(p % w) as f32 + 0.5, (p / w) as f32 + 0.5, s][k]));
        }
    }
    (Tensor::from_vec(anc.clone(), [3, a]).unwrap(), anc, a)
}

pub(crate) fn make_grid_anchors(size: usize, strides: &[usize]) -> (Vec<[f32; 2]>, Vec<f32>) {
    let (mut pts, mut strs) = (Vec::new(), Vec::new());
    for &st in strides {
        let g = size / st;
        for (y, x) in (0..g).flat_map(|y| (0..g).map(move |x| (y, x))) {
            pts.push([x as f32 + 0.5, y as f32 + 0.5]);
            strs.push(st as f32);
        }
    }
    (pts, strs)
}

pub(crate) fn expected_detect_winners(
    cls_ref: &[f32],
    iou_ref: Option<&[f32]>,
    (img, a, nc): (usize, usize, usize),
    (conf, alpha): (f32, f32),
) -> Vec<(u32, u32, f32)> {
    let use_iou = iou_ref.is_some() && alpha > 0.0;
    let mut out = Vec::new();
    for an in 0..a {
        let p_iou = if use_iou { sigmoid_cpu(iou_ref.unwrap()[img * a + an]) } else { 1.0 };
        let (mut bc, mut bs) = (0u32, f32::NEG_INFINITY);
        for c in 0..nc {
            let p = sigmoid_cpu(cls_ref[(img * nc + c) * a + an]);
            let sc = if use_iou { fuse_cls_iou_cpu(p, p_iou, alpha) } else { p };
            if c == 0 || sc > bs {
                (bc, bs) = (c as u32, sc);
            }
        }
        if bs.partial_cmp(&conf) == Some(Ordering::Greater) {
            out.push((an as u32, bc, bs));
        }
    }
    out
}

pub(crate) type SitePartOwned = (Tensor, Tensor, Tensor, usize, f32, usize);
pub(crate) type SitePartRef<'a> = (&'a Tensor, &'a Tensor, &'a Tensor, usize, f32, usize);

pub(crate) fn site_parts(v: &[SitePartOwned]) -> Vec<SitePartRef<'_>> {
    v.iter().map(|(r, s, c, w, st, beg)| (r, s, c, *w, *st, *beg)).collect()
}

pub(crate) fn gather_site_levels(
    (cls_4d, box_3d, iou_3d): (&[Tensor], &[Tensor], Option<&[Tensor]>),
    levels: &[(usize, usize, f32)],
    (b, rm, conf, dev, dt): (usize, usize, f32, Device, DType),
) -> (Vec<SitePartOwned>, Vec<Tensor>) {
    let (mut parts, mut iou_sites, mut start) = (Vec::new(), Vec::new(), 0usize);
    for (l, &(h, w, stride)) in levels.iter().enumerate() {
        let cap = h * w;
        let (sites, recs, _) = cls_4d[l].detect_class_sites(&ClassSites { conf, cap }).unwrap().unwrap();
        let (sv, bx_f, io_f) =
            (sites.to_vec::<u32>().unwrap(), f32s(&box_3d[l]), iou_3d.map(|v| f32s(&v[l])));
        let (mut raw_s, mut iou_s) = (vec![0.0f32; b * 4 * rm * cap], vec![0.0f32; b * cap]);
        for img in 0..b {
            let row = &sv[img * (cap + 1)..(img + 1) * (cap + 1)];
            for s in 0..(row[0] as usize).min(cap) {
                let j = row[1 + s] as usize;
                (0..4 * rm)
                    .for_each(|r| raw_s[(img * 4 * rm + r) * cap + s] = bx_f[(img * 4 * rm + r) * cap + j]);
                if let Some(ref io) = io_f {
                    iou_s[img * cap + s] = io[img * cap + j];
                }
            }
        }
        parts.push((gpu_vec(raw_s, [b, 4 * rm, cap], dev, dt), sites, recs, w, stride, start));
        if io_f.is_some() {
            iou_sites.push(gpu_vec(iou_s, [b, 1, cap], dev, dt));
        }
        start += cap;
    }
    (parts, iou_sites)
}

pub(crate) fn peaked_qkv_vecs(
    nq: usize,
    nkv: usize,
    hd: usize,
    go_val: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut q, mut go, mut k, mut v) =
        (vec![0.0f32; nq * hd], vec![0.0f32; nq * hd], vec![0.0f32; nkv * hd], vec![0.0f32; nkv * hd]);
    (0..nq).for_each(|i| (q[i * hd], go[i * hd]) = (1.0, go_val));
    (1..nkv).for_each(|j| (k[j * hd], v[j * hd]) = (-20.0, 1000.0));
    (q, k, v, go)
}

pub(crate) fn flash_params(
    scale: f32,
    causal: bool,
    past_len: usize,
    out_bnhd: bool,
    save_lse: bool,
) -> FlashAttnParams {
    FlashAttnParams { scale, causal, past_len, out_bnhd, save_lse }
}

pub(crate) fn call_flash_fwd(
    be: &dyn Backend,
    [q, k, v]: [&Tensor; 3],
    fp: &FlashAttnParams,
) -> folo_core::Result<(Storage, Option<Storage>)> {
    q.with_view(|qv| k.with_view(|kv| v.with_view(|vv| be.flash_attn(qv, kv, vv, fp))))
}

pub(crate) fn call_flash_bwd(
    be: &dyn Backend,
    [q, k, v, o, go, lse]: [&Tensor; 6],
    fp: &FlashAttnParams,
    need: [bool; 3],
) -> folo_core::Result<[Option<Storage>; 3]> {
    q.with_view(|qv| {
        k.with_view(|kv| {
            v.with_view(|vv| {
                o.with_view(|ov| {
                    go.with_view(|gv| {
                        lse.with_view(|lv| be.flash_attn_backward(qv, kv, vv, ov, gv, lv, fp, need))
                    })
                })
            })
        })
    })
}
