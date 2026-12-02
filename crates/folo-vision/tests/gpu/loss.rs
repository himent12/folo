//! Task-aligned assigner and detection loss on the GPU against the host reference (`CIoU`, `S-AEIoU`,
//! `CRPS-DFL`, `VFL`, `QFL`, empty/non-finite handling, host fallback, and Jacobian regressions).

use crate::common::gpu::{close_slice as close_vec, f32s, on_dev};
use crate::gpu;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_vision::boxes::Xyxy;
use folo_vision::decode::{Anchors, make_anchors};
use folo_vision::loss::{
    BatchAssignment, BoxLossKind, ClsLossKind, ImageTargets, LossConfig, LossOutput, assign_batch,
    assign_batch_device, detection_loss, detection_loss_host, device_loss_supported,
};

pub(crate) fn case(seed: u64, size: u32, nc: usize) -> (Anchors, Tensor, Tensor, Vec<ImageTargets>) {
    let anchors = make_anchors(size, size, &[8, 16, 32], 0.5);
    let (a, b, s, mut rng) = (anchors.len(), 4, size as f32, Rng::seed(seed));
    let box_raw = Tensor::randn([b, 64, a], 0.0, 1.5, &mut rng);
    let cls_raw = Tensor::rand_uniform([b, nc, a], -6.0, 2.0, &mut rng);
    let mut targets = Vec::with_capacity(b);
    for i in 0..b {
        let n = if i == 2 { 0 } else { 3 + 2 * i };
        let (mut boxes, mut labels) = (Vec::new(), Vec::new());
        for j in 0..n {
            let (w, h) =
                if j == 0 { (10.0, 7.0) } else { (rng.uniform(16.0, s * 0.6), rng.uniform(16.0, s * 0.6)) };
            let (cx, cy) = (rng.uniform(w / 2.0, s - w / 2.0), rng.uniform(h / 2.0, s - h / 2.0));
            boxes.push(Xyxy::new(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0));
            labels.push((rng.uniform(0.0, nc as f32) as u32).min(nc as u32 - 1));
        }
        if let Some(&last) = boxes.last() {
            boxes.push(Xyxy::new(last.x1 + 1.5, last.y1 - 1.0, last.x2 + 2.0, last.y2 + 0.5));
            labels.push(0);
        }
        targets.push(ImageTargets { boxes, labels });
    }
    (anchors, box_raw, cls_raw, targets)
}

pub(crate) fn single_anchor(pt: [f32; 2], stride: f32) -> Anchors {
    Anchors { points: vec![pt], strides: vec![stride], ..Anchors::default() }
}
pub(crate) fn single_gt(x1: f32, y1: f32, x2: f32, y2: f32) -> Vec<ImageTargets> {
    vec![ImageTargets { boxes: vec![Xyxy::new(x1, y1, x2, y2)], labels: vec![0] }]
}
pub(crate) fn side_pattern(pat: &[f32], a: usize) -> Tensor {
    let r = pat.len();
    let mut data = vec![0.0f32; 4 * r * a];
    for side in 0..4 {
        for (k, &v) in pat.iter().enumerate() {
            for j in 0..a {
                data[(side * r + k) * a + j] = v;
            }
        }
    }
    Tensor::from_slice(&data, [1, 4 * r, a]).unwrap()
}

pub(crate) fn assert_same_assignment(got: &BatchAssignment, want: &BatchAssignment) {
    assert!(want.num_fg() > 0, "the case has positives");
    assert_eq!(
        (&got.image, &got.anchor, &got.label, &got.target),
        (&want.image, &want.anchor, &want.label, &want.target)
    );
    assert_eq!(got.score.len(), want.score.len());
    for (k, (g, w)) in got.score.iter().zip(&want.score).enumerate() {
        assert!((g - w).abs() <= 1e-5 + 1e-4 * w.abs(), "score {k}: {g} vs {w}");
    }
}

pub(crate) struct ParityRun {
    pub want: LossOutput,
    pub got: LossOutput,
    pub g_box_gpu: Vec<f32>,
    pub g_box_cpu: Vec<f32>,
    pub g_cls_gpu: Option<Vec<f32>>,
    pub g_cls_cpu: Option<Vec<f32>>,
}

#[derive(Clone, Copy)]
pub(crate) struct ParityOpts {
    pub check_asg: bool,
    pub check_cls: bool,
    pub item_tol: f32,
    pub grad_atol: f32,
    pub grad_rtol: f32,
    pub scale_floor: f32,
}

pub(crate) const MATH_OPTS: ParityOpts = ParityOpts {
    check_asg: true,
    check_cls: true,
    item_tol: 2e-4,
    grad_atol: 2e-4,
    grad_rtol: 2e-3,
    scale_floor: 1e-4,
};

pub(crate) fn run_parity(
    dev: Device,
    anc: &Anchors,
    bx: &Tensor,
    cx: &Tensor,
    tgts: &[ImageTargets],
    cfg: &LossConfig,
) -> ParityRun {
    let (bd, cd) = (on_dev(&bx.detach(), dev).requires_grad_(), on_dev(&cx.detach(), dev).requires_grad_());
    let (bh, ch) = (bx.detach().requires_grad_(), cx.detach().requires_grad_());
    let want = detection_loss_host(&bh, &ch, anc, tgts, cfg).unwrap();
    let got = detection_loss(&bd, &cd, anc, tgts, cfg).unwrap();
    let (gg, gw) = (got.total.backward().unwrap(), want.total.backward().unwrap());
    let (g_box_gpu, g_box_cpu) =
        (f32s(gg.get(&bd).expect("missing box_raw grad")), f32s(gw.get(&bh).expect("missing box_raw grad")));
    assert_eq!((g_box_gpu.len(), g_box_cpu.len()), (bx.numel(), bx.numel()));
    let (g_cls_gpu, g_cls_cpu) = (gg.get(&cd).map(f32s), gw.get(&ch).map(f32s));
    if let Some(g) = &g_cls_gpu {
        assert_eq!(g.len(), cx.numel());
    }
    if let Some(g) = &g_cls_cpu {
        assert_eq!(g.len(), cx.numel());
    }
    ParityRun { want, got, g_box_gpu, g_box_cpu, g_cls_gpu, g_cls_cpu }
}

#[track_caller]
pub(crate) fn check_parity(
    dev: Device,
    anc: &Anchors,
    raw: (&Tensor, &Tensor),
    tgts: &[ImageTargets],
    cfg: &LossConfig,
    opts: ParityOpts,
    tag: &str,
) -> ParityRun {
    let (bx, cx) = raw;
    if opts.check_asg {
        let (bd, cd) = (on_dev(&bx.detach(), dev), on_dev(&cx.detach(), dev));
        assert!(device_loss_supported(&bd, cfg), "{tag}: must run on GPU");
        assert_same_assignment(
            &assign_batch_device(&bd, &cd, anc, tgts, cfg).unwrap(),
            &assign_batch(bx, cx, anc, tgts, cfg).unwrap(),
        );
    }
    let r = run_parity(dev, anc, bx, cx, tgts, cfg);
    assert!(r.got.is_finite() && r.want.is_finite(), "{tag}: non-finite");
    assert_eq!(r.got.num_fg, r.want.num_fg, "{tag}: num_fg");
    let rel = |g: f32, w: f32| (g - w).abs() <= opts.item_tol * w.abs().max(1e-3);
    let (gi, wi) = (r.got.items, r.want.items);
    assert!(rel(gi.box_, wi.box_) && rel(gi.cls, wi.cls) && rel(gi.dfl, wi.dfl), "{tag}: {gi:?} vs {wi:?}");
    assert!(
        rel(r.got.total_value, r.want.total_value),
        "{tag}: {} vs {}",
        r.got.total_value,
        r.want.total_value
    );
    let check_g = |g: &[f32], w: &[f32], sfx: &str| {
        let scale = w.iter().fold(0f32, |m, v| m.max(v.abs())).max(opts.scale_floor);
        close_vec(g, w, opts.grad_atol * scale, opts.grad_rtol, &format!("{tag}/{sfx}"));
    };
    check_g(&r.g_box_gpu, &r.g_box_cpu, "box_raw");
    if opts.check_cls {
        check_g(
            r.g_cls_gpu.as_deref().expect("missing GPU cls_raw grad"),
            r.g_cls_cpu.as_deref().expect("missing CPU cls_raw grad"),
            "cls_raw",
        );
    }
    r
}

#[track_caller]
pub(crate) fn check_case(
    dev: Device,
    spec: (u64, u32, usize),
    cfg: &LossConfig,
    opts: ParityOpts,
    tag: &str,
) -> ParityRun {
    let (anc, bx, cx, tgts) = case(spec.0, spec.1, spec.2);
    check_parity(dev, &anc, (&bx, &cx), &tgts, cfg, opts, tag)
}

fn gpu_loss_settings(
    cfg: &LossConfig,
    cls_loss: folo_gpu::detect::ClsLossKind,
) -> folo_gpu::detect::LossSettings {
    folo_gpu::detect::LossSettings {
        reg_max: cfg.reg_max,
        gains: [cfg.box_gain, cfg.cls_gain, cfg.dfl_gain],
        mal_gamma: cfg.mal_gamma,
        cls_loss,
        vfl_alpha: cfg.vfl_alpha,
        vfl_gamma: cfg.vfl_gamma,
        qfl_beta: cfg.qfl_beta,
        nwd_weight: cfg.nwd_weight,
        box_loss: folo_gpu::detect::BoxLossKind::Ciou,
        rpiou_beta: cfg.rpiou_beta,
        rpiou_kappa: cfg.rpiou_kappa,
        rpiou_delta: cfg.rpiou_delta,
        dfl_ot_weight: cfg.dfl_ot_weight,
        dfl_crps_weight: cfg.dfl_crps_weight,
        tal: folo_gpu::detect::TalSettings {
            topk: cfg.tal.topk,
            topk2: cfg.tal.topk2,
            alpha: cfg.tal.alpha,
            beta: cfg.tal.beta,
            eps: cfg.tal.eps,
            min_box_size: cfg.tal.min_box_size,
            eps_free: cfg.tal.eps_free,
            nwd_weight: cfg.tal.nwd_weight,
        },
    }
}

#[test]
fn assigner_matches_host() {
    let (dev, _lock) = gpu!();
    for cfg in [LossConfig::default(), LossConfig::o2o()] {
        for (seed, size, nc) in [(1, 96, 3), (2, 160, 5), (3, 128, 1), (4, 224, 12)] {
            let (anc, bx, cx, tgts) = case(seed, size, nc);
            let want = assign_batch(&bx, &cx, &anc, &tgts, &cfg).unwrap();
            let got = assign_batch_device(&on_dev(&bx, dev), &on_dev(&cx, dev), &anc, &tgts, &cfg).unwrap();
            assert_same_assignment(&got, &want);
            if cfg.tal.topk2 == Some(1) {
                for (i, t) in tgts.iter().enumerate() {
                    assert!(want.image.iter().filter(|&&j| j as usize == i).count() <= t.len());
                }
            }
        }
    }
}

#[test]
fn assigner_matches_host_with_other_settings() {
    let (dev, _lock) = gpu!();
    let (anc, bx, cx, tgts) = case(5, 160, 4);
    let (bd, cd) = (on_dev(&bx, dev), on_dev(&cx, dev));
    for (topk, alpha, beta) in [(24, 1.0, 4.5), (10, 0.0, 6.0), (10, 0.5, 0.0), (7, 0.0, 0.0)] {
        let mut cfg = LossConfig::default();
        (cfg.tal.topk, cfg.tal.alpha, cfg.tal.beta) = (topk, alpha, beta);
        assert_same_assignment(
            &assign_batch_device(&bd, &cd, &anc, &tgts, &cfg).unwrap(),
            &assign_batch(&bx, &cx, &anc, &tgts, &cfg).unwrap(),
        );
    }
}

#[test]
fn loss_and_gradients_match_host() {
    let (dev, _lock) = gpu!();
    let opts = ParityOpts {
        check_asg: false,
        check_cls: true,
        item_tol: 1e-4,
        grad_atol: 1e-4,
        grad_rtol: 1e-3,
        scale_floor: 0.0,
    };
    for (seed, size, nc, cfg) in [
        (11, 96, 3, LossConfig::default()),
        (12, 160, 7, LossConfig::default()),
        (13, 160, 7, LossConfig::o2o()),
    ] {
        let r = check_case(dev, (seed, size, nc), &cfg, opts, &format!("seed{seed}"));
        let rel = |g: f32, w: f32| (g - w).abs() <= 1e-4 * w.abs().max(1e-3);
        assert!(
            rel(r.got.target_score_sum, r.want.target_score_sum)
                && rel(f32s(&r.got.total)[0], r.want.total_value)
        );
    }
}

#[test]
fn empty_batch_matches_host() {
    let (dev, _lock) = gpu!();
    let (anc, bx, cx, _) = case(21, 96, 2);
    let (tgts, cfg) = (vec![ImageTargets::default(); 4], LossConfig::default());
    let want = detection_loss_host(&bx, &cx, &anc, &tgts, &cfg).unwrap();
    let cd = on_dev(&cx, dev).requires_grad_();
    let got = detection_loss(&on_dev(&bx, dev), &cd, &anc, &tgts, &cfg).unwrap();
    assert_eq!((got.num_fg, got.items.box_, got.items.dfl), (0, 0.0, 0.0));
    assert!((got.items.cls - want.items.cls).abs() <= 1e-4 * want.items.cls);
    assert!(f32s(got.total.backward().unwrap().get(&cd).unwrap()).iter().all(|v| v.is_finite() && *v >= 0.0));
}

#[test]
fn non_finite_head_gives_non_finite_loss() {
    let (dev, _lock) = gpu!();
    let (anc, bx, cx, tgts) = case(31, 96, 2);
    let cfg = LossConfig::default();
    let poison = |t: &Tensor, idx: usize, val: f32| {
        let mut v = f32s(t);
        v[idx] = val;
        on_dev(&Tensor::from_vec(v, t.shape()).unwrap(), dev)
    };
    let (bd, cd) = (on_dev(&bx, dev), on_dev(&cx, dev));
    assert!(!detection_loss(&bd, &poison(&cx, 17, f32::NAN), &anc, &tgts, &cfg).unwrap().is_finite());
    assert!(!detection_loss(&poison(&bx, 5, f32::INFINITY), &cd, &anc, &tgts, &cfg).unwrap().is_finite());
}

#[test]
fn returned_stats_do_not_feed_the_backward() {
    let (dev, _lock) = gpu!();
    let (anc, bx, cx, tgts) = case(41, 96, 3);
    let (bd, cd) = (on_dev(&bx, dev).requires_grad_(), on_dev(&cx, dev).requires_grad_());
    let boxes: Vec<Vec<[f32; 4]>> =
        tgts.iter().map(|t| t.boxes.iter().copied().map(Xyxy::to_array).collect()).collect();
    let gts: Vec<_> = boxes
        .iter()
        .zip(&tgts)
        .map(|(b, t)| folo_gpu::detect::ImageGt { boxes: b, labels: &t.labels })
        .collect();
    let at = folo_gpu::detect::AnchorTable { points: &anc.points, strides: &anc.strides };
    let s = gpu_loss_settings(&LossConfig::default(), folo_gpu::detect::ClsLossKind::Bce);
    let grads = |mutate: bool| {
        let out = folo_gpu::detect::detection_loss(&bd, &cd, &at, &gts, &s).unwrap();
        if mutate {
            out.stats.fill_assign(0.0).unwrap();
        }
        let g = out.total.backward().unwrap();
        (f32s(g.get(&bd).unwrap()), f32s(g.get(&cd).unwrap()))
    };
    let ((b0, c0), (b1, c1)) = (grads(false), grads(true));
    assert!(b0.iter().any(|v| *v != 0.0) && c0.iter().any(|v| *v != 0.0) && (b0, c0) == (b1, c1));
}

#[test]
fn unsupported_settings_fall_back_to_the_host() {
    let (dev, _lock) = gpu!();
    let anc = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let mut rng = Rng::seed(51);
    let cfg = LossConfig { reg_max: 33, ..LossConfig::default() };
    let bx = on_dev(&Tensor::randn([1, 4 * 33, anc.len()], 0.0, 1.0, &mut rng), dev);
    let cx = on_dev(&Tensor::rand_uniform([1, 2, anc.len()], -4.0, 1.0, &mut rng), dev);
    let tgts = vec![ImageTargets { boxes: vec![Xyxy::new(8., 10., 40., 50.)], labels: vec![1] }];
    assert!(!device_loss_supported(&bx, &cfg));
    let (got, want) = (
        detection_loss(&bx, &cx, &anc, &tgts, &cfg).unwrap(),
        detection_loss_host(&bx, &cx, &anc, &tgts, &cfg).unwrap(),
    );
    assert!(got.is_finite() && got.num_fg > 0 && got.total_value == want.total_value);
}

#[test]
fn saeiou_dominant_bin_jacobian_matches_host_on_gpu() {
    let (dev, _lock) = gpu!();
    let anc = single_anchor([2.5, 2.5], 1.0);
    let bx = side_pattern(&[-89.0, 0.0, -1000.0, -1000.0], 1);
    let cfg = LossConfig {
        reg_max: 4,
        box_loss: BoxLossKind::Saeiou,
        rpiou_beta: 0.5,
        rpiou_kappa: 2.0,
        rpiou_delta: 0.5,
        box_gain: 1e38,
        cls_gain: 0.0,
        dfl_gain: 0.0,
        ..LossConfig::default()
    };
    let r = run_parity(dev, &anc, &bx, &Tensor::zeros([1, 1, 1]), &single_gt(1.25, 1.25, 3.75, 3.75), &cfg);
    assert!(r.want.is_finite() && r.got.is_finite());
    for side in 0..4 {
        let ((c0, c1), (u0, u1)) = (
            (r.g_box_cpu[side * 4], r.g_box_cpu[side * 4 + 1]),
            (r.g_box_gpu[side * 4], r.g_box_gpu[side * 4 + 1]),
        );
        assert!(c0 > 0.04 && c1 < -0.04 && u0 > 0.04 && u1 < -0.04);
        assert!((u0 - c0).abs() <= 2e-3 * c0.abs() && (u1 - c1).abs() <= 2e-3 * c1.abs());
        assert!((0..4).map(|k| r.g_box_gpu[side * 4 + k]).sum::<f32>().abs() < 1e-4);
    }
}

#[test]
fn ciou_zero_width_decoded_box_matches_host_on_gpu() {
    let (dev, _lock) = gpu!();
    let anc = single_anchor([3.5, 3.5], 1.0);
    let mut bd_v = vec![-100.0f32; 16];
    for s in [0usize, 2] {
        (bd_v[s * 4], bd_v[s * 4 + 1]) = (0.0, -30.0);
    }
    for s in [1usize, 3] {
        bd_v[s * 4 + 1] = 0.0;
    }
    let (bx_zero, cx) = (Tensor::from_slice(&bd_v, [1, 16, 1]).unwrap(), Tensor::zeros([1, 1, 1]));
    let base = LossConfig {
        reg_max: 4,
        box_loss: BoxLossKind::Ciou,
        cls_gain: 0.0,
        dfl_gain: 0.0,
        tal: folo_vision::assign::TalConfig { nwd_weight: 0.5, ..Default::default() },
        ..LossConfig::default()
    };
    for (tag, bx, tgts, cfg, check_fwd) in [
        ("zero_width", bx_zero, single_gt(1.5, 1.5, 5.5, 5.5), LossConfig { box_gain: 1e12, ..base }, false),
        (
            "inv_gt",
            Tensor::zeros([1, 16, 1]),
            single_gt(4.5, 4.5, 2.5, 2.5),
            LossConfig { box_gain: 7.5, ..base },
            true,
        ),
    ] {
        let r = run_parity(dev, &anc, &bx, &cx, &tgts, &cfg);
        assert!(r.want.is_finite() && r.got.is_finite() && r.want.num_fg == 1 && r.got.num_fg == 1);
        if check_fwd {
            assert!((r.got.items.box_ - r.want.items.box_).abs() < 1e-5);
        }
        close_vec(&r.g_box_gpu, &r.g_box_cpu, 1e-4, 1e-3, tag);
    }
}

#[test]
fn saeiou_crps_vfl_qfl_match_host() {
    let (dev, _lock) = gpu!();
    for (name, seed, cfg) in [
        ("saeiou", 71u64, LossConfig { box_loss: BoxLossKind::Saeiou, ..LossConfig::default() }),
        (
            "saeiou+nwd",
            72,
            LossConfig { box_loss: BoxLossKind::Saeiou, nwd_weight: 0.5, ..LossConfig::default() },
        ),
        ("crps_dfl", 73, LossConfig { dfl_crps_weight: 0.5, ..LossConfig::default() }),
        ("vfl", 77, LossConfig { cls_loss: ClsLossKind::Vfl, ..LossConfig::default() }),
        ("qfl", 78, LossConfig { cls_loss: ClsLossKind::Qfl, ..LossConfig::default() }),
        (
            "combo",
            80,
            LossConfig {
                box_loss: BoxLossKind::Saeiou,
                cls_loss: ClsLossKind::Vfl,
                dfl_crps_weight: 0.25,
                ..LossConfig::default()
            },
        ),
    ] {
        check_case(dev, (seed, 128, 5), &cfg, MATH_OPTS, name);
    }
    let ctx = folo_gpu::GpuContext::shared().unwrap();
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

#[test]
fn saeiou_and_crps_gpu_extreme_params_and_validation() {
    let (dev, _lock) = gpu!();
    let anc = make_anchors(32, 32, &[8], 0.5);
    let mut rng = Rng::seed(999);
    let bx = Tensor::rand_uniform([1, 64, anc.len()], -1.0, 2.0, &mut rng);
    let cx = Tensor::rand_uniform([1, 2, anc.len()], -2.0, 1.0, &mut rng);
    let (norm, thin) = (single_gt(2.0, 2.0, 26.0, 26.0), single_gt(0.0, 3.2, 1.6e7, 4.8));
    let saeiou = LossConfig { box_loss: BoxLossKind::Saeiou, ..LossConfig::default() };
    let opts = ParityOpts { check_asg: false, check_cls: false, ..MATH_OPTS };
    for (tag, cfg, tgts) in [
        ("delta_max", LossConfig { rpiou_delta: f32::MAX, ..saeiou }, &norm),
        ("thin_large", saeiou, &thin),
        ("crps_3e38_zero_gain", LossConfig { dfl_crps_weight: 3e38, dfl_gain: 0.0, ..saeiou }, &norm),
    ] {
        assert!(
            check_parity(dev, &anc, (&bx, &cx), tgts, &cfg, opts, tag).want.num_fg > 0,
            "{tag}: expected fg"
        );
    }

    let at = folo_gpu::detect::AnchorTable { points: &anc.points, strides: &anc.strides };
    let settings = gpu_loss_settings(
        &LossConfig { mal_gamma: 1.0, ..LossConfig::default() },
        folo_gpu::detect::ClsLossKind::Vfl,
    );
    let gt = [folo_gpu::detect::ImageGt { boxes: &[[2.0, 2.0, 26.0, 26.0]], labels: &[0] }];
    assert!(
        folo_gpu::detect::detection_loss_with_assignment(
            &on_dev(&bx, dev),
            &on_dev(&cx, dev),
            &at,
            &gt,
            &settings
        )
        .is_err()
    );
}
