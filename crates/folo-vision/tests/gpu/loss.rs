//! GPU assigner & detection loss parity vs host (`CIoU`, `S-AEIoU`, `R-PIoU`, `OT-DFL`, `CRPS-DFL`,
//! `VFL`, `QFL`, empty/non-finite handling, host fallback, and extreme Jacobian regressions).

use crate::common::gpu::{close_slice as close_vec, f32s, on_dev};
use crate::gpu;
use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_vision::assign::TalConfig;
use folo_vision::boxes::Xyxy;
use folo_vision::decode::{Anchors, make_anchors};
use folo_vision::loss::{
    BatchAssignment, BoxLossKind, ClsLossKind, ImageTargets, LossConfig, LossOutput, assign_batch,
    assign_batch_device, detection_loss, detection_loss_host, device_loss_supported,
};

/// Build a seeded synthetic 4-image batch (`[4, 64, A]` boxes, `[4, nc, A]` classes) for GPU/CPU loss parity.
pub(crate) fn case(seed: u64, size: u32, nc: usize) -> (Anchors, Tensor, Tensor, Vec<ImageTargets>) {
    let anchors = make_anchors(size, size, &[8, 16, 32], 0.5);
    let (a, b, s, mut rng) = (anchors.len(), 4, size as f32, Rng::seed(seed));
    let (box_raw, cls_raw) = (
        Tensor::randn([b, 64, a], 0.0, 1.5, &mut rng),
        Tensor::rand_uniform([b, nc, a], -6.0, 2.0, &mut rng),
    );
    let targets = (0..b)
        .map(|i| {
            let n = if i == 2 { 0 } else { 3 + 2 * i };
            let (mut boxes, mut labels) = (Vec::new(), Vec::new());
            for j in 0..n {
                let (w, h) = if j == 0 {
                    (10.0, 7.0)
                } else {
                    (rng.uniform(16.0, s * 0.6), rng.uniform(16.0, s * 0.6))
                };
                let (cx, cy) = (rng.uniform(w / 2.0, s - w / 2.0), rng.uniform(h / 2.0, s - h / 2.0));
                boxes.push(Xyxy::new(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0));
                labels.push((rng.uniform(0.0, nc as f32) as u32).min(nc as u32 - 1));
            }
            if let Some(&last) = boxes.last() {
                boxes.push(Xyxy::new(last.x1 + 1.5, last.y1 - 1.0, last.x2 + 2.0, last.y2 + 0.5));
                labels.push(0);
            }
            ImageTargets { boxes, labels, weights: None }
        })
        .collect();
    (anchors, box_raw, cls_raw, targets)
}

/// Construct a single-anchor table at grid coordinate `pt` with `stride`.
pub(crate) fn single_anchor(pt: [f32; 2], stride: f32) -> Anchors {
    Anchors { points: vec![pt], strides: vec![stride], ..Default::default() }
}
/// Construct a single-image target batch containing one class-0 ground-truth box.
pub(crate) fn single_gt(x1: f32, y1: f32, x2: f32, y2: f32) -> Vec<ImageTargets> {
    vec![ImageTargets { boxes: vec![Xyxy::new(x1, y1, x2, y2)], labels: vec![0], weights: None }]
}
/// Repeat a 1-side DFL bin pattern `pat` identically across all 4 sides and `a` anchors (`[1, 4*R, a]`).
pub(crate) fn side_pattern(pat: &[f32], a: usize) -> Tensor {
    let r = pat.len();
    let mut data = vec![0.0f32; 4 * r * a];
    for side in 0..4 {
        for (k, &v) in pat.iter().enumerate() {
            data[(side * r + k) * a..(side * r + k + 1) * a].fill(v);
        }
    }
    Tensor::from_slice(&data, [1, 4 * r, a]).unwrap()
}

/// Assert that GPU and CPU batch assignments match identically in indices/labels and within tolerance in scores.
pub(crate) fn assert_same_assignment(got: &BatchAssignment, want: &BatchAssignment) {
    assert!(want.num_fg() > 0);
    assert_eq!(
        (&got.image, &got.anchor, &got.label, &got.target),
        (&want.image, &want.anchor, &want.label, &want.target)
    );
    for (k, (g, w)) in got.score.iter().zip(&want.score).enumerate() {
        assert!((g - w).abs() <= 1e-5 + 1e-4 * w.abs(), "score {k}: {g} vs {w}");
    }
}

/// Outputs and box/class input gradients from a paired CPU-vs-GPU detection loss run.
pub(crate) struct ParityRun {
    pub want: LossOutput,
    pub got: LossOutput,
    pub g_box_gpu: Vec<f32>,
    pub g_box_cpu: Vec<f32>,
    pub g_cls_gpu: Option<Vec<f32>>,
    pub g_cls_cpu: Option<Vec<f32>>,
}

/// Tolerances and check flags for [`check_parity`].
#[derive(Clone, Copy)]
pub(crate) struct ParityOpts {
    pub check_asg: bool,
    pub check_cls: bool,
    pub item_tol: f32,
    pub grad_atol: f32,
    pub grad_rtol: f32,
    pub scale_floor: f32,
}

/// Default strict numerical parity tolerances for GPU loss math tests.
pub(crate) const MATH_OPTS: ParityOpts = ParityOpts {
    check_asg: true,
    check_cls: true,
    item_tol: 2e-4,
    grad_atol: 2e-4,
    grad_rtol: 2e-3,
    scale_floor: 1e-4,
};

/// Run `detection_loss_host` (CPU) and `detection_loss` (GPU) with backward and return both outputs and grads.
pub(crate) fn run_parity(
    dev: Device,
    anc: &Anchors,
    bx: &Tensor,
    cx: &Tensor,
    tgts: &[ImageTargets],
    cfg: &LossConfig,
) -> ParityRun {
    let ((bd, cd), (bh, ch)) = (
        (on_dev(&bx.detach(), dev).requires_grad_(), on_dev(&cx.detach(), dev).requires_grad_()),
        (bx.detach().requires_grad_(), cx.detach().requires_grad_()),
    );
    let (want, got) = (
        detection_loss_host(&bh, &ch, anc, tgts, cfg).unwrap(),
        detection_loss(&bd, &cd, anc, tgts, cfg).unwrap(),
    );
    let (gg, gw) = (got.total.backward().unwrap(), want.total.backward().unwrap());
    ParityRun {
        want,
        got,
        g_box_gpu: f32s(gg.get(&bd).unwrap()),
        g_box_cpu: f32s(gw.get(&bh).unwrap()),
        g_cls_gpu: gg.get(&cd).map(f32s),
        g_cls_cpu: gw.get(&ch).map(f32s),
    }
}

/// Run [`run_parity`] and assert loss, assignment, and gradient agreement within `opts`.
#[track_caller]
pub(crate) fn check_parity(
    dev: Device,
    anc: &Anchors,
    (bx, cx): (&Tensor, &Tensor),
    tgts: &[ImageTargets],
    cfg: &LossConfig,
    opts: ParityOpts,
    tag: &str,
) -> ParityRun {
    if opts.check_asg {
        let (bd, cd) = (on_dev(&bx.detach(), dev), on_dev(&cx.detach(), dev));
        assert!(device_loss_supported(&bd, cfg), "{tag}");
        assert_same_assignment(
            &assign_batch_device(&bd, &cd, anc, tgts, cfg).unwrap(),
            &assign_batch(bx, cx, anc, tgts, cfg).unwrap(),
        );
    }
    let r = run_parity(dev, anc, bx, cx, tgts, cfg);
    assert!(r.got.is_finite() && r.want.is_finite() && r.got.num_fg == r.want.num_fg, "{tag}");
    let rel = |g: f32, w: f32| (g - w).abs() <= opts.item_tol * w.abs().max(1e-3);
    assert!(
        rel(r.got.items.box_, r.want.items.box_)
            && rel(r.got.items.cls, r.want.items.cls)
            && rel(r.got.items.dfl, r.want.items.dfl)
            && rel(r.got.total_value, r.want.total_value),
        "{tag}"
    );
    let check_g = |g: &[f32], w: &[f32], sfx: &str| {
        let scale = w.iter().fold(0f32, |m, v| m.max(v.abs())).max(opts.scale_floor);
        close_vec(g, w, opts.grad_atol * scale, opts.grad_rtol, &format!("{tag}/{sfx}"));
    };
    check_g(&r.g_box_gpu, &r.g_box_cpu, "box");
    if opts.check_cls {
        check_g(r.g_cls_gpu.as_deref().unwrap(), r.g_cls_cpu.as_deref().unwrap(), "cls");
    }
    r
}

#[track_caller]
fn check_case(
    dev: Device,
    (seed, sz, nc): (u64, u32, usize),
    cfg: &LossConfig,
    opts: ParityOpts,
    tag: &str,
) -> ParityRun {
    let (anc, bx, cx, tgts) = case(seed, sz, nc);
    check_parity(dev, &anc, (&bx, &cx), &tgts, cfg, opts, tag)
}

/// Build GPU `LossSettings` for a given host [`LossConfig`] and classification loss kind.
pub(crate) fn gpu_loss_settings(
    cfg: &LossConfig,
    cls_loss: folo_gpu::detect::ClsLossKind,
) -> folo_gpu::detect::LossSettings {
    let mut s = folo_vision::loss::device_loss_settings(&LossConfig { box_loss: BoxLossKind::Ciou, ..*cfg });
    s.cls_loss = cls_loss;
    s
}

/// Collect host box coordinates for the GPU ground-truth views.
pub(crate) fn gpu_gts_boxes(tgts: &[ImageTargets]) -> Vec<Vec<[f32; 4]>> {
    tgts.iter().map(|t| t.boxes.iter().map(|b| [b.x1, b.y1, b.x2, b.y2]).collect()).collect()
}

/// Borrow the per-image ground-truth boxes, labels and optional weights.
pub(crate) fn to_gpu_gts<'a>(
    boxes: &'a [Vec<[f32; 4]>],
    tgts: &'a [ImageTargets],
) -> Vec<folo_gpu::detect::ImageGt<'a>> {
    boxes
        .iter()
        .zip(tgts)
        .map(|(b, t)| folo_gpu::detect::ImageGt {
            boxes: b,
            labels: &t.labels,
            weights: t.weights.as_deref(),
            ..Default::default()
        })
        .collect()
}

#[test]
fn gpu_assigner_and_loss_variants_match_host() {
    let (dev, _lock) = gpu!();
    for cfg in [LossConfig::default(), LossConfig::o2o()] {
        for (seed, size, nc) in [(1, 96, 3), (2, 160, 5), (3, 128, 1), (4, 224, 12)] {
            let (anc, bx, cx, tgts) = case(seed, size, nc);
            assert_same_assignment(
                &assign_batch_device(&on_dev(&bx, dev), &on_dev(&cx, dev), &anc, &tgts, &cfg).unwrap(),
                &assign_batch(&bx, &cx, &anc, &tgts, &cfg).unwrap(),
            );
        }
    }
    let (anc5, bx5, cx5, tgts5) = case(5, 160, 4);
    let (bd5, cd5) = (on_dev(&bx5, dev), on_dev(&cx5, dev));
    for (topk, alpha, beta) in [(24, 1.0, 4.5), (10, 0.0, 6.0), (10, 0.5, 0.0), (7, 0.0, 0.0)] {
        let mut cfg = LossConfig::default();
        (cfg.tal.topk, cfg.tal.alpha, cfg.tal.beta) = (topk, alpha, beta);
        assert_same_assignment(
            &assign_batch_device(&bd5, &cd5, &anc5, &tgts5, &cfg).unwrap(),
            &assign_batch(&bx5, &cx5, &anc5, &tgts5, &cfg).unwrap(),
        );
    }

    let strict = ParityOpts {
        check_asg: false,
        check_cls: true,
        item_tol: 1e-4,
        grad_atol: 1e-4,
        grad_rtol: 1e-3,
        scale_floor: 0.0,
    };
    let rpiou = LossConfig { box_loss: BoxLossKind::Rpiou, ..Default::default() };
    for (tag, spec, cfg, opts) in [
        ("ciou", (11, 96, 3), LossConfig::default(), strict),
        ("o2o", (13, 160, 7), LossConfig::o2o(), strict),
        (
            "saeiou",
            (71, 128, 5),
            LossConfig { box_loss: BoxLossKind::Saeiou, ..Default::default() },
            MATH_OPTS,
        ),
        (
            "saeiou+nwd",
            (72, 128, 5),
            LossConfig { box_loss: BoxLossKind::Saeiou, nwd_weight: 0.5, ..Default::default() },
            MATH_OPTS,
        ),
        ("crps", (73, 128, 5), LossConfig { dfl_crps_weight: 0.5, ..Default::default() }, MATH_OPTS),
        ("vfl", (77, 128, 5), LossConfig { cls_loss: ClsLossKind::Vfl, ..Default::default() }, MATH_OPTS),
        ("qfl", (78, 128, 5), LossConfig { cls_loss: ClsLossKind::Qfl, ..Default::default() }, MATH_OPTS),
        (
            "combo",
            (80, 128, 5),
            LossConfig {
                box_loss: BoxLossKind::Saeiou,
                cls_loss: ClsLossKind::Vfl,
                dfl_crps_weight: 0.25,
                ..Default::default()
            },
            MATH_OPTS,
        ),
        ("rpiou", (61, 128, 5), rpiou, MATH_OPTS),
        ("otdfl", (62, 128, 5), LossConfig { dfl_ot_weight: 0.25, ..Default::default() }, MATH_OPTS),
        ("rpiou+otdfl", (63, 128, 5), LossConfig { dfl_ot_weight: 0.25, ..rpiou }, MATH_OPTS),
        ("rpiou+nwd", (64, 128, 5), LossConfig { nwd_weight: 0.5, ..rpiou }, MATH_OPTS),
    ] {
        check_case(dev, spec, &cfg, opts, tag);
    }
    assert!(folo_gpu::GpuContext::shared().unwrap().kernels_without_registry().is_empty());
}

#[test]
fn gpu_loss_edge_cases_fallback_and_extreme_math_jacobians() {
    let ((dev, _lock), cfg) = (gpu!(), LossConfig::default());
    let ((anc, bx, cx, tgts), empty) = (case(21, 96, 2), vec![ImageTargets::default(); 4]);
    let want0 = detection_loss_host(&bx, &cx, &anc, &empty, &cfg).unwrap();
    let cd0 = on_dev(&cx, dev).requires_grad_();
    let got0 = detection_loss(&on_dev(&bx, dev), &cd0, &anc, &empty, &cfg).unwrap();
    assert!(
        got0.num_fg == 0
            && (got0.items.cls - want0.items.cls).abs() <= 1e-4 * want0.items.cls
            && f32s(got0.total.backward().unwrap().get(&cd0).unwrap())
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
    );

    let poison = |t: &Tensor, idx, val| {
        let mut v = f32s(t);
        v[idx] = val;
        on_dev(&Tensor::from_vec(v, t.shape()).unwrap(), dev)
    };
    assert!(
        !detection_loss(&on_dev(&bx, dev), &poison(&cx, 17, f32::NAN), &anc, &tgts, &cfg)
            .unwrap()
            .is_finite()
    );
    assert!(
        !detection_loss(&poison(&bx, 5, f32::INFINITY), &on_dev(&cx, dev), &anc, &tgts, &cfg)
            .unwrap()
            .is_finite()
    );

    let (bd, cd) = (on_dev(&bx, dev).requires_grad_(), on_dev(&cx, dev).requires_grad_());
    let boxes = gpu_gts_boxes(&tgts);
    let gts = to_gpu_gts(&boxes, &tgts);
    let at = folo_gpu::detect::AnchorTable { points: &anc.points, strides: &anc.strides };
    let s = gpu_loss_settings(&cfg, folo_gpu::detect::ClsLossKind::Bce);
    let grads = |mut_s: bool| {
        let out = folo_gpu::detect::detection_loss(&bd, &cd, &at, &gts, &s).unwrap();
        if mut_s {
            out.stats.fill_assign(0.0).unwrap();
        }
        let g = out.total.backward().unwrap();
        (f32s(g.get(&bd).unwrap()), f32s(g.get(&cd).unwrap()))
    };
    assert_eq!(grads(false), grads(true));

    let (anc64, mut rng, cfg33) =
        (make_anchors(64, 64, &[8, 16, 32], 0.5), Rng::seed(51), LossConfig { reg_max: 33, ..cfg });
    let (bx33, cx33, gt33) = (
        on_dev(&Tensor::randn([1, 4 * 33, anc64.len()], 0., 1., &mut rng), dev),
        on_dev(&Tensor::rand_uniform([1, 2, anc64.len()], -4., 1., &mut rng), dev),
        single_gt(8., 10., 40., 50.),
    );
    assert!(
        !device_loss_supported(&bx33, &cfg33)
            && detection_loss(&bx33, &cx33, &anc64, &gt33, &cfg33).unwrap().total_value
                == detection_loss_host(&bx33, &cx33, &anc64, &gt33, &cfg33).unwrap().total_value
    );

    // S-AEIoU dominant-bin Jacobian + CIoU zero-width/inverted GT + extreme S-AEIoU/CRPS + VFL+MAL error
    let dom_cfg = LossConfig {
        reg_max: 4,
        box_loss: BoxLossKind::Saeiou,
        rpiou_beta: 0.5,
        rpiou_kappa: 2.0,
        rpiou_delta: 0.5,
        box_gain: 1e38,
        cls_gain: 0.,
        dfl_gain: 0.,
        ..cfg
    };
    let r_dom = run_parity(
        dev,
        &single_anchor([2.5, 2.5], 1.0),
        &side_pattern(&[-89., 0., -1000., -1000.], 1),
        &Tensor::zeros([1, 1, 1]),
        &single_gt(1.25, 1.25, 3.75, 3.75),
        &dom_cfg,
    );
    for side in 0..4 {
        let ((c0, c1), (u0, u1)) = (
            (r_dom.g_box_cpu[side * 4], r_dom.g_box_cpu[side * 4 + 1]),
            (r_dom.g_box_gpu[side * 4], r_dom.g_box_gpu[side * 4 + 1]),
        );
        assert!(
            c0 > 0.04
                && c1 < -0.04
                && (u0 - c0).abs() <= 2e-3 * c0.abs()
                && (u1 - c1).abs() <= 2e-3 * c1.abs()
        );
        assert!((0..4).map(|k| r_dom.g_box_gpu[side * 4 + k]).sum::<f32>().abs() < 1e-4);
    }
    let mut bd_v = vec![-100.0f32; 16];
    for s in [0, 2] {
        (bd_v[s * 4], bd_v[s * 4 + 1]) = (0., -30.);
    }
    for s in [1, 3] {
        bd_v[s * 4 + 1] = 0.;
    }
    let base_c = LossConfig {
        reg_max: 4,
        box_loss: BoxLossKind::Ciou,
        cls_gain: 0.,
        dfl_gain: 0.,
        tal: TalConfig { nwd_weight: 0.5, ..Default::default() },
        ..cfg
    };
    for (tag, bx_c, gt_c, gain) in [
        ("zero_w", Tensor::from_slice(&bd_v, [1, 16, 1]).unwrap(), single_gt(1.5, 1.5, 5.5, 5.5), 1e12),
        ("inv_gt", Tensor::zeros([1, 16, 1]), single_gt(4.5, 4.5, 2.5, 2.5), 7.5),
    ] {
        let r = run_parity(
            dev,
            &single_anchor([3.5, 3.5], 1.0),
            &bx_c,
            &Tensor::zeros([1, 1, 1]),
            &gt_c,
            &LossConfig { box_gain: gain, ..base_c },
        );
        assert!(r.got.is_finite() && r.got.num_fg == 1);
        close_vec(&r.g_box_gpu, &r.g_box_cpu, 1e-4, 1e-3, tag);
    }
    let anc32 = make_anchors(32, 32, &[8], 0.5);
    let (bx32, cx32) = (
        Tensor::rand_uniform([1, 64, anc32.len()], -1., 2., &mut rng),
        Tensor::rand_uniform([1, 2, anc32.len()], -2., 1., &mut rng),
    );
    let (saeiou, box_opts) = (
        LossConfig { box_loss: BoxLossKind::Saeiou, ..cfg },
        ParityOpts { check_asg: false, check_cls: false, ..MATH_OPTS },
    );
    for (tag, c, g) in [
        ("delta_max", LossConfig { rpiou_delta: f32::MAX, ..saeiou }, single_gt(2., 2., 26., 26.)),
        ("thin", saeiou, single_gt(0., 3.2, 1.6e7, 4.8)),
        (
            "crps_zero",
            LossConfig { dfl_crps_weight: 3e38, dfl_gain: 0.0, ..saeiou },
            single_gt(2., 2., 26., 26.),
        ),
    ] {
        assert!(check_parity(dev, &anc32, (&bx32, &cx32), &g, &c, box_opts, tag).want.num_fg > 0);
    }
    let at32 = folo_gpu::detect::AnchorTable { points: &anc32.points, strides: &anc32.strides };
    let gt32 =
        [folo_gpu::detect::ImageGt { boxes: &[[2., 2., 26., 26.]], labels: &[0], ..Default::default() }];
    assert!(
        folo_gpu::detect::detection_loss_with_assignment(
            &on_dev(&bx32, dev),
            &on_dev(&cx32, dev),
            &at32,
            &gt32,
            &gpu_loss_settings(&LossConfig { mal_gamma: 1.0, ..cfg }, folo_gpu::detect::ClsLossKind::Vfl)
        )
        .is_err()
    );
}
