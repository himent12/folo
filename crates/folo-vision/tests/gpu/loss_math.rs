//! CPU-vs-GPU parity and numerical edge-case regressions for `R-PIoU` and `OT-DFL`.

use crate::common::gpu::{close_slice as close_vec, f32s, on_dev};
use crate::gpu;
use crate::loss::{
    MATH_OPTS, ParityOpts, ParityRun, check_case, check_parity, run_parity, side_pattern, single_anchor,
    single_gt,
};
use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_vision::assign::TalConfig;
use folo_vision::boxes::Xyxy;
use folo_vision::decode::make_anchors;
use folo_vision::loss::{BoxLossKind, ImageTargets, LossConfig, detection_loss, detection_loss_host};

fn rpiou_only(reg_max: usize, beta: f32, kappa: f32, delta: f32, box_gain: f32, nwd: f32) -> LossConfig {
    LossConfig {
        reg_max,
        box_loss: BoxLossKind::Rpiou,
        rpiou_beta: beta,
        rpiou_kappa: kappa,
        rpiou_delta: delta,
        box_gain,
        cls_gain: 0.0,
        dfl_gain: 0.0,
        tal: TalConfig { nwd_weight: nwd, ..Default::default() },
        ..Default::default()
    }
}
fn ot_only(reg_max: usize, dfl_gain: f32, dfl_ot_weight: f32) -> LossConfig {
    LossConfig { reg_max, box_gain: 0.0, cls_gain: 0.0, dfl_gain, dfl_ot_weight, ..Default::default() }
}
fn max_abs(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |m, x| m.max(x.abs()))
}
fn p1(dev: Device, pt: [f32; 2], stride: f32, pat: &[f32], gt: [f32; 4], cfg: &LossConfig) -> ParityRun {
    run_parity(
        dev,
        &single_anchor(pt, stride),
        &side_pattern(pat, 1),
        &Tensor::zeros([1, 1, 1]),
        &single_gt(gt[0], gt[1], gt[2], gt[3]),
        cfg,
    )
}

#[test]
fn new_math_formulas_and_extreme_edge_cases_match_host() {
    let (dev, _lock) = gpu!();
    let rpiou = LossConfig { box_loss: BoxLossKind::Rpiou, ..Default::default() };
    for (name, seed, cfg) in [
        ("rpiou", 61, rpiou),
        ("otdfl", 62, LossConfig { dfl_ot_weight: 0.25, ..Default::default() }),
        ("rpiou+otdfl", 63, LossConfig { dfl_ot_weight: 0.25, ..rpiou }),
        ("rpiou+nwd", 64, LossConfig { nwd_weight: 0.5, ..rpiou }),
    ] {
        check_case(dev, (seed, 128, 5), &cfg, MATH_OPTS, name);
    }

    let (anc2, mut rng) = (make_anchors(64, 64, &[8, 16], 0.5), Rng::seed(65));
    let box_opts = ParityOpts { check_asg: false, check_cls: false, ..MATH_OPTS };
    assert!(
        check_parity(
            dev,
            &anc2,
            (
                &Tensor::randn([1, 8, anc2.len()], 0., 1., &mut rng),
                &Tensor::rand_uniform([1, 3, anc2.len()], -4., 1., &mut rng)
            ),
            &single_gt(10., 12., 38., 44.),
            &LossConfig { reg_max: 2, dfl_ot_weight: 0.5, ..rpiou },
            box_opts,
            "rm2"
        )
        .got
        .num_fg
            > 0
    );
    assert!(
        check_parity(
            dev,
            &anc2,
            (
                &Tensor::randn([1, 64, anc2.len()], 0., 1., &mut rng),
                &Tensor::rand_uniform([1, 2, anc2.len()], -3., 1., &mut rng)
            ),
            &single_gt(10., 12., 46., 50.),
            &LossConfig { rpiou_kappa: 3e38, ..rpiou },
            box_opts,
            "sat_rpiou"
        )
        .got
        .num_fg
            > 0
    );

    let a64 = make_anchors(64, 64, &[8], 0.5);
    let (n64, z_cls, z1) = (a64.len(), Tensor::zeros([1, 1, a64.len()]), Tensor::zeros([1, 1, 1]));
    let (gt24, gt16) = (single_gt(24., 24., 32., 32.), single_gt(16., 16., 40., 40.));

    // Extreme OT-DFL logits, huge weights (1 & 3 positives), and subnormal/equal-sum tails
    let r_ot = run_parity(
        dev,
        &a64,
        &side_pattern(&[-1e8, -1e8, -1e8, 0.0], n64),
        &z_cls,
        &single_gt(26., 26., 30., 30.),
        &ot_only(4, 1.0, 1.0),
    );
    assert!(
        r_ot.got.is_finite()
            && (r_ot.got.total_value - r_ot.want.total_value).abs()
                <= 1e-4 * r_ot.want.total_value.abs().max(1.0)
    );
    close_vec(&r_ot.g_box_gpu, &r_ot.g_box_cpu, 1e-4, 1e-4, "extreme_otdfl");

    let tgts3 = vec![ImageTargets {
        boxes: vec![Xyxy::new(4., 4., 20., 20.), Xyxy::new(36., 4., 52., 20.), Xyxy::new(4., 36., 20., 52.)],
        labels: vec![0, 0, 0],
    }];
    let r3 = run_parity(dev, &a64, &Tensor::zeros([1, 12, n64]), &z_cls, &tgts3, &ot_only(3, 1.5, 3e38));
    let ref3 = (1.5f64 * 3e38 * 1.5f64.ln()) as f32;
    assert!(
        r3.got.is_finite()
            && (r3.got.total_value - ref3).abs() <= 1e-4 * ref3
            && max_abs(&r3.g_box_cpu) > 1e35
    );
    close_vec(&r3.g_box_gpu, &r3.g_box_cpu, 2e-4 * max_abs(&r3.g_box_cpu), 2e-3, "3pos_otdfl");

    let r_neg38 = run_parity(
        dev,
        &a64,
        &side_pattern(&[-1e38, -1e38, -1e38, -1e38, -1e38, 0.0], n64),
        &z_cls,
        &gt24,
        &ot_only(6, 1.0, 0.25),
    );
    assert!(r_neg38.got.is_finite());
    close_vec(&r_neg38.g_box_gpu, &r_neg38.g_box_cpu, 1e-4, 1e-3, "neg1e38_otdfl");

    let anc_t = single_anchor([3.5, 3.5], 8.0);
    for (tag, tail, w, grad) in [
        ("eq_sum", -1000.0f32, 1e8f32, false),
        ("small_excl", -20.0, 1e8, true),
        ("subnorm89", -89.0, 1e38, true),
    ] {
        let bx = side_pattern(&[tail, 0.0, 0.0, -1000.0], 1);
        let b0 = detection_loss_host(&bx, &z1, &anc_t, &gt16, &ot_only(4, 1.0, 0.0)).unwrap().total_value;
        let cfg1 = ot_only(4, 1.0, w);
        if !grad {
            assert!(
                (detection_loss(&on_dev(&bx, dev), &on_dev(&z1, dev), &anc_t, &gt16, &cfg1)
                    .unwrap()
                    .total_value
                    - b0)
                    .abs()
                    <= 1e-5
            );
        } else {
            let r = run_parity(dev, &anc_t, &bx, &z1, &gt16, &cfg1);
            let ot_ref = (w as f64 * (tail as f64 - 2.0f64.ln()).exp().ln_1p()) as f32;
            assert!(((r.got.total_value - b0) - ot_ref).abs() <= 1e-4);
            close_vec(&r.g_box_gpu, &r.g_box_cpu, 1e-4, 1e-3, tag);
        }
    }

    // Extreme R-PIoU floor/ratio/gain/focal-IoU/3x3/subnormal & dominant-bin Jacobians
    let r_exact = run_parity(
        dev,
        &a64,
        &Tensor::zeros([1, 8, n64]),
        &z_cls,
        &gt24,
        &rpiou_only(2, 0.5, 3e38, 0.5, 7.5, 0.0),
    );
    close_vec(&r_exact.g_box_gpu, &r_exact.g_box_cpu, 1e-5, 1e-4, "exact_rpiou");
    let r_d20 = run_parity(
        dev,
        &a64,
        &Tensor::zeros([1, 12, n64]),
        &z_cls,
        &gt24,
        &rpiou_only(3, 0.5, 3e38, 1e20, 1.0, 0.0),
    );
    close_vec(&r_d20.g_box_gpu, &r_d20.g_box_cpu, 1e-5, 1e-4, "delta1e20");

    let b1 = Tensor::from_slice(&[1.25e-38f32, 0., 2.5e-20, 1.], [1, 4]).unwrap().requires_grad_();
    let l_rp = folo_vision::loss::rpiou_loss(
        &b1,
        &Tensor::from_slice(&[0f32, 0., 2.5e-20, 1.], [1, 4]).unwrap(),
        0.5,
        1e38,
        1e-30,
    )
    .unwrap();
    assert!(
        l_rp.item::<f32>().unwrap().is_finite()
            && f32s(l_rp.backward().unwrap().get(&b1).unwrap())[0].is_finite()
    );

    for (tag, p_left, delta, gain) in
        [("exp_scaled", 1.25e-38f32, 2.5e-20f32, 1.0f32), ("ext_gain", 1e-20f32, 0.1f32, 1e25f32)]
    {
        let l_left = p_left.ln();
        let d_left = f32s(&Tensor::from_slice(&[0.0f32, l_left], [1, 2]).unwrap().softmax(1).unwrap())[1];
        let ax = 2.0 * d_left;
        let bx = Tensor::from_slice(&[0., l_left, 0., 0., 0., -1000., 0., 0.], [1, 8, 1]).unwrap();
        let r = run_parity(
            dev,
            &single_anchor([ax, 0.5], 1.0),
            &bx,
            &z1,
            &single_gt(0., 0., ax, 1.),
            &rpiou_only(2, 0.5, 1e38, delta, gain, 1.0),
        );
        assert!(r.got.is_finite() && r.want.is_finite());
        close_vec(&r.g_box_gpu, &r.g_box_cpu, 2e-2 * max_abs(&r.g_box_cpu).max(1e-12), 2e-2, tag);
    }

    let (anc_f, l1) = (single_anchor([0.5, 0.5], 1.0), (1.0f32 / 7.0).ln());
    let row = [0., l1, 0., l1, 0., l1, 0., l1];
    let gt_f = ImageTargets { boxes: vec![Xyxy::new(0.25, 0.25, 0.75, 0.75)], labels: vec![0] };
    for (tag, b, tgts) in
        [("b1_focal", 1, vec![gt_f.clone()]), ("b2_one_pos", 2, vec![gt_f, ImageTargets::default()])]
    {
        let bx = Tensor::from_slice(&(0..b).flat_map(|_| row).collect::<Vec<_>>(), [b, 8, 1]).unwrap();
        let r = run_parity(
            dev,
            &anc_f,
            &bx,
            &Tensor::zeros([b, 1, 1]),
            &tgts,
            &rpiou_only(2, 0., 1e-30, 0.5, 2e38, 1.0),
        );
        assert!(
            r.got.is_finite()
                && (r.got.total_value - r.want.total_value).abs() <= 1e-3 * r.want.total_value
                && max_abs(&r.g_box_cpu) > 1e36
        );
        close_vec(&r.g_box_gpu, &r.g_box_cpu, 1e-3 * max_abs(&r.g_box_cpu), 2e-3, tag);
    }

    for (tag, pt, pat, gt, gain) in [
        ("match3x3", [3.5, 3.5], &[-1000., 0., 0., -1000.][..], [2., 2., 5., 5.], 2e38),
        ("subnorm_jac", [3.5, 3.5], &[-89., 0., 0., -1000.], [1.75, 1.75, 5.25, 5.25], 1e38),
        ("dom_bin_r4", [2.5, 2.5], &[-89., 0., -1000., -1000.], [1.25, 1.25, 3.75, 3.75], 1e38),
        ("sym_r5", [3.5, 3.5], &[-89., -2., 0., -2., -1000.], [1.25, 1.25, 5.75, 5.75], 1e38),
    ] {
        let r = p1(dev, pt, 1.0, pat, gt, &rpiou_only(pat.len(), 0.5, 2.0, 0.5, gain, 0.0));
        assert!(r.got.is_finite() && r.want.is_finite(), "{tag}");
        close_vec(&r.g_box_gpu, &r.g_box_cpu, 2e-3 * max_abs(&r.g_box_cpu).max(1e-4), 2e-3, tag);
    }
}
