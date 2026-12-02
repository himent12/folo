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
        tal: TalConfig { nwd_weight: nwd, ..TalConfig::default() },
        ..LossConfig::default()
    }
}
fn ot_only(reg_max: usize, dfl_gain: f32, dfl_ot_weight: f32) -> LossConfig {
    LossConfig { reg_max, box_gain: 0.0, cls_gain: 0.0, dfl_gain, dfl_ot_weight, ..LossConfig::default() }
}
fn max_abs(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |m, x| m.max(x.abs()))
}
fn p1(dev: Device, pt: [f32; 2], stride: f32, pat: &[f32], gt: [f32; 4], cfg: &LossConfig) -> ParityRun {
    let (anc, bx, z1) = (single_anchor(pt, stride), side_pattern(pat, 1), Tensor::zeros([1, 1, 1]));
    run_parity(dev, &anc, &bx, &z1, &single_gt(gt[0], gt[1], gt[2], gt[3]), cfg)
}

#[test]
fn new_math_formulas_match_host() {
    let (dev, _lock) = gpu!();
    let rpiou = LossConfig { box_loss: BoxLossKind::Rpiou, ..LossConfig::default() };
    for (name, seed, cfg) in [
        ("rpiou", 61, rpiou),
        ("otdfl", 62, LossConfig { dfl_ot_weight: 0.25, ..LossConfig::default() }),
        ("rpiou+otdfl", 63, LossConfig { dfl_ot_weight: 0.25, ..rpiou }),
        ("rpiou+nwd", 64, LossConfig { nwd_weight: 0.5, ..rpiou }),
    ] {
        check_case(dev, (seed, 128, 5), &cfg, MATH_OPTS, name);
    }
    let anc = make_anchors(64, 64, &[8, 16], 0.5);
    let mut rng = Rng::seed(65);
    let cfg = LossConfig { reg_max: 2, dfl_ot_weight: 0.5, ..rpiou };
    let bx = Tensor::randn([1, 8, anc.len()], 0.0, 1.0, &mut rng);
    let cx = Tensor::rand_uniform([1, 3, anc.len()], -4.0, 1.0, &mut rng);
    let tgts = vec![ImageTargets { boxes: vec![Xyxy::new(10., 12., 38., 44.)], labels: vec![1] }];
    let box_opts = ParityOpts { check_asg: false, check_cls: false, ..MATH_OPTS };
    assert!(check_parity(dev, &anc, (&bx, &cx), &tgts, &cfg, box_opts, "reg_max=2").got.num_fg > 0);
}

#[test]
fn new_math_extreme_edge_cases_match_host() {
    let (dev, _lock) = gpu!();
    let a64 = make_anchors(64, 64, &[8], 0.5);
    let (n64, z_cls, z1) = (a64.len(), Tensor::zeros([1, 1, a64.len()]), Tensor::zeros([1, 1, 1]));
    let (gt24, gt16) = (single_gt(24., 24., 32., 32.), single_gt(16., 16., 40., 40.));

    // 1. Extreme OT-DFL logits (`R = 4`, `[-1e8; 3, 0]`).
    {
        let bx = side_pattern(&[-1e8, -1e8, -1e8, 0.0], n64);
        let r = run_parity(dev, &a64, &bx, &z_cls, &single_gt(26., 26., 30., 30.), &ot_only(4, 1.0, 1.0));
        assert!(r.got.is_finite() && r.got.num_fg > 0 && r.g_box_gpu.iter().any(|v| v.abs() > 0.0));
        assert!((r.got.total_value - r.want.total_value).abs() <= 1e-4 * r.want.total_value.abs().max(1.0));
        close_vec(&r.g_box_gpu, &r.g_box_cpu, 1e-4, 1e-4, "extreme_otdfl/box_raw");
        for j in 0..n64 {
            for s in 0..4 {
                assert!((0..4).map(|k| r.g_box_gpu[(s * 4 + k) * n64 + j]).sum::<f32>().abs() < 1e-4);
            }
        }
    }

    // 2. Saturated `R-PIoU` (`kappa = 3e38`, `box_gain = 7.5`).
    {
        let (anc, mut rng) = (make_anchors(64, 64, &[8, 16], 0.5), Rng::seed(71));
        let cfg = LossConfig {
            box_loss: BoxLossKind::Rpiou,
            rpiou_kappa: 3e38,
            box_gain: 7.5,
            ..LossConfig::default()
        };
        let bx = Tensor::randn([1, 64, anc.len()], 0.0, 1.0, &mut rng);
        let cx = Tensor::rand_uniform([1, 2, anc.len()], -3.0, 1.0, &mut rng);
        let opts = ParityOpts { check_asg: false, check_cls: false, ..MATH_OPTS };
        assert!(
            check_parity(dev, &anc, (&bx, &cx), &single_gt(10., 12., 46., 50.), &cfg, opts, "sat_rpiou")
                .got
                .num_fg
                > 0
        );
    }

    // 3. Exact-match `R-PIoU` (`R = 2`, zeros, `kappa = 3e38`).
    {
        let r = run_parity(
            dev,
            &a64,
            &Tensor::zeros([1, 8, n64]),
            &z_cls,
            &gt24,
            &rpiou_only(2, 0.5, 3e38, 0.5, 7.5, 0.0),
        );
        assert!(
            r.got.is_finite() && r.got.num_fg > 0 && (r.got.total_value - r.want.total_value).abs() <= 1e-5
        );
        close_vec(&r.g_box_gpu, &r.g_box_cpu, 1e-5, 1e-4, "exact_match_rpiou/box_raw");
    }

    // 4 & 5. Extreme `OT-DFL` weight (`R = 3`, uniform logits, `3e38`), 1 positive and 3 positives.
    {
        let (cfg, bx) = (ot_only(3, 1.5, 3e38), Tensor::zeros([1, 12, n64]));
        let r1 = run_parity(dev, &a64, &bx, &z_cls, &gt24, &cfg);
        assert!(r1.got.is_finite() && r1.got.num_fg > 0 && r1.g_box_gpu.iter().any(|v| v.abs() > 0.0));
        assert!(
            (r1.got.total_value - r1.want.total_value).abs() <= 2e-4 * r1.want.total_value.abs().max(1.0)
        );
        close_vec(&r1.g_box_gpu, &r1.g_box_cpu, 2e-4 * max_abs(&r1.g_box_cpu).max(1.0), 2e-3, "huge_otdfl");

        let tgts3 = vec![ImageTargets {
            boxes: vec![
                Xyxy::new(4., 4., 20., 20.),
                Xyxy::new(36., 4., 52., 20.),
                Xyxy::new(4., 36., 20., 52.),
            ],
            labels: vec![0, 0, 0],
        }];
        let r3 = run_parity(dev, &a64, &bx, &z_cls, &tgts3, &cfg);
        let ref_loss = (1.5f64 * 3e38 * 1.5f64.ln()) as f32;
        assert!(r3.got.is_finite() && r3.want.is_finite() && (r3.got.num_fg, r3.want.num_fg) == (3, 3));
        assert!(
            (r3.want.total_value - ref_loss).abs() <= 1e-4 * ref_loss
                && (r3.got.total_value - ref_loss).abs() <= 1e-4 * ref_loss
        );
        let scale3 = max_abs(&r3.g_box_cpu);
        assert!(scale3 > 1e35);
        close_vec(&r3.g_box_gpu, &r3.g_box_cpu, 2e-4 * scale3, 2e-3, "three_pos_otdfl");
    }

    // 6. Extreme `R-PIoU` floor (`delta = 1e20`, `kappa = 3e38`).
    {
        let (cfg, bx) = (rpiou_only(3, 0.5, 3e38, 1e20, 1.0, 0.0), Tensor::zeros([1, 12, n64]));
        let r = run_parity(dev, &a64, &bx, &z_cls, &gt24, &cfg);
        let ke2 = 3e38f64 * 0.25 * (1.0 / (1.0 + 1e40));
        let t_w = r.want.target_score_sum as f64;
        let ref_loss = (t_w * (0.75 * 1.125 + ke2 / (1.0 + ke2))) as f32;
        assert!((r.got.num_fg, r.want.num_fg) == (1, 1) && (t_w - 0.25).abs() < 1e-5);
        assert!(
            (r.want.total_value - ref_loss).abs() <= 1e-5 && (r.got.total_value - ref_loss).abs() <= 1e-5
        );
        let bh0 = bx.detach().requires_grad_();
        let l0 = detection_loss_host(
            &bh0,
            &z_cls.detach().requires_grad_(),
            &a64,
            &gt24,
            &LossConfig { rpiou_kappa: 1e-30, ..cfg },
        )
        .unwrap();
        let g_no_edge = f32s(l0.total.backward().unwrap().get(&bh0).unwrap());
        let edge_d = (t_w * 0.25 * 3e38 / ((1.0 + 1e40) * (1.0 + ke2).powi(2)) / 3.0) as f32;
        assert!((r.g_box_gpu[2 * n64 + 27] - g_no_edge[2 * n64 + 27] - edge_d).abs() <= 1e-5);
        close_vec(&r.g_box_gpu, &r.g_box_cpu, 1e-5, 1e-4, "scaled_rpiou_delta1e20");
    }

    // 7 & 10. Extreme `R-PIoU` ratio (`delta = 2.5e-20`, `gain = 1`) and `gain * kappa` (`delta = 0.1`, `gain = 1e25`).
    {
        let b1 = Tensor::from_slice(&[1.25e-38f32, 0.0, 2.5e-20, 1.0], [1, 4]).unwrap().requires_grad_();
        let b2 = Tensor::from_slice(&[0.0f32, 0.0, 2.5e-20, 1.0], [1, 4]).unwrap();
        let l = folo_vision::loss::rpiou_loss(&b1, &b2, 0.5, 1e38, 1e-30).unwrap();
        let g = f32s(l.backward().unwrap().get(&b1).unwrap());
        let denom = (2.5e-20f64).powi(2) + (1e-30f64).powi(2);
        let ke2 = 1e38f64 * 0.25 * (1.25e-38f64).powi(2) / denom;
        let grad_ref = (0.5f64 * 1e38 * 1.25e-38 / (denom * (1.0 + ke2).powi(2))) as f32;
        assert!(
            (l.item::<f32>().unwrap() - (1.0 + (ke2 / (1.0 + ke2)) as f32)).abs() <= 1e-5
                && (g[0] - grad_ref).abs() <= 1e-4 * grad_ref
        );

        for (tag, p_left, delta, gain, check_loss) in [
            ("exp_scaled_rpiou", 1.25e-38f32, 2.5e-20f32, 1.0f32, true),
            ("ext_gain_rpiou", 1e-20f32, 0.1f32, 1e25f32, false),
        ] {
            let l_left = p_left.ln();
            let d_left = f32s(&Tensor::from_slice(&[0.0f32, l_left], [1, 2]).unwrap().softmax(1).unwrap())[1];
            let ax = 2.0 * d_left;
            let bx = Tensor::from_slice(&[0.0, l_left, 0.0, 0.0, 0.0, -1000.0, 0.0, 0.0], [1, 8, 1]).unwrap();
            let r = run_parity(
                dev,
                &single_anchor([ax, 0.5], 1.0),
                &bx,
                &z1,
                &single_gt(0., 0., ax, 1.),
                &rpiou_only(2, 0.5, 1e38, delta, gain, 1.0),
            );
            let t_w = r.want.target_score_sum as f64;
            assert!(
                r.got.is_finite()
                    && r.want.is_finite()
                    && t_w > 0.9
                    && (r.got.num_fg, r.want.num_fg) == (1, 1)
            );
            let d2 = (delta as f64).powi(2);
            let ke2 = 1e38f64 * 0.25 * (d_left as f64).powi(2) / ((ax as f64).powi(2) + d2);
            if check_loss {
                let ref_l = (t_w * (1.0 + ke2 / (1.0 + ke2))) as f32;
                assert!(
                    (r.want.total_value - ref_l).abs() <= 1e-4 * ref_l
                        && (r.got.total_value - ref_l).abs() <= 1e-3 * ref_l
                );
            }
            let coord_g = 0.5 * (t_w * gain as f64) * 1e38 * d_left as f64
                / (((ax as f64).powi(2) + d2) * (1.0 + ke2).powi(2));
            let logit_ref = -(coord_g * d_left as f64) as f32;
            if !check_loss {
                assert!((r.g_box_cpu[1] - logit_ref).abs() <= 1e-3 * logit_ref.abs());
            }
            assert!((r.g_box_gpu[1] - logit_ref).abs() <= 2e-2 * logit_ref.abs());
            close_vec(&r.g_box_gpu, &r.g_box_cpu, 2e-2 * logit_ref.abs(), 2e-2, tag);
        }
    }

    // 8. Extreme `OT-DFL` logits (`R = 6`, `[-1e38; 5, 0]`, `dfl_ot_weight = 0.25`).
    {
        let bx = side_pattern(&[-1e38, -1e38, -1e38, -1e38, -1e38, 0.0], n64);
        let r = run_parity(dev, &a64, &bx, &z_cls, &gt24, &ot_only(6, 1.0, 0.25));
        let (t_w, ref_l) =
            (r.want.target_score_sum as f64, (2e38f64 * r.want.target_score_sum as f64) as f32);
        assert!(
            t_w > 0.0 && (r.got.num_fg, r.want.num_fg) == (1, 1) && r.got.is_finite() && r.want.is_finite()
        );
        assert!(
            (r.want.total_value - ref_l).abs() <= 1e-4 * ref_l
                && (r.got.total_value - ref_l).abs() <= 1e-4 * ref_l
        );
        close_vec(&r.g_box_gpu, &r.g_box_cpu, 1e-4, 1e-3, "extreme_neg1e38_otdfl");
    }

    // 9, 11, 12. Equal-sum (`-1000`), small-excluded (`-20`), and subnormal (`-89`) OT-DFL tails.
    {
        let (anc, cfg0) = (single_anchor([3.5, 3.5], 8.0), ot_only(4, 1.0, 0.0));
        for (tag, tail, weight, check_grad, check_bin0) in [
            ("equal_sum_otdfl", -1000.0f32, 1e8f32, false, false),
            ("small_excl_otdfl", -20.0, 1e8, true, false),
            ("tiny_tail_neg89", -89.0, 1e38, true, true),
        ] {
            let bx = side_pattern(&[tail, 0.0, 0.0, -1000.0], 1);
            let b0 = detection_loss_host(&bx, &z1, &anc, &gt16, &cfg0).unwrap().total_value;
            let cfg1 = ot_only(4, 1.0, weight);
            if !check_grad {
                let c = detection_loss_host(&bx, &z1, &anc, &gt16, &cfg1).unwrap();
                let g = detection_loss(&on_dev(&bx, dev), &on_dev(&z1, dev), &anc, &gt16, &cfg1).unwrap();
                assert!(
                    (c.num_fg, g.num_fg) == (1, 1)
                        && (c.total_value - b0).abs() <= 1e-6
                        && (g.total_value - b0).abs() <= 1e-5
                );
            } else {
                let r = run_parity(dev, &anc, &bx, &z1, &gt16, &cfg1);
                let ot_ref = (weight as f64 * ((tail as f64 - 2.0f64.ln()).exp().ln_1p())) as f32;
                assert!(
                    ((r.want.total_value - b0) - ot_ref).abs() <= 1e-4
                        && ((r.got.total_value - b0) - ot_ref).abs() <= 1e-4
                );
                if check_bin0 {
                    assert!((r.g_box_gpu[0] - 0.25 * ot_ref).abs() <= 1e-4);
                }
                close_vec(&r.g_box_gpu, &r.g_box_cpu, 1e-4, 1e-3, tag);
            }
        }
    }

    // 13. Extreme `box_gain = 2e38` focal-IoU across `B = 1` and `B = 2`.
    {
        let (anc, l1) = (single_anchor([0.5, 0.5], 1.0), (1.0f32 / 7.0).ln());
        let row = [0.0, l1, 0.0, l1, 0.0, l1, 0.0, l1];
        let cfg = rpiou_only(2, 0.0, 1e-30, 0.5, 2e38, 1.0);
        let gt = ImageTargets { boxes: vec![Xyxy::new(0.25, 0.25, 0.75, 0.75)], labels: vec![0] };
        for (tag, b, tgts, expected) in [
            ("b1_focal", 1, vec![gt.clone()], 1.5e38f32),
            ("b2_two_pos", 2, vec![gt.clone(), gt.clone()], 3.0e38),
            ("b2_one_pos", 2, vec![gt, ImageTargets::default()], 3.0e38),
        ] {
            let bx = Tensor::from_slice(&(0..b).flat_map(|_| row).collect::<Vec<_>>(), [b, 8, 1]).unwrap();
            let r = run_parity(dev, &anc, &bx, &Tensor::zeros([b, 1, 1]), &tgts, &cfg);
            assert!(
                r.got.is_finite()
                    && r.want.is_finite()
                    && (r.want.total_value - expected).abs() <= 2e-2 * expected
            );
            assert!((r.got.total_value - r.want.total_value).abs() <= 1e-3 * r.want.total_value);
            let scale = max_abs(&r.g_box_cpu);
            assert!(scale > 1e36);
            close_vec(&r.g_box_gpu, &r.g_box_cpu, 1e-3 * scale, 2e-3, tag);
        }
    }

    // 14. Matching 3x3 boxes under `box_gain = 2e38`.
    {
        let r = p1(
            dev,
            [3.5, 3.5],
            1.0,
            &[-1000.0, 0.0, 0.0, -1000.0],
            [2., 2., 5., 5.],
            &rpiou_only(4, 0.5, 2.0, 0.5, 2e38, 0.0),
        );
        let (t_w, uni) = (r.want.target_score_sum as f64, 9.0 + 1e-7);
        let ref_l = (t_w * (1e-7 / uni) * (1.0 + 0.5 * (9.0 / uni)) * 2e38) as f32;
        assert!(ref_l > 1e30 && r.want.is_finite() && r.got.is_finite());
        assert!(
            (r.want.total_value - ref_l).abs() <= 1e-4 * ref_l
                && (r.got.total_value - ref_l).abs() <= 1e-3 * ref_l
        );
        let bin2_ref = (t_w * 2e38 * (-(0.5 + 9.0 / uni) * 1e-7 * 1.5 / (uni * uni)) * 0.25) as f32;
        assert!(
            (r.g_box_cpu[2] - bin2_ref).abs() <= 1e-3 * bin2_ref.abs()
                && (r.g_box_gpu[2] - bin2_ref).abs() <= 2e-3 * bin2_ref.abs()
        );
        close_vec(&r.g_box_gpu, &r.g_box_cpu, 2e-3 * bin2_ref.abs(), 2e-3, "matching_3x3_rpiou");
    }

    // 15. Subnormal-range softmax Jacobian in R-PIoU.
    {
        let r = p1(
            dev,
            [3.5, 3.5],
            1.0,
            &[-89.0, 0.0, 0.0, -1000.0],
            [1.75, 1.75, 5.25, 5.25],
            &rpiou_only(4, 0.5, 2.0, 0.5, 1e38, 0.0),
        );
        assert!(
            r.want.is_finite()
                && r.got.is_finite()
                && r.g_box_cpu[0].abs() > 0.01
                && r.g_box_gpu[0].abs() > 0.01
        );
        assert!((r.g_box_gpu[0] - r.g_box_cpu[0]).abs() <= 1e-3 * r.g_box_cpu[0].abs());
        close_vec(&r.g_box_gpu, &r.g_box_cpu, 1e-3 * max_abs(&r.g_box_cpu), 2e-3, "subnormal_jac_rpiou");
    }

    // 16 & 17. Dominant-bin Jacobian centering (`R = 4`, `k* = 1`) and symmetric inner neighbors (`R = 5`, `k* = 2`).
    {
        let r4 = p1(
            dev,
            [2.5, 2.5],
            1.0,
            &[-89.0, 0.0, -1000.0, -1000.0],
            [1.25, 1.25, 3.75, 3.75],
            &rpiou_only(4, 0.5, 2.0, 0.5, 1e38, 0.0),
        );
        assert!(r4.want.is_finite() && r4.got.is_finite());
        for s in 0..4 {
            assert!(
                r4.g_box_cpu[s * 4] > 0.04
                    && r4.g_box_cpu[s * 4 + 1] < -0.04
                    && r4.g_box_gpu[s * 4] > 0.04
                    && r4.g_box_gpu[s * 4 + 1] < -0.04
            );
            assert!(
                (0..4).map(|k| r4.g_box_cpu[s * 4 + k]).sum::<f32>().abs() < 1e-4
                    && (0..4).map(|k| r4.g_box_gpu[s * 4 + k]).sum::<f32>().abs() < 1e-4
            );
        }
        close_vec(&r4.g_box_gpu, &r4.g_box_cpu, 1e-4, 1e-3, "dominant_bin_jac_rpiou");

        let r5 = p1(
            dev,
            [3.5, 3.5],
            1.0,
            &[-89.0, -2.0, 0.0, -2.0, -1000.0],
            [1.25, 1.25, 5.75, 5.75],
            &rpiou_only(5, 0.5, 2.0, 0.5, 1e38, 0.0),
        );
        assert!(r5.want.is_finite() && r5.got.is_finite());
        for s in 0..4 {
            let ((c0, c2), (u0, u2)) = (
                (r5.g_box_cpu[s * 5], r5.g_box_cpu[s * 5 + 2]),
                (r5.g_box_gpu[s * 5], r5.g_box_gpu[s * 5 + 2]),
            );
            assert!(c0 > 0.01 && c2 < -0.01 && u0 > 0.01 && u2 < -0.01 && (u2 - c2).abs() <= 2e-3 * c2.abs());
        }
        close_vec(
            &r5.g_box_gpu,
            &r5.g_box_cpu,
            2e-3 * max_abs(&r5.g_box_cpu),
            2e-3,
            "paired_offset_jac_rpiou",
        );
    }
}
