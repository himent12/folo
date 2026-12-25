//! Unit tests for `S-AEIoU` and `CRPS-DFL`: `f64` central finite-difference gradient checks,
//! extreme & degenerate edge-case regressions, and config validation / serde round-trips.

use super::terms::{crps_dfl, saeiou_box_f64};
use super::tests::{boxes, f32v, grad_vec};
use super::*;
use crate::decode::make_anchors;

#[test]
fn saeiou_f64_central_fd_grad_check() {
    let cases = [
        ([2.3, 3.1, 10.7, 12.4], [3.0, 2.5, 11.2, 13.0], 0.5, 2.0, 0.5),
        ([0.5, 0.5, 2.5, 8.5], [1.0, 1.0, 2.0, 9.0], 0.0, 2.0, 0.5),
        ([0.0, 0.0, 1.2, 1.4], [15.0, 18.0, 20.0, 22.0], 1.0, 3.0, 0.5),
        ([1e-3, 2e-3, 5e-3, 6e-3], [2e-3, 1e-3, 7e-3, 5e-3], 0.5, 2.0, 0.5),
        ([1e7, 2e7, 4e7, 5e7], [1.5e7, 1.8e7, 4.5e7, 5.2e7], 0.5, 2.0, 0.5),
        ([0.0, 0.0, 2e6, 0.2], [0.0, 0.0, 1.5e6, 0.2], 0.5, 2.0, 0.5),
        ([0.0, 0.0, 100.0, 2.0], [10.0, 0.5, 90.0, 2.5], 0.7, 1.5, 0.25),
    ];
    for (idx, &(a, b, beta, kappa, d0)) in cases.iter().enumerate() {
        let (loss, grad) = saeiou_box_f64(a, b, beta, kappa, d0);
        assert!(loss.is_finite() && loss >= 0.0, "case {idx}: {loss}");
        let eps_mag = (a[2] - a[0]).abs().min((a[3] - a[1]).abs()).max(1e-3);
        for c in 0..4 {
            let h_c = 1e-6 * a[c].abs().max(b[c].abs()).max(1.0);
            let h_thin = (1e-6 * eps_mag).max(1e-8 * a[c].abs());
            let eps = if c % 2 == 0 {
                h_thin.max(h_c.min(1e-5 * (a[2] - a[0]).abs().max(1.0)))
            } else {
                h_thin.max(1e-7 * (a[3] - a[1]).abs().max(1e-4))
            };
            let (mut ap, mut am) = (a, a);
            ap[c] += eps;
            am[c] -= eps;
            let fd = (saeiou_box_f64(ap, b, beta, kappa, d0).0 - saeiou_box_f64(am, b, beta, kappa, d0).0)
                / (2.0 * eps);
            assert!((grad[c] - fd).abs() <= 1e-10 + 1e-5 * fd.abs().max(grad[c].abs()), "case {idx} c={c}");
        }
    }
    let l_lo = saeiou_box_f64([0.0, 0.0, 9.99999e5, 0.2], [0.0, 0.0, 7.5e5, 0.2], 0.5, 2.0, 0.5).0;
    let l_hi = saeiou_box_f64([0.0, 0.0, 1.000001e6, 0.2], [0.0, 0.0, 7.5e5, 0.2], 0.5, 2.0, 0.5).0;
    assert!((l_lo - l_hi).abs() < 1e-5);
}

#[test]
fn saeiou_extreme_and_degenerate_edge_cases() {
    let huge_a = boxes(&[0.0, 0.0, 1e15, 1e15]).requires_grad_();
    let l_huge = saeiou_loss(&huge_a, &boxes(&[1e14, 2e14, 1.1e15, 1.2e15]), 0.5, 2.0, 0.5).unwrap();
    let lv = f32v(&l_huge)[0];
    assert!(
        lv.is_finite()
            && lv > 0.0
            && lv < 2.0
            && grad_vec(&l_huge.sum_all().unwrap(), &huge_a).iter().all(|v| v.is_finite()),
        "huge 1e15 S-AEIoU loss out of range: {lv}"
    );

    let edge_a = boxes(&[
        0.0, 0.0, 1e-12, 1e-12, 5.0, 5.0, 5.0, 5.0, 10.0, 12.0, 4.0, 6.0, 1.0, 1.0, 1.0, 8.0, 0.0, 0.0, 10.0,
        10.0,
    ])
    .requires_grad_();
    let edge_b = boxes(&[
        0.0, 0.0, 1e-12, 1e-12, 5.0, 5.0, 8.0, 8.0, 2.0, 3.0, 9.0, 11.0, 0.0, 0.0, 5.0, 5.0, 0.0, 0.0, 10.0,
        10.0,
    ]);
    let l_edge = saeiou_loss(&edge_a, &edge_b, 0.5, 2.0, 0.5).unwrap();
    let lv = f32v(&l_edge);
    assert!(lv.iter().all(|v| v.is_finite() && *v >= 0.0) && lv[4] < 1e-6);
    assert!(grad_vec(&l_edge.sum_all().unwrap(), &edge_a).iter().all(|v| v.is_finite()));

    let bg = boxes(&[0.0, 0.0, 4.0, 4.0]);
    for bad in [[f32::NAN, 0.0, 4.0, 4.0], [0.0, f32::INFINITY, 4.0, 4.0], [f32::NEG_INFINITY, 0.0, 4.0, 4.0]]
    {
        let bp = boxes(&bad).requires_grad_();
        let lb = saeiou_loss(&bp, &bg, 0.5, 2.0, 0.5).unwrap();
        assert!(f32v(&lb)[0].is_nan() && grad_vec(&lb.sum_all().unwrap(), &bp).iter().all(|v| v.is_nan()));
    }

    let anchors = make_anchors(64, 64, &[8, 16], 0.5);
    let targets =
        vec![ImageTargets { boxes: vec![Xyxy::new(10.0, 12.0, 44.0, 48.0)], labels: vec![0], weights: None }];
    for reg_max in [2usize, 16] {
        for nwd_weight in [0.0f32, 0.5] {
            let mut rng = folo_core::rng::Rng::seed(101 + reg_max as u64);
            let bx =
                Tensor::rand_uniform([1, 4 * reg_max, anchors.len()], -2.0, 3.0, &mut rng).requires_grad_();
            let cx = Tensor::rand_uniform([1, 2, anchors.len()], -3.0, 2.0, &mut rng).requires_grad_();
            let cfg =
                LossConfig { reg_max, box_loss: BoxLossKind::Saeiou, nwd_weight, ..LossConfig::default() };
            let out = detection_loss(&bx, &cx, &anchors, &targets, &cfg).unwrap();
            let gb = grad_vec(&out.total, &bx);
            assert!(
                out.is_finite()
                    && out.num_fg > 0
                    && gb.iter().all(|v| v.is_finite())
                    && gb.iter().any(|v| v.abs() > 1e-6)
            );
        }
    }
}

fn crps_side_oracle_f64(logits: &[f64], j: usize, wl: f64) -> f64 {
    let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&x| (x - m).exp()).collect();
    let (z, mut cdf, mut sum) = (exps.iter().sum::<f64>(), 0.0, 0.0);
    for (k, &e) in exps.iter().enumerate().take(logits.len() - 1) {
        cdf += e / z;
        let target = if k < j {
            0.0
        } else if k == j {
            wl
        } else {
            1.0
        };
        sum += (cdf - target).powi(2);
    }
    sum
}

#[test]
fn crps_dfl_f64_fd_and_edge_cases() {
    for r in [2usize, 16] {
        let mut rng = folo_core::rng::Rng::seed(2026 + r as u64);
        let raw: Vec<f32> = (0..4 * r).map(|_| rng.uniform(-3.0, 3.0)).collect();
        let (lb, lw, sw_arr) =
            ([0, r - 2, (r - 2) / 2, (r - 2).min(1)], [1.0f32, 0.01, 0.73, 0.35], [0.25f32; 4]);
        let logits = Tensor::from_vec(raw.clone(), [1, 4, r]).unwrap().requires_grad_();
        let out = crps_dfl(&logits, &lb, &lw, &sw_arr, 0.5, 1.75, 1.5).unwrap();
        let (loss_val, grad, scale) =
            (out.item::<f32>().unwrap() as f64, grad_vec(&out, &logits), (0.5 * 1.5) / 1.75);
        let mut want_loss = 0.0;
        for side in 0..4 {
            let row: Vec<f64> = raw[side * r..(side + 1) * r].iter().map(|&v| v as f64).collect();
            let sw = scale * sw_arr[side] as f64;
            want_loss += sw * crps_side_oracle_f64(&row, lb[side], lw[side] as f64);
            for k in 0..r {
                let (mut rp, mut rm) = (row.clone(), row.clone());
                rp[k] += 1e-6;
                rm[k] -= 1e-6;
                let fd = sw
                    * (crps_side_oracle_f64(&rp, lb[side], lw[side] as f64)
                        - crps_side_oracle_f64(&rm, lb[side], lw[side] as f64))
                    / 2e-6;
                let g = grad[side * r + k] as f64;
                assert!((g - fd).abs() <= 1e-5 + 1e-4 * fd.abs(), "R={r} side={side} k={k}: {g} vs {fd}");
            }
        }
        assert!((loss_val - want_loss).abs() <= 1e-5 * (1.0 + want_loss));
    }

    let mut exact = vec![-60.0f32; 64];
    (0..4).for_each(|s| (exact[s * 16 + 3], exact[s * 16 + 4]) = ((0.7f32).ln(), (0.3f32).ln()));
    let lex = Tensor::from_vec(exact, [1, 4, 16]).unwrap().requires_grad_();
    let oex = crps_dfl(&lex, &[3; 4], &[0.7; 4], &[0.25; 4], 1.0, 1.0, 1.5).unwrap();
    assert!(oex.item::<f32>().unwrap().abs() < 1e-7 && grad_vec(&oex, &lex).iter().all(|v| v.abs() < 1e-6));

    let mut ext = vec![-1e38f32; 64];
    (0..4).for_each(|s| ext[s * 16 + 15] = 0.0);
    let lext = Tensor::from_vec(ext, [1, 4, 16]).unwrap().requires_grad_();
    let oext = crps_dfl(&lext, &[0, 7, 14, 0], &[1.0, 0.5, 0.01, 0.25], &[0.25; 4], 0.5, 1.0, 1.5).unwrap();
    assert!(oext.item::<f32>().unwrap().is_finite() && grad_vec(&oext, &lext).iter().all(|v| v.is_finite()));

    let mut nan = vec![0.0f32; 64];
    nan[2] = f32::NAN;
    let lnan = Tensor::from_vec(nan, [1, 4, 16]).unwrap().requires_grad_();
    let onan = crps_dfl(&lnan, &[3; 4], &[0.5; 4], &[0.25; 4], 0.5, 1.0, 1.5).unwrap();
    assert!(onan.item::<f32>().unwrap().is_nan() && grad_vec(&onan, &lnan)[..16].iter().all(|v| v.is_nan()));
}

#[test]
fn saeiou_and_crps_config_validation_and_serde() {
    assert!(serde_json::to_string(&LossConfig::default()).unwrap().contains("dfl_crps_weight"));
    let cfg = LossConfig {
        box_loss: BoxLossKind::Saeiou,
        dfl_crps_weight: 0.25,
        cls_loss: ClsLossKind::Vfl,
        ..LossConfig::default()
    };
    assert!(cfg.validate_params().is_ok());
    let json = serde_json::to_string(&cfg).unwrap();
    assert!(json.contains("\"saeiou\"") && json.contains("\"vfl\""));
    assert_eq!(serde_json::from_str::<LossConfig>(&json).unwrap(), cfg);
    for w in [-0.01, f32::NAN, f32::INFINITY] {
        assert!(LossConfig { dfl_crps_weight: w, ..LossConfig::default() }.validate_params().is_err());
    }
}
