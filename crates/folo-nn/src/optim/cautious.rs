//! Cautious update masking (Liang et al. 2024, arXiv:2411.16085) for [`super::AdamW`], [`super::Sgd`], and
//! [`super::MuSgd`]: zeroes coordinates whose update disagrees in sign with the reference gradient `g`
//! (`d = g + wd*p` for coupled SGD) and rescales active entries by `n / max(active, 1)` while preserving
//! `0.0 * NaN = NaN` propagation.

use folo_core::{DType, Result, Tensor};

use super::simd::muon_cautious_apply_slice;

/// Generic (any-device / non-contiguous) cautious sign-agreement mask and on-device rescaling factor
/// `n / max(active, 1)` with zero host readbacks.
pub(super) fn cautious_mask_and_scale_tensor(u: &Tensor, g: &Tensor) -> Result<(Tensor, Tensor)> {
    let (dev, n) = (u.device(), u.numel());
    if n == 0 {
        return Ok((u.zeros_like()?, Tensor::full_with([], 1.0, DType::F32, dev)?));
    }
    let mask = u.gt_scalar(0.0)?.mul(&g.gt_scalar(0.0)?)?.add(&u.lt_scalar(0.0)?.mul(&g.lt_scalar(0.0)?)?)?;
    let active = mask.sum_all()?.maximum(&Tensor::full_with([], 1.0, DType::F32, dev)?)?;
    Ok((mask, Tensor::full_with([], n as f64, DType::F32, dev)?.div(&active)?))
}

/// Apply cautious Muon update `p -= lr * (n / max(active, 1)) * (o * I[same_sign(o, g)])` on any device,
/// using zero-allocation CPU slices when contiguous/disjoint and zero-host-sync tensor ops on GPU.
pub(super) fn muon_cautious_apply_tensor(p: &Tensor, o: &Tensor, g: &Tensor, lr: f32) -> Result<()> {
    if super::cpu_fast_disjoint(&[p], o)
        && super::cpu_fast_disjoint(&[p], g)
        && o.is_contiguous()
        && g.is_contiguous()
    {
        o.with_f32_slice(|os| {
            g.with_f32_slice(|gs| p.update_f32(|ps| muon_cautious_apply_slice(ps, os, gs, lr)))
        })???;
        return Ok(());
    }
    let (mask, scale) = cautious_mask_and_scale_tensor(o, g)?;
    let o_eff = o.mul(&mask)?;
    p.add_assign(&o_eff.mul(&scale.mul_scalar(-lr)?)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use folo_core::{Grads, Tensor, no_grad};

    use crate::optim::{AdamW, MuSgd, OptimContract, OptimKind, Optimizer, ParamGroup, Sgd};

    fn grads_for(p: &Tensor, v: &[f32]) -> Grads {
        let mut g = Grads::default();
        g.insert(p, Tensor::from_slice(v, p.shape()).unwrap());
        g
    }
    fn f32s(t: &Tensor) -> Vec<f32> {
        t.to_vec::<f32>().unwrap()
    }
    fn bits(t: &Tensor) -> Vec<u32> {
        f32s(t).into_iter().map(f32::to_bits).collect()
    }
    fn param(v: &[f32]) -> Tensor {
        Tensor::from_slice(v, [v.len()]).unwrap().requires_grad_()
    }
    fn grp(p: &Tensor) -> ParamGroup {
        ParamGroup::new("w", vec![("w".into(), p.clone())])
    }
    fn step_one(opt: &mut dyn Optimizer, p: &Tensor, g: &[f32]) {
        opt.step(&grads_for(p, g)).unwrap();
    }

    #[test]
    fn cautious_adamw_exact_masking_rescaling_and_step1_identity() {
        let (p_caut, p_std) = (param(&[1.0, -2.0, 0.5, 3.0]), param(&[1.0, -2.0, 0.5, 3.0]));
        let (g1, g2) = ([1.0f32, -1.0, 2.0, -0.5], [0.5f32, 0.2, 1.0, 0.1]);
        let mut opt_caut =
            AdamW::new(vec![grp(&p_caut).lr(0.1).momentum(0.9).weight_decay(0.05).cautious(true)]).unwrap();
        let mut opt_std = AdamW::new(vec![grp(&p_std).lr(0.1).momentum(0.9).weight_decay(0.05)]).unwrap();
        step_one(&mut opt_caut, &p_caut, &g1);
        step_one(&mut opt_std, &p_std, &g1);
        assert_eq!(bits(&p_caut), bits(&p_std));

        let (p_before, (m0, v0)) = (f32s(&p_caut), opt_caut.moments(0, 0).unwrap());
        let (m_prev, v_prev) = (f32s(m0), f32s(v0));
        step_one(&mut opt_caut, &p_caut, &g2);
        let p_after = f32s(&p_caut);
        let (b1, b2, eps, lr, wd) = (0.9f64, 0.999f64, 1e-8f64, 0.1f64, 0.05f64);
        let (decay, step_size, bc2_sqrt) =
            ((1.0 - lr * wd) as f32, (lr / (1.0 - b1.powi(2))) as f32, (1.0 - b2.powi(2)).sqrt() as f32);
        for i in 0..4 {
            let m = b1 as f32 * m_prev[i] + (1.0 - b1) as f32 * g2[i];
            let v = b2 as f32 * v_prev[i] + (1.0 - b2) as f32 * (g2[i] * g2[i]);
            let u = m / (v.sqrt() / bc2_sqrt + eps as f32);
            let active = (u > 0.0 && g2[i] > 0.0) || (u < 0.0 && g2[i] < 0.0);
            assert_eq!(active, i == 0 || i == 2);
            let want = p_before[i] * decay - if active { (step_size * 2.0) * u } else { 0.0 };
            assert!((p_after[i] - want).abs() < 1e-6, "idx {i}: {} vs {want}", p_after[i]);
        }
    }

    #[test]
    fn cautious_sgd_lyapunov_descent_coupled_l2_and_edge_cases() {
        let (p_c, p_s) = (param(&[0.0; 4]), param(&[0.0; 4]));
        let mut oc = Sgd::new(vec![grp(&p_c).lr(0.1).momentum(0.9).nesterov(false).cautious(true)]).unwrap();
        let mut os = Sgd::new(vec![grp(&p_s).lr(0.1).momentum(0.9).nesterov(false)]).unwrap();
        let (g1, g2) = ([10.0f32, 10.0, 10.0, 1.0], [-0.5f32, -0.5, -0.5, 1.0]);
        step_one(&mut oc, &p_c, &g1);
        step_one(&mut os, &p_s, &g1);
        let (bc, bs) = (f32s(&p_c), f32s(&p_s));
        step_one(&mut oc, &p_c, &g2);
        step_one(&mut os, &p_s, &g2);
        let (ac, as_) = (f32s(&p_c), f32s(&p_s));
        let dot = |a: &[f32], b: &[f32]| -> f64 { (0..4).map(|i| (a[i] - b[i]) as f64 * g2[i] as f64).sum() };
        assert!(dot(&bs, &as_) < 0.0 && dot(&bc, &ac) > 0.0 && ac[..3] == bc[..3]);
        assert!((f32s(oc.momentum_buffer(0, 0).unwrap())[0] - 8.5).abs() < 1e-6);

        let p_l2 = param(&[10.0, 10.0]);
        step_one(
            &mut Sgd::new(vec![
                grp(&p_l2).lr(0.1).momentum(0.5).nesterov(false).weight_decay(1.0).cautious(true),
            ])
            .unwrap(),
            &p_l2,
            &[-2.0, -2.0],
        );
        assert!(f32s(&p_l2).iter().all(|&v| (v - 9.2).abs() < 1e-6));

        for (decoupled, want0) in [(false, 1.89f32), (true, 1.79)] {
            let p_nm = param(&[2.0, -3.0]);
            step_one(
                &mut Sgd::new(vec![
                    grp(&p_nm)
                        .lr(0.1)
                        .momentum(0.0)
                        .weight_decay(0.05)
                        .decoupled_wd(decoupled)
                        .cautious(true),
                ])
                .unwrap(),
                &p_nm,
                &[1.0, 0.0],
            );
            let v = f32s(&p_nm);
            assert!((v[0] - want0).abs() < 1e-6 && (v[1] - (-2.985)).abs() < 1e-6);
        }

        let p_z = param(&[2.0, -3.0]);
        let mut oz = Sgd::new(vec![grp(&p_z).lr(0.1).momentum(0.9).nesterov(false).cautious(true)]).unwrap();
        step_one(&mut oz, &p_z, &[10.0, -10.0]);
        let mid = f32s(&p_z);
        step_one(&mut oz, &p_z, &[-0.1, 0.1]);
        assert_eq!(f32s(&p_z), mid);

        let (p_tiny, p_nan, p_empty) =
            (param(&[1.0, 1.0]), param(&[1.0, 2.0]), Tensor::zeros([0]).requires_grad_());
        for (p, eps, g) in [
            (&p_tiny, 1e-30, &[1e-25f32, -1e-25][..]),
            (&p_nan, 1e-8, &[f32::NAN, 1.0]),
            (&p_empty, 1e-8, &[]),
        ] {
            step_one(
                &mut AdamW::new(vec![grp(p).lr(0.1).momentum(0.9).adam(0.999, eps).cautious(true)]).unwrap(),
                p,
                g,
            );
        }
        let (vt, vn) = (f32s(&p_tiny), f32s(&p_nan));
        assert!(vt[0] < 1.0 && vt[1] > 1.0 && vn[0].is_nan() && vn[1].is_finite());
    }

    #[test]
    fn cautious_fast_path_matches_generic_path_bitwise_and_contract_round_trips() {
        let vals: Vec<f32> = (0..6).map(|i| i as f32 * 0.3 - 0.7).collect();
        let g1: Vec<f32> = (0..6).map(|i| (i as f32 - 2.5) * 0.4).collect();
        let g2 = vec![-0.1f32, 0.2, 0.0, -0.05, 0.3, -0.2];
        let make_pair = |v: &[f32]| {
            let fast = Tensor::from_slice(v, [2, 3]).unwrap().requires_grad_();
            let base = Tensor::from_slice(v, [3, 2]).unwrap().t().unwrap();
            {
                let _g = no_grad();
                base.copy_from(&fast.detach()).unwrap();
            }
            let slow = base.requires_grad_();
            assert!(!slow.is_contiguous());
            (fast, slow)
        };
        for mode in 0..3 {
            let (fast, slow) = make_pair(&vals);
            let mk = |t: &Tensor| -> Box<dyn Optimizer> {
                let mut g = ParamGroup::new("decay", vec![("w".into(), t.clone())])
                    .lr(0.05)
                    .momentum(0.9)
                    .weight_decay(0.02)
                    .cautious(true);
                if mode == 2 {
                    g = g.decoupled_wd(true).cautious_wd(true);
                }
                if mode == 0 {
                    Box::new(AdamW::new(vec![g]).unwrap())
                } else {
                    Box::new(Sgd::new(vec![g]).unwrap())
                }
            };
            let (mut a, mut b) = (mk(&fast), mk(&slow));
            for g in [&g1, &g2, &g1] {
                a.step(&grads_for(&fast, g)).unwrap();
                b.step(&grads_for(&slow, g)).unwrap();
                assert_eq!(bits(&fast), bits(&slow), "mode {mode}");
            }
        }

        let (fi, si) = make_pair(&[f32::INFINITY, -f32::INFINITY, 1.0, -2.0, 0.5, 3.0]);
        let ig = [0.0f32, 0.0, 0.5, -0.5, 0.0, 1.0];
        for t in [&fi, &si] {
            Sgd::new(vec![
                ParamGroup::new("decay", vec![("w".into(), t.clone())])
                    .lr(0.05)
                    .momentum(0.0)
                    .weight_decay(0.1)
                    .decoupled_wd(true)
                    .cautious_wd(true)
                    .cautious(true),
            ])
            .unwrap()
            .step(&grads_for(t, &ig))
            .unwrap();
        }
        assert_eq!(bits(&fi), bits(&si));
        assert!(fi.to_vec::<f32>().unwrap()[0] == f32::INFINITY);

        let mk_kind = |k: OptimKind, g: ParamGroup| -> Box<dyn Optimizer> {
            match k {
                OptimKind::AdamW => Box::new(AdamW::new(vec![g]).unwrap()),
                OptimKind::Sgd => Box::new(Sgd::new(vec![g]).unwrap()),
                OptimKind::MuSgd => Box::new(MuSgd::new(vec![g]).unwrap()),
            }
        };
        for (kind, has_bias_group) in
            [(OptimKind::AdamW, false), (OptimKind::Sgd, false), (OptimKind::MuSgd, true)]
        {
            let p = param(&[1.0, 2.0]);
            assert!(!serde_json::to_string(&mk_kind(kind, grp(&p)).contract()).unwrap().contains("cautious"));
            let (mut opt1, mut opt2) = if has_bias_group {
                let w = Tensor::from_slice(&[1.0f32, -2.0, 0.5, 3.0], [2, 2]).unwrap().requires_grad_();
                let b = param(&[3.0, 4.0]);
                let mk = |c| -> Box<dyn Optimizer> {
                    Box::new(
                        MuSgd::new(vec![
                            ParamGroup::new("decay", vec![("w".into(), w.clone())]).lr(0.01).cautious(c),
                            ParamGroup::new("bias", vec![("b".into(), b.clone())]).lr(0.01).cautious(c),
                        ])
                        .unwrap(),
                    )
                };
                (mk(true), mk(false))
            } else {
                (mk_kind(kind, grp(&p).cautious(true)), mk_kind(kind, grp(&p)))
            };
            let json = serde_json::to_string(&opt1.contract()).unwrap();
            assert!(json.contains("\"cautious\":true"));
            opt2.apply_contract(&serde_json::from_str::<OptimContract>(&json).unwrap()).unwrap();
            assert!(opt2.groups().iter().all(|g| g.cautious));
            if has_bias_group {
                let bp = opt1.groups()[1].params[0].1.clone();
                step_one(opt1.as_mut(), &bp, &[1.0, -1.0]);
                assert_eq!(opt1.step_count(), 1);
            }
        }
    }
}
