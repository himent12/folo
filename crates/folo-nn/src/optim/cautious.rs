//! Cautious update masking (Liang et al. 2024, arXiv:2411.16085) for [`super::AdamW`] and [`super::Sgd`]:
//! zeroes coordinates whose update disagrees in sign with the reference gradient `g` (`d = g + wd*p` for coupled
//! SGD) and rescales active entries by `n / max(active, 1)` while preserving `0.0 * NaN = NaN` propagation.

use folo_core::{DType, Result, Tensor};

use super::simd::{AdamWParams, SgdParams};

#[inline]
fn same_sign(u: f32, g: f32) -> bool {
    (u > 0.0 && g > 0.0) || (u < 0.0 && g < 0.0)
}

#[inline]
fn mask_f32(u: f32, g: f32) -> f32 {
    if same_sign(u, g) { 1.0 } else { 0.0 }
}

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

/// Zero-allocation CPU cautious AdamW step on contiguous `f32` slices, matching the generic tensor path bitwise.
pub(super) fn adamw_cautious_slice(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], c: AdamWParams) {
    let n = p.len();
    assert_eq!((n, n, n), (g.len(), m.len(), v.len()));
    if n == 0 {
        return;
    }
    let mut active = 0usize;
    for ((&gi, mi), vi) in g.iter().zip(m.iter_mut()).zip(v.iter_mut()) {
        *mi = c.b1 * *mi + c.one_minus_b1 * gi;
        *vi = c.b2 * *vi + c.one_minus_b2 * (gi * gi);
        if same_sign(*mi / (vi.sqrt() / c.bc2_sqrt + c.eps), gi) {
            active += 1;
        }
    }
    let neg_step = ((n as f32) / (active.max(1) as f32)) * (-c.step_size);
    for (((pi, &gi), &mi), &vi) in p.iter_mut().zip(g).zip(m.iter()).zip(v.iter()) {
        if let Some(d) = c.decay {
            *pi *= d;
        }
        let u = mi / (vi.sqrt() / c.bc2_sqrt + c.eps);
        *pi += (u * mask_f32(u, gi)) * neg_step;
    }
}

/// Zero-allocation CPU cautious coupled-SGD step on contiguous `f32` slices, matching the generic path bitwise.
pub(super) fn sgd_coupled_cautious_slice(p: &mut [f32], g: &[f32], buf: Option<&mut [f32]>, c: SgdParams) {
    let n = p.len();
    assert_eq!(n, g.len());
    if n == 0 {
        return;
    }
    let has_wd = c.wd != 0.0;
    match buf {
        Some(b) if c.mu != 0.0 => {
            assert_eq!(n, b.len());
            let mut active = 0usize;
            for ((&pi, &gi), bi) in p.iter().zip(g).zip(b.iter_mut()) {
                let d = if has_wd { gi + c.wd * pi } else { gi };
                *bi = c.mu * *bi + d;
                let u = if c.nesterov { d + c.mu * *bi } else { *bi };
                active += usize::from(same_sign(u, d));
            }
            let neg_lr = ((n as f32) / (active.max(1) as f32)) * (-c.lr);
            for ((pi, &gi), &bi) in p.iter_mut().zip(g).zip(b.iter()) {
                let d = if has_wd { gi + c.wd * *pi } else { gi };
                let u = if c.nesterov { d + c.mu * bi } else { bi };
                *pi += (u * mask_f32(u, d)) * neg_lr;
            }
        }
        _ => {
            let active = p
                .iter()
                .zip(g)
                .filter(|&(&pi, &gi)| {
                    let d = if has_wd { gi + c.wd * pi } else { gi };
                    same_sign(d, d)
                })
                .count();
            let neg_lr = ((n as f32) / (active.max(1) as f32)) * (-c.lr);
            for (pi, &gi) in p.iter_mut().zip(g) {
                let d = if has_wd { gi + c.wd * *pi } else { gi };
                *pi += (d * mask_f32(d, d)) * neg_lr;
            }
        }
    }
}

#[inline]
fn apply_decoupled_cautious(pi: &mut f32, u: f32, ref_g: f32, neg_lr: f32, has_wd: bool, c: SgdParams) {
    let u_m = u * mask_f32(u, ref_g);
    let decay = if has_wd && (!c.cautious_wd || u_m * *pi > 0.0) { c.wd * *pi } else { 0.0 };
    *pi += u_m * neg_lr;
    if has_wd {
        *pi += -decay;
    }
}

/// Zero-allocation CPU cautious decoupled-SGD step on contiguous `f32` slices, matching the generic path bitwise.
pub(super) fn sgd_decoupled_cautious_slice(p: &mut [f32], g: &[f32], buf: Option<&mut [f32]>, c: SgdParams) {
    let n = p.len();
    assert_eq!(n, g.len());
    if n == 0 {
        return;
    }
    let has_wd = c.wd != 0.0;
    match buf {
        Some(b) if c.mu != 0.0 => {
            assert_eq!(n, b.len());
            let mut active = 0usize;
            for (&gi, bi) in g.iter().zip(b.iter_mut()) {
                *bi = c.mu * *bi + gi;
                let u = if c.nesterov { gi + c.mu * *bi } else { *bi };
                active += usize::from(same_sign(u, gi));
            }
            let neg_lr = ((n as f32) / (active.max(1) as f32)) * (-c.lr);
            for ((pi, &gi), &bi) in p.iter_mut().zip(g).zip(b.iter()) {
                let u = if c.nesterov { gi + c.mu * bi } else { bi };
                apply_decoupled_cautious(pi, u, gi, neg_lr, has_wd, c);
            }
        }
        _ => {
            let active = g.iter().filter(|&&gi| same_sign(gi, gi)).count();
            let neg_lr = ((n as f32) / (active.max(1) as f32)) * (-c.lr);
            for (pi, &gi) in p.iter_mut().zip(g) {
                apply_decoupled_cautious(pi, gi, gi, neg_lr, has_wd, c);
            }
        }
    }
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

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()
    }

    fn param(v: &[f32]) -> Tensor {
        Tensor::from_slice(v, [v.len()]).unwrap().requires_grad_()
    }

    fn grp(p: &Tensor) -> ParamGroup {
        ParamGroup::new("w", vec![("w".into(), p.clone())])
    }

    #[test]
    fn cautious_adamw_exact_masking_rescaling_and_step1_identity() {
        let (p_caut, p_std) = (param(&[1.0, -2.0, 0.5, 3.0]), param(&[1.0, -2.0, 0.5, 3.0]));
        let (g1, g2) = ([1.0f32, -1.0, 2.0, -0.5], [0.5f32, 0.2, 1.0, 0.1]);

        let mut opt_caut =
            AdamW::new(vec![grp(&p_caut).lr(0.1).momentum(0.9).weight_decay(0.05).cautious(true)]).unwrap();
        let mut opt_std = AdamW::new(vec![grp(&p_std).lr(0.1).momentum(0.9).weight_decay(0.05)]).unwrap();

        opt_caut.step(&grads_for(&p_caut, &g1)).unwrap();
        opt_std.step(&grads_for(&p_std, &g1)).unwrap();
        assert_eq!(bits(&p_caut), bits(&p_std));

        let p_before = p_caut.to_vec::<f32>().unwrap();
        let (m0, v0) = opt_caut.moments(0, 0).unwrap();
        let (m_prev, v_prev) = (m0.to_vec::<f32>().unwrap(), v0.to_vec::<f32>().unwrap());

        opt_caut.step(&grads_for(&p_caut, &g2)).unwrap();
        let p_after = p_caut.to_vec::<f32>().unwrap();

        let (b1, b2, eps, lr, wd) = (0.9f64, 0.999f64, 1e-8f64, 0.1f64, 0.05f64);
        let (decay, step_size, bc2_sqrt) =
            ((1.0 - lr * wd) as f32, (lr / (1.0 - b1.powi(2))) as f32, (1.0 - b2.powi(2)).sqrt() as f32);
        for i in 0..4 {
            let m = b1 as f32 * m_prev[i] + (1.0 - b1) as f32 * g2[i];
            let v = b2 as f32 * v_prev[i] + (1.0 - b2) as f32 * (g2[i] * g2[i]);
            let u = m / (v.sqrt() / bc2_sqrt + eps as f32);
            let active = (u > 0.0 && g2[i] > 0.0) || (u < 0.0 && g2[i] < 0.0);
            assert_eq!(active, i == 0 || i == 2);
            let expected = p_before[i] * decay - if active { (step_size * 2.0) * u } else { 0.0 };
            assert!((p_after[i] - expected).abs() < 1e-6, "idx {i}: got {} vs {expected}", p_after[i]);
        }
    }

    #[test]
    fn cautious_sgd_lyapunov_descent_coupled_l2_and_edge_cases() {
        let (p_caut, p_std) = (param(&[0.0; 4]), param(&[0.0; 4]));
        let mut opt_caut =
            Sgd::new(vec![grp(&p_caut).lr(0.1).momentum(0.9).nesterov(false).cautious(true)]).unwrap();
        let mut opt_std = Sgd::new(vec![grp(&p_std).lr(0.1).momentum(0.9).nesterov(false)]).unwrap();
        let (g1, g2) = ([10.0f32, 10.0, 10.0, 1.0], [-0.5f32, -0.5, -0.5, 1.0]);
        opt_caut.step(&grads_for(&p_caut, &g1)).unwrap();
        opt_std.step(&grads_for(&p_std, &g1)).unwrap();
        let (before_caut, before_std) = (p_caut.to_vec::<f32>().unwrap(), p_std.to_vec::<f32>().unwrap());
        opt_caut.step(&grads_for(&p_caut, &g2)).unwrap();
        opt_std.step(&grads_for(&p_std, &g2)).unwrap();
        let (after_caut, after_std) = (p_caut.to_vec::<f32>().unwrap(), p_std.to_vec::<f32>().unwrap());
        let dot = |a: &[f32], b: &[f32]| -> f64 { (0..4).map(|i| (a[i] - b[i]) as f64 * g2[i] as f64).sum() };
        assert!(dot(&before_std, &after_std) < 0.0 && dot(&before_caut, &after_caut) > 0.0);
        assert_eq!(after_caut[..3], before_caut[..3]);
        assert!((opt_caut.momentum_buffer(0, 0).unwrap().to_vec::<f32>().unwrap()[0] - 8.5).abs() < 1e-6);

        let p_l2 = param(&[10.0, 10.0]);
        Sgd::new(vec![grp(&p_l2).lr(0.1).momentum(0.5).nesterov(false).weight_decay(1.0).cautious(true)])
            .unwrap()
            .step(&grads_for(&p_l2, &[-2.0, -2.0]))
            .unwrap();
        let v_l2 = p_l2.to_vec::<f32>().unwrap();
        assert!((v_l2[0] - 9.2).abs() < 1e-6 && (v_l2[1] - 9.2).abs() < 1e-6);

        for (decoupled, want0) in [(false, 1.89f32), (true, 1.79)] {
            let p_nm = param(&[2.0, -3.0]);
            Sgd::new(vec![
                grp(&p_nm).lr(0.1).momentum(0.0).weight_decay(0.05).decoupled_wd(decoupled).cautious(true),
            ])
            .unwrap()
            .step(&grads_for(&p_nm, &[1.0, 0.0]))
            .unwrap();
            let v = p_nm.to_vec::<f32>().unwrap();
            assert!((v[0] - want0).abs() < 1e-6 && (v[1] - (-2.985)).abs() < 1e-6);
        }

        let p_zero = param(&[2.0, -3.0]);
        let mut opt_z =
            Sgd::new(vec![grp(&p_zero).lr(0.1).momentum(0.9).nesterov(false).cautious(true)]).unwrap();
        opt_z.step(&grads_for(&p_zero, &[10.0, -10.0])).unwrap();
        let mid = p_zero.to_vec::<f32>().unwrap();
        opt_z.step(&grads_for(&p_zero, &[-0.1, 0.1])).unwrap();
        assert_eq!(p_zero.to_vec::<f32>().unwrap(), mid);

        let p_tiny = param(&[1.0, 1.0]);
        AdamW::new(vec![grp(&p_tiny).lr(0.1).momentum(0.9).adam(0.999, 1e-30).cautious(true)])
            .unwrap()
            .step(&grads_for(&p_tiny, &[1e-25, -1e-25]))
            .unwrap();
        let v_tiny = p_tiny.to_vec::<f32>().unwrap();
        assert!(v_tiny[0] < 1.0 && v_tiny[1] > 1.0);

        let p_nan = param(&[1.0, 2.0]);
        AdamW::new(vec![grp(&p_nan).lr(0.1).cautious(true)])
            .unwrap()
            .step(&grads_for(&p_nan, &[f32::NAN, 1.0]))
            .unwrap();
        let vn = p_nan.to_vec::<f32>().unwrap();
        assert!(vn[0].is_nan() && vn[1].is_finite());

        let p_empty = Tensor::zeros([0]).requires_grad_();
        AdamW::new(vec![grp(&p_empty).lr(0.1).cautious(true)])
            .unwrap()
            .step(&grads_for(&p_empty, &[]))
            .unwrap();
    }

    #[test]
    fn cautious_fast_path_matches_generic_path_bitwise_and_contract_round_trips() {
        let vals: Vec<f32> = (0..6).map(|i| i as f32 * 0.3 - 0.7).collect();
        let g1: Vec<f32> = (0..6).map(|i| (i as f32 - 2.5) * 0.4).collect();
        let g2: Vec<f32> = vec![-0.1, 0.2, 0.0, -0.05, 0.3, -0.2];
        let make_pair = |v: &[f32]| {
            let fast = Tensor::from_slice(v, [2, 3]).unwrap().requires_grad_();
            let base_t = Tensor::from_slice(v, [3, 2]).unwrap().t().unwrap();
            {
                let _g = no_grad();
                base_t.copy_from(&fast.detach()).unwrap();
            }
            let slow = base_t.requires_grad_();
            assert!(!slow.is_contiguous());
            (fast, slow)
        };

        for mode in 0..3 {
            let (fast, slow) = make_pair(&vals);
            let mk_opt = |t: &Tensor| -> Box<dyn Optimizer> {
                let g = ParamGroup::new("decay", vec![("w".into(), t.clone())])
                    .lr(0.05)
                    .momentum(0.9)
                    .weight_decay(0.02)
                    .cautious(true);
                let g = if mode == 2 { g.decoupled_wd(true).cautious_wd(true) } else { g };
                if mode == 0 {
                    Box::new(AdamW::new(vec![g]).unwrap())
                } else {
                    Box::new(Sgd::new(vec![g]).unwrap())
                }
            };
            let (mut a, mut b) = (mk_opt(&fast), mk_opt(&slow));
            for g in [&g1, &g2, &g1] {
                a.step(&grads_for(&fast, g)).unwrap();
                b.step(&grads_for(&slow, g)).unwrap();
                assert_eq!(bits(&fast), bits(&slow), "mode {mode} fast vs generic mismatch");
            }
        }

        let (fast_inf, slow_inf) = make_pair(&[f32::INFINITY, -f32::INFINITY, 1.0, -2.0, 0.5, 3.0]);
        let inf_grad = [0.0f32, 0.0, 0.5, -0.5, 0.0, 1.0];
        let mk_inf = |t: &Tensor| {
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
        };
        mk_inf(&fast_inf).step(&grads_for(&fast_inf, &inf_grad)).unwrap();
        mk_inf(&slow_inf).step(&grads_for(&slow_inf, &inf_grad)).unwrap();
        assert_eq!(bits(&fast_inf), bits(&slow_inf));
        let xf0 = fast_inf.to_vec::<f32>().unwrap()[0];
        assert!(xf0.is_infinite() && xf0.is_sign_positive());

        let p = param(&[1.0, 2.0]);
        assert!(
            !serde_json::to_string(&AdamW::new(vec![grp(&p)]).unwrap().contract())
                .unwrap()
                .contains("cautious")
        );
        let mk_kind = |kind: OptimKind, g: ParamGroup| -> Box<dyn Optimizer> {
            match kind {
                OptimKind::AdamW => Box::new(AdamW::new(vec![g]).unwrap()),
                OptimKind::Sgd => Box::new(Sgd::new(vec![g]).unwrap()),
                OptimKind::MuSgd => unreachable!(),
            }
        };
        for kind in [OptimKind::AdamW, OptimKind::Sgd] {
            let json = serde_json::to_string(&mk_kind(kind, grp(&p).cautious(true)).contract()).unwrap();
            assert!(json.contains("\"cautious\":true"));
            let mut opt2 = mk_kind(kind, grp(&p));
            opt2.apply_contract(&serde_json::from_str::<OptimContract>(&json).unwrap()).unwrap();
            assert!(opt2.groups()[0].cautious);
        }

        assert!(
            MuSgd::new(vec![ParamGroup::new("decay", vec![("w".into(), p.clone())]).cautious(true)]).is_err()
        );
        let p2 = param(&[3.0, 4.0]);
        let mut musgd = MuSgd::new(vec![
            ParamGroup::new("decay", vec![("w".into(), p)]).lr(0.01),
            ParamGroup::new("bias", vec![("b".into(), p2.clone())]).lr(0.01),
        ])
        .unwrap();
        musgd.groups_mut()[1].cautious = true;
        assert!(musgd.step(&grads_for(&p2, &[1.0, -1.0])).is_err());
        assert_eq!((musgd.step_count(), p2.to_vec::<f32>().unwrap()), (0, vec![3.0, 4.0]));
        musgd.groups_mut()[1].cautious = false;
        let mut bad_contract = musgd.contract();
        bad_contract.groups[0].lr = 0.5;
        bad_contract.groups[1].cautious = true;
        assert!(musgd.apply_contract(&bad_contract).is_err());
        assert_eq!(musgd.groups()[0].base_lr, 0.01);
    }
}
