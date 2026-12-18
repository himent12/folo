//! Cautious update masking (Liang et al. 2024, arXiv:2411.16085) for [`super::AdamW`], [`super::Sgd`], and
//! [`super::MuSgd`]: zeroes coordinates whose update disagrees in sign with the reference gradient `g`
//! (`d = g + wd*p` for coupled SGD) and rescales active entries by `n / max(active, 1)` while preserving
//! `0.0 * NaN = NaN` propagation.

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

#[inline]
fn cautious_neg_step(n: usize, active: usize, step: f32) -> f32 {
    ((n as f32) / (active.max(1) as f32)) * (-step)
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
    let neg_step = cautious_neg_step(n, active, c.step_size);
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
            let neg_lr = cautious_neg_step(n, active, c.lr);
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
            let neg_lr = cautious_neg_step(n, active, c.lr);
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
            let neg_lr = cautious_neg_step(n, active, c.lr);
            for ((pi, &gi), &bi) in p.iter_mut().zip(g).zip(b.iter()) {
                let u = if c.nesterov { gi + c.mu * bi } else { bi };
                apply_decoupled_cautious(pi, u, gi, neg_lr, has_wd, c);
            }
        }
        _ => {
            let active = g.iter().filter(|&&gi| same_sign(gi, gi)).count();
            let neg_lr = cautious_neg_step(n, active, c.lr);
            for (pi, &gi) in p.iter_mut().zip(g) {
                apply_decoupled_cautious(pi, gi, gi, neg_lr, has_wd, c);
            }
        }
    }
}

/// Zero-allocation CPU cautious Muon parameter update on contiguous `f32` slices:
/// zeroes coordinates where `o` disagrees in sign with `g` and rescales active entries by
/// `n / max(active, 1)`, matching the generic tensor path bitwise.
pub(super) fn muon_cautious_apply_slice(p: &mut [f32], o: &[f32], g: &[f32], lr: f32) {
    let n = p.len();
    assert_eq!((n, n), (o.len(), g.len()));
    if n == 0 {
        return;
    }
    let active = o.iter().zip(g).filter(|&(&oi, &gi)| same_sign(oi, gi)).count();
    let neg_step = cautious_neg_step(n, active, lr);
    for ((pi, &oi), &gi) in p.iter_mut().zip(o).zip(g) {
        *pi += (oi * mask_f32(oi, gi)) * neg_step;
    }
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
        oc.step(&grads_for(&p_c, &g1)).unwrap();
        os.step(&grads_for(&p_s, &g1)).unwrap();
        let (bc, bs) = (p_c.to_vec::<f32>().unwrap(), p_s.to_vec::<f32>().unwrap());
        oc.step(&grads_for(&p_c, &g2)).unwrap();
        os.step(&grads_for(&p_s, &g2)).unwrap();
        let (ac, as_) = (p_c.to_vec::<f32>().unwrap(), p_s.to_vec::<f32>().unwrap());
        let dot = |a: &[f32], b: &[f32]| -> f64 { (0..4).map(|i| (a[i] - b[i]) as f64 * g2[i] as f64).sum() };
        assert!(dot(&bs, &as_) < 0.0 && dot(&bc, &ac) > 0.0 && ac[..3] == bc[..3]);
        assert!((oc.momentum_buffer(0, 0).unwrap().to_vec::<f32>().unwrap()[0] - 8.5).abs() < 1e-6);

        let p_l2 = param(&[10.0, 10.0]);
        Sgd::new(vec![grp(&p_l2).lr(0.1).momentum(0.5).nesterov(false).weight_decay(1.0).cautious(true)])
            .unwrap()
            .step(&grads_for(&p_l2, &[-2.0, -2.0]))
            .unwrap();
        assert!(p_l2.to_vec::<f32>().unwrap().iter().all(|&v| (v - 9.2).abs() < 1e-6));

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

        let p_z = param(&[2.0, -3.0]);
        let mut oz = Sgd::new(vec![grp(&p_z).lr(0.1).momentum(0.9).nesterov(false).cautious(true)]).unwrap();
        oz.step(&grads_for(&p_z, &[10.0, -10.0])).unwrap();
        let mid = p_z.to_vec::<f32>().unwrap();
        oz.step(&grads_for(&p_z, &[-0.1, 0.1])).unwrap();
        assert_eq!(p_z.to_vec::<f32>().unwrap(), mid);

        let (p_tiny, p_nan, p_empty) =
            (param(&[1.0, 1.0]), param(&[1.0, 2.0]), Tensor::zeros([0]).requires_grad_());
        AdamW::new(vec![grp(&p_tiny).lr(0.1).momentum(0.9).adam(0.999, 1e-30).cautious(true)])
            .unwrap()
            .step(&grads_for(&p_tiny, &[1e-25, -1e-25]))
            .unwrap();
        let vt = p_tiny.to_vec::<f32>().unwrap();
        assert!(vt[0] < 1.0 && vt[1] > 1.0);
        AdamW::new(vec![grp(&p_nan).lr(0.1).cautious(true)])
            .unwrap()
            .step(&grads_for(&p_nan, &[f32::NAN, 1.0]))
            .unwrap();
        let vn = p_nan.to_vec::<f32>().unwrap();
        assert!(vn[0].is_nan() && vn[1].is_finite());
        AdamW::new(vec![grp(&p_empty).lr(0.1).cautious(true)])
            .unwrap()
            .step(&grads_for(&p_empty, &[]))
            .unwrap();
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

        let p = param(&[1.0, 2.0]);
        assert!(
            !serde_json::to_string(&AdamW::new(vec![grp(&p)]).unwrap().contract())
                .unwrap()
                .contains("cautious")
        );
        let mk_kind = |k: OptimKind, g: ParamGroup| -> Box<dyn Optimizer> {
            if k == OptimKind::AdamW {
                Box::new(AdamW::new(vec![g]).unwrap())
            } else {
                Box::new(Sgd::new(vec![g]).unwrap())
            }
        };
        for kind in [OptimKind::AdamW, OptimKind::Sgd] {
            let json = serde_json::to_string(&mk_kind(kind, grp(&p).cautious(true)).contract()).unwrap();
            assert!(json.contains("\"cautious\":true"));
            let mut opt2 = mk_kind(kind, grp(&p));
            opt2.apply_contract(&serde_json::from_str::<OptimContract>(&json).unwrap()).unwrap();
            assert!(opt2.groups()[0].cautious);
        }

        let w = Tensor::from_slice(&[1.0f32, -2.0, 0.5, 3.0], [2, 2]).unwrap().requires_grad_();
        let b = param(&[3.0, 4.0]);
        let mut musgd = MuSgd::new(vec![
            ParamGroup::new("decay", vec![("w".into(), w.clone())]).lr(0.01).cautious(true),
            ParamGroup::new("bias", vec![("b".into(), b.clone())]).lr(0.01).cautious(true),
        ])
        .unwrap();
        let musgd_json = serde_json::to_string(&musgd.contract()).unwrap();
        assert!(musgd_json.contains("\"cautious\":true"));
        let mut musgd2 = MuSgd::new(vec![
            ParamGroup::new("decay", vec![("w".into(), w)]).lr(0.01),
            ParamGroup::new("bias", vec![("b".into(), b)]).lr(0.01),
        ])
        .unwrap();
        musgd2.apply_contract(&serde_json::from_str::<OptimContract>(&musgd_json).unwrap()).unwrap();
        assert!(musgd2.groups()[0].cautious && musgd2.groups()[1].cautious);
        assert!(
            !serde_json::to_string(
                &MuSgd::new(vec![ParamGroup::new("decay", vec![("w".into(), p)])]).unwrap().contract()
            )
            .unwrap()
            .contains("cautious")
        );
        musgd.step(&grads_for(&musgd.groups()[1].params[0].1, &[1.0, -1.0])).unwrap();
        assert_eq!(musgd.step_count(), 1);
    }
}
