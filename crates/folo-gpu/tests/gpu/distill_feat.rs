//! GPU integration tests for fused `cwd_loss` and `vfm_cosine_loss`:
//! - CPU/GPU forward & backward parity across F32, F16, mixed dtypes, and `!shader_f16` fallback
//! - Odd/non-square shapes covering all CWD cache tiers (`CACHE_N ∈ {1, 2, 4, 0}`), `C_vfm ∈ {7, 32, 256, 384}`
//! - Finite-difference gradient checks on GPU
//! - Edge cases: `gain == 0`, all-zero mask, masked-out NaN/Inf, active NaN/Inf, `pred==0`/`target==0`,
//!   `-Inf` CWD guard (`0 * (-Inf)` -> `0`), `GradScaler(16384/65536)`, `ModifiedInPlace`
//! - `ForwardPlans` bit-exact replay, dispatch collapse, `vram_stats()` tape VRAM reduction, and precompile registry.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_no_grad};
use folo_gpu::distill::{cwd_loss, supports_cwd, supports_vfm, vfm_cosine_loss};

use super::{
    TEST_LOCK, assert_all_finite, assert_all_zero, assert_close, assert_modified_in_place, assert_ops,
    assert_registered, check_grad, check_replay, close, dev_randn, f32s, float_dtypes, full_on,
    gpu_finite_diff_check, gpu_vec, leaf, leaf_vec, measure_vram_delta, private_dev_with_buffers,
    private_no_f16_dev, rounded, rounded_leaf, to_dev, zeros_on,
};

fn ref_cwd_loss(s: &[Tensor; 3], t: &[Tensor; 3], temp: f32, gain: f32) -> Tensor {
    let (b, t2) = (s[0].dims()[0], temp * temp);
    let mut sum: Option<Tensor> = None;
    for l in 0..3 {
        let [bl, c, h, w] = *s[l].dims() else { panic!("rank 4") };
        let prep = |x: &Tensor, detach: bool| {
            let mut y = x.to_dtype(DType::F32).unwrap();
            if detach {
                y = y.detach();
            }
            let y = y.contiguous().unwrap().reshape([bl, c, h * w]).unwrap();
            if temp == 1.0 { y } else { y.div_scalar(temp).unwrap() }
        };
        let log_ps = prep(&s[l], false).log_softmax(2).unwrap();
        let (pt, log_pt) = with_no_grad(|| {
            let lpt = prep(&t[l], true).log_softmax(2).unwrap();
            (lpt.exp().unwrap(), lpt)
        });
        let kl = pt
            .mul(&log_pt.sub(&log_ps).unwrap())
            .unwrap()
            .sum(2, false)
            .unwrap()
            .sum_all()
            .unwrap()
            .mul_scalar(t2 / (bl * c) as f32)
            .unwrap();
        sum = Some(match sum {
            Some(prev) => prev.add(&kl).unwrap(),
            None => kl,
        });
    }
    sum.unwrap().mul_scalar(gain * b as f32 / 3.0).unwrap()
}

fn ref_vfm_cosine_loss(pred: &Tensor, target: &Tensor, mask: &Tensor, gain: f32) -> Tensor {
    let (dev, b) = (pred.device(), pred.dims()[0]);
    let (t_norm, mp, mc, zero) = with_no_grad(|| {
        let zero = zeros_on([], DType::F32, dev);
        let m = mask.to_dtype(DType::F32).unwrap().detach().contiguous().unwrap();
        let mp = m.gt_scalar(0.0).unwrap();
        let mc = mp.where_cond(&m, &zero).unwrap();
        let tc = mp
            .where_cond(&target.to_dtype(DType::F32).unwrap().detach().contiguous().unwrap(), &zero)
            .unwrap();
        let ti = tc.square().unwrap().sum(1, true).unwrap().add_scalar(1e-12).unwrap().rsqrt().unwrap();
        (tc.mul(&ti).unwrap(), mp, mc, zero)
    });
    let pc = mp.where_cond(&pred.to_dtype(DType::F32).unwrap().contiguous().unwrap(), &zero).unwrap();
    let pi = pc.square().unwrap().sum(1, true).unwrap().add_scalar(1e-12).unwrap().rsqrt().unwrap();
    let cos = pc.mul(&pi).unwrap().mul(&t_norm).unwrap().sum(1, true).unwrap();
    let denom = with_no_grad(|| mc.sum_all().unwrap().maximum_scalar(1.0).unwrap());
    cos.rsub_scalar(1.0)
        .unwrap()
        .mul(&mc)
        .unwrap()
        .sum_all()
        .unwrap()
        .div(&denom)
        .unwrap()
        .mul_scalar(gain * b as f32)
        .unwrap()
}

fn rand_pyr(seed: u64, dims: [[usize; 4]; 3]) -> [Tensor; 3] {
    let mut rng = Rng::seed(seed);
    dims.map(|shape| Tensor::randn(shape, 0.0, 1.5, &mut rng))
}
fn mod_mask(b: usize, h: usize, w: usize, m: usize) -> Tensor {
    Tensor::from_vec((0..b * h * w).map(|i| if i % m == 0 { 0.0 } else { 1.0 }).collect(), [b, 1, h, w])
        .unwrap()
}

fn bwd_opt(l: &Tensor, up: Option<f32>, dev: Option<Device>) -> folo_core::Grads {
    match up {
        Some(v) => {
            let s = Tensor::scalar(v);
            l.backward_with(&dev.map_or(s.clone(), |d| s.to_device(d).unwrap())).unwrap()
        }
        None => l.backward().unwrap(),
    }
}

fn check_cwd(
    dev: Device,
    (s_cpu, t_cpu): (&[Tensor; 3], &[Tensor; 3]),
    (sdt, tdt): (DType, DType),
    (temp, gain, up): (f32, f32, Option<f32>),
    (ltol, gtol): (f32, f32),
    lbl: &str,
) {
    let (cs, ct) =
        (s_cpu.each_ref().map(|t| rounded_leaf(t, sdt)), t_cpu.each_ref().map(|t| rounded(t, tdt)));
    let l_ref = ref_cwd_loss(&cs, &ct, temp, gain);
    let g_ref = bwd_opt(&l_ref, up, None);
    let (gs, gt) =
        (s_cpu.each_ref().map(|t| leaf(t, dev, sdt)), t_cpu.each_ref().map(|t| to_dev(t, dev, tdt)));
    let l_gpu = cwd_loss(&gs, &gt, temp, gain).unwrap();
    assert_eq!(l_gpu.dtype(), DType::F32);
    close(&l_gpu, &l_ref, ltol, &format!("{lbl} loss"));
    let g_gpu = bwd_opt(&l_gpu, up, Some(dev));
    for l in 0..3 {
        let gg = g_gpu.get(&gs[l]).unwrap();
        assert_eq!(gg.dtype(), sdt);
        close(gg, g_ref.get(&cs[l]).unwrap(), gtol, &format!("{lbl} L{l}"));
    }
}

fn check_vfm(
    dev: Device,
    (p_cpu, t_cpu, m_cpu): (&Tensor, &Tensor, &Tensor),
    (pdt, tdt, mdt): (DType, DType, DType),
    (gain, up): (f32, Option<f32>),
    (ltol, gtol): (f32, f32),
    lbl: &str,
) {
    let pc = rounded_leaf(p_cpu, pdt);
    let l_ref = ref_vfm_cosine_loss(&pc, &rounded(t_cpu, tdt), &rounded(m_cpu, mdt), gain);
    let g_ref = bwd_opt(&l_ref, up, None);
    let (pg, tg, mg) = (leaf(p_cpu, dev, pdt), to_dev(t_cpu, dev, tdt), to_dev(m_cpu, dev, mdt));
    let l_gpu = vfm_cosine_loss(&pg, &tg, &mg, gain).unwrap();
    assert_eq!(l_gpu.dtype(), DType::F32);
    close(&l_gpu, &l_ref, ltol, &format!("{lbl} loss"));
    let g_gpu = bwd_opt(&l_gpu, up, Some(dev));
    let gg = g_gpu.get(&pg).unwrap();
    assert_eq!(gg.dtype(), pdt);
    close(gg, g_ref.get(&pc).unwrap(), gtol, &format!("{lbl} grad"));
}

#[test]
fn distill_feat_cwd_parity_f32_f16_mixed_tiers_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(4) else { return };

    let shapes_list = [
        [[2, 4, 1, 1], [2, 6, 3, 5], [2, 8, 4, 4]],
        [[1, 3, 80, 80], [1, 4, 40, 40], [1, 5, 20, 20]],
        [[2, 2, 50, 50], [2, 3, 25, 25], [2, 4, 7, 13]],
    ];
    for (si, &dims) in shapes_list.iter().enumerate() {
        assert!(supports_cwd(dev, &dims));
        let (s_cpu, t_cpu) = (rand_pyr(100 + si as u64, dims), rand_pyr(200 + si as u64, dims));
        for &temp in &[1.0f32, 2.0, 4.0] {
            check_cwd(
                dev,
                (&s_cpu, &t_cpu),
                (DType::F32, DType::F32),
                (temp, 0.75, Some(1.3)),
                (1e-4, 1e-4),
                &format!("cwd F32 s{si} T={temp}"),
            );
        }
    }
    let dims = [[2, 4, 12, 16], [2, 6, 7, 9], [2, 8, 4, 4]];
    let (s_cpu, t_cpu) = (rand_pyr(301, dims), rand_pyr(302, dims));
    if ctx.caps().shader_f16 {
        for &dts in &[(DType::F16, DType::F16), (DType::F16, DType::F32), (DType::F32, DType::F16)] {
            check_cwd(
                dev,
                (&s_cpu, &t_cpu),
                dts,
                (4.0, 1.25, None),
                (5e-4, 3e-3),
                &format!("cwd {}/{}", dts.0, dts.1),
            );
        }
    }
    let (s0_t, t0_t) = (
        to_dev(&s_cpu[0], dev, DType::F32).transpose(2, 3).unwrap(),
        to_dev(&t_cpu[0], dev, DType::F32).transpose(2, 3).unwrap().requires_grad_(),
    );
    let (s1_leaf, t1_req) =
        (leaf(&s_cpu[1], dev, DType::F32), to_dev(&t_cpu[1], dev, DType::F32).requires_grad_());
    let (s2, t2) = (to_dev(&s_cpu[2], dev, DType::F32), to_dev(&t_cpu[2], dev, DType::F32));
    let g = cwd_loss(
        &[s0_t.clone(), s1_leaf.clone(), s2.clone()],
        &[t0_t.clone(), t1_req.clone(), t2.clone()],
        2.0,
        1.0,
    )
    .unwrap()
    .backward()
    .unwrap();
    assert!(g.get(&s1_leaf).is_some() && g.get(&t0_t).is_none() && g.get(&t1_req).is_none());
    let l_ng = cwd_loss(&[s0_t, s1_leaf.detach(), s2], &[t0_t, t1_req, t2], 2.0, 1.0).unwrap();
    assert!(!l_ng.requires_grad(), "expected no grad, fn={:?}", l_ng.grad_fn_name());
    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        assert!(!ctx_nf.caps().shader_f16);
        check_cwd(
            dev_nf,
            (&s_cpu, &t_cpu),
            (DType::F16, DType::F16),
            (4.0, 1.0, None),
            (5e-4, 3e-3),
            "cwd !f16",
        );
    }
    assert_registered(&ctx, "distill_feat cwd");
}

#[test]
fn distill_feat_vfm_parity_f32_f16_mixed_channels_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let mut rng = Rng::seed(4040);
    for &(b, c, h, w) in &[(2usize, 7, 3, 5), (2, 32, 8, 8), (1, 256, 10, 12), (2, 384, 5, 7)] {
        assert!(supports_vfm(dev, [b, c, h, w]));
        let (pc, tc, mc) = (
            Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng),
            Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng),
            mod_mask(b, h, w, 5),
        );
        check_vfm(
            dev,
            (&pc, &tc, &mc),
            (DType::F32, DType::F32, DType::F32),
            (0.85, Some(2.25)),
            (1e-4, 1e-4),
            &format!("vfm F32 {b}x{c}x{h}x{w}"),
        );
    }
    for &(b, c, h, w) in &[(2usize, 32, 4, 8), (2, 35, 5, 5)] {
        let (pc, tc, mc) = (
            Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng),
            Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng),
            mod_mask(b, h, w, 4),
        );
        if ctx.caps().shader_f16 {
            for &dts in &[
                (DType::F16, DType::F16, DType::F16),
                (DType::F16, DType::F32, DType::F32),
                (DType::F32, DType::F16, DType::F16),
            ] {
                check_vfm(dev, (&pc, &tc, &mc), dts, (1.0, None), (5e-4, 3e-3), &format!("vfm {h}x{w}"));
            }
        }
    }
    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        assert!(!ctx_nf.caps().shader_f16);
        let (pc, tc) = (
            Tensor::randn([2, 32, 4, 4], 0.0, 1.2, &mut rng),
            Tensor::randn([2, 32, 4, 4], 0.0, 1.2, &mut rng),
        );
        check_vfm(
            dev_nf,
            (&pc, &tc, &Tensor::ones([2, 1, 4, 4])),
            (DType::F16, DType::F16, DType::F16),
            (1.0, None),
            (5e-4, 3e-3),
            "vfm !f16",
        );
    }
    assert_registered(&ctx, "distill_feat vfm");
}

#[test]
fn distill_feat_finite_diff_grad_checks_on_gpu() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, _ctx)) = private_dev_with_buffers(6) else { return };
    let dims = [[2, 2, 2, 2], [2, 2, 3, 3], [2, 2, 1, 1]];
    let s_dev: Vec<_> = rand_pyr(501, dims).iter().map(|x| to_dev(x, dev, DType::F32)).collect();
    let t_dev = rand_pyr(502, dims).each_ref().map(|t| to_dev(t, dev, DType::F32));
    for &temp in &[1.0f32, 4.0] {
        let f = |xs: &[Tensor]| {
            cwd_loss(&[xs[0].clone(), xs[1].clone(), xs[2].clone()], &t_dev, temp, 0.75).unwrap()
        };
        gpu_finite_diff_check(&s_dev, f, 2e-3, &format!("cwd fd T={temp}"));
    }
    let mut rng = Rng::seed(503);
    for &(b, c, h, w) in &[(2usize, 5, 2, 2), (1, 7, 3, 3)] {
        let (p, t) = (
            dev_randn([b, c, h, w], 1.2, dev, DType::F32, &mut rng),
            dev_randn([b, c, h, w], 1.2, dev, DType::F32, &mut rng),
        );
        let m = to_dev(&mod_mask(b, h, w, 3), dev, DType::F32);
        gpu_finite_diff_check(
            std::slice::from_ref(&p),
            |xs| vfm_cosine_loss(&xs[0], &t, &m, 0.9).unwrap(),
            2e-3,
            &format!("vfm fd {b}x{c}x{h}x{w}"),
        );
    }
}

#[test]
fn distill_feat_edge_cases_nan_grad_scaler_and_inplace() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let mut rng = Rng::seed(606);

    // 1. CWD gain == 0 with NaN/Inf in F32 & F16.
    let dims = [[1, 3, 4, 4], [1, 4, 3, 3], [1, 2, 2, 2]];
    let (s_base, t_base) = (rand_pyr(607, dims), rand_pyr(608, dims));
    for &dt in float_dtypes(ctx.caps().shader_f16) {
        let mut bad = f32s(&s_base[0]);
        (bad[0], bad[1]) = (f32::NAN, f32::INFINITY);
        let gs = [leaf_vec(bad, dims[0], dev, dt), leaf(&s_base[1], dev, dt), leaf(&s_base[2], dev, dt)];
        let gt = t_base.each_ref().map(|t| to_dev(t, dev, dt));
        let z = cwd_loss(&gs, &gt, 4.0, 0.0).unwrap();
        assert_eq!(f32s(&z), vec![0.0]);
        let g = z.backward().unwrap();
        for gs_l in &gs {
            let gl = g.get(gs_l).unwrap();
            assert_eq!(gl.dtype(), dt);
            assert_all_zero(gl, "cwd gain=0");
        }
    }

    // 2. CWD -Inf in teacher, active NaN in student, upstream NaN/Inf.
    {
        let mut tv = f32s(&t_base[0]);
        tv[0] = f32::NEG_INFINITY;
        let gs = s_base.each_ref().map(|t| leaf(t, dev, DType::F32));
        let gt = [
            gpu_vec(tv, dims[0], dev, DType::F32),
            to_dev(&t_base[1], dev, DType::F32),
            to_dev(&t_base[2], dev, DType::F32),
        ];
        let l = cwd_loss(&gs, &gt, 4.0, 1.0).unwrap();
        assert!(f32s(&l)[0].is_finite());
        assert_all_finite(l.backward().unwrap().get(&gs[0]).unwrap(), "cwd teacher -Inf grad");

        let mut sv_nan = f32s(&s_base[0]);
        sv_nan[0] = f32::NAN;
        let gs_nan = [
            leaf_vec(sv_nan, dims[0], dev, DType::F32),
            gs[1].detach().requires_grad_(),
            gs[2].detach().requires_grad_(),
        ];
        let l_nan = cwd_loss(&gs_nan, &gt, 4.0, 1.0).unwrap();
        assert!(f32s(&l_nan)[0].is_nan());
        assert!(f32s(l_nan.backward().unwrap().get(&gs_nan[0]).unwrap())[..16].iter().all(|v| v.is_nan()));
        for bad_up in [f32::NAN, f32::INFINITY] {
            let g_up = l.backward_with(&Tensor::scalar(bad_up).to_device(dev).unwrap()).unwrap();
            assert!(f32s(g_up.get(&gs[0]).unwrap()).iter().any(|v| !v.is_finite()));
        }
    }

    // 3. VFM masked-out NaN/Inf, all-zero mask, pred==0, target==0, active NaN.
    for &(b, c, h, w) in &[(2usize, 16, 4, 4), (1, 11, 3, 3)] {
        let (p_clean, t_clean, hw) = (
            Tensor::randn([b, c, h, w], 0.0, 1.0, &mut rng),
            Tensor::randn([b, c, h, w], 0.0, 1.0, &mut rng),
            h * w,
        );
        let mut mv: Vec<f32> = (0..b * hw).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
        let m_clean = Tensor::from_vec(mv.clone(), [b, 1, h, w]).unwrap();

        let (mut pv_bad, mut tv_bad) = (f32s(&p_clean), f32s(&t_clean));
        for (bi, pos) in (0..b).flat_map(|bi| (0..hw).map(move |pos| (bi, pos))) {
            let mi = bi * hw + pos;
            if mv[mi] == 0.0 {
                if pos == 0 {
                    mv[mi] = f32::NAN;
                }
                for ch in 0..c {
                    let idx = (bi * c + ch) * hw + pos;
                    pv_bad[idx] = if (ch + pos) % 2 == 0 { f32::NAN } else { f32::INFINITY };
                    tv_bad[idx] = if ch % 2 == 0 { f32::NEG_INFINITY } else { f32::NAN };
                }
            }
        }
        let (tc_g, mc_g, pc_g) = (
            to_dev(&t_clean, dev, DType::F32),
            to_dev(&m_clean, dev, DType::F32),
            leaf(&p_clean, dev, DType::F32),
        );
        let l_c = vfm_cosine_loss(&pc_g, &tc_g, &mc_g, 0.75).unwrap();
        let g_c = l_c.backward().unwrap();

        let (pb_g, tb_g, mb_g) = (
            leaf_vec(pv_bad, [b, c, h, w], dev, DType::F32),
            gpu_vec(tv_bad, [b, c, h, w], dev, DType::F32),
            gpu_vec(mv, [b, 1, h, w], dev, DType::F32),
        );
        let l_b = vfm_cosine_loss(&pb_g, &tb_g, &mb_g, 0.75).unwrap();
        close(&l_b, &l_c, 1e-6, &format!("vfm masked-NaN {h}x{w} loss"));
        check_grad(
            &l_b.backward().unwrap(),
            &g_c,
            &pb_g,
            &pc_g,
            1e-6,
            1e-6,
            &format!("vfm masked-NaN {h}x{w} grad"),
        );

        let zmask = zeros_on([b, 1, h, w], DType::F32, dev);
        let l_z = vfm_cosine_loss(&pb_g.detach().requires_grad_(), &tb_g, &zmask, 1.0).unwrap();
        assert_eq!(f32s(&l_z), vec![0.0]);
        let _ = l_z.backward().unwrap();
        let pb_z = full_on([b, c, h, w], f32::NAN, DType::F32, dev).requires_grad_();
        let l_z2 = vfm_cosine_loss(&pb_z, &tb_g, &zmask, 1.0).unwrap();
        assert_eq!(f32s(&l_z2), vec![0.0]);
        assert_all_zero(l_z2.backward().unwrap().get(&pb_z).unwrap(), "vfm zero-mask grad");

        let p_zero_c = Tensor::zeros([b, c, h, w]).requires_grad_();
        let l_pz_ref = ref_vfm_cosine_loss(&p_zero_c, &t_clean, &m_clean, 1.0);
        let g_pz_ref = l_pz_ref.backward().unwrap();
        let p_zero_g = zeros_on([b, c, h, w], DType::F32, dev).requires_grad_();
        let l_pz = vfm_cosine_loss(&p_zero_g, &tc_g, &mc_g, 1.0).unwrap();
        close(&l_pz, &l_pz_ref, 1e-4, "vfm pred==0 loss");
        assert_close(
            l_pz.backward().unwrap().get(&p_zero_g).unwrap(),
            g_pz_ref.get(&p_zero_c).unwrap(),
            1e-1,
            1e-4,
            "vfm pred==0 grad",
        );

        let p_tz_g = leaf(&p_clean, dev, DType::F32);
        let l_tz = vfm_cosine_loss(&p_tz_g, &zeros_on([b, c, h, w], DType::F32, dev), &mc_g, 1.0).unwrap();
        assert!(f32s(&l_tz)[0].is_finite());
        assert_all_zero(l_tz.backward().unwrap().get(&p_tz_g).unwrap(), "vfm target==0 grad");

        let mut pv_act_nan = f32s(&p_clean);
        pv_act_nan[1] = f32::NAN;
        let pa_g = leaf_vec(pv_act_nan, [b, c, h, w], dev, DType::F32);
        let l_an = vfm_cosine_loss(&pa_g, &tc_g, &mc_g, 1.0).unwrap();
        assert!(f32s(&l_an)[0].is_nan());
        let g_an = f32s(l_an.backward().unwrap().get(&pa_g).unwrap());
        assert!(g_an[1].is_nan() && g_an[0] == 0.0);
    }

    // 4. GradScaler high loss scale (16384.0) in F16 + ModifiedInPlace detection.
    if ctx.caps().shader_f16 {
        let dims_sc = [[2, 32, 16, 16], [2, 64, 8, 8], [2, 64, 4, 4]];
        let gs = rand_pyr(701, dims_sc).each_ref().map(|t| leaf(t, dev, DType::F16));
        let gt = rand_pyr(702, dims_sc).each_ref().map(|t| to_dev(t, dev, DType::F16));
        let up16k = Tensor::scalar(16_384.0f32).to_device(dev).unwrap();
        let g = cwd_loss(&gs, &gt, 4.0, 1.0).unwrap().backward_with(&up16k).unwrap();
        for gs_l in &gs {
            let v = f32s(g.get(gs_l).unwrap());
            assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| x.abs() > 1.0));
        }

        let (vp, vt) = (
            dev_randn([2, 64, 8, 8], 1.0, dev, DType::F16, &mut rng).requires_grad_(),
            dev_randn([2, 64, 8, 8], 1.0, dev, DType::F16, &mut rng),
        );
        let vg = vfm_cosine_loss(&vp, &vt, &full_on([2, 1, 8, 8], 1.0, DType::F16, dev), 1.0)
            .unwrap()
            .backward_with(&up16k)
            .unwrap();
        let vv = f32s(vg.get(&vp).unwrap());
        assert!(vv.iter().all(|x| x.is_finite()) && vv.iter().any(|x| x.abs() > 1.0));
    }

    let (gs, gt) = (
        s_base.each_ref().map(|t| leaf(t, dev, DType::F32)),
        t_base.each_ref().map(|t| to_dev(t, dev, DType::F32)),
    );
    assert_modified_in_place(&gt[0], &cwd_loss(&gs, &gt, 4.0, 1.0).unwrap());
    let (vp, vt) = (
        dev_randn([1, 8, 4, 4], 1.0, dev, DType::F32, &mut rng).requires_grad_(),
        dev_randn([1, 8, 4, 4], 1.0, dev, DType::F32, &mut rng),
    );
    assert_modified_in_place(
        &vt,
        &vfm_cosine_loss(&vp, &vt, &full_on([1, 1, 4, 4], 1.0, DType::F32, dev), 1.0).unwrap(),
    );
}

#[test]
fn distill_feat_forward_plans_dispatch_collapse_and_vram_savings() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };

    let dims = [[2, 16, 16, 16], [2, 32, 8, 8], [2, 32, 4, 4]];
    let (gs, gt) = (
        rand_pyr(801, dims).each_ref().map(|t| to_dev(t, dev, dt)),
        rand_pyr(802, dims).each_ref().map(|t| to_dev(t, dev, dt)),
    );
    let direct_cwd = assert_ops(&ctx, &["cwd_fwd", "cwd_fwd", "cwd_fwd", "cwd_combine"], "cwd", || {
        with_no_grad(|| cwd_loss(&gs, &gt, 4.0, 1.0).unwrap())
    });
    check_replay(&ctx, 4, &[&direct_cwd], |plans| {
        plans.run_many(&[11], &gs.each_ref(), &|f| gt.iter().for_each(f), |x| {
            Ok(vec![cwd_loss(&std::array::from_fn(|i| x[i].clone()), &gt, 4.0, 1.0)?])
        })
    });

    let mut rng = Rng::seed(803);
    let (vp, vt, vm) = (
        dev_randn([2, 64, 12, 12], 1.0, dev, dt, &mut rng),
        dev_randn([2, 64, 12, 12], 1.0, dev, dt, &mut rng),
        full_on([2, 1, 12, 12], 1.0, dt, dev),
    );
    let direct_vfm = assert_ops(&ctx, &["vfm_fwd", "vfm_combine"], "vfm", || {
        with_no_grad(|| vfm_cosine_loss(&vp, &vt, &vm, 1.0).unwrap())
    });
    check_replay(&ctx, 2, &[&direct_vfm], |plans| {
        plans.run(&[22], &vp, &|f| [&vt, &vm].into_iter().for_each(f), |x| {
            Ok(vec![vfm_cosine_loss(x, &vt, &vm, 1.0)?])
        })
    });

    let v_dims = [[8, 128, 40, 40], [8, 256, 20, 20], [8, 256, 10, 10]];
    let (gs, gt) = (
        rand_pyr(804, v_dims).each_ref().map(|t| leaf(t, dev, dt)),
        rand_pyr(805, v_dims).each_ref().map(|t| to_dev(t, dev, dt)),
    );
    let (r_d, f_d) = (
        measure_vram_delta(&ctx, || ref_cwd_loss(&gs, &gt, 4.0, 1.0)),
        measure_vram_delta(&ctx, || cwd_loss(&gs, &gt, 4.0, 1.0).unwrap()),
    );
    assert!(r_d > 20 * 1024 * 1024 && f_d < 1024 * 1024, "CWD VRAM: ref={r_d}B vs fused={f_d}B");

    let (vp, vt, vm) = (
        dev_randn([8, 256, 20, 20], 1.0, dev, dt, &mut rng).requires_grad_(),
        dev_randn([8, 256, 20, 20], 1.0, dev, dt, &mut rng),
        full_on([8, 1, 20, 20], 1.0, dt, dev),
    );
    let (r_d, f_d) = (
        measure_vram_delta(&ctx, || ref_vfm_cosine_loss(&vp, &vt, &vm, 1.0)),
        measure_vram_delta(&ctx, || vfm_cosine_loss(&vp, &vt, &vm, 1.0).unwrap()),
    );
    assert!(r_d > 6 * 1024 * 1024 && f_d < 1024 * 1024, "VFM VRAM: ref={r_d}B vs fused={f_d}B");
    assert_registered(&ctx, "distill_feat plans+vram");
}
