//! GPU integration tests for fused `cwd_loss` and `vfm_cosine_loss`:
//! - CPU/GPU forward & backward parity across F32, F16, mixed dtypes, and `!shader_f16` fallback
//! - Odd/non-square shapes covering all CWD cache tiers (`CACHE_N ∈ {1, 2, 4, 0}`), `C_vfm ∈ {7, 32, 256, 384}`
//! - Finite-difference gradient checks on GPU
//! - Edge cases: `gain == 0`, all-zero mask, masked-out NaN/Inf, active NaN/Inf, `pred==0`/`target==0`,
//!   `-Inf` CWD guard (`0 * (-Inf)` -> `0`), `GradScaler(16384/65536)`, `ModifiedInPlace`
//! - `ForwardPlans` bit-exact replay, dispatch collapse, `vram_stats()` tape VRAM reduction, and precompile registry.

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, no_grad, with_no_grad};
use folo_gpu::ForwardPlans;
use folo_gpu::distill::{cwd_loss, supports_cwd, supports_vfm, vfm_cosine_loss};

use super::{
    TEST_LOCK, assert_close, assert_registered, f32_bits, f32s, gpu_finite_diff_check, leaf, private_dev,
    private_no_f16_dev, quant_f16, to_dev, trace_ops,
};

fn ref_cwd_loss(s: &[Tensor; 3], t: &[Tensor; 3], temp: f32, gain: f32) -> Tensor {
    let b = s[0].dims()[0];
    let t2 = temp * temp;
    let mut sum: Option<Tensor> = None;
    for l in 0..3 {
        let [bl, c, h, w] = *s[l].dims() else { panic!("rank 4") };
        let sf = s[l].to_dtype(DType::F32).unwrap().contiguous().unwrap().reshape([bl, c, h * w]).unwrap();
        let sf = if temp == 1.0 { sf } else { sf.div_scalar(temp).unwrap() };
        let log_ps = sf.log_softmax(2).unwrap();
        let (pt, log_pt) = with_no_grad(|| {
            let tf = t[l]
                .to_dtype(DType::F32)
                .unwrap()
                .detach()
                .contiguous()
                .unwrap()
                .reshape([bl, c, h * w])
                .unwrap();
            let tf = if temp == 1.0 { tf } else { tf.div_scalar(temp).unwrap() };
            let lpt = tf.log_softmax(2).unwrap();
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
    let dev = pred.device();
    let b = pred.dims()[0];
    let (target_norm, mask_pos, mask_clean, zero) = with_no_grad(|| {
        let zero = Tensor::zeros_with([], DType::F32, dev).unwrap();
        let m = mask.to_dtype(DType::F32).unwrap().detach().contiguous().unwrap();
        let mp = m.gt_scalar(0.0).unwrap();
        let mc = mp.where_cond(&m, &zero).unwrap();
        let t = target.to_dtype(DType::F32).unwrap().detach().contiguous().unwrap();
        let tc = mp.where_cond(&t, &zero).unwrap();
        let ti = tc.square().unwrap().sum(1, true).unwrap().add_scalar(1e-12).unwrap().rsqrt().unwrap();
        (tc.mul(&ti).unwrap(), mp, mc, zero)
    });
    let pc = pred.to_dtype(DType::F32).unwrap().contiguous().unwrap();
    let p_clean = mask_pos.where_cond(&pc, &zero).unwrap();
    let pi = p_clean.square().unwrap().sum(1, true).unwrap().add_scalar(1e-12).unwrap().rsqrt().unwrap();
    let cos = p_clean.mul(&pi).unwrap().mul(&target_norm).unwrap().sum(1, true).unwrap();
    let cell = cos.rsub_scalar(1.0).unwrap().mul(&mask_clean).unwrap();
    let denom = with_no_grad(|| mask_clean.sum_all().unwrap().maximum_scalar(1.0).unwrap());
    cell.sum_all().unwrap().div(&denom).unwrap().mul_scalar(gain * b as f32).unwrap()
}

fn rand_pyr(seed: u64, dims: [[usize; 4]; 3]) -> [Tensor; 3] {
    let mut rng = Rng::seed(seed);
    [
        Tensor::randn(dims[0], 0.0, 1.5, &mut rng),
        Tensor::randn(dims[1], 0.0, 1.5, &mut rng),
        Tensor::randn(dims[2], 0.0, 1.5, &mut rng),
    ]
}

#[test]
fn distill_feat_cwd_parity_f32_f16_mixed_tiers_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 4 {
        return;
    }

    // 1. All cache tiers + odd/non-square shapes + multiple temperatures in F32.
    let shapes_list = [
        // CACHE_N=1 (1x1, 3x5 odd, 4x4)
        [[2, 4, 1, 1], [2, 6, 3, 5], [2, 8, 4, 4]],
        // CACHE_N=0 (80x80=6400, 1600 vec4s), CACHE_N=2 (40x40=1600, 400 vec4s), CACHE_N=1 (20x20=400, 100 vec4s)
        [[1, 3, 80, 80], [1, 4, 40, 40], [1, 5, 20, 20]],
        // CACHE_N=4 (50x50=2500, 625 vec4s & 25x25=625 scalar) + non-square odd 7x13
        [[2, 2, 50, 50], [2, 3, 25, 25], [2, 4, 7, 13]],
    ];
    for (si, &dims) in shapes_list.iter().enumerate() {
        assert!(supports_cwd(dev, &dims));
        let s_cpu = rand_pyr(100 + si as u64, dims);
        let t_cpu = rand_pyr(200 + si as u64, dims);
        for &temp in &[1.0f32, 2.0, 4.0] {
            let cs = [
                s_cpu[0].detach().requires_grad_(),
                s_cpu[1].detach().requires_grad_(),
                s_cpu[2].detach().requires_grad_(),
            ];
            let l_cpu = ref_cwd_loss(&cs, &t_cpu, temp, 0.75);
            let g_cpu = l_cpu.backward_with(&Tensor::scalar(1.3f32)).unwrap();

            let gs = [
                leaf(&s_cpu[0], dev, DType::F32),
                leaf(&s_cpu[1], dev, DType::F32),
                leaf(&s_cpu[2], dev, DType::F32),
            ];
            let gt = [
                to_dev(&t_cpu[0], dev, DType::F32),
                to_dev(&t_cpu[1], dev, DType::F32),
                to_dev(&t_cpu[2], dev, DType::F32),
            ];
            let l_gpu = cwd_loss(&gs, &gt, temp, 0.75).unwrap();
            assert_close(&l_gpu, &l_cpu, 1e-4, 1e-4, &format!("cwd F32 s{si} T={temp} loss"));
            let g_gpu = l_gpu.backward_with(&Tensor::scalar(1.3f32).to_device(dev).unwrap()).unwrap();
            for l in 0..3 {
                assert_close(
                    g_gpu.get(&gs[l]).unwrap(),
                    g_cpu.get(&cs[l]).unwrap(),
                    1e-4,
                    1e-4,
                    &format!("cwd F32 s{si} T={temp} L{l}"),
                );
            }
        }
    }

    // 2. F16 and mixed F16/F32 student/teacher + non-contiguous view + partial requires_grad.
    let dims = [[2, 4, 12, 16], [2, 6, 7, 9], [2, 8, 4, 4]];
    let s_cpu = rand_pyr(301, dims);
    let t_cpu = rand_pyr(302, dims);
    if ctx.caps().shader_f16 {
        for &(sdt, tdt) in &[(DType::F16, DType::F16), (DType::F16, DType::F32), (DType::F32, DType::F16)] {
            let q = |x: &Tensor, dt| if dt == DType::F16 { quant_f16(x) } else { x.detach() };
            let cs = [
                q(&s_cpu[0], sdt).requires_grad_(),
                q(&s_cpu[1], sdt).requires_grad_(),
                q(&s_cpu[2], sdt).requires_grad_(),
            ];
            let ct = [q(&t_cpu[0], tdt), q(&t_cpu[1], tdt), q(&t_cpu[2], tdt)];
            let l_ref = ref_cwd_loss(&cs, &ct, 4.0, 1.25);
            let g_ref = l_ref.backward().unwrap();

            let gs = [leaf(&s_cpu[0], dev, sdt), leaf(&s_cpu[1], dev, sdt), leaf(&s_cpu[2], dev, sdt)];
            let gt = [to_dev(&t_cpu[0], dev, tdt), to_dev(&t_cpu[1], dev, tdt), to_dev(&t_cpu[2], dev, tdt)];
            let l_gpu = cwd_loss(&gs, &gt, 4.0, 1.25).unwrap();
            assert_eq!(l_gpu.dtype(), DType::F32);
            assert_close(&l_gpu, &l_ref, 5e-4, 5e-4, &format!("cwd {sdt}/{tdt} loss"));
            let g_gpu = l_gpu.backward().unwrap();
            for l in 0..3 {
                let gg = g_gpu.get(&gs[l]).unwrap();
                assert_eq!(gg.dtype(), sdt);
                assert_close(gg, g_ref.get(&cs[l]).unwrap(), 3e-3, 3e-3, &format!("cwd {sdt}/{tdt} L{l}"));
            }
        }
    }

    // Non-contiguous transposed view + partial requires_grad (only level 1 requires grad; teachers require grad but receive None).
    {
        let s0_t = to_dev(&s_cpu[0], dev, DType::F32).transpose(2, 3).unwrap();
        let t0_t = to_dev(&t_cpu[0], dev, DType::F32).transpose(2, 3).unwrap().requires_grad_();
        let s1_leaf = leaf(&s_cpu[1], dev, DType::F32);
        let t1_req = to_dev(&t_cpu[1], dev, DType::F32).requires_grad_();
        let s2 = to_dev(&s_cpu[2], dev, DType::F32);
        let t2 = to_dev(&t_cpu[2], dev, DType::F32);
        let l = cwd_loss(
            &[s0_t.clone(), s1_leaf.clone(), s2.clone()],
            &[t0_t.clone(), t1_req.clone(), t2.clone()],
            2.0,
            1.0,
        )
        .unwrap();
        let g = l.backward().unwrap();
        assert!(g.get(&s1_leaf).is_some() && g.get(&t0_t).is_none() && g.get(&t1_req).is_none());
        // If NO student requires grad (even when teacher does), output must NOT require grad.
        let l_nograd =
            cwd_loss(&[s0_t.clone(), s1_leaf.detach(), s2.clone()], &[t0_t, t1_req, t2], 2.0, 1.0).unwrap();
        assert!(
            !l_nograd.requires_grad(),
            "l_nograd req={} fn={:?} s0={} s1d={} s2={}",
            l_nograd.requires_grad(),
            l_nograd.grad_fn_name(),
            s0_t.requires_grad(),
            s1_leaf.detach().requires_grad(),
            s2.requires_grad()
        );
    }

    // 3. `!shader_f16` fallback on F16 inputs.
    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        assert!(!ctx_nf.caps().shader_f16);
        let cs = [
            quant_f16(&s_cpu[0]).requires_grad_(),
            quant_f16(&s_cpu[1]).requires_grad_(),
            quant_f16(&s_cpu[2]).requires_grad_(),
        ];
        let ct = [quant_f16(&t_cpu[0]), quant_f16(&t_cpu[1]), quant_f16(&t_cpu[2])];
        let l_ref = ref_cwd_loss(&cs, &ct, 4.0, 1.0);
        let g_ref = l_ref.backward().unwrap();
        let gs = [
            leaf(&s_cpu[0], dev_nf, DType::F16),
            leaf(&s_cpu[1], dev_nf, DType::F16),
            leaf(&s_cpu[2], dev_nf, DType::F16),
        ];
        let gt = [
            to_dev(&t_cpu[0], dev_nf, DType::F16),
            to_dev(&t_cpu[1], dev_nf, DType::F16),
            to_dev(&t_cpu[2], dev_nf, DType::F16),
        ];
        let l_nf = cwd_loss(&gs, &gt, 4.0, 1.0).unwrap();
        assert_close(&l_nf, &l_ref, 5e-4, 5e-4, "cwd !f16 loss");
        let g_nf = l_nf.backward().unwrap();
        for l in 0..3 {
            let gg = g_nf.get(&gs[l]).unwrap();
            assert_eq!(gg.dtype(), DType::F16);
            assert_close(gg, g_ref.get(&cs[l]).unwrap(), 3e-3, 3e-3, &format!("cwd !f16 L{l}"));
        }
    }
    assert_registered(&ctx, "distill_feat cwd");
}

#[test]
fn distill_feat_vfm_parity_f32_f16_mixed_channels_and_nof16() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }

    // 1. F32 parity across C_vfm ∈ {7, 32, 256, 384}, odd & even H/W, partial & full masks.
    let mut rng = Rng::seed(4040);
    for &(b, c, h, w) in &[(2usize, 7, 3, 5), (2, 32, 8, 8), (1, 256, 10, 12), (2, 384, 5, 7)] {
        assert!(supports_vfm(dev, [b, c, h, w]));
        let p_cpu = Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng);
        let t_cpu = Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng);
        let mv: Vec<f32> = (0..b * h * w).map(|i| if i % 5 == 0 { 0.0 } else { 1.0 }).collect();
        let m_cpu = Tensor::from_vec(mv, [b, 1, h, w]).unwrap();

        let pc = p_cpu.detach().requires_grad_();
        let l_cpu = ref_vfm_cosine_loss(&pc, &t_cpu, &m_cpu, 0.85);
        let g_cpu = l_cpu.backward_with(&Tensor::scalar(2.25f32)).unwrap();

        let pg = leaf(&p_cpu, dev, DType::F32);
        let tg = to_dev(&t_cpu, dev, DType::F32);
        let mg = to_dev(&m_cpu, dev, DType::F32);
        let l_gpu = vfm_cosine_loss(&pg, &tg, &mg, 0.85).unwrap();
        assert_close(&l_gpu, &l_cpu, 1e-4, 1e-4, &format!("vfm F32 {b}x{c}x{h}x{w} loss"));
        let g_gpu = l_gpu.backward_with(&Tensor::scalar(2.25f32).to_device(dev).unwrap()).unwrap();
        assert_close(
            g_gpu.get(&pg).unwrap(),
            g_cpu.get(&pc).unwrap(),
            1e-4,
            1e-4,
            &format!("vfm F32 {b}x{c}x{h}x{w} grad"),
        );
    }

    // 2. F16 and mixed F16/F32 across VEC4 (4x8) and scalar (5x5).
    for &(b, c, h, w) in &[(2usize, 32, 4, 8), (2, 35, 5, 5)] {
        let p_cpu = Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng);
        let t_cpu = Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng);
        let mv: Vec<f32> = (0..b * h * w).map(|i| if i % 4 == 0 { 0.0 } else { 1.0 }).collect();
        let m_cpu = Tensor::from_vec(mv, [b, 1, h, w]).unwrap();
        if ctx.caps().shader_f16 {
            for &(pdt, tdt, mdt) in &[
                (DType::F16, DType::F16, DType::F16),
                (DType::F16, DType::F32, DType::F32),
                (DType::F32, DType::F16, DType::F16),
            ] {
                let q = |x: &Tensor, dt| if dt == DType::F16 { quant_f16(x) } else { x.detach() };
                let pc = q(&p_cpu, pdt).requires_grad_();
                let l_ref = ref_vfm_cosine_loss(&pc, &q(&t_cpu, tdt), &q(&m_cpu, mdt), 1.0);
                let g_ref = l_ref.backward().unwrap();

                let pg = leaf(&p_cpu, dev, pdt);
                let tg = to_dev(&t_cpu, dev, tdt);
                let mg = to_dev(&m_cpu, dev, mdt);
                let l_gpu = vfm_cosine_loss(&pg, &tg, &mg, 1.0).unwrap();
                assert_eq!(l_gpu.dtype(), DType::F32);
                assert_close(&l_gpu, &l_ref, 5e-4, 5e-4, &format!("vfm {pdt}/{tdt}/{mdt} {h}x{w} loss"));
                let g_gpu = l_gpu.backward().unwrap();
                let gg = g_gpu.get(&pg).unwrap();
                assert_eq!(gg.dtype(), pdt);
                assert_close(
                    gg,
                    g_ref.get(&pc).unwrap(),
                    3e-3,
                    3e-3,
                    &format!("vfm {pdt}/{tdt}/{mdt} {h}x{w} grad"),
                );
            }
        }
    }

    // 3. `!shader_f16` fallback on F16 inputs.
    if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
        assert!(!ctx_nf.caps().shader_f16);
        let p_cpu = Tensor::randn([2, 32, 4, 4], 0.0, 1.2, &mut rng);
        let t_cpu = Tensor::randn([2, 32, 4, 4], 0.0, 1.2, &mut rng);
        let m_cpu = Tensor::ones([2, 1, 4, 4]);
        let pc = quant_f16(&p_cpu).requires_grad_();
        let l_ref = ref_vfm_cosine_loss(&pc, &quant_f16(&t_cpu), &quant_f16(&m_cpu), 1.0);
        let g_ref = l_ref.backward().unwrap();

        let pg = leaf(&p_cpu, dev_nf, DType::F16);
        let tg = to_dev(&t_cpu, dev_nf, DType::F16);
        let mg = to_dev(&m_cpu, dev_nf, DType::F16);
        let l_nf = vfm_cosine_loss(&pg, &tg, &mg, 1.0).unwrap();
        assert_close(&l_nf, &l_ref, 5e-4, 5e-4, "vfm !f16 loss");
        let g_nf = l_nf.backward().unwrap();
        assert_eq!(g_nf.get(&pg).unwrap().dtype(), DType::F16);
        assert_close(g_nf.get(&pg).unwrap(), g_ref.get(&pc).unwrap(), 3e-3, 3e-3, "vfm !f16 grad");
    }
    assert_registered(&ctx, "distill_feat vfm");
}

#[test]
fn distill_feat_finite_diff_grad_checks_on_gpu() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }

    // 1. CWD finite-difference check (VEC4 + odd scalar, T=1.0 and T=4.0).
    let dims = [[2, 2, 2, 2], [2, 2, 3, 3], [2, 2, 1, 1]];
    let s_cpu = rand_pyr(501, dims);
    let t_cpu = rand_pyr(502, dims);
    let s_dev: Vec<Tensor> = s_cpu.iter().map(|x| to_dev(x, dev, DType::F32)).collect();
    let t_dev = [
        to_dev(&t_cpu[0], dev, DType::F32),
        to_dev(&t_cpu[1], dev, DType::F32),
        to_dev(&t_cpu[2], dev, DType::F32),
    ];
    for &temp in &[1.0f32, 4.0] {
        gpu_finite_diff_check(
            &s_dev,
            |xs| cwd_loss(&[xs[0].clone(), xs[1].clone(), xs[2].clone()], &t_dev, temp, 0.75).unwrap(),
            2e-3,
            &format!("cwd fd T={temp}"),
        );
    }

    // 2. VFM finite-difference check (VEC4 2x4 + odd scalar 3x3, partial mask).
    let mut rng = Rng::seed(503);
    for &(b, c, h, w) in &[(2usize, 5, 2, 2), (1, 7, 3, 3)] {
        let p = Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng).to_device(dev).unwrap();
        let t = Tensor::randn([b, c, h, w], 0.0, 1.2, &mut rng).to_device(dev).unwrap();
        let mv: Vec<f32> = (0..b * h * w).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
        let m = Tensor::from_vec(mv, [b, 1, h, w]).unwrap().to_device(dev).unwrap();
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
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let mut rng = Rng::seed(606);

    // 1. CWD gain == 0 with NaN/Inf in F32 & F16 -> exact 0 loss & exact 0 grads in matching dtype.
    let dims = [[1, 3, 4, 4], [1, 4, 3, 3], [1, 2, 2, 2]];
    let s_base = rand_pyr(607, dims);
    let t_base = rand_pyr(608, dims);
    let dts: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dts {
        let mut bad = f32s(&s_base[0]);
        bad[0] = f32::NAN;
        bad[1] = f32::INFINITY;
        let p0 = leaf(&Tensor::from_vec(bad, dims[0]).unwrap(), dev, dt);
        let gs = [p0, leaf(&s_base[1], dev, dt), leaf(&s_base[2], dev, dt)];
        let gt = [to_dev(&t_base[0], dev, dt), to_dev(&t_base[1], dev, dt), to_dev(&t_base[2], dev, dt)];
        let z = cwd_loss(&gs, &gt, 4.0, 0.0).unwrap();
        assert_eq!(f32s(&z), vec![0.0]);
        let g = z.backward().unwrap();
        for gs_l in &gs {
            let gl = g.get(gs_l).unwrap();
            assert_eq!(gl.dtype(), dt);
            assert!(f32s(gl).iter().all(|&v| v == 0.0));
        }
    }

    // 2. CWD -Inf in teacher element (0 * (-Inf) must NOT produce NaN!), all -Inf -> NaN, NaN -> NaN, upstream NaN/Inf -> propagates.
    {
        let mut tv = f32s(&t_base[0]);
        tv[0] = f32::NEG_INFINITY;
        let gs = [
            leaf(&s_base[0], dev, DType::F32),
            leaf(&s_base[1], dev, DType::F32),
            leaf(&s_base[2], dev, DType::F32),
        ];
        let gt = [
            to_dev(&Tensor::from_vec(tv, dims[0]).unwrap(), dev, DType::F32),
            to_dev(&t_base[1], dev, DType::F32),
            to_dev(&t_base[2], dev, DType::F32),
        ];
        let l = cwd_loss(&gs, &gt, 4.0, 1.0).unwrap();
        assert!(f32s(&l)[0].is_finite(), "single -Inf in teacher must stay finite: {:?}", f32s(&l));
        let g = l.backward().unwrap();
        assert!(f32s(g.get(&gs[0]).unwrap()).iter().all(|v| v.is_finite()));

        // Active NaN in student -> NaN loss and NaN grad on that channel.
        let mut sv_nan = f32s(&s_base[0]);
        sv_nan[0] = f32::NAN;
        let gs_nan = [
            leaf(&Tensor::from_vec(sv_nan, dims[0]).unwrap(), dev, DType::F32),
            gs[1].detach().requires_grad_(),
            gs[2].detach().requires_grad_(),
        ];
        let l_nan = cwd_loss(&gs_nan, &gt, 4.0, 1.0).unwrap();
        assert!(f32s(&l_nan)[0].is_nan());
        let g_nan = l_nan.backward().unwrap();
        assert!(f32s(g_nan.get(&gs_nan[0]).unwrap())[..16].iter().all(|v| v.is_nan()));

        // Upstream NaN / Inf propagates cleanly.
        for bad_up in [f32::NAN, f32::INFINITY] {
            let g_up = l.backward_with(&Tensor::scalar(bad_up).to_device(dev).unwrap()).unwrap();
            assert!(f32s(g_up.get(&gs[0]).unwrap()).iter().any(|v| !v.is_finite()));
        }
    }

    // 3. VFM masked-out NaN/Inf (both VEC4 mixed-active-lanes 4x4 and odd 3x3), all-zero mask, pred==0, target==0, active NaN.
    for &(b, c, h, w) in &[(2usize, 16, 4, 4), (1, 11, 3, 3)] {
        let p_clean = Tensor::randn([b, c, h, w], 0.0, 1.0, &mut rng);
        let t_clean = Tensor::randn([b, c, h, w], 0.0, 1.0, &mut rng);
        let hw = h * w;
        let mut mv: Vec<f32> = (0..b * hw).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
        let m_clean = Tensor::from_vec(mv.clone(), [b, 1, h, w]).unwrap();

        let (mut pv_bad, mut tv_bad) = (f32s(&p_clean), f32s(&t_clean));
        for bi in 0..b {
            for pos in 0..hw {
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
        }
        let pc_g = leaf(&p_clean, dev, DType::F32);
        let l_c = vfm_cosine_loss(
            &pc_g,
            &to_dev(&t_clean, dev, DType::F32),
            &to_dev(&m_clean, dev, DType::F32),
            0.75,
        )
        .unwrap();
        let g_c = l_c.backward().unwrap();

        let pb_g = leaf(&Tensor::from_vec(pv_bad, [b, c, h, w]).unwrap(), dev, DType::F32);
        let tb_g = to_dev(&Tensor::from_vec(tv_bad, [b, c, h, w]).unwrap(), dev, DType::F32);
        let mb_g = to_dev(&Tensor::from_vec(mv, [b, 1, h, w]).unwrap(), dev, DType::F32);
        let l_b = vfm_cosine_loss(&pb_g, &tb_g, &mb_g, 0.75).unwrap();
        assert_close(&l_b, &l_c, 1e-6, 1e-6, &format!("vfm masked-NaN {h}x{w} loss"));
        let g_b = l_b.backward().unwrap();
        assert_close(
            g_b.get(&pb_g).unwrap(),
            g_c.get(&pc_g).unwrap(),
            1e-6,
            1e-6,
            &format!("vfm masked-NaN {h}x{w} grad"),
        );

        // All-zero mask with NaN pred/target -> exact 0 loss & exact 0 grad.
        let zmask = Tensor::zeros_with([b, 1, h, w], DType::F32, dev).unwrap();
        let l_z = vfm_cosine_loss(&pb_g.detach().requires_grad_(), &tb_g, &zmask, 1.0).unwrap();
        assert_eq!(f32s(&l_z), vec![0.0]);
        let gz = l_z.backward().unwrap();
        let pb_z = leaf(&Tensor::full([b, c, h, w], f32::NAN), dev, DType::F32);
        let l_z2 = vfm_cosine_loss(&pb_z, &tb_g, &zmask, 1.0).unwrap();
        assert_eq!(f32s(&l_z2), vec![0.0]);
        assert!(f32s(l_z2.backward().unwrap().get(&pb_z).unwrap()).iter().all(|&v| v == 0.0));
        let _ = gz;

        // pred == 0 and target == 0 on active cells match CPU reference.
        let p_zero_c = Tensor::zeros([b, c, h, w]).requires_grad_();
        let l_pz_ref = ref_vfm_cosine_loss(&p_zero_c, &t_clean, &m_clean, 1.0);
        let g_pz_ref = l_pz_ref.backward().unwrap();
        let p_zero_g = Tensor::zeros_with([b, c, h, w], DType::F32, dev).unwrap().requires_grad_();
        let l_pz = vfm_cosine_loss(
            &p_zero_g,
            &to_dev(&t_clean, dev, DType::F32),
            &to_dev(&m_clean, dev, DType::F32),
            1.0,
        )
        .unwrap();
        assert_close(&l_pz, &l_pz_ref, 1e-4, 1e-4, "vfm pred==0 loss");
        assert_close(
            l_pz.backward().unwrap().get(&p_zero_g).unwrap(),
            g_pz_ref.get(&p_zero_c).unwrap(),
            1e-1,
            1e-4,
            "vfm pred==0 grad",
        );

        let t_zero_g = Tensor::zeros_with([b, c, h, w], DType::F32, dev).unwrap();
        let p_tz_g = leaf(&p_clean, dev, DType::F32);
        let l_tz = vfm_cosine_loss(&p_tz_g, &t_zero_g, &to_dev(&m_clean, dev, DType::F32), 1.0).unwrap();
        assert!(f32s(&l_tz)[0].is_finite());
        assert!(f32s(l_tz.backward().unwrap().get(&p_tz_g).unwrap()).iter().all(|&v| v == 0.0));

        // Active-cell NaN propagates to loss and active cell grad.
        let mut pv_act_nan = f32s(&p_clean);
        pv_act_nan[1] = f32::NAN; // pos 1 has mask == 1.0
        let pa_g = leaf(&Tensor::from_vec(pv_act_nan, [b, c, h, w]).unwrap(), dev, DType::F32);
        let l_an = vfm_cosine_loss(
            &pa_g,
            &to_dev(&t_clean, dev, DType::F32),
            &to_dev(&m_clean, dev, DType::F32),
            1.0,
        )
        .unwrap();
        assert!(f32s(&l_an)[0].is_nan());
        let g_an = f32s(l_an.backward().unwrap().get(&pa_g).unwrap());
        assert!(g_an[1].is_nan() && g_an[0] == 0.0);
    }

    // 4. GradScaler high loss scale (16384.0) in F16 (when shader_f16) + ModifiedInPlace detection.
    if ctx.caps().shader_f16 {
        let dims_sc = [[2, 32, 16, 16], [2, 64, 8, 8], [2, 64, 4, 4]];
        let sc = rand_pyr(701, dims_sc);
        let tc = rand_pyr(702, dims_sc);
        let gs =
            [leaf(&sc[0], dev, DType::F16), leaf(&sc[1], dev, DType::F16), leaf(&sc[2], dev, DType::F16)];
        let gt = [
            to_dev(&tc[0], dev, DType::F16),
            to_dev(&tc[1], dev, DType::F16),
            to_dev(&tc[2], dev, DType::F16),
        ];
        let l = cwd_loss(&gs, &gt, 4.0, 1.0).unwrap();
        let g = l.backward_with(&Tensor::scalar(16_384.0f32).to_device(dev).unwrap()).unwrap();
        for gs_l in &gs {
            let v = f32s(g.get(gs_l).unwrap());
            assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| x.abs() > 1.0));
        }

        let vp = leaf(&Tensor::randn([2, 64, 8, 8], 0.0, 1.0, &mut rng), dev, DType::F16);
        let vt = to_dev(&Tensor::randn([2, 64, 8, 8], 0.0, 1.0, &mut rng), dev, DType::F16);
        let vm = Tensor::full_with([2, 1, 8, 8], 1.0, DType::F16, dev).unwrap();
        let vl = vfm_cosine_loss(&vp, &vt, &vm, 1.0).unwrap();
        let vg = vl.backward_with(&Tensor::scalar(16_384.0f32).to_device(dev).unwrap()).unwrap();
        let vv = f32s(vg.get(&vp).unwrap());
        assert!(vv.iter().all(|x| x.is_finite()) && vv.iter().any(|x| x.abs() > 1.0));
    }

    // ModifiedInPlace on teacher / target.
    {
        let gs = [
            leaf(&s_base[0], dev, DType::F32),
            leaf(&s_base[1], dev, DType::F32),
            leaf(&s_base[2], dev, DType::F32),
        ];
        let gt = [
            to_dev(&t_base[0], dev, DType::F32),
            to_dev(&t_base[1], dev, DType::F32),
            to_dev(&t_base[2], dev, DType::F32),
        ];
        let l = cwd_loss(&gs, &gt, 4.0, 1.0).unwrap();
        {
            let _ng = no_grad();
            gt[0].copy_from(&gt[0].add_scalar(1.0).unwrap()).unwrap();
        }
        assert!(matches!(l.backward(), Err(CoreError::ModifiedInPlace { .. })));

        let vp = leaf(&Tensor::randn([1, 8, 4, 4], 0.0, 1.0, &mut rng), dev, DType::F32);
        let vt = to_dev(&Tensor::randn([1, 8, 4, 4], 0.0, 1.0, &mut rng), dev, DType::F32);
        let vm = Tensor::full_with([1, 1, 4, 4], 1.0, DType::F32, dev).unwrap();
        let vl = vfm_cosine_loss(&vp, &vt, &vm, 1.0).unwrap();
        {
            let _ng = no_grad();
            vt.copy_from(&vt.add_scalar(1.0).unwrap()).unwrap();
        }
        assert!(matches!(vl.backward(), Err(CoreError::ModifiedInPlace { .. })));
    }
}

#[test]
fn distill_feat_forward_plans_dispatch_collapse_and_vram_savings() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 6 {
        return;
    }
    let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };

    // 1. ForwardPlans replay & dispatch count verification (CWD = 4 dispatches, VFM = 2 dispatches).
    let dims = [[2, 16, 16, 16], [2, 32, 8, 8], [2, 32, 4, 4]];
    let s_cpu = rand_pyr(801, dims);
    let t_cpu = rand_pyr(802, dims);
    let gs = [to_dev(&s_cpu[0], dev, dt), to_dev(&s_cpu[1], dev, dt), to_dev(&s_cpu[2], dev, dt)];
    let gt = [to_dev(&t_cpu[0], dev, dt), to_dev(&t_cpu[1], dev, dt), to_dev(&t_cpu[2], dev, dt)];

    let (direct_cwd, cwd_ops) = trace_ops(&ctx, || with_no_grad(|| cwd_loss(&gs, &gt, 4.0, 1.0).unwrap()));
    assert_eq!(
        cwd_ops.iter().map(|o| o.name).collect::<Vec<_>>(),
        vec!["cwd_fwd", "cwd_fwd", "cwd_fwd", "cwd_combine"]
    );
    let plans = ForwardPlans::with_enabled(true);
    let ins = [&gs[0], &gs[1], &gs[2]];
    let run_cwd_plan = || {
        with_no_grad(|| {
            plans
                .run_many::<CoreError>(
                    &[11u64],
                    &ins,
                    &|f| {
                        f(&gt[0]);
                        f(&gt[1]);
                        f(&gt[2]);
                    },
                    |x| Ok(vec![cwd_loss(&[x[0].clone(), x[1].clone(), x[2].clone()], &gt, 4.0, 1.0)?]),
                )
                .unwrap()
        })
    };
    let (_r1, r2) = (run_cwd_plan(), run_cwd_plan());
    assert!(plans.refusal().is_none());
    ctx.sync().unwrap();
    let (rep0, d0) = (plans.replays(), ctx.work_stats().dispatches);
    let r3 = run_cwd_plan();
    ctx.sync().unwrap();
    assert_eq!((plans.replays(), ctx.work_stats().dispatches - d0), (rep0 + 1, 4));
    assert_eq!(f32_bits(&r2[0]), f32_bits(&direct_cwd));
    assert_eq!(f32_bits(&r3[0]), f32_bits(&r2[0]));

    let mut rng = Rng::seed(803);
    let vp = to_dev(&Tensor::randn([2, 64, 12, 12], 0.0, 1.0, &mut rng), dev, dt);
    let vt = to_dev(&Tensor::randn([2, 64, 12, 12], 0.0, 1.0, &mut rng), dev, dt);
    let vm = Tensor::full_with([2, 1, 12, 12], 1.0, dt, dev).unwrap();
    let (direct_vfm, vfm_ops) =
        trace_ops(&ctx, || with_no_grad(|| vfm_cosine_loss(&vp, &vt, &vm, 1.0).unwrap()));
    assert_eq!(vfm_ops.iter().map(|o| o.name).collect::<Vec<_>>(), vec!["vfm_fwd", "vfm_combine"]);
    let plans_vfm = ForwardPlans::with_enabled(true);
    let run_vfm_plan = || {
        with_no_grad(|| {
            plans_vfm
                .run::<CoreError>(
                    &[22u64],
                    &vp,
                    &|f| {
                        f(&vt);
                        f(&vm);
                    },
                    |x| Ok(vec![vfm_cosine_loss(x, &vt, &vm, 1.0)?]),
                )
                .unwrap()
        })
    };
    let (_v1, v2) = (run_vfm_plan(), run_vfm_plan());
    assert!(plans_vfm.refusal().is_none());
    ctx.sync().unwrap();
    let (vrep0, vd0) = (plans_vfm.replays(), ctx.work_stats().dispatches);
    let v3 = run_vfm_plan();
    ctx.sync().unwrap();
    assert_eq!((plans_vfm.replays(), ctx.work_stats().dispatches - vd0), (vrep0 + 1, 2));
    assert_eq!(f32_bits(&v2[0]), f32_bits(&direct_vfm));
    assert_eq!(f32_bits(&v3[0]), f32_bits(&v2[0]));

    // 2. Autograd tape live VRAM reduction check (fused saves ZERO [B, C, H, W] intermediates!).
    {
        let v_dims = [[8, 128, 40, 40], [8, 256, 20, 20], [8, 256, 10, 10]];
        let sv = rand_pyr(804, v_dims);
        let tv = rand_pyr(805, v_dims);
        let gs = [leaf(&sv[0], dev, dt), leaf(&sv[1], dev, dt), leaf(&sv[2], dev, dt)];
        let gt = [to_dev(&tv[0], dev, dt), to_dev(&tv[1], dev, dt), to_dev(&tv[2], dev, dt)];
        ctx.sync().unwrap();
        let base = ctx.vram_stats().live_bytes;
        let l_ref = ref_cwd_loss(&gs, &gt, 4.0, 1.0);
        ctx.sync().unwrap();
        let ref_delta = ctx.vram_stats().live_bytes.saturating_sub(base);
        drop(l_ref);
        ctx.sync().unwrap();

        let l_fused = cwd_loss(&gs, &gt, 4.0, 1.0).unwrap();
        ctx.sync().unwrap();
        let fused_delta = ctx.vram_stats().live_bytes.saturating_sub(base);
        drop(l_fused);
        assert!(
            ref_delta > 20 * 1024 * 1024 && fused_delta < 1024 * 1024,
            "expected massive CWD tape VRAM drop: ref={ref_delta}B vs fused={fused_delta}B"
        );
    }
    {
        let vp = leaf(&Tensor::randn([8, 256, 20, 20], 0.0, 1.0, &mut rng), dev, dt);
        let vt = to_dev(&Tensor::randn([8, 256, 20, 20], 0.0, 1.0, &mut rng), dev, dt);
        let vm = Tensor::full_with([8, 1, 20, 20], 1.0, dt, dev).unwrap();
        ctx.sync().unwrap();
        let base = ctx.vram_stats().live_bytes;
        let l_ref = ref_vfm_cosine_loss(&vp, &vt, &vm, 1.0);
        ctx.sync().unwrap();
        let ref_delta = ctx.vram_stats().live_bytes.saturating_sub(base);
        drop(l_ref);
        ctx.sync().unwrap();

        let l_fused = vfm_cosine_loss(&vp, &vt, &vm, 1.0).unwrap();
        ctx.sync().unwrap();
        let fused_delta = ctx.vram_stats().live_bytes.saturating_sub(base);
        drop(l_fused);
        assert!(
            ref_delta > 6 * 1024 * 1024 && fused_delta < 1024 * 1024,
            "expected massive VFM tape VRAM drop: ref={ref_delta}B vs fused={fused_delta}B"
        );
    }
    assert_registered(&ctx, "distill_feat plans+vram");
}
