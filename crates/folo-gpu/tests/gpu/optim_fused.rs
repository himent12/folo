//! Integration tests for fused AMP unscale+norm, heterogeneous LLRD multi-tensor AdamW/SGD,
//! high-packing EMA updates, 8-buffer / 4-buffer WebGPU fallback, and `!shader_f16` compatibility.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Grads, Tensor, with_no_grad};
use folo_gpu::kernels::optim::{
    EMA_MAX_PAIRS, HETERO_ADAMW_MAX_J, HETERO_ADAMW_PER_BC2_MAX_J, HETERO_SGD_MAX_J, ManyHeteroItem,
    OptimUpdate, ema_update_many, ema_update_many_capped, norm_partials_len, optimizer_step_many_hetero,
    reduce_scaled_norm, reduce_scaled_norm_clip, scale_many, unscale_check_and_norm_many, unscale_check_many,
};
use folo_gpu::{GpuContext, set_storage_slots_cap};
use folo_nn::optim::{AdamW, GradAccumulator, GradSource, Optimizer, ParamGroup, Sgd, global_grad_norm};
use folo_nn::{GradScaler, ModelEma, Module, ScaleUpdate, TensorKind};

use crate::*;

struct SlotsCapGuard(Option<u32>, #[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>);

impl SlotsCapGuard {
    fn set(cap: u32) -> Self {
        let lock = TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());
        let prev = set_storage_slots_cap(Some(cap));
        Self(prev, lock)
    }
}

impl Drop for SlotsCapGuard {
    fn drop(&mut self) {
        set_storage_slots_cap(self.0);
    }
}

struct FlatVecModel(Vec<(String, Tensor)>);

impl Module for FlatVecModel {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for (name, t) in &self.0 {
            f(name, t, TensorKind::Parameter);
        }
    }
}

fn upload_f32(ctx: &GpuContext, v: &[f32]) -> folo_gpu::GpuBuffer {
    if v.is_empty() {
        return ctx.alloc(4).unwrap();
    }
    ctx.upload(bytemuck::cast_slice::<f32, u8>(v)).unwrap()
}

fn upload_u32(ctx: &GpuContext, v: &[u32]) -> folo_gpu::GpuBuffer {
    ctx.upload(bytemuck::cast_slice::<u32, u8>(v)).unwrap()
}

fn read_f32(ctx: &GpuContext, b: &wgpu::Buffer, n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    let raw = ctx.read(b, 0, (n * 4) as u64).unwrap();
    bytemuck::cast_slice(&raw).to_vec()
}

fn read_u32(ctx: &GpuContext, b: &wgpu::Buffer, n: usize) -> Vec<u32> {
    let raw = ctx.read(b, 0, (n * 4) as u64).unwrap();
    bytemuck::cast_slice(&raw).to_vec()
}

fn parse_spec_u32(spec: &str, key: &str) -> Option<u32> {
    spec.split_whitespace().find_map(|tok| tok.strip_prefix(&format!("{key}="))?.parse::<u32>().ok())
}

fn build_llrd_model(
    dev: Device,
    depths: usize,
    seed: u64,
) -> (FlatVecModel, FlatVecModel, Vec<ParamGroup>, Vec<Tensor>) {
    let mut rng = Rng::seed(seed);
    let mut live = Vec::new();
    let mut ema = Vec::new();
    let mut groups = Vec::new();
    let mut all = Vec::new();
    with_no_grad(|| {
        for d in 0..depths {
            let lr = 1e-3 * 0.8_f64.powi(d as i32);
            let mut g_dec = Vec::new();
            let mut g_nod = Vec::new();
            // Mix 4-aligned shapes, odd/unaligned shapes, and a zero-len shape on one depth.
            let shapes: [Vec<usize>; 3] = [
                vec![8, 4, 3, 3],
                if d % 5 == 0 { vec![17] } else { vec![32] },
                if d % 7 == 0 { vec![3] } else { vec![16] },
            ];
            for (k, sh) in shapes.iter().enumerate() {
                let name = format!("d{d}.p{k}");
                let host = Tensor::randn(sh.as_slice(), 0.0, 0.3, &mut rng);
                let host_e = Tensor::randn(sh.as_slice(), 0.0, 0.3, &mut rng);
                let t =
                    if dev.is_cpu() { host.detach().requires_grad_() } else { leaf(&host, dev, DType::F32) };
                let te = if dev.is_cpu() { host_e } else { to_dev(&host_e, dev, DType::F32) };
                live.push((name.clone(), t.clone()));
                ema.push((name.clone(), te));
                all.push(t.clone());
                if k == 0 {
                    g_dec.push((name, t));
                } else {
                    g_nod.push((name, t));
                }
            }
            groups.push(ParamGroup::new(format!("decay.{d}"), g_dec).lr(lr).momentum(0.9).weight_decay(0.05));
            groups.push(ParamGroup::new(format!("nod.{d}"), g_nod).lr(lr).momentum(0.9).weight_decay(0.0));
        }
    });
    (FlatVecModel(live), FlatVecModel(ema), groups, all)
}

#[test]
fn hetero_llrd_adamw_sgd_and_ema_packed_match_cpu() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };

    let slots = ctx.caps().max_storage_buffers as usize;
    let count_align = |ts: &[&Tensor]| -> (usize, usize) {
        let al = ts.iter().filter(|t| t.numel() > 0 && t.numel().is_multiple_of(4)).count();
        let un = ts.iter().filter(|t| t.numel() > 0 && !t.numel().is_multiple_of(4)).count();
        (al, un)
    };
    let expected_dispatches = |al: usize, un: usize, j_max: usize| -> usize {
        if j_max < 2 { al + un } else { al.div_ceil(j_max) + un.div_ceil(j_max) }
    };

    // 1. 26 LLRD depths (78 tensors, 52 groups) -> verify heterogeneous AdamW coalesces according to
    //    adapter storage-slot capability (both uniform and mixed param_steps) and matches CPU.
    let (live_c, ema_c, grps_c, ps_c) = build_llrd_model(Device::Cpu, 26, 7001);
    let (live_g, ema_g, grps_g, ps_g) = build_llrd_model(dev, 26, 7001);
    let (mut opt_c, mut opt_g) = (AdamW::new(grps_c).unwrap(), AdamW::new(grps_g).unwrap());
    let (mut em_c, mut em_g) =
        (ModelEma::new(ema_c, &live_c).unwrap(), ModelEma::new(ema_g, &live_g).unwrap());
    let all_refs: Vec<&Tensor> = ps_g.iter().collect();
    let (all_al, all_un) = count_align(&all_refs);
    let ema_j = EMA_MAX_PAIRS.min(slots / 2);
    let want_ema = expected_dispatches(all_al, all_un, ema_j);

    let mut rng = Rng::seed(7002);
    for step in 0..4 {
        let mut gc = Grads::default();
        let mut gg = Grads::default();
        let mut active = Vec::new();
        for (i, (pc, pg)) in ps_c.iter().zip(&ps_g).enumerate() {
            // Freeze first 20 tensors on step 0 so steps 1..3 exercise mixed `param_steps` (`PER_BC2 = true`).
            if step == 0 && i < 20 {
                continue;
            }
            let h = Tensor::randn(pc.dims(), 0.0, 0.25, &mut rng);
            gg.insert(pg, to_dev(&h, dev, DType::F32));
            gc.insert(pc, h);
            active.push(pg);
        }
        let (act_al, act_un) = count_align(&active);
        let adamw_cap = if step == 0 { HETERO_ADAMW_MAX_J } else { HETERO_ADAMW_PER_BC2_MAX_J };
        let adamw_j = adamw_cap.min(slots / 4);
        let want_opt = expected_dispatches(act_al, act_un, adamw_j);

        opt_c.step(&gc).unwrap();
        let (_, ops_opt) = trace_ops(&ctx, || opt_g.step(&gg).unwrap());
        let expected_opt_name = if adamw_j >= 2 { "optim_many_hetero" } else { "optim" };
        assert!(
            ops_opt.iter().all(|o| o.name == expected_opt_name) && ops_opt.len() == want_opt,
            "step {step} (slots={slots}, j={adamw_j}): expected {want_opt}x {expected_opt_name}, got {:?}",
            op_names(&ops_opt)
        );

        em_c.update(&live_c).unwrap();
        let (_, ops_ema) = trace_ops(&ctx, || em_g.update(&live_g).unwrap());
        let expected_ema_name = if ema_j >= 2 { "ema_update_many" } else { "optim" };
        assert!(
            ops_ema.iter().all(|o| o.name == expected_ema_name) && ops_ema.len() == want_ema,
            "EMA (slots={slots}, j={ema_j}): expected {want_ema}x {expected_ema_name}, got {:?}",
            op_names(&ops_ema)
        );
    }
    for (i, (pc, pg)) in ps_c.iter().zip(&ps_g).enumerate() {
        assert_close(pg, pc, 1e-5, 1e-5, &format!("26-LLRD AdamW param[{i}]"));
    }
    for ((_, ec), (_, eg)) in em_c.module().0.iter().zip(&em_g.module().0) {
        assert_close(eg, ec, 1e-5, 1e-5, "EMA param");
    }

    // 2. Heterogeneous LLRD SGD (coupled, decoupled, cautious-wd, with & without momentum & Nesterov).
    for (decoupled, cautious_wd, mom, nes) in [
        (false, false, 0.0, false),
        (false, false, 0.9, false),
        (false, false, 0.9, true),
        (true, false, 0.0, false),
        (true, false, 0.85, true),
        (true, true, 0.9, false),
        (true, true, 0.9, true),
    ] {
        let (_, _, mut grps_c, ps_c) = build_llrd_model(Device::Cpu, 14, 7100);
        let (_, _, mut grps_g, ps_g) = build_llrd_model(dev, 14, 7100);
        for g in grps_c.iter_mut().chain(grps_g.iter_mut()) {
            g.momentum = mom;
            g.base_momentum = mom;
            g.nesterov = nes;
            g.decoupled_wd = decoupled;
            g.cautious_wd = cautious_wd;
        }
        let (mut oc, mut og) = (Sgd::new(grps_c).unwrap(), Sgd::new(grps_g).unwrap());
        let sgd_refs: Vec<&Tensor> = ps_g.iter().collect();
        let (sgd_al, sgd_un) = count_align(&sgd_refs);
        let ns = usize::from(mom != 0.0);
        let sgd_j = HETERO_SGD_MAX_J.min(slots / (2 + ns));
        let want_sgd = expected_dispatches(sgd_al, sgd_un, sgd_j);
        let expected_sgd_name = if sgd_j >= 2 { "optim_many_hetero" } else { "optim" };
        for _ in 0..3 {
            let mut gc = Grads::default();
            let mut gg = Grads::default();
            for (pc, pg) in ps_c.iter().zip(&ps_g) {
                let h = Tensor::randn(pc.dims(), 0.0, 0.25, &mut rng);
                gg.insert(pg, to_dev(&h, dev, DType::F32));
                gc.insert(pc, h);
            }
            oc.step(&gc).unwrap();
            let (_, ops) = trace_ops(&ctx, || og.step(&gg).unwrap());
            assert!(
                ops.iter().all(|o| o.name == expected_sgd_name) && ops.len() == want_sgd,
                "SGD ({decoupled},{cautious_wd},{mom},{nes}) slots={slots} j={sgd_j}: expected {want_sgd}x {expected_sgd_name}, got {:?}",
                op_names(&ops)
            );
        }
        for (i, (pc, pg)) in ps_c.iter().zip(&ps_g).enumerate() {
            assert_close(
                pg,
                pc,
                1e-5,
                1e-5,
                &format!("LLRD SGD ({decoupled},{cautious_wd},{mom},{nes})[{i}]"),
            );
        }
    }

    // 3. Direct `ema_update_many_capped` parity across > EMA_MAX_PAIRS tensors (aligned + odd + empty).
    let lens: Vec<usize> = (0..45)
        .map(|i| match i % 5 {
            0 => 0,
            1 => 3,
            2 => 259,
            3 => 512,
            _ => 1028,
        })
        .collect();
    let mut ema_cpu: Vec<Vec<f32>> =
        lens.iter().map(|&n| (0..n).map(|k| ((k % 13) as f32 - 6.0) * 0.25).collect()).collect();
    let src_cpu: Vec<Vec<f32>> =
        lens.iter().map(|&n| (0..n).map(|k| ((k % 11) as f32 - 5.0) * 0.3).collect()).collect();
    let ema_bufs: Vec<_> = ema_cpu.iter().map(|v| upload_f32(&ctx, v)).collect();
    let src_bufs: Vec<_> = src_cpu.iter().map(|v| upload_f32(&ctx, v)).collect();
    let pairs: Vec<_> =
        ema_bufs.iter().zip(&src_bufs).zip(&lens).map(|((e, s), &n)| (e.raw(), s.raw(), n)).collect();
    let (decay, weight) = (0.999f32, 0.001f32);
    let (_, ops30) = trace_ops(&ctx, || ema_update_many(&ctx, &pairs, decay, weight).unwrap());
    let want30 = expected_dispatches(18, 18, ema_j);
    let ema_name = if ema_j >= 2 { "ema_update_many" } else { "optim" };
    assert!(
        ops30.iter().all(|o| o.name == ema_name) && ops30.len() == want30,
        "ema30 (slots={slots}, j={ema_j}): expected {want30}x {ema_name}, got {:?}",
        op_names(&ops30)
    );
    for (e, s) in ema_cpu.iter_mut().zip(&src_cpu) {
        for (ev, &sv) in e.iter_mut().zip(s) {
            *ev = *ev * decay + sv * weight;
        }
    }
    for (i, ((b, want), &n)) in ema_bufs.iter().zip(&ema_cpu).zip(&lens).enumerate() {
        assert_slice_close(&read_f32(&ctx, b.raw(), n), want, 1e-6, 1e-6, &format!("ema30[{i}]"));
    }
    let cap16_j = 16.min(EMA_MAX_PAIRS).min(slots / 2);
    let want16 = expected_dispatches(18, 18, cap16_j);
    let (_, ops16) = trace_ops(&ctx, || {
        ema_update_many_capped(&ctx, &pairs, decay, weight, 16.min(EMA_MAX_PAIRS)).unwrap()
    });
    assert!(
        ops16.len() == want16,
        "36 live tensors (18 aligned + 18 unaligned) at j={cap16_j} -> {want16} dispatches, got {:?}",
        op_names(&ops16)
    );
    assert_registered(&ctx, "hetero_llrd_adamw_sgd_and_ema");
}

#[test]
fn fused_unscale_norm_clip_edges_and_grad_scaler_parity() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };

    // 1. Multi-stage (> 1024 partials) unscale_check_and_norm_many + reduce_scaled_norm + reduce_scaled_norm_clip.
    let lens = [262_144usize, 1028, 259, 17, 0, 3];
    let n_part = norm_partials_len(&lens);
    assert!(n_part > 1024, "must exercise 2-stage scaled norm reduction");
    let mut rng = Rng::seed(7200);
    let host_in: Vec<Vec<f32>> = lens
        .iter()
        .map(|&n| if n == 0 { vec![] } else { f32s(&Tensor::randn([n], 0.0, 200.0, &mut rng)) })
        .collect();
    let inv_scale = 1.0f32 / 65536.0;
    let bufs: Vec<_> = host_in.iter().map(|v| upload_f32(&ctx, v)).collect();
    let xs: Vec<_> = bufs.iter().zip(&lens).map(|(b, &n)| (b.raw(), n)).collect();
    let part = ctx.alloc((n_part * 2 * 4) as u64).unwrap();
    let flag = upload_u32(&ctx, &[0u32]);
    let out_ss = ctx.alloc(8).unwrap();
    let (out_fin, out_f1, out_f2) = (ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap());

    let (_, ops) = trace_ops(&ctx, || {
        unscale_check_and_norm_many(&ctx, &xs, inv_scale, true, Some(flag.raw()), part.raw()).unwrap();
        reduce_scaled_norm(&ctx, part.raw(), n_part, out_ss.raw()).unwrap();
        reduce_scaled_norm_clip(&ctx, part.raw(), n_part, 10.0, out_fin.raw(), out_f1.raw(), out_f2.raw())
            .unwrap();
    });
    assert!(ops.iter().any(|o| o.name == "unscale_check_and_norm_many"));
    assert!(ops.iter().any(|o| o.name == "norm_scaled_part"));
    assert!(ops.iter().any(|o| o.name == "norm_scaled_clip"));
    assert_eq!(read_u32(&ctx, flag.raw(), 1)[0], 0);

    let ss = read_f32(&ctx, out_ss.raw(), 2);
    let gpu_norm = (ss[0] as f64) * (ss[1] as f64).sqrt();
    let cpu_sq: f64 = host_in.iter().flatten().map(|&x| ((x * inv_scale) as f64).powi(2)).sum();
    let cpu_norm = cpu_sq.sqrt();
    assert!((gpu_norm - cpu_norm).abs() / cpu_norm.max(1e-12) < 1e-5, "gpu={gpu_norm} cpu={cpu_norm}");
    assert!(read_f32(&ctx, out_fin.raw(), 1)[0].is_finite());
    assert_eq!(read_f32(&ctx, out_f1.raw(), 1)[0], 1.0);
    assert_eq!(read_f32(&ctx, out_f2.raw(), 1)[0], 1.0);
    for (i, ((b, orig), &n)) in bufs.iter().zip(&host_in).zip(&lens).enumerate() {
        let want: Vec<f32> = orig.iter().map(|&v| v * inv_scale).collect();
        assert_slice_close(&read_f32(&ctx, b.raw(), n), &want, 0.0, 0.0, &format!("unscaled[{i}]"));
    }

    // 2. Extreme IEEE-754 values: f32::MAX (overflow-free clip), f32::MIN_POSITIVE (underflow-free; square
    //    would underflow f32 without power-of-2 scaling), all zeros, NaN, +Inf, -Inf, NaN+Inf, and mul overflow.
    let sub = f32::from_bits(1); // 2^-149 (subnormal; Vulkan may FTZ in shaders)
    let min_norm = f32::MIN_POSITIVE; // 2^-126 (smallest normal f32; square 2^-252 underflows without scaling)
    for (tag, vals, factor, max_norm, expect_finite, expect_flag, expect_norm_f64) in [
        ("f32_max", vec![f32::MAX; 8], 1.0f32, 1.0f32, true, 0u32, Some(f32::MAX as f64 * (8.0f64).sqrt())),
        ("min_positive", vec![min_norm; 16], 1.0, 1.0, true, 0, Some(min_norm as f64 * 4.0)),
        ("zeros", vec![0.0, -0.0, 0.0, -0.0, 0.0], 0.5, 1.0, true, 0, Some(0.0)),
        ("nan", vec![1.0, f32::NAN, 2.0, 3.0], 0.5, 1.0, false, 1, None),
        ("pos_inf", vec![1.0, f32::INFINITY, 2.0, 3.0], 0.5, 1.0, false, 1, Some(f64::INFINITY)),
        ("neg_inf", vec![1.0, f32::NEG_INFINITY, 2.0, 3.0], 0.5, 1.0, false, 1, Some(f64::INFINITY)),
        ("nan_beats_inf", vec![f32::INFINITY, f32::NAN, 1.0, 2.0], 1.0, 1.0, false, 1, None),
        ("mul_overflow", vec![1e38, 1.0, 2.0, 3.0], 10.0, 1.0, false, 1, Some(f64::INFINITY)),
    ] {
        let bx = upload_f32(&ctx, &vals);
        let fl = upload_u32(&ctx, &[0u32]);
        let pt = ctx.alloc(8).unwrap();
        let ss_b = ctx.alloc(8).unwrap();
        let (fn_b, f1_b, f2_b) = (ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap());
        unscale_check_and_norm_many(&ctx, &[(bx.raw(), vals.len())], factor, true, Some(fl.raw()), pt.raw())
            .unwrap();
        reduce_scaled_norm(&ctx, pt.raw(), 1, ss_b.raw()).unwrap();
        reduce_scaled_norm_clip(&ctx, pt.raw(), 1, max_norm, fn_b.raw(), f1_b.raw(), f2_b.raw()).unwrap();
        assert_eq!(read_u32(&ctx, fl.raw(), 1)[0], expect_flag, "{tag} flag");
        let fin_v = read_f32(&ctx, fn_b.raw(), 1)[0];
        assert_eq!(fin_v.is_finite(), expect_finite, "{tag} fin={fin_v}");
        let sv = read_f32(&ctx, ss_b.raw(), 2);
        match expect_norm_f64 {
            None => assert!(sv[0].is_nan() && fin_v.is_nan(), "{tag}: expected NaN, got {sv:?} fin={fin_v}"),
            Some(w) if w.is_infinite() => assert!(sv[0].is_infinite(), "{tag}: expected Inf, got {sv:?}"),
            Some(0.0) => assert_eq!(sv, [0.0, 0.0], "{tag}"),
            Some(w) => {
                let got = (sv[0] as f64) * (sv[1] as f64).sqrt();
                assert!((got - w).abs() / w < 1e-5, "{tag}: got {got} want {w}");
            }
        }
        if !expect_finite {
            // Non-finite norm must yield f1=f2=1.0 so finite gradients are never zeroed.
            assert_eq!(
                (read_f32(&ctx, f1_b.raw(), 1)[0], read_f32(&ctx, f2_b.raw(), 1)[0]),
                (1.0, 1.0),
                "{tag}"
            );
        } else if tag == "f32_max" {
            // Huge finite grads clip cleanly to norm ≈ 1.0.
            scale_many(&ctx, &[(bx.raw(), vals.len())], f1_b.raw(), f2_b.raw()).unwrap();
            let clipped = read_f32(&ctx, bx.raw(), vals.len());
            let cn = clipped.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
            assert!((cn - 1.0).abs() < 1e-5, "f32_max clipped norm={cn}");
        }
    }

    // 3. scale_many early-exit preserves exact IEEE bits (-0.0, +Inf, subnormal, NaN) when f1 == 1 && f2 == 1.
    let special = vec![-0.0f32, 0.0, sub, -sub, 1.5, -2.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let bs = upload_f32(&ctx, &special);
    let (b1, b2) = (upload_f32(&ctx, &[1.0f32]), upload_f32(&ctx, &[1.0f32]));
    scale_many(&ctx, &[(bs.raw(), special.len())], b1.raw(), b2.raw()).unwrap();
    let got = read_f32(&ctx, bs.raw(), special.len());
    for (i, (&g, &w)) in got.iter().zip(&special).enumerate() {
        assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "early-exit[{i}] {g:?} vs {w:?}");
    }

    // 4. End-to-end GradAccumulator + GradScaler: finite unclipped, finite clipped, and Inf/NaN backoff.
    let p0 = leaf(&Tensor::ones([16, 4]), dev, DType::F32);
    let p1 = leaf(&Tensor::ones([17]), dev, DType::F32);
    let mut acc = GradAccumulator::new(&[p0.clone(), p1.clone()]);
    let mut scaler = GradScaler::new();
    let mut g_inf = Grads::default();
    g_inf.insert(&p0, to_dev(&Tensor::full([16, 4], 3.0), dev, DType::F32));
    let mut h1 = vec![2.0f32; 17];
    h1[9] = f32::INFINITY;
    g_inf.insert(&p1, gpu_vec(h1, [17], dev, DType::F32));
    acc.add_owned(g_inf).unwrap();
    let plan = acc.unscale_clip_device_prepare(1.0, 1.0).unwrap().unwrap();
    let dl = folo_gpu::download_deferred(&ctx, plan.finite_scalar()).unwrap();
    plan.apply().unwrap();
    ctx.flush();
    assert!(!dl.finish().unwrap().item::<f32>().unwrap().is_finite());
    assert_eq!(scaler.update(true), ScaleUpdate::BackedOff);
    // Finite tensor p0 must NOT be zeroed when norm is +Inf.
    assert_slice_close(&f32s(acc.grad(&p0).unwrap()), &[3.0; 64], 0.0, 0.0, "inf norm keeps finite grad");

    // Global norm on GPU matches subnormal (including half-min-positive & smallest subnormal) & min-positive exact values.
    for x in [sub, f32::from_bits(0x0040_0000), min_norm] {
        let mut g_sub = Grads::default();
        g_sub.insert(&p0, gpu_vec(vec![x; 64], [16, 4], dev, DType::F32));
        let gn = global_grad_norm(std::slice::from_ref(&p0), &g_sub).unwrap();
        let want = (x as f64) * 8.0;
        assert!((gn - want).abs() / want < 1e-5, "subnormal global_norm(x={x:e})={gn:e} want {want:e}");
    }

    // 5. Extreme (grad, max_norm) clipping parity against CPU f64 (balanced power-of-2 split avoids underflow/precision loss).
    for (tag, g_vals, max_norm) in [
        ("1e30_to_1e-30", vec![1e30f32; 8], 1e-30f64),
        ("1e38_to_1e-30", vec![1e38f32; 8], 1e-30f64),
        ("mixed_1e38_1e-5_to_1e30", vec![1e38f32, 1e-5, -1e38, -1e-5, 1e38, 1e-5, -1e38, -1e-5], 1e30f64),
        ("tiny_1e-20_to_1e-22", vec![1e-20f32; 8], 1e-22f64),
    ] {
        let pc = Tensor::ones([8]).requires_grad_();
        let pg = leaf(&Tensor::ones([8]), dev, DType::F32);
        let (mut ac, mut ag) = (
            GradAccumulator::new(std::slice::from_ref(&pc)),
            GradAccumulator::new(std::slice::from_ref(&pg)),
        );
        let (mut gc, mut gg) = (Grads::default(), Grads::default());
        gc.insert(&pc, Tensor::from_slice(&g_vals, [8]).unwrap());
        gg.insert(&pg, gpu_vec(g_vals.clone(), [8], dev, DType::F32));
        ac.add_owned(gc).unwrap();
        ag.add_owned(gg).unwrap();
        assert!(ac.unscale_clip(1.0, max_norm).unwrap(), "{tag} cpu finite");
        assert!(ag.unscale_clip(1.0, max_norm).unwrap(), "{tag} gpu finite");
        let want = f32s(ac.grad(&pc).unwrap());
        let got = f32s(ag.grad(&pg).unwrap());
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let tol = w.abs() * 1e-5 + f32::MIN_POSITIVE;
            assert!(
                (g - w).abs() <= tol,
                "{tag}[{i}]: gpu={g:e} cpu={w:e} (diff={:e}, tol={tol:e})",
                (g - w).abs()
            );
        }
    }

    // 6. `merge_scaled` propagates NaN / Inf from `.y` even when `.x` is finite.
    for (tag, bad_y, expect_nan) in [("nan_in_y", f32::NAN, true), ("inf_in_y", f32::INFINITY, false)] {
        let pt = upload_f32(&ctx, &[1.0, bad_y, 2.0, 4.0]);
        let ss_b = ctx.alloc(8).unwrap();
        let (fn_b, f1_b, f2_b) = (ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap());
        reduce_scaled_norm(&ctx, pt.raw(), 2, ss_b.raw()).unwrap();
        reduce_scaled_norm_clip(&ctx, pt.raw(), 2, 1.0, fn_b.raw(), f1_b.raw(), f2_b.raw()).unwrap();
        let sv = read_f32(&ctx, ss_b.raw(), 2);
        let fin_v = read_f32(&ctx, fn_b.raw(), 1)[0];
        if expect_nan {
            assert!(sv[0].is_nan() && sv[1].is_nan() && fin_v.is_nan(), "{tag}: sv={sv:?} fin={fin_v}");
        } else {
            assert!(
                sv[0].is_infinite() && sv[1].is_infinite() && fin_v.is_infinite(),
                "{tag}: sv={sv:?} fin={fin_v}"
            );
        }
        assert_eq!(
            (read_f32(&ctx, f1_b.raw(), 1)[0], read_f32(&ctx, f2_b.raw(), 1)[0]),
            (1.0, 1.0),
            "{tag}: clip factors"
        );
    }

    assert_registered(&ctx, "fused_unscale_norm_clip");
}

#[test]
fn optim_public_apis_reject_rw_aliasing_and_validate_portable_wgsl() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((_, ctx)) = private_dev() else { return };

    let b0 = upload_f32(&ctx, &[1.0, 2.0, 3.0, 4.0]);
    let b1 = upload_f32(&ctx, &[5.0, 6.0, 7.0, 8.0]);
    let b2 = upload_f32(&ctx, &[0.1, 0.2, 0.3, 0.4]);
    let b3 = upload_f32(&ctx, &[0.5, 0.6, 0.7, 0.8]);
    let sc0 = upload_f32(&ctx, &[1.0, 1.0]);
    let sc1 = upload_f32(&ctx, &[1.0]);
    let sc2 = upload_f32(&ctx, &[1.0]);
    let fl = upload_u32(&ctx, &[0u32]);

    // ema_update_many / ema_update_many_capped: reject duplicate writes and read/write overlap.
    assert!(ema_update_many(&ctx, &[(b0.raw(), b0.raw(), 4)], 0.9, 0.1).is_err());
    assert!(ema_update_many(&ctx, &[(b0.raw(), b1.raw(), 4), (b0.raw(), b2.raw(), 4)], 0.9, 0.1).is_err());
    assert!(
        ema_update_many_capped(&ctx, &[(b0.raw(), b1.raw(), 4), (b1.raw(), b2.raw(), 4)], 0.9, 0.1, 4)
            .is_err()
    );

    // optimizer_step_many_hetero: reject duplicate writable targets and grad aliasing param/state.
    let sgd = OptimUpdate::Sgd { lr: 0.1, momentum: 0.9, weight_decay: 0.0, nesterov: false };
    assert!(
        optimizer_step_many_hetero(
            &ctx,
            &[ManyHeteroItem { p: b0.raw(), g: b0.raw(), s0: Some(b1.raw()), s1: None, n: 4, update: sgd }]
        )
        .is_err()
    );
    assert!(
        optimizer_step_many_hetero(
            &ctx,
            &[ManyHeteroItem { p: b0.raw(), g: b1.raw(), s0: Some(b0.raw()), s1: None, n: 4, update: sgd }]
        )
        .is_err()
    );
    assert!(
        optimizer_step_many_hetero(
            &ctx,
            &[
                ManyHeteroItem { p: b0.raw(), g: b2.raw(), s0: Some(b1.raw()), s1: None, n: 4, update: sgd },
                ManyHeteroItem { p: b3.raw(), g: b0.raw(), s0: Some(b2.raw()), s1: None, n: 4, update: sgd },
            ]
        )
        .is_err()
    );

    // unscale_check_and_norm_many: reject write/write & read/write overlaps; allow duplicate read-only x.
    assert!(
        unscale_check_and_norm_many(&ctx, &[(b0.raw(), 4), (b0.raw(), 4)], 1.0, true, None, sc0.raw())
            .is_err()
    );
    assert!(
        unscale_check_and_norm_many(&ctx, &[(b0.raw(), 4)], 1.0, true, Some(b0.raw()), sc0.raw()).is_err()
    );
    assert!(
        unscale_check_and_norm_many(&ctx, &[(b0.raw(), 4)], 1.0, false, Some(sc0.raw()), sc0.raw()).is_err()
    );
    assert!(unscale_check_and_norm_many(&ctx, &[(b0.raw(), 4)], 1.0, false, None, b0.raw()).is_err());
    let part2 = ctx.alloc(16).unwrap();
    unscale_check_and_norm_many(&ctx, &[(b0.raw(), 4), (b0.raw(), 4)], 1.0, false, None, part2.raw())
        .unwrap();

    // reduce_scaled_norm / reduce_scaled_norm_clip / scale_many / unscale_check_many.
    assert!(reduce_scaled_norm(&ctx, sc0.raw(), 1, sc0.raw()).is_err());
    assert!(reduce_scaled_norm_clip(&ctx, sc0.raw(), 1, 1.0, sc0.raw(), sc1.raw(), sc2.raw()).is_err());
    assert!(reduce_scaled_norm_clip(&ctx, sc0.raw(), 1, 1.0, sc1.raw(), sc1.raw(), sc2.raw()).is_err());
    assert!(reduce_scaled_norm_clip(&ctx, sc0.raw(), 1, 1.0, sc1.raw(), sc2.raw(), sc2.raw()).is_err());
    assert!(scale_many(&ctx, &[(b0.raw(), 4), (b0.raw(), 4)], sc1.raw(), sc2.raw()).is_err());
    assert!(scale_many(&ctx, &[(b0.raw(), 4)], b0.raw(), sc2.raw()).is_err());
    // Read-only f1 == f2 is valid.
    scale_many(&ctx, &[(b0.raw(), 4)], sc1.raw(), sc1.raw()).unwrap();
    assert!(unscale_check_many(&ctx, &[(b0.raw(), 4), (b0.raw(), 4)], 1.0, fl.raw()).is_err());
    assert!(unscale_check_many(&ctx, &[(b0.raw(), 4)], 1.0, b0.raw()).is_err());

    // Execute every `(write_unscaled, has_flag, vec4)` variant of `unscale_check_and_norm_many`
    // across normal, all-zero, and non-finite inputs to verify uniform WGSL compilation + execution.
    for write_unscaled in [false, true] {
        for has_flag in [false, true] {
            for (vals, want_zero, want_nf) in [
                (vec![1.0f32, -2.0, 3.0, -4.0], false, false),
                (vec![0.0f32; 7], true, false),
                (vec![1.0f32, f32::NAN, 2.0, 3.0, 4.0], false, true),
                (vec![1.0f32, f32::INFINITY, 2.0, 3.0], false, true),
            ] {
                let bx = upload_f32(&ctx, &vals);
                let flag_b = upload_u32(&ctx, &[0u32]);
                let pt = ctx.alloc(8).unwrap();
                unscale_check_and_norm_many(
                    &ctx,
                    &[(bx.raw(), vals.len())],
                    0.5,
                    write_unscaled,
                    has_flag.then_some(flag_b.raw()),
                    pt.raw(),
                )
                .unwrap();
                let pv = read_f32(&ctx, pt.raw(), 2);
                if want_nf {
                    assert!(
                        !pv[0].is_finite() && !pv[1].is_finite(),
                        "expected non-finite partial, got {pv:?}"
                    );
                    if has_flag {
                        assert_eq!(read_u32(&ctx, flag_b.raw(), 1)[0], 1);
                    }
                } else if want_zero {
                    assert_eq!(pv, [0.0, 0.0]);
                } else {
                    assert!(pv[0] > 0.0 && pv[1] > 0.0);
                }
            }
        }
    }
    assert_registered(&ctx, "optim_alias_and_uniformity");
}

#[test]
fn webgpu_8buf_and_4buf_storage_slot_fallbacks_and_no_f16() {
    // 1. 8-buffer WebGPU fallback cap (exercises J<=2 AdamW/SGD-mom, J<=4 EMA/SGD-nomom, J<=6/7 norm/scale).
    {
        let _cap = SlotsCapGuard::set(8);
        let Some((dev, ctx)) = private_dev() else { return };
        let (live_c, ema_c, grps_c, ps_c) = build_llrd_model(Device::Cpu, 6, 7300);
        let (live_g, ema_g, grps_g, ps_g) = build_llrd_model(dev, 6, 7300);
        let (mut oc, mut og) = (AdamW::new(grps_c).unwrap(), AdamW::new(grps_g).unwrap());
        let (mut ec, mut eg) =
            (ModelEma::new(ema_c, &live_c).unwrap(), ModelEma::new(ema_g, &live_g).unwrap());
        let mut acc_c = GradAccumulator::new(&ps_c);
        let mut acc_g = GradAccumulator::new(&ps_g);

        let mut rng = Rng::seed(7301);
        let (mut gc, mut gg) = (Grads::default(), Grads::default());
        for (pc, pg) in ps_c.iter().zip(&ps_g) {
            let h = Tensor::randn(pc.dims(), 0.0, 4096.0, &mut rng);
            gg.insert(pg, to_dev(&h, dev, DType::F32));
            gc.insert(pc, h);
        }
        acc_c.add_owned(gc).unwrap();
        acc_g.add_owned(gg).unwrap();
        let inv = 1.0f32 / 65536.0;
        assert!(acc_c.unscale_clip(inv, 0.5).unwrap());

        let (_, ops) = trace_ops(&ctx, || {
            let plan = acc_g.unscale_clip_device_prepare(inv, 0.5).unwrap().unwrap();
            let dl = folo_gpu::download_deferred(&ctx, plan.finite_scalar()).unwrap();
            plan.apply().unwrap();
            ctx.flush();
            assert!(dl.finish().unwrap().item::<f32>().unwrap().is_finite());
            og.step(&acc_g).unwrap();
            eg.update(&live_g).unwrap();
        });
        oc.step(&acc_c).unwrap();
        ec.update(&live_c).unwrap();

        // Verify EVERY dispatched multi-tensor kernel stayed within <= 8 storage buffers!
        for op in &ops {
            let j = parse_spec_u32(&op.spec, "J").unwrap_or(0);
            match op.name {
                "optim_many_hetero" | "optim_many" => {
                    let ns = parse_spec_u32(&op.spec, "NS").unwrap_or(0);
                    assert!(j * (2 + ns) <= 8, "exceeded 8 storage bufs: {} {}", op.name, op.spec);
                }
                "ema_update_many" => assert!(j * 2 <= 8, "EMA exceeded 8 bufs: {}", op.spec),
                "unscale_check_and_norm_many" => {
                    let extra = 1 + u32::from(op.spec.contains("HAS_FLAG=1"));
                    assert!(j + extra <= 8, "unscale_norm exceeded 8 bufs: {}", op.spec);
                }
                "scale_many" => assert!(j + 2 <= 8, "scale_many exceeded 8 bufs: {}", op.spec),
                _ => {}
            }
        }
        for (i, (pc, pg)) in ps_c.iter().zip(&ps_g).enumerate() {
            assert_close(pg, pc, 1e-5, 1e-5, &format!("8buf AdamW[{i}]"));
        }
        for ((_, c), (_, g)) in ec.module().0.iter().zip(&eg.module().0) {
            assert_close(g, c, 1e-5, 1e-5, "8buf EMA");
        }
        assert_registered(&ctx, "8buf_webgpu");
    }

    // 2. 4-buffer fallback (j_max < 2 for AdamW -> single-tensor `optim` fallback).
    {
        let _cap = SlotsCapGuard::set(4);
        let Some((dev, ctx)) = private_dev() else { return };
        let (_, _, grps_c, ps_c) = build_llrd_model(Device::Cpu, 3, 7310);
        let (_, _, grps_g, ps_g) = build_llrd_model(dev, 3, 7310);
        let (mut oc, mut og) = (AdamW::new(grps_c).unwrap(), AdamW::new(grps_g).unwrap());
        let mut rng = Rng::seed(7311);
        let (mut gc, mut gg) = (Grads::default(), Grads::default());
        for (pc, pg) in ps_c.iter().zip(&ps_g) {
            let h = Tensor::randn(pc.dims(), 0.0, 0.2, &mut rng);
            gg.insert(pg, to_dev(&h, dev, DType::F32));
            gc.insert(pc, h);
        }
        oc.step(&gc).unwrap();
        let (_, ops) = trace_ops(&ctx, || og.step(&gg).unwrap());
        assert!(
            ops.iter().all(|o| o.name == "optim"),
            "expected single-tensor fallback at 4 slots, got {:?}",
            op_names(&ops)
        );
        for (i, (pc, pg)) in ps_c.iter().zip(&ps_g).enumerate() {
            assert_close(pg, pc, 1e-5, 1e-5, &format!("4buf AdamW[{i}]"));
        }
        assert_registered(&ctx, "4buf_fallback");
    }

    // 3. `!shader_f16` context runs all new fused kernels cleanly.
    {
        let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let Some((dev, ctx)) = private_no_f16_dev() else { return };
        assert!(!ctx.caps().shader_f16);
        let (live_c, ema_c, grps_c, ps_c) = build_llrd_model(Device::Cpu, 4, 7320);
        let (live_g, ema_g, grps_g, ps_g) = build_llrd_model(dev, 4, 7320);
        let (mut oc, mut og) = (AdamW::new(grps_c).unwrap(), AdamW::new(grps_g).unwrap());
        let (mut ec, mut eg) =
            (ModelEma::new(ema_c, &live_c).unwrap(), ModelEma::new(ema_g, &live_g).unwrap());
        let mut acc_c = GradAccumulator::new(&ps_c);
        let mut acc_g = GradAccumulator::new(&ps_g);
        let mut rng = Rng::seed(7321);
        let (mut gc, mut gg) = (Grads::default(), Grads::default());
        for (pc, pg) in ps_c.iter().zip(&ps_g) {
            let h = Tensor::randn(pc.dims(), 0.0, 2048.0, &mut rng);
            gg.insert(pg, to_dev(&h, dev, DType::F32));
            gc.insert(pc, h);
        }
        acc_c.add_owned(gc).unwrap();
        acc_g.add_owned(gg).unwrap();
        let inv = 1.0f32 / 65536.0;
        assert!(acc_c.unscale_clip(inv, 1.0).unwrap());
        assert!(acc_g.unscale_clip(inv, 1.0).unwrap());
        oc.step(&acc_c).unwrap();
        og.step(&acc_g).unwrap();
        ec.update(&live_c).unwrap();
        eg.update(&live_g).unwrap();
        for (i, (pc, pg)) in ps_c.iter().zip(&ps_g).enumerate() {
            assert_close(pg, pc, 1e-5, 1e-5, &format!("no_f16 AdamW[{i}]"));
        }
        for ((_, c), (_, g)) in ec.module().0.iter().zip(&eg.module().0) {
            assert_close(g, c, 1e-5, 1e-5, "no_f16 EMA");
        }
        // Also exercise raw `optimizer_step_many_hetero` directly on `!shader_f16`.
        let p_b = upload_f32(&ctx, &[1.0, 2.0, 3.0, 4.0]);
        let g_b = upload_f32(&ctx, &[0.5, -0.5, 0.25, -0.25]);
        let p2_b = upload_f32(&ctx, &[2.0, 3.0, 4.0]);
        let g2_b = upload_f32(&ctx, &[0.1, 0.2, 0.3]);
        optimizer_step_many_hetero(
            &ctx,
            &[
                ManyHeteroItem {
                    p: p_b.raw(),
                    g: g_b.raw(),
                    s0: None,
                    s1: None,
                    n: 4,
                    update: OptimUpdate::Sgd { lr: 0.1, momentum: 0.0, weight_decay: 0.01, nesterov: false },
                },
                ManyHeteroItem {
                    p: p2_b.raw(),
                    g: g2_b.raw(),
                    s0: None,
                    s1: None,
                    n: 3,
                    update: OptimUpdate::Sgd { lr: 0.05, momentum: 0.0, weight_decay: 0.0, nesterov: false },
                },
            ],
        )
        .unwrap();
        assert_registered(&ctx, "no_f16_optim_fused");
    }
}
