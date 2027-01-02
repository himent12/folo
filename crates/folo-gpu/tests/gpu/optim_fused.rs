//! Integration tests for fused AMP unscale+norm, heterogeneous LLRD multi-tensor AdamW/SGD,
//! high-packing EMA updates, 8-buffer / 4-buffer WebGPU fallback, and `!shader_f16` compatibility.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Grads, Tensor, with_no_grad};
use folo_gpu::GpuContext;
use folo_gpu::kernels::optim::{
    EMA_MAX_PAIRS, HETERO_ADAMW_MAX_J, HETERO_ADAMW_PER_BC2_MAX_J, HETERO_SGD_MAX_J, ManyHeteroItem,
    OptimUpdate, ema_update_many, ema_update_many_capped, norm_partials_len, optimizer_step_many_hetero,
    reduce_scaled_norm, reduce_scaled_norm_clip, scale_many, unscale_check_and_norm_many, unscale_check_many,
};
use folo_nn::optim::{AdamW, GradAccumulator, GradSource, Optimizer, ParamGroup, Sgd, global_grad_norm};
use folo_nn::{GradScaler, ModelEma, Module, ScaleUpdate, TensorKind};

use crate::*;

struct FlatVecModel(Vec<(String, Tensor)>);
impl Module for FlatVecModel {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        self.0.iter().for_each(|(n, t)| f(n, t, TensorKind::Parameter));
    }
}

fn up_pod<T: bytemuck::Pod>(ctx: &GpuContext, v: &[T]) -> folo_gpu::GpuBuffer {
    if v.is_empty() { ctx.alloc(4).unwrap() } else { ctx.upload(bytemuck::cast_slice(v)).unwrap() }
}
fn rd_pod<T: bytemuck::Pod>(ctx: &GpuContext, b: &wgpu::Buffer, n: usize) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    bytemuck::cast_slice(&ctx.read(b, 0, (n * std::mem::size_of::<T>()) as u64).unwrap()).to_vec()
}
fn spec_u32(spec: &str, key: &str) -> u32 {
    spec.split_whitespace().find_map(|t| t.strip_prefix(&format!("{key}="))?.parse().ok()).unwrap_or(0)
}
fn exp_dispatches(ts: &[&Tensor], j: usize) -> usize {
    let al = ts.iter().filter(|t| t.numel() > 0 && t.numel().is_multiple_of(4)).count();
    let un = ts.iter().filter(|t| t.numel() > 0 && !t.numel().is_multiple_of(4)).count();
    if j < 2 { al + un } else { al.div_ceil(j) + un.div_ceil(j) }
}

fn build_llrd(
    dev: Device,
    depths: usize,
    seed: u64,
) -> (FlatVecModel, FlatVecModel, Vec<ParamGroup>, Vec<Tensor>) {
    let (mut rng, mut live, mut ema, mut groups, mut all) = (Rng::seed(seed), vec![], vec![], vec![], vec![]);
    with_no_grad(|| {
        for d in 0..depths {
            let lr = 1e-3 * 0.8_f64.powi(d as i32);
            let (mut gd, mut gn) = (vec![], vec![]);
            let shapes: [&[usize]; 3] = [
                &[8, 4, 3, 3],
                if d % 5 == 0 { &[17] } else { &[32] },
                if d % 7 == 0 { &[3] } else { &[16] },
            ];
            for (k, &sh) in shapes.iter().enumerate() {
                let (nm, h, he) = (
                    format!("d{d}.p{k}"),
                    Tensor::randn(sh, 0.0, 0.3, &mut rng),
                    Tensor::randn(sh, 0.0, 0.3, &mut rng),
                );
                let t = if dev.is_cpu() { cpu_leaf(&h) } else { leaf(&h, dev, DType::F32) };
                let te = if dev.is_cpu() { he } else { to_dev(&he, dev, DType::F32) };
                live.push((nm.clone(), t.clone()));
                ema.push((nm.clone(), te));
                all.push(t.clone());
                if k == 0 {
                    gd.push((nm, t));
                } else {
                    gn.push((nm, t));
                }
            }
            groups.push(ParamGroup::new(format!("decay.{d}"), gd).lr(lr).momentum(0.9).weight_decay(0.05));
            groups.push(ParamGroup::new(format!("nod.{d}"), gn).lr(lr).momentum(0.9).weight_decay(0.0));
        }
    });
    (FlatVecModel(live), FlatVecModel(ema), groups, all)
}

fn assert_llrd_close(
    pc: &[Tensor],
    pg: &[Tensor],
    em: Option<(&ModelEma<FlatVecModel>, &ModelEma<FlatVecModel>)>,
    tag: &str,
) {
    pc.iter().zip(pg).for_each(|(c, g)| close(g, c, 1e-5, tag));
    if let Some((ec, eg)) = em {
        ec.module().0.iter().zip(&eg.module().0).for_each(|((_, c), (_, g))| close(g, c, 1e-5, tag));
    }
}

fn fill_grads(pc: &[Tensor], pg: &[Tensor], dev: Device, std: f32, rng: &mut Rng) -> (Grads, Grads) {
    let (mut gc, mut gg) = (Grads::default(), Grads::default());
    for (c, g) in pc.iter().zip(pg) {
        let h = Tensor::randn(c.dims(), 0.0, std, rng);
        gg.insert(g, to_dev(&h, dev, DType::F32));
        gc.insert(c, h);
    }
    (gc, gg)
}

#[test]
fn hetero_llrd_adamw_sgd_and_ema_packed_match_cpu() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    let slots = ctx.caps().max_storage_buffers as usize;
    let ema_j = EMA_MAX_PAIRS.min(slots / 2);

    // 1. 26 LLRD depths (78 tensors, 52 groups) AdamW + ModelEma (uniform + mixed param_steps).
    let ((lc, ec, gcg, pc), (lg, eg, ggg, pg)) =
        (build_llrd(Device::Cpu, 26, 7001), build_llrd(dev, 26, 7001));
    let (mut oc, mut og) = (AdamW::new(gcg).unwrap(), AdamW::new(ggg).unwrap());
    let (mut emc, mut emg) = (ModelEma::new(ec, &lc).unwrap(), ModelEma::new(eg, &lg).unwrap());
    let want_ema = exp_dispatches(&pg.iter().collect::<Vec<_>>(), ema_j);
    let mut rng = Rng::seed(7002);
    for step in 0..4 {
        let (mut gc, mut gg, mut active) = (Grads::default(), Grads::default(), vec![]);
        for (i, (c, g)) in pc.iter().zip(&pg).enumerate() {
            if step == 0 && i < 20 {
                continue;
            }
            let h = Tensor::randn(c.dims(), 0.0, 0.25, &mut rng);
            gg.insert(g, to_dev(&h, dev, DType::F32));
            gc.insert(c, h);
            active.push(g);
        }
        let j = (if step == 0 { HETERO_ADAMW_MAX_J } else { HETERO_ADAMW_PER_BC2_MAX_J }).min(slots / 4);
        let (wo, nmo) = (exp_dispatches(&active, j), if j >= 2 { "optim_many_hetero" } else { "optim" });
        oc.step(&gc).unwrap();
        let (_, opso) = trace_ops(&ctx, || og.step(&gg).unwrap());
        assert!(opso.iter().all(|o| o.name == nmo) && opso.len() == wo);
        emc.update(&lc).unwrap();
        let (_, opse) = trace_ops(&ctx, || emg.update(&lg).unwrap());
        let nme = if ema_j >= 2 { "ema_update_many" } else { "optim" };
        assert!(opse.iter().all(|o| o.name == nme) && opse.len() == want_ema);
    }
    assert_llrd_close(&pc, &pg, Some((&emc, &emg)), "26-LLRD AdamW");

    // 2. Heterogeneous LLRD SGD (coupled/decoupled/cautious-wd × mom/Nesterov).
    for (dec, cwd, mom, nes) in [
        (false, false, 0.0, false),
        (false, false, 0.9, true),
        (true, false, 0.0, false),
        (true, false, 0.85, true),
        (true, true, 0.9, true),
    ] {
        let ((_, _, mut grc, pc), (_, _, mut grg, pg)) =
            (build_llrd(Device::Cpu, 14, 7100), build_llrd(dev, 14, 7100));
        for g in grc.iter_mut().chain(grg.iter_mut()) {
            (g.momentum, g.base_momentum, g.nesterov, g.decoupled_wd, g.cautious_wd) =
                (mom, mom, nes, dec, cwd);
        }
        let (mut oc, mut og) = (Sgd::new(grc).unwrap(), Sgd::new(grg).unwrap());
        let j = HETERO_SGD_MAX_J.min(slots / (2 + usize::from(mom != 0.0)));
        let (want, nm) = (
            exp_dispatches(&pg.iter().collect::<Vec<_>>(), j),
            if j >= 2 { "optim_many_hetero" } else { "optim" },
        );
        for _ in 0..3 {
            let (gc, gg) = fill_grads(&pc, &pg, dev, 0.25, &mut rng);
            oc.step(&gc).unwrap();
            let (_, ops) = trace_ops(&ctx, || og.step(&gg).unwrap());
            assert!(ops.iter().all(|o| o.name == nm) && ops.len() == want);
        }
        assert_llrd_close(&pc, &pg, None, "LLRD SGD");
    }

    // 3. Direct ema_update_many + ema_update_many_capped across > EMA_MAX_PAIRS tensors.
    let lens: Vec<usize> = (0..45).map(|i| [0, 3, 259, 512, 1028][i % 5]).collect();
    let mut ec: Vec<Vec<f32>> =
        lens.iter().map(|&n| (0..n).map(|k| ((k % 13) as f32 - 6.0) * 0.25).collect()).collect();
    let sc: Vec<Vec<f32>> =
        lens.iter().map(|&n| (0..n).map(|k| ((k % 11) as f32 - 5.0) * 0.3).collect()).collect();
    let (eb, sb): (Vec<_>, Vec<_>) =
        (ec.iter().map(|v| up_pod(&ctx, v)).collect(), sc.iter().map(|v| up_pod(&ctx, v)).collect());
    let pairs: Vec<_> = eb.iter().zip(&sb).zip(&lens).map(|((e, s), &n)| (e.raw(), s.raw(), n)).collect();
    let wcnt = |j: usize| if j < 2 { 36 } else { 18usize.div_ceil(j) * 2 };
    let (_, ops30) = trace_ops(&ctx, || ema_update_many(&ctx, &pairs, 0.999, 0.001).unwrap());
    assert!(
        ops30.iter().all(|o| o.name == if ema_j >= 2 { "ema_update_many" } else { "optim" })
            && ops30.len() == wcnt(ema_j)
    );
    ec.iter_mut()
        .zip(&sc)
        .for_each(|(e, s)| e.iter_mut().zip(s).for_each(|(ev, &sv)| *ev = *ev * 0.999 + sv * 0.001));
    eb.iter()
        .zip(&ec)
        .zip(&lens)
        .for_each(|((b, w), &n)| assert_slice_close(&rd_pod::<f32>(&ctx, b.raw(), n), w, 1e-6, 1e-6, "ema"));
    let (_, ops16) = trace_ops(&ctx, || {
        ema_update_many_capped(&ctx, &pairs, 0.999, 0.001, 16.min(EMA_MAX_PAIRS)).unwrap()
    });
    assert_eq!(ops16.len(), wcnt(16.min(EMA_MAX_PAIRS).min(slots / 2)));
    assert_registered(&ctx, "hetero_llrd");
}

#[test]
fn fused_unscale_norm_clip_edges_and_grad_scaler_parity() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };

    // 1. Multi-stage (> 1024 partials) unscale_check_and_norm_many + reduce_scaled_norm[_clip].
    let (lens, mut rng, inv) = ([262_144usize, 1028, 259, 17, 0, 3], Rng::seed(7200), 1.0f32 / 65536.0);
    let np = norm_partials_len(&lens);
    assert!(np > 1024);
    let host: Vec<Vec<f32>> = lens
        .iter()
        .map(|&n| if n == 0 { vec![] } else { f32s(&Tensor::randn([n], 0.0, 200.0, &mut rng)) })
        .collect();
    let bufs: Vec<_> = host.iter().map(|v| up_pod(&ctx, v)).collect();
    let xs: Vec<_> = bufs.iter().zip(&lens).map(|(b, &n)| (b.raw(), n)).collect();
    let (part, flag, oss) =
        (ctx.alloc((np * 8) as u64).unwrap(), up_pod(&ctx, &[0u32]), ctx.alloc(8).unwrap());
    let (ofin, of1, of2) = (ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap());
    let (_, ops) = trace_ops(&ctx, || {
        unscale_check_and_norm_many(&ctx, &xs, inv, true, Some(flag.raw()), part.raw()).unwrap();
        reduce_scaled_norm(&ctx, part.raw(), np, oss.raw()).unwrap();
        reduce_scaled_norm_clip(&ctx, part.raw(), np, 10.0, ofin.raw(), of1.raw(), of2.raw()).unwrap();
    });
    let ns = op_names(&ops);
    assert!(
        ["unscale_check_and_norm_many", "norm_scaled_part", "norm_scaled_clip"]
            .iter()
            .all(|k| ns.contains(k))
    );
    assert_eq!(rd_pod::<u32>(&ctx, flag.raw(), 1)[0], 0);
    let ss: Vec<f32> = rd_pod(&ctx, oss.raw(), 2);
    let gn = (ss[0] as f64) * (ss[1] as f64).sqrt();
    let cn = host.iter().flatten().map(|&x| ((x * inv) as f64).powi(2)).sum::<f64>().sqrt();
    assert!((gn - cn).abs() / cn.max(1e-12) < 1e-5);
    assert!(
        rd_pod::<f32>(&ctx, ofin.raw(), 1)[0].is_finite()
            && rd_pod::<f32>(&ctx, of1.raw(), 1)[0] == 1.0
            && rd_pod::<f32>(&ctx, of2.raw(), 1)[0] == 1.0
    );
    for ((b, orig), &n) in bufs.iter().zip(&host).zip(&lens) {
        let want: Vec<f32> = orig.iter().map(|&v| v * inv).collect();
        assert_slice_close(&rd_pod::<f32>(&ctx, b.raw(), n), &want, 0.0, 0.0, "unscaled");
    }

    // 2. Extreme IEEE-754 values + scale_many bit preservation.
    let (sub, min_n) = (f32::from_bits(1), f32::MIN_POSITIVE);
    for (tag, vals, fac, fin, ef, en) in [
        ("f32_max", vec![f32::MAX; 8], 1.0f32, true, 0u32, Some(f32::MAX as f64 * (8.0f64).sqrt())),
        ("min_pos", vec![min_n; 16], 1.0, true, 0, Some(min_n as f64 * 4.0)),
        ("zeros", vec![0.0, -0.0, 0.0, -0.0, 0.0], 0.5, true, 0, Some(0.0)),
        ("nan", vec![1.0, f32::NAN, 2.0, 3.0], 0.5, false, 1, None),
        ("pos_inf", vec![1.0, f32::INFINITY, 2.0, 3.0], 0.5, false, 1, Some(f64::INFINITY)),
        ("nan>inf", vec![f32::INFINITY, f32::NAN, 1.0, 2.0], 1.0, false, 1, None),
        ("mul_ovf", vec![1e38, 1.0, 2.0, 3.0], 10.0, false, 1, Some(f64::INFINITY)),
    ] {
        let (bx, fl, pt, ssb) =
            (up_pod(&ctx, &vals), up_pod(&ctx, &[0u32]), ctx.alloc(8).unwrap(), ctx.alloc(8).unwrap());
        let (fnb, f1b, f2b) = (ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap());
        unscale_check_and_norm_many(&ctx, &[(bx.raw(), vals.len())], fac, true, Some(fl.raw()), pt.raw())
            .unwrap();
        reduce_scaled_norm(&ctx, pt.raw(), 1, ssb.raw()).unwrap();
        reduce_scaled_norm_clip(&ctx, pt.raw(), 1, 1.0, fnb.raw(), f1b.raw(), f2b.raw()).unwrap();
        let (fv, sv) = (rd_pod::<f32>(&ctx, fnb.raw(), 1)[0], rd_pod::<f32>(&ctx, ssb.raw(), 2));
        assert_eq!((rd_pod::<u32>(&ctx, fl.raw(), 1)[0], fv.is_finite()), (ef, fin), "{tag}");
        match en {
            None => assert!(sv[0].is_nan() && fv.is_nan(), "{tag}"),
            Some(w) if w.is_infinite() => assert!(sv[0].is_infinite(), "{tag}"),
            Some(0.0) => assert_eq!(sv, [0.0, 0.0], "{tag}"),
            Some(w) => assert!(((sv[0] as f64 * (sv[1] as f64).sqrt()) - w).abs() / w < 1e-5, "{tag}"),
        }
        if !fin {
            assert_eq!(
                (rd_pod::<f32>(&ctx, f1b.raw(), 1)[0], rd_pod::<f32>(&ctx, f2b.raw(), 1)[0]),
                (1.0, 1.0)
            );
        } else if tag == "f32_max" {
            scale_many(&ctx, &[(bx.raw(), vals.len())], f1b.raw(), f2b.raw()).unwrap();
            let cn = rd_pod::<f32>(&ctx, bx.raw(), vals.len())
                .iter()
                .map(|&v| (v as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!((cn - 1.0).abs() < 1e-5);
        }
    }
    let spec = [-0.0f32, 0.0, sub, -sub, 1.5, -2.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let (bs, b1) = (up_pod(&ctx, &spec), up_pod(&ctx, &[1.0f32]));
    scale_many(&ctx, &[(bs.raw(), spec.len())], b1.raw(), b1.raw()).unwrap();
    for (&g, &w) in rd_pod::<f32>(&ctx, bs.raw(), spec.len()).iter().zip(&spec) {
        assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()));
    }

    // 3. GradAccumulator + GradScaler Inf backoff, subnormal global_grad_norm, extreme clipping, merge_scaled NaN/Inf.
    let (p0, p1) =
        (leaf(&Tensor::ones([16, 4]), dev, DType::F32), leaf(&Tensor::ones([17]), dev, DType::F32));
    let (mut acc, mut scaler, mut ginf) =
        (GradAccumulator::new(&[p0.clone(), p1.clone()]), GradScaler::new(), Grads::default());
    ginf.insert(&p0, full_on([16, 4], 3.0, DType::F32, dev));
    let mut h1 = vec![2.0f32; 17];
    h1[9] = f32::INFINITY;
    ginf.insert(&p1, gpu_vec(h1, [17], dev, DType::F32));
    acc.add_owned(ginf).unwrap();
    let plan = acc.unscale_clip_device_prepare(1.0, 1.0).unwrap().unwrap();
    let dl = folo_gpu::download_deferred(&ctx, plan.finite_scalar()).unwrap();
    plan.apply().unwrap();
    ctx.flush();
    assert!(
        !dl.finish().unwrap().item::<f32>().unwrap().is_finite()
            && scaler.update(true) == ScaleUpdate::BackedOff
    );
    assert_slice_close(&f32s(acc.grad(&p0).unwrap()), &[3.0; 64], 0.0, 0.0, "inf keeps finite");

    for x in [sub, f32::from_bits(0x0040_0000), min_n] {
        let mut gsub = Grads::default();
        gsub.insert(&p0, gpu_vec(vec![x; 64], [16, 4], dev, DType::F32));
        let (gn, w) = (global_grad_norm(std::slice::from_ref(&p0), &gsub).unwrap(), x as f64 * 8.0);
        assert!((gn - w).abs() / w < 1e-5);
    }
    for (gvals, mn) in [
        (vec![1e38f32; 8], 1e-30f64),
        (vec![1e38, 1e-5, -1e38, -1e-5, 1e38, 1e-5, -1e38, -1e-5], 1e30),
        (vec![1e-20; 8], 1e-22),
    ] {
        let (pc, pg) = (Tensor::ones([8]).requires_grad_(), leaf(&Tensor::ones([8]), dev, DType::F32));
        let (mut ac, mut ag, mut gc, mut gg) = (
            GradAccumulator::new(std::slice::from_ref(&pc)),
            GradAccumulator::new(std::slice::from_ref(&pg)),
            Grads::default(),
            Grads::default(),
        );
        gc.insert(&pc, Tensor::from_slice(&gvals, [8]).unwrap());
        gg.insert(&pg, gpu_vec(gvals, [8], dev, DType::F32));
        ac.add_owned(gc).unwrap();
        ag.add_owned(gg).unwrap();
        assert!(ac.unscale_clip(1.0, mn).unwrap() && ag.unscale_clip(1.0, mn).unwrap());
        for (&g, &w) in f32s(ag.grad(&pg).unwrap()).iter().zip(&f32s(ac.grad(&pc).unwrap())) {
            assert!((g - w).abs() <= w.abs() * 1e-5 + f32::MIN_POSITIVE);
        }
    }
    for (by, is_nan) in [(f32::NAN, true), (f32::INFINITY, false)] {
        let (pt, ssb, fnb, f1b, f2b) = (
            up_pod(&ctx, &[1.0f32, by, 2.0, 4.0]),
            ctx.alloc(8).unwrap(),
            ctx.alloc(4).unwrap(),
            ctx.alloc(4).unwrap(),
            ctx.alloc(4).unwrap(),
        );
        reduce_scaled_norm(&ctx, pt.raw(), 2, ssb.raw()).unwrap();
        reduce_scaled_norm_clip(&ctx, pt.raw(), 2, 1.0, fnb.raw(), f1b.raw(), f2b.raw()).unwrap();
        let (sv, fv) = (rd_pod::<f32>(&ctx, ssb.raw(), 2), rd_pod::<f32>(&ctx, fnb.raw(), 1)[0]);
        assert!(if is_nan { sv[0].is_nan() && fv.is_nan() } else { sv[0].is_infinite() && fv.is_infinite() });
        assert_eq!((rd_pod::<f32>(&ctx, f1b.raw(), 1)[0], rd_pod::<f32>(&ctx, f2b.raw(), 1)[0]), (1.0, 1.0));
    }
    assert_registered(&ctx, "fused_unscale_norm_clip");
}

#[test]
fn optim_aliasing_uniformity_slot_fallbacks_and_no_f16() {
    {
        let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let Some((_, ctx)) = private_dev() else { return };
        let [b0, b1, b2, b3] =
            [[1.0f32, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]
                .map(|v| up_pod(&ctx, &v));
        let (sc0, sc1, sc2, fl) = (
            up_pod(&ctx, &[1.0f32, 1.0]),
            up_pod(&ctx, &[1.0f32]),
            up_pod(&ctx, &[1.0f32]),
            up_pod(&ctx, &[0u32]),
        );
        let sgd = OptimUpdate::Sgd { lr: 0.1, momentum: 0.9, weight_decay: 0.0, nesterov: false };
        let item = |p, g, s0| ManyHeteroItem { p, g, s0: Some(s0), s1: None, n: 4, update: sgd };
        for r in [
            ema_update_many(&ctx, &[(b0.raw(), b0.raw(), 4)], 0.9, 0.1),
            ema_update_many_capped(&ctx, &[(b0.raw(), b1.raw(), 4), (b1.raw(), b2.raw(), 4)], 0.9, 0.1, 4),
            optimizer_step_many_hetero(&ctx, &[item(b0.raw(), b0.raw(), b1.raw())]),
            optimizer_step_many_hetero(
                &ctx,
                &[item(b0.raw(), b2.raw(), b1.raw()), item(b3.raw(), b0.raw(), b2.raw())],
            ),
            unscale_check_and_norm_many(&ctx, &[(b0.raw(), 4), (b0.raw(), 4)], 1.0, true, None, sc0.raw()),
            unscale_check_and_norm_many(&ctx, &[(b0.raw(), 4)], 1.0, false, Some(sc0.raw()), sc0.raw()),
            reduce_scaled_norm(&ctx, sc0.raw(), 1, sc0.raw()),
            reduce_scaled_norm_clip(&ctx, sc0.raw(), 1, 1.0, sc1.raw(), sc1.raw(), sc2.raw()),
            scale_many(&ctx, &[(b0.raw(), 4), (b0.raw(), 4)], sc1.raw(), sc2.raw()),
            unscale_check_many(&ctx, &[(b0.raw(), 4), (b0.raw(), 4)], 1.0, fl.raw()),
        ] {
            assert!(r.is_err());
        }
        let part2 = ctx.alloc(16).unwrap();
        unscale_check_and_norm_many(&ctx, &[(b0.raw(), 4), (b0.raw(), 4)], 1.0, false, None, part2.raw())
            .unwrap();
        scale_many(&ctx, &[(b0.raw(), 4)], sc1.raw(), sc1.raw()).unwrap();

        for (wu, hf) in [(false, true), (true, true)] {
            for (vals, zero, nf) in [
                (&[1.0f32, -2.0, 3.0, -4.0][..], false, false),
                (&[0.0; 7], true, false),
                (&[1.0, f32::NAN, 2.0, 3.0, 4.0], false, true),
            ] {
                let (bx, fb, pt) = (up_pod(&ctx, vals), up_pod(&ctx, &[0u32]), ctx.alloc(8).unwrap());
                unscale_check_and_norm_many(
                    &ctx,
                    &[(bx.raw(), vals.len())],
                    0.5,
                    wu,
                    hf.then_some(fb.raw()),
                    pt.raw(),
                )
                .unwrap();
                let pv: Vec<f32> = rd_pod(&ctx, pt.raw(), 2);
                if nf {
                    assert!(!pv[0].is_finite() && rd_pod::<u32>(&ctx, fb.raw(), 1)[0] == 1);
                } else if zero {
                    assert_eq!(pv, [0.0, 0.0]);
                } else {
                    assert!(pv[0] > 0.0 && pv[1] > 0.0);
                }
            }
        }
        assert_registered(&ctx, "optim_alias");
    }

    let run_amp =
        |dev: Device, ctx: &GpuContext, depths: usize, seed: u64, (gstd, mn, def): (f32, f64, bool)| {
            let ((lc, ec, grc, pc), (lg, eg, grg, pg)) =
                (build_llrd(Device::Cpu, depths, seed), build_llrd(dev, depths, seed));
            let (mut oc, mut og) = (AdamW::new(grc).unwrap(), AdamW::new(grg).unwrap());
            let (mut emc, mut emg) = (ModelEma::new(ec, &lc).unwrap(), ModelEma::new(eg, &lg).unwrap());
            let (mut ac, mut ag) = (GradAccumulator::new(&pc), GradAccumulator::new(&pg));
            let (gc, gg) = fill_grads(&pc, &pg, dev, gstd, &mut Rng::seed(seed + 1));
            ac.add_owned(gc).unwrap();
            ag.add_owned(gg).unwrap();
            let inv = 1.0 / 65536.0;
            assert!(ac.unscale_clip(inv, mn).unwrap());
            let (_, ops) = trace_ops(ctx, || {
                if def {
                    let p = ag.unscale_clip_device_prepare(inv, mn).unwrap().unwrap();
                    let dl = folo_gpu::download_deferred(ctx, p.finite_scalar()).unwrap();
                    p.apply().unwrap();
                    ctx.flush();
                    assert!(dl.finish().unwrap().item::<f32>().unwrap().is_finite());
                } else {
                    assert!(ag.unscale_clip(inv, mn).unwrap());
                }
                og.step(&ag).unwrap();
                emg.update(&lg).unwrap();
            });
            oc.step(&ac).unwrap();
            emc.update(&lc).unwrap();
            assert_llrd_close(&pc, &pg, Some((&emc, &emg)), "amp");
            ops
        };

    {
        let _lk = TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());
        let _cap = SlotsCapGuard::set(Some(8));
        let Some((dev, ctx)) = private_dev() else { return };
        for op in run_amp(dev, &ctx, 6, 7300, (4096.0, 0.5, true)) {
            let j = spec_u32(&op.spec, "J");
            match op.name {
                "optim_many_hetero" | "optim_many" => assert!(j * (2 + spec_u32(&op.spec, "NS")) <= 8),
                "ema_update_many" => assert!(j * 2 <= 8),
                "unscale_check_and_norm_many" => {
                    assert!(j + 1 + u32::from(op.spec.contains("HAS_FLAG=1")) <= 8)
                }
                "scale_many" => assert!(j + 2 <= 8),
                _ => {}
            }
        }
        assert_registered(&ctx, "8buf");
    }
    {
        let _lk = TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());
        let _cap = SlotsCapGuard::set(Some(4));
        let Some((dev, ctx)) = private_dev() else { return };
        let ((_, _, grc, pc), (_, _, grg, pg)) = (build_llrd(Device::Cpu, 3, 7310), build_llrd(dev, 3, 7310));
        let (mut oc, mut og) = (AdamW::new(grc).unwrap(), AdamW::new(grg).unwrap());
        let (gc, gg) = fill_grads(&pc, &pg, dev, 0.2, &mut Rng::seed(7311));
        oc.step(&gc).unwrap();
        let (_, ops) = trace_ops(&ctx, || og.step(&gg).unwrap());
        assert!(ops.iter().all(|o| o.name == "optim"));
        assert_llrd_close(&pc, &pg, None, "4buf");
        assert_registered(&ctx, "4buf");
    }
    {
        let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
        let Some((dev, ctx)) = private_no_f16_dev() else { return };
        let _ = run_amp(dev, &ctx, 4, 7320, (2048.0, 1.0, false));
        let [p1, g1, p2, g2] =
            [&[1.0f32, 2.0, 3.0, 4.0][..], &[0.5, -0.5, 0.25, -0.25], &[2.0, 3.0, 4.0], &[0.1, 0.2, 0.3]]
                .map(|v| up_pod(&ctx, v));
        let sgd = |lr, wd| OptimUpdate::Sgd { lr, momentum: 0.0, weight_decay: wd, nesterov: false };
        optimizer_step_many_hetero(
            &ctx,
            &[
                ManyHeteroItem { p: p1.raw(), g: g1.raw(), s0: None, s1: None, n: 4, update: sgd(0.1, 0.01) },
                ManyHeteroItem { p: p2.raw(), g: g2.raw(), s0: None, s1: None, n: 3, update: sgd(0.05, 0.0) },
            ],
        )
        .unwrap();
        assert_registered(&ctx, "no_f16_optim");
    }
}
