//! Paired GPU benchmark comparing legacy (unfused 2-pass norm + per-group LLRD AdamW + 16-pair EMA)
//! against fused Wave-2 (`unscale_check_and_norm_many` + early-exit `scale_many` + heterogeneous LLRD
//! `optimizer_step_many_hetero` + high-packing `ema_update_many`) on realistic ViT-detector layouts:
//! - `folo2-l + dinov2_s_reg4`: 505 tensors, 31.65M params, 14 LLRD depths (45 param groups)
//! - `folo2-l + dinov2_b_reg4`: 505 tensors, 96.33M params, 14 LLRD depths (45 param groups)
//! - `folo2-l + 26-LLRD ViT`:    805 tensors, 56.69M params, 26 LLRD depths (81 param groups)
//!
//! Each `pair_bench!` sample times the legacy arm first and the fused arm second (the order is not randomised), so
//! any order-dependent bias (clocks, caches) falls on the same arm every time.
//!
//! Run with: `cargo bench -p folo-gpu --bench optim_step`.

mod common;

use std::collections::BTreeMap;
use std::time::Instant;

use folo_core::backend::{NormReduce, OptimStep};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Grads, Tensor, no_grad};
use folo_gpu::GpuContext;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, ParamGroup};
use folo_nn::{ModelEma, Module, TensorKind};

struct FlatModel {
    named: Vec<(String, Tensor)>,
}

impl Module for FlatModel {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for (name, t) in &self.named {
            f(name, t, TensorKind::Parameter);
        }
    }
}

struct ModelLayout {
    label: &'static str,
    dim: usize,
    vit_blocks: usize,
    neck_head_extra_tensors: usize,
    neck_ch: usize,
}

const DINOV2_S_LAYOUT: ModelLayout = ModelLayout {
    label: "folo2-l + dinov2_s_reg4 (505t, ~31M, 14 LLRD)",
    dim: 384,
    vit_blocks: 12,
    neck_head_extra_tensors: 306,
    neck_ch: 96,
};

const DINOV2_B_LAYOUT: ModelLayout = ModelLayout {
    label: "folo2-l + dinov2_b_reg4 (505t, ~96M, 14 LLRD)",
    dim: 768,
    vit_blocks: 12,
    neck_head_extra_tensors: 306,
    neck_ch: 96,
};

const LLRD_26_LAYOUT: ModelLayout = ModelLayout {
    label: "folo2-l + 26-LLRD ViT (805t, ~56M, 26 LLRD)",
    dim: 384,
    vit_blocks: 24,
    neck_head_extra_tensors: 438,
    neck_ch: 96,
};

/// Build a realistic synthetic detector parameter layout with exact `decay`/`bn`/`bias` groups split across
/// LLRD depths (mirroring `folo-vision::train::backbone_lr::split_groups`).
fn build_layout(
    dev: Device,
    layout: &ModelLayout,
    rng: &mut Rng,
) -> (FlatModel, FlatModel, Vec<ParamGroup>, Vec<Tensor>, usize) {
    let mut specs: Vec<(String, Vec<usize>, usize, u8)> = Vec::new();
    let d = layout.dim;
    let last_depth = layout.vit_blocks + 1;

    specs.push(("backbone.patch_embed.proj.weight".into(), vec![d, 3, 16, 16], last_depth, 0));
    specs.push(("backbone.patch_embed.proj.bias".into(), vec![d], last_depth, 2));
    specs.push(("backbone.pos_embed".into(), vec![1, 1600, d], last_depth, 1));
    specs.push(("backbone.register_tokens".into(), vec![1, 4, d], last_depth, 1));

    for b in 0..layout.vit_blocks {
        let dist = layout.vit_blocks - b;
        let p = format!("backbone.blocks.{b}");
        specs.push((format!("{p}.norm1.weight"), vec![d], dist, 1));
        specs.push((format!("{p}.norm1.bias"), vec![d], dist, 2));
        specs.push((format!("{p}.qkv.weight"), vec![3 * d, d], dist, 0));
        specs.push((format!("{p}.qkv.bias"), vec![3 * d], dist, 2));
        specs.push((format!("{p}.proj.weight"), vec![d, d], dist, 0));
        specs.push((format!("{p}.proj.bias"), vec![d], dist, 2));
        specs.push((format!("{p}.ls1"), vec![d], dist, 1));
        specs.push((format!("{p}.norm2.weight"), vec![d], dist, 1));
        specs.push((format!("{p}.norm2.bias"), vec![d], dist, 2));
        specs.push((format!("{p}.fc1.weight"), vec![4 * d, d], dist, 0));
        specs.push((format!("{p}.fc1.bias"), vec![4 * d], dist, 2));
        specs.push((format!("{p}.fc2.weight"), vec![d, 4 * d], dist, 0));
        specs.push((format!("{p}.fc2.bias"), vec![d], dist, 2));
        specs.push((format!("{p}.ls2"), vec![d], dist, 1));
    }

    specs.push(("backbone.norm.weight".into(), vec![d], 0, 1));
    specs.push(("backbone.norm.bias".into(), vec![d], 0, 2));
    for i in 0..8 {
        let (ci, co) = if i == 0 {
            (3, 48)
        } else if i < 4 {
            (48, 96)
        } else {
            (96, 192)
        };
        specs.push((format!("backbone.sta_{i}.conv.weight"), vec![co, ci, 3, 3], 0, 0));
        specs.push((format!("backbone.sta_{i}.bn.weight"), vec![co], 0, 1));
        specs.push((format!("backbone.sta_{i}.bn.bias"), vec![co], 0, 2));
    }
    specs.push(("backbone.sta_out.weight".into(), vec![256, 192, 1, 1], 0, 0));

    let mut rem = layout.neck_head_extra_tensors;
    let mut idx = 0usize;
    let c = layout.neck_ch;
    while rem >= 3 {
        let (w_shape, ch) = match idx % 6 {
            0 => (vec![2 * c, c, 3, 3], 2 * c),
            1 => (vec![2 * c, 2 * c, 1, 1], 2 * c),
            2 => (vec![c, 2 * c, 3, 3], c),
            3 => (vec![c, c, 3, 3], c),
            4 => (vec![2 * c, 2 * c], 2 * c),
            _ => (vec![80, 2 * c], 80),
        };
        specs.push((format!("neck_head.m{idx}.weight"), w_shape, usize::MAX, 0));
        specs.push((format!("neck_head.m{idx}.norm.weight"), vec![ch], usize::MAX, 1));
        specs.push((format!("neck_head.m{idx}.bias"), vec![ch], usize::MAX, 2));
        idx += 1;
        rem -= 3;
    }
    for r in 0..rem {
        let len = if r == 0 { 3 } else { 17 };
        specs.push((format!("neck_head.tail{r}.bias"), vec![len], usize::MAX, 2));
    }

    let mut named_live = Vec::with_capacity(specs.len());
    let mut named_ema = Vec::with_capacity(specs.len());
    let mut groups_map: BTreeMap<(u8, usize), Vec<(String, Tensor)>> = BTreeMap::new();
    let mut total_elems = 0usize;

    let _ng = no_grad();
    for (name, shape, dist, kind) in specs {
        let n: usize = shape.iter().product();
        total_elems += n;
        let t = common::dev_leaf(dev, &shape, 0.0, 0.02, DType::F32, rng);
        let te = common::dev_randn(dev, &shape, 0.0, 0.02, DType::F32, rng);
        named_live.push((name.clone(), t.clone()));
        named_ema.push((name.clone(), te));
        groups_map.entry((kind, dist)).or_default().push((name, t));
    }

    let base_lr = 1e-4;
    let bb_scale = 0.25;
    let layer_decay = 0.75_f64;
    let mut groups = Vec::with_capacity(groups_map.len());
    let mut all_params = Vec::with_capacity(named_live.len());
    for ((kind, dist), params) in groups_map {
        for (_, p) in &params {
            all_params.push(p.clone());
        }
        let base_name = match kind {
            0 => "decay",
            1 => "bn",
            _ => "bias",
        };
        let (name, lr) = if dist == usize::MAX {
            (base_name.to_string(), base_lr)
        } else {
            (format!("{base_name}.backbone.{dist}"), base_lr * bb_scale * layer_decay.powi(dist as i32))
        };
        let wd = if kind == 0 { 0.05 } else { 0.0 };
        groups.push(ParamGroup::new(name, params).lr(lr).momentum(0.9).weight_decay(wd));
    }

    (FlatModel { named: named_live }, FlatModel { named: named_ema }, groups, all_params, total_elems)
}

fn fill_grads(dev: Device, params: &[Tensor], grad_scale: f32, rng: &mut Rng) -> Vec<Tensor> {
    let _ng = no_grad();
    params.iter().map(|p| common::dev_randn(dev, p.dims(), 0.0, 1e-4 * grad_scale, DType::F32, rng)).collect()
}

fn load_acc(acc: &mut GradAccumulator, params: &[Tensor], grad_bufs: &[Tensor]) {
    acc.zero();
    let mut grads = Grads::default();
    for (p, g) in params.iter().zip(grad_bufs) {
        grads.insert(p, g.mul_scalar(1.0).unwrap());
    }
    acc.add_owned(grads).unwrap();
}

/// Legacy pre-Wave-2 2-pass unscale+clip path (for paired A/B comparison on identical buffers).
fn run_legacy_unscale_clip(ctx: &GpuContext, bufs: &[&Tensor], inv_scale: f32, max_norm: f64) {
    let _g = no_grad();
    let peak =
        Tensor::norm_partials_many(bufs, NormReduce::AbsMax, None).unwrap().unwrap().max_all().unwrap();
    let one = peak.ones_like().unwrap();
    let root = peak.gt_scalar(0.0).unwrap().where_cond(&peak, &one).unwrap().sqrt().unwrap();
    let h = root.recip().unwrap();
    let sum = Tensor::norm_partials_many(bufs, NormReduce::ScaledSquares, Some(&h))
        .unwrap()
        .unwrap()
        .sum_all()
        .unwrap();
    let r = sum.sqrt().unwrap();
    let dl = folo_gpu::download_deferred(ctx, &r).unwrap();
    let (max_f, pre_f) = (max_norm as f32, inv_scale as f64);
    let clip = r.mul(&root).unwrap().gt(&h.mul_scalar((max_norm / pre_f) as f32).unwrap()).unwrap();
    let k = h
        .mul_scalar(max_f)
        .unwrap()
        .div(&r.add(&h.mul(&h).unwrap().mul_scalar((1e-6 / pre_f) as f32).unwrap()).unwrap())
        .unwrap();
    let keep = one.mul_scalar(inv_scale).unwrap();
    let (f1, f2) = (clip.where_cond(&h, &keep).unwrap(), clip.where_cond(&k, &one).unwrap());
    // Cap storage slots to 18 (J <= 16) to simulate legacy `scale_many` packing.
    let prev = folo_gpu::set_storage_slots_cap(Some(18));
    assert!(Tensor::scale_many_(bufs, &f1, &f2).unwrap());
    folo_gpu::set_storage_slots_cap(prev);
    ctx.flush();
    assert!(dl.finish().unwrap().item::<f32>().unwrap().is_finite());
}

/// Legacy pre-Wave-2 per-LLRD-group uniform `AdamW` step (exact-matching `(lr, wd)` buckets) + F16 refresh.
fn run_legacy_adamw_llrd(
    groups: &[ParamGroup],
    m_states: &[Vec<Tensor>],
    v_states: &[Vec<Tensor>],
    grads: &[Tensor],
    shadow_params: &[&Tensor],
    step: u64,
) {
    let _g = no_grad();
    let t = (step + 1) as i32;
    let mut grad_idx = 0usize;
    struct LegacyBucket<'a> {
        lr_k: u32,
        wd_k: u32,
        op: OptimStep,
        ps: Vec<&'a Tensor>,
        gs: Vec<&'a Tensor>,
        ss: Vec<Vec<&'a Tensor>>,
    }
    let mut buckets: Vec<LegacyBucket<'_>> = Vec::new();
    for (gi, grp) in groups.iter().enumerate() {
        let (b1, b2) = (grp.momentum, grp.beta2);
        let op = OptimStep::AdamW {
            decay: (grp.weight_decay != 0.0).then_some((1.0 - grp.lr * grp.weight_decay) as f32),
            beta1: b1 as f32,
            one_minus_beta1: (1.0 - b1) as f32,
            beta2: b2 as f32,
            one_minus_beta2: (1.0 - b2) as f32,
            step_size: (grp.lr / (1.0 - b1.powi(t))) as f32,
            bc2_sqrt: (1.0 - b2.powi(t)).sqrt() as f32,
            eps: grp.eps as f32,
        };
        let (lr_k, wd_k) = ((grp.lr as f32).to_bits(), (grp.weight_decay as f32).to_bits());
        let b = match buckets.iter_mut().find(|x| x.lr_k == lr_k && x.wd_k == wd_k) {
            Some(b) => b,
            None => {
                buckets.push(LegacyBucket { lr_k, wd_k, op, ps: Vec::new(), gs: Vec::new(), ss: Vec::new() });
                buckets.last_mut().unwrap()
            }
        };
        for (pi, (_, p)) in grp.params.iter().enumerate() {
            b.ps.push(p);
            b.gs.push(&grads[grad_idx]);
            b.ss.push(vec![&m_states[gi][pi], &v_states[gi][pi]]);
            grad_idx += 1;
        }
    }
    for b in &buckets {
        if b.ps.len() == 1 {
            assert!(Tensor::optimizer_step_(b.ps[0], b.gs[0], &b.ss[0], &b.op).unwrap());
        } else {
            assert!(Tensor::optimizer_step_many_(&b.ps, &b.gs, &b.ss, &b.op).unwrap());
        }
    }
    Tensor::prewarm_f16_caches(shadow_params).unwrap();
}

fn summarize_ops(ops: &[folo_gpu::TracedOp]) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for op in ops {
        *counts.entry(op.name).or_default() += 1;
    }
    counts.into_iter().map(|(k, v)| format!("{k}:{v}")).collect::<Vec<_>>().join(", ")
}

macro_rules! pair_bench {
    ($ctx:expr, $samples:expr, prep_a: $pa:expr, run_a: |$a:pat_param| $ra:expr, prep_b: $pb:expr, run_b: $rb:expr $(,)?) => {{
        let (mut ta, mut tb) = (Vec::with_capacity($samples), Vec::with_capacity($samples));
        for _ in 0..$samples {
            let a_in = $pa;
            $ctx.sync().unwrap();
            let t0 = Instant::now();
            {
                let $a = a_in;
                $ra;
            }
            $ctx.sync().unwrap();
            ta.push(t0.elapsed().as_secs_f64() * 1e3);

            let _ = $pb;
            $ctx.sync().unwrap();
            let t0 = Instant::now();
            $rb;
            $ctx.sync().unwrap();
            tb.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        (common::median(ta), common::median(tb))
    }};
}

fn print_row(label: &str, d_old: usize, old_ms: f64, d_new: usize, new_ms: f64) {
    println!(
        "  {label:<32} legacy {:>3} disp {:>6.3} ms  |  fused {:>3} disp {:>6.3} ms  |  {:>5.2}x",
        d_old,
        old_ms,
        d_new,
        new_ms,
        old_ms / new_ms
    );
}

fn bench_model(dev: Device, ctx: &GpuContext, layout: &ModelLayout) {
    // Build independent legacy and fused model copies from the same seed so state never aliases between arms.
    let mut rng_leg = Rng::seed(42);
    let (live_leg, ema_leg_mod, legacy_groups, legacy_params, _) = build_layout(dev, layout, &mut rng_leg);
    let mut rng = Rng::seed(42);
    let (live, ema_mod, groups, params, total_elems) = build_layout(dev, layout, &mut rng);
    let (n_groups, n_tensors) = (groups.len(), params.len());
    println!(
        "\n=========================================================================================\n\
         {}\n\
         tensors={n_tensors}, params={:.2}M ({:.1} MB F32), param_groups={n_groups}\n\
         =========================================================================================",
        layout.label,
        total_elems as f64 / 1e6,
        (total_elems * 4) as f64 / (1024.0 * 1024.0),
    );

    let legacy_m: Vec<Vec<Tensor>> = legacy_groups
        .iter()
        .map(|g| {
            g.params.iter().map(|(_, p)| Tensor::zeros_with(p.shape(), DType::F32, dev).unwrap()).collect()
        })
        .collect();
    let legacy_v: Vec<Vec<Tensor>> = legacy_groups
        .iter()
        .map(|g| {
            g.params.iter().map(|(_, p)| Tensor::zeros_with(p.shape(), DType::F32, dev).unwrap()).collect()
        })
        .collect();

    let mut opt = AdamW::new(groups).unwrap();
    let mut ema_leg = ModelEma::new(ema_leg_mod, &live_leg).unwrap();
    let mut ema = ModelEma::new(ema_mod, &live).unwrap();
    let mut acc = GradAccumulator::new(&params);

    let legacy_shadow_params: Vec<&Tensor> = legacy_params.iter().filter(|p| p.rank() >= 2).collect();
    let shadow_params: Vec<&Tensor> = params.iter().filter(|p| p.rank() >= 2).collect();
    let _ = Tensor::prewarm_f16_caches(&legacy_shadow_params).unwrap();
    let prewarmed = Tensor::prewarm_f16_caches(&shadow_params).unwrap();
    println!("F16 shadows active: {prewarmed} tensors");

    let inv_scale = 1.0f32 / 65536.0;
    let grad_templates_unclipped = fill_grads(dev, &params, 65536.0 * 0.5, &mut rng);
    let grad_templates_clipped = fill_grads(dev, &params, 65536.0 * 50.0, &mut rng);
    let grad_steady = fill_grads(dev, &params, 0.5, &mut rng);

    // Warmup both legacy and fused paths so pipelines & bind-group caches are hot.
    let mut scratch_grads = fill_grads(dev, &params, 65536.0 * 0.5, &mut rng);
    for _ in 0..3 {
        let refs: Vec<&Tensor> = scratch_grads.iter().collect();
        run_legacy_unscale_clip(ctx, &refs, inv_scale, 10.0);
        run_legacy_adamw_llrd(&legacy_groups, &legacy_m, &legacy_v, &grad_steady, &legacy_shadow_params, 1);
        // Cap storage slots to 32 (J <= 16 pairs) to simulate legacy EMA packing.
        let prev = folo_gpu::set_storage_slots_cap(Some(32));
        ema_leg.update(&live_leg).unwrap();
        folo_gpu::set_storage_slots_cap(prev);

        load_acc(&mut acc, &params, &grad_templates_unclipped);
        let plan = acc.unscale_clip_device_prepare(inv_scale, 10.0).unwrap().unwrap();
        let dl = folo_gpu::download_deferred(ctx, plan.finite_scalar()).unwrap();
        plan.apply().unwrap();
        ctx.flush();
        assert!(dl.finish().unwrap().item::<f32>().unwrap().is_finite());
        opt.step(&acc).unwrap();
        ema.update(&live).unwrap();
    }
    ctx.sync().unwrap();
    let _ = ctx.profile_take();

    // Trace exact dispatches (legacy vs fused).
    scratch_grads = grad_templates_unclipped.iter().map(|g| g.mul_scalar(1.0).unwrap()).collect();
    ctx.sync().unwrap();
    ctx.trace_begin();
    let refs: Vec<&Tensor> = scratch_grads.iter().collect();
    run_legacy_unscale_clip(ctx, &refs, inv_scale, 10.0);
    let ops_clip_old = ctx.trace_end();

    ctx.trace_begin();
    run_legacy_adamw_llrd(&legacy_groups, &legacy_m, &legacy_v, &grad_steady, &legacy_shadow_params, 2);
    ctx.sync().unwrap();
    let ops_opt_old = ctx.trace_end();

    ctx.trace_begin();
    // Simulated legacy EMA packing (J <= 16 pairs via storage-slot cap).
    let prev = folo_gpu::set_storage_slots_cap(Some(32));
    ema_leg.update(&live_leg).unwrap();
    folo_gpu::set_storage_slots_cap(prev);
    ctx.sync().unwrap();
    let ops_ema_old = ctx.trace_end();

    load_acc(&mut acc, &params, &grad_templates_unclipped);
    ctx.sync().unwrap();
    ctx.trace_begin();
    let plan = acc.unscale_clip_device_prepare(inv_scale, 10.0).unwrap().unwrap();
    let dl = folo_gpu::download_deferred(ctx, plan.finite_scalar()).unwrap();
    plan.apply().unwrap();
    ctx.flush();
    assert!(dl.finish().unwrap().item::<f32>().unwrap().is_finite());
    let ops_clip_new = ctx.trace_end();

    ctx.trace_begin();
    opt.step(&acc).unwrap();
    ctx.sync().unwrap();
    let ops_opt_new = ctx.trace_end();

    ctx.trace_begin();
    ema.update(&live).unwrap();
    ctx.sync().unwrap();
    let ops_ema_new = ctx.trace_end();

    println!(
        "Dispatches LEGACY (total={}):\n  unscale+clip: {:>4}  [{}]\n  AdamW+f16ref: {:>4}  [{}]\n  EMA (J<=16):  {:>4}  [{}]",
        ops_clip_old.len() + ops_opt_old.len() + ops_ema_old.len(),
        ops_clip_old.len(),
        summarize_ops(&ops_clip_old),
        ops_opt_old.len(),
        summarize_ops(&ops_opt_old),
        ops_ema_old.len(),
        summarize_ops(&ops_ema_old),
    );
    println!(
        "Dispatches FUSED  (total={}):\n  unscale+clip: {:>4}  [{}]\n  AdamW+f16ref: {:>4}  [{}]\n  EMA (J<=30):  {:>4}  [{}]",
        ops_clip_new.len() + ops_opt_new.len() + ops_ema_new.len(),
        ops_clip_new.len(),
        summarize_ops(&ops_clip_new),
        ops_opt_new.len(),
        summarize_ops(&ops_opt_new),
        ops_ema_new.len(),
        summarize_ops(&ops_ema_new),
    );

    const SAMPLES: usize = 11;
    let _ = ctx.profile_take();

    // 1. AMP unscale + clip (unclipped)
    let (u_old, u_new) = pair_bench!(
        ctx,
        SAMPLES,
        prep_a: {
            let _g = no_grad();
            grad_templates_unclipped.iter().map(|g| g.mul_scalar(1.0).unwrap()).collect::<Vec<_>>()
        },
        run_a: |leg_bufs| {
            let _sc = folo_gpu::profile::scope(|| "1_unclip_legacy".into());
            let refs: Vec<&Tensor> = leg_bufs.iter().collect();
            run_legacy_unscale_clip(ctx, &refs, inv_scale, 10.0);
        },
        prep_b: load_acc(&mut acc, &params, &grad_templates_unclipped),
        run_b: {
            let _sc = folo_gpu::profile::scope(|| "1_unclip_fused".into());
            let plan = acc.unscale_clip_device_prepare(inv_scale, 10.0).unwrap().unwrap();
            let dl = folo_gpu::download_deferred(ctx, plan.finite_scalar()).unwrap();
            plan.apply().unwrap();
            ctx.flush();
            assert!(dl.finish().unwrap().item::<f32>().unwrap().is_finite());
        },
    );
    print_row("unscale+clip (unclipped)", ops_clip_old.len(), u_old, ops_clip_new.len(), u_new);

    // 2. AMP unscale + clip (clipped)
    let (c_old, c_new) = pair_bench!(
        ctx,
        SAMPLES,
        prep_a: {
            let _g = no_grad();
            grad_templates_clipped.iter().map(|g| g.mul_scalar(1.0).unwrap()).collect::<Vec<_>>()
        },
        run_a: |leg_bufs| {
            let _sc = folo_gpu::profile::scope(|| "2_clip_legacy".into());
            let refs: Vec<&Tensor> = leg_bufs.iter().collect();
            run_legacy_unscale_clip(ctx, &refs, inv_scale, 1.0);
        },
        prep_b: load_acc(&mut acc, &params, &grad_templates_clipped),
        run_b: {
            let _sc = folo_gpu::profile::scope(|| "2_clip_fused".into());
            let plan = acc.unscale_clip_device_prepare(inv_scale, 1.0).unwrap().unwrap();
            let dl = folo_gpu::download_deferred(ctx, plan.finite_scalar()).unwrap();
            plan.apply().unwrap();
            ctx.flush();
            assert!(dl.finish().unwrap().item::<f32>().unwrap().is_finite());
        },
    );
    print_row("unscale+clip (clipped)", ops_clip_old.len(), c_old, ops_clip_new.len(), c_new);

    // 3. AdamW (heterogeneous LLRD) + F16 shadow refresh
    load_acc(&mut acc, &params, &grad_steady);
    let mut step_ctr = 5u64;
    let (a_old, a_new) = pair_bench!(
        ctx,
        SAMPLES,
        prep_a: (),
        run_a: |()| {
            let _sc = folo_gpu::profile::scope(|| "3_adamw_legacy".into());
            run_legacy_adamw_llrd(
                &legacy_groups,
                &legacy_m,
                &legacy_v,
                &grad_steady,
                &legacy_shadow_params,
                step_ctr,
            );
            step_ctr += 1;
        },
        prep_b: (),
        run_b: {
            let _sc = folo_gpu::profile::scope(|| "3_adamw_fused".into());
            opt.step(&acc).unwrap();
        },
    );
    print_row("AdamW (LLRD) + F16 refresh", ops_opt_old.len(), a_old, ops_opt_new.len(), a_new);

    // 4. ModelEma::update (simulated legacy J<=16 vs J<=30)
    let (e_old, e_new) = pair_bench!(
        ctx,
        SAMPLES,
        prep_a: (),
        run_a: |()| {
            let _sc = folo_gpu::profile::scope(|| "4_ema_legacy".into());
            let prev = folo_gpu::set_storage_slots_cap(Some(32));
            ema_leg.update(&live_leg).unwrap();
            folo_gpu::set_storage_slots_cap(prev);
        },
        prep_b: (),
        run_b: {
            let _sc = folo_gpu::profile::scope(|| "4_ema_fused".into());
            ema.update(&live).unwrap();
        },
    );
    print_row("ModelEma::update (sim J<=16/30)", ops_ema_old.len(), e_old, ops_ema_new.len(), e_new);

    // 5. Full combined AMP step (unclipped & clipped)
    let d_old = ops_clip_old.len() + ops_opt_old.len() + ops_ema_old.len();
    let d_new = ops_clip_new.len() + ops_opt_new.len() + ops_ema_new.len();
    let (fu_old, fu_new) = pair_bench!(
        ctx,
        SAMPLES,
        prep_a: {
            let _g = no_grad();
            grad_templates_unclipped.iter().map(|g| g.mul_scalar(1.0).unwrap()).collect::<Vec<_>>()
        },
        run_a: |leg_bufs| {
            let refs: Vec<&Tensor> = leg_bufs.iter().collect();
            run_legacy_unscale_clip(ctx, &refs, inv_scale, 10.0);
            run_legacy_adamw_llrd(
                &legacy_groups,
                &legacy_m,
                &legacy_v,
                &leg_bufs,
                &legacy_shadow_params,
                step_ctr,
            );
            let prev = folo_gpu::set_storage_slots_cap(Some(32));
            ema_leg.update(&live_leg).unwrap();
            folo_gpu::set_storage_slots_cap(prev);
            step_ctr += 1;
        },
        prep_b: load_acc(&mut acc, &params, &grad_templates_unclipped),
        run_b: {
            let plan = acc.unscale_clip_device_prepare(inv_scale, 10.0).unwrap().unwrap();
            let dl = folo_gpu::download_deferred(ctx, plan.finite_scalar()).unwrap();
            plan.apply().unwrap();
            ctx.flush();
            assert!(dl.finish().unwrap().item::<f32>().unwrap().is_finite());
            opt.step(&acc).unwrap();
            ema.update(&live).unwrap();
        },
    );
    print_row("FULL AMP STEP (unclipped)", d_old, fu_old, d_new, fu_new);

    let (fc_old, fc_new) = pair_bench!(
        ctx,
        SAMPLES,
        prep_a: {
            let _g = no_grad();
            grad_templates_clipped.iter().map(|g| g.mul_scalar(1.0).unwrap()).collect::<Vec<_>>()
        },
        run_a: |leg_bufs| {
            let refs: Vec<&Tensor> = leg_bufs.iter().collect();
            run_legacy_unscale_clip(ctx, &refs, inv_scale, 1.0);
            run_legacy_adamw_llrd(
                &legacy_groups,
                &legacy_m,
                &legacy_v,
                &leg_bufs,
                &legacy_shadow_params,
                step_ctr,
            );
            let prev = folo_gpu::set_storage_slots_cap(Some(32));
            ema_leg.update(&live_leg).unwrap();
            folo_gpu::set_storage_slots_cap(prev);
            step_ctr += 1;
        },
        prep_b: load_acc(&mut acc, &params, &grad_templates_clipped),
        run_b: {
            let plan = acc.unscale_clip_device_prepare(inv_scale, 1.0).unwrap().unwrap();
            let dl = folo_gpu::download_deferred(ctx, plan.finite_scalar()).unwrap();
            plan.apply().unwrap();
            ctx.flush();
            assert!(dl.finish().unwrap().item::<f32>().unwrap().is_finite());
            opt.step(&acc).unwrap();
            ema.update(&live).unwrap();
        },
    );
    print_row("FULL AMP STEP (clipped)", d_old, fc_old, d_new, fc_new);
    let prof = ctx.profile_take();
    if !prof.is_empty() {
        let mut by_scope: BTreeMap<String, (u64, f64)> = BTreeMap::new();
        for row in prof {
            let scope = row.label.split('/').next().unwrap_or(&row.label);
            if scope.starts_with(['1', '2', '3', '4']) {
                let e = by_scope.entry(row.label).or_default();
                e.0 += row.count;
                e.1 += row.ms;
            }
        }
        println!("  GPU timestamps (ms/iter, avg over {SAMPLES} runs):");
        for (label, (cnt, ms)) in by_scope {
            println!(
                "    {label:<46} {:>4} disp/iter  {:>6.3} ms",
                cnt / SAMPLES as u64,
                ms / SAMPLES as f64
            );
        }
    }
}

fn main() {
    let Some((dev, ctx)) = common::init_dev("optim_step") else { return };
    println!(
        "caps: max_storage_buffers={}, shader_f16={}, subgroups={} {:?}",
        ctx.caps().max_storage_buffers,
        ctx.caps().shader_f16,
        ctx.caps().subgroups,
        ctx.caps().subgroup_size,
    );
    bench_model(dev, &ctx, &DINOV2_S_LAYOUT);
    bench_model(dev, &ctx, &DINOV2_B_LAYOUT);
    bench_model(dev, &ctx, &LLRD_26_LAYOUT);
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
