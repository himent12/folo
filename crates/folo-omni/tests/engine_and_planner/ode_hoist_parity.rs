//! Parity, edge-case, and GPU `ForwardPlans` replay tests for ODE-invariant hoisting
//! (`omni/ode-hoist-and-neck-algebra`):
//! 1. Hoisted vs unhoisted ODE sampling (`CondEmbed` static hoisting, scalar `[1]` `ht(t)`,
//!    hoisted `in_conv` context branch, scalar `decode_velocity_scalar`, and `cfg_rescale`) across
//!    `steps ∈ {1, 2, 3, 4}`, `Euler`/`Midpoint`/`Heun`, `Uniform`/`Shifted(10.0)` (`t > 0.95`
//!    clamped denominator), `cfg_scale ∈ {1.0, 1.5, 2.0}`, `cfg_rescale ∈ {0.0, 0.7, 1.0}`,
//!    `tau ∈ {0.0, 0.15}`, constant-velocity `std_cfg == 0`, discrete & continuous actions on CPU
//!    F32, GPU F32, GPU F16, and GPU `no_grad() + with_autocast(true)` (F32 master weights), plus
//!    training per-sample `[B]` `(t, tau)` autograd check.
//! 2. GPU `ForwardPlans` 100% replay verification (`replays == 3/3`, `refusal == None`) for
//!    `OmniRolloutEngine` and `BatchedOmniRolloutEngine` (F32 & F16).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    OdeSolver, SampleConfig, TimeSchedule, WorldActionConfig, sample_next_frame_from_noise_with_memory,
};

use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, FuturePyramid, OmniModelConfig, OmniPerceptionContext,
    OmniRolloutEngine, OmniSampleOutput, OmniScale, sample_next_frame_omni,
};

use crate::{gpu, gpu_plan_lock, make_test_image, make_tiny_model};

fn gpu_supports_f16(dev: Device) -> bool {
    folo_gpu::context_for(dev).is_some_and(|ctx| ctx.caps().shader_f16)
}

fn max_and_mean_abs_diff(got: &Tensor, want: &Tensor) -> (f32, f32) {
    assert_eq!(got.dims(), want.dims(), "shape mismatch: {:?} vs {:?}", got.dims(), want.dims());
    let g = got.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    let w = want.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    let mut max_d = 0.0f32;
    let mut sum_d = 0.0f64;
    for (&a, &b) in g.iter().zip(&w) {
        let d = (a - b).abs();
        if d > max_d {
            max_d = d;
        }
        sum_d += d as f64;
    }
    (max_d, (sum_d / g.len().max(1) as f64) as f32)
}

fn assert_max_abs(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
    let (diff, _) = max_and_mean_abs_diff(got, want);
    assert!(diff < tol, "{label}: max_abs_diff {diff:.6e} >= {tol:.6e}");
}

fn ref_match_dtype(t: &Tensor, target: DType) -> Tensor {
    if t.dtype() == target { t.clone() } else { t.to_dtype(target).unwrap() }
}

fn double_pctx(pctx: &OmniPerceptionContext) -> OmniPerceptionContext {
    let dup = |t: &Tensor| Tensor::cat(&[t.clone(), t.clone()], 0).unwrap();
    OmniPerceptionContext {
        n3: dup(&pctx.n3),
        n4: dup(&pctx.n4),
        n5: dup(&pctx.n5),
        s3: dup(&pctx.s3),
        s4: dup(&pctx.s4),
        s5: dup(&pctx.s5),
        delta_n3: dup(&pctx.delta_n3),
        scene_vec: dup(&pctx.scene_vec),
    }
}

/// Unhoisted reference Rectified Flow ODE integrator running inside `no_grad()` (so GPU fused
/// `Linear` and `SpatialMemoryCell` paths match `sample_next_frame_omni` apples-to-apples) using
/// `predict_velocity_omni` (`CondEmbed::forward` with `[B]`/`[2*B]` `t`/`tau`, unsplit
/// `in_conv(cat[x, context])`, and 4D tensor `decode_velocity`).
#[allow(clippy::too_many_arguments)]
fn reference_sample_unhoisted(
    model: &FoloOmniModel,
    context: &Tensor,
    action: &Tensor,
    z0: &Tensor,
    memory: Option<&Tensor>,
    pctx: &OmniPerceptionContext,
    cfg: &SampleConfig,
) -> OmniSampleOutput {
    let _ng = no_grad();
    let b = z0.dims4().unwrap().0;
    let dev = z0.device();
    let dt = z0.dtype();
    let is_cfg = cfg.uses_cfg();
    let tau_val = cfg.context_noise_level;

    let (eff_b, ctx_in, act_in, mem_in, pctx_in) = if is_cfg {
        let pair = match model.config().action {
            WorldActionConfig::Discrete { num_actions } => {
                let null_act =
                    Tensor::full_with(action.dims(), num_actions as f64, action.dtype(), dev).unwrap();
                Tensor::cat(&[action.clone(), null_act], 0).unwrap()
            }
            WorldActionConfig::Continuous { dim } => {
                let l = model.config().context_len;
                let a = if action.dims()[2] == dim {
                    let ones = Tensor::full_with([b, l, 1], 1.0, dt, dev).unwrap();
                    Tensor::cat(&[action.clone(), ones], 2).unwrap()
                } else {
                    action.clone()
                };
                let zeros = Tensor::zeros_with([b, l, dim + 1], dt, dev).unwrap();
                Tensor::cat(&[a, zeros], 0).unwrap()
            }
        };
        let ctx_2b = Tensor::cat(&[context.clone(), context.clone()], 0).unwrap();
        let mem_2b = memory.map(|m| Tensor::cat(&[m.clone(), m.clone()], 0).unwrap());
        (2 * b, ctx_2b, pair, mem_2b, double_pctx(pctx))
    } else {
        (b, context.clone(), action.clone(), memory.cloned(), pctx.clone())
    };

    let tau = Tensor::full_with([eff_b], tau_val as f64, dt, dev).unwrap();
    let mut chosen = (0usize, 0usize);
    for step in 0..cfg.num_steps {
        let t0 = cfg.schedule.t_at(step, cfg.num_steps);
        let t1 = cfg.schedule.t_at(step + 1, cfg.num_steps);
        if t0 <= 0.5 + 1e-6 {
            chosen = (step, 0);
        }
        if matches!(cfg.solver, OdeSolver::Midpoint) && 0.5 * (t0 + t1) <= 0.5 + 1e-6 {
            chosen = (step, 1);
        }
    }

    let eval_one = |x: &Tensor, t_val: f32, emit_fp: bool| {
        let x_in = if is_cfg { Tensor::cat(&[x.clone(), x.clone()], 0).unwrap() } else { x.clone() };
        let t_ten = Tensor::full_with([eff_b], t_val as f64, dt, dev).unwrap();
        let out = model
            .predict_velocity_omni(
                &x_in,
                &ctx_in,
                &t_ten,
                &tau,
                &act_in,
                mem_in.as_ref(),
                Some(&pctx_in),
                emit_fp,
            )
            .unwrap();
        let vel = if is_cfg {
            let v_f32 = if cfg.cfg_rescale > 0.0 {
                ref_match_dtype(&out.velocity, DType::F32)
            } else {
                ref_match_dtype(&out.velocity, dt)
            };
            let vc = v_f32.narrow(0, 0, b).unwrap();
            let vu = v_f32.narrow(0, b, b).unwrap();
            let guided = vu.add(&vc.sub(&vu).unwrap().mul_scalar(cfg.cfg_scale).unwrap()).unwrap();
            if cfg.cfg_rescale > 0.0 {
                let ac = vc.narrow(1, 0, 1).unwrap().narrow(2, 0, 1).unwrap().narrow(3, 0, 1).unwrap();
                let ag = guided.narrow(1, 0, 1).unwrap().narrow(2, 0, 1).unwrap().narrow(3, 0, 1).unwrap();
                let sc = vc
                    .sub(&ac)
                    .unwrap()
                    .var([1, 2, 3], false, true)
                    .unwrap()
                    .maximum_scalar(0.0)
                    .unwrap()
                    .sqrt()
                    .unwrap();
                let sg = guided
                    .sub(&ag)
                    .unwrap()
                    .var([1, 2, 3], false, true)
                    .unwrap()
                    .maximum_scalar(0.0)
                    .unwrap()
                    .sqrt()
                    .unwrap();
                let eps = Tensor::full_with([1, 1, 1, 1], 1e-6, DType::F32, dev).unwrap();
                let one = Tensor::full_with([1, 1, 1, 1], 1.0, DType::F32, dev).unwrap();
                let fac = sg
                    .gt(&eps)
                    .unwrap()
                    .where_cond(&sc.div(&sg.maximum_scalar(1e-6).unwrap()).unwrap(), &one)
                    .unwrap();
                let rescaled = guided.mul(&fac).unwrap();
                let blended = rescaled
                    .mul_scalar(cfg.cfg_rescale)
                    .unwrap()
                    .add(&guided.mul_scalar(1.0 - cfg.cfg_rescale).unwrap())
                    .unwrap();
                ref_match_dtype(&blended, dt)
            } else {
                guided
            }
        } else {
            ref_match_dtype(&out.velocity, dt)
        };
        let lead = |t: Option<Tensor>| t.map(|x| if is_cfg { x.narrow(0, 0, b).unwrap() } else { x });
        let fp = out.future_pyramid.map(|f| {
            if is_cfg {
                FuturePyramid {
                    f3: f.f3.narrow(0, 0, b).unwrap(),
                    f4: f.f4.narrow(0, 0, b).unwrap(),
                    f5: f.f5.narrow(0, 0, b).unwrap(),
                }
            } else {
                f
            }
        });
        (vel, lead(out.reward), lead(out.done_logits), lead(out.memory_out), fp)
    };

    let mut x = z0.clone();
    let mut last_rew = None;
    let mut last_done = None;
    let mut last_mem = None;
    let mut last_fp = None;
    for step in 0..cfg.num_steps {
        let is_last = step + 1 == cfg.num_steps;
        let t0 = cfg.schedule.t_at(step, cfg.num_steps);
        let t1 = cfg.schedule.t_at(step + 1, cfg.num_steps);
        let dt_s = t1 - t0;
        match cfg.solver {
            OdeSolver::Euler => {
                let (v, r, d, m, fp) = eval_one(&x, t0, chosen == (step, 0));
                x = x.add(&if dt_s == 1.0 { v } else { v.mul_scalar(dt_s).unwrap() }).unwrap();
                if is_last {
                    last_rew = r;
                    last_done = d;
                    last_mem = m;
                }
                if fp.is_some() {
                    last_fp = fp;
                }
            }
            OdeSolver::Midpoint => {
                let (v1, _, _, _, fp1) = eval_one(&x, t0, chosen == (step, 0));
                if fp1.is_some() {
                    last_fp = fp1;
                }
                let xm = x.add(&v1.mul_scalar(0.5 * dt_s).unwrap()).unwrap();
                let (v2, r, d, m, fp2) = eval_one(&xm, 0.5 * (t0 + t1), chosen == (step, 1));
                x = x.add(&if dt_s == 1.0 { v2 } else { v2.mul_scalar(dt_s).unwrap() }).unwrap();
                if is_last {
                    last_rew = r;
                    last_done = d;
                    last_mem = m;
                }
                if fp2.is_some() {
                    last_fp = fp2;
                }
            }
            OdeSolver::Heun => {
                let (v1, r, d, m, fp1) = eval_one(&x, t0, chosen == (step, 0));
                if fp1.is_some() {
                    last_fp = fp1;
                }
                let xp = x.add(&if dt_s == 1.0 { v1.clone() } else { v1.mul_scalar(dt_s).unwrap() }).unwrap();
                if !is_last {
                    let (v2, _, _, _, _) = eval_one(&xp, t1, false);
                    x = x.add(&v1.add(&v2).unwrap().mul_scalar(0.5 * dt_s).unwrap()).unwrap();
                } else {
                    x = xp;
                    last_rew = r;
                    last_done = d;
                    last_mem = m;
                }
            }
        }
    }
    let frame = if cfg.clamp_output { x.clamp(-1.0, 1.0).unwrap() } else { x.clone() };
    OmniSampleOutput {
        frame,
        raw_frame: x,
        reward: last_rew,
        done_logits: last_done,
        memory: last_mem,
        future_pyramid: last_fp,
    }
}

/// Build a `TinyTest` model with realistic small non-zero residual scales (`0.015` std on
/// `out_conv`/`film.proj`/`spatial_proj`) so every trunk & conditioning branch is active without
/// artificially amplifying 1-ULP F16 rounding by 50× across 4-step CFG=2.0 Midpoint loops.
fn make_calibrated_tiny_model(
    action: WorldActionConfig,
    context_len: usize,
    memory_channels: usize,
    seed: u64,
) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, context_len, action)
        .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
        .with_memory_channels(memory_channels)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    {
        let _ng = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("spatial_proj.")
                || name.contains("cond_fc2.")
                || name.contains("out_conv.")
                || name.contains("film.proj.")
            {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.015, &mut rng)).unwrap();
            }
        }
    }
    model.eval();
    model
}

fn assert_sample_outputs_close(
    hoisted: &OmniSampleOutput,
    unhoisted: &OmniSampleOutput,
    scfg: &SampleConfig,
    is_f16: bool,
    tol: f32,
    tag: &str,
    name: &str,
) {
    let frame_tol = if !is_f16 {
        tol
    } else {
        let solver_amp = match scfg.solver {
            OdeSolver::Midpoint => 2.5,
            OdeSolver::Heun => 1.5,
            OdeSolver::Euler => 1.0,
        };
        let cfg_amp = if scfg.uses_cfg() { 2.0 * scfg.cfg_scale - 1.0 } else { 1.0 };
        tol * solver_amp * cfg_amp
    };
    assert_max_abs(&hoisted.frame, &unhoisted.frame, frame_tol, &format!("{tag} {name} frame"));
    assert_max_abs(&hoisted.raw_frame, &unhoisted.raw_frame, frame_tol, &format!("{tag} {name} raw_frame"));
    if is_f16 {
        let (_, mean_f) = max_and_mean_abs_diff(&hoisted.frame, &unhoisted.frame);
        assert!(mean_f < 1e-3, "{tag} {name} frame mean_abs {mean_f:.4e} >= 1e-3");
    }
    assert_max_abs(
        hoisted.reward.as_ref().unwrap(),
        unhoisted.reward.as_ref().unwrap(),
        tol,
        &format!("{tag} {name} reward"),
    );
    assert_max_abs(
        hoisted.done_logits.as_ref().unwrap(),
        unhoisted.done_logits.as_ref().unwrap(),
        tol,
        &format!("{tag} {name} done"),
    );
    assert_max_abs(
        hoisted.memory.as_ref().unwrap(),
        unhoisted.memory.as_ref().unwrap(),
        tol,
        &format!("{tag} {name} memory"),
    );
    let hf = hoisted.future_pyramid.as_ref().unwrap();
    let uf = unhoisted.future_pyramid.as_ref().unwrap();
    if !is_f16 {
        assert_max_abs(&hf.f3, &uf.f3, tol, &format!("{tag} {name} future.f3"));
        assert_max_abs(&hf.f4, &uf.f4, tol, &format!("{tag} {name} future.f4"));
        assert_max_abs(&hf.f5, &uf.f5, tol, &format!("{tag} {name} future.f5"));
    } else {
        for (fl, a, b) in [("f3", &hf.f3, &uf.f3), ("f4", &hf.f4, &uf.f4), ("f5", &hf.f5, &uf.f5)] {
            let (max_d, mean_d) = max_and_mean_abs_diff(a, b);
            assert!(
                max_d < 2e-2 && mean_d < tol,
                "{tag} {name} future.{fl}: max_abs={max_d:.4e}, mean_abs={mean_d:.4e}"
            );
        }
    }
}

#[test]
fn ode_hoist_parity_solvers_steps_cfg_rescale_cpu_and_gpu_f32_f16() {
    let disc_model = make_calibrated_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, 2001);
    let cont_model = make_calibrated_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 4, 2002);

    let mut rng = Rng::seed(2003);
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.35, &mut rng).clamp(-1.0, 1.0).unwrap();
    let z0 = Tensor::randn([2, 3, 32, 32], 0.0, 0.45, &mut rng);
    let mem_d = Tensor::randn([2, 8, 4, 4], 0.0, 0.25, &mut rng);
    let mem_c = Tensor::randn([2, 4, 4, 4], 0.0, 0.25, &mut rng);
    let act_d = Tensor::from_slice(&[0u32, 2, 1, 3], [2, 2]).unwrap();
    let act_c = Tensor::from_slice(&[0.2f32, -0.4, 0.5, 0.1, -0.3, 0.6, 0.0, -0.2], [2, 2, 2]).unwrap();

    // Sweep steps ∈ {1, 2, 3, 4}, Euler & Midpoint (+ Heun), `Shifted(10.0)` (`t > 0.95` floor),
    // cfg_scale ∈ {1.0, 1.5, 2.0}, cfg_rescale ∈ {0.0, 0.7, 1.0}, and tau ∈ {0.0, 0.15}.
    let cases = [
        ("euler_1_nocfg", SampleConfig::new(OdeSolver::Euler, 1)),
        ("euler_2_nocfg", SampleConfig::new(OdeSolver::Euler, 2)),
        ("euler_3_nocfg_tau", SampleConfig::new(OdeSolver::Euler, 3).with_context_noise_level(0.15)),
        ("euler_4_nocfg", SampleConfig::new(OdeSolver::Euler, 4)),
        (
            "euler_4_shifted10",
            SampleConfig::new(OdeSolver::Euler, 4).with_schedule(TimeSchedule::Shifted(10.0)),
        ),
        ("midpoint_1_nocfg", SampleConfig::new(OdeSolver::Midpoint, 1)),
        ("midpoint_2_nocfg_tau", SampleConfig::new(OdeSolver::Midpoint, 2).with_context_noise_level(0.15)),
        ("euler_1_cfg15", SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(1.5)),
        (
            "euler_3_cfg15_rescale07",
            SampleConfig::new(OdeSolver::Euler, 3)
                .with_cfg_scale(1.5)
                .with_cfg_rescale(0.7)
                .with_context_noise_level(0.15),
        ),
        (
            "euler_2_cfg20_rescale10",
            SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(2.0).with_cfg_rescale(1.0),
        ),
        ("euler_4_cfg20", SampleConfig::new(OdeSolver::Euler, 4).with_cfg_scale(2.0)),
        (
            "midpoint_2_cfg20_rescale07",
            SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(2.0).with_cfg_rescale(0.7),
        ),
        (
            "heun_2_cfg15_rescale07",
            SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.5).with_cfg_rescale(0.7),
        ),
    ];

    let check_suite = |base: &FoloOmniModel,
                       act: &Tensor,
                       mem: &Tensor,
                       dev: Device,
                       dt: DType,
                       tol: f32,
                       tag: &str,
                       subset: &[(&str, SampleConfig)]| {
        let mut m = base.clone_weights().unwrap();
        if dt != DType::F32 {
            m.to_dtype(dt).unwrap();
        }
        if dev != Device::Cpu {
            m.to_device(dev).unwrap();
        }
        m.eval();

        let ctx_d = ctx.to_dtype(dt).unwrap().to_device(dev).unwrap();
        let z0_d = z0.to_dtype(dt).unwrap().to_device(dev).unwrap();
        let mem_d = mem.to_dtype(dt).unwrap().to_device(dev).unwrap();
        let act_d = if act.dtype().is_float() {
            act.to_dtype(dt).unwrap().to_device(dev).unwrap()
        } else {
            act.to_device(dev).unwrap()
        };
        let pctx = {
            let _ng = no_grad();
            m.extract_perception_context(&ctx_d).unwrap()
        };

        for (name, scfg) in subset {
            let hoisted = {
                let _ng = no_grad();
                sample_next_frame_omni(&m, &ctx_d, &act_d, &z0_d, Some(&mem_d), Some(&pctx), scfg, true)
                    .unwrap()
            };
            let unhoisted = reference_sample_unhoisted(&m, &ctx_d, &act_d, &z0_d, Some(&mem_d), &pctx, scfg);
            assert_sample_outputs_close(&hoisted, &unhoisted, scfg, dt == DType::F16, tol, tag, name);
        }
    };

    // 1. CPU F32: full discrete sweep + continuous subset (`max_abs < 1e-5`), plus cross-check
    //    against `folo_world::sample_next_frame_from_noise_with_memory`.
    check_suite(&disc_model, &act_d, &mem_d, Device::Cpu, DType::F32, 1e-5, "cpu_f32_disc", &cases);
    check_suite(
        &cont_model,
        &act_c,
        &mem_c,
        Device::Cpu,
        DType::F32,
        1e-5,
        "cpu_f32_cont",
        &[cases[1], cases[8], cases[9], cases[11]],
    );
    {
        let _ng = no_grad();
        let scfg = SampleConfig::new(OdeSolver::Euler, 3).with_context_noise_level(0.15);
        let got =
            sample_next_frame_omni(&disc_model, &ctx, &act_d, &z0, Some(&mem_d), None, &scfg, true).unwrap();
        let world_ref =
            sample_next_frame_from_noise_with_memory(&disc_model, &ctx, &act_d, &z0, Some(&mem_d), &scfg)
                .unwrap();
        assert_max_abs(&got.frame, &world_ref.frame, 1e-5, "cpu_f32 hoisted vs folo_world euler_3");
    }

    // 2. Verify training / autograd API (`predict_velocity_omni` with per-sample distinct `[B]`
    //    `t` and `tau` vectors) remains intact and produces finite gradients.
    {
        let train_m = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2004);
        train_m.train();
        let t_vec = Tensor::from_slice(&[0.12f32, 0.73f32], [2]).unwrap();
        let tau_vec = Tensor::from_slice(&[0.0f32, 0.22f32], [2]).unwrap();
        let x_in = z0.detach().requires_grad_();
        let out = train_m
            .predict_velocity_omni(&x_in, &ctx, &t_vec, &tau_vec, &act_d, Some(&mem_d), None, true)
            .unwrap();
        let loss = out
            .velocity
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&out.future_pyramid.as_ref().unwrap().f3.square().unwrap().mean_all().unwrap())
            .unwrap();
        let grads = loss.backward().unwrap();
        let xg = grads.get(&x_in).expect("x_in grad").to_vec::<f32>().unwrap();
        assert!(xg.iter().all(|v| v.is_finite()) && xg.iter().any(|v| v.abs() > 1e-7));
        let named = train_m.named_parameters();
        let in_conv_p = &named.iter().find(|(n, _)| n == "dynamics.in_conv.weight").expect("in_conv param").1;
        let in_conv_g = grads.get(in_conv_p).expect("in_conv grad").to_vec::<f32>().unwrap();
        assert!(in_conv_g.iter().all(|v| v.is_finite()) && in_conv_g.iter().any(|v| v.abs() > 1e-7));
        let time_p = &named
            .iter()
            .find(|(n, _)| n == "dynamics.cond_embed.time_fc1.weight")
            .expect("time_fc1 param")
            .1;
        let time_g = grads.get(time_p).expect("time_fc1 grad").to_vec::<f32>().unwrap();
        assert!(time_g.iter().all(|v| v.is_finite()) && time_g.iter().any(|v| v.abs() > 1e-7));
    }

    // 3. GPU F32 (`max_abs < 2e-5`) and GPU F16 (`max_abs < 2e-3`).
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    check_suite(&disc_model, &act_d, &mem_d, dev, DType::F32, 2e-5, "gpu_f32_disc", &cases);
    check_suite(
        &cont_model,
        &act_c,
        &mem_c,
        dev,
        DType::F32,
        2e-5,
        "gpu_f32_cont",
        &[cases[1], cases[8], cases[9], cases[11]],
    );

    if gpu_supports_f16(dev) {
        check_suite(&disc_model, &act_d, &mem_d, dev, DType::F16, 2e-3, "gpu_f16_disc", &cases);
        check_suite(
            &cont_model,
            &act_c,
            &mem_c,
            dev,
            DType::F16,
            2e-3,
            "gpu_f16_cont",
            &[cases[1], cases[8], cases[9], cases[11]],
        );

        // 4. GPU `no_grad() + with_autocast(true, || sample_next_frame_omni(...))` with F32 master
        //    weights (simulating validation rollouts inside an AMP trainer).
        let mut gm32 = disc_model.clone_weights().unwrap();
        gm32.to_device(dev).unwrap();
        gm32.eval();
        let ctx_g = ctx.to_device(dev).unwrap();
        let z0_g = z0.to_device(dev).unwrap();
        let mem_g = mem_d.to_device(dev).unwrap();
        let act_g = act_d.to_device(dev).unwrap();
        let _ng = no_grad();
        with_autocast(true, || {
            let pctx_g = gm32.extract_perception_context(&ctx_g).unwrap();
            for (name, scfg) in [&cases[1], &cases[4], &cases[8], &cases[9]] {
                let hoisted = sample_next_frame_omni(
                    &gm32,
                    &ctx_g,
                    &act_g,
                    &z0_g,
                    Some(&mem_g),
                    Some(&pctx_g),
                    scfg,
                    true,
                )
                .unwrap();
                let unhoisted =
                    reference_sample_unhoisted(&gm32, &ctx_g, &act_g, &z0_g, Some(&mem_g), &pctx_g, scfg);
                assert_sample_outputs_close(&hoisted, &unhoisted, scfg, true, 2e-3, "gpu_amp_f16", name);
            }
        });
    }
}

#[test]
fn ode_hoist_constant_velocity_zero_std_cfg_rescale_cpu_and_gpu() {
    // Fresh unperturbed zero-init model (`out_conv == 0 => delta == 0`) with constant `ctx == 0`
    // and constant `z0 == 0.5` yields identical spatially constant velocities `v_cond == v_uncond`,
    // exercising the `std_cfg == 0` branch of `cfg_rescale` for both `0.7` and `1.0`.
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_object_prior(true);
    let base = FoloOmniModel::new(cfg, &mut Rng::seed(2050)).unwrap();
    base.eval();

    let ctx_cpu = Tensor::zeros([2, 6, 32, 32]);
    let z0_cpu = Tensor::full_with([2, 3, 32, 32], 0.5, DType::F32, Device::Cpu).unwrap();
    let mem_cpu = Tensor::zeros([2, 8, 4, 4]);
    let act_cpu = Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap();

    let scfgs = [
        ("cfg20_rescale07", SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(2.0).with_cfg_rescale(0.7)),
        ("cfg20_rescale10", SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(2.0).with_cfg_rescale(1.0)),
    ];

    let mut targets: Vec<(&str, Device, DType)> = vec![("cpu_f32", Device::Cpu, DType::F32)];
    let _gpu_guard = gpu().map(|dev| {
        targets.push(("gpu_f32", dev, DType::F32));
        if gpu_supports_f16(dev) {
            targets.push(("gpu_f16", dev, DType::F16));
        }
        gpu_plan_lock()
    });

    for (tag, dev, dt) in targets {
        let mut m = base.clone_weights().unwrap();
        if dt != DType::F32 {
            m.to_dtype(dt).unwrap();
        }
        if dev != Device::Cpu {
            m.to_device(dev).unwrap();
        }
        m.eval();
        let _ng = no_grad();
        let ctx_d = ctx_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap();
        let z0_d = z0_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap();
        let mem_d = mem_cpu.to_dtype(dt).unwrap().to_device(dev).unwrap();
        let act_d = act_cpu.to_device(dev).unwrap();
        let pctx = m.extract_perception_context(&ctx_d).unwrap();
        let tol = if dt == DType::F32 { 1e-5 } else { 2e-3 };

        for (name, scfg) in &scfgs {
            let hoisted =
                sample_next_frame_omni(&m, &ctx_d, &act_d, &z0_d, Some(&mem_d), Some(&pctx), scfg, true)
                    .unwrap();
            let unhoisted = reference_sample_unhoisted(&m, &ctx_d, &act_d, &z0_d, Some(&mem_d), &pctx, scfg);
            let vals = hoisted
                .frame
                .to_dtype(DType::F32)
                .unwrap()
                .to_device(Device::Cpu)
                .unwrap()
                .to_vec::<f32>()
                .unwrap();
            assert!(vals.iter().all(|v| v.is_finite()), "{tag} {name}: non-finite output on std_cfg == 0");
            assert_max_abs(&hoisted.frame, &unhoisted.frame, tol, &format!("{tag} {name} zero-std frame"));
            assert_max_abs(
                &hoisted.raw_frame,
                &unhoisted.raw_frame,
                tol,
                &format!("{tag} {name} zero-std raw_frame"),
            );
        }
    }
}

#[test]
fn gpu_forward_plans_replays_ode_hoist() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();

    let base_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2030);
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 11)];

    for (dt_label, dt) in [("F32", DType::F32), ("F16", DType::F16)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let mut gm = base_model.clone_weights().unwrap();
        if dt != DType::F32 {
            gm.to_dtype(dt).unwrap();
        }
        gm.to_device(dev).unwrap();
        gm.eval();

        // 1. OmniRolloutEngine across 1-step Euler, 3-step Euler, 2-step Midpoint, and
        //    3-step Euler CFG 1.5 + rescale 0.7: expect 3/3 post-record replays (5 steps total).
        let roll_cfgs = [
            ("euler1", SampleConfig::new(OdeSolver::Euler, 1)),
            ("euler3", SampleConfig::new(OdeSolver::Euler, 3)),
            ("midpoint2", SampleConfig::new(OdeSolver::Midpoint, 2)),
            (
                "euler3_cfg15_r07",
                SampleConfig::new(OdeSolver::Euler, 3).with_cfg_scale(1.5).with_cfg_rescale(0.7),
            ),
        ];
        for (name, scfg) in roll_cfgs {
            let mut eng = OmniRolloutEngine::new(gm.clone_weights().unwrap(), scfg, 99).unwrap();
            eng.reset_frames(&frames, Some(99)).unwrap();
            for step in 0..5 {
                let out = eng.step(&Action::Discrete(step % 4)).unwrap();
                let vals = out
                    .frame
                    .to_dtype(DType::F32)
                    .unwrap()
                    .to_device(Device::Cpu)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();
                assert!(vals.iter().all(|v| v.is_finite()), "{dt_label} {name} step {step} non-finite");
            }
            assert_eq!(
                eng.plan_replays(),
                3,
                "{dt_label} OmniRolloutEngine {name}: expected 3/3 replays, refusal={:?}",
                eng.plan_refusal()
            );
            assert!(eng.plan_refusal().is_none());
        }

        // 2. BatchedOmniRolloutEngine (B=4, 2-step Euler CFG 1.5): expect 3/3 replays (5 steps).
        let bcfg = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.5).with_cfg_rescale(0.7);
        let mut beng = BatchedOmniRolloutEngine::new(gm.clone_weights().unwrap(), bcfg, 4, 101).unwrap();
        beng.reset_broadcast(&frames, &[], Some(101)).unwrap();
        let acts = vec![Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)];
        for _ in 0..5 {
            let _ = beng.step_batch_latents(&acts).unwrap();
        }
        assert_eq!(
            beng.plan_replays(),
            3,
            "{dt_label} BatchedOmniRolloutEngine B=4 CFG: expected 3/3 replays, refusal={:?}",
            beng.plan_refusal()
        );
        assert!(beng.plan_refusal().is_none());
    }
}
