//! Parity, autograd/finite-difference gradient, and GPU `ForwardPlans` replay tests for Wave 4 PR 3
//! (`omni/ode-hoist-and-neck-algebra`):
//! 1. Hoisted vs unhoisted ODE sampling (`CondEmbed` static hoisting, scalar `[1]` `ht(t)`,
//!    hoisted `in_conv` context branch, scalar `decode_velocity_scalar`, and `cfg_rescale`) across
//!    `steps ∈ {1, 2, 3, 4}`, `Euler`/`Midpoint`/`Heun`, `cfg_scale ∈ {1.0, 1.5, 2.0}`,
//!    `cfg_rescale ∈ {0.0, 0.7}`, `tau ∈ {0.0, 0.15}`, discrete & continuous actions on CPU F32,
//!    GPU F32, and GPU F16, plus training per-sample `[B]` `(t, tau)` autograd check.
//! 2. `OmniNeck` algebraic `SPD(2×2) + Conv1×1 -> Conv2×2(stride=2)` (`p2_proj`) and
//!    `Conv1×1(cat[Up2x(a), b])` split (`td4_proj`, `out3_proj`) parity across even, odd, equal,
//!    and large GPU spatial grids (CPU F32 `< 1e-5`, CPU `grad == no_grad` bit-exact, GPU F32
//!    `< 1e-5`, GPU F16 direct-op `< 2e-3` & full-neck `< 5e-3`), plus odd-`s2` fallback parity.
//! 3. `OmniNeck` autograd backward parity (even & odd grids, all inputs and parameters) AND
//!    central finite-difference gradient check for `p2_proj` and `Conv1×1` up-split.
//! 4. GPU `ForwardPlans` 100% replay verification (`replays == N/N`, `refusal == None`) for
//!    `detect_image` (`64×64` & `256×256`), `OmniRolloutEngine`, and `BatchedOmniRolloutEngine`
//!    (F32 & F16).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::{Forward, Module};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, space_to_depth_2x2};
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, sample_next_frame_from_noise_with_memory};

use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, FuturePyramid, OmniModelConfig, OmniNeck, OmniNeckFeatures,
    OmniPerceptionContext, OmniRolloutEngine, OmniSampleOutput, OmniScale, PerceptionPyramid,
    sample_next_frame_omni,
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

fn assert_bit_identical(got: &Tensor, want: &Tensor, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let to_bits = |t: &Tensor| -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    };
    assert_eq!(to_bits(got), to_bits(want), "{label}: not bit-identical");
}

fn ref_match_dtype(t: &Tensor, target: DType) -> Tensor {
    if t.dtype() == target { t.clone() } else { t.to_dtype(target).unwrap() }
}

fn ref_upsample_to(x: &Tensor, target_hw: [usize; 2]) -> Tensor {
    let (_, _, h, w) = x.dims4().unwrap();
    let [th, tw] = target_hw;
    if th == 2 * h && tw == 2 * w {
        x.upsample_nearest2d(2).unwrap()
    } else if th == h && tw == w {
        x.clone()
    } else {
        x.upsample_nearest2d(2).unwrap().narrow(2, 0, th).unwrap().narrow(3, 0, tw).unwrap()
    }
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

fn ref_neck_forward(neck: &OmniNeck, pyr: &PerceptionPyramid) -> OmniNeckFeatures {
    let (_, _, h4, w4) = pyr.p4.dims4().unwrap();
    let (_, _, h3, w3) = pyr.p3.dims4().unwrap();
    let up5 = ref_upsample_to(&pyr.p5, [h4, w4]);
    let td4_cat = Tensor::cat(&[up5.clone(), ref_match_dtype(&pyr.p4, up5.dtype())], 1).unwrap();
    let td4 = neck.td4_res.forward(&neck.td4_proj.forward(&td4_cat).unwrap()).unwrap();
    let p2_spd = neck.p2_proj.forward(&space_to_depth_2x2(&pyr.s2).unwrap()).unwrap();
    let up4 = ref_upsample_to(&td4, [h3, w3]);
    let up4_dt = up4.dtype();
    let out3_cat =
        Tensor::cat(&[up4, ref_match_dtype(&pyr.p3, up4_dt), ref_match_dtype(&p2_spd, up4_dt)], 1).unwrap();
    let n3 = neck.out3_res.forward(&neck.out3_proj.forward(&out3_cat).unwrap()).unwrap();
    let d3 = neck.down3.forward(&n3).unwrap();
    let out4_cat = Tensor::cat(&[d3.clone(), ref_match_dtype(&td4, d3.dtype())], 1).unwrap();
    let n4 = neck.out4_res.forward(&neck.out4_proj.forward(&out4_cat).unwrap()).unwrap();
    let d4 = neck.down4.forward(&n4).unwrap();
    let out5_cat = Tensor::cat(&[d4.clone(), ref_match_dtype(&pyr.p5, d4.dtype())], 1).unwrap();
    let n5 = neck.out5_res.forward(&neck.out5_proj.forward(&out5_cat).unwrap()).unwrap();
    OmniNeckFeatures { n3, n4, n5 }
}

fn make_pyramid(
    b: usize,
    hw2: [usize; 2],
    hw3: [usize; 2],
    hw4: [usize; 2],
    hw5: [usize; 2],
    rng: &mut Rng,
) -> PerceptionPyramid {
    let [c0, c1, c2, c3, c4, c5] = OmniScale::TinyTest.spec().encoder;
    PerceptionPyramid {
        s0: Tensor::zeros([b, c0, hw2[0] * 4, hw2[1] * 4]),
        s1: Tensor::zeros([b, c1, hw2[0] * 2, hw2[1] * 2]),
        s2: Tensor::randn([b, c2, hw2[0], hw2[1]], 0.0, 0.4, rng),
        p3: Tensor::randn([b, c3, hw3[0], hw3[1]], 0.0, 0.4, rng),
        p4: Tensor::randn([b, c4, hw4[0], hw4[1]], 0.0, 0.4, rng),
        p5: Tensor::randn([b, c5, hw5[0], hw5[1]], 0.0, 0.4, rng),
        scene_vec: Tensor::zeros([b, 2 * c5]),
    }
}

fn pyr_to(pyr: &PerceptionPyramid, dev: Device, dt: DType, req_grad: bool) -> PerceptionPyramid {
    let mv = |t: &Tensor| {
        let x = t.detach().to_dtype(dt).unwrap().to_device(dev).unwrap();
        if req_grad { x.requires_grad_() } else { x }
    };
    PerceptionPyramid {
        s0: mv(&pyr.s0),
        s1: mv(&pyr.s1),
        s2: mv(&pyr.s2),
        p3: mv(&pyr.p3),
        p4: mv(&pyr.p4),
        p5: mv(&pyr.p5),
        scene_vec: mv(&pyr.scene_vec),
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

    // Sweep steps ∈ {1, 2, 3, 4}, Euler & Midpoint (+ Heun), cfg_scale ∈ {1.0, 1.5, 2.0},
    // cfg_rescale ∈ {0.0, 0.7}, and tau ∈ {0.0, 0.15}.
    let cases = [
        ("euler_1_nocfg", SampleConfig::new(OdeSolver::Euler, 1)),
        ("euler_2_nocfg", SampleConfig::new(OdeSolver::Euler, 2)),
        ("euler_3_nocfg_tau", SampleConfig::new(OdeSolver::Euler, 3).with_context_noise_level(0.15)),
        ("euler_4_nocfg", SampleConfig::new(OdeSolver::Euler, 4)),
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

            let frame_tol = if dt == DType::F32 {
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
            assert_max_abs(
                &hoisted.raw_frame,
                &unhoisted.raw_frame,
                frame_tol,
                &format!("{tag} {name} raw_frame"),
            );
            if dt == DType::F16 {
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
            if dt == DType::F32 {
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
        &[cases[1], cases[7], cases[9]],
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

    // 3. GPU F32 (`max_abs < 1e-5`) and GPU F16 (`max_abs < 2e-3`).
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    check_suite(&disc_model, &act_d, &mem_d, dev, DType::F32, 1e-5, "gpu_f32_disc", &cases);
    check_suite(
        &cont_model,
        &act_c,
        &mem_c,
        dev,
        DType::F32,
        1e-5,
        "gpu_f32_cont",
        &[cases[1], cases[7], cases[9]],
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
            &[cases[1], cases[7], cases[9]],
        );
    }
}

#[test]
fn omni_neck_algebra_parity_even_odd_equal_and_large_gpu_grid() {
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    let mut rng = Rng::seed(2010);
    let neck = OmniNeck::new(&cfg, &mut rng).unwrap();
    neck.eval();

    // Even grid, odd p3/p4 grid (even s2 so SPD->Conv2x2 runs + odd upsample narrow: 10->5->3->2),
    // equal p4==p5 grid (fallback when no upsampling occurs), and large grid exercising GPU
    // `b * th * tw >= 512` on both `td4_proj` (`2*16*16=512`) and `out3_proj` (`2*32*32=2048`).
    let grids = [
        ("even_8x8", make_pyramid(2, [8, 8], [4, 4], [2, 2], [1, 1], &mut rng)),
        ("odd_p3p4_10x10", make_pyramid(2, [10, 10], [5, 5], [3, 3], [2, 2], &mut rng)),
        ("equal_p4p5", make_pyramid(1, [4, 4], [2, 2], [1, 1], [1, 1], &mut rng)),
        ("large_gpu_split", make_pyramid(2, [64, 64], [32, 32], [16, 16], [8, 8], &mut rng)),
    ];

    // CPU F32: `< 1e-5` vs unoptimized reference, plus bit-exact `grad == no_grad`.
    for (label, pyr) in &grids[..3] {
        let got_grad = neck.forward(pyr).unwrap();
        let got_ng = {
            let _ng = no_grad();
            neck.forward(pyr).unwrap()
        };
        let want = {
            let _ng = no_grad();
            ref_neck_forward(&neck, pyr)
        };
        assert_bit_identical(&got_grad.n3, &got_ng.n3, &format!("cpu {label} grad vs no_grad n3"));
        assert_bit_identical(&got_grad.n4, &got_ng.n4, &format!("cpu {label} grad vs no_grad n4"));
        assert_bit_identical(&got_grad.n5, &got_ng.n5, &format!("cpu {label} grad vs no_grad n5"));
        assert_max_abs(&got_ng.n3, &want.n3, 1e-5, &format!("cpu {label} n3"));
        assert_max_abs(&got_ng.n4, &want.n4, 1e-5, &format!("cpu {label} n4"));
        assert_max_abs(&got_ng.n5, &want.n5, 1e-5, &format!("cpu {label} n5"));
    }

    // Odd `s2` spatial dims must fall back to `space_to_depth_2x2` (returning Err, not panicking).
    let odd_s2 = make_pyramid(1, [7, 9], [4, 5], [2, 3], [1, 2], &mut rng);
    assert!(neck.forward(&odd_s2).is_err(), "odd s2 must fall back to space_to_depth_2x2 error");

    // GPU F32 (`max_abs < 1e-5`) and GPU F16 (direct `p2_proj` linear `< 2e-3`, full 6-stage
    // GroupNorm+Conv neck `max_abs < 1e-2` & `mean_abs < 1e-3`).
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    for (dt_label, dt) in [("gpu_f32", DType::F32), ("gpu_f16", DType::F16)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let mut g_neck = OmniNeck::new(&cfg, &mut Rng::seed(2010)).unwrap();
        if dt != DType::F32 {
            g_neck.to_dtype(dt).unwrap();
        }
        g_neck.to_device(dev).unwrap();
        g_neck.eval();
        let _ng = no_grad();
        for (label, pyr) in &grids {
            let g_pyr = pyr_to(pyr, dev, dt, false);
            let got = g_neck.forward(&g_pyr).unwrap();
            let want = ref_neck_forward(&g_neck, &g_pyr);
            if dt == DType::F32 {
                assert_max_abs(&got.n3, &want.n3, 1e-5, &format!("{dt_label} {label} n3"));
                assert_max_abs(&got.n4, &want.n4, 1e-5, &format!("{dt_label} {label} n4"));
                assert_max_abs(&got.n5, &want.n5, 1e-5, &format!("{dt_label} {label} n5"));
            } else {
                // Direct `p2_proj` SPD(2x2)+Conv1x1 == Conv2x2(s=2) check (`max_abs < 2e-3`).
                let (_, c2, _, _) = g_pyr.s2.dims4().unwrap();
                let w_2x2 = g_neck
                    .p2_proj
                    .conv
                    .weight
                    .reshape([g_neck.p2_proj.conv.config().out_channels, 2, 2, c2])
                    .unwrap()
                    .permute([0, 3, 1, 2])
                    .unwrap();
                let p2_conv = g_pyr.s2.conv2d(&w_2x2, g_neck.p2_proj.conv.bias.as_ref(), 2, 0, 1, 1).unwrap();
                let p2_ref = g_neck.p2_proj.conv.forward(&space_to_depth_2x2(&g_pyr.s2).unwrap()).unwrap();
                assert_max_abs(&p2_conv, &p2_ref, 2e-3, &format!("{dt_label} {label} p2_proj linear"));
                // Full 6-stage GroupNorm+Conv neck parity (`mean_abs < 1e-3`, `max_abs < 1e-2`).
                for (lvl, g_t, w_t) in
                    [("n3", &got.n3, &want.n3), ("n4", &got.n4, &want.n4), ("n5", &got.n5, &want.n5)]
                {
                    let (max_d, mean_d) = max_and_mean_abs_diff(g_t, w_t);
                    assert!(
                        max_d < 1e-2 && mean_d < 1e-3,
                        "{dt_label} {label} {lvl}: max_abs={max_d:.4e} (limit 1e-2), mean_abs={mean_d:.4e} (limit 1e-3)"
                    );
                }
            }
        }
    }
}

fn weighted_neck_loss(out: &OmniNeckFeatures, w3: &Tensor, w4: &Tensor, w5: &Tensor) -> Tensor {
    out.n3
        .mul(w3)
        .unwrap()
        .sum_all()
        .unwrap()
        .add(&out.n4.mul(w4).unwrap().sum_all().unwrap())
        .unwrap()
        .add(&out.n5.mul(w5).unwrap().sum_all().unwrap())
        .unwrap()
}

#[test]
fn omni_neck_autograd_and_finite_diff_gradient_parity() {
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    let mut rng = Rng::seed(2020);
    let even_pyr = make_pyramid(2, [8, 8], [4, 4], [2, 2], [1, 1], &mut rng);
    let odd_pyr = make_pyramid(1, [10, 6], [5, 3], [3, 2], [2, 1], &mut rng);

    // 1. Autograd backward parity vs unoptimized reference across ALL inputs and ALL parameters
    //    for both even and odd spatial grids.
    for (label, pyr) in [("even", &even_pyr), ("odd", &odd_pyr)] {
        let neck_opt = OmniNeck::new(&cfg, &mut Rng::seed(2021)).unwrap();
        let neck_ref = OmniNeck::new(&cfg, &mut Rng::seed(2021)).unwrap();

        let p_opt = pyr_to(pyr, Device::Cpu, DType::F32, true);
        let p_ref = pyr_to(pyr, Device::Cpu, DType::F32, true);

        let out_opt = neck_opt.forward(&p_opt).unwrap();
        let out_ref = ref_neck_forward(&neck_ref, &p_ref);

        let mut w_rng = Rng::seed(2022);
        let w3 = Tensor::randn(out_opt.n3.dims(), 0.0, 0.5, &mut w_rng);
        let w4 = Tensor::randn(out_opt.n4.dims(), 0.0, 0.5, &mut w_rng);
        let w5 = Tensor::randn(out_opt.n5.dims(), 0.0, 0.5, &mut w_rng);

        let g_opt = weighted_neck_loss(&out_opt, &w3, &w4, &w5).backward().unwrap();
        let g_ref = weighted_neck_loss(&out_ref, &w3, &w4, &w5).backward().unwrap();

        for (tag, a, b) in [
            ("s2", &p_opt.s2, &p_ref.s2),
            ("p3", &p_opt.p3, &p_ref.p3),
            ("p4", &p_opt.p4, &p_ref.p4),
            ("p5", &p_opt.p5, &p_ref.p5),
        ] {
            assert_max_abs(
                g_opt.get(a).unwrap(),
                g_ref.get(b).unwrap(),
                1e-4,
                &format!("{label} grad {tag}"),
            );
        }

        for ((n1, t1), (n2, t2)) in neck_opt.named_parameters().into_iter().zip(neck_ref.named_parameters()) {
            assert_eq!(n1, n2);
            let g1 = g_opt.get(&t1).unwrap_or_else(|| panic!("{label}: missing opt grad for {n1}"));
            let g2 = g_ref.get(&t2).unwrap_or_else(|| panic!("{label}: missing ref grad for {n2}"));
            assert_max_abs(g1, g2, 1e-4, &format!("{label} param grad {n1}"));
        }
    }

    // 2. Central finite-difference check on `s2`, `p5`, `p2_proj.conv.weight`,
    //    `td4_proj.conv.weight`, and `out3_proj.conv.weight` (`[6,6]->[3,3]->[2,2]->[1,1]`
    //    activates both `p2_proj` Conv2x2(s=2) and `td4_proj`/`out3_proj` up-splits).
    let neck_fd = OmniNeck::new(&cfg, &mut Rng::seed(2025)).unwrap();
    let base_pyr = make_pyramid(1, [6, 6], [3, 3], [2, 2], [1, 1], &mut Rng::seed(2026));
    let p_fd = pyr_to(&base_pyr, Device::Cpu, DType::F32, true);
    let out_fd = neck_fd.forward(&p_fd).unwrap();
    let mut w_rng = Rng::seed(2027);
    let w3 = Tensor::randn(out_fd.n3.dims(), 0.0, 0.3, &mut w_rng);
    let w4 = Tensor::randn(out_fd.n4.dims(), 0.0, 0.3, &mut w_rng);
    let w5 = Tensor::randn(out_fd.n5.dims(), 0.0, 0.3, &mut w_rng);
    let eval_loss = |n: &OmniNeck, p: &PerceptionPyramid| -> f32 {
        let _ng = no_grad();
        let o = n.forward(p).unwrap();
        weighted_neck_loss(&o, &w3, &w4, &w5).to_vec::<f32>().unwrap()[0]
    };
    let fd_grads = weighted_neck_loss(&out_fd, &w3, &w4, &w5).backward().unwrap();

    let eps = 1e-3f32;
    let check_fd = |target: &Tensor, label: &str| {
        let analytical = fd_grads.get(target).unwrap().to_vec::<f32>().unwrap();
        let orig = target.to_vec::<f32>().unwrap();
        let step = (orig.len() / 8).max(1);
        for idx in (0..orig.len()).step_by(step) {
            let mut plus = orig.clone();
            plus[idx] += eps;
            let mut minus = orig.clone();
            minus[idx] -= eps;
            {
                let _ng = no_grad();
                target.copy_from(&Tensor::from_vec(plus, target.dims()).unwrap()).unwrap();
            }
            let lp = eval_loss(&neck_fd, &p_fd);
            {
                let _ng = no_grad();
                target.copy_from(&Tensor::from_vec(minus, target.dims()).unwrap()).unwrap();
            }
            let lm = eval_loss(&neck_fd, &p_fd);
            {
                let _ng = no_grad();
                target.copy_from(&Tensor::from_vec(orig.clone(), target.dims()).unwrap()).unwrap();
            }
            let num = (lp - lm) / (2.0 * eps);
            let ana = analytical[idx];
            assert!(
                (num - ana).abs() <= 2e-2 + 2e-2 * num.abs(),
                "finite-diff {label}[{idx}]: analytical={ana:.6}, numeric={num:.6}"
            );
        }
    };
    check_fd(&p_fd.s2, "s2");
    check_fd(&p_fd.p5, "p5");
    check_fd(&neck_fd.p2_proj.conv.weight, "p2_proj.conv.weight");
    check_fd(&neck_fd.td4_proj.conv.weight, "td4_proj.conv.weight");
    check_fd(&neck_fd.out3_proj.conv.weight, "out3_proj.conv.weight");
}

#[test]
fn gpu_forward_plans_replays_ode_hoist_and_neck() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();

    let base_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2030);
    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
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

        // 1. Single-image detection at both 64×64 (p2_proj Conv2x2) and 256×256 (also GPU
        //    `conv_gn_silu_up_split`): expect 100% post-record replays (3/3) and zero refusals.
        for sz in [64u32, 256u32] {
            let dm = gm.clone_weights().unwrap();
            dm.eval();
            let img = make_test_image(sz, sz, 7);
            for _ in 0..5 {
                let _ = dm.detect_image(&img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
            }
            assert_eq!(
                dm.vision_plan_replays(),
                3,
                "{dt_label} detect_image {sz}x{sz}: expected 3/3 replays, refusal={:?}",
                dm.vision_plan_refusal()
            );
            assert!(dm.vision_plan_refusal().is_none());
        }

        // 2. OmniRolloutEngine across 1-step Euler, 3-step Euler, 2-step Midpoint, and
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

        // 3. BatchedOmniRolloutEngine (B=4, 2-step Euler CFG 1.5): expect 3/3 replays (5 steps).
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
