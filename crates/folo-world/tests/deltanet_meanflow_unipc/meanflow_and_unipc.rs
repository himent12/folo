//! Tests for Split-MeanFlow (`meanflow_weight`, `split_meanflow_target`) and the 2nd-order
//! variable-step Adams-Bashforth / UniPC-2 multi-step ODE solver (`OdeSolver::UniPc2`).

use std::sync::{Arc, Mutex};

use folo_core::rng::Rng;
use folo_core::{Device, Tensor};
use folo_data::world::Action;
use folo_nn::optim::{AdamW, Optimizer, StandardGroups};
use folo_test_support::TestDir;
use folo_world::{
    FlowObjective, FlowObjectiveConfig, OdeSolver, SampleConfig, TimeSchedule, WorldTrainConfig,
    WorldTrainer, sample_next_frame_from_noise, split_meanflow_target,
};

use super::common::{
    FnWorldModel, LinearVelSpy, assert_close, assert_finite_diff_1d, assert_serde_roundtrip, bits,
    clone_flow_model, f32s, flow_raw, gpu, gpu_f16, perturb_layers, rollout_e, synth_disc_dataset, t_f32,
    t_u32, tiny_cfg, tiny_train_cfg, vel_only, verify_bit_exact_resume,
};

#[test]
fn meanflow_config_serde_zero_parity_and_algebraic_identity() {
    let df = FlowObjectiveConfig::default();
    assert_eq!((df.meanflow_weight, df.meanflow_batch_fraction, df.meanflow_split_ratio), (0.0, 0.25, 0.25));
    assert!(df.validate().is_ok());
    let dj = serde_json::to_string(&df).unwrap();
    assert!(!dj.contains("meanflow_"), "default meanflow fields must be omitted on serde: {dj}");
    let legacy: FlowObjectiveConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(
        (legacy.meanflow_weight, legacy.meanflow_batch_fraction, legacy.meanflow_split_ratio),
        (0.0, 0.25, 0.25)
    );

    let mf = FlowObjectiveConfig::default()
        .with_meanflow(0.5, 0.5, 0.3)
        .with_meanflow_weight(0.25)
        .with_meanflow_batch_fraction(0.75)
        .with_meanflow_split_ratio(0.2);
    assert_eq!((mf.meanflow_weight, mf.meanflow_batch_fraction, mf.meanflow_split_ratio), (0.25, 0.75, 0.2));
    assert!(mf.validate().is_ok());
    assert_serde_roundtrip(&mf);

    for bad in [-0.01, f32::NAN, f32::INFINITY] {
        assert!(FlowObjectiveConfig::default().with_meanflow_weight(bad).validate().is_err());
    }
    for bad in [0.0, -0.1, 1.01, f32::NAN] {
        assert!(FlowObjectiveConfig::default().with_meanflow_batch_fraction(bad).validate().is_err());
    }
    for bad in [0.0, -0.1, 0.51, 1.0, f32::NAN] {
        assert!(FlowObjectiveConfig::default().with_meanflow_split_ratio(bad).validate().is_err());
    }

    // Algebraic interval-additivity identity: u_target = ((m-r)/(t-r))*u_rm + ((t-m)/(t-r))*u_mt.
    let tgt = split_meanflow_target(
        &t_f32(&[2.0, 4.0, -1.0, 3.0], [2, 1, 1, 2]),
        &t_f32(&[6.0, 0.0, 3.0, -5.0], [2, 1, 1, 2]),
        &t_f32(&[0.0, 0.1], [2]),
        &t_f32(&[0.25, 0.65], [2]),
        &t_f32(&[1.0, 0.9], [2]),
    )
    .unwrap();
    assert!(!tgt.requires_grad());
    assert_close(&tgt, &t_f32(&[5.0, 1.0, 0.25, 0.5], [2, 1, 1, 2]), 1e-6, 1e-6, "split_meanflow_target");

    // Zero-weight bit-exact parity + zero extra RNG draws.
    let model = flow_raw(tiny_cfg(16, 2, 3), 11);
    let (x1, ctx, act) = (
        Tensor::randn([4, 3, 16, 16], 0.0, 0.5, &mut Rng::seed(12)),
        Tensor::randn([4, 6, 16, 16], 0.0, 0.5, &mut Rng::seed(13)),
        t_u32(&[0, 1, 2, 1, 0, 2, 1, 0], [4, 2]),
    );
    let (mut ra, mut rb) = (Rng::seed(99), Rng::seed(99));
    let la = FlowObjective::new(FlowObjectiveConfig::default())
        .unwrap()
        .compute_loss(&model, &x1, &ctx, &act, None, None, &mut ra)
        .unwrap();
    let lb = FlowObjective::new(FlowObjectiveConfig::default().with_meanflow(0.0, 0.5, 0.25))
        .unwrap()
        .compute_loss_with_teacher(&model, Some(&model), &x1, &ctx, &act, None, None, &mut rb)
        .unwrap();
    assert_eq!(
        (la.meanflow, lb.meanflow, la.total_value.to_bits(), ra.next_u64()),
        (0.0, 0.0, lb.total_value.to_bits(), rb.next_u64())
    );
}

#[test]
fn meanflow_teacher_detachment_grad_check_straightening_and_resume() {
    // 1. Spy teacher/student call contract + zero loss on straight constant-velocity flow.
    let spy_cfg = tiny_cfg(8, 1, 2);
    let base_flow = FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        l1_loss_weight: 0.0,
        edge_loss_weight: 0.0,
        ..Default::default()
    };
    let const_m = LinearVelSpy::affine(&spy_cfg, Tensor::full([1, 3, 1, 1], 0.75).requires_grad_(), None);
    let obj_mf = FlowObjective::new(
        FlowObjectiveConfig { context_noise_prob: 0.0, cfg_drop_prob: 0.0, ..Default::default() }
            .with_meanflow(1.0, 0.5, 0.25),
    )
    .unwrap();
    let (x1, ctx, act) = (
        Tensor::randn([4, 3, 8, 8], 0.0, 0.4, &mut Rng::seed(21)),
        Tensor::randn([4, 3, 8, 8], 0.0, 0.4, &mut Rng::seed(22)),
        t_u32(&[0, 1, 0, 1], [4]),
    );
    let fl = obj_mf.compute_loss(&const_m, &x1, &ctx, &act, None, None, &mut Rng::seed(23)).unwrap();
    assert!(fl.meanflow < 1e-10, "straight flow must have ~0 Split-MeanFlow loss, got {}", fl.meanflow);
    let calls = const_m.calls.lock().unwrap();
    assert_eq!(
        calls.iter().map(|c| (c.batch, c.grad)).collect::<Vec<_>>(),
        [(4, true), (2, false), (2, false), (2, true)]
    );
    for (r_val, m_val) in calls[1].t.iter().zip(&calls[2].t) {
        assert!(*r_val >= 0.0 && *m_val > *r_val && *m_val <= 0.95, "r={r_val}, m={m_val}");
    }

    // 2. Curved parametric model: finite-difference grad_check on Split-MeanFlow loss + straightening.
    let teacher = LinearVelSpy::affine(
        &spy_cfg,
        t_f32(&[0.2, -0.3, 0.5], [1, 3, 1, 1]),
        Some(t_f32(&[1.2, -0.8, 0.9], [1, 3, 1, 1])),
    );
    let student = LinearVelSpy::affine(
        &spy_cfg,
        t_f32(&[0.1, -0.1, 0.2], [1, 3, 1, 1]).requires_grad_(),
        Some(t_f32(&[0.7, -0.5, 0.4], [1, 3, 1, 1]).requires_grad_()),
    );
    let obj_fd = FlowObjective::new(base_flow.clone().with_meanflow(0.75, 1.0, 0.25)).unwrap();
    let fl_fd = obj_fd
        .compute_loss_with_teacher(&student, Some(&teacher), &x1, &ctx, &act, None, None, &mut Rng::seed(77))
        .unwrap();
    assert!(fl_fd.meanflow > 1e-4, "curved teacher/student must produce non-zero meanflow loss");
    let grads = fl_fd.total.backward().unwrap();
    let sb = student.b.as_ref().unwrap();
    for (label, param, is_a) in [("a", &student.a, true), ("b", sb, false)] {
        assert_finite_diff_1d(
            &f32s(param),
            &f32s(grads.get(param).unwrap()),
            1e-3,
            3e-3,
            2e-2,
            0,
            label,
            |v| {
                let tv = Tensor::from_vec(v, [1, 3, 1, 1]).unwrap();
                let s_alt = LinearVelSpy::affine(
                    &spy_cfg,
                    if is_a { tv.clone() } else { student.a.detach() },
                    Some(if is_a { sb.detach() } else { tv }),
                );
                obj_fd
                    .compute_loss_with_teacher(
                        &s_alt,
                        Some(&teacher),
                        &x1,
                        &ctx,
                        &act,
                        None,
                        None,
                        &mut Rng::seed(77),
                    )
                    .unwrap()
                    .total_value
            },
        );
    }

    let student_distill = LinearVelSpy::affine(
        &spy_cfg,
        t_f32(&[0.2, -0.3, 0.5], [1, 3, 1, 1]).requires_grad_(),
        Some(t_f32(&[1.2, -0.8, 0.9], [1, 3, 1, 1]).requires_grad_()),
    );
    let (z0_eval, ctx_eval, act_eval) =
        (Tensor::zeros([1, 3, 8, 8]), Tensor::zeros([1, 3, 8, 8]), t_u32(&[0], [1]));
    let teacher_fine = sample_next_frame_from_noise(
        &teacher,
        &ctx_eval,
        &act_eval,
        &z0_eval,
        &SampleConfig::new(OdeSolver::Midpoint, 16),
    )
    .unwrap()
    .raw_frame;
    let student_error = || {
        let p = sample_next_frame_from_noise(
            &student_distill,
            &ctx_eval,
            &act_eval,
            &z0_eval,
            &SampleConfig::new(OdeSolver::Euler, 1),
        )
        .unwrap()
        .raw_frame;
        p.sub(&teacher_fine).unwrap().square().unwrap().mean_all().unwrap().item::<f32>().unwrap()
    };
    let err_before = student_error();
    let mut opt =
        AdamW::new(StandardGroups::from_module(&student_distill).into_groups(0.08, 0.9, 0.0)).unwrap();
    let mut trng = Rng::seed(303);
    let obj_distill = FlowObjective::new(
        FlowObjectiveConfig { t_zero_prob: 0.0, ..base_flow }.with_meanflow(4.0, 1.0, 0.25),
    )
    .unwrap();
    for (t_opt, factor, tag) in [(Some(&teacher), 0.5f32, "frozen"), (None, 0.15, "self")] {
        for _ in 0..80 {
            let loss = obj_distill
                .compute_loss_with_teacher(
                    &student_distill,
                    t_opt,
                    &teacher_fine,
                    &ctx_eval,
                    &act_eval,
                    None,
                    None,
                    &mut trng,
                )
                .unwrap();
            opt.step(&loss.total.backward().unwrap()).unwrap();
        }
        let err = student_error();
        assert!(err < err_before * factor, "Split-MeanFlow ({tag}): {err_before} -> {err}");
    }

    // 3. WorldTrainer bit-exact resume with Split-MeanFlow + GPU F16 AMP smoke.
    let dir = TestDir::new("world-meanflow-resume");
    let ds = synth_disc_dataset(16, &[5, 6, 7], false);
    let train_cfg = WorldTrainConfig {
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() }
            .with_meanflow(0.3, 0.5, 0.25),
        use_ema: true,
        ..tiny_train_cfg(16, 2, 3, 2)
    };
    verify_bit_exact_resume(&dir, train_cfg.clone(), ds.clone(), None);
    if let Some(dev) = gpu_f16() {
        let sum =
            WorldTrainer::new(WorldTrainConfig { device: dev, amp: true, epochs: 1, ..train_cfg }, ds, None)
                .unwrap()
                .train()
                .unwrap();
        assert!(sum.final_train_loss.total.is_finite());
    }
}

#[test]
fn unipc2_analytical_second_order_convergence_and_gpu_parity() {
    // dx/dt = (t + 0.8 * cos(2 * t)) * x  =>  x(t) = x(0) * exp(0.5 * t^2 + 0.4 * sin(2 * t))
    let (cfg, z0, ctx, act) =
        (tiny_cfg(8, 1, 2), Tensor::full([1, 3, 8, 8], 1.0), Tensor::zeros([1, 3, 8, 8]), t_u32(&[0], [1]));
    let exact = (0.5f64 + 0.4 * 2.0f64.sin()).exp();

    let run = |solver: OdeSolver, schedule: TimeSchedule, steps: usize| -> (f64, usize) {
        let evals = Arc::new(Mutex::new(0usize));
        let counter = evals.clone();
        let m = FnWorldModel::new(cfg.clone(), move |x, _, t, _, _| {
            *counter.lock().unwrap() += 1;
            let tv = f32s(t)[0];
            Ok(vel_only(x.mul_scalar(tv + 0.8 * (2.0 * tv).cos())?))
        });
        let sc =
            SampleConfig { clamp_output: false, ..SampleConfig::new(solver, steps).with_schedule(schedule) };
        let out = sample_next_frame_from_noise(&m, &ctx, &act, &z0, &sc).unwrap();
        let nfe = *evals.lock().unwrap();
        ((f64::from(f32s(&out.raw_frame)[0]) - exact).abs(), nfe)
    };

    // 1. Verify 1-step UniPc2 == 1-step Euler (exact 1 NFE).
    let ((e1, nfe_e1), (u1, nfe_u1)) =
        (run(OdeSolver::Euler, TimeSchedule::Uniform, 1), run(OdeSolver::UniPc2, TimeSchedule::Uniform, 1));
    assert_eq!((nfe_e1, nfe_u1), (1, 1));
    assert!((e1 - u1).abs() < 1e-6);

    // 2. Prove O(dt^2) quadratic convergence on Uniform, Shifted(2.5), AND Cosine schedules at 1 NFE/step.
    for (name, sched) in [
        ("uniform", TimeSchedule::Uniform),
        ("shifted", TimeSchedule::Shifted(2.5)),
        ("cosine", TimeSchedule::Cosine),
    ] {
        let (mut euler_errs, mut unipc_errs) = (Vec::new(), Vec::new());
        for &n in &[4usize, 8, 16, 32, 64] {
            let ((ee, en), (ue, un)) = (run(OdeSolver::Euler, sched, n), run(OdeSolver::UniPc2, sched, n));
            assert_eq!((en, un), (n, n), "{name} NFE");
            euler_errs.push(ee);
            unipc_errs.push(ue);
        }
        let (euler_ratio, unipc_ratio) = (euler_errs[3] / euler_errs[4], unipc_errs[3] / unipc_errs[4]);
        assert!(euler_ratio > 1.85 && euler_ratio < 2.25, "{name}: Euler ratio {euler_ratio}");
        assert!(unipc_ratio > 3.6, "{name}: UniPc2 ratio {unipc_ratio}");
        for k in 0..euler_errs.len() {
            assert!(unipc_errs[k] < euler_errs[k], "{name}: UniPc2 vs Euler idx {k}");
        }
        assert!(unipc_errs[3] < euler_errs[3] * 0.25 && unipc_errs[4] < euler_errs[4] * 0.15, "{name}");
    }

    // 3. Serde round-trip + aliases + wire WorldOdeSolver round-trip + plan_tag uniqueness.
    assert_eq!(serde_json::to_string(&OdeSolver::UniPc2).unwrap(), "\"unipc2\"");
    for alias in ["\"unipc2\"", "\"unipc\"", "\"ab2\""] {
        assert_eq!(serde_json::from_str::<OdeSolver>(alias).unwrap(), OdeSolver::UniPc2);
    }
    assert_eq!(
        (
            OdeSolver::UniPc2.to_api(),
            OdeSolver::from_api(folo_api::WorldOdeSolver::UniPc2).unwrap(),
            folo_api::WorldOdeSolver::parse("unipc2"),
        ),
        (folo_api::WorldOdeSolver::UniPc2, OdeSolver::UniPc2, Some(folo_api::WorldOdeSolver::UniPc2))
    );
    assert!(
        [OdeSolver::Euler, OdeSolver::Midpoint, OdeSolver::Heun]
            .into_iter()
            .all(|o| OdeSolver::UniPc2.plan_tag() != o.plan_tag())
    );
    let (tiny_err, tiny_nfe) = run(OdeSolver::UniPc2, TimeSchedule::Shifted(1e-39), 2);
    assert!(tiny_nfe == 2 && tiny_err.is_finite());

    // 4. Real FlowWorldModel + CFG + antithetic + RolloutEngine + GPU ForwardPlans parity.
    let mut rng = Rng::seed(808);
    let cpu_m = flow_raw(tiny_cfg(32, 2, 4).with_reward_done(true), 81);
    perturb_layers(&cpu_m, 808, 0.15, &["out_conv.", "film.proj."]);
    let sc_cfg = SampleConfig::new(OdeSolver::UniPc2, 3)
        .with_schedule(TimeSchedule::Cosine)
        .with_cfg_scale(1.5)
        .with_cfg_rescale(0.7);
    let sc_anti = SampleConfig::new(OdeSolver::UniPc2, 2).with_antithetic_mean(true);
    let mut ce = rollout_e(clone_flow_model(&cpu_m, Device::Cpu), sc_cfg, 55);
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    ce.reset_tensor(init_ctx.clone(), Some(55)).unwrap();
    let (c1, c2) = (
        ce.step(&Action::Discrete(1)).unwrap(),
        ce.step_with_config(&Action::Discrete(2), &sc_anti).unwrap(),
    );
    assert!(f32s(&c1.frame).iter().all(|v| v.is_finite()) && f32s(&c2.frame).iter().all(|v| v.is_finite()));

    let Some(dev) = gpu() else { return };
    let mut ge = rollout_e(clone_flow_model(&cpu_m, dev), sc_cfg, 55);
    ce.reset_tensor(init_ctx.clone(), Some(55)).unwrap();
    ge.reset_tensor(init_ctx, Some(55)).unwrap();
    for a in [1u32, 2, 3, 0] {
        let (sc, sg) = (ce.step(&Action::Discrete(a)).unwrap(), ge.step(&Action::Discrete(a)).unwrap());
        assert_close(&sg.frame, &sc.frame, 5e-3, 5e-3, "gpu unipc2 frame");
    }
    assert!(ge.plan_replays() >= 2, "UniPc2 GPU plan refusal={:?}", ge.plan_refusal());
    let e_out = ge.step_with_config(&Action::Discrete(1), &SampleConfig::new(OdeSolver::Euler, 3)).unwrap();
    let u_out = ge.step_with_config(&Action::Discrete(1), &SampleConfig::new(OdeSolver::UniPc2, 3)).unwrap();
    assert_ne!(bits(&e_out.frame), bits(&u_out.frame));
}
