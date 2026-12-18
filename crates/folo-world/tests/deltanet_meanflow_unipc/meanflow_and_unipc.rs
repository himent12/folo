//! Tests for Split-MeanFlow (`meanflow_weight`, `split_meanflow_target`) and the 2nd-order
//! variable-step Adams-Bashforth / UniPC-2 multi-step ODE solver (`OdeSolver::UniPc2`).

use std::sync::Mutex;

use folo_core::rng::Rng;
use folo_core::{Device, Tensor, is_grad_enabled};
use folo_data::world::Action;
use folo_nn::optim::{AdamW, Optimizer, StandardGroups};
use folo_nn::{Module, TensorKind};
use folo_test_support::TestDir;
use folo_world::{
    FlowObjective, FlowObjectiveConfig, FlowWorldModel, OdeSolver, Result, RolloutEngine, SampleConfig,
    TimeSchedule, VelocityOutput, WorldModel, WorldModelConfig, WorldTrainConfig, WorldTrainer,
    sample_next_frame_from_noise, split_meanflow_target,
};

use super::common::{
    assert_close, bits, clone_flow_model, f32s, gpu, gpu_f16, perturb_layers, synth_disc_dataset, tiny_cfg,
    tiny_train_cfg, verify_bit_exact_resume,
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
    let mj = serde_json::to_string(&mf).unwrap();
    assert_eq!(serde_json::from_str::<FlowObjectiveConfig>(&mj).unwrap(), mf);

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
    let u_rm = Tensor::from_vec(vec![2.0f32, 4.0, -1.0, 3.0], [2, 1, 1, 2]).unwrap();
    let u_mt = Tensor::from_vec(vec![6.0f32, 0.0, 3.0, -5.0], [2, 1, 1, 2]).unwrap();
    let r = Tensor::from_slice(&[0.0f32, 0.1], [2]).unwrap();
    let m = Tensor::from_slice(&[0.25f32, 0.65], [2]).unwrap();
    let t = Tensor::from_slice(&[1.0f32, 0.9], [2]).unwrap();
    // Sample 0: w1 = 0.25, w2 = 0.75 => [0.25*2 + 0.75*6, 0.25*4 + 0.75*0] = [5.0, 1.0].
    // Sample 1: w1 = 0.55/0.80 = 0.6875, w2 = 0.25/0.80 = 0.3125 => [-0.6875+0.9375, 2.0625-1.5625] = [0.25, 0.5].
    let tgt = split_meanflow_target(&u_rm, &u_mt, &r, &m, &t).unwrap();
    assert!(!tgt.requires_grad());
    let want = Tensor::from_vec(vec![5.0f32, 1.0, 0.25, 0.5], [2, 1, 1, 2]).unwrap();
    assert_close(&tgt, &want, 1e-6, 1e-6, "split_meanflow_target");

    // Zero-weight bit-exact parity + zero extra RNG draws.
    let model = FlowWorldModel::new(tiny_cfg(16, 2, 3), &mut Rng::seed(11)).unwrap();
    let (x1, ctx, act) = (
        Tensor::randn([4, 3, 16, 16], 0.0, 0.5, &mut Rng::seed(12)),
        Tensor::randn([4, 6, 16, 16], 0.0, 0.5, &mut Rng::seed(13)),
        Tensor::from_slice(&[0u32, 1, 2, 1, 0, 2, 1, 0], [4, 2]).unwrap(),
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
    #[derive(Clone)]
    struct CallRec {
        batch: usize,
        grad: bool,
        ts: Vec<f32>,
    }
    struct ConstantVelModel {
        cfg: WorldModelConfig,
        vel: Tensor,
        calls: Mutex<Vec<CallRec>>,
    }
    impl Module for ConstantVelModel {
        fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
            f("vel", &self.vel, TensorKind::Parameter);
        }
    }
    impl WorldModel for ConstantVelModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x: &Tensor,
            _: &Tensor,
            t: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<VelocityOutput> {
            let (b, _, _, _) = x.dims4()?;
            self.calls.lock().unwrap().push(CallRec { batch: b, grad: is_grad_enabled(), ts: f32s(t) });
            Ok(VelocityOutput {
                velocity: self.vel.broadcast_to(x.dims())?.contiguous()?,
                reward: None,
                done_logits: None,
                memory_out: None,
            })
        }
    }

    let spy_cfg = tiny_cfg(8, 1, 2);
    let const_m = ConstantVelModel {
        cfg: spy_cfg.clone(),
        vel: Tensor::full([1, 3, 1, 1], 0.75).requires_grad_(),
        calls: Mutex::new(Vec::new()),
    };
    let obj_mf = FlowObjective::new(
        FlowObjectiveConfig { context_noise_prob: 0.0, cfg_drop_prob: 0.0, ..Default::default() }
            .with_meanflow(1.0, 0.5, 0.25),
    )
    .unwrap();
    let x1 = Tensor::randn([4, 3, 8, 8], 0.0, 0.4, &mut Rng::seed(21));
    let ctx = Tensor::randn([4, 3, 8, 8], 0.0, 0.4, &mut Rng::seed(22));
    let act = Tensor::from_slice(&[0u32, 1, 0, 1], [4]).unwrap();
    let fl = obj_mf.compute_loss(&const_m, &x1, &ctx, &act, None, None, &mut Rng::seed(23)).unwrap();
    assert!(fl.meanflow < 1e-10, "straight flow must have ~0 Split-MeanFlow loss, got {}", fl.meanflow);
    let calls = const_m.calls.lock().unwrap();
    assert_eq!(calls.len(), 4, "1 main + 2 detached teacher + 1 student");
    assert_eq!((calls[0].batch, calls[0].grad), (4, true));
    assert_eq!((calls[1].batch, calls[1].grad), (2, false));
    assert_eq!((calls[2].batch, calls[2].grad), (2, false));
    assert_eq!((calls[3].batch, calls[3].grad), (2, true));
    for (r_val, m_val) in calls[1].ts.iter().zip(&calls[2].ts) {
        assert!(*r_val >= 0.0 && *m_val > *r_val && *m_val <= 0.95, "r={r_val}, m={m_val}");
    }

    // 2. Curved parametric model: finite-difference grad_check on Split-MeanFlow loss +
    //    straightening of 1-NFE & 2-NFE rollouts.
    struct CurvedVelModel {
        cfg: WorldModelConfig,
        a: Tensor, // learned intercept
        b: Tensor, // learned slope (curved velocity v(t) = a + b * t)
    }
    impl Module for CurvedVelModel {
        fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
            f("a", &self.a, TensorKind::Parameter);
            f("b", &self.b, TensorKind::Parameter);
        }
    }
    impl WorldModel for CurvedVelModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x: &Tensor,
            _: &Tensor,
            t: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<VelocityOutput> {
            let (bs, _, _, _) = x.dims4()?;
            let t4 = t.reshape([bs, 1, 1, 1])?;
            let v = self.a.add(&self.b.mul(&t4)?)?.broadcast_to(x.dims())?.contiguous()?;
            Ok(VelocityOutput { velocity: v, reward: None, done_logits: None, memory_out: None })
        }
    }

    // Finite-difference grad_check with a frozen curved teacher so teacher target is fixed while
    // student `a` and `b` are perturbed.
    let teacher = CurvedVelModel {
        cfg: spy_cfg.clone(),
        a: Tensor::from_slice(&[0.2f32, -0.3, 0.5], [1, 3, 1, 1]).unwrap(),
        b: Tensor::from_slice(&[1.2f32, -0.8, 0.9], [1, 3, 1, 1]).unwrap(),
    };
    let student = CurvedVelModel {
        cfg: spy_cfg.clone(),
        a: Tensor::from_slice(&[0.1f32, -0.1, 0.2], [1, 3, 1, 1]).unwrap().requires_grad_(),
        b: Tensor::from_slice(&[0.7f32, -0.5, 0.4], [1, 3, 1, 1]).unwrap().requires_grad_(),
    };
    let obj_fd = FlowObjective::new(
        FlowObjectiveConfig {
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            l1_loss_weight: 0.0,
            edge_loss_weight: 0.0,
            ..Default::default()
        }
        .with_meanflow(0.75, 1.0, 0.25),
    )
    .unwrap();
    let fl_fd = obj_fd
        .compute_loss_with_teacher(&student, Some(&teacher), &x1, &ctx, &act, None, None, &mut Rng::seed(77))
        .unwrap();
    assert!(fl_fd.meanflow > 1e-4, "curved teacher/student must produce non-zero meanflow loss");
    let grads = fl_fd.total.backward().unwrap();
    let eps = 1e-3f32;
    for (label, param, is_a) in [("a", &student.a, true), ("b", &student.b, false)] {
        let ana = grads.get(param).unwrap().to_vec::<f32>().unwrap();
        let base = param.detach().to_vec::<f32>().unwrap();
        for idx in 0..base.len() {
            let (mut p, mut m) = (base.clone(), base.clone());
            p[idx] += eps;
            m[idx] -= eps;
            let eval_with = |vals: Vec<f32>| {
                let s_alt = CurvedVelModel {
                    cfg: spy_cfg.clone(),
                    a: if is_a {
                        Tensor::from_vec(vals.clone(), [1, 3, 1, 1]).unwrap()
                    } else {
                        student.a.detach()
                    },
                    b: if is_a { student.b.detach() } else { Tensor::from_vec(vals, [1, 3, 1, 1]).unwrap() },
                };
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
            };
            let fd = (eval_with(p) - eval_with(m)) / (2.0 * eps);
            assert!((ana[idx] - fd).abs() < 3e-3 + 2e-2 * fd.abs(), "{label}[{idx}]: {} vs {fd}", ana[idx]);
        }
    }

    // Curved-flow distillation: exact integral of teacher v(t) = a + b*t over [0, 1] is a + 0.5*b.
    // Training student with Split-MeanFlow straightens its 1-NFE prediction at t = 0 toward the chord!
    let student_distill = CurvedVelModel {
        cfg: spy_cfg.clone(),
        a: Tensor::from_slice(&[0.2f32, -0.3, 0.5], [1, 3, 1, 1]).unwrap().requires_grad_(),
        b: Tensor::from_slice(&[1.2f32, -0.8, 0.9], [1, 3, 1, 1]).unwrap().requires_grad_(),
    };
    let z0_eval = Tensor::zeros([1, 3, 8, 8]);
    let ctx_eval = Tensor::zeros([1, 3, 8, 8]);
    let act_eval = Tensor::from_slice(&[0u32], [1]).unwrap();
    let teacher_fine = sample_next_frame_from_noise(
        &teacher,
        &ctx_eval,
        &act_eval,
        &z0_eval,
        &SampleConfig::new(OdeSolver::Midpoint, 16),
    )
    .unwrap()
    .raw_frame;
    let err_before = {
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
    let groups = StandardGroups::from_module(&student_distill).into_groups(0.08, 0.9, 0.0);
    let mut opt = AdamW::new(groups).unwrap();
    let mut trng = Rng::seed(303);
    let obj_distill = FlowObjective::new(
        FlowObjectiveConfig {
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            t_zero_prob: 0.0,
            l1_loss_weight: 0.0,
            edge_loss_weight: 0.0,
            ..Default::default()
        }
        .with_meanflow(4.0, 1.0, 0.25),
    )
    .unwrap();
    for _ in 0..80 {
        let loss = obj_distill
            .compute_loss_with_teacher(
                &student_distill,
                Some(&teacher),
                &teacher_fine,
                &ctx_eval,
                &act_eval,
                None,
                None,
                &mut trng,
            )
            .unwrap();
        let g = loss.total.backward().unwrap();
        opt.step(&g).unwrap();
    }
    let err_after_frozen = {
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
    assert!(
        err_after_frozen < err_before * 0.5,
        "Split-MeanFlow (frozen curved teacher) must cut 1-NFE error >2x: {err_before} -> {err_after_frozen}"
    );

    // Self-distillation (teacher = None => detached student EMA/self bootstrapping) drives 1-NFE
    // error down even further as macro-intervals iteratively straighten.
    for _ in 0..80 {
        let loss = obj_distill
            .compute_loss(&student_distill, &teacher_fine, &ctx_eval, &act_eval, None, None, &mut trng)
            .unwrap();
        let g = loss.total.backward().unwrap();
        opt.step(&g).unwrap();
    }
    let err_after_self = {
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
    assert!(
        err_after_self < err_before * 0.15,
        "Split-MeanFlow self-distillation must cut 1-NFE error >6x: {err_before} -> {err_after_self}"
    );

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
        let mut amp_cfg = train_cfg;
        amp_cfg.device = dev;
        amp_cfg.amp = true;
        amp_cfg.epochs = 1;
        let sum = WorldTrainer::new(amp_cfg, ds, None).unwrap().train().unwrap();
        assert!(sum.final_train_loss.total.is_finite());
    }
}

#[test]
fn unipc2_analytical_second_order_convergence_and_gpu_parity() {
    // Nonlinear state- & time-dependent ODE:
    //   dx/dt = (t + 0.8 * cos(2 * t)) * x
    // Exact closed-form solution:
    //   x(t) = x(0) * exp(0.5 * t^2 + 0.4 * sin(2 * t))
    struct NonlinearOdeModel {
        cfg: WorldModelConfig,
        evals: Mutex<usize>,
    }
    impl Module for NonlinearOdeModel {}
    impl WorldModel for NonlinearOdeModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x: &Tensor,
            _: &Tensor,
            t: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> Result<VelocityOutput> {
            *self.evals.lock().unwrap() += 1;
            let tv = f32s(t)[0];
            let coeff = tv + 0.8 * (2.0 * tv).cos();
            Ok(VelocityOutput {
                velocity: x.mul_scalar(coeff)?,
                reward: None,
                done_logits: None,
                memory_out: None,
            })
        }
    }

    let cfg = tiny_cfg(8, 1, 2);
    let z0 = Tensor::full([1, 3, 8, 8], 1.0);
    let ctx = Tensor::zeros([1, 3, 8, 8]);
    let act = Tensor::from_slice(&[0u32], [1]).unwrap();
    let exact = (0.5f64 + 0.4 * 2.0f64.sin()).exp();

    let run = |solver: OdeSolver, schedule: TimeSchedule, steps: usize| -> (f64, usize) {
        let m = NonlinearOdeModel { cfg: cfg.clone(), evals: Mutex::new(0) };
        let sc =
            SampleConfig { clamp_output: false, ..SampleConfig::new(solver, steps).with_schedule(schedule) };
        let out = sample_next_frame_from_noise(&m, &ctx, &act, &z0, &sc).unwrap();
        let got = f64::from(f32s(&out.raw_frame)[0]);
        let nfe = *m.evals.lock().unwrap();
        ((got - exact).abs(), nfe)
    };

    // 1. Verify 1-step UniPc2 == 1-step Euler (exact 1 NFE).
    let (e1, nfe_e1) = run(OdeSolver::Euler, TimeSchedule::Uniform, 1);
    let (u1, nfe_u1) = run(OdeSolver::UniPc2, TimeSchedule::Uniform, 1);
    assert_eq!((nfe_e1, nfe_u1), (1, 1));
    assert!((e1 - u1).abs() < 1e-6);

    // 2. Prove O(dt^2) quadratic convergence on Uniform, Shifted(2.5), AND Cosine schedules
    //    at strictly 1 NFE/step, beating Euler dramatically at equal NFE!
    for (name, sched) in [
        ("uniform", TimeSchedule::Uniform),
        ("shifted", TimeSchedule::Shifted(2.5)),
        ("cosine", TimeSchedule::Cosine),
    ] {
        let mut euler_errs = Vec::new();
        let mut unipc_errs = Vec::new();
        for &n in &[4usize, 8, 16, 32, 64] {
            let (ee, en) = run(OdeSolver::Euler, sched, n);
            let (ue, un) = run(OdeSolver::UniPc2, sched, n);
            assert_eq!(en, n, "{name} Euler NFE");
            assert_eq!(un, n, "{name} UniPc2 must use strictly 1 NFE/step");
            euler_errs.push(ee);
            unipc_errs.push(ue);
        }
        // Empirical order of convergence when halving dt (32 -> 64): ~2x for Euler, ~4x for UniPc2.
        let euler_ratio = euler_errs[3] / euler_errs[4];
        let unipc_ratio = unipc_errs[3] / unipc_errs[4];
        assert!(
            euler_ratio > 1.85 && euler_ratio < 2.25,
            "{name}: expected O(dt) Euler ratio ~2, got {euler_ratio} ({euler_errs:?})"
        );
        assert!(
            unipc_ratio > 3.6,
            "{name}: expected O(dt^2) UniPc2 ratio ~4, got {unipc_ratio} ({unipc_errs:?})"
        );
        // At equal NFE, UniPc2 strictly beats Euler for all N >= 4 and by 4x-9x at N = 32, 64.
        for k in 0..euler_errs.len() {
            assert!(
                unipc_errs[k] < euler_errs[k],
                "{name}: UniPc2 must beat Euler at equal NFE idx {k}: unipc={unipc_errs:?} euler={euler_errs:?}"
            );
        }
        assert!(
            unipc_errs[3] < euler_errs[3] * 0.25 && unipc_errs[4] < euler_errs[4] * 0.15,
            "{name}: UniPc2 should strongly beat Euler at equal NFE: unipc={unipc_errs:?} euler={euler_errs:?}"
        );
    }

    // 3. Serde round-trip + aliases + wire WorldOdeSolver round-trip + plan_tag uniqueness.
    let sj = serde_json::to_string(&OdeSolver::UniPc2).unwrap();
    assert_eq!(sj, "\"unipc2\"");
    assert_eq!(serde_json::from_str::<OdeSolver>("\"unipc2\"").unwrap(), OdeSolver::UniPc2);
    assert_eq!(serde_json::from_str::<OdeSolver>("\"unipc\"").unwrap(), OdeSolver::UniPc2);
    assert_eq!(serde_json::from_str::<OdeSolver>("\"ab2\"").unwrap(), OdeSolver::UniPc2);
    assert_eq!(OdeSolver::UniPc2.to_api(), folo_api::WorldOdeSolver::UniPc2);
    assert_eq!(OdeSolver::from_api(folo_api::WorldOdeSolver::UniPc2).unwrap(), OdeSolver::UniPc2);
    assert_eq!(folo_api::WorldOdeSolver::parse("unipc2"), Some(folo_api::WorldOdeSolver::UniPc2));
    assert_ne!(OdeSolver::UniPc2.plan_tag(), OdeSolver::Euler.plan_tag());
    assert_ne!(OdeSolver::UniPc2.plan_tag(), OdeSolver::Midpoint.plan_tag());
    assert_ne!(OdeSolver::UniPc2.plan_tag(), OdeSolver::Heun.plan_tag());

    // 3b. Subnormal Shifted(1e-39) schedule must not overflow `dt / prev_dt` to NaN/Inf.
    let (tiny_err, tiny_nfe) = run(OdeSolver::UniPc2, TimeSchedule::Shifted(1e-39), 2);
    assert_eq!(tiny_nfe, 2);
    assert!(tiny_err.is_finite(), "Shifted(1e-39) UniPc2 produced non-finite error: {tiny_err}");

    // 4. Real FlowWorldModel + CFG + antithetic + RolloutEngine + GPU ForwardPlans parity.
    let mut rng = Rng::seed(808);
    let mcfg = tiny_cfg(32, 2, 4).with_reward_done(true);
    let cpu_m = FlowWorldModel::new(mcfg, &mut Rng::seed(81)).unwrap();
    perturb_layers(&cpu_m, 808, 0.15, &["out_conv.", "film.proj."]);
    let sc_cfg = SampleConfig::new(OdeSolver::UniPc2, 3)
        .with_schedule(TimeSchedule::Cosine)
        .with_cfg_scale(1.5)
        .with_cfg_rescale(0.7);
    let sc_anti = SampleConfig::new(OdeSolver::UniPc2, 2).with_antithetic_mean(true);
    let mut ce = RolloutEngine::new(clone_flow_model(&cpu_m, Device::Cpu), sc_cfg, 55).unwrap();
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    ce.reset_tensor(init_ctx.clone(), Some(55)).unwrap();
    let c1 = ce.step(&Action::Discrete(1)).unwrap();
    let c2 = ce.step_with_config(&Action::Discrete(2), &sc_anti).unwrap();
    assert!(f32s(&c1.frame).iter().all(|v| v.is_finite()) && f32s(&c2.frame).iter().all(|v| v.is_finite()));

    let Some(dev) = gpu() else { return };
    let mut ge = RolloutEngine::new(clone_flow_model(&cpu_m, dev), sc_cfg, 55).unwrap();
    ce.reset_tensor(init_ctx.clone(), Some(55)).unwrap();
    ge.reset_tensor(init_ctx, Some(55)).unwrap();
    for a in [1u32, 2, 3, 0] {
        let (sc, sg) = (ce.step(&Action::Discrete(a)).unwrap(), ge.step(&Action::Discrete(a)).unwrap());
        assert_close(&sg.frame, &sc.frame, 5e-3, 5e-3, "gpu unipc2 frame");
    }
    assert!(ge.plan_replays() >= 2, "UniPc2 GPU plan refusal={:?}", ge.plan_refusal());
    // Distinct plan key from Euler at same step count.
    let e_out = ge.step_with_config(&Action::Discrete(1), &SampleConfig::new(OdeSolver::Euler, 3)).unwrap();
    let u_out = ge.step_with_config(&Action::Discrete(1), &SampleConfig::new(OdeSolver::UniPc2, 3)).unwrap();
    assert_ne!(bits(&e_out.frame), bits(&u_out.frame));
}
