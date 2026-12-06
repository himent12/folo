//! Integration tests for Rectified-Flow Self-Consistency / Shortcut distillation loss and
//! Diffusion Forcing per-frame context noise augmentation across `FlowObjective`, `FlowWorldModel`,
//! `DiTWorldModel`, `WorldTrainer` (pixel, BPTT memory, Self-Forcing, and latent), checkpoint
//! resume, and GPU F16 AMP execution.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use folo_api::WorldEvent;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, is_grad_enabled, no_grad};
use folo_data::world::{ActionSpace, DoneFlag, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_nn::optim::{AdamW, Optimizer, StandardGroups};
use folo_nn::{Module, TensorKind};
use folo_test_support::TestDir;
use folo_world::{
    DiTScale, DiTWorldConfig, DiTWorldModel, FlowObjective, FlowObjectiveConfig, FlowWorldModel, OdeSolver,
    Result, SampleConfig, VelocityOutput, WorldActionConfig, WorldCheckpointParts, WorldModel,
    WorldModelConfig, WorldOptimizerChoice, WorldScale, WorldTrainConfig, WorldTrainer, WorldVae,
    WorldVaeConfig, apply_context_noise, resume_world_checkpoint, save_world_checkpoint,
};

fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors()
        .into_iter()
        .map(|nt| {
            let t = if nt.tensor.device().is_cpu() {
                nt.tensor
            } else {
                nt.tensor.to_device(Device::Cpu).unwrap()
            };
            (nt.name, t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect())
        })
        .collect()
}

fn synthetic_discrete_dataset(size: u32) -> Arc<InMemoryWorldDataset> {
    let mut episodes = Vec::new();
    for (ep, len) in [(0usize, 5usize), (1, 7), (2, 6)] {
        let mut frames = Vec::with_capacity(len);
        for f in 0..len {
            let r = ((ep * 70 + f * 29 + 15) % 255) as u8;
            let g = ((ep * 45 + f * 31 + 40) % 255) as u8;
            let b = ((230usize.saturating_sub(f * 23 + ep * 17)) % 255) as u8;
            frames.push(Image::new(size, size, [r, g, b]));
        }
        let steps = len - 1;
        let actions_discrete: Vec<u32> = (0..steps).map(|s| ((ep + s) % 3) as u32).collect();
        let rewards: Vec<f32> = (0..steps).map(|s| if s + 1 == steps { 1.0 } else { 0.1 }).collect();
        let mut dones = vec![DoneFlag::Running; steps];
        dones[steps - 1] = DoneFlag::Terminated;
        episodes.push(InMemoryEpisode {
            id: format!("disc_ep_{ep}"),
            frames,
            transitions: EpisodeTransitions {
                actions_discrete,
                actions_continuous: Vec::new(),
                rewards: Some(rewards),
                dones: Some(dones),
            },
            meta_json: None,
        });
    }
    Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: vec!["left".into(), "stay".into(), "right".into()] },
        fps: 10.0,
        resolution: [size, size],
        has_rewards: true,
        has_dones: true,
        episodes,
    })
}

fn train_one_epoch_stop(trainer: WorldTrainer) {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_cb = stop.clone();
    let mut tr = trainer.with_stop_flag(stop).with_event_callback(move |ev| {
        if let WorldEvent::Epoch(ep) = ev
            && ep.epoch == 1
        {
            stop_cb.store(true, Ordering::Release);
        }
    });
    assert_eq!(tr.train().unwrap().epochs_completed, 1);
}

fn base_pixel_cfg(context_len: usize) -> WorldTrainConfig {
    WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            context_len,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_reward_done(true),
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() },
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        optimizer: WorldOptimizerChoice::AdamW,
        epochs: 2,
        batch_size: 4,
        lr0: 2e-3,
        lrf: 0.1,
        warmup_iters: 1,
        bptt_steps: 1,
        self_forcing_prob: 0.5,
        use_ema: true,
        seed: 73,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..WorldTrainConfig::default()
    }
}

#[test]
fn config_validation_builders_and_legacy_serde_defaults() {
    let default_flow = FlowObjectiveConfig::default();
    assert_eq!(default_flow.shortcut_consistency_weight, 0.0);
    assert_eq!(default_flow.shortcut_dt, 0.25);
    assert_eq!(default_flow.shortcut_batch_fraction, 0.25);
    assert!(default_flow.validate().is_ok());

    let built_flow = FlowObjectiveConfig::default()
        .with_shortcut_consistency(0.5, 0.5, 1.0)
        .with_shortcut_consistency_weight(0.25)
        .with_shortcut_dt(0.125)
        .with_shortcut_batch_fraction(0.5);
    assert_eq!(built_flow.shortcut_consistency_weight, 0.25);
    assert_eq!(built_flow.shortcut_dt, 0.125);
    assert_eq!(built_flow.shortcut_batch_fraction, 0.5);
    assert!(built_flow.validate().is_ok());

    // Invalid shortcut_consistency_weight.
    for bad in [-0.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let cfg = FlowObjectiveConfig::default().with_shortcut_consistency_weight(bad);
        assert!(cfg.validate().is_err(), "shortcut_consistency_weight={bad} must fail validation");
    }

    // Invalid shortcut_dt (must be in (0.0, 0.5]).
    for bad in [0.0, -0.25, 0.5001, 1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let cfg = FlowObjectiveConfig::default().with_shortcut_dt(bad);
        assert!(cfg.validate().is_err(), "shortcut_dt={bad} must fail validation");
    }
    for ok in [0.01, 0.25, 0.5] {
        assert!(FlowObjectiveConfig::default().with_shortcut_dt(ok).validate().is_ok());
    }

    // Invalid shortcut_batch_fraction (must be in (0.0, 1.0]).
    for bad in [0.0, -0.1, 1.0001, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let cfg = FlowObjectiveConfig::default().with_shortcut_batch_fraction(bad);
        assert!(cfg.validate().is_err(), "shortcut_batch_fraction={bad} must fail validation");
    }
    for ok in [0.01, 0.25, 1.0] {
        assert!(FlowObjectiveConfig::default().with_shortcut_batch_fraction(ok).validate().is_ok());
    }

    // WorldTrainConfig::context_noise_std validation.
    let default_train = WorldTrainConfig::default();
    assert_eq!(default_train.context_noise_std, 0.0);
    assert!(default_train.validate().is_ok());
    assert!(WorldTrainConfig::default().with_context_noise_std(0.15).validate().is_ok());
    for bad in [-0.001, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let cfg = WorldTrainConfig::default().with_context_noise_std(bad);
        assert!(cfg.validate().is_err(), "context_noise_std={bad} must fail validation");
    }

    // Legacy JSON deserialization defaults and `shortcut_fraction` alias.
    let legacy_flow: FlowObjectiveConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(legacy_flow.shortcut_consistency_weight, 0.0);
    assert_eq!(legacy_flow.shortcut_dt, 0.25);
    assert_eq!(legacy_flow.shortcut_batch_fraction, 0.25);

    let alias_flow: FlowObjectiveConfig = serde_json::from_str(r#"{"shortcut_fraction": 0.5}"#).unwrap();
    assert_eq!(alias_flow.shortcut_batch_fraction, 0.5);

    let legacy_train: WorldTrainConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(legacy_train.context_noise_std, 0.0);
    assert_eq!(legacy_train.flow.shortcut_consistency_weight, 0.0);

    // apply_context_noise argument validation.
    let ctx = Tensor::zeros([2, 6, 8, 8]);
    let mut rng = Rng::seed(1);
    assert!(apply_context_noise(&ctx, 2, 3, -0.1, false, &mut rng).is_err());
    assert!(apply_context_noise(&ctx, 2, 3, f32::NAN, false, &mut rng).is_err());
    assert!(apply_context_noise(&ctx, 0, 3, 0.1, false, &mut rng).is_err());
    assert!(apply_context_noise(&ctx, 2, 0, 0.1, false, &mut rng).is_err());
    assert!(apply_context_noise(&ctx, 3, 3, 0.1, false, &mut rng).is_err());
}

#[test]
fn exact_zero_weight_and_zero_noise_parity_and_legacy_checkpoint_compat() {
    let dir = TestDir::new("world-shortcut-df-zero-parity");

    // 1. FlowObjective bit-exact parity and RNG preservation when shortcut_consistency_weight == 0.0.
    let model_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_reward_done(true);
    let model = FlowWorldModel::new(model_cfg, &mut Rng::seed(11)).unwrap();
    let x1 = Tensor::randn([4, 3, 16, 16], 0.0, 0.5, &mut Rng::seed(12));
    let ctx = Tensor::randn([4, 6, 16, 16], 0.0, 0.5, &mut Rng::seed(13));
    let act = Tensor::from_slice(&[0u32, 1, 2, 1, 0, 2, 1, 0], [4, 2]).unwrap();
    let rew = Tensor::from_slice(&[0.0f32, 0.5, -0.2, 1.0], [4]).unwrap();
    let done = Tensor::from_slice(&[0u8, 0, 0, 1], [4]).unwrap();

    let obj_base = FlowObjective::new(FlowObjectiveConfig::default()).unwrap();
    let obj_zero =
        FlowObjective::new(FlowObjectiveConfig::default().with_shortcut_consistency(0.0, 0.5, 1.0)).unwrap();

    let mut rng_a = Rng::seed(99);
    let mut rng_b = Rng::seed(99);
    let la = obj_base.compute_loss(&model, &x1, &ctx, &act, Some(&rew), Some(&done), &mut rng_a).unwrap();
    let lb = obj_zero
        .compute_loss_with_teacher(&model, Some(&model), &x1, &ctx, &act, Some(&rew), Some(&done), &mut rng_b)
        .unwrap();
    assert_eq!(la.shortcut, 0.0);
    assert_eq!(lb.shortcut, 0.0);
    assert_eq!(la.velocity.to_bits(), lb.velocity.to_bits());
    assert_eq!(la.reward.to_bits(), lb.reward.to_bits());
    assert_eq!(la.done.to_bits(), lb.done.to_bits());
    assert_eq!(la.total_value.to_bits(), lb.total_value.to_bits());
    assert_eq!(rng_a.next_u64(), rng_b.next_u64(), "zero shortcut weight must consume zero extra RNG");

    // 2. apply_context_noise(noise_std = 0.0) is bit-exact and consumes zero RNG.
    let mut rng_c = Rng::seed(101);
    let mut rng_d = Rng::seed(101);
    let ctx_noop = apply_context_noise(&ctx, 2, 3, 0.0, false, &mut rng_c).unwrap();
    assert_eq!(ctx_noop.to_vec::<f32>().unwrap(), ctx.to_vec::<f32>().unwrap());
    assert_eq!(rng_c.next_u64(), rng_d.next_u64());

    // 3. WorldTrainer (single-step + BPTT) bit-exact parity and legacy checkpoint compat.
    let ds = synthetic_discrete_dataset(16);
    let ref_cfg = base_pixel_cfg(2);
    let mut full = WorldTrainer::new(ref_cfg.clone(), ds.clone(), None).unwrap();
    let full_sum = full.train().unwrap();
    let full_live = state_bits(full.model());
    let full_ema = state_bits(full.ema_model().unwrap());

    let explicit_zero_cfg = WorldTrainConfig {
        flow: ref_cfg.flow.clone().with_shortcut_consistency(0.0, 0.25, 0.25),
        context_noise_std: 0.0,
        ..ref_cfg.clone()
    };
    let mut tr_zero = WorldTrainer::new(explicit_zero_cfg, ds.clone(), None).unwrap();
    let sum_zero = tr_zero.train().unwrap();
    assert_eq!(sum_zero.final_train_loss.total.to_bits(), full_sum.final_train_loss.total.to_bits());
    assert_eq!(state_bits(tr_zero.model()), full_live);
    assert_eq!(state_bits(tr_zero.ema_model().unwrap()), full_ema);

    // Strip new keys from saved epoch-1 checkpoint and verify legacy resume is bit-exact.
    let ep1_dir = dir.join("ep1");
    let p1 = WorldTrainer::new(
        WorldTrainConfig { save_dir: Some(ep1_dir.clone()), ..ref_cfg.clone() },
        ds.clone(),
        None,
    )
    .unwrap();
    train_one_epoch_stop(p1);

    let src_ckpt = ep1_dir.join("weights/last.folo");
    let legacy_ckpt = dir.join("legacy.folo");
    let tmp_model = FlowWorldModel::new(ref_cfg.model.clone(), &mut Rng::seed(1)).unwrap();
    let mut tmp_opt = ref_cfg.build_optimizer(&tmp_model).unwrap();
    let mut tmp_ema =
        folo_nn::ModelEma::with_power(tmp_model.clone_structure(2).unwrap(), &tmp_model, ref_cfg.ema_power)
            .unwrap();
    let resumed_raw =
        resume_world_checkpoint(&src_ckpt, &tmp_model, tmp_opt.as_mut(), Some(&mut tmp_ema)).unwrap();
    let mut legacy_json = resumed_raw.resumed.train_config.clone();
    if let Some(obj) = legacy_json.as_object_mut() {
        obj.remove("context_noise_std");
        if let Some(flow_obj) = obj.get_mut("flow").and_then(|v| v.as_object_mut()) {
            flow_obj.remove("shortcut_consistency_weight");
            flow_obj.remove("shortcut_dt");
            flow_obj.remove("shortcut_batch_fraction");
        }
    }
    save_world_checkpoint(
        &legacy_ckpt,
        &WorldCheckpointParts {
            model: &tmp_model,
            meta: &resumed_raw.meta,
            ema: Some(&tmp_ema),
            optimizer: tmp_opt.as_ref(),
            schedule: &resumed_raw.resumed.schedule,
            scaler: resumed_raw.scaler.as_ref(),
            rng: &resumed_raw.resumed.rng,
            epoch: resumed_raw.resumed.epoch,
            best: resumed_raw.resumed.best,
            best_from_val: resumed_raw.best_from_val.unwrap_or(false),
            train_config: &legacy_json,
            metrics: None,
        },
    )
    .unwrap();

    // Resuming legacy checkpoint with default zeros must match bit-exact.
    let mut resumed = WorldTrainer::resume(&legacy_ckpt, ref_cfg.clone(), ds.clone(), None).unwrap();
    let res_sum = resumed.train().unwrap();
    assert_eq!(res_sum.final_train_loss.total.to_bits(), full_sum.final_train_loss.total.to_bits());
    assert_eq!(state_bits(resumed.model()), full_live);
    assert_eq!(state_bits(resumed.ema_model().unwrap()), full_ema);

    // Mismatched `context_noise_std` or `shortcut_consistency_weight` must be rejected on resume.
    assert!(
        WorldTrainer::resume(&legacy_ckpt, ref_cfg.clone().with_context_noise_std(0.1), ds.clone(), None)
            .is_err()
    );
    let bad_sc =
        WorldTrainConfig { flow: ref_cfg.flow.clone().with_shortcut_consistency_weight(0.25), ..ref_cfg };
    assert!(WorldTrainer::resume(&legacy_ckpt, bad_sc, ds, None).is_err());
}

#[test]
fn shortcut_teacher_is_detached_and_improves_few_step_curved_flow_accuracy() {
    #[derive(Clone)]
    struct CallInfo {
        batch: usize,
        grad_enabled: bool,
        t_vals: Vec<f32>,
        x_vals: Vec<f32>,
    }

    /// Curved & optionally state-dependent velocity field: `v(x, t) = param + state_gain * x + curve * t`.
    struct CurvedFlowSpy {
        cfg: WorldModelConfig,
        param: Tensor,
        state_gain: f32,
        curve: f32,
        calls: Mutex<Vec<CallInfo>>,
    }

    impl CurvedFlowSpy {
        fn new(cfg: &WorldModelConfig, param: f32, state_gain: f32, curve: f32, grad: bool) -> Self {
            let p = Tensor::from_slice(&[param], [1, 1, 1, 1]).unwrap();
            Self {
                cfg: cfg.clone(),
                param: if grad { p.requires_grad_() } else { p },
                state_gain,
                curve,
                calls: Mutex::new(Vec::new()),
            }
        }
    }

    impl Module for CurvedFlowSpy {
        fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
            f("param", &self.param, TensorKind::Parameter);
        }
    }

    impl WorldModel for CurvedFlowSpy {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            _context: &Tensor,
            t: &Tensor,
            _tau: &Tensor,
            _action: &Tensor,
        ) -> Result<VelocityOutput> {
            let (b, c, h, w) = x_t.dims4()?;
            self.calls.lock().unwrap().push(CallInfo {
                batch: b,
                grad_enabled: is_grad_enabled(),
                t_vals: t.detach().to_vec::<f32>()?,
                x_vals: x_t.detach().to_vec::<f32>()?,
            });
            let mut velocity = self.param.broadcast_to([b, c, h, w])?.contiguous()?;
            if self.state_gain != 0.0 {
                velocity = velocity.add(&x_t.mul_scalar(self.state_gain)?)?;
            }
            if self.curve != 0.0 {
                let t4 = t.reshape([b, 1, 1, 1])?.broadcast_to([b, c, h, w])?;
                velocity = velocity.add(&t4.mul_scalar(self.curve)?)?;
            }
            Ok(VelocityOutput { velocity, reward: None, done_logits: None, memory_out: None })
        }
    }

    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [8, 8],
        2,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_reward_done(false);
    let x1 = Tensor::zeros([4, 3, 8, 8]);
    let ctx = Tensor::zeros([4, 6, 8, 8]);
    let act = Tensor::from_slice(&[0u32, 1, 0, 1], [4]).unwrap();

    // 1. Straight-line flow (curve == 0.0, student == teacher) gives exact zero shortcut loss,
    //    teacher runs strictly under no_grad, and sub-batch fraction slices B=4 -> k=1.
    let straight_student = CurvedFlowSpy::new(&cfg, 0.75, 0.0, 0.0, true);
    let straight_teacher = CurvedFlowSpy::new(&cfg, 0.75, 0.0, 0.0, true);
    let obj_sub = FlowObjective::new(
        FlowObjectiveConfig {
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            x1_loss_weighting: false,
            l1_loss_weight: 0.0,
            edge_loss_weight: 0.0,
            ..Default::default()
        }
        .with_shortcut_consistency(1.0, 0.25, 0.25),
    )
    .unwrap();
    let straight_loss = obj_sub
        .compute_loss_with_teacher(
            &straight_student,
            Some(&straight_teacher),
            &x1,
            &ctx,
            &act,
            None,
            None,
            &mut Rng::seed(1),
        )
        .unwrap();
    assert!(
        straight_loss.shortcut < 1e-10,
        "straight flow shortcut loss must be ~0, got {}",
        straight_loss.shortcut
    );
    let t_calls = straight_teacher.calls.lock().unwrap().clone();
    let s_calls = straight_student.calls.lock().unwrap().clone();
    assert_eq!(t_calls.len(), 2, "teacher must run 2 half-steps");
    assert!(t_calls.iter().all(|c| !c.grad_enabled && c.batch == 1), "teacher must run under no_grad on k=1");
    assert!(
        (t_calls[1].t_vals[0] - (t_calls[0].t_vals[0] + 0.25)).abs() < 1e-6,
        "teacher step 2 must evaluate at t + dt"
    );
    assert_eq!(s_calls.len(), 2, "student must run primary flow (B=4) + shortcut (k=1)");
    assert!(s_calls[0].grad_enabled && s_calls[0].batch == 4);
    assert!(s_calls[1].grad_enabled && s_calls[1].batch == 1);

    let grads = straight_loss.total.backward().unwrap();
    assert!(grads.get(&straight_student.param).is_some(), "student must receive gradients");
    assert!(grads.get(&straight_teacher.param).is_none(), "detached teacher must receive zero gradients");

    // 1b. State-dependent teacher verifies `x_mid = x_t + dt * v_1` and exact chord target
    //     `v_target = 0.5 * (v_1 + v_2)` (catches any broken midpoint update), and small `dt = 0.01`
    //     respects the `t_mid <= 0.95` cap.
    let state_spy = CurvedFlowSpy::new(&cfg, 0.4, 1.5, 0.0, true);
    let obj_state = FlowObjective::new(
        FlowObjectiveConfig {
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            x1_loss_weighting: false,
            l1_loss_weight: 0.0,
            edge_loss_weight: 0.0,
            ..Default::default()
        }
        .with_shortcut_consistency(1.0, 0.25, 0.5),
    )
    .unwrap();
    let fl_state =
        obj_state.compute_loss(&state_spy, &x1, &ctx, &act, None, None, &mut Rng::seed(3)).unwrap();
    let st_calls = state_spy.calls.lock().unwrap().clone();
    // [1]=teacher1(x_t), [2]=teacher2(x_mid = x_t + 0.25 * (0.4 + 1.5 * x_t)).
    let mut expected_sc_mse = 0.0f64;
    for (&xt, &xm) in st_calls[1].x_vals.iter().zip(st_calls[2].x_vals.iter()) {
        let v1 = 0.4f32 + 1.5 * xt;
        let expected_xm = xt + 0.25 * v1;
        assert!((xm - expected_xm).abs() < 1e-5, "teacher step 2 x_mid {xm} != x_t + dt*v_1 {expected_xm}");
        let v2 = 0.4f32 + 1.5 * expected_xm;
        let v_tgt = 0.5 * (v1 + v2);
        let diff = (v1 - v_tgt) as f64;
        expected_sc_mse += diff * diff;
    }
    expected_sc_mse /= st_calls[1].x_vals.len() as f64;
    assert!(
        (fl_state.shortcut as f64 - expected_sc_mse).abs() < 1e-4,
        "state-dependent shortcut MSE {} != expected {expected_sc_mse}",
        fl_state.shortcut
    );
    let small_dt_spy = CurvedFlowSpy::new(&cfg, 0.4, 0.0, 0.0, true);
    let obj_small_dt =
        FlowObjective::new(obj_state.config().clone().with_shortcut_consistency(1.0, 0.01, 1.0)).unwrap();
    let _ =
        obj_small_dt.compute_loss(&small_dt_spy, &x1, &ctx, &act, None, None, &mut Rng::seed(23)).unwrap();
    let small_t_mids = &small_dt_spy.calls.lock().unwrap()[2].t_vals;
    assert!(
        small_t_mids.iter().all(|&tm| tm <= 0.95 + 1e-6) && small_t_mids.iter().any(|&tm| tm > 0.90),
        "small dt = 0.01 must sample near upper bound while capping t_mid <= 0.95: {small_t_mids:?}"
    );

    // 2. Finite-difference gradient check with self-teacher (teacher = None) proving teacher path is
    //    strictly detached: d(shortcut_loss)/d(param) == 2 * (v_pred - v_target_detached) == -curve * dt
    //    for dt = 0.5 (t_sc = 0.0, t_mid = 0.5, v_1 = p, v_2 = p + 0.5*curve, v_target = p + 0.25*curve,
    //    so v_pred - v_target = -0.25*curve -> d/dp((p - v_target_det)^2) = -0.5*curve).
    //    If teacher were NOT detached, `v_pred - v_target` would cancel `p` and yield gradient 0.0!
    let curve = 2.0f32;
    let p_val = 0.3f32;
    let self_spy = CurvedFlowSpy::new(&cfg, p_val, 0.0, curve, true);
    let obj_dt05 = FlowObjective::new(
        FlowObjectiveConfig {
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            t_zero_prob: 1.0,
            x1_loss_weighting: false,
            l1_loss_weight: 0.0,
            edge_loss_weight: 0.0,
            ..Default::default()
        }
        .with_shortcut_consistency(1.0, 0.5, 1.0),
    )
    .unwrap();
    let fl_det = obj_dt05.compute_loss(&self_spy, &x1, &ctx, &act, None, None, &mut Rng::seed(5)).unwrap();
    let self_calls = self_spy.calls.lock().unwrap().clone();
    // Calls: [0]=primary(grad), [1]=teacher1(no_grad, t=0.0), [2]=teacher2(no_grad, t=0.5), [3]=student(grad, t=0.0).
    assert_eq!(self_calls.len(), 4);
    assert!(!self_calls[1].grad_enabled && !self_calls[2].grad_enabled);
    assert_eq!(self_calls[1].t_vals, vec![0.0; 4]);
    assert_eq!(self_calls[2].t_vals, vec![0.5; 4]);
    let expected_sc = (0.25 * curve).powi(2);
    assert!((fl_det.shortcut - expected_sc).abs() < 1e-5, "got {} expected {expected_sc}", fl_det.shortcut);

    // Separate pure shortcut-only gradient check (using teacher = None, comparing weight=1 vs weight=0).
    let spy_w0 = CurvedFlowSpy::new(&cfg, p_val, 0.0, curve, true);
    let spy_w1 = CurvedFlowSpy::new(&cfg, p_val, 0.0, curve, true);
    let obj_w0 = FlowObjective::new(obj_dt05.config().clone().with_shortcut_consistency_weight(0.0)).unwrap();
    let l0 = obj_w0.compute_loss(&spy_w0, &x1, &ctx, &act, None, None, &mut Rng::seed(7)).unwrap();
    let l1 = obj_dt05.compute_loss(&spy_w1, &x1, &ctx, &act, None, None, &mut Rng::seed(7)).unwrap();
    let g0 = l0.total.backward().unwrap().get(&spy_w0.param).unwrap().to_vec::<f32>().unwrap()[0];
    let g1 = l1.total.backward().unwrap().get(&spy_w1.param).unwrap().to_vec::<f32>().unwrap()[0];
    let sc_grad = g1 - g0;
    let analytic_sc_grad = -0.5 * curve; // 2 * (p - (p + 0.25 * curve))
    assert!(
        (sc_grad - analytic_sc_grad).abs() < 1e-4,
        "detached self-teacher shortcut grad {sc_grad} != analytic {analytic_sc_grad}"
    );

    // 3. Curved teacher -> straight student distillation: verify 1-step (dt=0.5) and 2-step (dt=0.25)
    //    Euler error against the multi-step curved teacher drops > 10x!
    for (dt, steps_big, steps_teacher) in [(0.5f32, 1usize, 2usize), (0.25f32, 2usize, 4usize)] {
        let teacher = CurvedFlowSpy::new(&cfg, 0.5, 0.0, 2.0, false);
        // Student starts at initial param=0.5 with curve=0 (straight) and learns the chord velocity.
        let student = CurvedFlowSpy::new(&cfg, 0.5, 0.0, 0.0, true);
        let euler_endpoint = |m: &CurvedFlowSpy, n_steps: usize| -> f32 {
            let mut x = 0.0f32;
            let h = 1.0f32 / (n_steps as f32);
            let p = m.param.detach().to_vec::<f32>().unwrap()[0];
            for s in 0..n_steps {
                let t = (s as f32) * h;
                x += h * (p + m.curve * t);
            }
            x
        };
        let target_end = euler_endpoint(&teacher, steps_teacher);
        let err_before = (euler_endpoint(&student, steps_big) - target_end).abs();

        let obj = FlowObjective::new(
            FlowObjectiveConfig {
                context_noise_prob: 0.0,
                cfg_drop_prob: 0.0,
                x1_loss_weighting: false,
                l1_loss_weight: 0.0,
                edge_loss_weight: 0.0,
                ..Default::default()
            }
            .with_shortcut_consistency(10.0, dt, 1.0),
        )
        .unwrap();
        let groups = StandardGroups::from_module(&student).into_groups(0.05, 0.9, 0.0);
        let mut opt = AdamW::new(groups).unwrap();
        let mut rng = Rng::seed(23);
        let x1_target = Tensor::full_with([4, 3, 8, 8], target_end as f64, DType::F32, Device::Cpu).unwrap();
        for _ in 0..80 {
            let fl = obj
                .compute_loss_with_teacher(
                    &student,
                    Some(&teacher),
                    &x1_target,
                    &ctx,
                    &act,
                    None,
                    None,
                    &mut rng,
                )
                .unwrap();
            let grads = fl.total.backward().unwrap();
            opt.step(&grads).unwrap();
        }
        let err_after = (euler_endpoint(&student, steps_big) - target_end).abs();
        assert!(
            err_after < err_before * 0.1,
            "dt={dt}: {steps_big}-step Euler error must drop >10x (before={err_before:.4}, after={err_after:.4})"
        );
    }
}

#[test]
fn flow_world_model_and_dit_world_model_converge_with_shortcut_and_context_noise() {
    let mut rng = Rng::seed(55);
    let x1 = Tensor::randn([4, 3, 16, 16], 0.0, 0.3, &mut rng);
    let ctx = Tensor::randn([4, 6, 16, 16], 0.0, 0.3, &mut rng);
    let act = Tensor::from_slice(&[0u32, 1, 2, 0, 1, 2, 0, 1], [4, 2]).unwrap();

    // 1. FlowWorldModel with shortcut (dt = 0.25, fraction = 0.5) + DF context noise.
    let unet_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_reward_done(false);
    let unet = FlowWorldModel::new(unet_cfg, &mut Rng::seed(56)).unwrap();
    let obj = FlowObjective::new(
        FlowObjectiveConfig { context_noise_prob: 0.0, cfg_drop_prob: 0.0, ..Default::default() }
            .with_shortcut_consistency(0.5, 0.25, 0.5),
    )
    .unwrap();
    let mut opt = AdamW::new(StandardGroups::from_module(&unet).into_groups(3e-3, 0.9, 0.0)).unwrap();
    let mut step_rng = Rng::seed(57);
    let mut first_tot = 0.0f32;
    let mut last_tot = 0.0f32;
    let mut saw_positive_sc = false;
    for i in 0..8 {
        let noisy_ctx = apply_context_noise(&ctx, 2, 3, 0.05, false, &mut step_rng).unwrap();
        let fl = obj.compute_loss(&unet, &x1, &noisy_ctx, &act, None, None, &mut step_rng).unwrap();
        assert!(fl.total_value.is_finite() && fl.shortcut.is_finite());
        saw_positive_sc |= fl.shortcut > 0.0;
        if i == 0 {
            first_tot = fl.total_value;
        }
        last_tot = fl.total_value;
        let grads = fl.total.backward().unwrap();
        opt.step(&grads).unwrap();
    }
    assert!(saw_positive_sc, "FlowWorldModel shortcut loss must be active");
    assert!(last_tot < first_tot, "FlowWorldModel loss must decrease ({first_tot:.4} -> {last_tot:.4})");

    // 2. DiTWorldModel with shortcut (dt = 0.5, fraction = 0.5) + DF context noise + detached teacher.
    let dit_cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_reward_done(false);
    let dit = DiTWorldModel::new(dit_cfg, &mut Rng::seed(58)).unwrap();
    let dit_teacher = dit.clone_structure(59).unwrap();
    let dit_before = state_bits(&dit);
    let obj_dit = FlowObjective::new(
        FlowObjectiveConfig { context_noise_prob: 0.0, cfg_drop_prob: 0.0, ..Default::default() }
            .with_shortcut_consistency(0.5, 0.5, 0.5),
    )
    .unwrap();
    let mut dit_opt = AdamW::new(StandardGroups::from_module(&dit).into_groups(3e-3, 0.9, 0.0)).unwrap();
    let mut dit_rng = Rng::seed(60);
    for _ in 0..6 {
        let noisy_ctx = apply_context_noise(&ctx, 2, 3, 0.05, false, &mut dit_rng).unwrap();
        let fl = obj_dit
            .compute_loss_with_teacher(
                &dit,
                Some(&dit_teacher),
                &x1,
                &noisy_ctx,
                &act,
                None,
                None,
                &mut dit_rng,
            )
            .unwrap();
        assert!(fl.total_value.is_finite() && fl.shortcut.is_finite());
        let grads = fl.total.backward().unwrap();
        dit_opt.step(&grads).unwrap();
    }
    assert_ne!(state_bits(&dit), dit_before, "DiTWorldModel weights must update cleanly");
}

#[test]
fn diffusion_forcing_context_noise_per_frame_independence_and_clamping() {
    // Pixel space: values near +-0.95 with std=0.6 must clamp strictly to [-1, 1], never require
    // grad, and exhibit distinct per-frame noise levels across context frames k = 0..4.
    let b = 2usize;
    let l = 4usize;
    let c = 3usize;
    let h = 16usize;
    let w = 16usize;
    let plane = c * h * w;
    let mut px_vals = Vec::with_capacity(b * l * plane);
    for bi in 0..b {
        for _ in 0..l {
            let base = if bi == 0 { 0.95f32 } else { -0.95f32 };
            px_vals.extend(std::iter::repeat_n(base, plane));
        }
    }
    let px_ctx = Tensor::from_vec(px_vals, [b, c * l, h, w]).unwrap();
    let px_noisy = apply_context_noise(&px_ctx, l, c, 0.6, false, &mut Rng::seed(31)).unwrap();
    assert!(!px_noisy.requires_grad());
    let px_out = px_noisy.to_vec::<f32>().unwrap();
    assert!(
        px_out.iter().all(|&v| v.is_finite() && (-1.0..=1.0).contains(&v)),
        "pixel DF noise must clamp to [-1, 1]"
    );

    // Measure empirical per-frame noise std on an interior zero pixel tensor so clamping doesn't bias std.
    let zero_ctx = Tensor::zeros([1, c * l, 32, 32]);
    let zero_noisy = apply_context_noise(&zero_ctx, l, c, 0.25, false, &mut Rng::seed(33)).unwrap();
    let z_vals = zero_noisy.to_vec::<f32>().unwrap();
    let z_plane = c * 32 * 32;
    let frame_stds: Vec<f32> = (0..l)
        .map(|k| {
            let sl = &z_vals[k * z_plane..(k + 1) * z_plane];
            let mse = sl.iter().map(|&v| v * v).sum::<f32>() / (sl.len() as f32);
            mse.sqrt()
        })
        .collect();
    let min_std = frame_stds.iter().copied().fold(f32::INFINITY, f32::min);
    let max_std = frame_stds.iter().copied().fold(0.0f32, f32::max);
    assert!(
        max_std - min_std > 0.03,
        "independent per-frame u_k ~ U[0, 1) must produce distinct noise scales across frames: {frame_stds:?}"
    );

    // Latent space: values around 2.5 with std=0.5 must stay unclamped (> 1.0).
    let lat_ctx = Tensor::full_with([2, 4 * 3, 8, 8], 2.5, DType::F32, Device::Cpu).unwrap();
    let lat_noisy = apply_context_noise(&lat_ctx, 3, 4, 0.5, true, &mut Rng::seed(35)).unwrap();
    assert!(!lat_noisy.requires_grad());
    let lat_out = lat_noisy.to_vec::<f32>().unwrap();
    let max_lat = lat_out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(max_lat > 2.6, "latent DF noise must stay unclamped (max={max_lat})");
}

#[test]
fn trainer_single_step_bptt_memory_and_latent_with_shortcut_df_and_bit_exact_resume() {
    let dir = TestDir::new("world-shortcut-df-trainers");
    let ds = synthetic_discrete_dataset(16);

    // 1. Pixel single-step + Self-Forcing + Shortcut (EMA teacher) + Diffusion Forcing + resume.
    let px_cfg = WorldTrainConfig {
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() }
            .with_shortcut_consistency(0.25, 0.25, 0.5),
        context_noise_std: 0.15,
        ..base_pixel_cfg(2)
    };
    let mut px_full = WorldTrainer::new(px_cfg.clone(), ds.clone(), None).unwrap();
    let px_sum = px_full.train().unwrap();
    assert!(px_sum.final_train_loss.total.is_finite());
    let px_live = state_bits(px_full.model());
    let px_ema = state_bits(px_full.ema_model().unwrap());

    let px_dir = dir.join("px");
    train_one_epoch_stop(
        WorldTrainer::new(
            WorldTrainConfig { save_dir: Some(px_dir.clone()), ..px_cfg.clone() },
            ds.clone(),
            None,
        )
        .unwrap(),
    );
    let mut px_res =
        WorldTrainer::resume(px_dir.join("weights/last.folo"), px_cfg, ds.clone(), None).unwrap();
    let px_res_sum = px_res.train().unwrap();
    assert_eq!(px_res_sum.final_train_loss.total.to_bits(), px_sum.final_train_loss.total.to_bits());
    assert_eq!(state_bits(px_res.model()), px_live);
    assert_eq!(state_bits(px_res.ema_model().unwrap()), px_ema);

    // 2. BPTT memory + Self-Forcing + Shortcut (EMA teacher) + Diffusion Forcing + resume.
    let bptt_cfg = WorldTrainConfig {
        model: base_pixel_cfg(2).model.with_memory_channels(8),
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() }
            .with_shortcut_consistency(0.25, 0.5, 0.5),
        bptt_steps: 2,
        self_forcing_prob: 0.5,
        context_noise_std: 0.15,
        ..base_pixel_cfg(2)
    };
    let mut bptt_full = WorldTrainer::new(bptt_cfg.clone(), ds.clone(), None).unwrap();
    let bptt_sum = bptt_full.train().unwrap();
    assert!(bptt_sum.final_train_loss.total.is_finite());
    let bptt_live = state_bits(bptt_full.model());

    let bptt_dir = dir.join("bptt");
    train_one_epoch_stop(
        WorldTrainer::new(
            WorldTrainConfig { save_dir: Some(bptt_dir.clone()), ..bptt_cfg.clone() },
            ds.clone(),
            None,
        )
        .unwrap(),
    );
    let mut bptt_res = WorldTrainer::resume(bptt_dir.join("weights/last.folo"), bptt_cfg, ds, None).unwrap();
    let bptt_res_sum = bptt_res.train().unwrap();
    assert_eq!(bptt_res_sum.final_train_loss.total.to_bits(), bptt_sum.final_train_loss.total.to_bits());
    assert_eq!(state_bits(bptt_res.model()), bptt_live);

    // 3. Latent WorldTrainer + Shortcut + Diffusion Forcing + bit-exact latent resume.
    let ds_lat = synthetic_discrete_dataset(32);
    let vae = WorldVae::new(
        WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(81),
    )
    .unwrap();
    vae.eval();
    let lat_cfg = WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_latent_channels(4)
        .with_reward_done(true),
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() }
            .with_shortcut_consistency(0.25, 0.25, 0.5),
        epochs: 2,
        batch_size: 4,
        lr0: 2e-3,
        warmup_iters: 1,
        bptt_steps: 1,
        self_forcing_prob: 0.5,
        context_noise_std: 0.15,
        use_ema: true,
        seed: 83,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..WorldTrainConfig::default()
    };
    let mut lat_full =
        WorldTrainer::new_latent(lat_cfg.clone(), vae.clone_weights().unwrap(), ds_lat.clone(), None)
            .unwrap();
    let lat_sum = lat_full.train().unwrap();
    assert!(lat_sum.final_train_loss.total.is_finite());
    let lat_live = state_bits(lat_full.model());

    let lat_dir = dir.join("lat");
    train_one_epoch_stop(
        WorldTrainer::new_latent(
            WorldTrainConfig { save_dir: Some(lat_dir.clone()), ..lat_cfg.clone() },
            vae.clone_weights().unwrap(),
            ds_lat.clone(),
            None,
        )
        .unwrap(),
    );
    let mut lat_res =
        WorldTrainer::resume_latent(lat_dir.join("weights/last.folo"), lat_cfg, vae, ds_lat, None).unwrap();
    let lat_res_sum = lat_res.train().unwrap();
    assert_eq!(lat_res_sum.final_train_loss.total.to_bits(), lat_sum.final_train_loss.total.to_bits());
    assert_eq!(state_bits(lat_res.model()), lat_live);
}

fn gpu_f16_device() -> Option<Device> {
    let ctx = folo_gpu::GpuContext::shared().ok()?;
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return None;
    }
    if !ctx.caps().shader_f16 {
        return None;
    }
    folo_gpu::init().ok()
}

#[test]
fn gpu_f16_amp_shortcut_and_diffusion_forcing_smoke() {
    let Some(dev) = gpu_f16_device() else {
        eprintln!("note: skipping GPU F16 AMP shortcut + DF smoke test (no F16 GPU adapter)");
        return;
    };

    // 1. Pixel single-step + EMA shortcut teacher + DF context noise under F16 AMP.
    let ds_px = synthetic_discrete_dataset(16);
    let px_cfg = WorldTrainConfig {
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() }
            .with_shortcut_consistency(0.25, 0.25, 0.5),
        epochs: 1,
        warmup_iters: 0,
        self_forcing_prob: 0.5,
        context_noise_std: 0.15,
        amp: true,
        use_ema: true,
        device: dev,
        seed: 211,
        ..base_pixel_cfg(2)
    };
    let mut px_tr = WorldTrainer::new(px_cfg, ds_px.clone(), None).unwrap();
    let px_before = state_bits(px_tr.model());
    let px_sum = px_tr.train().unwrap();
    assert!(px_sum.final_train_loss.total.is_finite(), "GPU F16 pixel shortcut+DF loss must be finite");
    assert_ne!(state_bits(px_tr.model()), px_before, "GPU F16 pixel shortcut+DF must update weights");

    // 2. BPTT memory + EMA shortcut teacher (dt=0.5) + DF context noise under F16 AMP.
    let bptt_cfg = WorldTrainConfig {
        model: base_pixel_cfg(2).model.with_memory_channels(8),
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() }
            .with_shortcut_consistency(0.25, 0.5, 0.5),
        epochs: 1,
        warmup_iters: 0,
        bptt_steps: 2,
        self_forcing_prob: 0.5,
        context_noise_std: 0.15,
        amp: true,
        use_ema: true,
        device: dev,
        seed: 213,
        ..base_pixel_cfg(2)
    };
    let mut bptt_tr = WorldTrainer::new(bptt_cfg, ds_px, None).unwrap();
    let bptt_before = state_bits(bptt_tr.model());
    let bptt_sum = bptt_tr.train().unwrap();
    assert!(bptt_sum.final_train_loss.total.is_finite(), "GPU F16 BPTT shortcut+DF loss must be finite");
    assert_ne!(state_bits(bptt_tr.model()), bptt_before, "GPU F16 BPTT shortcut+DF must update weights");

    // 3. Latent WorldTrainer + EMA shortcut teacher + DF context noise under F16 AMP.
    let ds_lat = synthetic_discrete_dataset(32);
    let vae = WorldVae::new(
        WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(215),
    )
    .unwrap();
    vae.eval();
    let lat_cfg = WorldTrainConfig {
        model: WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 3 },
        )
        .with_latent_channels(4)
        .with_reward_done(true),
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() }
            .with_shortcut_consistency(0.25, 0.25, 0.5),
        epochs: 1,
        batch_size: 4,
        lr0: 2e-3,
        warmup_iters: 0,
        bptt_steps: 1,
        self_forcing_prob: 0.5,
        context_noise_std: 0.15,
        amp: true,
        use_ema: true,
        seed: 217,
        device: dev,
        eval_every: 0,
        loader_workers: 0,
        ..WorldTrainConfig::default()
    };
    let mut lat_tr = WorldTrainer::new_latent(lat_cfg, vae, ds_lat, None).unwrap();
    let lat_before = state_bits(lat_tr.model());
    let lat_sum = lat_tr.train().unwrap();
    assert!(lat_sum.final_train_loss.total.is_finite(), "GPU F16 latent shortcut+DF loss must be finite");
    assert_ne!(state_bits(lat_tr.model()), lat_before, "GPU F16 latent shortcut+DF must update weights");

    // 4. DiTWorldModel GPU F16 AMP forward/backward step with shortcut + DF context noise.
    let dit_cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 3 },
    )
    .with_reward_done(false);
    let mut dit = DiTWorldModel::new(dit_cfg, &mut Rng::seed(219)).unwrap();
    dit.to_device(dev).unwrap();
    let dit_teacher = dit.clone_structure(220).unwrap();
    {
        let _ng = no_grad();
        for (d, s) in dit_teacher.named_tensors().iter().zip(dit.named_tensors()) {
            d.tensor.copy_from(&s.tensor).unwrap();
        }
    }
    let mut rng = Rng::seed(221);
    let x1 = Tensor::randn_on([4, 3, 16, 16], 0.0, 0.5, DType::F32, dev, &mut rng).unwrap();
    let ctx = Tensor::randn_on([4, 6, 16, 16], 0.0, 0.5, DType::F32, dev, &mut rng).unwrap();
    let act = Tensor::from_slice(&[0u32, 1, 2, 0, 1, 2, 0, 1], [4, 2]).unwrap().to_device(dev).unwrap();
    let noisy_ctx = apply_context_noise(&ctx, 2, 3, 0.15, false, &mut rng).unwrap();
    let obj =
        FlowObjective::new(FlowObjectiveConfig::default().with_shortcut_consistency(0.5, 0.25, 0.5)).unwrap();
    let fl = {
        let _amp = folo_core::autocast();
        obj.compute_loss_with_teacher(&dit, Some(&dit_teacher), &x1, &noisy_ctx, &act, None, None, &mut rng)
            .unwrap()
    };
    assert!(fl.total_value.is_finite() && fl.shortcut.is_finite());
    let grads = fl.total.backward().unwrap();
    let mut dit_opt = AdamW::new(StandardGroups::from_module(&dit).into_groups(1e-3, 0.9, 0.0)).unwrap();
    let dit_before = state_bits(&dit);
    dit_opt.step(&grads).unwrap();
    assert_ne!(state_bits(&dit), dit_before, "GPU F16 AMP DiT shortcut+DF must update weights");
}
