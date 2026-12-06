//! Unit & integration tests for `FlowWorldModel`, `WorldModelConfig`, `SpatialCodec`, `symlog`/`symexp`,
//! `OdeSolver` (`Euler`/`Midpoint`/`Heun`), CFG guidance, gradient checkpointing, and `RolloutEngine`.

mod schedules_and_sync;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    FlowObjective, FlowObjectiveConfig, FlowWorldModel, OdeSolver, PixelIdentityCodec, RolloutEngine,
    SampleConfig, SpatialCodec, WorldActionConfig, WorldModel, WorldModelConfig, WorldScale,
    image_to_neg_one_tensor, neg_one_tensor_to_image, sample_next_frame_from_noise, symexp, symexp_f32,
    symlog, symlog_f32,
};

fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}

fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

fn assert_close(got: &[f32], want: &[f32], atol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= atol, "{label}[{i}]: got {a}, want {b} (atol {atol})");
    }
}

#[test]
fn config_serde_roundtrip_and_validation() {
    let cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_reward_done(true)
            .with_grad_checkpoint(true);
    cfg.validate().unwrap();

    let json = serde_json::to_string(&cfg).unwrap();
    let back: WorldModelConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(back, cfg);

    // Invalid configs must fail cleanly.
    let mut bad_ctx = cfg.clone();
    bad_ctx.context_len = 0;
    assert!(bad_ctx.validate().is_err());

    let mut bad_size = cfg.clone();
    bad_size.image_size = [30, 32];
    assert!(bad_size.validate().is_err());

    let mut bad_act = cfg.clone();
    bad_act.action = WorldActionConfig::Discrete { num_actions: 0 };
    assert!(bad_act.validate().is_err());

    let mut bad_noise = cfg.clone();
    bad_noise.max_context_noise = 1.5;
    assert!(bad_noise.validate().is_err());

    let mut bad_grid = cfg.clone();
    bad_grid.max_grid_hw = 4;
    assert!(bad_grid.validate().is_err());
}

#[test]
fn scales_shapes_param_counts_and_zero_init() {
    let mut rng = Rng::seed(1);
    let mut prev_params = 0usize;

    for scale in [WorldScale::TinyTest, WorldScale::Nano, WorldScale::Small, WorldScale::Medium] {
        let cfg = WorldModelConfig::new(scale, [32, 32], 2, WorldActionConfig::Discrete { num_actions: 5 })
            .with_reward_done(scale == WorldScale::TinyTest);
        let model = FlowWorldModel::new(cfg, &mut rng).unwrap();
        let params = model.num_parameters();
        assert!(params > prev_params, "{scale:?}: params {params} did not grow over {prev_params}");
        prev_params = params;

        // Run a small 16x16 forward pass on all scales to verify shapes and zero-init velocity.
        let _g = no_grad();
        let x_t = Tensor::randn([1, 3, 16, 16], 0.0, 1.0, &mut rng);
        let ctx = Tensor::randn([1, 6, 16, 16], 0.0, 1.0, &mut rng);
        let t = Tensor::from_slice(&[0.5f32], [1]).unwrap();
        let tau = Tensor::from_slice(&[0.0f32], [1]).unwrap();
        let act = Tensor::from_slice(&[2u32], [1]).unwrap();

        let out = model.predict_velocity(&x_t, &ctx, &t, &tau, &act).unwrap();
        assert_eq!(out.velocity.dims(), &[1, 3, 16, 16]);
        // Zero-init `out_conv` yields exact copy-last velocity `(c_last - x_t) / (1 - t)` at init.
        let c_last = ctx.narrow(1, 3, 3).unwrap();
        let want_v = c_last.sub(&x_t).unwrap().div_scalar(0.5).unwrap();
        assert_close(&f32s(&out.velocity), &f32s(&want_v), 1e-5, &format!("{scale:?} zero-init velocity"));
        if scale == WorldScale::TinyTest {
            assert_eq!(out.reward.as_ref().unwrap().dims(), &[1, 1]);
            assert_eq!(out.done_logits.as_ref().unwrap().dims(), &[1, 2]);
        } else {
            assert!(out.reward.is_none() && out.done_logits.is_none());
        }
    }
}

#[test]
fn gradient_flow_discrete_continuous_and_checkpoint_parity() {
    let mut rng = Rng::seed(42);
    for (act_cfg, act_tensor) in [
        (WorldActionConfig::Discrete { num_actions: 4 }, Tensor::from_slice(&[1u32, 3], [2]).unwrap()),
        (
            WorldActionConfig::Continuous { dim: 2 },
            Tensor::from_slice(&[0.5f32, -0.25, -0.8, 0.4], [2, 2]).unwrap(),
        ),
    ] {
        let cfg =
            WorldModelConfig::new(WorldScale::TinyTest, [16, 16], 2, act_cfg.clone()).with_reward_done(true);
        let mut model = FlowWorldModel::new(cfg, &mut Rng::seed(7)).unwrap();
        // Perturb zero-init out_conv slightly so non-zero velocity gradients flow into every upstream layer.
        {
            let _g = no_grad();
            for (name, p) in model.named_parameters() {
                if name.starts_with("out_conv.") {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.05, &mut rng)).unwrap();
                }
            }
        }

        let x1 = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng);
        let ctx = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
        let rew = Tensor::from_slice(&[1.5f32, -0.5], [2]).unwrap();
        let done = Tensor::from_slice(&[0u8, 1], [2]).unwrap();
        let obj = FlowObjective::new(FlowObjectiveConfig {
            context_noise_prob: 0.5,
            cfg_drop_prob: 0.0,
            ..FlowObjectiveConfig::default()
        })
        .unwrap();

        let loss_no_ckpt = obj
            .compute_loss(&model, &x1, &ctx, &act_tensor, Some(&rew), Some(&done), &mut Rng::seed(123))
            .unwrap();
        let grads_no_ckpt = loss_no_ckpt.total.backward().unwrap();

        // Every trainable parameter (except unused discrete embeddings) must receive a finite gradient.
        for (name, p) in model.named_parameters() {
            let g = grads_no_ckpt
                .get(&p)
                .unwrap_or_else(|| panic!("missing gradient for `{name}` ({act_cfg:?})"));
            let vals = f32s(g);
            assert!(vals.iter().all(|v| v.is_finite()), "non-finite grad in `{name}`");
        }

        // Enabling `grad_checkpoint = true` must match non-checkpointed loss and gradients tightly.
        model.set_grad_checkpoint(true);
        let loss_ckpt = obj
            .compute_loss(&model, &x1, &ctx, &act_tensor, Some(&rew), Some(&done), &mut Rng::seed(123))
            .unwrap();
        assert!((loss_ckpt.total_value - loss_no_ckpt.total_value).abs() < 1e-6);
        let grads_ckpt = loss_ckpt.total.backward().unwrap();
        for (name, p) in model.named_parameters() {
            assert_close(
                &f32s(grads_ckpt.get(&p).unwrap()),
                &f32s(grads_no_ckpt.get(&p).unwrap()),
                1e-5,
                &format!("ckpt grad {name}"),
            );
        }
    }
}

#[test]
fn spatial_codec_and_symlog_roundtrips() {
    let codec = PixelIdentityCodec;
    assert_eq!((codec.latent_channels(), codec.spatial_downsample()), (3, 1));
    let pixels =
        Tensor::from_slice(&[0.0f32, 0.25, 0.5, 0.75, 1.0, 0.1, 0.2, 0.8, 0.9, 0.3, 0.6, 0.4], [1, 3, 2, 2])
            .unwrap();
    let lat = codec.encode(&pixels).unwrap();
    let back = codec.decode(&lat).unwrap();
    assert_close(&f32s(&back), &f32s(&pixels), 1e-6, "PixelIdentityCodec");

    // Image <-> [-1, 1] tensor round-trip must be exact for every u8 value.
    let img = Image { width: 16, height: 16, data: (0..(16 * 16 * 3)).map(|i| (i % 256) as u8).collect() };
    let t = image_to_neg_one_tensor(&img, Device::Cpu, DType::F32).unwrap();
    let img_back = neg_one_tensor_to_image(&t).unwrap();
    assert_eq!(img_back, img);

    // symlog / symexp round-trip across orders of magnitude (scalar & tensor).
    let raw = [-1000.0f32, -10.5, -1.0, -0.01, 0.0, 0.01, 1.0, 10.5, 1000.0];
    for &x in &raw {
        let y = symlog_f32(x);
        let z = symexp_f32(y);
        assert!((z - x).abs() <= 1e-4 * x.abs().max(1.0), "scalar symlog({x}) -> {y} -> {z}");
    }
    let xt = Tensor::from_slice(&raw, [raw.len()]).unwrap();
    let yt = symlog(&xt).unwrap();
    let zt = symexp(&yt).unwrap();
    for (i, (&x, &z)) in raw.iter().zip(f32s(&zt).iter()).enumerate() {
        assert!((z - x).abs() <= 1e-3 * x.abs().max(1.0), "tensor symlog[{i}] ({x} -> {z})");
    }
}

#[test]
fn ode_solvers_cfg_and_rollout_fork_determinism() {
    let mut rng = Rng::seed(99);
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_reward_done(true);
    let model = FlowWorldModel::new(cfg, &mut rng).unwrap();
    // Non-zero output weights so different solvers & CFG scales produce distinct trajectories.
    {
        let _g = no_grad();
        for (name, p) in model.named_parameters() {
            if name.starts_with("out_conv.") || name.contains("film.proj.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.1, &mut rng)).unwrap();
            }
        }
    }

    let _g = no_grad();
    let ctx = Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng);
    let z0 = Tensor::randn([1, 3, 16, 16], 0.0, 1.0, &mut rng);
    let act = Tensor::from_slice(&[2u32], [1]).unwrap();

    let mut solver_outputs = Vec::new();
    for solver in [OdeSolver::Euler, OdeSolver::Midpoint, OdeSolver::Heun] {
        let sc = SampleConfig::new(solver, 3);
        let out = sample_next_frame_from_noise(&model, &ctx, &act, &z0, &sc).unwrap();
        assert_eq!(out.frame.dims(), &[1, 3, 16, 16]);
        assert!(f32s(&out.frame).iter().all(|&v| v.is_finite() && (-1.0..=1.0).contains(&v)));
        assert!(out.reward.is_some() && out.done_logits.is_some());
        solver_outputs.push(f32s(&out.frame));
    }
    assert_ne!(solver_outputs[0], solver_outputs[1], "Euler and Midpoint should differ");
    assert_ne!(solver_outputs[0], solver_outputs[2], "Euler and Heun should differ");

    // CFG guidance (`cfg_scale = 2.0`) must differ from unguided (`1.0`).
    let guided = sample_next_frame_from_noise(
        &model,
        &ctx,
        &act,
        &z0,
        &SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(2.0),
    )
    .unwrap();
    let unguided =
        sample_next_frame_from_noise(&model, &ctx, &act, &z0, &SampleConfig::new(OdeSolver::Euler, 2))
            .unwrap();
    assert_ne!(bits(&guided.frame), bits(&unguided.frame), "CFG scale 2.0 must alter output");

    // RolloutEngine fork_state / restore_state produces bit-exact replay on the same action,
    // and different frames on contrasting actions.
    let mut engine = RolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 2), 777).unwrap();
    engine.reset_tensor(ctx, Some(777)).unwrap();
    let snap = engine.fork_state();
    let s1 = engine.step(&Action::Discrete(1)).unwrap();
    let s2 = engine.step(&Action::Discrete(2)).unwrap();
    assert_eq!((s1.step, s2.step), (1, 2));
    assert!(s1.reward().unwrap().is_some());
    assert!(s1.done().unwrap().is_some());

    engine.restore_state(snap.clone()).unwrap();
    let s1_replay = engine.step(&Action::Discrete(1)).unwrap();
    let s2_replay = engine.step(&Action::Discrete(2)).unwrap();
    assert_eq!(bits(&s1.frame), bits(&s1_replay.frame));
    assert_eq!(bits(&s2.frame), bits(&s2_replay.frame));

    engine.restore_state(snap).unwrap();
    let s1_alt = engine.step(&Action::Discrete(3)).unwrap();
    assert_ne!(bits(&s1.frame), bits(&s1_alt.frame), "different action must change rollout frame");
}

#[test]
fn continuous_cfg_distinguishes_zero_action_and_rollout_preserves_done_only_slot() {
    let mut rng = Rng::seed(301);
    let cfg =
        WorldModelConfig::new(WorldScale::TinyTest, [32, 32], 2, WorldActionConfig::Continuous { dim: 2 });
    let model = FlowWorldModel::new(cfg.clone(), &mut rng).unwrap();
    {
        let _g = no_grad();
        for (name, p) in model.named_parameters() {
            if name.starts_with("out_conv.") || name.contains("film.proj.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
            }
        }
    }

    // Real zero continuous action `[0.0, 0.0]` must differ from unconditional CFG null `[0.0, 0.0, 0.0]`.
    let _g = no_grad();
    let x = Tensor::randn([1, 3, 32, 32], 0.0, 1.0, &mut rng);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 1.0, &mut rng);
    let t = Tensor::from_slice(&[0.5f32], [1]).unwrap();
    let tau = Tensor::from_slice(&[0.0f32], [1]).unwrap();
    let zero_real = Tensor::zeros([1, 2]);
    let null_uncond = Tensor::zeros([1, 3]);
    let v_real = model.predict_velocity(&x, &ctx, &t, &tau, &zero_real).unwrap().velocity;
    let v_null = model.predict_velocity(&x, &ctx, &t, &tau, &null_uncond).unwrap().velocity;
    assert_ne!(
        bits(&v_real),
        bits(&v_null),
        "genuine zero continuous action must remain distinct from CFG null conditioning"
    );

    // Custom WorldModel returning ONLY `done_logits` (no `reward`) must populate `done_logits` and leave
    // `reward_tensor == None` rather than placing done logits in the reward slot.
    struct DoneOnlyModel {
        cfg: WorldModelConfig,
    }
    impl Module for DoneOnlyModel {}
    impl WorldModel for DoneOnlyModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            _context: &Tensor,
            _t: &Tensor,
            _tau: &Tensor,
            _action: &Tensor,
        ) -> folo_world::Result<folo_world::VelocityOutput> {
            let done_logits = Tensor::from_slice(&[-1.0f32, 2.5], [1, 2])?;
            Ok(folo_world::VelocityOutput {
                velocity: Tensor::zeros_like(x_t)?,
                reward: None,
                done_logits: Some(done_logits),
                memory_out: None,
            })
        }
    }
    let done_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_reward_done(true);
    let mut engine =
        RolloutEngine::new(DoneOnlyModel { cfg: done_cfg }, SampleConfig::new(OdeSolver::Euler, 1), 7)
            .unwrap();
    let step = engine.step(&Action::Discrete(0)).unwrap();
    assert!(step.reward().unwrap().is_none(), "done-only model must leave reward slot None");
    assert_eq!(step.done().unwrap(), Some(folo_data::world::DoneFlag::Terminated));

    // Custom 3-channel, 1x spatial-downsample codec must NOT be bypassed by `RolloutEngine` (only
    // `PixelIdentityCodec` opts into `is_pixel_identity() == true`).
    struct InvertColorCodec;
    impl SpatialCodec for InvertColorCodec {
        fn latent_channels(&self) -> usize {
            3
        }
        fn spatial_downsample(&self) -> usize {
            1
        }
        fn encode(&self, pixels: &Tensor) -> folo_world::Result<Tensor> {
            // Invert pixels: `1.0 - pixels` mapped into `[-1, 1]`.
            Ok(pixels.mul_scalar(-2.0)?.add_scalar(1.0)?)
        }
        fn decode(&self, latents: &Tensor) -> folo_world::Result<Tensor> {
            // Invert back: `(1.0 - latents) * 0.5`.
            Ok(latents.clamp(-1.0, 1.0)?.mul_scalar(-0.5)?.add_scalar(0.5)?)
        }
    }
    static INVERT_CODEC: InvertColorCodec = InvertColorCodec;
    struct CustomCodecCopyModel {
        cfg: WorldModelConfig,
    }
    impl Module for CustomCodecCopyModel {}
    impl WorldModel for CustomCodecCopyModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn codec(&self) -> &dyn SpatialCodec {
            &INVERT_CODEC
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            context: &Tensor,
            _t: &Tensor,
            _tau: &Tensor,
            _action: &Tensor,
        ) -> folo_world::Result<folo_world::VelocityOutput> {
            // Exact 1-step Euler flow from `x_t` to the last context latent (`c_last - x_t`).
            let c_last = context.narrow(1, 3 * (self.cfg.context_len - 1), 3)?;
            Ok(folo_world::VelocityOutput {
                velocity: c_last.sub(x_t)?,
                reward: None,
                done_logits: None,
                memory_out: None,
            })
        }
    }
    let cc_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 2 },
    );
    let mut cc_engine =
        RolloutEngine::new(CustomCodecCopyModel { cfg: cc_cfg }, SampleConfig::new(OdeSolver::Euler, 1), 3)
            .unwrap();
    let white = Image::new(16, 16, [255, 255, 255]);
    cc_engine.reset_frames(&[white.clone(), white.clone()], Some(3)).unwrap();
    // Under InvertColorCodec, white `[1.0]` encodes to latent `-1.0` (whereas PixelIdentityCodec gives `+1.0`).
    let latent_vals = cc_engine.state().context.to_vec::<f32>().unwrap();
    assert!(
        latent_vals.iter().all(|&v| (v + 1.0).abs() < 1e-4),
        "custom 3ch 1x codec::encode must be called on reset_frames (got {})",
        latent_vals[0]
    );
    // And decode inverts `-1.0` back to white `[255, 255, 255]`!
    let cc_step = cc_engine.step(&Action::Discrete(0)).unwrap();
    let decoded = cc_step.frame_image().unwrap();
    assert!(decoded.data.iter().all(|&b| b == 255), "custom 3ch 1x codec::decode must recover white pixels");

    // Non-finite ODE outputs (`NaN` / `+inf`) must NOT be silently clamped into black `[0, 0, 0]`
    // and awarded 100 dB PSNR against a black target frame.
    struct NonFiniteModel {
        cfg: WorldModelConfig,
        val: f32,
    }
    impl Module for NonFiniteModel {}
    impl WorldModel for NonFiniteModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            _context: &Tensor,
            _t: &Tensor,
            _tau: &Tensor,
            _action: &Tensor,
        ) -> folo_world::Result<folo_world::VelocityOutput> {
            let v = Tensor::full_with(x_t.dims(), self.val as f64, x_t.dtype(), x_t.device())?;
            Ok(folo_world::VelocityOutput { velocity: v, reward: None, done_logits: None, memory_out: None })
        }
    }
    for bad_val in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        let nf_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 2 },
        );
        let black = Image::new(16, 16, [0, 0, 0]);
        let black_ds = folo_data::world::InMemoryWorldDataset {
            split: folo_data::Split::Val,
            action_space: folo_data::world::ActionSpace::Discrete { names: vec!["a".into(), "b".into()] },
            fps: 15.0,
            resolution: [16, 16],
            has_rewards: false,
            has_dones: false,
            episodes: vec![folo_data::world::InMemoryEpisode {
                id: "black".into(),
                frames: vec![black.clone(); 4],
                transitions: folo_data::world::EpisodeTransitions {
                    actions_discrete: vec![0, 1, 0],
                    actions_continuous: Vec::new(),
                    rewards: None,
                    dones: None,
                },
                meta_json: None,
            }],
        };
        let mut nf_engine = RolloutEngine::new(
            NonFiniteModel { cfg: nf_cfg, val: bad_val },
            SampleConfig::new(OdeSolver::Euler, 1),
            7,
        )
        .unwrap();
        let eval_cfg = folo_world::WorldEvalConfig {
            sample: SampleConfig::new(OdeSolver::Euler, 1),
            horizon: 2,
            max_episodes: 1,
            counterfactual_pairs: 1,
            counterfactual_horizon: 1,
            entity_color_tol: 36,
            seed: 7,
            ..folo_world::WorldEvalConfig::default()
        };
        let res = folo_world::WorldEvaluator::evaluate_dataset(&mut nf_engine, &black_ds, &eval_cfg).unwrap();
        assert!(
            res.report.psnr_1step.is_none(),
            "non-finite rollout ({bad_val}) must invalidate psnr_1step, got {:?}",
            res.report.psnr_1step
        );
        assert!(
            res.report.copy_last_delta_psnr.is_none(),
            "non-finite rollout ({bad_val}) must invalidate copy_last_delta_psnr"
        );
        assert_eq!(res.report.acs_acc, 0.0, "non-finite rollout ({bad_val}) must not score ACS hits");
    }
}

#[test]
fn action_history_conditioning_and_flow_objective_upgrades() {
    // 1. Validate new FlowObjectiveConfig bounds.
    let bad_tz = FlowObjectiveConfig { t_zero_prob: 1.5, ..Default::default() };
    assert!(bad_tz.validate().is_err());

    let bad_pw = FlowObjectiveConfig { done_pos_weight: 0.0, ..Default::default() };
    assert!(bad_pw.validate().is_err());

    // 2. Verify action history slots affect velocity & single-action inputs match left-null-padded history.
    let mut rng = Rng::seed(99);
    for (act_cfg, single_act, padded_hist, varied_hist) in [
        (
            WorldActionConfig::Discrete { num_actions: 5 },
            Tensor::from_slice(&[2u32], [1]).unwrap(),
            Tensor::from_slice(&[5u32, 5, 2], [1, 3]).unwrap(),
            Tensor::from_slice(&[1u32, 3, 2], [1, 3]).unwrap(),
        ),
        (
            WorldActionConfig::Continuous { dim: 2 },
            Tensor::from_slice(&[0.5f32, -0.25], [1, 2]).unwrap(),
            Tensor::from_slice(&[0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, -0.25, 1.0], [1, 3, 3]).unwrap(),
            Tensor::from_slice(&[0.8f32, 0.2, 1.0, -0.4, 0.6, 1.0, 0.5, -0.25, 1.0], [1, 3, 3]).unwrap(),
        ),
    ] {
        let cfg =
            WorldModelConfig::new(WorldScale::TinyTest, [16, 16], 3, act_cfg.clone()).with_reward_done(true);
        let model = FlowWorldModel::new(cfg, &mut Rng::seed(11)).unwrap();
        {
            let _g = no_grad();
            for (name, p) in model.named_parameters() {
                if name.starts_with("out_conv.") || name.contains("film") {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.1, &mut rng)).unwrap();
                }
            }
        }
        let _g = no_grad();
        let x_t = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng);
        let ctx = Tensor::randn([1, 9, 16, 16], 0.0, 0.5, &mut rng);
        let t = Tensor::from_slice(&[0.0f32], [1]).unwrap();
        let tau = Tensor::from_slice(&[0.0f32], [1]).unwrap();

        let v_single = model.predict_velocity(&x_t, &ctx, &t, &tau, &single_act).unwrap().velocity;
        let v_padded = model.predict_velocity(&x_t, &ctx, &t, &tau, &padded_hist).unwrap().velocity;
        let v_varied = model.predict_velocity(&x_t, &ctx, &t, &tau, &varied_hist).unwrap().velocity;

        assert_close(&f32s(&v_single), &f32s(&v_padded), 1e-5, "single action == left-null-padded history");
        let max_diff =
            f32s(&v_padded).iter().zip(f32s(&v_varied)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff > 1e-4, "older action history slots must influence velocity (max_diff={max_diff})");
    }

    // 3. Verify x1_loss_weighting produces strictly smaller loss than 1/(1-t)^2 velocity MSE near t -> 0.95.
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_reward_done(true);
    let model = FlowWorldModel::new(cfg, &mut Rng::seed(5)).unwrap();
    let x1 = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng);
    let ctx = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
    let act = Tensor::from_slice(&[1u32, 2, 0, 3], [2, 2]).unwrap();
    let rew = Tensor::from_slice(&[0.0f32, 1.0], [2]).unwrap();
    let done = Tensor::from_slice(&[0u8, 1], [2]).unwrap();

    let obj_x1 = FlowObjective::new(FlowObjectiveConfig {
        logit_normal_mean: 2.0,
        logit_normal_std: 0.2,
        t_zero_prob: 0.0,
        x1_loss_weighting: true,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..FlowObjectiveConfig::default()
    })
    .unwrap();
    let obj_v =
        FlowObjective::new(FlowObjectiveConfig { x1_loss_weighting: false, ..obj_x1.config().clone() })
            .unwrap();
    let l_x1 =
        obj_x1.compute_loss(&model, &x1, &ctx, &act, Some(&rew), Some(&done), &mut Rng::seed(77)).unwrap();
    let l_v =
        obj_v.compute_loss(&model, &x1, &ctx, &act, Some(&rew), Some(&done), &mut Rng::seed(77)).unwrap();
    assert!(
        l_x1.velocity < l_v.velocity * 0.25,
        "x1_loss_weighting should damp 1/(1-t)^2 blowup near t~0.9 (x1={}, v={})",
        l_x1.velocity,
        l_v.velocity
    );

    // 4. Directly verify `t_zero_prob = 1.0` delivers exact `t == 0.0` timesteps and `cfg_drop_prob = 1.0`
    //    replaces full `[B, L]` discrete and `[B, L, dim(+1)]` continuous histories with exact null tokens/flags.
    struct RecordingFlowModel {
        cfg: WorldModelConfig,
        last_t: std::sync::Mutex<Vec<f32>>,
        last_act_u32: std::sync::Mutex<Vec<u32>>,
        last_act_f32: std::sync::Mutex<Vec<f32>>,
        last_act_dims: std::sync::Mutex<Vec<usize>>,
    }
    impl Module for RecordingFlowModel {
        fn visit_children(&self, _f: &mut dyn FnMut(&str, &dyn Module)) {}
    }
    impl WorldModel for RecordingFlowModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn supports_action_history(&self) -> bool {
            true
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            _context: &Tensor,
            t: &Tensor,
            _tau: &Tensor,
            action: &Tensor,
        ) -> folo_world::Result<folo_world::VelocityOutput> {
            *self.last_t.lock().unwrap() = t.to_vec::<f32>().unwrap();
            *self.last_act_dims.lock().unwrap() = action.dims().to_vec();
            match action.dtype() {
                DType::U32 => *self.last_act_u32.lock().unwrap() = action.to_vec::<u32>().unwrap(),
                _ => *self.last_act_f32.lock().unwrap() = action.to_vec::<f32>().unwrap(),
            }
            Ok(folo_world::VelocityOutput {
                velocity: Tensor::zeros(x_t.dims()),
                reward: None,
                done_logits: None,
                memory_out: None,
            })
        }
    }

    let obj_drop_all = FlowObjective::new(FlowObjectiveConfig {
        t_zero_prob: 1.0,
        cfg_drop_prob: 1.0,
        context_noise_prob: 0.0,
        done_pos_weight: 1.0,
        ..FlowObjectiveConfig::default()
    })
    .unwrap();
    let rec_disc = RecordingFlowModel {
        cfg: WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        ),
        last_t: Default::default(),
        last_act_u32: Default::default(),
        last_act_f32: Default::default(),
        last_act_dims: Default::default(),
    };
    obj_drop_all.compute_loss(&rec_disc, &x1, &ctx, &act, None, None, &mut Rng::seed(123)).unwrap();
    assert_eq!(*rec_disc.last_t.lock().unwrap(), vec![0.0, 0.0], "t_zero_prob=1.0 must pass exact t=0.0");
    assert_eq!(*rec_disc.last_act_dims.lock().unwrap(), vec![2, 2]);
    assert_eq!(
        *rec_disc.last_act_u32.lock().unwrap(),
        vec![4, 4, 4, 4],
        "cfg_drop_prob=1.0 must replace every [B, L] discrete slot with null index num_actions"
    );

    let rec_cont = RecordingFlowModel {
        cfg: WorldModelConfig::new(
            WorldScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Continuous { dim: 2 },
        ),
        last_t: Default::default(),
        last_act_u32: Default::default(),
        last_act_f32: Default::default(),
        last_act_dims: Default::default(),
    };
    let c_act_raw = Tensor::from_slice(&[0.5f32, -0.2, 0.3, 0.4, -0.1, 0.8, 0.2, -0.7], [2, 2, 2]).unwrap();
    let c_act_flag =
        Tensor::from_slice(&[0.5f32, -0.2, 1.0, 0.3, 0.4, 1.0, -0.1, 0.8, 1.0, 0.2, -0.7, 1.0], [2, 2, 3])
            .unwrap();
    for (label, c_act) in [("raw [B,L,dim]", &c_act_raw), ("flagged [B,L,dim+1]", &c_act_flag)] {
        obj_drop_all.compute_loss(&rec_cont, &x1, &ctx, c_act, None, None, &mut Rng::seed(124)).unwrap();
        assert_eq!(*rec_cont.last_t.lock().unwrap(), vec![0.0, 0.0], "{label}: exact t=0.0");
        assert_eq!(*rec_cont.last_act_dims.lock().unwrap(), vec![2, 2, 3], "{label}: dropped shape");
        assert_eq!(
            *rec_cont.last_act_f32.lock().unwrap(),
            vec![0.0f32; 12],
            "{label}: cfg_drop_prob=1.0 must zero coords and trailing cond_flag"
        );
    }

    let done_all_pos = Tensor::from_slice(&[1u8, 1], [2]).unwrap();
    let obj_pw1 = FlowObjective::new(FlowObjectiveConfig {
        t_zero_prob: 1.0,
        cfg_drop_prob: 0.0,
        context_noise_prob: 0.0,
        done_loss_weight: 1.0,
        done_pos_weight: 1.0,
        ..FlowObjectiveConfig::default()
    })
    .unwrap();
    let obj_pw4 =
        FlowObjective::new(FlowObjectiveConfig { done_pos_weight: 4.0, ..obj_pw1.config().clone() }).unwrap();
    let l_pw1 =
        obj_pw1.compute_loss(&model, &x1, &ctx, &act, None, Some(&done_all_pos), &mut Rng::seed(55)).unwrap();
    let l_pw4 =
        obj_pw4.compute_loss(&model, &x1, &ctx, &act, None, Some(&done_all_pos), &mut Rng::seed(55)).unwrap();
    let ce1 = l_pw1.done;
    let ce4 = l_pw4.done;
    assert!(
        (ce4 - 4.0 * ce1).abs() < 1e-4,
        "done_pos_weight=4.0 on all-positive targets must scale CE by 4x (ce1={ce1}, ce4={ce4})"
    );

    // 5. Verify action-sensitive RolloutEngine::reset_frames_with_actions, exact action_history
    //    contents across reset/step/fork/restore, overlong context_actions rejection, and restore validation.
    for is_continuous in [false, true] {
        let act_cfg = if is_continuous {
            WorldActionConfig::Continuous { dim: 2 }
        } else {
            WorldActionConfig::Discrete { num_actions: 4 }
        };
        let m_cfg = WorldModelConfig::new(WorldScale::TinyTest, [16, 16], 3, act_cfg);
        let sens_model = FlowWorldModel::new(m_cfg, &mut Rng::seed(31)).unwrap();
        {
            let _g = no_grad();
            for (name, p) in sens_model.named_parameters() {
                if name.starts_with("out_conv.") || name.contains("film") {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
                }
            }
        }
        let mut engine = RolloutEngine::new(sens_model, SampleConfig::new(OdeSolver::Euler, 1), 42).unwrap();
        let f0 = Image::new(16, 16, [20, 40, 60]);
        let f1 = Image::new(16, 16, [40, 60, 80]);
        let f2 = Image::new(16, 16, [60, 80, 100]);

        let a_hist_1 = if is_continuous { Action::Continuous(vec![0.7, -0.3]) } else { Action::Discrete(2) };
        let a_hist_2 = if is_continuous { Action::Continuous(vec![-0.4, 0.9]) } else { Action::Discrete(1) };
        let a_step = if is_continuous { Action::Continuous(vec![0.1, 0.2]) } else { Action::Discrete(3) };

        // Must reject more context_actions than frames.len() - 1 (prevents seeding left-padded frame slots).
        assert!(
            engine
                .reset_frames_with_actions(
                    std::slice::from_ref(&f0),
                    std::slice::from_ref(&a_hist_1),
                    Some(42),
                )
                .is_err()
        );
        assert!(
            engine
                .reset_frames_with_actions(
                    &[f0.clone(), f1.clone()],
                    &[a_hist_1.clone(), a_hist_2.clone()],
                    Some(42)
                )
                .is_err()
        );

        // Comparing reset_frames (all null history) vs reset_frames_with_actions must change step-1 output.
        engine.reset_frames(&[f0.clone(), f1.clone(), f2.clone()], Some(42)).unwrap();
        let out_null_hist = engine.step(&a_step).unwrap();

        engine
            .reset_frames_with_actions(&[f0, f1, f2], &[a_hist_1.clone(), a_hist_2.clone()], Some(42))
            .unwrap();
        if !is_continuous {
            assert_eq!(engine.state().action_history.to_vec::<u32>().unwrap(), vec![4, 2, 1]);
        }
        let branch = engine.fork_state();
        let s1 = engine.step(&a_step).unwrap();
        assert_ne!(
            bits(&out_null_hist.frame),
            bits(&s1.frame),
            "seeded action history must affect step-1 frame (continuous={is_continuous})"
        );
        if !is_continuous {
            assert_eq!(engine.state().action_history.to_vec::<u32>().unwrap(), vec![2, 1, 3]);
        }
        let s2 = engine.step(&a_hist_2).unwrap();
        if !is_continuous {
            assert_eq!(engine.state().action_history.to_vec::<u32>().unwrap(), vec![1, 3, 1]);
        }
        engine.restore_state(branch).unwrap();
        if !is_continuous {
            assert_eq!(engine.state().action_history.to_vec::<u32>().unwrap(), vec![4, 2, 1]);
        }
        let s1_rep = engine.step(&a_step).unwrap();
        let s2_rep = engine.step(&a_hist_2).unwrap();
        assert_eq!(bits(&s1.frame), bits(&s1_rep.frame));
        assert_eq!(bits(&s2.frame), bits(&s2_rep.frame));

        // restore_state must reject mismatched action_history shape or dtype.
        let mut bad_state = engine.fork_state();
        bad_state.action_history = Tensor::zeros([1, 1]);
        assert!(engine.restore_state(bad_state).is_err());
    }

    // 6. Custom single-action WorldModel (`supports_action_history() == false`) keeps receiving
    //    single-step `[B]` / `[B, A]` actions in both RolloutEngine and CFG sample_next_frame.
    struct StrictSingleActionModel {
        cfg: WorldModelConfig,
    }
    impl Module for StrictSingleActionModel {
        fn visit_children(&self, _f: &mut dyn FnMut(&str, &dyn Module)) {}
    }
    impl WorldModel for StrictSingleActionModel {
        fn config(&self) -> &WorldModelConfig {
            &self.cfg
        }
        fn predict_velocity(
            &self,
            x_t: &Tensor,
            _context: &Tensor,
            _t: &Tensor,
            _tau: &Tensor,
            action: &Tensor,
        ) -> folo_world::Result<folo_world::VelocityOutput> {
            match self.cfg.action {
                WorldActionConfig::Discrete { .. } => {
                    assert_eq!(action.dims(), [x_t.dims()[0]], "single-action discrete model expects [B]");
                }
                WorldActionConfig::Continuous { dim } => {
                    assert!(
                        action.dims() == [x_t.dims()[0], dim] || action.dims() == [x_t.dims()[0], dim + 1],
                        "single-action continuous model expects [B, dim(+1)], got {:?}",
                        action.dims()
                    );
                }
            }
            Ok(folo_world::VelocityOutput {
                velocity: Tensor::zeros(x_t.dims()),
                reward: None,
                done_logits: None,
                memory_out: None,
            })
        }
    }
    for act_cfg in [WorldActionConfig::Discrete { num_actions: 4 }, WorldActionConfig::Continuous { dim: 2 }]
    {
        for ctx_len in [1usize, 3] {
            let m = StrictSingleActionModel {
                cfg: WorldModelConfig::new(WorldScale::TinyTest, [16, 16], ctx_len, act_cfg.clone()),
            };
            let cfg_sample = SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(1.5);
            let mut eng = RolloutEngine::new(m, cfg_sample, 7).unwrap();
            eng.reset_frames(&[Image::new(16, 16, [1, 2, 3])], Some(7)).unwrap();
            let step_act = match act_cfg {
                WorldActionConfig::Discrete { .. } => Action::Discrete(1),
                WorldActionConfig::Continuous { .. } => Action::Continuous(vec![0.5, -0.5]),
            };
            assert!(eng.step(&step_act).is_ok());
            assert!(eng.step(&step_act).is_ok());
        }
    }
}

#[test]
fn multiscale_reward_done_aux_low_t_and_charbonnier_edge_loss() {
    // 1. Validate new FlowObjectiveConfig bounds.
    assert!(FlowObjectiveConfig { l1_loss_weight: -0.1, ..Default::default() }.validate().is_err());
    assert!(FlowObjectiveConfig { edge_loss_weight: f32::NAN, ..Default::default() }.validate().is_err());

    // 2. Spec 3 multi-scale RewardDoneHead taps both mid.res1 (2*c3) and full-res out_feat (2*c0) + cond.
    let mut rng = Rng::seed(303);
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_reward_done(true);
    let spec = WorldScale::TinyTest.spec();
    let model = FlowWorldModel::new(cfg, &mut Rng::seed(13)).unwrap();
    let shapes: std::collections::HashMap<String, Vec<usize>> =
        model.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor.dims().to_vec())).collect();
    assert_eq!(
        shapes.get("reward_done_head.fc1.weight").map(Vec::as_slice),
        Some(&[spec.cond_dim, 2 * spec.channels[3] + 2 * spec.channels[0] + spec.cond_dim][..]),
        "spec-3 RewardDoneHead must concatenate GAP+GMP(mid.res1) + GAP+GMP(out_feat) + cond"
    );

    // Perturb out_conv slightly so velocity + L1 + edge losses all backpropagate cleanly.
    {
        let _g = no_grad();
        for (name, p) in model.named_parameters() {
            if name.starts_with("out_conv.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.05, &mut rng)).unwrap();
            }
        }
    }

    let x1 = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng);
    let ctx = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
    let act = Tensor::from_slice(&[1u32, 2, 0, 3], [2, 2]).unwrap();
    let rew = Tensor::from_slice(&[1.0f32, -1.0], [2]).unwrap();
    let done = Tensor::from_slice(&[0u8, 1], [2]).unwrap();

    // 3. aux_low_t_weighting damps reward & done losses by (1 - t) at high t while matching at t = 0.0.
    let base_hi_t = FlowObjectiveConfig {
        logit_normal_mean: 2.2,
        logit_normal_std: 0.1,
        t_zero_prob: 0.0,
        l1_loss_weight: 0.0,
        edge_loss_weight: 0.0,
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        reward_loss_weight: 1.0,
        done_loss_weight: 1.0,
        done_pos_weight: 1.0,
        aux_low_t_weighting: false,
        ..Default::default()
    };
    let obj_unweighted = FlowObjective::new(base_hi_t.clone()).unwrap();
    let obj_low_t =
        FlowObjective::new(FlowObjectiveConfig { aux_low_t_weighting: true, ..base_hi_t.clone() }).unwrap();
    let l_unw = obj_unweighted
        .compute_loss(&model, &x1, &ctx, &act, Some(&rew), Some(&done), &mut Rng::seed(71))
        .unwrap();
    let l_lt =
        obj_low_t.compute_loss(&model, &x1, &ctx, &act, Some(&rew), Some(&done), &mut Rng::seed(71)).unwrap();
    assert!(
        l_lt.reward < l_unw.reward * 0.25 && l_lt.done < l_unw.done * 0.25,
        "aux_low_t_weighting must strongly damp high-t (~0.9) aux losses (rew: {} vs {}, done: {} vs {})",
        l_lt.reward,
        l_unw.reward,
        l_lt.done,
        l_unw.done
    );

    let obj_t0_unw =
        FlowObjective::new(FlowObjectiveConfig { t_zero_prob: 1.0, ..base_hi_t.clone() }).unwrap();
    let obj_t0_lt = FlowObjective::new(FlowObjectiveConfig {
        t_zero_prob: 1.0,
        aux_low_t_weighting: true,
        ..base_hi_t.clone()
    })
    .unwrap();
    let lt0_unw = obj_t0_unw
        .compute_loss(&model, &x1, &ctx, &act, Some(&rew), Some(&done), &mut Rng::seed(72))
        .unwrap();
    let lt0_lt =
        obj_t0_lt.compute_loss(&model, &x1, &ctx, &act, Some(&rew), Some(&done), &mut Rng::seed(72)).unwrap();
    assert!((lt0_lt.reward - lt0_unw.reward).abs() < 1e-6);
    assert!((lt0_lt.done - lt0_unw.done).abs() < 1e-6);

    // 4. Charbonnier L1 + spatial-gradient edge MSE strictly increase flow loss on non-zero x1_err
    //    and produce finite gradients through every parameter.
    let obj_mse_only = FlowObjective::new(FlowObjectiveConfig {
        t_zero_prob: 1.0,
        l1_loss_weight: 0.0,
        edge_loss_weight: 0.0,
        ..base_hi_t.clone()
    })
    .unwrap();
    let obj_l1_edge = FlowObjective::new(FlowObjectiveConfig {
        t_zero_prob: 1.0,
        l1_loss_weight: 0.1,
        edge_loss_weight: 0.2,
        ..base_hi_t
    })
    .unwrap();
    let l_mse = obj_mse_only.compute_loss(&model, &x1, &ctx, &act, None, None, &mut Rng::seed(73)).unwrap();
    let l_full = obj_l1_edge
        .compute_loss(&model, &x1, &ctx, &act, Some(&rew), Some(&done), &mut Rng::seed(73))
        .unwrap();
    assert!(
        l_full.velocity > l_mse.velocity,
        "Charbonnier L1 + edge MSE must add positive loss on non-zero error ({} vs {})",
        l_full.velocity,
        l_mse.velocity
    );
    let grads = l_full.total.backward().unwrap();
    for (name, p) in model.named_parameters() {
        let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for {name}"));
        assert!(f32s(g).iter().all(|v| v.is_finite()), "non-finite grad in {name}");
    }
}
