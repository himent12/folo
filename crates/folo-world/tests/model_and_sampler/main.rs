//! Unit & integration tests for `FlowWorldModel`, `WorldModelConfig`, `SpatialCodec`, `symlog`/`symexp`,
//! `OdeSolver` (`Euler`/`Midpoint`/`Heun`), CFG guidance, gradient checkpointing, and `RolloutEngine`.

#[path = "../common/mod.rs"]
pub(crate) mod common;
mod factored;
mod forecast;
mod schedules_and_sync;

use std::sync::Mutex;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{Action, DoneFlag, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset};
use folo_data::{Image, Split};
use folo_nn::Module;
use folo_world::{
    FlowObjective, FlowObjectiveConfig, FlowWorldModel, OdeSolver, PixelIdentityCodec, RolloutEngine,
    SampleConfig, SpatialCodec, VelocityOutput, WorldActionConfig, WorldEvaluator, WorldModel,
    WorldModelConfig, WorldScale, image_to_neg_one_tensor, neg_one_tensor_to_image,
    sample_next_frame_from_noise, symexp, symexp_f32, symlog, symlog_f32,
};

use common::{
    FnWorldModel, assert_close, bits, discrete_space, f32s, perturb_layers, test_eval_cfg, tiny_cfg, vel_only,
};

#[test]
fn config_serde_validation_scales_and_zero_init() {
    let cfg =
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_reward_done(true)
            .with_grad_checkpoint(true);
    cfg.validate().unwrap();
    assert_eq!(serde_json::from_str::<WorldModelConfig>(&serde_json::to_string(&cfg).unwrap()).unwrap(), cfg);
    for mutate in [
        (|c| c.context_len = 0) as fn(&mut WorldModelConfig),
        |c| c.image_size = [30, 32],
        |c| c.action = WorldActionConfig::Discrete { num_actions: 0 },
        |c| c.max_context_noise = 1.5,
        |c| c.max_grid_hw = 4,
    ] {
        let mut c = cfg.clone();
        mutate(&mut c);
        assert!(c.validate().is_err());
    }

    let mut rng = Rng::seed(1);
    let mut prev_params = 0usize;
    let _g = no_grad();
    for scale in [WorldScale::TinyTest, WorldScale::Nano, WorldScale::Small, WorldScale::Medium] {
        let c = WorldModelConfig::new(scale, [32, 32], 2, WorldActionConfig::Discrete { num_actions: 5 })
            .with_reward_done(scale == WorldScale::TinyTest);
        let model = FlowWorldModel::new(c, &mut rng).unwrap();
        assert!(model.num_parameters() > prev_params);
        prev_params = model.num_parameters();
        let (x_t, ctx) = (
            Tensor::randn([1, 3, 16, 16], 0.0, 1.0, &mut rng),
            Tensor::randn([1, 6, 16, 16], 0.0, 1.0, &mut rng),
        );
        let (t, tau, act) = (
            Tensor::from_slice(&[0.5f32], [1]).unwrap(),
            Tensor::zeros([1]),
            Tensor::from_slice(&[2u32], [1]).unwrap(),
        );
        let out = model.predict_velocity(&x_t, &ctx, &t, &tau, &act).unwrap();
        assert_eq!(out.velocity.dims(), &[1, 3, 16, 16]);
        let want_v = ctx.narrow(1, 3, 3).unwrap().sub(&x_t).unwrap().div_scalar(0.5).unwrap();
        assert_close(&out.velocity, &want_v, 1e-5, 0.0, &format!("{scale:?} zero-init"));
        assert_eq!(
            (out.reward.is_some(), out.done_logits.is_some()),
            (scale == WorldScale::TinyTest, scale == WorldScale::TinyTest)
        );
    }
}

#[test]
fn gradient_flow_discrete_continuous_and_checkpoint_parity() {
    let mut rng = Rng::seed(42);
    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.5,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    for (act_cfg, act_tensor) in [
        (WorldActionConfig::Discrete { num_actions: 4 }, Tensor::from_slice(&[1u32, 3], [2]).unwrap()),
        (
            WorldActionConfig::Continuous { dim: 2 },
            Tensor::from_slice(&[0.5f32, -0.25, -0.8, 0.4], [2, 2]).unwrap(),
        ),
    ] {
        let mut model = FlowWorldModel::new(
            WorldModelConfig::new(WorldScale::TinyTest, [16, 16], 2, act_cfg).with_reward_done(true),
            &mut Rng::seed(7),
        )
        .unwrap();
        perturb_layers(&model, 42, 0.05, &["out_conv."]);
        let (x1, ctx, rew, done) = (
            Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng),
            Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
            Tensor::from_slice(&[1.5f32, -0.5], [2]).unwrap(),
            Tensor::from_slice(&[0u8, 1], [2]).unwrap(),
        );
        let l_ref = obj
            .compute_loss(&model, &x1, &ctx, &act_tensor, Some(&rew), Some(&done), &mut Rng::seed(123))
            .unwrap();
        let g_ref = l_ref.total.backward().unwrap();
        model.set_grad_checkpoint(true);
        let l_ckpt = obj
            .compute_loss(&model, &x1, &ctx, &act_tensor, Some(&rew), Some(&done), &mut Rng::seed(123))
            .unwrap();
        assert!((l_ckpt.total_value - l_ref.total_value).abs() < 1e-6);
        let g_ckpt = l_ckpt.total.backward().unwrap();
        for (name, p) in model.named_parameters() {
            let gr = g_ref.get(&p).unwrap_or_else(|| panic!("missing grad {name}"));
            assert!(f32s(gr).iter().all(|v| v.is_finite()));
            assert_close(g_ckpt.get(&p).unwrap(), gr, 1e-5, 0.0, &format!("ckpt {name}"));
        }
    }
}

#[test]
fn spatial_codec_and_symlog_roundtrips() {
    let codec = PixelIdentityCodec;
    assert_eq!((codec.latent_channels(), codec.spatial_downsample()), (3, 1));
    let px =
        Tensor::from_slice(&[0.0f32, 0.25, 0.5, 0.75, 1.0, 0.1, 0.2, 0.8, 0.9, 0.3, 0.6, 0.4], [1, 3, 2, 2])
            .unwrap();
    assert_close(&codec.decode(&codec.encode(&px).unwrap()).unwrap(), &px, 1e-6, 0.0, "PixelIdentityCodec");

    let img = Image { width: 16, height: 16, data: (0..(16 * 16 * 3)).map(|i| (i % 256) as u8).collect() };
    assert_eq!(
        neg_one_tensor_to_image(&image_to_neg_one_tensor(&img, Device::Cpu, DType::F32).unwrap()).unwrap(),
        img
    );

    let raw = [-1000.0f32, -10.5, -1.0, -0.01, 0.0, 0.01, 1.0, 10.5, 1000.0];
    for &x in &raw {
        assert!((symexp_f32(symlog_f32(x)) - x).abs() <= 1e-4 * x.abs().max(1.0));
    }
    let zt = symexp(&symlog(&Tensor::from_slice(&raw, [raw.len()]).unwrap()).unwrap()).unwrap();
    for (&x, &z) in raw.iter().zip(f32s(&zt).iter()) {
        assert!((z - x).abs() <= 1e-3 * x.abs().max(1.0));
    }
}

#[test]
fn ode_solvers_cfg_and_rollout_fork_determinism() {
    let mut rng = Rng::seed(99);
    let model = FlowWorldModel::new(tiny_cfg(16, 2, 4).with_reward_done(true), &mut rng).unwrap();
    perturb_layers(&model, 99, 0.1, &["out_conv.", "film.proj."]);
    let _g = no_grad();
    let (ctx, z0, act) = (
        Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::randn([1, 3, 16, 16], 0.0, 1.0, &mut rng),
        Tensor::from_slice(&[2u32], [1]).unwrap(),
    );

    let outs: Vec<Vec<f32>> = [OdeSolver::Euler, OdeSolver::Midpoint, OdeSolver::Heun]
        .into_iter()
        .map(|s| {
            let o = sample_next_frame_from_noise(&model, &ctx, &act, &z0, &SampleConfig::new(s, 3)).unwrap();
            assert!(
                f32s(&o.frame).iter().all(|&v| v.is_finite() && (-1.0..=1.0).contains(&v))
                    && o.reward.is_some()
                    && o.done_logits.is_some()
            );
            f32s(&o.frame)
        })
        .collect();
    assert!(outs[0] != outs[1] && outs[0] != outs[2]);
    assert_ne!(
        bits(
            &sample_next_frame_from_noise(
                &model,
                &ctx,
                &act,
                &z0,
                &SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(2.0)
            )
            .unwrap()
            .frame
        ),
        bits(
            &sample_next_frame_from_noise(&model, &ctx, &act, &z0, &SampleConfig::new(OdeSolver::Euler, 2))
                .unwrap()
                .frame
        )
    );

    let mut eng = RolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 2), 777).unwrap();
    eng.reset_tensor(ctx, Some(777)).unwrap();
    let snap = eng.fork_state();
    let (s1, s2) = (eng.step(&Action::Discrete(1)).unwrap(), eng.step(&Action::Discrete(2)).unwrap());
    assert!(s1.step == 1 && s2.step == 2 && s1.reward().unwrap().is_some() && s1.done().unwrap().is_some());
    eng.restore_state(snap.clone()).unwrap();
    assert_eq!(bits(&s1.frame), bits(&eng.step(&Action::Discrete(1)).unwrap().frame));
    assert_eq!(bits(&s2.frame), bits(&eng.step(&Action::Discrete(2)).unwrap().frame));
    eng.restore_state(snap).unwrap();
    assert_ne!(bits(&s1.frame), bits(&eng.step(&Action::Discrete(3)).unwrap().frame));
}

#[test]
fn continuous_cfg_zero_action_done_only_custom_codec_and_non_finite_eval() {
    let mut rng = Rng::seed(301);
    let model = FlowWorldModel::new(
        WorldModelConfig::new(WorldScale::TinyTest, [32, 32], 2, WorldActionConfig::Continuous { dim: 2 }),
        &mut rng,
    )
    .unwrap();
    perturb_layers(&model, 301, 0.25, &["out_conv.", "film.proj."]);
    let _g = no_grad();
    let (x, ctx, t, tau) = (
        Tensor::randn([1, 3, 32, 32], 0.0, 1.0, &mut rng),
        Tensor::randn([1, 6, 32, 32], 0.0, 1.0, &mut rng),
        Tensor::from_slice(&[0.5f32], [1]).unwrap(),
        Tensor::zeros([1]),
    );
    assert_ne!(
        bits(&model.predict_velocity(&x, &ctx, &t, &tau, &Tensor::zeros([1, 2])).unwrap().velocity),
        bits(&model.predict_velocity(&x, &ctx, &t, &tau, &Tensor::zeros([1, 3])).unwrap().velocity),
    );

    // Done-only custom WorldModel keeps reward None & populates done_logits.
    let done_only = FnWorldModel::new(tiny_cfg(32, 2, 4).with_reward_done(true), |x, _, _, _, _| {
        Ok(VelocityOutput {
            velocity: Tensor::zeros_like(x)?,
            reward: None,
            done_logits: Some(Tensor::from_slice(&[-1.0f32, 2.5], [1, 2])?),
            memory_out: None,
        })
    });
    let st = RolloutEngine::new(done_only, SampleConfig::new(OdeSolver::Euler, 1), 7)
        .unwrap()
        .step(&Action::Discrete(0))
        .unwrap();
    assert!(st.reward().unwrap().is_none() && st.done().unwrap() == Some(DoneFlag::Terminated));

    // Custom 3-ch 1x codec must NOT be bypassed by RolloutEngine.
    struct InvertCodec;
    impl SpatialCodec for InvertCodec {
        fn latent_channels(&self) -> usize {
            3
        }
        fn spatial_downsample(&self) -> usize {
            1
        }
        fn encode(&self, px: &Tensor) -> folo_world::Result<Tensor> {
            Ok(px.mul_scalar(-2.0)?.add_scalar(1.0)?)
        }
        fn decode(&self, z: &Tensor) -> folo_world::Result<Tensor> {
            Ok(z.clamp(-1.0, 1.0)?.mul_scalar(-0.5)?.add_scalar(0.5)?)
        }
    }
    static INVERT: InvertCodec = InvertCodec;
    struct CodecCopy(WorldModelConfig);
    impl Module for CodecCopy {}
    impl WorldModel for CodecCopy {
        fn config(&self) -> &WorldModelConfig {
            &self.0
        }
        fn codec(&self) -> &dyn SpatialCodec {
            &INVERT
        }
        fn predict_velocity(
            &self,
            x: &Tensor,
            ctx: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            Ok(VelocityOutput {
                velocity: ctx.narrow(1, 3 * (self.0.context_len - 1), 3)?.sub(x)?,
                reward: None,
                done_logits: None,
                memory_out: None,
            })
        }
    }
    let mut ceng =
        RolloutEngine::new(CodecCopy(tiny_cfg(16, 2, 2)), SampleConfig::new(OdeSolver::Euler, 1), 3).unwrap();
    let white = Image::new(16, 16, [255, 255, 255]);
    let unsupported = ceng.sample_config().with_color_feedback(true);
    assert!(ceng.set_sample_config(unsupported).is_err());
    assert!(!ceng.sample_config().color_feedback);
    assert!(ceng.set_sample_config(ceng.sample_config().with_motion_feedback(true)).is_err());
    assert!(!ceng.sample_config().uses_rgb_feedback());
    ceng.reset_frames(&[white.clone(), white], Some(3)).unwrap();
    assert!(f32s(&ceng.state().context).iter().all(|&v| (v + 1.0).abs() < 1e-4));
    assert!(ceng.step(&Action::Discrete(0)).unwrap().frame_image().unwrap().data.iter().all(|&b| b == 255));

    // Non-finite outputs invalidate PSNR & ACS metrics.
    let ds = InMemoryWorldDataset {
        split: Split::Val,
        action_space: discrete_space(2),
        fps: 15.0,
        resolution: [16, 16],
        has_rewards: false,
        has_dones: false,
        episodes: vec![InMemoryEpisode {
            id: "black".into(),
            frames: vec![Image::new(16, 16, [0, 0, 0]); 4],
            transitions: EpisodeTransitions {
                actions_discrete: vec![0, 1, 0],
                actions_continuous: Vec::new(),
                rewards: None,
                dones: None,
            },
            meta_json: None,
        }],
    };
    let ecfg = test_eval_cfg(SampleConfig::new(OdeSolver::Euler, 1), 2, 1, 1, 1, 7);
    for bad in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        let m = FnWorldModel::new(tiny_cfg(16, 2, 2), move |x, _, _, _, _| {
            Ok(vel_only(Tensor::full_with(x.dims(), bad as f64, x.dtype(), x.device())?))
        });
        let mut nf = RolloutEngine::new(m, ecfg.sample, 7).unwrap();
        let r = WorldEvaluator::evaluate_dataset(&mut nf, &ds, &ecfg).unwrap().report;
        assert!(r.psnr_1step.is_none() && r.copy_last_delta_psnr.is_none() && r.acs_acc == 0.0);
    }
}

#[test]
fn action_history_flow_objective_multiscale_and_single_action_compat() {
    for bad in [
        FlowObjectiveConfig { t_zero_prob: 1.5, ..Default::default() },
        FlowObjectiveConfig { done_pos_weight: 0.0, ..Default::default() },
        FlowObjectiveConfig { l1_loss_weight: -0.1, ..Default::default() },
        FlowObjectiveConfig { edge_loss_weight: f32::NAN, ..Default::default() },
    ] {
        assert!(bad.validate().is_err());
    }

    // 1. Action history slots influence velocity & single action matches left-null-padded history.
    let mut rng = Rng::seed(99);
    for (act_cfg, single, padded, varied) in [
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
        let m = FlowWorldModel::new(
            WorldModelConfig::new(WorldScale::TinyTest, [16, 16], 3, act_cfg).with_reward_done(true),
            &mut Rng::seed(11),
        )
        .unwrap();
        perturb_layers(&m, 99, 0.1, &["out_conv.", "film"]);
        let _g = no_grad();
        let (x_t, ctx, t, tau) = (
            Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng),
            Tensor::randn([1, 9, 16, 16], 0.0, 0.5, &mut rng),
            Tensor::zeros([1]),
            Tensor::zeros([1]),
        );
        let vs = m.predict_velocity(&x_t, &ctx, &t, &tau, &single).unwrap().velocity;
        let vp = m.predict_velocity(&x_t, &ctx, &t, &tau, &padded).unwrap().velocity;
        let vv = m.predict_velocity(&x_t, &ctx, &t, &tau, &varied).unwrap().velocity;
        assert_close(&vs, &vp, 1e-5, 0.0, "single == left-null-padded");
        assert!(f32s(&vp).iter().zip(f32s(&vv)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) > 1e-4);
    }

    // 2. Spec-3 multi-scale RewardDoneHead, x1_loss_weighting, aux_low_t_weighting, done_pos_weight, L1+edge MSE.
    let spec = WorldScale::TinyTest.spec();
    let model = FlowWorldModel::new(tiny_cfg(16, 2, 4).with_reward_done(true), &mut Rng::seed(13)).unwrap();
    let fc1_shape = model
        .named_tensors()
        .into_iter()
        .find(|n| n.name == "reward_done_head.fc1.weight")
        .unwrap()
        .tensor
        .dims()
        .to_vec();
    assert_eq!(fc1_shape, vec![spec.cond_dim, 2 * spec.channels[3] + 2 * spec.channels[0] + spec.cond_dim]);
    perturb_layers(&model, 303, 0.05, &["out_conv."]);

    let (x1, ctx, act, rew, done) = (
        Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
        Tensor::from_slice(&[1u32, 2, 0, 3], [2, 2]).unwrap(),
        Tensor::from_slice(&[1.0f32, -1.0], [2]).unwrap(),
        Tensor::from_slice(&[0u8, 1], [2]).unwrap(),
    );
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
    let loss_of = |c: FlowObjectiveConfig, r: Option<&Tensor>, d: Option<&Tensor>, seed: u64| {
        FlowObjective::new(c)
            .unwrap()
            .compute_loss(&model, &x1, &ctx, &act, r, d, &mut Rng::seed(seed))
            .unwrap()
    };
    let l_x1 = loss_of(
        FlowObjectiveConfig { x1_loss_weighting: true, ..base_hi_t.clone() },
        Some(&rew),
        Some(&done),
        77,
    );
    let l_v = loss_of(
        FlowObjectiveConfig { x1_loss_weighting: false, ..base_hi_t.clone() },
        Some(&rew),
        Some(&done),
        77,
    );
    let l_lt = loss_of(
        FlowObjectiveConfig { aux_low_t_weighting: true, ..base_hi_t.clone() },
        Some(&rew),
        Some(&done),
        77,
    );
    assert!(
        l_x1.velocity < l_v.velocity * 0.25
            && l_lt.reward < l_x1.reward * 0.25
            && l_lt.done < l_x1.done * 0.25
    );

    let done_pos = Tensor::from_slice(&[1u8, 1], [2]).unwrap();
    let l_pw1 =
        loss_of(FlowObjectiveConfig { t_zero_prob: 1.0, ..base_hi_t.clone() }, None, Some(&done_pos), 55);
    let l_pw4 = loss_of(
        FlowObjectiveConfig { t_zero_prob: 1.0, done_pos_weight: 4.0, ..base_hi_t.clone() },
        None,
        Some(&done_pos),
        55,
    );
    assert!((l_pw4.done - 4.0 * l_pw1.done).abs() < 1e-4);

    let l_mse = loss_of(FlowObjectiveConfig { t_zero_prob: 1.0, ..base_hi_t.clone() }, None, None, 73);
    let l_full = loss_of(
        FlowObjectiveConfig { t_zero_prob: 1.0, l1_loss_weight: 0.1, edge_loss_weight: 0.2, ..base_hi_t },
        Some(&rew),
        Some(&done),
        73,
    );
    assert!(l_full.velocity > l_mse.velocity);
    let grads = l_full.total.backward().unwrap();
    for (name, p) in model.named_parameters() {
        assert!(
            f32s(grads.get(&p).unwrap_or_else(|| panic!("missing grad {name}")))
                .iter()
                .all(|v| v.is_finite())
        );
    }

    // 3. t_zero_prob=1.0 & cfg_drop_prob=1.0 on [B, L] discrete + continuous raw/flagged.
    type RecLast = (Vec<f32>, Vec<usize>, Vec<u32>, Vec<f32>);
    let mk_rec = |cfg: WorldModelConfig| {
        let last = std::sync::Arc::new(Mutex::new(RecLast::default()));
        let lc = last.clone();
        let m = FnWorldModel {
            cfg,
            action_history: true,
            f: move |x: &Tensor, _: &Tensor, t: &Tensor, _: &Tensor, a: &Tensor| {
                let mut g = lc.lock().unwrap();
                g.0 = t.to_vec::<f32>()?;
                g.1 = a.dims().to_vec();
                if a.dtype() == DType::U32 {
                    g.2 = a.to_vec::<u32>()?;
                } else {
                    g.3 = a.to_vec::<f32>()?;
                }
                Ok(vel_only(Tensor::zeros(x.dims())))
            },
        };
        (m, last)
    };
    let obj_drop = FlowObjective::new(FlowObjectiveConfig {
        t_zero_prob: 1.0,
        cfg_drop_prob: 1.0,
        context_noise_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let (rec_d, last_d) = mk_rec(tiny_cfg(16, 2, 4));
    obj_drop.compute_loss(&rec_d, &x1, &ctx, &act, None, None, &mut Rng::seed(123)).unwrap();
    {
        let g = last_d.lock().unwrap();
        assert_eq!((g.0.as_slice(), g.2.as_slice()), (&[0.0, 0.0][..], &[4, 4, 4, 4][..]));
    }

    let (rec_c, last_c) = mk_rec(WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Continuous { dim: 2 },
    ));
    for c_act in [
        Tensor::from_slice(&[0.5f32, -0.2, 0.3, 0.4, -0.1, 0.8, 0.2, -0.7], [2, 2, 2]).unwrap(),
        Tensor::from_slice(&[0.5f32, -0.2, 1.0, 0.3, 0.4, 1.0, -0.1, 0.8, 1.0, 0.2, -0.7, 1.0], [2, 2, 3])
            .unwrap(),
    ] {
        obj_drop.compute_loss(&rec_c, &x1, &ctx, &c_act, None, None, &mut Rng::seed(124)).unwrap();
        let g = last_c.lock().unwrap();
        assert_eq!((g.1.as_slice(), g.3.as_slice()), (&[2, 2, 3][..], &[0.0; 12][..]));
    }

    // 4. RolloutEngine action_history seeding, rejection, fork/restore, and single-action compat.
    for is_cont in [false, true] {
        let acfg = if is_cont {
            WorldActionConfig::Continuous { dim: 2 }
        } else {
            WorldActionConfig::Discrete { num_actions: 4 }
        };
        let sm = FlowWorldModel::new(
            WorldModelConfig::new(WorldScale::TinyTest, [16, 16], 3, acfg),
            &mut Rng::seed(31),
        )
        .unwrap();
        perturb_layers(&sm, 31, 0.25, &["out_conv.", "film"]);
        let mut eng = RolloutEngine::new(sm, SampleConfig::new(OdeSolver::Euler, 1), 42).unwrap();
        let (f0, f1, f2) = (
            Image::new(16, 16, [20, 40, 60]),
            Image::new(16, 16, [40, 60, 80]),
            Image::new(16, 16, [60, 80, 100]),
        );
        let (a1, a2, a3) = if is_cont {
            (
                Action::Continuous(vec![0.7, -0.3]),
                Action::Continuous(vec![-0.4, 0.9]),
                Action::Continuous(vec![0.1, 0.2]),
            )
        } else {
            (Action::Discrete(2), Action::Discrete(1), Action::Discrete(3))
        };
        assert!(
            eng.reset_frames_with_actions(std::slice::from_ref(&f0), std::slice::from_ref(&a1), Some(42))
                .is_err()
        );
        eng.reset_frames(&[f0.clone(), f1.clone(), f2.clone()], Some(42)).unwrap();
        let null_out = eng.step(&a3).unwrap();
        eng.reset_frames_with_actions(&[f0, f1, f2], &[a1, a2.clone()], Some(42)).unwrap();
        if !is_cont {
            assert_eq!(eng.state().action_history.to_vec::<u32>().unwrap(), vec![4, 2, 1]);
        }
        let snap = eng.fork_state();
        let s1 = eng.step(&a3).unwrap();
        assert_ne!(bits(&null_out.frame), bits(&s1.frame));
        let s2 = eng.step(&a2).unwrap();
        eng.restore_state(snap).unwrap();
        assert_eq!(bits(&s1.frame), bits(&eng.step(&a3).unwrap().frame));
        assert_eq!(bits(&s2.frame), bits(&eng.step(&a2).unwrap().frame));
        let mut bad = eng.fork_state();
        bad.action_history = Tensor::zeros([1, 1]);
        assert!(eng.restore_state(bad).is_err());
    }

    for acfg in [WorldActionConfig::Discrete { num_actions: 4 }, WorldActionConfig::Continuous { dim: 2 }] {
        for ctx_len in [1usize, 3] {
            let ac = acfg.clone();
            let sm = FnWorldModel::new(
                WorldModelConfig::new(WorldScale::TinyTest, [16, 16], ctx_len, acfg.clone()),
                move |x, _, _, _, a| {
                    match ac {
                        WorldActionConfig::Discrete { .. } => assert_eq!(a.dims(), [x.dims()[0]]),
                        WorldActionConfig::Continuous { dim } => {
                            assert!(a.dims() == [x.dims()[0], dim] || a.dims() == [x.dims()[0], dim + 1])
                        }
                    }
                    Ok(vel_only(Tensor::zeros(x.dims())))
                },
            );
            let mut eng =
                RolloutEngine::new(sm, SampleConfig::new(OdeSolver::Euler, 1).with_cfg_scale(1.5), 7)
                    .unwrap();
            eng.reset_frames(&[Image::new(16, 16, [1, 2, 3])], Some(7)).unwrap();
            let a = match acfg {
                WorldActionConfig::Discrete { .. } => Action::Discrete(1),
                _ => Action::Continuous(vec![0.5, -0.5]),
            };
            assert!(eng.step(&a).is_ok() && eng.step(&a).is_ok());
        }
    }
}
