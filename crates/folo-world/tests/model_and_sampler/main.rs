//! Unit & integration tests for `FlowWorldModel`, `WorldModelConfig`, `SpatialCodec`, `symlog`/`symexp`,
//! `OdeSolver` (`Euler`/`Midpoint`/`Heun`), CFG guidance, gradient checkpointing, and `RolloutEngine`.

#[path = "../common/mod.rs"]
pub(crate) mod common;
mod factored;
mod forecast;
mod schedules_and_sync;

use common::*;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, OdeSolver, SampleConfig, SpatialCodec, VelocityOutput,
    WorldActionConfig, WorldModel, WorldModelConfig, WorldScale, image_to_neg_one_tensor,
    neg_one_tensor_to_image, sample_next_frame_from_noise, symexp, symexp_f32, symlog, symlog_f32,
};

#[test]
fn config_scales_zero_init_codec_and_symlog() {
    let (mut rng, mut prev_params, _g) = (Rng::seed(1), 0usize, no_grad());
    for scale in [WorldScale::TinyTest, WorldScale::Nano, WorldScale::Small] {
        let c = WorldModelConfig::new(scale, [32, 32], 2, WorldActionConfig::Discrete { num_actions: 5 })
            .with_reward_done(scale == WorldScale::TinyTest);
        let model = FlowWorldModel::new(c, &mut rng).unwrap();
        assert!(model.num_parameters() > prev_params);
        prev_params = model.num_parameters();
        let (x_t, ctx) = rand_x_ctx(1, 3, 2, 16, 16, 1.0, &mut rng);
        let (t, tau, act) = (t_f32(&[0.5], [1]), Tensor::zeros([1]), t_u32(&[2], [1]));
        let out = model.predict_velocity(&x_t, &ctx, &t, &tau, &act).unwrap();
        assert_eq!(
            (out.velocity.dims(), out.reward.is_some(), out.done_logits.is_some()),
            (&[1, 3, 16, 16][..], scale == WorldScale::TinyTest, scale == WorldScale::TinyTest)
        );
        assert_close(
            &out.velocity,
            &zero_init_expected_velocity(&x_t, &ctx, &t, &tau),
            1e-5,
            0.0,
            &format!("{scale:?}"),
        );
    }

    let img = Image { width: 16, height: 16, data: (0..(16 * 16 * 3)).map(|i| (i % 256) as u8).collect() };
    assert_eq!(
        neg_one_tensor_to_image(&image_to_neg_one_tensor(&img, Device::Cpu, DType::F32).unwrap()).unwrap(),
        img
    );
    let raw = [-1000.0f32, -10.5, 0.0, 10.5, 1000.0];
    let zt = symexp(&symlog(&t_f32(&raw, [raw.len()])).unwrap()).unwrap();
    for (&x, &z) in raw.iter().zip(f32s(&zt).iter()) {
        assert_close_f32(symexp_f32(symlog_f32(x)), x, 1e-4 * x.abs().max(1.0), 0.0, "symlog f32");
        assert_close_f32(z, x, 1e-3 * x.abs().max(1.0), 0.0, "symlog tensor");
    }
}

#[test]
fn gradient_flow_discrete_continuous_and_checkpoint_parity() {
    let (mut rng, obj) = (Rng::seed(42), flow_without_cfg_dropout(0.5));
    for (act_cfg, act_tensor) in [
        (WorldActionConfig::Discrete { num_actions: 4 }, t_u32(&[1, 3], [2])),
        (WorldActionConfig::Continuous { dim: 2 }, t_f32(&[0.5, -0.25, -0.8, 0.4], [2, 2])),
    ] {
        let mut model = flow_raw(
            WorldModelConfig::new(WorldScale::TinyTest, [16, 16], 2, act_cfg).with_reward_done(true),
            7,
        );
        perturb_layers(&model, 42, 0.05, &["out_conv."]);
        let (x1, ctx) = rand_x_ctx(2, 3, 2, 16, 16, 0.5, &mut rng);
        let (rew, done) = (t_f32(&[1.5, -0.5], [2]), t_u8(&[0, 1], [2]));
        let l_ref = obj
            .compute_loss(&model, &x1, &ctx, &act_tensor, Some(&rew), Some(&done), &mut Rng::seed(123))
            .unwrap();
        let g_ref = l_ref.total.backward().unwrap();
        model.set_grad_checkpoint(true);
        let l_ckpt = obj
            .compute_loss(&model, &x1, &ctx, &act_tensor, Some(&rew), Some(&done), &mut Rng::seed(123))
            .unwrap();
        assert_abs_lt(l_ckpt.total_value, l_ref.total_value, 1e-6, "ckpt loss");
        let g_ckpt = l_ckpt.total.backward().unwrap();
        assert_all_grads_finite(&model, &g_ref, None, "ref");
        assert_param_grads_close(&model, &model, &g_ref, &g_ckpt, 1e-5, true, "ckpt");
    }
}

#[test]
fn ode_solvers_cfg_rollout_fork_panic_recovery_custom_codec_and_non_finite_eval() {
    use folo_core::autograd::{is_bn_stats_update_enabled, no_bn_stats_update};
    use folo_core::{autocast, autocast_dtype, is_grad_enabled};

    let mut rng = Rng::seed(99);
    let model = FlowWorldModel::new(tiny_cfg(16, 2, 4).with_reward_done(true), &mut rng).unwrap();
    perturb_layers(&model, 99, 0.1, &["out_conv.", "film.proj."]);
    {
        let _g = no_grad();
        let (ctx, z0, act) = (
            Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng),
            Tensor::randn([1, 3, 16, 16], 0.0, 1.0, &mut rng),
            t_u32(&[2], [1]),
        );
        let outs: Vec<Vec<f32>> = [OdeSolver::Euler, OdeSolver::Midpoint, OdeSolver::Heun]
            .into_iter()
            .map(|s| {
                let o =
                    sample_next_frame_from_noise(&model, &ctx, &act, &z0, &SampleConfig::new(s, 3)).unwrap();
                assert_in_range(&o.frame, -1.0, 1.0, "solver");
                f32s(&o.frame)
            })
            .collect();
        assert!(outs[0] != outs[1] && outs[0] != outs[2]);
        let s2 = |cfg_s| {
            bits(
                &sample_next_frame_from_noise(&model, &ctx, &act, &z0, &euler(2).with_cfg_scale(cfg_s))
                    .unwrap()
                    .frame,
            )
        };
        assert_ne!(s2(2.0), s2(1.0));

        let mut eng = rollout_e(model, euler(2), 777);
        eng.reset_tensor(ctx, Some(777)).unwrap();
        let snap = eng.fork_state();
        let steps = assert_fork_restore_exact(&mut eng, &disc_acts(&[1, 2]), false);
        assert!(steps[0].reward().unwrap().is_some() && steps[0].done().unwrap().is_some());
        eng.restore_state(snap).unwrap();
        assert_ne!(bits(&steps[0].frame), bits(&eng.step(&Action::Discrete(3)).unwrap().frame));
    }

    // Panic inside custom WorldModel restores grad/bn/autocast state and engine counters.
    let caller = std::thread::current().id();
    let pmodel = FnWorldModel::new(tiny_cfg(8, 1, 2), move |x, _, _, _, action| {
        assert!(
            std::thread::current().id() == caller
                && !is_grad_enabled()
                && !is_bn_stats_update_enabled()
                && autocast_dtype().is_none()
        );
        if action.to_vec::<u32>()?[0] == 1 {
            panic!("interrupted");
        }
        Ok(vel_only(Tensor::zeros_like(x)?))
    });
    let mut peng = rollout_e(pmodel, euler(1), 33);
    let (_cast, _stats) = (autocast(), no_bn_stats_update());
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| peng.step(&Action::Discrete(1)))).is_err()
    );
    assert_eq!(
        (peng.state().step, peng.state().rng_counter, peng.step(&Action::Discrete(0)).unwrap().step),
        (0, 0, 1)
    );
    assert!(is_grad_enabled() && !is_bn_stats_update_enabled() && autocast_dtype() == Some(DType::F16));
    drop((_cast, _stats));

    // Done-only WorldModel + custom 3-ch 1x codec not bypassed + non-finite eval invalidation.
    let done_only = FnWorldModel::new(tiny_cfg(32, 2, 4).with_reward_done(true), |x, _, _, _, _| {
        Ok(VelocityOutput {
            velocity: Tensor::zeros_like(x)?,
            reward: None,
            done_logits: Some(t_f32(&[-1.0, 2.5], [1, 2])),
            memory_out: None,
        })
    });
    let st = rollout_e(done_only, euler(1), 7).step(&Action::Discrete(0)).unwrap();
    assert!(
        st.reward().unwrap().is_none() && st.done().unwrap() == Some(folo_data::world::DoneFlag::Terminated)
    );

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
    struct CodecCopy(WorldModelConfig);
    impl Module for CodecCopy {}
    impl WorldModel for CodecCopy {
        fn config(&self) -> &WorldModelConfig {
            &self.0
        }
        fn codec(&self) -> &dyn SpatialCodec {
            &InvertCodec
        }
        fn predict_velocity(
            &self,
            x: &Tensor,
            ctx: &Tensor,
            _: &Tensor,
            _: &Tensor,
            _: &Tensor,
        ) -> folo_world::Result<VelocityOutput> {
            Ok(vel_only(ctx.narrow(1, 3 * (self.0.context_len - 1), 3)?.sub(x)?))
        }
    }
    let mut ceng = rollout_e(CodecCopy(tiny_cfg(16, 2, 2)), euler(1), 3);
    let white = Image::new(16, 16, [255, 255, 255]);
    assert!(
        ceng.set_sample_config(ceng.sample_config().with_color_feedback(true)).is_err()
            && ceng.set_sample_config(ceng.sample_config().with_motion_feedback(true)).is_err()
    );
    ceng.reset_frames(&[white.clone(), white], Some(3)).unwrap();
    assert!(
        f32s(&ceng.state().context).iter().all(|&v| (v + 1.0).abs() < 1e-4)
            && ceng.step(&Action::Discrete(0)).unwrap().frame_image().unwrap().data.iter().all(|&b| b == 255)
    );
}

#[test]
fn action_history_flow_objective_multiscale_and_rollout_seeding() {
    // 1. Action history slots influence velocity & single action matches left-null-padded history.
    let mut rng = Rng::seed(99);
    for (act_cfg, single, padded, varied) in [
        (
            WorldActionConfig::Discrete { num_actions: 5 },
            t_u32(&[2], [1]),
            t_u32(&[5, 5, 2], [1, 3]),
            t_u32(&[1, 3, 2], [1, 3]),
        ),
        (
            WorldActionConfig::Continuous { dim: 2 },
            t_f32(&[0.5, -0.25], [1, 2]),
            t_f32(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, -0.25, 1.0], [1, 3, 3]),
            t_f32(&[0.8, 0.2, 1.0, -0.4, 0.6, 1.0, 0.5, -0.25, 1.0], [1, 3, 3]),
        ),
    ] {
        let m = flow_raw(
            WorldModelConfig::new(WorldScale::TinyTest, [16, 16], 3, act_cfg).with_reward_done(true),
            11,
        );
        perturb_layers(&m, 99, 0.1, &["out_conv.", "film"]);
        let _g = no_grad();
        let (x_t, ctx) = rand_x_ctx(1, 3, 3, 16, 16, 0.5, &mut rng);
        let z = Tensor::zeros([1]);
        let (vs, vp, vv) = (
            m.predict_velocity(&x_t, &ctx, &z, &z, &single).unwrap().velocity,
            m.predict_velocity(&x_t, &ctx, &z, &z, &padded).unwrap().velocity,
            m.predict_velocity(&x_t, &ctx, &z, &z, &varied).unwrap().velocity,
        );
        assert_close(&vs, &vp, 1e-5, 0.0, "single == left-null-padded");
        assert!(max_abs_diff(&vp, &vv) > 1e-4);
    }

    // 2. x1_loss_weighting, aux_low_t_weighting, done_pos_weight, L1+edge MSE.
    let model = flow_raw(tiny_cfg(16, 2, 4).with_reward_done(true), 13);
    perturb_layers(&model, 303, 0.05, &["out_conv."]);

    let (x1, ctx) = rand_x_ctx(2, 3, 2, 16, 16, 0.5, &mut rng);
    let (act, rew, done) = (t_u32(&[1, 2, 0, 3], [2, 2]), t_f32(&[1.0, -1.0], [2]), t_u8(&[0, 1], [2]));
    let base_hi_t = FlowObjectiveConfig {
        logit_normal_mean: 2.2,
        logit_normal_std: 0.1,
        t_zero_prob: 0.0,
        reward_loss_weight: 1.0,
        done_loss_weight: 1.0,
        done_pos_weight: 1.0,
        aux_low_t_weighting: false,
        ..flow_clean(true)
    };
    let loss_of = |c, r, d, seed| {
        flow_obj(c).compute_loss(&model, &x1, &ctx, &act, r, d, &mut Rng::seed(seed)).unwrap()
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

    let done_pos = t_u8(&[1, 1], [2]);
    let l_pw1 =
        loss_of(FlowObjectiveConfig { t_zero_prob: 1.0, ..base_hi_t.clone() }, None, Some(&done_pos), 55);
    let l_pw4 = loss_of(
        FlowObjectiveConfig { t_zero_prob: 1.0, done_pos_weight: 4.0, ..base_hi_t.clone() },
        None,
        Some(&done_pos),
        55,
    );
    assert_abs_lt(l_pw4.done, 4.0 * l_pw1.done, 1e-4, "done_pos_weight");

    let l_mse = loss_of(FlowObjectiveConfig { t_zero_prob: 1.0, ..base_hi_t.clone() }, None, None, 73);
    let l_full = loss_of(
        FlowObjectiveConfig { t_zero_prob: 1.0, l1_loss_weight: 0.1, edge_loss_weight: 0.2, ..base_hi_t },
        Some(&rew),
        Some(&done),
        73,
    );
    assert!(l_full.velocity > l_mse.velocity);
    assert_all_grads_finite(&model, &l_full.total.backward().unwrap(), None, "l_full");

    // 3. RolloutEngine action_history seeding, rejection, fork/restore.
    let fs = [
        Image::new(16, 16, [20, 40, 60]),
        Image::new(16, 16, [40, 60, 80]),
        Image::new(16, 16, [60, 80, 100]),
    ];
    for (is_cont, cfg, [a1, a2, a3]) in [
        (false, tiny_cfg(16, 3, 4), [Action::Discrete(2), Action::Discrete(1), Action::Discrete(3)]),
        (
            true,
            tiny_cont_cfg(16, 3, 2),
            [
                Action::Continuous(vec![0.7, -0.3]),
                Action::Continuous(vec![-0.4, 0.9]),
                Action::Continuous(vec![0.1, 0.2]),
            ],
        ),
    ] {
        let sm = flow_raw(cfg, 31);
        perturb_layers(&sm, 31, 0.25, &["out_conv.", "film"]);
        let mut eng = rollout_e(sm, euler(1), 42);
        assert!(eng.reset_frames_with_actions(&fs[..1], std::slice::from_ref(&a1), Some(42)).is_err());
        eng.reset_frames(&fs, Some(42)).unwrap();
        let null_out = eng.step(&a3).unwrap();
        eng.reset_frames_with_actions(&fs, &[a1, a2.clone()], Some(42)).unwrap();
        if !is_cont {
            assert_eq!(eng.state().action_history.to_vec::<u32>().unwrap(), vec![4, 2, 1]);
        }
        let steps = assert_fork_restore_exact(&mut eng, &[a3, a2], false);
        assert_ne!(bits(&null_out.frame), bits(&steps[0].frame));
        let mut bad = eng.fork_state();
        bad.action_history = Tensor::zeros([1, 1]);
        assert!(eng.restore_state(bad).is_err());
    }
}
