//! Unit, integration, convergence, rollout, and GPU parity tests for [`DiTWorldModel`],
//! [`LatentDiTWorldModel`], [`DiTWorldConfig`], and [`DiTScale`].

#[path = "../common/mod.rs"]
pub(crate) mod common;
mod gpu;

use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_world::model::dit::{DEFAULT_DIT_MLP_RATIO, LatentDiTWorldModel};
use folo_world::model::{DiTScale, DiTWorldConfig, DiTWorldModel};
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, FlowObjective, FlowObjectiveConfig, OdeSolver, RolloutEngine,
    SampleConfig, WorldActionConfig, WorldModel, sample_next_frame_from_noise,
};

use common::{
    assert_close, assert_tight_dense, bits, clone_dit_model, f32s, randomize_zero_init_layers, synth_image,
    tiny_vae,
};

#[test]
fn dit_config_validation_serde_scales_shapes_and_zero_init() {
    for (scale, raw, dim, depth, heads) in [
        (DiTScale::TinyTest, "folo-dit-tiny", 128, 2, 4),
        (DiTScale::Nano, "folo-dit-n", 256, 6, 4),
        (DiTScale::Small, "folo-dit-s", 384, 8, 6),
        (DiTScale::Medium, "folo-dit-m", 512, 12, 8),
    ] {
        assert_eq!(
            (
                scale.as_str(),
                DiTScale::parse(raw).unwrap(),
                scale.embed_dim(),
                scale.depth(),
                scale.num_heads()
            ),
            (raw, scale, dim, depth, heads)
        );
    }
    assert!(DiTScale::parse("unknown").is_err());

    let cfg = DiTWorldConfig::from_scale(
        DiTScale::Nano,
        [64, 32],
        4,
        WorldActionConfig::Discrete { num_actions: 7 },
    )
    .with_patch_size(2)
    .with_reward_done(true)
    .with_memory_channels(16)
    .with_grad_checkpoint(true);
    cfg.validate().unwrap();
    assert_eq!(cfg.mlp_ratio, DEFAULT_DIT_MLP_RATIO);
    assert_eq!(cfg.ffn_hidden_dim() % 8, 0);
    assert_eq!(serde_json::from_str::<DiTWorldConfig>(&serde_json::to_string(&cfg).unwrap()).unwrap(), cfg);
    assert!(cfg.same_architecture(&cfg.clone().with_grad_checkpoint(false)));

    let invalid: Vec<DiTWorldConfig> = vec![
        cfg.clone().with_patch_size(0),
        cfg.clone().with_patch_size(3),
        cfg.clone().with_patch_size(128),
        cfg.clone().with_dims(0, 2, 4),
        cfg.clone().with_dims(128, 0, 4),
        cfg.clone().with_dims(128, 2, 0),
        cfg.clone().with_dims(128, 2, 5),
        cfg.clone().with_dims(10, 2, 2),
        cfg.clone().with_mlp_ratio(0.0),
        cfg.clone().with_mlp_ratio(f32::NAN),
        cfg.clone().with_max_grid_hw(8),
        cfg.clone().with_dims(128, usize::MAX, 4),
        DiTWorldConfig::from_scale(
            DiTScale::TinyTest,
            [256, 256],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_patch_size(2),
        DiTWorldConfig::from_scale(
            DiTScale::Medium,
            [16, 16],
            1,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_dims(8192, 2, 16)
        .with_memory_channels(512),
    ];
    for c in invalid {
        assert!(c.validate().is_err());
    }
    let mut bad_scale = cfg.clone();
    bad_scale.base.scale = folo_world::WorldScale::Small;
    assert!(bad_scale.validate().is_err());
    assert!(
        DiTWorldConfig::from_scale(
            DiTScale::TinyTest,
            [256, 256],
            2,
            WorldActionConfig::Discrete { num_actions: 4 }
        )
        .with_patch_size(8)
        .validate()
        .is_ok()
    );

    // All 4 scales: monotonic param growth, exact shapes, exact zero-init residual.
    let mut rng = Rng::seed(11);
    let mut prev_params = 0usize;
    let _g = no_grad();
    for scale in [DiTScale::TinyTest, DiTScale::Nano, DiTScale::Small, DiTScale::Medium] {
        let c =
            DiTWorldConfig::from_scale(scale, [16, 16], 2, WorldActionConfig::Discrete { num_actions: 5 })
                .with_reward_done(scale == DiTScale::TinyTest);
        let m = DiTWorldModel::new(c, &mut rng).unwrap();
        assert!(m.supports_action_history() && m.num_parameters() > prev_params);
        prev_params = m.num_parameters();
        let (x_t, ctx) = (
            Tensor::randn([2, 3, 16, 16], 0.0, 1.0, &mut rng),
            Tensor::randn([2, 6, 16, 16], 0.0, 1.0, &mut rng),
        );
        let (t, tau, act) = (
            Tensor::from_slice(&[0.5f32, 0.99], [2]).unwrap(),
            Tensor::from_slice(&[0.0f32, 0.35], [2]).unwrap(),
            Tensor::from_slice(&[1u32, 4], [2]).unwrap(),
        );
        let out = m.predict_velocity(&x_t, &ctx, &t, &tau, &act).unwrap();
        assert_tight_dense(&out.velocity, "vel");
        let want_v = ctx
            .narrow(1, 3, 3)
            .unwrap()
            .mul(&tau.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap())
            .unwrap()
            .sub(&x_t)
            .unwrap()
            .div(&t.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap().maximum_scalar(0.05).unwrap())
            .unwrap();
        assert_close(&out.velocity, &want_v, 1e-5, 1e-5, &format!("{scale:?} zero-init"));
        if scale == DiTScale::TinyTest {
            let (r, d) = (out.reward.as_ref().unwrap(), out.done_logits.as_ref().unwrap());
            assert_eq!((r.dims(), d.dims()), (&[2, 1][..], &[2, 2][..]));
            assert!(!r.same_storage(d));
        } else {
            assert!(out.reward.is_none() && out.done_logits.is_none());
        }
    }

    // Rectangular W×H + patch_size {1, 2, 4} + continuous action history + recurrent memory.
    for p in [1usize, 2, 4] {
        let c = DiTWorldConfig::from_scale(
            DiTScale::TinyTest,
            [24, 16],
            3,
            WorldActionConfig::Continuous { dim: 2 },
        )
        .with_patch_size(p)
        .with_latent_channels(4)
        .with_memory_channels(8)
        .with_reward_done(true);
        let m = DiTWorldModel::new(c, &mut rng).unwrap();
        assert_eq!(m.memory_shape(2, [16, 24]), Some([2, 8, 16 / p, 24 / p]));
        let (x_t, ctx) = (
            Tensor::randn([2, 4, 16, 24], 0.0, 0.5, &mut rng),
            Tensor::randn([2, 12, 16, 24], 0.0, 0.5, &mut rng),
        );
        let (t, tau, act_h) = (
            Tensor::from_slice(&[0.2f32, 0.8], [2, 1]).unwrap(),
            Tensor::from_slice(&[0.1f32, 0.0], [2, 1]).unwrap(),
            Tensor::randn([2, 3, 3], 0.0, 0.5, &mut rng),
        );
        let out = m.predict_velocity_with_memory(&x_t, &ctx, &t, &tau, &act_h, None).unwrap();
        let mem = out.memory_out.as_ref().unwrap();
        assert_eq!((out.velocity.dims(), mem.dims()), (&[2, 4, 16, 24][..], &[2, 8, 16 / p, 24 / p][..]));
        assert_tight_dense(mem, "mem");
        let out2 = m.predict_velocity_with_memory(&x_t, &ctx, &t, &tau, &act_h, Some(mem)).unwrap();
        assert_ne!(bits(out2.memory_out.as_ref().unwrap()), bits(mem));
        assert!(
            m.predict_velocity_with_memory(&x_t, &ctx, &t, &tau, &act_h, Some(&Tensor::zeros([2, 8, 1, 1])))
                .is_err()
        );
        if p > 1 {
            assert_eq!(m.memory_shape(1, [15, 24]), Some([1, 8, 0, 0]));
        }
    }
    let mut eng = RolloutEngine::new(
        DiTWorldModel::new(
            DiTWorldConfig::from_scale(
                DiTScale::TinyTest,
                [16, 16],
                2,
                WorldActionConfig::Discrete { num_actions: 4 },
            )
            .with_patch_size(4)
            .with_memory_channels(8),
            &mut Rng::seed(19),
        )
        .unwrap(),
        SampleConfig::new(OdeSolver::Euler, 1),
        19,
    )
    .unwrap();
    assert!(eng.reset_tensor(Tensor::zeros([1, 6, 15, 24]), Some(19)).is_err());
}

#[test]
fn dit_gradient_flow_checkpoint_and_depth1_amp_parity() {
    let mut rng = Rng::seed(42);
    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.5,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    for (act_cfg, act_t, depth, amp) in [
        (
            WorldActionConfig::Discrete { num_actions: 4 },
            Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap(),
            2usize,
            false,
        ),
        (
            WorldActionConfig::Continuous { dim: 2 },
            Tensor::from_slice(&[0.5f32, -0.25, -0.8, 0.4], [2, 2]).unwrap(),
            2,
            false,
        ),
        (
            WorldActionConfig::Discrete { num_actions: 4 },
            Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap(),
            1,
            true,
        ),
    ] {
        let cfg = DiTWorldConfig::from_scale(DiTScale::TinyTest, [16, 16], 2, act_cfg)
            .with_patch_size(2)
            .with_dims(64, depth, 4)
            .with_reward_done(true)
            .with_memory_channels(8);
        let mut model = DiTWorldModel::new(cfg, &mut Rng::seed(7)).unwrap();
        randomize_zero_init_layers(&model, 91, 0.08);
        let (x1, ctx) = (
            Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng),
            Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng),
        );
        let (rew, done) = (
            Tensor::from_slice(&[1.25f32, -0.75], [2]).unwrap(),
            Tensor::from_slice(&[0u8, 1], [2]).unwrap(),
        );

        let (l_plain, g_plain) = with_autocast(amp, || {
            let l = obj
                .compute_loss(&model, &x1, &ctx, &act_t, Some(&rew), Some(&done), &mut Rng::seed(123))
                .unwrap();
            (l.total_value, l.total.backward().unwrap())
        });
        model.set_grad_checkpoint(true);
        let (l_ckpt, g_ckpt) = with_autocast(amp, || {
            let l = obj
                .compute_loss(&model, &x1, &ctx, &act_t, Some(&rew), Some(&done), &mut Rng::seed(123))
                .unwrap();
            (l.total_value, l.total.backward().unwrap())
        });
        assert!((l_ckpt - l_plain).abs() < 1e-5);
        for (name, p) in model.named_parameters() {
            let gp = g_plain.get(&p).unwrap_or_else(|| panic!("missing grad {name}"));
            let vals = f32s(gp);
            assert!(
                vals.iter().all(|v| v.is_finite()) && vals.iter().any(|v| v.abs() > 0.0),
                "bad grad {name}"
            );
            assert_close(g_ckpt.get(&p).unwrap(), gp, 1e-4, 1e-4, &format!("ckpt {name}"));
        }
    }
}

#[test]
fn dit_flow_objective_cpu_training_convergence() {
    let cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_patch_size(4)
    .with_dims(64, 2, 4)
    .with_reward_done(true);
    let model = DiTWorldModel::new(cfg, &mut Rng::seed(17)).unwrap();
    let (batch, actions_raw, rewards_raw, dones_raw) =
        (4usize, [0u32, 1, 0, 1], [1.0f32, -1.0, 1.0, -1.0], [0u8, 1, 0, 1]);
    let (mut ctx_data, mut x1_data) = (vec![0.0f32; batch * 6 * 256], vec![0.0f32; batch * 3 * 256]);
    for (b, &act) in actions_raw.iter().enumerate() {
        for c in 0..3 {
            for y in 0..16 {
                for x in 0..16 {
                    let base = if (y / 4 + x / 4) % 2 == 0 { -0.2 } else { 0.2 };
                    ctx_data[((b * 6 + c) * 16 + y) * 16 + x] = base;
                    ctx_data[((b * 6 + 3 + c) * 16 + y) * 16 + x] = base;
                    let delta = if (act == 0 && x < 8) || (act == 1 && x >= 8) { 0.6 } else { -0.3 };
                    x1_data[((b * 3 + c) * 16 + y) * 16 + x] = base + delta;
                }
            }
        }
    }
    let (ctx, x1) = (
        Tensor::from_vec(ctx_data, [batch, 6, 16, 16]).unwrap(),
        Tensor::from_vec(x1_data, [batch, 3, 16, 16]).unwrap(),
    );
    let (act, rew, done) = (
        Tensor::from_slice(&actions_raw, [batch]).unwrap(),
        Tensor::from_slice(&rewards_raw, [batch]).unwrap(),
        Tensor::from_slice(&dones_raw, [batch]).unwrap(),
    );
    let obj = FlowObjective::new(FlowObjectiveConfig {
        logit_normal_mean: -0.5,
        logit_normal_std: 0.5,
        t_zero_prob: 0.25,
        context_noise_prob: 0.0,
        max_context_noise: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let mut opt = AdamW::new(StandardGroups::from_module(&model).into_groups(5e-3, 0.9, 0.0)).unwrap();
    let mut acc = GradAccumulator::new(&model.parameters());
    let eval_loss = || {
        let _g = no_grad();
        obj.compute_loss(&model, &x1, &ctx, &act, Some(&rew), Some(&done), &mut Rng::seed(999))
            .unwrap()
            .total_value
    };
    let init = eval_loss();
    let mut step_rng = Rng::seed(2026);
    for _ in 0..48 {
        let l = obj.compute_loss(&model, &x1, &ctx, &act, Some(&rew), Some(&done), &mut step_rng).unwrap();
        assert!(l.total_value.is_finite());
        acc.add(&l.total.backward().unwrap()).unwrap();
        acc.clip_grad_norm(5.0).unwrap();
        opt.step(&acc).unwrap();
        acc.zero();
    }
    assert!(eval_loss() < init * 0.25);
}

#[test]
fn dit_rollout_batched_crn_parity_latent_codec_and_unpatchify_ordering() {
    for mem_ch in [0usize, 8] {
        let cfg = DiTWorldConfig::from_scale(
            DiTScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 5 },
        )
        .with_patch_size(2)
        .with_reward_done(true)
        .with_memory_channels(mem_ch);
        let base = DiTWorldModel::new(cfg, &mut Rng::seed(31)).unwrap();
        randomize_zero_init_layers(&base, 101, 0.12);
        if mem_ch == 0 {
            let mut rng = Rng::seed(9);
            let _g = no_grad();
            let (ctx, z0, act) = (
                Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng),
                Tensor::randn([1, 3, 16, 16], 0.0, 1.0, &mut rng),
                Tensor::from_slice(&[2u32], [1]).unwrap(),
            );
            let e = bits(
                &sample_next_frame_from_noise(
                    &base,
                    &ctx,
                    &act,
                    &z0,
                    &SampleConfig::new(OdeSolver::Euler, 2),
                )
                .unwrap()
                .frame,
            );
            let m = bits(
                &sample_next_frame_from_noise(
                    &base,
                    &ctx,
                    &act,
                    &z0,
                    &SampleConfig::new(OdeSolver::Midpoint, 2),
                )
                .unwrap()
                .frame,
            );
            let h = bits(
                &sample_next_frame_from_noise(&base, &ctx, &act, &z0, &SampleConfig::new(OdeSolver::Heun, 2))
                    .unwrap()
                    .frame,
            );
            let g = bits(
                &sample_next_frame_from_noise(
                    &base,
                    &ctx,
                    &act,
                    &z0,
                    &SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(2.0),
                )
                .unwrap()
                .frame,
            );
            assert!(e != m && e != h && e != g);
        }
        let sc = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.5);
        let frames = vec![synth_image(16, 16, 1), synth_image(16, 16, 2)];
        let mut batched = BatchedRolloutEngine::new(clone_dit_model(&base, Device::Cpu), sc, 3, 777).unwrap();
        batched.set_noise_mode(BatchedNoiseMode::Shared);
        batched.reset_broadcast(&frames, &[Action::Discrete(3)], Some(777)).unwrap();
        let mut singles: Vec<_> = (0..3)
            .map(|_| {
                let mut eng = RolloutEngine::new(clone_dit_model(&base, Device::Cpu), sc, 777).unwrap();
                eng.reset_frames_with_actions(&frames, &[Action::Discrete(3)], Some(777)).unwrap();
                eng
            })
            .collect();
        for actions in [
            vec![Action::Discrete(0), Action::Discrete(2), Action::Discrete(4)],
            vec![Action::Discrete(3), Action::Discrete(1), Action::Discrete(0)],
        ] {
            let bs = batched.step_batch(&actions).unwrap();
            for (bi, (eng, act)) in singles.iter_mut().zip(actions.iter()).enumerate() {
                let ss = eng.step(act).unwrap();
                assert_close(
                    &bs.frames.as_ref().unwrap().narrow(0, bi, 1).unwrap(),
                    &ss.frame,
                    1e-4,
                    1e-4,
                    "frame",
                );
                assert_close(
                    &bs.reward_tensor.as_ref().unwrap().narrow(0, bi, 1).unwrap(),
                    ss.reward_tensor.as_ref().unwrap(),
                    1e-4,
                    1e-4,
                    "rew",
                );
                assert_close(
                    &bs.done_logits.as_ref().unwrap().narrow(0, bi, 1).unwrap(),
                    ss.done_logits.as_ref().unwrap(),
                    1e-4,
                    1e-4,
                    "done",
                );
            }
        }
    }

    // LatentDiTWorldModel + BatchedRolloutEngine::step_batch_latents.
    let vae = tiny_vae(4, 4, 55);
    let dit = DiTWorldModel::new(
        DiTWorldConfig::from_scale(
            DiTScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_patch_size(2)
        .with_dims(64, 2, 4)
        .with_latent_channels(4)
        .with_reward_done(true),
        &mut Rng::seed(56),
    )
    .unwrap();
    let mut bl = BatchedRolloutEngine::new(
        LatentDiTWorldModel::new(dit, vae).unwrap(),
        SampleConfig::new(OdeSolver::Euler, 2),
        2,
        88,
    )
    .unwrap();
    bl.reset_broadcast(&[synth_image(32, 32, 3), synth_image(32, 32, 4)], &[Action::Discrete(1)], Some(88))
        .unwrap();
    let ls = bl.step_batch_latents(&[Action::Discrete(0), Action::Discrete(2)]).unwrap();
    assert!(ls.frames.is_none() && ls.raw_latents.dims() == [2, 4, 8, 8]);
    assert_eq!(
        bl.step_batch(&[Action::Discrete(1), Action::Discrete(3)]).unwrap().frames.unwrap().dims(),
        &[2, 3, 32, 32]
    );

    // Exact rectangular unpatchify ordering check (H=12, W=20, p=4 => 3x5 patches).
    let (h, w, p, c_z, d) = (12usize, 20usize, 4usize, 3usize, 16usize);
    let m = DiTWorldModel::new(
        DiTWorldConfig::from_scale(
            DiTScale::TinyTest,
            [24, 16],
            1,
            WorldActionConfig::Discrete { num_actions: 2 },
        )
        .with_patch_size(p)
        .with_dims(d, 1, 2),
        &mut Rng::seed(10),
    )
    .unwrap();
    let _g = no_grad();
    let mut pe_w = vec![0.0f32; d * 2 * c_z * p * p];
    pe_w[0] = 1.0;
    pe_w[(2 * c_z + 1) * p * p] = 1.0;
    let (mut fp_w, mut fp_b) = (vec![0.0f32; c_z * p * p * d], vec![0.0f32; c_z * p * p]);
    for c in 0..c_z {
        for py in 0..p {
            for px in 0..p {
                let row = (c * p + py) * p + px;
                fp_w[row * d + 1] = 1.0;
                fp_b[row] = (c * 100 + py * 10 + px) as f32;
            }
        }
    }
    for (name, param) in m.named_parameters() {
        match name.as_str() {
            "patch_embed.weight" => {
                param.copy_from(&Tensor::from_vec(pe_w.clone(), [d, 2 * c_z, p, p]).unwrap()).unwrap()
            }
            "patch_embed.bias" => param.copy_from(&Tensor::zeros([d])).unwrap(),
            "final_proj.weight" => {
                param.copy_from(&Tensor::from_vec(fp_w.clone(), [c_z * p * p, d]).unwrap()).unwrap()
            }
            "final_proj.bias" => {
                param.copy_from(&Tensor::from_vec(fp_b.clone(), [c_z * p * p]).unwrap()).unwrap()
            }
            _ => {}
        }
    }
    let mut x_data = vec![0.0f32; c_z * h * w];
    for iy in 0..(h / p) {
        for ix in 0..(w / p) {
            x_data[iy * p * w + ix * p] = 10.0;
            x_data[(h + iy * p) * w + ix * p] = (iy * (w / p) + ix) as f32;
        }
    }
    let x_t = Tensor::from_vec(x_data, [1, c_z, h, w]).unwrap();
    let out = m
        .predict_velocity(
            &x_t,
            &Tensor::zeros([1, c_z, h, w]),
            &Tensor::zeros([1]),
            &Tensor::zeros([1]),
            &Tensor::from_slice(&[0u32], [1]).unwrap(),
        )
        .unwrap();
    let delta = f32s(&out.velocity.add(&x_t).unwrap());
    for c in 0..c_z {
        for iy in 0..(h / p) {
            for ix in 0..(w / p) {
                let idx = (iy * (w / p) + ix) as f32;
                let mu = (10.0 + idx) / d as f32;
                let var = ((10.0 - mu).powi(2) + (idx - mu).powi(2) + (d - 2) as f32 * mu.powi(2)) / d as f32;
                let norm1 = (idx - mu) / (var + 1e-5f32).sqrt();
                for py in 0..p {
                    for px in 0..p {
                        let got = delta[(c * h + iy * p + py) * w + ix * p + px];
                        let want = (c * 100 + py * 10 + px) as f32 + norm1;
                        assert!((got - want).abs() < 1e-3);
                    }
                }
            }
        }
    }
}
