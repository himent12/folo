//! Unit, integration, convergence, rollout, and GPU parity tests for [`DiTWorldModel`],
//! [`LatentDiTWorldModel`], [`DiTWorldConfig`], and [`DiTScale`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_world::model::dit::{DEFAULT_DIT_MLP_RATIO, LatentDiTWorldModel};
use folo_world::model::{DiTScale, DiTWorldConfig, DiTWorldModel};
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, FlowObjective, FlowObjectiveConfig, OdeSolver, RolloutEngine,
    SampleConfig, WorldActionConfig, WorldModel, WorldVae, WorldVaeConfig, sample_next_frame_from_noise,
};

fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
}

fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let g = f32s(got);
    let w = f32s(want);
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol {atol}, rtol {rtol})"
        );
    }
}

fn assert_tight_dense(t: &Tensor, label: &str) {
    assert!(t.is_contiguous(), "{label}: expected contiguous");
    assert_eq!(t.layout().offset(), 0, "{label}: expected zero offset");
    assert_eq!(t.with_view(|v| v.storage.len()), t.numel(), "{label}: expected tight storage");
}

fn perturb_zero_init_layers(model: &impl Module, seed: u64, std: f32) {
    let mut rng = Rng::seed(seed);
    let _g = no_grad();
    for (name, p) in model.named_parameters() {
        if name.starts_with("final_proj.")
            || name.contains("adaln.proj.")
            || name.contains("final_film.proj.")
            || name.contains("fuse_out.")
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, std, &mut rng)).unwrap();
        }
    }
}

fn clone_dit_model(src: &DiTWorldModel) -> DiTWorldModel {
    let dst = DiTWorldModel::new(src.dit_config().clone(), &mut Rng::seed(999)).unwrap();
    let _g = no_grad();
    for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
        d.tensor.copy_from(&s.tensor).unwrap();
    }
    dst
}

fn synth_image(w: u32, h: u32, salt: u8) -> Image {
    let mut data = vec![0u8; (w as usize) * (h as usize) * 3];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * (w as usize) + x) * 3;
            data[idx] = ((x * 7 + y * 3 + salt as usize * 19) & 0xFF) as u8;
            data[idx + 1] = ((x * 5 + y * 11 + salt as usize * 31) & 0xFF) as u8;
            data[idx + 2] = ((x * 13 + y * 2 + salt as usize * 47) & 0xFF) as u8;
        }
    }
    Image { width: w, height: h, data }
}

fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU DiT test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU DiT test on software adapter {}", ctx.summary().name);
        return None;
    }
    folo_gpu::init().ok()
}

#[test]
fn dit_config_validation_serde_and_scales() {
    for (scale, raw, dim, depth, heads) in [
        (DiTScale::TinyTest, "folo-dit-tiny", 128, 2, 4),
        (DiTScale::Nano, "folo-dit-n", 256, 6, 4),
        (DiTScale::Small, "folo-dit-s", 384, 8, 6),
        (DiTScale::Medium, "folo-dit-m", 512, 12, 8),
    ] {
        assert_eq!(scale.as_str(), raw);
        assert_eq!(scale.to_string(), raw);
        assert_eq!(DiTScale::parse(raw).unwrap(), scale);
        assert_eq!((scale.embed_dim(), scale.depth(), scale.num_heads()), (dim, depth, heads));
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

    let json = serde_json::to_string(&cfg).unwrap();
    let back: DiTWorldConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(back, cfg);
    assert!(cfg.same_architecture(&cfg.clone().with_grad_checkpoint(false)));

    // Invalid configs must fail cleanly before allocation.
    assert!(cfg.clone().with_patch_size(0).validate().is_err());
    assert!(cfg.clone().with_patch_size(3).validate().is_err());
    assert!(cfg.clone().with_patch_size(128).validate().is_err());
    assert!(cfg.clone().with_dims(0, 2, 4).validate().is_err());
    assert!(cfg.clone().with_dims(128, 0, 4).validate().is_err());
    assert!(cfg.clone().with_dims(128, 2, 0).validate().is_err());
    assert!(cfg.clone().with_dims(128, 2, 5).validate().is_err());
    assert!(cfg.clone().with_dims(10, 2, 2).validate().is_err()); // head_dim = 5, not % 4
    assert!(cfg.clone().with_mlp_ratio(0.0).validate().is_err());
    assert!(cfg.clone().with_mlp_ratio(-2.0).validate().is_err());
    assert!(cfg.clone().with_mlp_ratio(f32::NAN).validate().is_err());
    assert!(cfg.clone().with_mlp_ratio(f32::INFINITY).validate().is_err());
    assert!(cfg.clone().with_max_grid_hw(8).validate().is_err()); // 64 / 2 = 32 > 8
    // Extreme overflow / OOM configs must be rejected by validate() without panicking.
    assert!(cfg.clone().with_dims(128, usize::MAX, 4).validate().is_err());
    assert!(cfg.clone().with_dims(128, 129, 4).validate().is_err());
    let mut bad_act = cfg.clone();
    bad_act.base.action = WorldActionConfig::Discrete { num_actions: usize::MAX };
    assert!(bad_act.validate().is_err());
    let mut bad_ctx = cfg.clone();
    bad_ctx.base.context_len = 1024;
    assert!(bad_ctx.validate().is_err());
    // 256×256 pixel-space with patch_size=2 requires a 4 GiB attention score matrix -> rejected cleanly.
    let huge_attn = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [256, 256],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_patch_size(2);
    assert!(huge_attn.validate().is_err());
    // Same 256×256 pixel resolution with patch_size=8 (32×32 = 1024 tokens, 16 MiB) is valid.
    assert!(huge_attn.with_patch_size(8).validate().is_ok());
}

#[test]
fn dit_all_scales_shapes_rectangular_patches_and_zero_init() {
    let mut rng = Rng::seed(11);
    let mut prev_params = 0usize;

    // 1. All 4 scales: monotonically growing params, exact shapes, exact zero-init residual.
    for scale in [DiTScale::TinyTest, DiTScale::Nano, DiTScale::Small, DiTScale::Medium] {
        let cfg =
            DiTWorldConfig::from_scale(scale, [16, 16], 2, WorldActionConfig::Discrete { num_actions: 5 })
                .with_reward_done(scale == DiTScale::TinyTest);
        let model = DiTWorldModel::new(cfg, &mut rng).unwrap();
        assert!(model.supports_action_history());
        let params = model.num_parameters();
        assert!(params > prev_params, "{scale:?}: params {params} did not grow over {prev_params}");
        prev_params = params;

        let _g = no_grad();
        let x_t = Tensor::randn([2, 3, 16, 16], 0.0, 1.0, &mut rng);
        let ctx = Tensor::randn([2, 6, 16, 16], 0.0, 1.0, &mut rng);
        let t = Tensor::from_slice(&[0.5f32, 0.99], [2]).unwrap();
        let tau = Tensor::from_slice(&[0.0f32, 0.35], [2]).unwrap();
        let act = Tensor::from_slice(&[1u32, 4], [2]).unwrap();

        let out = model.predict_velocity(&x_t, &ctx, &t, &tau, &act).unwrap();
        assert_eq!(out.velocity.dims(), &[2, 3, 16, 16]);
        assert_tight_dense(&out.velocity, "velocity");

        // Exact zero-init residual check: delta == 0 => x1_hat = (1 - tau) * c_last,
        // velocity = (x1_hat - x_t) / max(1 - t, 0.05).
        let c_last = ctx.narrow(1, 3, 3).unwrap();
        let keep = tau.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap();
        let denom = t.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap().maximum_scalar(0.05).unwrap();
        let want_v = c_last.mul(&keep).unwrap().sub(&x_t).unwrap().div(&denom).unwrap();
        assert_close(&out.velocity, &want_v, 1e-5, 1e-5, &format!("{scale:?} zero-init velocity"));

        if scale == DiTScale::TinyTest {
            let r = out.reward.as_ref().unwrap();
            let d = out.done_logits.as_ref().unwrap();
            assert_eq!(r.dims(), &[2, 1]);
            assert_eq!(d.dims(), &[2, 2]);
            assert_tight_dense(r, "reward");
            assert_tight_dense(d, "done_logits");
            assert!(!r.same_storage(d), "reward and done_logits must have distinct buffers");
        } else {
            assert!(out.reward.is_none() && out.done_logits.is_none());
        }
    }

    // 2. Rectangular W×H, patch_size = 1, 2, 4, latent channels, discrete & continuous action histories.
    for patch_size in [1usize, 2, 4] {
        let cfg = DiTWorldConfig::from_scale(
            DiTScale::TinyTest,
            [24, 16],
            3,
            WorldActionConfig::Continuous { dim: 2 },
        )
        .with_patch_size(patch_size)
        .with_latent_channels(4)
        .with_memory_channels(8)
        .with_reward_done(true);
        let model = DiTWorldModel::new(cfg, &mut rng).unwrap();
        assert_eq!(model.memory_shape(2, [16, 24]), Some([2, 8, 16 / patch_size, 24 / patch_size]));

        let _g = no_grad();
        let x_t = Tensor::randn([2, 4, 16, 24], 0.0, 0.5, &mut rng);
        let ctx = Tensor::randn([2, 12, 16, 24], 0.0, 0.5, &mut rng);
        let t = Tensor::from_slice(&[0.2f32, 0.8], [2, 1]).unwrap();
        let tau = Tensor::from_slice(&[0.1f32, 0.0], [2, 1]).unwrap();
        // Full 3-step continuous action history with conditioning flag (`[B, L, A + 1]`).
        let act_hist = Tensor::randn([2, 3, 3], 0.0, 0.5, &mut rng);

        let out = model.predict_velocity_with_memory(&x_t, &ctx, &t, &tau, &act_hist, None).unwrap();
        assert_eq!(out.velocity.dims(), &[2, 4, 16, 24]);
        let mem = out.memory_out.as_ref().unwrap();
        assert_eq!(mem.dims(), &[2, 8, 16 / patch_size, 24 / patch_size]);
        assert_tight_dense(mem, "memory_out");

        // Zero-init residual still holds with memory enabled.
        let c_last = ctx.narrow(1, 8, 4).unwrap();
        let keep = tau.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap();
        let denom = t.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap().maximum_scalar(0.05).unwrap();
        let want_v = c_last.mul(&keep).unwrap().sub(&x_t).unwrap().div(&denom).unwrap();
        assert_close(&out.velocity, &want_v, 1e-5, 1e-5, &format!("patch={patch_size} zero-init"));

        // Passing a previous memory state works cleanly; wrong shape or stateless memory fails.
        let out2 = model.predict_velocity_with_memory(&x_t, &ctx, &t, &tau, &act_hist, Some(mem)).unwrap();
        assert_ne!(bits(out2.memory_out.as_ref().unwrap()), bits(mem), "memory state should evolve");
        let bad_mem = Tensor::zeros([2, 8, 1, 1]);
        assert!(model.predict_velocity_with_memory(&x_t, &ctx, &t, &tau, &act_hist, Some(&bad_mem)).is_err());
    }
}

#[test]
fn dit_gradient_flow_all_params_and_grad_checkpoint_parity() {
    let mut rng = Rng::seed(42);
    for (act_cfg, act_tensor) in [
        (
            WorldActionConfig::Discrete { num_actions: 4 },
            Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap(),
        ),
        (
            WorldActionConfig::Continuous { dim: 2 },
            Tensor::from_slice(&[0.5f32, -0.25, -0.8, 0.4], [2, 2]).unwrap(),
        ),
    ] {
        let cfg = DiTWorldConfig::from_scale(DiTScale::TinyTest, [16, 16], 2, act_cfg.clone())
            .with_patch_size(2)
            .with_reward_done(true)
            .with_memory_channels(8);
        let mut model = DiTWorldModel::new(cfg, &mut Rng::seed(7)).unwrap();
        perturb_zero_init_layers(&model, 91, 0.08);

        let x1 = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng);
        let ctx = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
        let rew = Tensor::from_slice(&[1.25f32, -0.75], [2]).unwrap();
        let done = Tensor::from_slice(&[0u8, 1], [2]).unwrap();
        let obj = FlowObjective::new(FlowObjectiveConfig {
            context_noise_prob: 0.5,
            cfg_drop_prob: 0.0,
            ..FlowObjectiveConfig::default()
        })
        .unwrap();

        let loss_plain = obj
            .compute_loss(&model, &x1, &ctx, &act_tensor, Some(&rew), Some(&done), &mut Rng::seed(123))
            .unwrap();
        let grads_plain = loss_plain.total.backward().unwrap();

        let mut saw_adaln = false;
        let mut saw_attn = false;
        let mut saw_swiglu = false;
        let mut saw_cond = false;
        let mut saw_reward = false;
        let mut saw_memory = false;

        for (name, p) in model.named_parameters() {
            let g =
                grads_plain.get(&p).unwrap_or_else(|| panic!("missing gradient for `{name}` ({act_cfg:?})"));
            let vals = f32s(g);
            assert!(vals.iter().all(|v| v.is_finite()), "non-finite grad in `{name}`");
            let max_abs = vals.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            assert!(max_abs > 0.0, "zero gradient in `{name}` ({act_cfg:?})");

            if name.contains("adaln.") {
                saw_adaln = true;
            }
            if name.contains(".attn.") {
                saw_attn = true;
            }
            if name.contains(".ffn.") {
                saw_swiglu = true;
            }
            if name.starts_with("cond_embed.") {
                saw_cond = true;
            }
            if name.starts_with("reward_done_head.") {
                saw_reward = true;
            }
            if name.starts_with("spatial_memory.") {
                saw_memory = true;
            }
        }
        assert!(
            saw_adaln && saw_attn && saw_swiglu && saw_cond && saw_reward && saw_memory,
            "expected all module groups to appear in named_parameters"
        );

        // Activation checkpointing must match non-checkpointed loss and every parameter gradient.
        model.set_grad_checkpoint(true);
        let loss_ckpt = obj
            .compute_loss(&model, &x1, &ctx, &act_tensor, Some(&rew), Some(&done), &mut Rng::seed(123))
            .unwrap();
        assert!(
            (loss_ckpt.total_value - loss_plain.total_value).abs() < 1e-6,
            "ckpt loss mismatch: {} vs {}",
            loss_ckpt.total_value,
            loss_plain.total_value
        );
        let grads_ckpt = loss_ckpt.total.backward().unwrap();
        for (name, p) in model.named_parameters() {
            assert_close(
                grads_ckpt.get(&p).unwrap(),
                grads_plain.get(&p).unwrap(),
                1e-5,
                1e-5,
                &format!("ckpt grad {name}"),
            );
        }
    }
}

#[test]
fn dit_flow_objective_cpu_training_convergence() {
    // Deterministic synthetic action-conditioned patch task:
    // Action 0 brightens the left half of the 16x16 frame; action 1 brightens the right half.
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

    let batch = 4usize;
    let mut ctx_data = vec![0.0f32; batch * 6 * 16 * 16];
    let mut x1_data = vec![0.0f32; batch * 3 * 16 * 16];
    let actions_raw = [0u32, 1, 0, 1];
    let rewards_raw = [1.0f32, -1.0, 1.0, -1.0];
    let dones_raw = [0u8, 1, 0, 1];
    for (b, &act) in actions_raw.iter().enumerate() {
        for c in 0..3 {
            for y in 0..16 {
                for x in 0..16 {
                    let base = if (y / 4 + x / 4) % 2 == 0 { -0.2 } else { 0.2 };
                    // Context frames `c0` and `c1` hold the base pattern.
                    ctx_data[((b * 6 + c) * 16 + y) * 16 + x] = base;
                    ctx_data[((b * 6 + 3 + c) * 16 + y) * 16 + x] = base;
                    // Target frame shifts brightness by action.
                    let delta = if (act == 0 && x < 8) || (act == 1 && x >= 8) { 0.6 } else { -0.3 };
                    x1_data[((b * 3 + c) * 16 + y) * 16 + x] = base + delta;
                }
            }
        }
    }
    let ctx = Tensor::from_vec(ctx_data, [batch, 6, 16, 16]).unwrap();
    let x1 = Tensor::from_vec(x1_data, [batch, 3, 16, 16]).unwrap();
    let act = Tensor::from_slice(&actions_raw, [batch]).unwrap();
    let rew = Tensor::from_slice(&rewards_raw, [batch]).unwrap();
    let done = Tensor::from_slice(&dones_raw, [batch]).unwrap();

    let obj = FlowObjective::new(FlowObjectiveConfig {
        logit_normal_mean: -0.5,
        logit_normal_std: 0.5,
        t_zero_prob: 0.25,
        context_noise_prob: 0.0,
        max_context_noise: 0.0,
        cfg_drop_prob: 0.0,
        ..FlowObjectiveConfig::default()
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
    let initial_loss = eval_loss();

    let mut step_rng = Rng::seed(2026);
    for step in 0..48 {
        let loss = obj.compute_loss(&model, &x1, &ctx, &act, Some(&rew), Some(&done), &mut step_rng).unwrap();
        assert!(loss.total_value.is_finite(), "non-finite loss at step {step}: {}", loss.total_value);
        acc.add(&loss.total.backward().unwrap()).unwrap();
        acc.clip_grad_norm(5.0).unwrap();
        opt.step(&acc).unwrap();
        acc.zero();
    }

    let final_loss = eval_loss();
    assert!(
        final_loss < initial_loss * 0.25,
        "DiT FlowObjective loss did not converge cleanly: initial={initial_loss:.4}, final={final_loss:.4}"
    );
}

#[test]
fn dit_rollout_batched_crn_parity_and_latent_codec() {
    // 1. OdeSolver {Euler, Midpoint, Heun} + CFG guidance + RolloutEngine vs BatchedRolloutEngine (Shared CRN)
    //    with both stateless and recurrent memory.
    for memory_channels in [0usize, 8] {
        let cfg = DiTWorldConfig::from_scale(
            DiTScale::TinyTest,
            [16, 16],
            2,
            WorldActionConfig::Discrete { num_actions: 5 },
        )
        .with_patch_size(2)
        .with_reward_done(true)
        .with_memory_channels(memory_channels);
        let base_model = DiTWorldModel::new(cfg, &mut Rng::seed(31)).unwrap();
        perturb_zero_init_layers(&base_model, 101, 0.12);

        if memory_channels == 0 {
            let mut rng = Rng::seed(9);
            let _g = no_grad();
            let ctx = Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng);
            let z0 = Tensor::randn([1, 3, 16, 16], 0.0, 1.0, &mut rng);
            let act = Tensor::from_slice(&[2u32], [1]).unwrap();
            let euler = sample_next_frame_from_noise(
                &base_model,
                &ctx,
                &act,
                &z0,
                &SampleConfig::new(OdeSolver::Euler, 2),
            )
            .unwrap();
            let midpoint = sample_next_frame_from_noise(
                &base_model,
                &ctx,
                &act,
                &z0,
                &SampleConfig::new(OdeSolver::Midpoint, 2),
            )
            .unwrap();
            let heun = sample_next_frame_from_noise(
                &base_model,
                &ctx,
                &act,
                &z0,
                &SampleConfig::new(OdeSolver::Heun, 2),
            )
            .unwrap();
            assert_ne!(bits(&euler.frame), bits(&midpoint.frame));
            assert_ne!(bits(&euler.frame), bits(&heun.frame));

            let guided = sample_next_frame_from_noise(
                &base_model,
                &ctx,
                &act,
                &z0,
                &SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(2.0),
            )
            .unwrap();
            assert_ne!(bits(&guided.frame), bits(&euler.frame), "CFG scale 2.0 must alter output");
        }

        let batch = 3usize;
        let sample_cfg = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.5);
        let seed = 777u64;
        let frames = vec![synth_image(16, 16, 1), synth_image(16, 16, 2)];
        let init_actions = vec![Action::Discrete(3)];

        let mut batched =
            BatchedRolloutEngine::new(clone_dit_model(&base_model), sample_cfg, batch, seed).unwrap();
        batched.set_noise_mode(BatchedNoiseMode::Shared);
        batched.reset_broadcast(&frames, &init_actions, Some(seed)).unwrap();

        let mut singles: Vec<RolloutEngine<DiTWorldModel>> = (0..batch)
            .map(|_| {
                let mut eng = RolloutEngine::new(clone_dit_model(&base_model), sample_cfg, seed).unwrap();
                eng.reset_frames_with_actions(&frames, &init_actions, Some(seed)).unwrap();
                eng
            })
            .collect();

        let schedule = [
            vec![Action::Discrete(0), Action::Discrete(2), Action::Discrete(4)],
            vec![Action::Discrete(3), Action::Discrete(1), Action::Discrete(0)],
        ];
        for (step_idx, actions) in schedule.iter().enumerate() {
            let b_step = batched.step_batch(actions).unwrap();
            for (bi, (eng, act)) in singles.iter_mut().zip(actions.iter()).enumerate() {
                let s_step = eng.step(act).unwrap();
                let b_frame = b_step.frames.as_ref().unwrap().narrow(0, bi, 1).unwrap();
                assert_close(
                    &b_frame,
                    &s_step.frame,
                    1e-4,
                    1e-4,
                    &format!("mem={memory_channels} step={step_idx} branch={bi} frame"),
                );
                let b_rew = b_step.reward_tensor.as_ref().unwrap().narrow(0, bi, 1).unwrap();
                assert_close(
                    &b_rew,
                    s_step.reward_tensor.as_ref().unwrap(),
                    1e-4,
                    1e-4,
                    &format!("mem={memory_channels} step={step_idx} branch={bi} reward"),
                );
                let b_done = b_step.done_logits.as_ref().unwrap().narrow(0, bi, 1).unwrap();
                assert_close(
                    &b_done,
                    s_step.done_logits.as_ref().unwrap(),
                    1e-4,
                    1e-4,
                    &format!("mem={memory_channels} step={step_idx} branch={bi} done"),
                );
            }
        }
    }

    // 2. LatentDiTWorldModel composition with WorldVae + RolloutEngine + BatchedRolloutEngine::step_batch_latents.
    let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4);
    let vae = WorldVae::new(vae_cfg, &mut Rng::seed(55)).unwrap();
    let dit_cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_patch_size(2)
    .with_dims(64, 2, 4)
    .with_latent_channels(4)
    .with_reward_done(true);
    let dit = DiTWorldModel::new(dit_cfg, &mut Rng::seed(56)).unwrap();
    perturb_zero_init_layers(&dit, 57, 0.08);

    let latent_dit = LatentDiTWorldModel::new(dit, vae).unwrap();
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 2);
    let frames = vec![synth_image(32, 32, 3), synth_image(32, 32, 4)];
    let mut batched_lat = BatchedRolloutEngine::new(latent_dit, sample_cfg, 2, 88).unwrap();
    batched_lat.reset_broadcast(&frames, &[Action::Discrete(1)], Some(88)).unwrap();
    let lat_step = batched_lat.step_batch_latents(&[Action::Discrete(0), Action::Discrete(2)]).unwrap();
    assert!(lat_step.frames.is_none());
    assert_eq!(lat_step.raw_latents.dims(), &[2, 4, 8, 8]);
    let full_step = batched_lat.step_batch(&[Action::Discrete(1), Action::Discrete(3)]).unwrap();
    assert_eq!(full_step.frames.as_ref().unwrap().dims(), &[2, 3, 32, 32]);
}

#[test]
fn dit_gpu_parity_and_forward_plans_run_many() {
    let Some(dev) = gpu() else { return };
    let mut rng = Rng::seed(2027);
    let cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_patch_size(2)
    .with_reward_done(true)
    .with_memory_channels(8);

    let cpu_model = DiTWorldModel::new(cfg.clone(), &mut Rng::seed(12)).unwrap();
    perturb_zero_init_layers(&cpu_model, 73, 0.1);

    let mut gpu_model = clone_dit_model(&cpu_model);
    gpu_model.to_device(dev).unwrap();

    // 1. Forward & backward parity on GPU vs CPU (including reward, done, and recurrent memory).
    let x_cpu = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng).requires_grad_();
    let ctx_cpu = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
    let t_cpu = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
    let tau_cpu = Tensor::from_slice(&[0.0f32, 0.25], [2]).unwrap();
    let act_cpu = Tensor::from_slice(&[1u32, 3, 2, 4], [2, 2]).unwrap();
    let mem_cpu = Tensor::randn([2, 8, 8, 8], 0.0, 0.3, &mut rng);

    let x_gpu = x_cpu.detach().to_device(dev).unwrap().requires_grad_();
    let ctx_gpu = ctx_cpu.to_device(dev).unwrap();
    let t_gpu = t_cpu.to_device(dev).unwrap();
    let tau_gpu = tau_cpu.to_device(dev).unwrap();
    let act_gpu = act_cpu.to_device(dev).unwrap();
    let mem_gpu = mem_cpu.to_device(dev).unwrap();

    let y_cpu = cpu_model
        .predict_velocity_with_memory(&x_cpu, &ctx_cpu, &t_cpu, &tau_cpu, &act_cpu, Some(&mem_cpu))
        .unwrap();
    let y_gpu = gpu_model
        .predict_velocity_with_memory(&x_gpu, &ctx_gpu, &t_gpu, &tau_gpu, &act_gpu, Some(&mem_gpu))
        .unwrap();
    assert_close(&y_gpu.velocity, &y_cpu.velocity, 3e-3, 3e-3, "gpu dit velocity");
    assert_close(
        y_gpu.reward.as_ref().unwrap(),
        y_cpu.reward.as_ref().unwrap(),
        3e-3,
        3e-3,
        "gpu dit reward",
    );
    assert_close(
        y_gpu.done_logits.as_ref().unwrap(),
        y_cpu.done_logits.as_ref().unwrap(),
        3e-3,
        3e-3,
        "gpu dit done_logits",
    );
    assert_close(
        y_gpu.memory_out.as_ref().unwrap(),
        y_cpu.memory_out.as_ref().unwrap(),
        3e-3,
        3e-3,
        "gpu dit memory_out",
    );

    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();
    let rew_cpu = Tensor::from_slice(&[1.0f32, -0.5], [2]).unwrap();
    let done_cpu = Tensor::from_slice(&[0u8, 1], [2]).unwrap();
    let rew_gpu = rew_cpu.to_device(dev).unwrap();
    let done_gpu = done_cpu.to_device(dev).unwrap();

    let l_cpu = obj
        .compute_loss(
            &cpu_model,
            &x_cpu.detach(),
            &ctx_cpu,
            &act_cpu,
            Some(&rew_cpu),
            Some(&done_cpu),
            &mut Rng::seed(33),
        )
        .unwrap();
    let l_gpu = obj
        .compute_loss(
            &gpu_model,
            &x_gpu.detach(),
            &ctx_gpu,
            &act_gpu,
            Some(&rew_gpu),
            Some(&done_gpu),
            &mut Rng::seed(33),
        )
        .unwrap();
    assert!(
        (l_gpu.total_value - l_cpu.total_value).abs() < 3e-3,
        "gpu dit loss parity: gpu={}, cpu={}",
        l_gpu.total_value,
        l_cpu.total_value
    );
    let g_cpu = l_cpu.total.backward().unwrap();
    let g_gpu = l_gpu.total.backward().unwrap();
    for ((name, pc), (_, pg)) in cpu_model.named_parameters().into_iter().zip(gpu_model.named_parameters()) {
        assert_close(
            g_gpu.get(&pg).unwrap(),
            g_cpu.get(&pc).unwrap(),
            8e-3,
            8e-3,
            &format!("gpu dit grad {name}"),
        );
    }

    // 2. RolloutEngine GPU-vs-CPU parity AND ForwardPlans::run_many replays >= 1.
    let init_ctx = Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng);
    let mut cpu_eng = RolloutEngine::new(cpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 555).unwrap();
    let mut gpu_eng = RolloutEngine::new(gpu_model, SampleConfig::new(OdeSolver::Midpoint, 2), 555).unwrap();
    cpu_eng.reset_tensor(init_ctx.clone(), Some(555)).unwrap();
    gpu_eng.reset_tensor(init_ctx, Some(555)).unwrap();

    let actions = [Action::Discrete(1), Action::Discrete(2), Action::Discrete(3), Action::Discrete(0)];
    for (i, a) in actions.iter().enumerate() {
        let sc = cpu_eng.step(a).unwrap();
        let sg = gpu_eng.step(a).unwrap();
        assert_close(&sg.frame, &sc.frame, 5e-3, 5e-3, &format!("gpu dit midpoint step {i}"));
    }
    assert!(
        gpu_eng.plan_replays() >= 1,
        "expected ForwardPlans::run_many replay on DiT RolloutEngine (replays={}, refusal={:?})",
        gpu_eng.plan_replays(),
        gpu_eng.plan_refusal()
    );

    // 3. BatchedRolloutEngine ForwardPlans::run_many replay on GPU.
    let mut gpu_batched_model = DiTWorldModel::new(cfg, &mut Rng::seed(12)).unwrap();
    perturb_zero_init_layers(&gpu_batched_model, 73, 0.1);
    gpu_batched_model.to_device(dev).unwrap();
    let mut batched_eng =
        BatchedRolloutEngine::new(gpu_batched_model, SampleConfig::new(OdeSolver::Euler, 2), 2, 77).unwrap();
    let frames = vec![synth_image(16, 16, 5), synth_image(16, 16, 6)];
    batched_eng.reset_broadcast(&frames, &[Action::Discrete(0)], Some(77)).unwrap();
    for _ in 0..3 {
        let _ = batched_eng.step_batch(&[Action::Discrete(1), Action::Discrete(4)]).unwrap();
    }
    assert!(
        batched_eng.plan_replays() >= 1,
        "expected ForwardPlans::run_many replay on DiT BatchedRolloutEngine (replays={}, refusal={:?})",
        batched_eng.plan_replays(),
        batched_eng.plan_refusal()
    );

    // 4. Depth-1 recurrent F16 rollout replay on GPU (`ForwardPlans::run_many` + F16 weights).
    let cfg_d1 = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_patch_size(2)
    .with_dims(64, 1, 4)
    .with_memory_channels(8)
    .with_reward_done(true);
    let mut gpu_f16 = DiTWorldModel::new(cfg_d1, &mut Rng::seed(81)).unwrap();
    perturb_zero_init_layers(&gpu_f16, 82, 0.08);
    gpu_f16.to_dtype(DType::F16).unwrap();
    gpu_f16.to_device(dev).unwrap();
    let mut eng_f16 = RolloutEngine::new(gpu_f16, SampleConfig::new(OdeSolver::Euler, 2), 83).unwrap();
    eng_f16.reset_frames(&[synth_image(16, 16, 1), synth_image(16, 16, 2)], Some(83)).unwrap();
    for a in [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2)] {
        let step = eng_f16.step(&a).unwrap();
        assert!(f32s(&step.frame).iter().all(|v| v.is_finite()));
    }
    assert!(
        eng_f16.plan_replays() >= 1,
        "expected ForwardPlans::run_many replay on depth-1 F16 DiT (replays={}, refusal={:?})",
        eng_f16.plan_replays(),
        eng_f16.plan_refusal()
    );
}

#[test]
fn dit_rectangular_unpatchify_ordering_and_depth1_amp_checkpoint() {
    // 1. Exact inter-patch `(iy, ix)` AND intra-patch `(c, py, px)` ordering check on a rectangular
    //    grid (H = 12, W = 20, patch_size = 4 => 3×5 patches):
    //    With zero-init AdaLN-Zero blocks, tokens pass straight from `patch_embed` to `final_norm` -> `final_proj`.
    let (h, w, p, c_z, d) = (12usize, 20usize, 4usize, 3usize, 16usize);
    let (h_p, w_p) = (h / p, w / p);
    let cfg = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [24, 16],
        1,
        WorldActionConfig::Discrete { num_actions: 2 },
    )
    .with_patch_size(p)
    .with_dims(d, 1, 2);
    let model = DiTWorldModel::new(cfg, &mut Rng::seed(10)).unwrap();
    {
        let _g = no_grad();
        let in_ch = 2 * c_z;
        let mut pe_w = vec![0.0f32; d * in_ch * p * p];
        // Channel 0 of patch_embed reads input ch 0 at (0, 0); channel 1 reads input ch 1 at (0, 0).
        pe_w[0] = 1.0;
        pe_w[(d_idx(1, in_ch) + 1) * p * p] = 1.0;
        let mut fp_w = vec![0.0f32; c_z * p * p * d];
        let mut fp_b = vec![0.0f32; c_z * p * p];
        for c in 0..c_z {
            for py in 0..p {
                for px in 0..p {
                    let row = (c * p + py) * p + px;
                    fp_w[row * d + 1] = 1.0;
                    fp_b[row] = (c * 100 + py * 10 + px) as f32;
                }
            }
        }
        for (name, param) in model.named_parameters() {
            match name.as_str() {
                "patch_embed.weight" => {
                    param.copy_from(&Tensor::from_vec(pe_w.clone(), [d, in_ch, p, p]).unwrap()).unwrap();
                }
                "patch_embed.bias" => {
                    param.copy_from(&Tensor::zeros([d])).unwrap();
                }
                "final_proj.weight" => {
                    param.copy_from(&Tensor::from_vec(fp_w.clone(), [c_z * p * p, d]).unwrap()).unwrap();
                }
                "final_proj.bias" => {
                    param.copy_from(&Tensor::from_vec(fp_b.clone(), [c_z * p * p]).unwrap()).unwrap();
                }
                _ => {}
            }
        }
    }
    fn d_idx(out_c: usize, in_ch: usize) -> usize {
        out_c * in_ch
    }
    let _g = no_grad();
    // Encode unique patch index `idx = iy * w_p + ix` in x_t channel 1 at each patch's (0, 0) pixel,
    // with a fixed 10.0 anchor in channel 0 so LayerNorm(token)[1] is strictly unique per `(iy, ix)`.
    let mut x_data = vec![0.0f32; c_z * h * w];
    for iy in 0..h_p {
        for ix in 0..w_p {
            let idx = (iy * w_p + ix) as f32;
            let y0 = iy * p;
            let x0 = ix * p;
            x_data[y0 * w + x0] = 10.0;
            x_data[(h + y0) * w + x0] = idx;
        }
    }
    let x_t = Tensor::from_vec(x_data, [1, c_z, h, w]).unwrap();
    let ctx = Tensor::zeros([1, c_z, h, w]);
    let t = Tensor::from_slice(&[0.0f32], [1]).unwrap();
    let tau = Tensor::from_slice(&[0.0f32], [1]).unwrap();
    let act = Tensor::from_slice(&[0u32], [1]).unwrap();
    let out = model.predict_velocity(&x_t, &ctx, &t, &tau, &act).unwrap();
    // With ctx = 0, t = 0, tau = 0: velocity = delta - x_t => delta = velocity + x_t.
    let delta = f32s(&out.velocity.add(&x_t).unwrap());
    for c in 0..c_z {
        for iy in 0..h_p {
            for ix in 0..w_p {
                let idx = (iy * w_p + ix) as f32;
                let mu = (10.0 + idx) / (d as f32);
                let var =
                    ((10.0 - mu).powi(2) + (idx - mu).powi(2) + ((d - 2) as f32) * mu.powi(2)) / (d as f32);
                let norm1 = (idx - mu) / (var + 1e-5f32).sqrt();
                for py in 0..p {
                    for px in 0..p {
                        let y = iy * p + py;
                        let x = ix * p + px;
                        let got = delta[(c * h + y) * w + x];
                        let want = (c * 100 + py * 10 + px) as f32 + norm1;
                        assert!(
                            (got - want).abs() < 1e-3,
                            "unpatchify mismatch at (c={c}, iy={iy}, ix={ix}, py={py}, px={px}): got {got}, want {want}"
                        );
                    }
                }
            }
        }
    }

    // 2. Depth-1 recurrent DiT with AMP autocast + grad_checkpoint backward parity.
    drop(_g);
    let mut rng = Rng::seed(22);
    let cfg_d1 = DiTWorldConfig::from_scale(
        DiTScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_patch_size(2)
    .with_dims(64, 1, 4)
    .with_memory_channels(8)
    .with_reward_done(true);
    let mut d1 = DiTWorldModel::new(cfg_d1, &mut Rng::seed(23)).unwrap();
    perturb_zero_init_layers(&d1, 24, 0.08);
    let x1 = Tensor::randn([2, 3, 16, 16], 0.0, 0.5, &mut rng);
    let ctx16 = Tensor::randn([2, 6, 16, 16], 0.0, 0.5, &mut rng);
    let act2 = Tensor::from_slice(&[0u32, 1, 2, 3], [2, 2]).unwrap();
    let rew = Tensor::from_slice(&[0.5f32, -0.5], [2]).unwrap();
    let done = Tensor::from_slice(&[0u8, 1], [2]).unwrap();
    let obj = FlowObjective::new(FlowObjectiveConfig {
        context_noise_prob: 0.0,
        cfg_drop_prob: 0.0,
        ..Default::default()
    })
    .unwrap();

    let (loss_plain, grads_plain) = with_autocast(true, || {
        let l =
            obj.compute_loss(&d1, &x1, &ctx16, &act2, Some(&rew), Some(&done), &mut Rng::seed(77)).unwrap();
        let g = l.total.backward().unwrap();
        (l.total_value, g)
    });
    d1.set_grad_checkpoint(true);
    let (loss_ckpt, grads_ckpt) = with_autocast(true, || {
        let l =
            obj.compute_loss(&d1, &x1, &ctx16, &act2, Some(&rew), Some(&done), &mut Rng::seed(77)).unwrap();
        let g = l.total.backward().unwrap();
        (l.total_value, g)
    });
    assert!(
        (loss_ckpt - loss_plain).abs() < 1e-5,
        "depth-1 AMP ckpt loss mismatch: {loss_ckpt} vs {loss_plain}"
    );
    for (name, param) in d1.named_parameters() {
        assert_close(
            grads_ckpt.get(&param).unwrap(),
            grads_plain.get(&param).unwrap(),
            1e-4,
            1e-4,
            &format!("depth-1 AMP ckpt grad {name}"),
        );
    }
}
