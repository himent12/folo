//! Integration tests for causal prediction (`ActionPriorHead`), suffix-only current-action dropout,
//! unconditioned CFG null bypass, autonomous rollouts, `.folo` persistence, and deterministic
//! training convergence.

use crate::common::*;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

use folo_omni::{
    ActionForecastSampling, ActionPriorHead, ActionPriorOutput, AutonomousForecastMode,
    BatchedOmniRolloutEngine, FoloOmniModel, OmniModelConfig, OmniObjectiveConfig, OmniRolloutEngine,
    OmniScale, OmniTrainConfig, OmniWeightsMeta, apply_current_action_dropout, load_omni_weights_from_bytes,
    write_omni_weights_to_bytes,
};

#[test]
fn action_prior_head_finite_diff_grad_check_and_zero_leakage() {
    // 1. Discrete ActionPriorHead with spatial memory + past-only history (`context_len = 3`).
    let mut rng = Rng::seed(5101);
    let disc_cfg = tiny_disc_cfg([32, 32], 3, 3, 5).with_memory_channels(8).with_action_prior_head(true);
    let disc_head = ActionPriorHead::new(&disc_cfg, &mut rng).unwrap();
    let ctx_d = make_synthetic_ctx(&disc_cfg, 2, &mut rng);
    let mem_d = Tensor::randn([2, 8, 4, 4], 0.0, 0.4, &mut rng);
    let act_win_a = Tensor::from_vec(vec![0u32, 2, 4, 1, 3, 0], [2, 3]).unwrap();
    let act_win_b = Tensor::from_vec(vec![0u32, 2, 1, 1, 3, 4], [2, 3]).unwrap(); // only slot L-1 differs
    let act_win_c = Tensor::from_vec(vec![3u32, 2, 4, 1, 3, 0], [2, 3]).unwrap(); // past slot 0 differs

    {
        let _ng = no_grad();
        let logits_of = |act: &Tensor| match disc_head.forward(&ctx_d, Some(&mem_d), Some(act)).unwrap() {
            ActionPriorOutput::Discrete { logits } => logits,
            _ => panic!("expected discrete output"),
        };
        let (la, lb, lc) = (logits_of(&act_win_a), logits_of(&act_win_b), logits_of(&act_win_c));
        assert_bits_eq(&la, &lb, "discrete action_prior zero-leakage slot L-1");
        assert!(tensor_max_abs(&la, &lc) > 1e-6);
        assert_eq!(
            ActionPriorOutput::Discrete { logits: la.clone() }
                .to_actions(ActionForecastSampling::Greedy, None)
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            ActionPriorOutput::Discrete { logits: la }
                .to_actions(ActionForecastSampling::Sample { temperature: 0.7 }, Some(&mut Rng::seed(77)))
                .unwrap()
                .len(),
            2
        );
    }

    let gc = GradCheck { eps: 5e-3, rtol: 3e-2, atol: 3e-3, max_checks: 8, seed: 5102 };
    let w_disc = Tensor::randn([2, 5], 0.0, 0.5, &mut rng);
    let mut disc_inputs = vec![
        ctx_d.n3.clone().requires_grad_(),
        ctx_d.delta_n3.clone().requires_grad_(),
        mem_d.clone().requires_grad_(),
    ];
    disc_inputs.extend(disc_head.named_parameters().into_iter().map(|(_, p)| p));
    grad_check_with(
        |ins| {
            let mut c = ctx_d.clone();
            c.n3 = ins[0].clone();
            c.delta_n3 = ins[1].clone();
            let ActionPriorOutput::Discrete { logits } = disc_head
                .forward(&c, Some(&ins[2]), Some(&act_win_a))
                .map_err(|e| map_err("action_prior_disc", e))?
            else {
                unreachable!()
            };
            logits.mul(&w_disc)?.sum_all()
        },
        &disc_inputs,
        &gc,
    )
    .expect("discrete ActionPriorHead grad_check failed");

    // 2. Continuous ActionPriorHead with spatial memory + past-only history (`context_len = 3`).
    let cont_cfg =
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 3, WorldActionConfig::Continuous { dim: 2 })
            .with_memory_channels(4)
            .with_action_prior_head(true);
    let cont_head = ActionPriorHead::new(&cont_cfg, &mut rng).unwrap();
    let ctx_c = make_synthetic_ctx(&cont_cfg, 2, &mut rng);
    let mem_c = Tensor::randn([2, 4, 4, 4], 0.0, 0.4, &mut rng);
    let cont_a = Tensor::from_slice(
        &[0.2f32, -0.4, 1.0, -0.1, 0.5, 1.0, 0.9, -0.9, 1.0, -0.3, 0.1, 1.0, 0.4, -0.2, 1.0, -0.8, 0.8, 1.0],
        [2, 3, 3],
    )
    .unwrap();
    let cont_b = Tensor::from_slice(
        &[0.2f32, -0.4, 1.0, -0.1, 0.5, 1.0, -0.5, 0.3, 1.0, -0.3, 0.1, 1.0, 0.4, -0.2, 1.0, 0.7, -0.6, 1.0],
        [2, 3, 3],
    )
    .unwrap();
    {
        let _ng = no_grad();
        let cont_of = |act: &Tensor| match cont_head.forward(&ctx_c, Some(&mem_c), Some(act)).unwrap() {
            ActionPriorOutput::Continuous { mean, log_std } => (mean, log_std),
            _ => panic!("expected continuous output"),
        };
        let ((ma, sa), (mb, sb)) = (cont_of(&cont_a), cont_of(&cont_b));
        assert_bits_eq(&ma, &mb, "continuous action_prior mean zero-leakage");
        assert_bits_eq(&sa, &sb, "continuous action_prior log_std zero-leakage");
    }

    let (w_m, w_s) = (Tensor::randn([2, 2], 0.0, 0.5, &mut rng), Tensor::randn([2, 2], 0.0, 0.5, &mut rng));
    let mut cont_inputs = vec![
        ctx_c.n3.clone().requires_grad_(),
        mem_c.clone().requires_grad_(),
        cont_a.narrow(1, 0, 2).unwrap().contiguous().unwrap().requires_grad_(),
    ];
    cont_inputs.extend(cont_head.named_parameters().into_iter().map(|(_, p)| p));
    grad_check_with(
        |ins| {
            let mut c = ctx_c.clone();
            c.n3 = ins[0].clone();
            let ActionPriorOutput::Continuous { mean, log_std } = cont_head
                .forward(&c, Some(&ins[1]), Some(&ins[2]))
                .map_err(|e| map_err("action_prior_cont", e))?
            else {
                unreachable!()
            };
            mean.mul(&w_m)?.sum_all()?.add(&log_std.mul(&w_s)?.sum_all()?)
        },
        &cont_inputs,
        &gc,
    )
    .expect("continuous ActionPriorHead grad_check failed");
}

#[test]
fn suffix_only_action_dropout_preserves_past_slots_and_drops_last_slot() {
    let disc_cfg = WorldActionConfig::Discrete { num_actions: 5 };
    let disc_in = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 0, 2, 1, 4, 1, 3, 2], [4, 3]).unwrap();

    let (mut rng_a, mut rng_b) = (Rng::seed(99), Rng::seed(99));
    let kept = apply_current_action_dropout(&disc_in, &disc_cfg, 4, 3, 0.0, Device::Cpu, &mut rng_a).unwrap();
    assert_eq!(kept.to_vec::<u32>().unwrap(), disc_in.to_vec::<u32>().unwrap());
    assert_eq!(rng_a.next_u64(), rng_b.next_u64(), "drop_prob=0 must consume zero RNG");

    let dropped =
        apply_current_action_dropout(&disc_in, &disc_cfg, 4, 3, 1.0, Device::Cpu, &mut Rng::seed(123))
            .unwrap();
    assert_eq!(dropped.to_vec::<u32>().unwrap(), vec![0, 1, 5, 3, 4, 5, 2, 1, 5, 1, 3, 5]);

    let cont_cfg = WorldActionConfig::Continuous { dim: 2 };
    let cont_in = Tensor::from_slice(
        &[0.25f32, -0.5, 0.75, 0.1, -0.8, 0.9, -0.2, 0.6, 0.3, -0.4, 0.5, -0.7],
        [2, 3, 2],
    )
    .unwrap();
    let cont_drop =
        apply_current_action_dropout(&cont_in, &cont_cfg, 2, 3, 1.0, Device::Cpu, &mut Rng::seed(456))
            .unwrap();
    assert_eq!(cont_drop.dims(), &[2, 3, 3]);
    let want =
        [0.25f32, -0.5, 1.0, 0.75, 0.1, 1.0, 0.0, 0.0, 0.0, -0.2, 0.6, 1.0, 0.3, -0.4, 1.0, 0.0, 0.0, 0.0];
    assert!(max_abs_diff(&to_cpu_f32(&cont_drop), &want) < 1e-6);
}

#[test]
fn unconditioned_cfg_bypass_matches_cfg_scale_one_bit_identically() {
    let cfg = tiny_disc_cfg([32, 32], 3, 2, 4)
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_object_prior(true);
    let model = new_perturbed_model(cfg, 5201);
    model.eval();

    let frames = test_images(32, 32, &[1, 2]);
    let scfg_1 = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.0);
    let scfg_2 = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(2.0).with_cfg_rescale(0.7);

    let mut e1 = OmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_1, 42).unwrap();
    let mut e2 = OmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_2, 42).unwrap();
    e1.reset_frames_with_actions(&frames, &[Action::Discrete(2)], Some(42)).unwrap();
    e2.reset_frames_with_actions(&frames, &[Action::Discrete(2)], Some(42)).unwrap();
    for (h, (s1, s2)) in
        e1.rollout_unconditioned(2).unwrap().iter().zip(&e2.rollout_unconditioned(2).unwrap()).enumerate()
    {
        assert_bits_eq(&s1.frame, &s2.frame, &format!("uncond frame step {h}"));
        assert_bits_eq(&s1.raw_latent, &s2.raw_latent, &format!("uncond raw_latent step {h}"));
        assert_bits_eq(
            &s1.future_pyramid.as_ref().unwrap().f3,
            &s2.future_pyramid.as_ref().unwrap().f3,
            &format!("uncond future f3 step {h}"),
        );
    }

    let mut b1 = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_1, 2, 42).unwrap();
    let mut b2 = BatchedOmniRolloutEngine::new(model, scfg_2, 2, 42).unwrap();
    b1.reset_broadcast(&frames, &[Action::Discrete(1)], Some(42)).unwrap();
    b2.reset_broadcast(&frames, &[Action::Discrete(1)], Some(42)).unwrap();
    let (bs1, bs2) = (b1.step_batch_unconditioned().unwrap(), b2.step_batch_unconditioned().unwrap());
    assert_bits_eq(bs1.frames.as_ref().unwrap(), bs2.frames.as_ref().unwrap(), "batched uncond frames");
    assert_bits_eq(&bs1.raw_latents, &bs2.raw_latents, "batched uncond raw_latents");
}

#[test]
fn folo_roundtrip_legacy_and_action_prior_models() {
    let mut rng = Rng::seed(5301);
    let legacy_cfg = tiny_disc_cfg([32, 32], 2, 2, 4);
    assert!(!legacy_cfg.action_prior_head);
    assert_json_omits_and_roundtrips(&legacy_cfg, &["action_prior_head"]);
    let legacy_model = FoloOmniModel::new(legacy_cfg, &mut rng).unwrap();
    assert!(legacy_model.action_prior.is_none());
    assert!(!legacy_model.named_tensors().iter().any(|t| t.name.starts_with("action_prior.")));
    let (legacy_loaded, legacy_loaded_meta) =
        roundtrip_omni_bytes(&legacy_model, OdeSolver::Euler, 4, Some(disc_space(4)));
    assert!(!legacy_loaded_meta.model.action_prior_head && legacy_loaded.action_prior.is_none());
    assert_named_tensors_close(&legacy_loaded.named_tensors(), &legacy_model.named_tensors(), 1e-7, "legacy");

    for (label, action, space) in [
        ("discrete", WorldActionConfig::Discrete { num_actions: 5 }, disc_space(5)),
        ("continuous", WorldActionConfig::Continuous { dim: 2 }, cont_space(2, -1.0, 1.0)),
    ] {
        let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, action)
            .with_memory_channels(8)
            .with_action_prior_head(true);
        let model = FoloOmniModel::new(cfg.clone(), &mut rng).unwrap();
        assert!(model.action_prior.is_some());
        assert!(model.named_tensors().iter().any(|t| t.name == "action_prior.fc1.weight"));
        let (loaded, loaded_meta) = roundtrip_omni_bytes(&model, OdeSolver::Euler, 4, Some(space));
        assert!(loaded_meta.model.action_prior_head && loaded.action_prior.is_some());
        assert_named_tensors_close(&loaded.named_tensors(), &model.named_tensors(), 1e-7, label);

        let _ng = no_grad();
        let ctx = make_synthetic_ctx(&cfg, 1, &mut rng);
        let mem = Tensor::randn([1, 8, 4, 4], 0.0, 0.3, &mut rng);
        match (
            model.predict_action_prior(&ctx, Some(&mem), None).unwrap(),
            loaded.predict_action_prior(&ctx, Some(&mem), None).unwrap(),
        ) {
            (ActionPriorOutput::Discrete { logits: a }, ActionPriorOutput::Discrete { logits: b }) => {
                assert_close(&a, &b, 1e-6, 1e-6, "loaded discrete action prior logits");
            }
            (
                ActionPriorOutput::Continuous { mean: ma, log_std: sa },
                ActionPriorOutput::Continuous { mean: mb, log_std: sb },
            ) => {
                assert_close(&ma, &mb, 1e-6, 1e-6, "loaded continuous action prior mean");
                assert_close(&sa, &sb, 1e-6, 1e-6, "loaded continuous action prior log_std");
            }
            _ => panic!("mismatched ActionPriorOutput variants"),
        }
    }
}

#[test]
fn temporal_detect_anticipate_autonomous_isolates_live_state() {
    let cfg = tiny_disc_cfg([32, 32], 3, 2, 4)
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_action_prior_head(true);
    let model = new_perturbed_model(cfg, 5401);
    model.eval();

    let mut engine = td_eng(model, &NmsConfig::default(), 0.5);
    let [f0, f1, f2] =
        [make_test_image(32, 32, 10), make_test_image(32, 32, 20), make_test_image(32, 32, 30)];
    let _ = engine.reset(&f0, 77).unwrap();
    let _ = engine.detect_next(&f1, Some(&Action::Discrete(1))).unwrap();

    let before = engine.rollout_state().clone();
    let before_mem = before.memory.clone().unwrap();

    for mode in [
        AutonomousForecastMode::Unconditioned,
        AutonomousForecastMode::ActionPriorGreedy,
        AutonomousForecastMode::ActionPriorSample { temperature: 0.8 },
        AutonomousForecastMode::Auto,
    ] {
        let steps = engine.anticipate_autonomous(3, mode).unwrap();
        assert_eq!((steps.len(), steps[0].horizon, steps[2].horizon), (3, 1, 3));
        assert!(steps.iter().all(|s| s.reward.is_some() && s.done_prob.is_some()));
        let after = engine.rollout_state();
        assert_eq!((after.step, after.philox_counter), (before.step, before.philox_counter));
        assert_bits_eq(&after.context, &before.context, "live context unchanged");
        assert_eq!(
            after.action_history.to_vec::<u32>().unwrap(),
            before.action_history.to_vec::<u32>().unwrap()
        );
        assert_bits_eq(after.memory.as_ref().unwrap(), &before_mem, "live memory unchanged");
    }

    assert_eq!(engine.anticipate_unconditioned(2).unwrap().len(), 2);
    assert_bits_eq(&engine.rollout_state().context, &before.context, "live context after uncond");
    assert_eq!(engine.detect_next(&f2, None).unwrap().frame_index, 2);

    let no_ap_model = new_model(tiny_disc_cfg([32, 32], 3, 2, 4), 5402);
    let mut no_ap_eng = td_eng(no_ap_model, &NmsConfig::default(), 0.5);
    let _ = no_ap_eng.reset(&f0, 1).unwrap();
    assert!(no_ap_eng.anticipate_autonomous(2, AutonomousForecastMode::ActionPriorGreedy).is_err());
    assert_eq!(no_ap_eng.anticipate_autonomous(2, AutonomousForecastMode::Auto).unwrap().len(), 2);
}

#[test]
fn tiny_arena_action_prior_and_suffix_dropout_convergence_and_autonomous_rollout() {
    let (dir, run_dir) = (TestDir::new("omni-causal-arena-conv"), TestDir::new("omni-causal-arena-run"));
    let ds = make_arena_world_ds(&dir, 4, 8, true, 5501);
    let mcfg = tiny_arena_model_cfg(2, 0)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true)
        .with_action_prior_head(true);

    let tcfg = OmniTrainConfig {
        lr0: 3e-3,
        weight_decay: 1e-2,
        self_forcing_prob: 0.5,
        self_forcing_action_drop_prob: 0.25,
        terminal_oversample: 4,
        objective: OmniObjectiveConfig {
            current_action_drop_prob: 0.25,
            action_prior_loss_weight: 1.0,
            det_loss_weight: 0.1,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            ..OmniObjectiveConfig::default()
        },
        ..joint_cfg(6, 4, 5503)
    };

    let mut trainer = new_world_tr(mcfg, 5502, ds, None, tcfg, Some(&run_dir)).unwrap();
    let ap_losses: Vec<f32> = (0..6u32)
        .map(|epoch| {
            let rep = trainer.train_epoch(epoch, None).unwrap().unwrap();
            assert!(rep.train_loss.is_finite() && rep.train_loss.action_prior > 0.0);
            rep.train_loss.action_prior
        })
        .collect();
    assert!(ap_losses.last().unwrap() < ap_losses.first().unwrap(), "ap_losses: {ap_losses:?}");

    let trained = trainer.model().clone_weights().unwrap();
    trained.eval();
    let frames = test_images(32, 32, &[3, 4]);

    let mut engine = rollout_reset(trained.clone_weights().unwrap(), &frames, 2, true, 77);
    let auto_steps = engine.rollout_autonomous(3, AutonomousForecastMode::Auto).unwrap();
    assert_eq!(auto_steps.len(), 3);
    for (step, act_opt) in &auto_steps {
        assert!(act_opt.is_some() && step.frame_image_checked().unwrap().is_some());
    }

    let mut batch_eng = batched_eng(trained, 2, 2, true, 77);
    batch_eng.reset_broadcast(&frames, &[], Some(77)).unwrap();
    let b_steps = batch_eng
        .rollout_batch_autonomous(2, AutonomousForecastMode::ActionPriorSample { temperature: 0.9 })
        .unwrap();
    assert_eq!(b_steps.len(), 2);
    for bs in &b_steps {
        let f = bs.frames.as_ref().unwrap();
        assert_eq!(f.dims(), &[2, 3, 32, 32]);
        assert_all_finite(f, "batched autonomous");
    }
}

#[test]
fn action_prior_trains_cleanly_when_object_prior_disabled() {
    let (dir, run_dir) =
        (TestDir::new("omni-causal-no-obj-prior-ds"), TestDir::new("omni-causal-no-obj-prior-run"));
    let ds = make_arena_world_ds(&dir, 3, 6, true, 5601);
    let mcfg = tiny_arena_model_cfg(2, 0)
        .with_object_prior(false)
        .with_predictive_fusion(false)
        .with_action_prior_head(true);
    let tcfg = OmniTrainConfig {
        lr0: 2e-3,
        weight_decay: 1e-2,
        self_forcing_prob: 0.2,
        terminal_oversample: 4,
        objective: OmniObjectiveConfig {
            action_prior_loss_weight: 1.0,
            det_loss_weight: 0.0,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            ..OmniObjectiveConfig::default()
        },
        ..joint_cfg(2, 2, 5603)
    };
    let mut trainer = new_world_tr(mcfg, 5602, ds, None, tcfg, Some(&run_dir)).unwrap();
    for epoch in 0..2u32 {
        let rep = trainer.train_epoch(epoch, None).unwrap().unwrap();
        assert!(rep.train_loss.is_finite() && rep.train_loss.action_prior > 0.0);
    }
}

#[test]
fn malformed_folo_rejects_missing_or_misshaped_action_prior_including_ema() {
    let misshape = |tensors: &[(String, Tensor)], names: &[&str]| {
        tensors
            .iter()
            .map(|(n, t)| {
                let nt = if names.contains(&n.as_str()) { Tensor::zeros([1, t.numel()]) } else { t.clone() };
                (n.clone(), nt)
            })
            .collect::<Vec<_>>()
    };

    let mut rng = Rng::seed(5701);
    for (label, action, space, out_name) in [
        (
            "discrete",
            WorldActionConfig::Discrete { num_actions: 5 },
            disc_space(5),
            "action_prior.logits_out.weight",
        ),
        (
            "continuous",
            WorldActionConfig::Continuous { dim: 2 },
            cont_space(2, -1.0, 1.0),
            "action_prior.mean_out.weight",
        ),
    ] {
        let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, action)
            .with_memory_channels(8)
            .with_action_prior_head(true);
        let model = FoloOmniModel::new(cfg.clone(), &mut rng).unwrap();
        let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 4, Some(space)).unwrap();
        let (base_meta, base_tensors) =
            unpack_safetensors(&write_omni_weights_to_bytes(&model, &meta, None).unwrap());

        let missing_fc1: Vec<_> =
            base_tensors.iter().filter(|(n, _)| n != "action_prior.fc1.weight").cloned().collect();
        let err = load_omni_weights_from_bytes(pack_safetensors(&base_meta, &missing_fc1))
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("action_prior.fc1.weight"), "{label} missing fc1 err: {err}");

        let err =
            load_omni_weights_from_bytes(pack_safetensors(&base_meta, &misshape(&base_tensors, &[out_name])))
                .err()
                .unwrap()
                .to_string();
        assert!(err.contains(out_name), "{label} misshaped {out_name} err: {err}");

        let dir = TestDir::new("causal-sentinel-ema");
        let ckpt_path = dir.path().join("ckpt.folo");
        let optim = folo_nn::optim::AdamW::new(vec![folo_nn::optim::ParamGroup::new(
            "all",
            model.named_parameters(),
        )])
        .unwrap();
        let sched = folo_nn::LrSchedule::new(folo_nn::DecayKind::Linear, 2, 1, 0.1, 0.0, 0.1, 0.8).unwrap();
        let ema = folo_nn::ModelEma::new(model.clone_weights().unwrap(), &model).unwrap();
        let (rng_state, train_cfg) = (folo_nn::io::RngState::default(), serde_json::json!({}));
        let parts = folo_omni::OmniCheckpointParts {
            model: &model,
            meta: &meta,
            ema: Some(&ema),
            optimizer: &optim,
            schedule: &sched,
            scaler: None,
            rng: &rng_state,
            epoch: 1,
            best: folo_nn::io::BestState::default(),
            best_from_val: false,
            train_config: &train_cfg,
            metrics: None,
        };
        folo_omni::save_omni_checkpoint(&ckpt_path, &parts).unwrap();
        let (ckpt_md, ckpt_tensors) = unpack_safetensors(&std::fs::read(&ckpt_path).unwrap());

        for targets in [
            &["ema.action_prior.fc1.weight"][..],
            &["action_prior.fc1.weight", "ema.action_prior.fc1.weight"][..],
        ] {
            let err =
                load_omni_weights_from_bytes(pack_safetensors(&ckpt_md, &misshape(&ckpt_tensors, targets)))
                    .err()
                    .unwrap()
                    .to_string();
            assert!(err.contains("action_prior.fc1.weight"), "{label} bad ema err: {err}");
        }
    }
}

#[test]
fn gpu_forward_plans_alternate_guided_unconditioned_and_autonomous_cleanly() {
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();

    let cfg = tiny_disc_cfg([32, 32], 3, 2, 4)
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_action_prior_head(true);
    let mut model = new_perturbed_model(cfg, 5801);
    model.to_device(dev).unwrap();
    model.eval();

    let frames = test_images(32, 32, &[5, 6]);
    let scfg_cfg = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(2.0).with_cfg_rescale(0.7);
    let scfg_no_cfg = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.0);

    let mut eng = OmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_cfg, 91).unwrap();
    eng.reset_frames_with_actions(&frames, &[Action::Discrete(1)], Some(91)).unwrap();
    let s1 = eng.step(&Action::Discrete(2)).unwrap();
    let s2 = eng.step_unconditioned().unwrap();
    let (s3, a3) = eng.step_autonomous(AutonomousForecastMode::Auto).unwrap();
    let s4 = eng.step_unconditioned().unwrap();
    let (s5, a5) = eng.step_autonomous(AutonomousForecastMode::ActionPriorGreedy).unwrap();
    assert!(a3.is_some() && a5.is_some());
    for (idx, st) in [&s1, &s2, &s3, &s4, &s5].iter().enumerate() {
        assert_all_finite(&st.frame, &format!("GPU single step {idx}"));
    }

    let mut u_cfg = OmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_cfg, 77).unwrap();
    let mut u_plain = OmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_no_cfg, 77).unwrap();
    u_cfg.reset_frames_with_actions(&frames, &[Action::Discrete(0)], Some(77)).unwrap();
    u_plain.reset_frames_with_actions(&frames, &[Action::Discrete(0)], Some(77)).unwrap();
    assert_close(
        &u_cfg.step_unconditioned().unwrap().frame,
        &u_plain.step_unconditioned().unwrap().frame,
        1e-4,
        1e-4,
        "GPU single uncond cfg=2 vs cfg=1",
    );

    let mut beng = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_cfg, 2, 91).unwrap();
    beng.reset_broadcast(&frames, &[Action::Discrete(1)], Some(91)).unwrap();
    for (idx, st) in [
        beng.step_batch(&disc_acts(&[0, 1])).unwrap(),
        beng.step_batch_unconditioned().unwrap(),
        beng.step_batch_autonomous(AutonomousForecastMode::Auto).unwrap(),
        beng.step_batch_unconditioned().unwrap(),
        beng.step_batch_autonomous(AutonomousForecastMode::ActionPriorGreedy).unwrap(),
    ]
    .iter()
    .enumerate()
    {
        assert_all_finite(st.frames.as_ref().unwrap(), &format!("GPU batched step {idx}"));
    }

    let mut bu_cfg = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_cfg, 2, 77).unwrap();
    let mut bu_plain = BatchedOmniRolloutEngine::new(model, scfg_no_cfg, 2, 77).unwrap();
    bu_cfg.reset_broadcast(&frames, &[Action::Discrete(1)], Some(77)).unwrap();
    bu_plain.reset_broadcast(&frames, &[Action::Discrete(1)], Some(77)).unwrap();
    assert_close(
        bu_cfg.step_batch_unconditioned().unwrap().frames.as_ref().unwrap(),
        bu_plain.step_batch_unconditioned().unwrap().frames.as_ref().unwrap(),
        1e-4,
        1e-4,
        "GPU batched uncond cfg=2 vs cfg=1",
    );
}
