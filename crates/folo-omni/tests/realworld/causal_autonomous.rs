//! Integration tests for causal prediction (`ActionPriorHead`), suffix-only current-action dropout,
//! unconditioned CFG null bypass, autonomous rollouts (`OmniRolloutEngine`,
//! `BatchedOmniRolloutEngine`, `TemporalDetectEngine`), `.folo` persistence, and deterministic
//! training convergence.

use crate::common;

use common::{
    assert_bits_eq, assert_close, assert_named_tensors_close, cont_space, disc_space, make_arena_world_ds,
    make_test_image, map_err, perturb_zero_inits, sample_euler, tiny_arena_model_cfg, to_cpu_f32,
};
use folo_api::OmniTrainMode;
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
    OmniScale, OmniTrainConfig, OmniTrainer, OmniWeightsMeta, TemporalDetectEngine,
    apply_current_action_dropout, load_omni_weights_from_bytes, write_omni_weights_to_bytes,
};

fn make_ctx(cfg: &OmniModelConfig, batch: usize, rng: &mut Rng) -> folo_omni::OmniPerceptionContext {
    let spec = cfg.scale.spec();
    folo_omni::OmniPerceptionContext {
        n3: Tensor::randn([batch, spec.neck[0], 4, 4], 0.0, 0.4, rng),
        n4: Tensor::randn([batch, spec.neck[1], 2, 2], 0.0, 0.4, rng),
        n5: Tensor::randn([batch, spec.neck[2], 1, 1], 0.0, 0.4, rng),
        s3: Tensor::rand_uniform([batch, cfg.num_classes, 4, 4], 0.1, 0.9, rng),
        s4: Tensor::rand_uniform([batch, cfg.num_classes, 2, 2], 0.1, 0.9, rng),
        s5: Tensor::rand_uniform([batch, cfg.num_classes, 1, 1], 0.1, 0.9, rng),
        delta_n3: Tensor::randn([batch, spec.neck[0], 4, 4], 0.0, 0.3, rng),
        scene_vec: Tensor::randn([batch, 2 * spec.encoder[5]], 0.0, 0.4, rng),
    }
}

#[test]
fn action_prior_head_finite_diff_grad_check_and_zero_leakage() {
    // 1. Discrete ActionPriorHead with spatial memory + past-only history (`context_len = 3`).
    let mut rng = Rng::seed(5101);
    let disc_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        3,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
    .with_memory_channels(8)
    .with_action_prior_head(true);
    let disc_head = ActionPriorHead::new(&disc_cfg, &mut rng).unwrap();
    let ctx_d = make_ctx(&disc_cfg, 2, &mut rng);
    let mem_d = Tensor::randn([2, 8, 4, 4], 0.0, 0.4, &mut rng);
    let act_win_a = Tensor::from_vec(vec![0u32, 2, 4, 1, 3, 0], [2, 3]).unwrap();
    let act_win_b = Tensor::from_vec(vec![0u32, 2, 1, 1, 3, 4], [2, 3]).unwrap(); // only slot L-1 differs
    let act_win_c = Tensor::from_vec(vec![3u32, 2, 4, 1, 3, 0], [2, 3]).unwrap(); // past slot 0 differs

    // Zero-leakage check: changing current action slot `L - 1` produces bit-identical logits,
    // while changing past slot `0` changes logits.
    {
        let _ng = no_grad();
        let ActionPriorOutput::Discrete { logits: la } =
            disc_head.forward(&ctx_d, Some(&mem_d), Some(&act_win_a)).unwrap()
        else {
            panic!("expected discrete output");
        };
        let ActionPriorOutput::Discrete { logits: lb } =
            disc_head.forward(&ctx_d, Some(&mem_d), Some(&act_win_b)).unwrap()
        else {
            panic!("expected discrete output");
        };
        let ActionPriorOutput::Discrete { logits: lc } =
            disc_head.forward(&ctx_d, Some(&mem_d), Some(&act_win_c)).unwrap()
        else {
            panic!("expected discrete output");
        };
        assert_bits_eq(&la, &lb, "discrete action_prior zero-leakage slot L-1");
        let diff_past: f32 =
            to_cpu_f32(&la).iter().zip(to_cpu_f32(&lc)).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
        assert!(diff_past > 1e-6, "changing past action slot 0 must change discrete prior logits");

        // Sampling & host decoding helpers.
        let greedy = ActionPriorOutput::Discrete { logits: la.clone() }
            .to_actions(ActionForecastSampling::Greedy, None)
            .unwrap();
        assert_eq!(greedy.len(), 2);
        let sampled = ActionPriorOutput::Discrete { logits: la }
            .to_actions(ActionForecastSampling::Sample { temperature: 0.7 }, Some(&mut Rng::seed(77)))
            .unwrap();
        assert_eq!(sampled.len(), 2);
    }

    // Finite-difference gradient check on Discrete ActionPriorHead parameters + inputs.
    let gc = GradCheck { eps: 5e-3, rtol: 3e-2, atol: 3e-3, max_checks: 8, seed: 5102 };
    let w_disc = Tensor::randn([2, 5], 0.0, 0.5, &mut rng);
    let mut disc_inputs = vec![
        ctx_d.n3.clone().requires_grad_(),
        ctx_d.delta_n3.clone().requires_grad_(),
        mem_d.clone().requires_grad_(),
    ];
    for (_, p) in disc_head.named_parameters() {
        disc_inputs.push(p);
    }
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
    let ctx_c = make_ctx(&cont_cfg, 2, &mut rng);
    let mem_c = Tensor::randn([2, 4, 4, 4], 0.0, 0.4, &mut rng);
    let cont_a = Tensor::from_slice(
        &[
            0.2f32, -0.4, 1.0, -0.1, 0.5, 1.0, 0.9, -0.9, 1.0, // row 0
            -0.3, 0.1, 1.0, 0.4, -0.2, 1.0, -0.8, 0.8, 1.0, // row 1
        ],
        [2, 3, 3],
    )
    .unwrap();
    let cont_b = Tensor::from_slice(
        &[
            0.2f32, -0.4, 1.0, -0.1, 0.5, 1.0, -0.5, 0.3, 1.0, // row 0: only slot L-1 changed
            -0.3, 0.1, 1.0, 0.4, -0.2, 1.0, 0.7, -0.6, 1.0, // row 1: only slot L-1 changed
        ],
        [2, 3, 3],
    )
    .unwrap();
    {
        let _ng = no_grad();
        let ActionPriorOutput::Continuous { mean: ma, log_std: sa } =
            cont_head.forward(&ctx_c, Some(&mem_c), Some(&cont_a)).unwrap()
        else {
            panic!("expected continuous output");
        };
        let ActionPriorOutput::Continuous { mean: mb, log_std: sb } =
            cont_head.forward(&ctx_c, Some(&mem_c), Some(&cont_b)).unwrap()
        else {
            panic!("expected continuous output");
        };
        assert_bits_eq(&ma, &mb, "continuous action_prior mean zero-leakage");
        assert_bits_eq(&sa, &sb, "continuous action_prior log_std zero-leakage");
    }

    let w_m = Tensor::randn([2, 2], 0.0, 0.5, &mut rng);
    let w_s = Tensor::randn([2, 2], 0.0, 0.5, &mut rng);
    let mut cont_inputs = vec![
        ctx_c.n3.clone().requires_grad_(),
        mem_c.clone().requires_grad_(),
        cont_a.narrow(1, 0, 2).unwrap().contiguous().unwrap().requires_grad_(),
    ];
    for (_, p) in cont_head.named_parameters() {
        cont_inputs.push(p);
    }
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
    // 1. Discrete `[B=4, L=3]` with `num_actions = 5` (null token = 5).
    let disc_cfg = WorldActionConfig::Discrete { num_actions: 5 };
    let disc_in = Tensor::from_vec(vec![0u32, 1, 2, 3, 4, 0, 2, 1, 4, 1, 3, 2], [4, 3]).unwrap();

    // `drop_prob = 0.0` consumes zero RNG and returns bit-identical tensor.
    let mut rng_a = Rng::seed(99);
    let mut rng_b = Rng::seed(99);
    let kept = apply_current_action_dropout(&disc_in, &disc_cfg, 4, 3, 0.0, Device::Cpu, &mut rng_a).unwrap();
    assert_eq!(kept.to_vec::<u32>().unwrap(), disc_in.to_vec::<u32>().unwrap());
    assert_eq!(rng_a.next_u64(), rng_b.next_u64(), "drop_prob=0 must consume zero RNG");

    // `drop_prob = 1.0` keeps slots 0..L-1 intact and replaces ONLY slot L-1 with null token 5.
    let dropped =
        apply_current_action_dropout(&disc_in, &disc_cfg, 4, 3, 1.0, Device::Cpu, &mut Rng::seed(123))
            .unwrap();
    assert_eq!(dropped.to_vec::<u32>().unwrap(), vec![0, 1, 5, 3, 4, 5, 2, 1, 5, 1, 3, 5]);

    // 2. Continuous `[B=2, L=3, dim=2]` (no explicit flag -> appends flag 1.0 on 0..L-1 and 0.0 on dropped L-1).
    let cont_cfg = WorldActionConfig::Continuous { dim: 2 };
    let cont_in = Tensor::from_slice(
        &[
            0.25f32, -0.5, 0.75, 0.1, -0.8, 0.9, // row 0
            -0.2, 0.6, 0.3, -0.4, 0.5, -0.7, // row 1
        ],
        [2, 3, 2],
    )
    .unwrap();
    let cont_drop =
        apply_current_action_dropout(&cont_in, &cont_cfg, 2, 3, 1.0, Device::Cpu, &mut Rng::seed(456))
            .unwrap();
    assert_eq!(cont_drop.dims(), &[2, 3, 3]);
    let got = to_cpu_f32(&cont_drop);
    let want = [
        0.25f32, -0.5, 1.0, 0.75, 0.1, 1.0, 0.0, 0.0, 0.0, // row 0: slots 0..2 valid, slot 2 null
        -0.2, 0.6, 1.0, 0.3, -0.4, 1.0, 0.0, 0.0, 0.0, // row 1: slots 0..2 valid, slot 2 null
    ];
    for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
        assert!((a - b).abs() < 1e-6, "cont suffix dropout[{i}]: got {a}, want {b}");
    }
}

#[test]
fn unconditioned_cfg_bypass_matches_cfg_scale_one_bit_identically() {
    let mut rng = Rng::seed(5201);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_object_prior(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    model.eval();

    let frames = [make_test_image(32, 32, 1), make_test_image(32, 32, 2)];
    let scfg_1 = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.0);
    let scfg_2 = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(2.0).with_cfg_rescale(0.7);

    // 1. Single-stream OmniRolloutEngine: `step_unconditioned` with cfg_scale=2.0 == cfg_scale=1.0 bit-for-bit.
    let mut e1 = OmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_1, 42).unwrap();
    let mut e2 = OmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_2, 42).unwrap();
    e1.reset_frames_with_actions(&frames, &[Action::Discrete(2)], Some(42)).unwrap();
    e2.reset_frames_with_actions(&frames, &[Action::Discrete(2)], Some(42)).unwrap();
    let steps1 = e1.rollout_unconditioned(2).unwrap();
    let steps2 = e2.rollout_unconditioned(2).unwrap();
    for (h, (s1, s2)) in steps1.iter().zip(&steps2).enumerate() {
        assert_bits_eq(&s1.frame, &s2.frame, &format!("uncond frame step {h}"));
        assert_bits_eq(&s1.raw_latent, &s2.raw_latent, &format!("uncond raw_latent step {h}"));
        assert_bits_eq(
            &s1.future_pyramid.as_ref().unwrap().f3,
            &s2.future_pyramid.as_ref().unwrap().f3,
            &format!("uncond future f3 step {h}"),
        );
    }

    // 2. BatchedOmniRolloutEngine: `step_batch_unconditioned` with cfg_scale=2.0 == cfg_scale=1.0 bit-for-bit.
    let mut b1 = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_1, 2, 42).unwrap();
    let mut b2 = BatchedOmniRolloutEngine::new(model, scfg_2, 2, 42).unwrap();
    b1.reset_broadcast(&frames, &[Action::Discrete(1)], Some(42)).unwrap();
    b2.reset_broadcast(&frames, &[Action::Discrete(1)], Some(42)).unwrap();
    let bs1 = b1.step_batch_unconditioned().unwrap();
    let bs2 = b2.step_batch_unconditioned().unwrap();
    assert_bits_eq(bs1.frames.as_ref().unwrap(), bs2.frames.as_ref().unwrap(), "batched uncond frames");
    assert_bits_eq(&bs1.raw_latents, &bs2.raw_latents, "batched uncond raw_latents");
}

#[test]
fn folo_roundtrip_legacy_and_action_prior_models() {
    // 1. Legacy parity (`action_prior_head = false`): omitted from JSON, no `action_prior.*` tensors.
    let mut rng = Rng::seed(5301);
    let legacy_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        2,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    assert!(!legacy_cfg.action_prior_head);
    let legacy_json = serde_json::to_string(&legacy_cfg).unwrap();
    assert!(
        !legacy_json.contains("action_prior_head"),
        "default action_prior_head=false must be omitted from JSON for spec-1 legacy parity: {legacy_json}"
    );
    let legacy_model = FoloOmniModel::new(legacy_cfg.clone(), &mut rng).unwrap();
    assert!(legacy_model.action_prior.is_none());
    assert!(
        !legacy_model.named_tensors().iter().any(|t| t.name.starts_with("action_prior.")),
        "legacy model must not register any action_prior.* tensors"
    );
    let legacy_meta = OmniWeightsMeta::new(legacy_cfg, OdeSolver::Euler, 4, Some(disc_space(4))).unwrap();
    let legacy_bytes = write_omni_weights_to_bytes(&legacy_model, &legacy_meta, None).unwrap();
    let (legacy_loaded, legacy_loaded_meta) = load_omni_weights_from_bytes(legacy_bytes).unwrap();
    assert!(!legacy_loaded_meta.model.action_prior_head);
    assert!(legacy_loaded.action_prior.is_none());
    assert_named_tensors_close(
        &legacy_loaded.named_tensors(),
        &legacy_model.named_tensors(),
        1e-7,
        "legacy roundtrip",
    );

    // 2. Discrete + Continuous `action_prior_head = true` round-trip.
    for (label, action, space) in [
        ("discrete", WorldActionConfig::Discrete { num_actions: 5 }, disc_space(5)),
        ("continuous", WorldActionConfig::Continuous { dim: 2 }, cont_space(2, -1.0, 1.0)),
    ] {
        let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, action)
            .with_memory_channels(8)
            .with_action_prior_head(true);
        let model = FoloOmniModel::new(cfg.clone(), &mut rng).unwrap();
        assert!(model.action_prior.is_some());
        assert!(
            model.named_tensors().iter().any(|t| t.name == "action_prior.fc1.weight"),
            "{label}: action_prior.fc1.weight missing"
        );
        let meta = OmniWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 4, Some(space)).unwrap();
        let bytes = write_omni_weights_to_bytes(&model, &meta, None).unwrap();
        let (loaded, loaded_meta) = load_omni_weights_from_bytes(bytes).unwrap();
        assert!(loaded_meta.model.action_prior_head);
        assert!(loaded.action_prior.is_some());
        assert_named_tensors_close(
            &loaded.named_tensors(),
            &model.named_tensors(),
            1e-7,
            &format!("{label} action_prior roundtrip"),
        );

        let _ng = no_grad();
        let ctx = make_ctx(&cfg, 1, &mut rng);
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
    let mut rng = Rng::seed(5401);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_action_prior_head(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    model.eval();

    let mut engine = TemporalDetectEngine::new(model, NmsConfig::default(), 0.5).unwrap();
    let f0 = make_test_image(32, 32, 10);
    let f1 = make_test_image(32, 32, 20);
    let f2 = make_test_image(32, 32, 30);
    let _ = engine.reset(&f0, 77).unwrap();
    let _ = engine.detect_next(&f1, Some(&Action::Discrete(1))).unwrap();

    // Snapshot live state BEFORE autonomous anticipation calls.
    let before = engine.rollout_state().clone();
    let before_ctx = before.context.clone();
    let before_ah = before.action_history.clone();
    let before_mem = before.memory.clone().unwrap();

    for mode in [
        AutonomousForecastMode::Unconditioned,
        AutonomousForecastMode::ActionPriorGreedy,
        AutonomousForecastMode::ActionPriorSample { temperature: 0.8 },
        AutonomousForecastMode::Auto,
    ] {
        let steps = engine.anticipate_autonomous(3, mode).unwrap();
        assert_eq!(steps.len(), 3);
        assert_eq!(steps[0].horizon, 1);
        assert_eq!(steps[2].horizon, 3);
        assert!(steps.iter().all(|s| s.reward.is_some() && s.done_prob.is_some()));

        let after = engine.rollout_state();
        assert_eq!(after.step, before.step);
        assert_eq!(after.philox_counter, before.philox_counter);
        assert_bits_eq(&after.context, &before_ctx, "live context unchanged after anticipate_autonomous");
        assert_eq!(
            after.action_history.to_vec::<u32>().unwrap(),
            before_ah.to_vec::<u32>().unwrap(),
            "live action_history unchanged after anticipate_autonomous"
        );
        assert_bits_eq(
            after.memory.as_ref().unwrap(),
            &before_mem,
            "live memory unchanged after anticipate_autonomous",
        );
    }

    // `anticipate_unconditioned` matches `anticipate_autonomous(Unconditioned)` and leaves live state clean.
    let u_steps = engine.anticipate_unconditioned(2).unwrap();
    assert_eq!(u_steps.len(), 2);
    assert_bits_eq(
        &engine.rollout_state().context,
        &before_ctx,
        "live context after anticipate_unconditioned",
    );

    // Live streaming detection continues cleanly after anticipation.
    let out2 = engine.detect_next(&f2, None).unwrap();
    assert_eq!(out2.frame_index, 2);

    // Explicit `ActionPriorGreedy` on a model without `action_prior_head` returns an error cleanly.
    let no_ap_cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    );
    let no_ap_model = FoloOmniModel::new(no_ap_cfg, &mut rng).unwrap();
    let mut no_ap_eng = TemporalDetectEngine::new(no_ap_model, NmsConfig::default(), 0.5).unwrap();
    let _ = no_ap_eng.reset(&f0, 1).unwrap();
    assert!(no_ap_eng.anticipate_autonomous(2, AutonomousForecastMode::ActionPriorGreedy).is_err());
    assert_eq!(no_ap_eng.anticipate_autonomous(2, AutonomousForecastMode::Auto).unwrap().len(), 2);
}

#[test]
fn tiny_arena_action_prior_and_suffix_dropout_convergence_and_autonomous_rollout() {
    let dir = TestDir::new("omni-causal-arena-conv");
    let run_dir = TestDir::new("omni-causal-arena-run");
    let ds = make_arena_world_ds(&dir, 4, 8, true, 5501);

    let mcfg = tiny_arena_model_cfg(2, 0)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true)
        .with_action_prior_head(true);
    let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(5502)).unwrap();

    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 6,
        batch_size: 4,
        lr0: 3e-3,
        warmup_epochs: 0.0,
        use_ema: false,
        self_forcing_prob: 0.5,
        self_forcing_action_drop_prob: 0.25,
        val_every: 0,
        seed: 5503,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            current_action_drop_prob: 0.25,
            action_prior_loss_weight: 1.0,
            det_loss_weight: 0.1,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };

    let mut trainer =
        OmniTrainer::new_world(model, ds, None, tcfg, Some(run_dir.path().to_path_buf())).unwrap();
    let mut ap_losses = Vec::new();
    for epoch in 0..6u32 {
        let rep = trainer.train_epoch(epoch, None).unwrap().unwrap();
        assert!(rep.train_loss.is_finite(), "non-finite epoch loss: {:?}", rep.train_loss);
        assert!(rep.train_loss.action_prior > 0.0, "action_prior loss should be active");
        ap_losses.push(rep.train_loss.action_prior);
    }
    assert!(
        ap_losses.last().unwrap() < ap_losses.first().unwrap(),
        "expected action_prior loss to decrease over training: {ap_losses:?}"
    );

    // Run multi-step autonomous rollouts on the trained model (single-stream & batched).
    let trained = trainer.model().clone_weights().unwrap();
    trained.eval();
    let scfg = sample_euler(2, true);
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 4)];

    let mut engine = OmniRolloutEngine::new(trained.clone_weights().unwrap(), scfg, 77).unwrap();
    engine.reset_frames(&frames, Some(77)).unwrap();
    let auto_steps = engine.rollout_autonomous(3, AutonomousForecastMode::Auto).unwrap();
    assert_eq!(auto_steps.len(), 3);
    for (step, act_opt) in &auto_steps {
        assert!(act_opt.is_some(), "Auto mode with ActionPriorHead must emit predicted Action");
        assert!(step.frame_image_checked().unwrap().is_some(), "autonomous frame must be finite");
    }

    let mut batch_eng = BatchedOmniRolloutEngine::new(trained, scfg, 2, 77).unwrap();
    batch_eng.reset_broadcast(&frames, &[], Some(77)).unwrap();
    let b_steps = batch_eng
        .rollout_batch_autonomous(2, AutonomousForecastMode::ActionPriorSample { temperature: 0.9 })
        .unwrap();
    assert_eq!(b_steps.len(), 2);
    for bs in &b_steps {
        let f = bs.frames.as_ref().unwrap();
        assert_eq!(f.dims(), &[2, 3, 32, 32]);
        assert!(to_cpu_f32(f).iter().all(|v| v.is_finite()));
    }
}

#[test]
fn action_prior_trains_cleanly_when_object_prior_disabled() {
    let dir = TestDir::new("omni-causal-no-obj-prior-ds");
    let run_dir = TestDir::new("omni-causal-no-obj-prior-run");
    let ds = make_arena_world_ds(&dir, 3, 6, true, 5601);

    let mcfg = tiny_arena_model_cfg(2, 0)
        .with_object_prior(false)
        .with_predictive_fusion(false)
        .with_action_prior_head(true);
    let model = FoloOmniModel::new(mcfg, &mut Rng::seed(5602)).unwrap();

    let tcfg = OmniTrainConfig {
        mode: OmniTrainMode::Joint,
        epochs: 2,
        batch_size: 2,
        lr0: 2e-3,
        warmup_epochs: 0.0,
        use_ema: false,
        val_every: 0,
        seed: 5603,
        device: Device::Cpu,
        objective: OmniObjectiveConfig {
            action_prior_loss_weight: 1.0,
            det_loss_weight: 0.0,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            ..OmniObjectiveConfig::default()
        },
        ..OmniTrainConfig::default()
    };

    let mut trainer =
        OmniTrainer::new_world(model, ds, None, tcfg, Some(run_dir.path().to_path_buf())).unwrap();
    for epoch in 0..2u32 {
        let rep = trainer.train_epoch(epoch, None).unwrap().unwrap();
        assert!(rep.train_loss.is_finite(), "epoch {epoch} non-finite loss: {:?}", rep.train_loss);
        assert!(
            rep.train_loss.action_prior > 0.0,
            "action_prior loss must be active with object_prior=false"
        );
    }
}

#[test]
fn malformed_folo_rejects_missing_or_misshaped_action_prior_including_ema() {
    use folo_nn::io::safetensors;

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
        let valid_bytes = write_omni_weights_to_bytes(&model, &meta, None).unwrap();
        let parsed = safetensors::Container::parse(&valid_bytes).unwrap();
        let base_meta = parsed.metadata.clone().unwrap();
        let base_tensors: Vec<(String, Tensor)> = parsed
            .tensors
            .iter()
            .map(|ti| (ti.name.clone(), safetensors::decode(ti, parsed.data(&valid_bytes, ti)).unwrap()))
            .collect();

        let pack = |md: &std::collections::BTreeMap<String, String>, ts: &[(String, Tensor)]| {
            let mut buf = Vec::new();
            safetensors::write(&mut buf, Some(md), ts).unwrap();
            buf
        };

        // 1. Missing `action_prior.fc1.weight` must fail sentinel check.
        let missing_fc1: Vec<(String, Tensor)> =
            base_tensors.iter().filter(|(n, _)| n != "action_prior.fc1.weight").cloned().collect();
        let err = load_omni_weights_from_bytes(pack(&base_meta, &missing_fc1))
            .err()
            .expect("missing action_prior.fc1.weight must fail")
            .to_string();
        assert!(err.contains("action_prior.fc1.weight"), "{label} missing fc1 err: {err}");

        // 2. Misshaped output head weight (`logits_out.weight` or `mean_out.weight`) must fail sentinel check.
        let misshaped_out: Vec<(String, Tensor)> = base_tensors
            .iter()
            .map(|(n, t)| {
                if n == out_name {
                    (n.clone(), Tensor::zeros([1, t.numel()]))
                } else {
                    (n.clone(), t.clone())
                }
            })
            .collect();
        let err = load_omni_weights_from_bytes(pack(&base_meta, &misshaped_out))
            .err()
            .expect("misshaped action_prior.out.weight must fail")
            .to_string();
        assert!(err.contains(out_name), "{label} misshaped {out_name} err: {err}");

        // 3. Misshaped `ema.action_prior.fc1.weight` inside a valid checkpoint must be rejected
        //    even when live weights pass checkpoint validation (and when EMA alone is misshaped).
        let dir = TestDir::new("causal-sentinel-ema");
        let ckpt_path = dir.path().join("ckpt.folo");
        let optim = folo_nn::optim::AdamW::new(vec![folo_nn::optim::ParamGroup::new(
            "all",
            model.named_parameters(),
        )])
        .unwrap();
        let sched = folo_nn::LrSchedule::new(folo_nn::DecayKind::Linear, 2, 1, 0.1, 0.0, 0.1, 0.8).unwrap();
        let ema = folo_nn::ModelEma::new(model.clone_weights().unwrap(), &model).unwrap();
        let rng_state = folo_nn::io::RngState::default();
        let train_cfg = serde_json::json!({});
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
        let ckpt_raw = std::fs::read(&ckpt_path).unwrap();
        let ckpt_c = safetensors::Container::parse(&ckpt_raw).unwrap();
        let ckpt_md = ckpt_c.metadata.clone().unwrap();
        let ckpt_tensors: Vec<(String, Tensor)> = ckpt_c
            .tensors
            .iter()
            .map(|ti| (ti.name.clone(), safetensors::decode(ti, ckpt_c.data(&ckpt_raw, ti)).unwrap()))
            .collect();

        // 3a. Mismatched `ema.action_prior.fc1.weight` vs live weight fails checkpoint validation.
        let bad_ema_only: Vec<(String, Tensor)> = ckpt_tensors
            .iter()
            .map(|(n, t)| {
                if n == "ema.action_prior.fc1.weight" {
                    (n.clone(), Tensor::zeros([1, t.numel()]))
                } else {
                    (n.clone(), t.clone())
                }
            })
            .collect();
        let err = load_omni_weights_from_bytes(pack(&ckpt_md, &bad_ema_only))
            .err()
            .expect("misshaped ema.action_prior.fc1.weight must fail")
            .to_string();
        assert!(err.contains("action_prior.fc1.weight"), "{label} bad ema-only fc1 err: {err}");

        // 3b. Both live and EMA `action_prior.fc1.weight` misshaped identically: passes
        //     checkpoint::validate shape parity, then rejected by omni sentinel check on EMA.
        let bad_both: Vec<(String, Tensor)> = ckpt_tensors
            .iter()
            .map(|(n, t)| {
                if n == "action_prior.fc1.weight" || n == "ema.action_prior.fc1.weight" {
                    (n.clone(), Tensor::zeros([1, t.numel()]))
                } else {
                    (n.clone(), t.clone())
                }
            })
            .collect();
        let err = load_omni_weights_from_bytes(pack(&ckpt_md, &bad_both))
            .err()
            .expect("misshaped live+ema action_prior.fc1.weight must fail")
            .to_string();
        assert!(err.contains("action_prior.fc1.weight"), "{label} bad live+ema fc1 err: {err}");
    }
}

#[test]
fn gpu_forward_plans_alternate_guided_unconditioned_and_autonomous_cleanly() {
    let Some(dev) = common::gpu() else {
        return;
    };
    let _lock = common::gpu_plan_lock();

    let mut rng = Rng::seed(5801);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(8)
    .with_reward_done(true)
    .with_object_prior(true)
    .with_action_prior_head(true);
    let mut model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    model.to_device(dev).unwrap();
    model.eval();

    let frames = [make_test_image(32, 32, 5), make_test_image(32, 32, 6)];
    let scfg_cfg = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(2.0).with_cfg_rescale(0.7);
    let scfg_no_cfg = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.0);

    // Single-stream `OmniRolloutEngine`: alternate guided, unconditioned, autonomous across replays.
    let mut eng = OmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_cfg, 91).unwrap();
    eng.reset_frames_with_actions(&frames, &[Action::Discrete(1)], Some(91)).unwrap();
    let s1 = eng.step(&Action::Discrete(2)).unwrap();
    let s2 = eng.step_unconditioned().unwrap();
    let (s3, a3) = eng.step_autonomous(AutonomousForecastMode::Auto).unwrap();
    let s4 = eng.step_unconditioned().unwrap();
    let (s5, a5) = eng.step_autonomous(AutonomousForecastMode::ActionPriorGreedy).unwrap();
    assert!(a3.is_some() && a5.is_some());
    for (idx, st) in [&s1, &s2, &s3, &s4, &s5].iter().enumerate() {
        assert!(to_cpu_f32(&st.frame).iter().all(|v| v.is_finite()), "GPU single step {idx} non-finite");
    }

    // Verify GPU `step_unconditioned` with `cfg_scale = 2.0` matches `cfg_scale = 1.0`.
    let mut u_cfg = OmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_cfg, 77).unwrap();
    let mut u_plain = OmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_no_cfg, 77).unwrap();
    u_cfg.reset_frames_with_actions(&frames, &[Action::Discrete(0)], Some(77)).unwrap();
    u_plain.reset_frames_with_actions(&frames, &[Action::Discrete(0)], Some(77)).unwrap();
    let ug1 = u_cfg.step_unconditioned().unwrap();
    let up1 = u_plain.step_unconditioned().unwrap();
    assert_close(&ug1.frame, &up1.frame, 1e-4, 1e-4, "GPU single uncond cfg=2 vs cfg=1");

    // Batched `BatchedOmniRolloutEngine`: alternate guided, unconditioned, autonomous.
    let mut beng = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_cfg, 2, 91).unwrap();
    beng.reset_broadcast(&frames, &[Action::Discrete(1)], Some(91)).unwrap();
    let b1 = beng.step_batch(&[Action::Discrete(0), Action::Discrete(1)]).unwrap();
    let b2 = beng.step_batch_unconditioned().unwrap();
    let b3 = beng.step_batch_autonomous(AutonomousForecastMode::Auto).unwrap();
    let b4 = beng.step_batch_unconditioned().unwrap();
    let b5 = beng.step_batch_autonomous(AutonomousForecastMode::ActionPriorGreedy).unwrap();
    for (idx, st) in [&b1, &b2, &b3, &b4, &b5].iter().enumerate() {
        assert!(
            to_cpu_f32(st.frames.as_ref().unwrap()).iter().all(|v| v.is_finite()),
            "GPU batched step {idx} non-finite"
        );
    }

    // Verify GPU batched `step_batch_unconditioned` with `cfg_scale = 2.0` matches `cfg_scale = 1.0`.
    let mut bu_cfg = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), scfg_cfg, 2, 77).unwrap();
    let mut bu_plain = BatchedOmniRolloutEngine::new(model, scfg_no_cfg, 2, 77).unwrap();
    bu_cfg.reset_broadcast(&frames, &[Action::Discrete(1)], Some(77)).unwrap();
    bu_plain.reset_broadcast(&frames, &[Action::Discrete(1)], Some(77)).unwrap();
    let bug = bu_cfg.step_batch_unconditioned().unwrap();
    let bup = bu_plain.step_batch_unconditioned().unwrap();
    assert_close(
        bug.frames.as_ref().unwrap(),
        bup.frames.as_ref().unwrap(),
        1e-4,
        1e-4,
        "GPU batched uncond cfg=2 vs cfg=1",
    );
}
