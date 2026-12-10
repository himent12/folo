//! Regression tests for PR #1010 dual-review findings:
//! - Blocking 1: exact `state.prev_n3` separation from approximate `prev_future_f3` across
//!   `FullEncode <-> FuturePyramidReuse` transitions and `fast_future_prior=true, fast_future_rl_features=false`.
//! - Blocking 2: strict `FuturePyramidTag` & `PrevFutureF3Tag` authentication across replaced
//!   `snap.last_future`, in-place `f3`/`f4`/`f5` mutations, aliased `prev_future_f3` mutation, and
//!   in-place `future_adapter`/`dynamics` weight mutation when `context_len == 1`.
//! - Should-Fix 3: `context_len >= 2, object_prior = false, fast_future_rl_features = true` never
//!   zeros `delta_n3` (exact parity with `fast_future_rl_features = false`).
//! - Should-Fix 4: `FuturePyramidReuse` triggers after identical-index `select_branches(&[best; B])`
//!   (`beam_width == 1`) and `select_branches(&[0])` (`batch_size == 1`) at `h >= 1`, including GPU replays.
//! - Should-Fix 5: unconditional `engine.set_prior_mode(...)` sync in `from_engine` & `set_config`.
//! - Nit 7: GPU `ForwardPlans::run_many` replay + eager parity verification for BOTH
//!   `BatchedOmniRolloutEngine` and `OmniRolloutEngine` with `spatial_memory = true` and `cfg_scale = 1.5`.

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_vision::nms::NmsConfig;
use folo_world::{
    BatchedNoiseMode, OdeSolver, PlannerConfig, PlannerKind, SampleConfig, SymlogTwoHot, WorldActionConfig,
};

use folo_omni::engine::BatchedPriorMode;
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, FuturePyramid, OmniActorCritic, OmniActorCriticConfig,
    OmniModelConfig, OmniPlanner, OmniPlannerConfig, OmniRolloutEngine, OmniScale,
    extract_rl_features_from_batched_state, extract_rl_features_from_future,
};

use crate::{assert_close, gpu, gpu_plan_lock, make_test_image, make_tiny_model, perturb_zero_inits};

fn gpu_supports_f16(dev: Device) -> bool {
    folo_gpu::context_for(dev).is_some_and(|ctx| ctx.caps().shader_f16)
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.dims(), b.dims());
    let va = a.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    let vb = b.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    va.iter().zip(&vb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn make_model_with_prior(
    context_len: usize,
    memory_channels: usize,
    object_prior: bool,
    seed: u64,
) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        context_len,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["actor".into(), "target".into(), "hazard".into()])
    .with_memory_channels(memory_channels)
    .with_reward_done(true)
    .with_object_prior(object_prior)
    .with_predictive_fusion(true);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&model, &mut rng);
    model.eval();
    model
}

fn make_perturbed_actor_critic(model: &FoloOmniModel, seed: u64) -> OmniActorCritic {
    let ac_cfg = OmniActorCriticConfig::for_model(model.config())
        .with_hidden_dim(24)
        .with_num_layers(1)
        .with_num_critics(2)
        .with_twohot(SymlogTwoHot::new(21, 10.0).unwrap());
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(seed)).unwrap();
    {
        let _ng = no_grad();
        for nt in ac.critics.named_tensors() {
            if nt.name.ends_with(".out.bias") {
                let mut b = vec![0.0f32; nt.tensor.numel()];
                *b.last_mut().unwrap() = 2.0;
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            }
        }
    }
    ac.eval();
    ac
}

#[test]
fn blocking1_future_reuse_never_corrupts_exact_prev_n3_on_switch_or_rl_features() {
    const B: usize = 4;
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2101);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let frames = [make_test_image(32, 32, 5), make_test_image(32, 32, 17)];
    let acts = [
        [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)],
        [Action::Discrete(3), Action::Discrete(2), Action::Discrete(1), Action::Discrete(0)],
        [Action::Discrete(1), Action::Discrete(3), Action::Discrete(0), Action::Discrete(2)],
    ];

    // (a) h=0 (FullEncode) -> h=1 (FuturePyramidReuse) -> set_prior_mode(FullEncode) -> h=2
    //     MUST match a clean FullEncode reference (exact `n3_encoder - n3_encoder`, NOT `n3_encoder - f3_future`)!
    let mut eng_switch = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 41)
        .unwrap()
        .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    eng_switch.reset_broadcast(&frames, &[], Some(41)).unwrap();
    let _ = eng_switch.step_batch_latents(&acts[0]).unwrap();
    let _ = eng_switch.step_batch_latents(&acts[1]).unwrap();
    let snap_h1 = eng_switch.fork_state();

    // Clean FullEncode reference: separate engine_id forces recomputation of exact prev_n3 from `snap_h1.context`.
    let mut eng_clean_full =
        BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 41).unwrap();
    eng_clean_full.restore_state(&snap_h1).unwrap();

    // Control engine continuing in FuturePyramidReuse from the exact same `h=1` state.
    let mut eng_stay_fp = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 41)
        .unwrap()
        .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    eng_stay_fp.reset_broadcast(&frames, &[], Some(41)).unwrap();
    let _ = eng_stay_fp.step_batch_latents(&acts[0]).unwrap();
    let _ = eng_stay_fp.step_batch_latents(&acts[1]).unwrap();
    let snap_stay = eng_stay_fp.fork_state();
    // Restoring a FuturePyramidReuse snapshot onto the SAME engine must preserve bit-exact continuation.
    let mut eng_stay_restored =
        BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 41)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    eng_stay_restored.reset_broadcast(&frames, &[], Some(41)).unwrap();
    let _ = eng_stay_restored.step_batch_latents(&acts[0]).unwrap();
    let _ = eng_stay_restored.step_batch_latents(&acts[1]).unwrap();
    let own_snap = eng_stay_restored.fork_state();
    eng_stay_restored.restore_state(&own_snap).unwrap();

    // (b) Before stepping h=2, verify `extract_rl_features_from_batched_state` on `eng_switch`
    //     (fast_future_prior = true, fast_future_rl_features = false path) matches clean FullEncode
    //     EXACTLY (does NOT consume approximate `f3` from `state.prev_n3`!).
    {
        let _ng = no_grad();
        let rl_after_fp =
            extract_rl_features_from_batched_state(eng_switch.omni_model(), eng_switch.state(), None)
                .unwrap();
        let rl_clean =
            extract_rl_features_from_batched_state(eng_clean_full.omni_model(), eng_clean_full.state(), None)
                .unwrap();
        assert_close(
            rl_after_fp.as_tensor(),
            rl_clean.as_tensor(),
            1e-5,
            1e-5,
            "extract_rl_features_from_batched_state after FuturePyramidReuse must match exact FullEncode",
        );
        // Non-vacuity: direct FuturePyramid RL features differ from exact encoder features.
        let rl_from_fp = extract_rl_features_from_future(
            eng_switch.omni_model(),
            snap_stay.last_future.as_ref().unwrap(),
            None,
            snap_stay.memory.as_ref(),
        )
        .unwrap();
        assert!(
            max_abs_diff(rl_clean.as_tensor(), rl_from_fp.as_tensor()) > 1e-4,
            "non-vacuity: exact RL features and FuturePyramid features must be distinguishable"
        );
    }

    // Switch back to FullEncode and step h=2.
    eng_switch.set_prior_mode(BatchedPriorMode::FullEncode);
    let s2_switch = eng_switch.step_batch_latents(&acts[2]).unwrap();
    let s2_clean = eng_clean_full.step_batch_latents(&acts[2]).unwrap();
    let s2_stay_fp = eng_stay_fp.step_batch_latents(&acts[2]).unwrap();
    let s2_stay_restored = eng_stay_restored.step_batch_latents(&acts[2]).unwrap();

    assert_close(
        &s2_switch.raw_latents,
        &s2_clean.raw_latents,
        1e-5,
        1e-5,
        "h=2 after FuturePyramidReuse -> FullEncode must match clean FullEncode latents",
    );
    assert_close(
        s2_switch.reward_tensor.as_ref().unwrap(),
        s2_clean.reward_tensor.as_ref().unwrap(),
        1e-5,
        1e-5,
        "h=2 reward exact parity",
    );
    assert_close(
        s2_switch.done_logits.as_ref().unwrap(),
        s2_clean.done_logits.as_ref().unwrap(),
        1e-5,
        1e-5,
        "h=2 done_logits exact parity",
    );
    assert!(
        max_abs_diff(&s2_switch.raw_latents, &s2_stay_fp.raw_latents) > 1e-5,
        "non-vacuity: FullEncode h=2 should differ from FuturePyramidReuse h=2 on perturbed weights"
    );
    assert_close(
        &s2_stay_restored.raw_latents,
        &s2_stay_fp.raw_latents,
        1e-6,
        1e-6,
        "fork_state + restore_state after FuturePyramidReuse preserves bit-exact continuation",
    );

    // End-to-end OmniPlanner check with `fast_future_prior = true, fast_future_rl_features = false`.
    let ac = make_perturbed_actor_critic(&model, 2102);
    let space = ActionSpace::Discrete { names: vec!["a".into(), "b".into(), "c".into(), "d".into()] };
    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
    let objectives = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
    for pcfg_base in [
        PlannerConfig::cem(3, 6, 2, 1).with_seed(29),
        PlannerConfig {
            kind: PlannerKind::BeamSearch,
            horizon: 3,
            beam_width: 2,
            noise_mode: BatchedNoiseMode::Shared,
            seed: 29,
            ..PlannerConfig::default()
        },
    ] {
        let pcfg = OmniPlannerConfig::new(pcfg_base, objectives.clone())
            .with_nms(nms.clone())
            .with_fast_future_prior(true)
            .with_fast_future_rl_features(false);
        let mut planner = OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), pcfg)
            .unwrap()
            .with_actor_critic(ac.clone_weights().unwrap())
            .unwrap();
        let res = planner.plan_from_context_frames(&frames).unwrap();
        assert_eq!(res.action_sequence.len(), 3);
        assert!(res.expected_return.is_finite());
        // Verify exact RL extraction on the planner's post-planning state never sees corrupted prev_n3.
        let mut clean_chk = BatchedOmniRolloutEngine::new(
            model.clone_weights().unwrap(),
            sample_cfg,
            planner.engine().batch_size(),
            29,
        )
        .unwrap();
        clean_chk.restore_state(&planner.engine().fork_state()).unwrap();
        let _ng = no_grad();
        let f_pl = extract_rl_features_from_batched_state(
            planner.engine().omni_model(),
            planner.engine().state(),
            None,
        )
        .unwrap();
        let f_cl =
            extract_rl_features_from_batched_state(clean_chk.omni_model(), clean_chk.state(), None).unwrap();
        assert_close(
            f_pl.as_tensor(),
            f_cl.as_tensor(),
            1e-5,
            1e-5,
            "fast_future_prior=true, fast_future_rl_features=false must not leak f3 into prev_n3",
        );
    }
}

#[test]
fn blocking2_future_pyramid_tag_authenticates_tensors_and_weights() {
    const B: usize = 4;
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2201);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 13)];
    let acts = [
        [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)],
        [Action::Discrete(2), Action::Discrete(0), Action::Discrete(3), Action::Discrete(1)],
        [Action::Discrete(1), Action::Discrete(2), Action::Discrete(0), Action::Discrete(3)],
    ];

    // Establish untampered FuturePyramidReuse vs FullEncode references at step 1.
    let mut ref_full =
        BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 51).unwrap();
    ref_full.reset_broadcast(&frames, &[], Some(51)).unwrap();
    let _ = ref_full.step_batch_latents(&acts[0]).unwrap();
    let s1_ref_full = ref_full.step_batch_latents(&acts[1]).unwrap();

    let mut ref_fp = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 51)
        .unwrap()
        .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    ref_fp.reset_broadcast(&frames, &[], Some(51)).unwrap();
    let _ = ref_fp.step_batch_latents(&acts[0]).unwrap();
    let s1_ref_fp = ref_fp.step_batch_latents(&acts[1]).unwrap();
    assert!(
        max_abs_diff(&s1_ref_full.raw_latents, &s1_ref_fp.raw_latents) > 1e-5,
        "non-vacuity: untampered FuturePyramidReuse and FullEncode must differ at step 1"
    );

    // (a) Replacing `snap.last_future` (full OR single level f3/f4/f5) on a forked state WITHOUT
    //     touching `snap.context` and calling `restore_state(&snap)` MUST invalidate `last_future_tag`
    //     and fall back cleanly to `FullEncode`!
    for which in ["all", "f3", "f4", "f5"] {
        let mut eng = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 51)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        eng.reset_broadcast(&frames, &[], Some(51)).unwrap();
        let _ = eng.step_batch_latents(&acts[0]).unwrap();
        let mut snap = eng.fork_state();
        let orig = snap.last_future.clone().unwrap();
        let mut rng = Rng::seed(2202);
        let replaced = match which {
            "all" => FuturePyramid {
                f3: Tensor::randn(orig.f3.dims(), 0.0, 2.0, &mut rng),
                f4: Tensor::randn(orig.f4.dims(), 0.0, 2.0, &mut rng),
                f5: Tensor::randn(orig.f5.dims(), 0.0, 2.0, &mut rng),
            },
            "f3" => FuturePyramid { f3: Tensor::randn(orig.f3.dims(), 0.0, 2.0, &mut rng), ..orig },
            "f4" => FuturePyramid { f4: Tensor::randn(orig.f4.dims(), 0.0, 2.0, &mut rng), ..orig },
            "f5" => FuturePyramid { f5: Tensor::randn(orig.f5.dims(), 0.0, 2.0, &mut rng), ..orig },
            _ => unreachable!(),
        };
        snap.last_future = Some(replaced);
        eng.restore_state(&snap).unwrap();
        let out = eng.step_batch_latents(&acts[1]).unwrap();
        assert_close(
            &out.raw_latents,
            &s1_ref_full.raw_latents,
            1e-5,
            1e-5,
            &format!(
                "replacing snap.last_future ({which}) without touching context must fall back to FullEncode"
            ),
        );
    }

    // (b) Mutating `state.last_future.{f3, f4, f5}` in place via `copy_from` WITHOUT touching
    //     `context` MUST invalidate `last_future_tag` and fall back cleanly to `FullEncode`!
    for which in ["f3", "f4", "f5"] {
        let mut eng = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 51)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        eng.reset_broadcast(&frames, &[], Some(51)).unwrap();
        let _ = eng.step_batch_latents(&acts[0]).unwrap();
        {
            let _ng = no_grad();
            let fp = eng.state().last_future.as_ref().unwrap();
            let mut rng = Rng::seed(2203);
            match which {
                "f3" => fp.f3.copy_from(&Tensor::randn(fp.f3.dims(), 0.0, 3.0, &mut rng)).unwrap(),
                "f4" => fp.f4.copy_from(&Tensor::randn(fp.f4.dims(), 0.0, 3.0, &mut rng)).unwrap(),
                "f5" => fp.f5.copy_from(&Tensor::randn(fp.f5.dims(), 0.0, 3.0, &mut rng)).unwrap(),
                _ => unreachable!(),
            }
        }
        let out = eng.step_batch_latents(&acts[1]).unwrap();
        assert_close(
            &out.raw_latents,
            &s1_ref_full.raw_latents,
            1e-5,
            1e-5,
            &format!("in-place mutation of last_future.{which} must fall back to FullEncode"),
        );
    }

    // Also verify mutating step 0's `f3` in place AFTER step 1 (when it is aliased by `prev_future_f3`)
    // invalidates `prev_future_f3_tag` and forces step 2 to fall back cleanly to exact `FullEncode`!
    {
        let mut eng = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 51)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        eng.reset_broadcast(&frames, &[], Some(51)).unwrap();
        let step0 = eng.step_batch_latents(&acts[0]).unwrap();
        let _ = eng.step_batch_latents(&acts[1]).unwrap();
        let snap_h1 = eng.fork_state();
        let mut clean_h2 =
            BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 51).unwrap();
        clean_h2.restore_state(&snap_h1).unwrap();
        let s2_clean = clean_h2.step_batch_latents(&acts[2]).unwrap();
        {
            let _ng = no_grad();
            let f3_alias = &step0.future_pyramid.as_ref().unwrap().f3;
            f3_alias.copy_from(&Tensor::randn(f3_alias.dims(), 0.0, 4.0, &mut Rng::seed(2204))).unwrap();
        }
        let s2_mut = eng.step_batch_latents(&acts[2]).unwrap();
        assert_close(
            &s2_mut.raw_latents,
            &s2_clean.raw_latents,
            1e-5,
            1e-5,
            "in-place mutation of aliased prev_future_f3 must invalidate tag and fall back to FullEncode",
        );
    }

    // (c) Mutating a `future_adapter` weight in place when `context_len == 1` MUST invalidate
    //     `last_future_tag` and fall back cleanly to `FullEncode`!
    let m_c1 = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 1, 0, false, 2205);
    let mut eng_c1_fp = BatchedOmniRolloutEngine::new(m_c1.clone_weights().unwrap(), sample_cfg, B, 61)
        .unwrap()
        .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    let mut eng_c1_full =
        BatchedOmniRolloutEngine::new(m_c1.clone_weights().unwrap(), sample_cfg, B, 61).unwrap();
    let mut eng_c1_ctrl = BatchedOmniRolloutEngine::new(m_c1, sample_cfg, B, 61)
        .unwrap()
        .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    let root_c1 = [frames[0].clone()];
    eng_c1_fp.reset_broadcast(&root_c1, &[], Some(61)).unwrap();
    eng_c1_full.reset_broadcast(&root_c1, &[], Some(61)).unwrap();
    eng_c1_ctrl.reset_broadcast(&root_c1, &[], Some(61)).unwrap();

    let _ = eng_c1_fp.step_batch_latents(&acts[0]).unwrap();
    let _ = eng_c1_full.step_batch_latents(&acts[0]).unwrap();
    let _ = eng_c1_ctrl.step_batch_latents(&acts[0]).unwrap();

    // Mutate a `future_adapter` weight in place on both `eng_c1_fp` and `eng_c1_full` (NOT on `eng_c1_ctrl`).
    {
        let _ng = no_grad();
        let w_fp = &eng_c1_fp.omni_model().future_adapter.named_tensors()[0].tensor;
        let w_full = &eng_c1_full.omni_model().future_adapter.named_tensors()[0].tensor;
        let delta = Tensor::randn(w_fp.dims(), 0.0, 0.5, &mut Rng::seed(2206));
        w_fp.copy_from(&delta).unwrap();
        w_full.copy_from(&delta).unwrap();
    }
    let out_fp = eng_c1_fp.step_batch_latents(&acts[1]).unwrap();
    let out_full = eng_c1_full.step_batch_latents(&acts[1]).unwrap();
    let out_ctrl = eng_c1_ctrl.step_batch_latents(&acts[1]).unwrap();
    assert_close(
        &out_fp.raw_latents,
        &out_full.raw_latents,
        1e-5,
        1e-5,
        "mutating future_adapter weight at context_len == 1 must invalidate last_future_tag",
    );
    assert!(
        max_abs_diff(&out_ctrl.raw_latents, &out_full.raw_latents) > 1e-5,
        "non-vacuity: unmutated context_len == 1 FuturePyramidReuse control must differ from FullEncode"
    );
}

#[test]
fn should_fix3_fast_future_rl_features_without_object_prior_context_len_2() {
    let model = make_model_with_prior(2, 8, false, 2301);
    let ac = make_perturbed_actor_critic(&model, 2302);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let frames = [make_test_image(32, 32, 6), make_test_image(32, 32, 23)];
    let space = ActionSpace::Discrete { names: vec!["a".into(), "b".into(), "c".into(), "d".into()] };
    let objectives = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];

    let cases: [(&str, PlannerConfig, usize); 4] = [
        ("cem", PlannerConfig::cem(3, 6, 2, 2).with_seed(71), 6),
        ("mppi", PlannerConfig::mppi(3, 6, 1.0).with_seed(71), 6),
        (
            "beam_inplace",
            PlannerConfig {
                kind: PlannerKind::BeamSearch,
                horizon: 3,
                beam_width: 2,
                noise_mode: BatchedNoiseMode::Shared,
                seed: 71,
                ..PlannerConfig::default()
            },
            8,
        ),
        (
            "beam_chunked",
            PlannerConfig {
                kind: PlannerKind::BeamSearch,
                horizon: 3,
                beam_width: 2,
                noise_mode: BatchedNoiseMode::Shared,
                seed: 71,
                ..PlannerConfig::default()
            },
            2,
        ),
    ];

    for (name, pcfg_base, batch_size) in cases {
        let cfg_exact = OmniPlannerConfig::new(pcfg_base.clone(), objectives.clone())
            .with_policy_prior_fraction(0.5)
            .with_policy_prior_weight(0.25)
            .with_value_weight(1.0)
            .with_fast_future_rl_features(false);
        let cfg_fast = cfg_exact.clone().with_fast_future_rl_features(true);

        let eng_exact =
            BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, batch_size, 71)
                .unwrap();
        let eng_fast =
            BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, batch_size, 71)
                .unwrap();
        let mut pl_exact = OmniPlanner::from_engine(eng_exact, space.clone(), cfg_exact)
            .unwrap()
            .with_actor_critic(ac.clone_weights().unwrap())
            .unwrap();
        let mut pl_fast = OmniPlanner::from_engine(eng_fast, space.clone(), cfg_fast)
            .unwrap()
            .with_actor_critic(ac.clone_weights().unwrap())
            .unwrap();

        let r_exact = pl_exact.plan_from_context_frames(&frames).unwrap();
        let r_fast = pl_fast.plan_from_context_frames(&frames).unwrap();
        assert_eq!(
            r_fast.action_sequence, r_exact.action_sequence,
            "{name}: context_len=2, object_prior=false fast_future_rl_features=true must match false"
        );
        assert!(
            (r_fast.expected_return - r_exact.expected_return).abs() < 1e-5,
            "{name}: return mismatch {} vs {}",
            r_fast.expected_return,
            r_exact.expected_return
        );
    }
}

#[test]
fn should_fix4_future_pyramid_reuse_after_identical_select_branches_and_b1() {
    const B: usize = 4;
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2401);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let frames = [make_test_image(32, 32, 1), make_test_image(32, 32, 14)];
    let acts0 = [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)];
    let acts1 = [Action::Discrete(2), Action::Discrete(0), Action::Discrete(3), Action::Discrete(1)];

    // B = 4 with identical-index select_branches (`beam_width == 1` pattern):
    // step 0 runs FullEncode; select_branches(&[1; 4]); step 1 MUST run FuturePyramidReuse!
    let mut eng_fp = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 81)
        .unwrap()
        .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    let mut eng_full =
        BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 81).unwrap();
    eng_fp.reset_broadcast(&frames, &[], Some(81)).unwrap();
    eng_full.reset_broadcast(&frames, &[], Some(81)).unwrap();

    let s0_fp = eng_fp.step_batch_latents(&acts0).unwrap();
    let s0_full = eng_full.step_batch_latents(&acts0).unwrap();
    assert_close(&s0_fp.raw_latents, &s0_full.raw_latents, 1e-6, 1e-6, "step 0 parity");

    eng_fp.select_branches(&[1, 1, 1, 1]).unwrap();
    eng_full.select_branches(&[1, 1, 1, 1]).unwrap();

    let s1_fp = eng_fp.step_batch_latents(&acts1).unwrap();
    let s1_full = eng_full.step_batch_latents(&acts1).unwrap();
    assert!(
        max_abs_diff(&s1_fp.raw_latents, &s1_full.raw_latents) > 1e-5,
        "FuturePyramidReuse must trigger (not fall back to FullEncode) after select_branches(&[1; B]) at h >= 1"
    );

    // B = 1 with select_branches(&[0]) at h >= 1:
    let mut b1_fp = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 1, 81)
        .unwrap()
        .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    let mut b1_full =
        BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 1, 81).unwrap();
    b1_fp.reset_broadcast(&frames, &[], Some(81)).unwrap();
    b1_full.reset_broadcast(&frames, &[], Some(81)).unwrap();
    let _ = b1_fp.step_batch_latents(&[Action::Discrete(1)]).unwrap();
    let _ = b1_full.step_batch_latents(&[Action::Discrete(1)]).unwrap();
    b1_fp.select_branches(&[0]).unwrap();
    b1_full.select_branches(&[0]).unwrap();
    let b1_s1_fp = b1_fp.step_batch_latents(&[Action::Discrete(2)]).unwrap();
    let b1_s1_full = b1_full.step_batch_latents(&[Action::Discrete(2)]).unwrap();
    assert!(
        max_abs_diff(&b1_s1_fp.raw_latents, &b1_s1_full.raw_latents) > 1e-5,
        "B = 1 FuturePyramidReuse must trigger after select_branches(&[0]) at h >= 1"
    );
    // Branch 0 of `B = 4` (selected from branch 1 with action 2) must match `B = 1` (action 1 -> action 2)!
    assert_close(
        &s1_fp.raw_latents.narrow(0, 0, 1).unwrap(),
        &b1_s1_fp.raw_latents,
        1e-5,
        1e-5,
        "B=4 identical-select branch 0 matches B=1 FuturePyramidReuse",
    );
}

#[test]
fn should_fix5_planner_unconditionally_syncs_engine_prior_mode() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2501);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let frames = [make_test_image(32, 32, 7), make_test_image(32, 32, 22)];
    let space = ActionSpace::Discrete { names: vec!["a".into(), "b".into(), "c".into(), "d".into()] };
    let objectives = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];

    let cfg_false = OmniPlannerConfig::new(PlannerConfig::cem(3, 4, 2, 1).with_seed(37), objectives)
        .with_fast_future_prior(false);

    // 1. Passing a FuturePyramidReuse-configured engine into `from_engine` with `fast_future_prior = false`
    //    MUST immediately reset `engine.prior_mode()` to `FullEncode` and match a clean `FullEncode` planner!
    let pre_fp_engine = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 4, 37)
        .unwrap()
        .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    let mut pl_from = OmniPlanner::from_engine(pre_fp_engine, space.clone(), cfg_false.clone()).unwrap();
    assert_eq!(
        pl_from.engine().prior_mode(),
        BatchedPriorMode::FullEncode,
        "from_engine must unconditionally set FullEncode when fast_future_prior == false"
    );

    let mut pl_ref =
        OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space, cfg_false.clone()).unwrap();
    let r_from = pl_from.plan_from_context_frames(&frames).unwrap();
    let r_ref = pl_ref.plan_from_context_frames(&frames).unwrap();
    assert_eq!(r_from.action_sequence, r_ref.action_sequence);
    assert!((r_from.expected_return - r_ref.expected_return).abs() < 1e-6);

    // 2. If the engine's prior_mode was mutated directly via `engine_mut()` to FuturePyramidReuse
    //    while `planner.config().fast_future_prior == false`, calling `set_config(cfg_false)` MUST
    //    still unconditionally restore `BatchedPriorMode::FullEncode`!
    pl_from.engine_mut().set_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    assert_eq!(pl_from.engine().prior_mode(), BatchedPriorMode::FuturePyramidReuse);
    pl_from.set_config(cfg_false).unwrap();
    assert_eq!(
        pl_from.engine().prior_mode(),
        BatchedPriorMode::FullEncode,
        "set_config must unconditionally sync engine.prior_mode() even when fast_future_prior flag unchanged"
    );
}

#[test]
fn nit7_gpu_cfg_spatial_memory_plan_replays_on_single_and_batched_engines() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();

    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 2601);
    let frames = [make_test_image(32, 32, 2), make_test_image(32, 32, 19)];
    let scfg = SampleConfig::new(OdeSolver::Euler, 2)
        .with_cfg_scale(1.5)
        .with_cfg_rescale(0.5)
        .with_deterministic_init(true);

    let single_acts = [Action::Discrete(0), Action::Discrete(2), Action::Discrete(1), Action::Discrete(3)];
    let batch_acts = [
        [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)],
        [Action::Discrete(2), Action::Discrete(3), Action::Discrete(0), Action::Discrete(1)],
        [Action::Discrete(1), Action::Discrete(0), Action::Discrete(3), Action::Discrete(2)],
        [Action::Discrete(3), Action::Discrete(2), Action::Discrete(1), Action::Discrete(0)],
    ];

    for (dt_label, dtype, tol) in [("F32", DType::F32, 5e-4f32), ("F16", DType::F16, 1e-2f32)] {
        if dtype == DType::F16 && !gpu_supports_f16(dev) {
            eprintln!("note: skipping F16 CFG+spatial_memory GPU replay test — adapter lacks SHADER_F16");
            continue;
        }
        let mut gm = base.clone_weights().unwrap();
        if dtype != DType::F32 {
            gm.to_dtype(dtype).unwrap();
        }
        gm.to_device(dev).unwrap();
        gm.eval();

        // 1. Single-stream `OmniRolloutEngine` with `spatial_memory = true` + `cfg_scale = 1.5`:
        let mut s_eager = OmniRolloutEngine::new(gm.clone_weights().unwrap(), scfg, 91).unwrap();
        s_eager.set_plans_enabled(false);
        let mut s_plan = OmniRolloutEngine::new(gm.clone_weights().unwrap(), scfg, 91).unwrap();
        s_eager.reset_frames(&frames, Some(91)).unwrap();
        s_plan.reset_frames(&frames, Some(91)).unwrap();
        for (i, a) in single_acts.iter().enumerate() {
            let oe = s_eager.step(a).unwrap();
            let op = s_plan.step(a).unwrap();
            assert_close(
                &op.frame,
                &oe.frame,
                tol,
                tol,
                &format!("gpu {dt_label} single cfg+mem step {i} frame"),
            );
            assert_close(
                s_plan.state().memory.as_ref().unwrap(),
                s_eager.state().memory.as_ref().unwrap(),
                tol,
                tol,
                &format!("gpu {dt_label} single cfg+mem step {i} memory"),
            );
        }
        assert_eq!(
            s_plan.plan_replays(),
            2,
            "gpu {dt_label} OmniRolloutEngine CFG+spatial_memory expected 2/2 post-record replays, got {} (refusal={:?})",
            s_plan.plan_replays(),
            s_plan.plan_refusal()
        );
        assert_eq!(s_plan.plan_refusal(), None);

        // 2. `BatchedOmniRolloutEngine` (B = 4) with `spatial_memory = true` + `cfg_scale = 1.5`:
        let mut b_eager = BatchedOmniRolloutEngine::new(gm.clone_weights().unwrap(), scfg, 4, 91).unwrap();
        b_eager.set_plans_enabled(false);
        let mut b_plan = BatchedOmniRolloutEngine::new(gm, scfg, 4, 91).unwrap();
        b_eager.reset_broadcast(&frames, &[], Some(91)).unwrap();
        b_plan.reset_broadcast(&frames, &[], Some(91)).unwrap();
        for (i, a) in batch_acts.iter().enumerate() {
            let oe = b_eager.step_batch_latents(a).unwrap();
            let op = b_plan.step_batch_latents(a).unwrap();
            assert_close(
                &op.raw_latents,
                &oe.raw_latents,
                tol,
                tol,
                &format!("gpu {dt_label} batched cfg+mem step {i} latents"),
            );
            assert_close(
                b_plan.state().memory.as_ref().unwrap(),
                b_eager.state().memory.as_ref().unwrap(),
                tol,
                tol,
                &format!("gpu {dt_label} batched cfg+mem step {i} memory"),
            );
        }
        assert_eq!(
            b_plan.plan_replays(),
            2,
            "gpu {dt_label} BatchedOmniRolloutEngine CFG+spatial_memory expected 2/2 post-record replays, got {} (refusal={:?})",
            b_plan.plan_replays(),
            b_plan.plan_refusal()
        );
        assert_eq!(b_plan.plan_refusal(), None);
    }
}
