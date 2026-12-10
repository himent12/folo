//! Parity, determinism, tamper-resistance, and GPU `ForwardPlans` replay tests for:
//! 1. 2×-batched CFG velocity evaluation (`Euler`/`Midpoint`/`Heun`, `cfg_rescale > 0`, discrete
//!    `U32`/`I64`, continuous `[B, dim]`/`[B, L, dim]`/`[B, L, dim+1]`, CPU + GPU F32/F16, 100% replays).
//! 2. Unified single-batch mixed Policy + Exploratory MPC (`evaluate_mixed_omni_trajectories`),
//!    multi-chunk edge splits, analytical return parity, determinism, GPU 1-batch replay count,
//!    and opt-in `fast_future_rl_features` / `fast_future_prior` across CEM, MPPI, and BeamSearch.
//! 3. `BatchedPriorMode::FuturePyramidReuse` (step-0 exact parity, finite multi-step outputs,
//!    `select_branches`, live context tamper fallback, CPU + GPU F32/F16 100% replays).
//! 4. `TemporalDetectEngine::with_emit_reward_done(false)` bit-identical detections, anticipated
//!    detections, and memory vs `true` with `reward == None && done_prob == None` and 100% replays,
//!    plus GPU F32/F16 `rgb8_u8_to_neg_one_gpu` single-image detection parity.

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{
    BatchedNoiseMode, OdeSolver, PlannerConfig, PlannerKind, SampleConfig, SymlogTwoHot, WorldActionConfig,
    sample_next_frame_from_noise_with_memory,
};

use folo_omni::engine::BatchedPriorMode;
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, ObjectAwareBranchScorer, OmniActorCritic, OmniActorCriticConfig,
    OmniPlanner, OmniPlannerConfig, OmniRolloutEngine, TemporalDetectEngine, extract_rl_features_from_state,
    sample_next_frame_omni,
};

use crate::speed_parity::assert_dets_close;
use crate::{assert_close, gpu, gpu_plan_lock, make_test_image, make_tiny_model};

fn gpu_supports_f16(dev: Device) -> bool {
    folo_gpu::context_for(dev).is_some_and(|ctx| ctx.caps().shader_f16)
}

fn assert_all_finite(t: &Tensor, label: &str) {
    let vals = t.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
    assert!(!vals.is_empty(), "{label}: empty tensor");
    assert!(vals.iter().all(|v| v.is_finite()), "{label}: contains non-finite value");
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
                *b.last_mut().unwrap() = 2.5;
                nt.tensor.copy_from(&Tensor::from_vec(b, nt.tensor.dims()).unwrap()).unwrap();
            }
        }
    }
    ac.eval();
    ac
}

#[test]
fn cfg_batched_parity_cpu_and_gpu_solvers_rescale_continuous_and_plan_replays() {
    // 1. CPU discrete (`U32` & `I64`, `[B, L]` & `[B]`) across Euler, Midpoint, Heun, with & without rescale.
    let disc_model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1011);
    let mut rng = Rng::seed(1012);
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.4, &mut rng);
    let z0 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let mem = Tensor::randn([2, 8, 4, 4], 0.0, 0.25, &mut rng);
    let act_u32_2d = Tensor::from_slice(&[0u32, 2, 1, 3], [2, 2]).unwrap();
    let act_i64_2d = Tensor::from_slice(&[0i64, 2, 1, 3], [2, 2]).unwrap();
    let act_u32_1d = Tensor::from_slice(&[2u32, 1], [2]).unwrap();

    let cfg_cases = [
        ("euler_2_cfg", SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.6)),
        (
            "euler_3_cfg_rescale",
            SampleConfig::new(OdeSolver::Euler, 3).with_cfg_scale(1.8).with_cfg_rescale(0.6),
        ),
        (
            "midpoint_2_cfg_rescale",
            SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.5).with_cfg_rescale(0.4),
        ),
        (
            "heun_2_cfg_rescale",
            SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.7).with_cfg_rescale(0.7),
        ),
    ];

    for (name, scfg) in cfg_cases {
        let _ng = no_grad();
        let got = sample_next_frame_omni(&disc_model, &ctx, &act_u32_2d, &z0, Some(&mem), None, &scfg, true)
            .unwrap();
        let ref_out =
            sample_next_frame_from_noise_with_memory(&disc_model, &ctx, &act_u32_2d, &z0, Some(&mem), &scfg)
                .unwrap();
        assert_close(&got.frame, &ref_out.frame, 1e-4, 1e-4, &format!("cpu disc {name} frame"));
        assert_close(
            got.reward.as_ref().unwrap(),
            ref_out.reward.as_ref().unwrap(),
            1e-4,
            1e-4,
            &format!("cpu disc {name} reward"),
        );
        assert_close(
            got.done_logits.as_ref().unwrap(),
            ref_out.done_logits.as_ref().unwrap(),
            1e-4,
            1e-4,
            &format!("cpu disc {name} done"),
        );
        assert_close(
            got.memory.as_ref().unwrap(),
            ref_out.memory.as_ref().unwrap(),
            1e-4,
            1e-4,
            &format!("cpu disc {name} memory"),
        );
        let fp = got.future_pyramid.as_ref().unwrap();
        assert_eq!(fp.f3.dims()[0], 2, "{name}: future_pyramid must stay at cond batch B");
        assert_all_finite(&fp.f3, &format!("cpu disc {name} f3"));
    }

    // Verify discrete I64 `[B, L]` and U32 `[B]` action shapes match sequential reference cleanly.
    let scfg_disc = SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.5).with_cfg_rescale(0.5);
    for (tag, act_t) in [("i64_2d", &act_i64_2d), ("u32_1d", &act_u32_1d)] {
        let _ng = no_grad();
        let got = sample_next_frame_omni(&disc_model, &ctx, act_t, &z0, Some(&mem), None, &scfg_disc, true)
            .unwrap();
        let ref_out =
            sample_next_frame_from_noise_with_memory(&disc_model, &ctx, act_t, &z0, Some(&mem), &scfg_disc)
                .unwrap();
        assert_close(&got.frame, &ref_out.frame, 1e-4, 1e-4, &format!("cpu disc {tag} frame"));
    }

    // 2. CPU continuous (`[B, dim]`, `[B, L, dim]`, `[B, L, dim + 1]`) exact parity vs sequential reference.
    let cont_model = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 4, false, 1015);
    let cont_mem = Tensor::randn([2, 4, 4, 4], 0.0, 0.2, &mut rng);
    let act_c_2d = Tensor::from_slice(&[0.25f32, -0.5, -0.1, 0.8], [2, 2]).unwrap();
    let act_c_3d_noflag =
        Tensor::from_slice(&[0.1f32, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, -0.2], [2, 2, 2]).unwrap();
    let act_c_3d_flag =
        Tensor::from_slice(&[0.1f32, 0.2, 1.0, -0.3, 0.4, 1.0, 0.5, -0.6, 0.0, 0.7, -0.2, 1.0], [2, 2, 3])
            .unwrap();
    let scfg_cont = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.6).with_cfg_rescale(0.5);
    for (tag, act_t) in
        [("cont_2d", &act_c_2d), ("cont_3d_noflag", &act_c_3d_noflag), ("cont_3d_flag", &act_c_3d_flag)]
    {
        let _ng = no_grad();
        let got =
            sample_next_frame_omni(&cont_model, &ctx, act_t, &z0, Some(&cont_mem), None, &scfg_cont, true)
                .unwrap();
        let ref_out = sample_next_frame_from_noise_with_memory(
            &cont_model,
            &ctx,
            act_t,
            &z0,
            Some(&cont_mem),
            &scfg_cont,
        )
        .unwrap();
        assert_close(&got.frame, &ref_out.frame, 1e-4, 1e-4, &format!("cpu {tag} frame"));
        assert_close(
            got.reward.as_ref().unwrap(),
            ref_out.reward.as_ref().unwrap(),
            1e-4,
            1e-4,
            &format!("cpu {tag} reward"),
        );
        assert_close(
            got.memory.as_ref().unwrap(),
            ref_out.memory.as_ref().unwrap(),
            1e-4,
            1e-4,
            &format!("cpu {tag} memory"),
        );
    }

    // 3. GPU F32 & F16: direct 2×-batched vs sequential CFG parity on the exact same GPU dtype
    //    AND 100% ForwardPlans replays on OmniRolloutEngine across Euler/Midpoint/Heun!
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let frames = [make_test_image(32, 32, 4), make_test_image(32, 32, 9)];
    let roll_acts = [Action::Discrete(0), Action::Discrete(2), Action::Discrete(1), Action::Discrete(3)];

    // F16 batched CFG (2*B=4) vs sequential CFG (B=2) crosses conv split-K (`MIN_SPLIT_OUT_ELEMS`) and
    // tile thresholds, introducing ~1.5e-3..4e-3 mean F16 rounding drift that random-init multi-step CFG
    // amplifies to ~0.05 max (both paths sit ~0.068 from CPU F32); F32 stays strict at 5e-4 and same-batch
    // F16 planned-vs-eager stays strict at 5e-3.
    for (dt_label, dtype, cfg_tol, eager_tol) in
        [("F32", DType::F32, 5e-4f32, 5e-4f32), ("F16", DType::F16, 8e-2f32, 5e-3f32)]
    {
        if dtype == DType::F16 && !gpu_supports_f16(dev) {
            eprintln!("note: skipping F16 CFG test — GPU adapter lacks SHADER_F16");
            continue;
        }
        let mut gm = disc_model.clone_weights().unwrap();
        if dtype != DType::F32 {
            gm.to_dtype(dtype).unwrap();
        }
        gm.to_device(dev).unwrap();
        gm.eval();

        let g_ctx = ctx.to_dtype(dtype).unwrap().to_device(dev).unwrap();
        let g_z0 = z0.to_dtype(dtype).unwrap().to_device(dev).unwrap();
        let g_mem = mem.to_dtype(dtype).unwrap().to_device(dev).unwrap();
        let g_act = act_u32_2d.to_device(dev).unwrap();

        for (sname, scfg) in [
            ("euler2_cfg", SampleConfig::new(OdeSolver::Euler, 2).with_cfg_scale(1.6).with_cfg_rescale(0.5)),
            ("midpoint2_cfg", SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.5)),
            ("heun2_cfg", SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.5).with_cfg_rescale(0.3)),
        ] {
            // Direct GPU same-dtype parity: 2×-batched `sample_next_frame_omni` vs sequential
            // `folo_world::sample_next_frame_from_noise_with_memory`.
            {
                let _ng = no_grad();
                let got = sample_next_frame_omni(&gm, &g_ctx, &g_act, &g_z0, Some(&g_mem), None, &scfg, true)
                    .unwrap();
                let seq =
                    sample_next_frame_from_noise_with_memory(&gm, &g_ctx, &g_act, &g_z0, Some(&g_mem), &scfg)
                        .unwrap();
                if dtype == DType::F16 {
                    let g = got
                        .frame
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_device(Device::Cpu)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();
                    let s = seq
                        .frame
                        .to_dtype(DType::F32)
                        .unwrap()
                        .to_device(Device::Cpu)
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap();
                    let mean_abs = g.iter().zip(&s).map(|(a, b)| (a - b).abs()).sum::<f32>() / g.len() as f32;
                    assert!(
                        mean_abs <= 1e-2,
                        "gpu F16 {sname} frame mean abs diff {mean_abs:.5} exceeded 1e-2"
                    );
                }
                assert_close(
                    &got.frame,
                    &seq.frame,
                    cfg_tol,
                    cfg_tol,
                    &format!("gpu {dt_label} {sname} frame"),
                );
                assert_close(
                    got.reward.as_ref().unwrap(),
                    seq.reward.as_ref().unwrap(),
                    cfg_tol,
                    cfg_tol,
                    &format!("gpu {dt_label} {sname} reward"),
                );
                assert_close(
                    got.done_logits.as_ref().unwrap(),
                    seq.done_logits.as_ref().unwrap(),
                    cfg_tol,
                    cfg_tol,
                    &format!("gpu {dt_label} {sname} done"),
                );
                assert_close(
                    got.memory.as_ref().unwrap(),
                    seq.memory.as_ref().unwrap(),
                    cfg_tol,
                    cfg_tol,
                    &format!("gpu {dt_label} {sname} memory"),
                );
            }

            // Planned vs eager GPU `OmniRolloutEngine` on the exact same dtype, plus CPU F32 cross-check.
            let mut eng = OmniRolloutEngine::new(gm.clone_weights().unwrap(), scfg, 77).unwrap();
            eng.reset_frames(&frames, Some(77)).unwrap();
            let mut eager_eng = OmniRolloutEngine::new(gm.clone_weights().unwrap(), scfg, 77).unwrap();
            eager_eng.set_plans_enabled(false);
            eager_eng.reset_frames(&frames, Some(77)).unwrap();
            let mut cpu_eng = (dtype == DType::F32).then(|| {
                let mut e = OmniRolloutEngine::new(disc_model.clone_weights().unwrap(), scfg, 77).unwrap();
                e.reset_frames(&frames, Some(77)).unwrap();
                e
            });

            for (step_idx, act) in roll_acts.iter().enumerate() {
                let gs = eng.step(act).unwrap();
                let es = eager_eng.step(act).unwrap();
                assert_close(
                    &gs.frame,
                    &es.frame,
                    eager_tol,
                    eager_tol,
                    &format!("gpu {dt_label} {sname} planned vs eager step {step_idx} frame"),
                );
                assert_close(
                    gs.reward_tensor.as_ref().unwrap(),
                    es.reward_tensor.as_ref().unwrap(),
                    eager_tol,
                    eager_tol,
                    &format!("gpu {dt_label} {sname} planned vs eager step {step_idx} reward"),
                );
                assert_close(
                    gs.done_logits.as_ref().unwrap(),
                    es.done_logits.as_ref().unwrap(),
                    eager_tol,
                    eager_tol,
                    &format!("gpu {dt_label} {sname} planned vs eager step {step_idx} done"),
                );
                if let Some(cpu) = cpu_eng.as_mut() {
                    let cs = cpu.step(act).unwrap();
                    assert_close(
                        &gs.frame,
                        &cs.frame,
                        5e-3,
                        5e-3,
                        &format!("gpu F32 vs cpu {sname} step {step_idx} frame"),
                    );
                    assert_close(
                        gs.reward_tensor.as_ref().unwrap(),
                        cs.reward_tensor.as_ref().unwrap(),
                        5e-3,
                        5e-3,
                        &format!("gpu F32 vs cpu {sname} step {step_idx} reward"),
                    );
                    assert_close(
                        gs.done_logits.as_ref().unwrap(),
                        cs.done_logits.as_ref().unwrap(),
                        5e-3,
                        5e-3,
                        &format!("gpu F32 vs cpu {sname} step {step_idx} done"),
                    );
                }
                assert_all_finite(
                    &gs.future_pyramid.as_ref().unwrap().f3,
                    &format!("gpu {dt_label} {sname} step {step_idx} f3"),
                );
            }
            assert_eq!(
                eng.plan_replays(),
                2,
                "gpu {dt_label} {sname}: expected 100% ForwardPlans replays (2 of 2 post-record), refusal={:?}",
                eng.plan_refusal()
            );
            assert_eq!(eng.plan_refusal(), None);
        }
    }
}

#[test]
fn unified_mixed_policy_mpc_parity_determinism_chunks_and_fast_rl_features() {
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1021);
    let ac = make_perturbed_actor_critic(&model, 1022);
    let space = ActionSpace::Discrete { names: vec!["a0".into(), "a1".into(), "a2".into(), "a3".into()] };
    let frames = [make_test_image(32, 32, 1), make_test_image(32, 32, 5)];
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let nms = NmsConfig { conf: 0.05, iou: 0.45, ..NmsConfig::default() };
    let objectives = vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::Approach {
            actor_class: "actor".into(),
            target_class: "target".into(),
            weight: 1.5,
        },
        OmniPlanObjective::Avoid {
            actor_class: "actor".into(),
            hazard_class: "hazard".into(),
            min_dist_norm: 0.4,
            penalty: 1.0,
        },
    ];

    // 1. Backward-compatible serde default for OmniPlannerConfig without new fields.
    let legacy_json = r#"{"value_weight": 0.75}"#;
    let parsed: OmniPlannerConfig = serde_json::from_str(legacy_json).unwrap();
    assert!(!parsed.fast_future_prior);
    assert!(!parsed.fast_future_rl_features);
    assert!((parsed.value_weight - 0.75).abs() < 1e-6);

    // 2. Determinism + analytical return parity on single-stream OmniRolloutEngine for CEM & MPPI!
    for kind in [PlannerKind::Cem, PlannerKind::Mppi] {
        let pcfg = OmniPlannerConfig::new(
            PlannerConfig {
                kind,
                horizon: 3,
                num_samples: 8,
                num_elites: 2,
                iterations: 2,
                discount: 0.9,
                survival_weighting: true,
                noise_mode: BatchedNoiseMode::Shared,
                seed: 31,
                ..PlannerConfig::default()
            },
            objectives.clone(),
        )
        .with_nms(nms.clone())
        .with_policy_prior_fraction(0.25)
        .with_value_weight(0.8);

        let mut p1 =
            OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), pcfg.clone())
                .unwrap()
                .with_actor_critic(ac.clone_weights().unwrap())
                .unwrap();
        let mut p2 =
            OmniPlanner::new(model.clone_weights().unwrap(), sample_cfg, space.clone(), pcfg.clone())
                .unwrap()
                .with_actor_critic(ac.clone_weights().unwrap())
                .unwrap();

        let r1 = p1.plan_from_context_frames(&frames).unwrap();
        let r2 = p2.plan_from_context_frames(&frames).unwrap();
        assert_eq!(r1.action_sequence, r2.action_sequence, "{kind:?}: must be deterministic");
        assert_eq!(r1.expected_return, r2.expected_return, "{kind:?}: expected_return must be deterministic");
        assert_eq!(r1.branches_evaluated, r2.branches_evaluated);
        assert_eq!(r1.imagined_steps, r2.imagined_steps);

        // Independently score `r1.action_sequence` on single-stream `OmniRolloutEngine` to prove
        // exact mathematical parity of unified single-batch mixed rollout!
        let scorer = ObjectAwareBranchScorer::new(
            objectives.clone(),
            &model.config().class_names,
            model.config().num_classes,
        )
        .unwrap();
        let mut single = OmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 0).unwrap();
        single.reset_frames(&frames, Some(0)).unwrap();
        let mut ret = 0.0f64;
        let mut surv = 1.0f64;
        let gamma = f64::from(pcfg.planner.discount);
        for (h, act) in r1.action_sequence.iter().enumerate() {
            let st = single.step(act).unwrap();
            let dets = st.anticipated_detections(single.omni_model(), &nms, pcfg.iou_alpha).unwrap();
            let rew = st.reward().unwrap().unwrap();
            let dp = f64::from(st.done_prob().unwrap().unwrap());
            let r_obj = scorer.score_branch(&dets, [32, 32], rew).unwrap();
            let g_t = gamma.powf(h as f64);
            ret += g_t * (surv * r_obj - f64::from(pcfg.planner.terminal_penalty) * surv * dp);
            surv = (surv * (1.0 - dp)).clamp(0.0, 1.0);
        }
        let v_term = {
            let _ng = no_grad();
            let feats = extract_rl_features_from_state(single.omni_model(), single.state()).unwrap();
            f64::from(ac.predict_value(feats.as_tensor()).unwrap().to_vec::<f32>().unwrap()[0])
        };
        ret += gamma.powf(3.0) * surv * f64::from(pcfg.value_weight) * v_term;
        assert!(
            (f64::from(r1.expected_return) - ret).abs() < 1e-3,
            "{kind:?}: unified mixed rollout return {} != independent single-stream replay {ret}",
            r1.expected_return
        );
    }

    // 3. Multi-chunk boundary splits (`batch_size < num_samples` spanning pol+exp boundary, pol > B, frac=1.0).
    for (batch_size, pol_frac) in [(3usize, 0.25f32), (2, 0.5), (4, 1.0)] {
        let pcfg = OmniPlannerConfig::new(PlannerConfig::cem(3, 8, 2, 2).with_seed(43), objectives.clone())
            .with_nms(nms.clone())
            .with_policy_prior_fraction(pol_frac)
            .with_fast_future_prior(true)
            .with_fast_future_rl_features(true);
        let eng = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, batch_size, 43)
            .unwrap();
        let mut planner = OmniPlanner::from_engine(eng, space.clone(), pcfg)
            .unwrap()
            .with_actor_critic(ac.clone_weights().unwrap())
            .unwrap();
        assert_eq!(planner.engine().prior_mode(), BatchedPriorMode::FuturePyramidReuse);
        let res = planner.plan_from_context_frames(&frames).unwrap();
        assert_eq!(res.action_sequence.len(), 3);
        assert!(res.expected_return.is_finite());
        assert_eq!(res.branches_evaluated, 16);
    }

    // 4. BeamSearch in-place vs chunked exact parity with `fast_future_rl_features = true`!
    let cont_model = make_tiny_model(WorldActionConfig::Continuous { dim: 2 }, 2, 4, false, 1025);
    let cont_ac = make_perturbed_actor_critic(&cont_model, 1026);
    let cont_space = ActionSpace::Continuous {
        dim: 2,
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
        names: vec!["x".into(), "y".into()],
    };
    let beam_fast_cfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::BeamSearch,
            horizon: 3,
            beam_width: 2,
            continuous_branch_factor: 3,
            noise_mode: BatchedNoiseMode::Shared,
            seed: 55,
            ..PlannerConfig::default()
        },
        objectives.clone(),
    )
    .with_nms(nms.clone())
    .with_policy_prior_weight(0.25)
    .with_value_weight(1.0)
    .with_fast_future_rl_features(true);

    let eng_inplace =
        BatchedOmniRolloutEngine::new(cont_model.clone_weights().unwrap(), sample_cfg, 6, 55).unwrap();
    let eng_chunked =
        BatchedOmniRolloutEngine::new(cont_model.clone_weights().unwrap(), sample_cfg, 2, 55).unwrap();
    let mut pl_inplace = OmniPlanner::from_engine(eng_inplace, cont_space.clone(), beam_fast_cfg.clone())
        .unwrap()
        .with_actor_critic(cont_ac.clone_weights().unwrap())
        .unwrap();
    let mut pl_chunked = OmniPlanner::from_engine(eng_chunked, cont_space, beam_fast_cfg)
        .unwrap()
        .with_actor_critic(cont_ac)
        .unwrap();
    let ri = pl_inplace.plan_from_context_frames(&frames).unwrap();
    let rc = pl_chunked.plan_from_context_frames(&frames).unwrap();
    assert_eq!(
        ri.action_sequence, rc.action_sequence,
        "fast_future_rl_features BeamSearch in-place vs chunked"
    );
    assert!(
        (ri.expected_return - rc.expected_return).abs() < 1e-4,
        "fast_future_rl_features BeamSearch return mismatch: {} vs {}",
        ri.expected_return,
        rc.expected_return
    );

    // Confirm `set_config` toggles `engine.prior_mode()` back and forth cleanly.
    let mut cfg_toggle = pl_inplace.config().clone().with_fast_future_prior(true);
    pl_inplace.set_config(cfg_toggle.clone()).unwrap();
    assert_eq!(pl_inplace.engine().prior_mode(), BatchedPriorMode::FuturePyramidReuse);
    cfg_toggle.fast_future_prior = false;
    pl_inplace.set_config(cfg_toggle).unwrap();
    assert_eq!(pl_inplace.engine().prior_mode(), BatchedPriorMode::FullEncode);

    // 5. GPU single-batch replay count verification (1 GPU rollout per step per iteration, NOT 2x!)
    //    across CEM, MPPI, and BeamSearch with `fast_future_prior + fast_future_rl_features`.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let mut gm = model.clone_weights().unwrap();
    gm.to_device(dev).unwrap();
    gm.eval();
    let mut gac = ac.clone_weights().unwrap();
    gac.to_device(dev).unwrap();
    gac.eval();

    let cem_gpu_cfg = OmniPlannerConfig::new(
        PlannerConfig {
            kind: PlannerKind::Cem,
            horizon: 3,
            num_samples: 8,
            num_elites: 2,
            iterations: 2,
            seed: 71,
            ..PlannerConfig::default()
        },
        objectives.clone(),
    )
    .with_nms(nms.clone())
    .with_policy_prior_fraction(0.25)
    .with_fast_future_prior(true)
    .with_fast_future_rl_features(true);

    let mut gpu_cem = OmniPlanner::new(gm.clone_weights().unwrap(), sample_cfg, space.clone(), cem_gpu_cfg)
        .unwrap()
        .with_actor_critic(gac.clone_weights().unwrap())
        .unwrap();
    let _ = gpu_cem.plan_from_context_frames(&frames).unwrap();
    let rep_before = gpu_cem.engine().plan_replays();
    let prep_before = gpu_cem.engine().perception_plan_replays();
    let gres = gpu_cem.plan_from_context_frames(&frames).unwrap();
    let rep_delta = gpu_cem.engine().plan_replays() - rep_before;
    let prep_delta = gpu_cem.engine().perception_plan_replays() - prep_before;
    assert!(gres.expected_return.is_finite());
    // Horizon=3 * Iterations=2 = EXACTLY 6 GPU dynamics steps (NOT 12 from dual split rollouts!).
    assert_eq!(
        rep_delta,
        6,
        "unified mixed CEM must run exactly 6 GPU dynamics replays (horizon=3 * iters=2), got {rep_delta} (refusal={:?})",
        gpu_cem.engine().plan_refusal()
    );
    assert_eq!(
        prep_delta,
        6,
        "fast_future_prior CEM must replay all 6 perception/prior steps (2 root + 4 future-reuse), got {prep_delta} (refusal={:?})",
        gpu_cem.engine().perception_plan_refusal()
    );
    assert_eq!(gpu_cem.engine().plan_refusal(), None);
    assert_eq!(gpu_cem.engine().perception_plan_refusal(), None);
}

#[test]
fn batched_prior_mode_future_pyramid_reuse_select_branches_tamper_and_gpu_replays() {
    const B: usize = 4;
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1031);
    let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 8)];
    let acts = [
        [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)],
        [Action::Discrete(3), Action::Discrete(2), Action::Discrete(1), Action::Discrete(0)],
        [Action::Discrete(1), Action::Discrete(0), Action::Discrete(3), Action::Discrete(2)],
        [Action::Discrete(2), Action::Discrete(3), Action::Discrete(0), Action::Discrete(1)],
    ];

    // 1. CPU: default is FullEncode; step 0 (broadcast root) matches FullEncode bit-exact;
    //    steps 1..3 + select_branches produce finite outputs cleanly.
    let mut eng_full =
        BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 99).unwrap();
    let mut eng_fp = BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 99)
        .unwrap()
        .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    assert_eq!(eng_full.prior_mode(), BatchedPriorMode::FullEncode);
    assert_eq!(eng_fp.prior_mode(), BatchedPriorMode::FuturePyramidReuse);

    eng_full.reset_broadcast(&frames, &[], Some(99)).unwrap();
    eng_fp.reset_broadcast(&frames, &[], Some(99)).unwrap();

    let s0_full = eng_full.step_batch_latents(&acts[0]).unwrap();
    let s0_fp = eng_fp.step_batch_latents(&acts[0]).unwrap();
    assert_close(&s0_fp.raw_latents, &s0_full.raw_latents, 1e-6, 1e-6, "step 0 broadcast parity");

    for (t, a) in acts.iter().enumerate().skip(1) {
        let st = eng_fp.step_batch_latents(a).unwrap();
        assert_all_finite(&st.raw_latents, &format!("cpu fp step {t} latents"));
        assert_all_finite(&st.future_pyramid.as_ref().unwrap().f3, &format!("cpu fp step {t} f3"));
        assert!(st.rewards().unwrap().unwrap().iter().all(|v| v.is_finite()));
        assert!(st.done_probs().unwrap().unwrap().iter().all(|v| (0.0..=1.0).contains(v)));
    }

    // select_branches compatibility + continued stepping.
    eng_fp.select_branches(&[3, 1, 0, 3]).unwrap();
    let post_sel = eng_fp.step_batch_latents(&acts[0]).unwrap();
    assert_all_finite(&post_sel.raw_latents, "cpu fp post-select latents");

    // Live in-place context mutation tamper guard: mutating `context` via `copy_from` must
    // invalidate `last_future_tag` and fall back cleanly to `FullEncode`!
    let mut eng_tamper_a =
        BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 99).unwrap();
    eng_tamper_a.set_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    eng_tamper_a.reset_broadcast(&frames, &[], Some(99)).unwrap();
    let _ = eng_tamper_a.step_batch_latents(&acts[0]).unwrap();
    let pre_tamper = eng_tamper_a.fork_state();
    let mut eng_tamper_b =
        BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, B, 99).unwrap();
    eng_tamper_b.restore_state(&pre_tamper).unwrap();
    let alt2 = Tensor::randn([B, 6, 32, 32], -0.2, 0.5, &mut Rng::seed(1033));
    {
        let _ng = no_grad();
        eng_tamper_a.fork_state().context.copy_from(&alt2).unwrap();
        eng_tamper_b.fork_state().context.copy_from(&alt2).unwrap();
    }
    let ta = eng_tamper_a.step_batch_latents(&acts[1]).unwrap();
    let tb = eng_tamper_b.step_batch_latents(&acts[1]).unwrap();
    assert_close(&ta.raw_latents, &tb.raw_latents, 1e-5, 1e-5, "tampered FuturePyramidReuse falls back");

    // Also confirm `context_len == 1, memory_channels == 0` works cleanly.
    let m_c1 = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 1, 0, false, 1034);
    let mut e_c1 = BatchedOmniRolloutEngine::new(m_c1, sample_cfg, B, 7)
        .unwrap()
        .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
    e_c1.reset_broadcast(&[frames[0].clone()], &[], Some(7)).unwrap();
    for a in &acts[..3] {
        let st = e_c1.step_batch_latents(a).unwrap();
        assert_all_finite(&st.raw_latents, "context_len=1 fp latents");
    }

    // 2. GPU F32 & F16: 100% dynamics + perception ForwardPlans replays across steps & select_branches!
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    for (dt_label, dtype) in [("F32", DType::F32), ("F16", DType::F16)] {
        if dtype == DType::F16 && !gpu_supports_f16(dev) {
            eprintln!("note: skipping F16 FuturePyramidReuse — GPU adapter lacks SHADER_F16");
            continue;
        }
        let mut gm = model.clone_weights().unwrap();
        if dtype != DType::F32 {
            gm.to_dtype(dtype).unwrap();
        }
        gm.to_device(dev).unwrap();
        gm.eval();

        let mut g_fp = BatchedOmniRolloutEngine::new(gm, sample_cfg, B, 99)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        g_fp.reset_broadcast(&frames, &[], Some(99)).unwrap();

        // Step 0 (root FullEncode B=1), Step 1 (FutureReuse warmup), Step 2 (FutureReuse record),
        // Steps 3..5 (FutureReuse 100% replays), then select_branches + Step 6 (replay!).
        let _ = g_fp.step_batch_latents(&acts[0]).unwrap();
        let _ = g_fp.step_batch_latents(&acts[1]).unwrap();
        let _ = g_fp.step_batch_latents(&acts[2]).unwrap();
        let p_rep0 = g_fp.perception_plan_replays();
        let d_rep0 = g_fp.plan_replays();
        for a in &acts[1..4] {
            let st = g_fp.step_batch_latents(a).unwrap();
            assert_all_finite(&st.raw_latents, &format!("gpu {dt_label} fp latents"));
        }
        g_fp.select_branches(&[2, 0, 3, 1]).unwrap();
        let st_sel = g_fp.step_batch_latents(&acts[0]).unwrap();
        assert_all_finite(&st_sel.raw_latents, &format!("gpu {dt_label} fp post-select"));

        assert_eq!(
            g_fp.plan_replays() - d_rep0,
            4,
            "gpu {dt_label} FuturePyramidReuse dynamics replays != 4/4 (refusal={:?})",
            g_fp.plan_refusal()
        );
        assert_eq!(
            g_fp.perception_plan_replays() - p_rep0,
            4,
            "gpu {dt_label} FuturePyramidReuse perception replays != 4/4 (refusal={:?})",
            g_fp.perception_plan_refusal()
        );
        assert_eq!(g_fp.plan_refusal(), None);
        assert_eq!(g_fp.perception_plan_refusal(), None);
    }
}

#[test]
fn temporal_detect_emit_reward_done_false_parity_gpu_replays_and_f16_rgb() {
    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 1041);
    {
        let _ng = no_grad();
        for (name, p) in base.named_parameters() {
            if name.contains("detect_head.cls.") && name.ends_with(".out.bias") {
                folo_nn::init::constant_(&p, 1.2).unwrap();
            }
        }
    }
    base.eval();

    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
    let frames: Vec<_> = (0..6).map(|i| make_test_image(32, 32, 40 + i as u8)).collect();
    let actions = [
        Some(Action::Discrete(0)),
        Some(Action::Discrete(2)),
        None,
        Some(Action::Discrete(1)),
        Some(Action::Discrete(3)),
    ];

    // 1. CPU: `with_emit_reward_done(false)` produces BIT-IDENTICAL detections, anticipated_detections,
    //    used_prior, pending_prior, and recurrent memory vs `true`, across both 1-step Euler shortcut
    //    AND 1-step Midpoint non-shortcut, with `reward == None && done_prob == None`!
    for (solver_name, scfg) in [
        ("euler1", SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true)),
        ("midpoint1", SampleConfig::new(OdeSolver::Midpoint, 1).with_deterministic_init(true)),
    ] {
        for fusion in [true, false] {
            let mut td_on = TemporalDetectEngine::with_sample_config(
                base.clone_weights().unwrap(),
                scfg,
                nms.clone(),
                DEFAULT_IOU_FUSION_ALPHA,
            )
            .unwrap()
            .with_predictive_fusion(fusion);
            let mut td_off = TemporalDetectEngine::with_sample_config(
                base.clone_weights().unwrap(),
                scfg,
                nms.clone(),
                DEFAULT_IOU_FUSION_ALPHA,
            )
            .unwrap()
            .with_predictive_fusion(fusion)
            .with_emit_reward_done(false);
            assert!(td_on.emit_reward_done());
            assert!(!td_off.emit_reward_done());

            let r_on = td_on.reset(&frames[0], 17).unwrap();
            let r_off = td_off.reset(&frames[0], 17).unwrap();
            assert!(r_on.reward.is_some() && r_on.done_prob.is_some());
            assert!(r_off.reward.is_none() && r_off.done_prob.is_none());
            assert_dets_close(
                &r_off.detections,
                &r_on.detections,
                0.0,
                0.0,
                &format!("{solver_name} reset dets"),
            );
            assert_dets_close(
                &r_off.anticipated_detections,
                &r_on.anticipated_detections,
                0.0,
                0.0,
                &format!("{solver_name} reset ant"),
            );

            for (i, act) in actions.iter().enumerate() {
                let o_on = td_on.detect_next(&frames[i + 1], act.as_ref()).unwrap();
                let o_off = td_off.detect_next(&frames[i + 1], act.as_ref()).unwrap();
                assert!(o_on.reward.is_some() && o_on.done_prob.is_some());
                assert!(o_off.reward.is_none() && o_off.done_prob.is_none());
                assert_eq!(o_off.used_prior, o_on.used_prior);
                assert_dets_close(
                    &o_off.detections,
                    &o_on.detections,
                    0.0,
                    0.0,
                    &format!("cpu {solver_name} fusion={fusion} step {i} dets"),
                );
                assert_dets_close(
                    &o_off.anticipated_detections,
                    &o_on.anticipated_detections,
                    0.0,
                    0.0,
                    &format!("cpu {solver_name} fusion={fusion} step {i} ant"),
                );
                assert_close(
                    &td_off.pending_prior().unwrap().f3,
                    &td_on.pending_prior().unwrap().f3,
                    0.0,
                    0.0,
                    &format!("cpu {solver_name} fusion={fusion} step {i} pending_prior"),
                );
                assert_close(
                    td_off.rollout_state().memory.as_ref().unwrap(),
                    td_on.rollout_state().memory.as_ref().unwrap(),
                    0.0,
                    0.0,
                    &format!("cpu {solver_name} fusion={fusion} step {i} memory"),
                );
            }
        }
    }

    // 2. GPU F32 & F16: planned `emit_reward_done = false` matches `emit_reward_done = true` AND
    //    achieves 100% ForwardPlans replays (with `reward == None && done_prob == None`), plus
    //    verify GPU F32/F16 `rgb8_u8_to_neg_one_gpu` single-image `detect_image` parity & replays!
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let known_actions = [
        Action::Discrete(0),
        Action::Discrete(2),
        Action::Discrete(1),
        Action::Discrete(3),
        Action::Discrete(0),
    ];

    for (dt_label, dtype, score_tol, box_tol) in
        [("F32", DType::F32, 1e-4f32, 1e-3f32), ("F16", DType::F16, 1e-2f32, 5e-2f32)]
    {
        if dtype == DType::F16 && !gpu_supports_f16(dev) {
            eprintln!("note: skipping F16 TemporalDetect rd=OFF test — GPU adapter lacks SHADER_F16");
            continue;
        }
        let mut m_on = base.clone_weights().unwrap();
        let mut m_off = base.clone_weights().unwrap();
        if dtype != DType::F32 {
            m_on.to_dtype(dtype).unwrap();
            m_off.to_dtype(dtype).unwrap();
        }
        m_on.to_device(dev).unwrap();
        m_off.to_device(dev).unwrap();
        m_on.eval();
        m_off.eval();

        // GPU F32/F16 single-image detect_image parity & replays (exercises rgb8_u8_to_neg_one_gpu).
        m_on.set_vision_plans_enabled(false);
        let det_eager = m_on.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        m_on.set_vision_plans_enabled(true);
        let _ = m_on.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        let _ = m_on.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        let det_plan = m_on.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(
            m_on.vision_plan_replays() >= 1,
            "{dt_label} vision refusal={:?}",
            m_on.vision_plan_refusal()
        );
        assert_dets_close(&det_plan, &det_eager, score_tol, box_tol, &format!("gpu {dt_label} detect_image"));

        let mut gd_on = TemporalDetectEngine::new(m_on, nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
        let mut gd_off = TemporalDetectEngine::new(m_off, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_emit_reward_done(false);
        let _ = gd_on.reset(&frames[0], 17).unwrap();
        let _ = gd_off.reset(&frames[0], 17).unwrap();

        for (i, act) in known_actions.iter().enumerate() {
            let oo = gd_on.detect_next(&frames[i + 1], Some(act)).unwrap();
            let of = gd_off.detect_next(&frames[i + 1], Some(act)).unwrap();
            assert!(oo.reward.is_some() && oo.done_prob.is_some());
            assert!(of.reward.is_none() && of.done_prob.is_none());
            assert_eq!(of.used_prior, oo.used_prior);
            assert_dets_close(
                &of.detections,
                &oo.detections,
                score_tol,
                box_tol,
                &format!("gpu {dt_label} rd=OFF step {i} dets"),
            );
            assert_dets_close(
                &of.anticipated_detections,
                &oo.anticipated_detections,
                score_tol,
                box_tol,
                &format!("gpu {dt_label} rd=OFF step {i} ant"),
            );
        }
        assert_eq!(
            gd_off.plan_replays(),
            3,
            "gpu {dt_label} TemporalDetect rd=OFF expected 3/3 post-record replays, got {} (refusal={:?})",
            gd_off.plan_replays(),
            gd_off.plan_refusal()
        );
        assert_eq!(gd_off.plan_refusal(), None);

        // Toggle setter at runtime (`false -> true`) cleanly switches to the reward/done plan!
        gd_off.set_emit_reward_done(true);
        let o_reenabled = gd_off.detect_next(&frames[1], Some(&known_actions[0])).unwrap();
        assert!(o_reenabled.reward.is_some() && o_reenabled.done_prob.is_some());
    }
}
