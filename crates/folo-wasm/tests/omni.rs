//! Native integration tests for `folo-wasm`'s [`OmniRuntime`]: pixel-space & paired `WorldVae`
//! loading (including F16 exports), `detect_rgba`, `reset_env` / `reset_rgba` + `step_async` +
//! O(1) snapshots, streaming `detect_next_rgba` (`use_predictive_fusion`), Object-Aware MPC
//! `plan_and_step` across all objectives, GPU async parity, and v1/v2 `omni-rl` policy loading,
//! error isolation, hot-swap/detach, and continuous custom bounds preservation.

use std::sync::OnceLock;

use folo_api::{OmniAxis, OmniPlanObjective};
use folo_core::{Tensor, no_grad, rng::Rng};
use folo_data::world::{Action, ActionSpace, EnvConfig, create_env};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig, OmniRlFeatureMode,
    OmniRolloutEngine, OmniScale, OmniWeightsMeta, TemporalDetectEngine, export_omni_f16,
    load_omni_weights_from_bytes, write_omni_actor_critic_to_bytes, write_omni_weights_to_bytes,
};
use folo_test_support::TestDir;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_vision::{FoloModel, ModelConfig};
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{
    Backend, BackendChoice, DetectOptions, MAX_OMNI_SNAPSHOTS, OmniLoadOptions, OmniPlanOptions,
    OmniPolicyInfo, OmniRuntime, OmniStepOptions, OmniTemporalOptions, WorldActionValue, WorldPlanOptions,
    WorldPlanStrategy, WorldPrecision, WorldPrecisionChoice,
};
use folo_world::{
    OdeSolver, SampleConfig, WorldActionConfig, WorldVae, WorldVaeConfig, WorldVaeMeta,
    write_world_vae_to_bytes,
};

fn class_names() -> Vec<String> {
    vec!["player".into(), "goal".into(), "hazard".into()]
}

fn perturb_zero_inits(model: &FoloOmniModel, seed: u64) {
    let mut rng = Rng::seed(seed);
    let _g = no_grad();
    for (name, p) in model.named_parameters() {
        if name.contains("spatial_proj.")
            || name.contains("cond_fc2.")
            || name.contains("out_conv.")
            || name.contains("film.proj.")
            || name.contains("fuse_out.")
            || name.ends_with(".gamma")
            || name.ends_with("cls.p3.out.bias")
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.2, &mut rng)).unwrap();
        }
    }
}

fn arena_space() -> ActionSpace {
    create_env("arena", EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() })
        .unwrap()
        .action_space()
}

fn arena_cfg(num_actions: usize) -> OmniModelConfig {
    OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, WorldActionConfig::Discrete { num_actions })
        .with_class_names(class_names())
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_o2o_head(true)
        .with_object_prior(true)
        .with_predictive_fusion(true)
}

fn arena_omni_bytes() -> Vec<u8> {
    static B: OnceLock<Vec<u8>> = OnceLock::new();
    B.get_or_init(|| {
        let space = arena_space();
        let cfg = arena_cfg(space.size());
        let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(11)).unwrap();
        perturb_zero_inits(&model, 113);
        write_omni_weights_to_bytes(
            &model,
            &OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap(),
            None,
        )
        .unwrap()
    })
    .clone()
}

fn latent_omni_and_vae_bytes() -> (Vec<u8>, Vec<u8>) {
    static P: OnceLock<(Vec<u8>, Vec<u8>)> = OnceLock::new();
    P.get_or_init(|| {
        let space = create_env(
            "arena",
            EnvConfig { resolution: [128, 128], continuous: Some(false), ..Default::default() },
        )
        .unwrap()
        .action_space();
        let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.8);
        let vae_bytes = write_world_vae_to_bytes(
            &WorldVae::new(vae_cfg.clone(), &mut Rng::seed(41)).unwrap(),
            &WorldVaeMeta::new(vae_cfg).unwrap(),
            None,
        )
        .unwrap();
        let cfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [128, 128],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: space.size() },
        )
        .with_class_names(class_names())
        .with_latent(4, 4)
        .with_reward_done(true);
        let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(43)).unwrap();
        perturb_zero_inits(&model, 47);
        let model_bytes = write_omni_weights_to_bytes(
            &model,
            &OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap(),
            None,
        )
        .unwrap();
        (model_bytes, vae_bytes)
    })
    .clone()
}

fn detector_only_bytes() -> Vec<u8> {
    static B: OnceLock<Vec<u8>> = OnceLock::new();
    B.get_or_init(|| {
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(3)).unwrap();
        m.set_classes(vec!["a".into(), "b".into()]).unwrap();
        let dir = TestDir::new("wasm-omni-detect-reject");
        let p = dir.join("det.folo");
        m.save(&p).unwrap();
        std::fs::read(&p).unwrap()
    })
    .clone()
}

fn pattern_rgba(w: u32, h: u32, offset: u32) -> Vec<u8> {
    (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                [
                    ((x * 7 + offset) % 256) as u8,
                    ((y * 11 + offset) % 256) as u8,
                    (((x + y) * 5 + offset) % 256) as u8,
                    ((x ^ y) % 251) as u8,
                ]
            })
        })
        .collect()
}

fn load_omni(bytes: &[u8], opts: OmniLoadOptions) -> OmniRuntime {
    pollster::block_on(OmniRuntime::load_from_bytes(bytes, opts)).unwrap()
}

fn load_cpu(bytes: &[u8]) -> OmniRuntime {
    load_omni(bytes, OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() })
}

fn build_policy_bytes(mcfg: &OmniModelConfig, space: &ActionSpace, sota: bool, seed: u64) -> Vec<u8> {
    let ac_cfg = if sota {
        OmniActorCriticConfig::sota_for_model(mcfg)
    } else {
        OmniActorCriticConfig::for_model(mcfg)
    }
    .with_hidden_dim(32)
    .with_num_layers(2);
    let ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(seed)).unwrap();
    write_omni_actor_critic_to_bytes(&ac, space, None).unwrap()
}

fn has_gpu() -> bool {
    matches!(folo_gpu::GpuContext::shared(), Ok(ctx) if ctx.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok())
}

fn cem_plan_opts(policy_guided: bool) -> OmniPlanOptions {
    OmniPlanOptions {
        world: WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Cem),
            horizon: Some(2),
            branches: Some(4),
            iterations: Some(1),
            elites: Some(2),
            ..Default::default()
        },
        policy_prior_fraction: policy_guided.then_some(0.5),
        fast_future_prior: policy_guided.then_some(true),
        fast_future_rl_features: policy_guided.then_some(true),
        ..Default::default()
    }
}

#[test]
fn omni_load_f32_f16_latent_and_rejects_malformed() {
    let bytes = arena_omni_bytes();
    let info = load_cpu(&bytes).info();
    assert_eq!(
        (
            info.backend,
            info.device.as_str(),
            info.precision,
            info.arch.as_str(),
            info.scale.as_str(),
            info.width,
            info.height,
            info.num_classes,
            info.context_len,
            info.memory_channels
        ),
        (Backend::Cpu, "cpu", WorldPrecision::F32, "folo-omni-tiny", "tiny", 32, 32, 3, 2, 8)
    );
    assert!(
        info.has_reward_done
            && info.has_iou_head
            && info.has_o2o
            && !info.latent_space
            && info.object_prior
            && info.predictive_fusion
            && info.supports_planning
    );

    let f16_cpu = load_omni(
        &bytes,
        OmniLoadOptions {
            backend: BackendChoice::Cpu,
            precision: WorldPrecisionChoice::F16,
            ..Default::default()
        },
    );
    assert!(f16_cpu.info().precision == WorldPrecision::F32 && f16_cpu.info().precision_fallback.is_some());

    // F16-exported container loads and detects cleanly.
    let (model, meta) = load_omni_weights_from_bytes(bytes.clone()).unwrap();
    let dir = TestDir::new("wasm-omni-f16");
    let p = dir.join("omni-f16.folo");
    export_omni_f16(&p, &model, &meta, None).unwrap();
    let rt_f16 = load_cpu(&std::fs::read(&p).unwrap());
    assert_eq!(
        pollster::block_on(rt_f16.detect_rgba(
            &pattern_rgba(32, 32, 5),
            32,
            32,
            DetectOptions { conf: 0.01, ..Default::default() }
        ))
        .unwrap()
        .width,
        32
    );

    // Malformed bytes & invalid options reject cleanly.
    for bad in [Vec::new(), b"not a folo file".to_vec(), bytes[..24].to_vec(), detector_only_bytes()] {
        assert!(
            pollster::block_on(OmniRuntime::load_from_bytes(
                &bad,
                OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() }
            ))
            .is_err()
        );
    }
    for bad_opts in [
        OmniLoadOptions { backend: BackendChoice::Cpu, denoise_steps: Some(0), ..Default::default() },
        OmniLoadOptions { backend: BackendChoice::Cpu, max_snapshots: Some(0), ..Default::default() },
    ] {
        assert!(pollster::block_on(OmniRuntime::load_from_bytes(&bytes, bad_opts)).is_err());
    }

    // Latent model requires paired vae_bytes; pixel model rejects vae_bytes.
    let (lat_bytes, vae_bytes) = latent_omni_and_vae_bytes();
    assert!(
        pollster::block_on(OmniRuntime::load_from_bytes(
            &lat_bytes,
            OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() }
        ))
        .is_err()
    );
    assert!(
        pollster::block_on(OmniRuntime::load_from_bytes(
            &bytes,
            OmniLoadOptions {
                backend: BackendChoice::Cpu,
                vae_bytes: Some(vae_bytes.clone()),
                ..Default::default()
            }
        ))
        .is_err()
    );
    let rt_lat = load_omni(
        &lat_bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, vae_bytes: Some(vae_bytes), ..Default::default() },
    );
    assert!(rt_lat.info().latent_space && rt_lat.info().width == 128);
    assert_eq!(rt_lat.reset_rgba(&pattern_rgba(128, 128, 3), 128, 128, 9).unwrap().rgba.len(), 128 * 128 * 4);
    assert_eq!(
        pollster::block_on(rt_lat.detect_rgba(
            &pattern_rgba(128, 128, 5),
            128,
            128,
            DetectOptions { conf: 0.01, ..Default::default() }
        ))
        .unwrap()
        .width,
        128
    );
    assert_eq!(
        pollster::block_on(rt_lat.step_async(WorldActionValue::Discrete(0), OmniStepOptions::default()))
            .unwrap()
            .rgba
            .len(),
        128 * 128 * 4
    );
    assert_eq!(
        pollster::block_on(rt_lat.detect_next_rgba(
            &pattern_rgba(128, 128, 11),
            128,
            128,
            Some(WorldActionValue::Discrete(0)),
            OmniTemporalOptions {
                conf: Some(0.01),
                use_predictive_fusion: Some(false),
                ..Default::default()
            }
        ))
        .unwrap()
        .frame_index,
        1
    );
}

#[test]
fn omni_detect_step_snapshots_and_temporal_parity() {
    let bytes = arena_omni_bytes();
    let rt = load_omni(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, max_snapshots: Some(3), ..Default::default() },
    );

    // Single-frame detect parity + resized scaling + invalid length.
    let rgba = pattern_rgba(32, 32, 17);
    let out = pollster::block_on(rt.detect_rgba(
        &rgba,
        32,
        32,
        DetectOptions { conf: 0.01, iou: 0.7, max_det: 100, ..Default::default() },
    ))
    .unwrap();
    let (ref_model, meta) = load_omni_weights_from_bytes(bytes.clone()).unwrap();
    let ref_dets = ref_model
        .detect_image(
            &rgba_to_image(&rgba, 32, 32).unwrap(),
            &NmsConfig { conf: 0.01, iou: 0.7, max_det: 100, ..Default::default() },
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .unwrap();
    assert_eq!(out.boxes.len(), ref_dets.len());
    for (g, w) in out.boxes.iter().zip(&ref_dets) {
        assert_eq!((g.class, g.name.as_str()), (w.class, class_names()[w.class as usize].as_str()));
        assert!(
            (g.score - w.score).abs() < 1e-6
                && (g.x1 - w.bbox.x1).abs() < 1e-5
                && (g.y2 - w.bbox.y2).abs() < 1e-5
        );
    }
    let resized = pollster::block_on(rt.detect_rgba(
        &pattern_rgba(64, 48, 17),
        64,
        48,
        DetectOptions { conf: 0.01, ..Default::default() },
    ))
    .unwrap();
    assert!(resized.boxes.iter().all(|b| b.x1 >= 0.0 && b.x2 <= 64.0 && b.y1 >= 0.0 && b.y2 <= 48.0));
    assert!(pollster::block_on(rt.detect_rgba(&[0u8; 16], 32, 32, DetectOptions::default())).is_err());

    // detect_next_rgba before reset fails cleanly.
    assert!(
        pollster::block_on(rt.detect_next_rgba(
            &pattern_rgba(32, 32, 1),
            32,
            32,
            None,
            OmniTemporalOptions::default()
        ))
        .is_err()
    );

    // Reset env + step_async parity + O(1) fork/restore determinism + eviction.
    let reset = rt.reset_env("arena", 42).unwrap();
    assert_eq!(
        (reset.width, reset.rgba.len(), reset.shadow_env.as_deref()),
        (32, 32 * 32 * 4, Some("arena"))
    );
    let mut ref_eng = OmniRolloutEngine::new(
        ref_model,
        SampleConfig::new(meta.default_solver, meta.default_denoise_steps),
        42,
    )
    .unwrap();
    ref_eng.reset_frames(&[rgba_to_image(&reset.rgba, 32, 32).unwrap()], Some(42)).unwrap();

    let snap = rt.fork_snapshot().unwrap();
    let step_opts = OmniStepOptions { conf: Some(0.01), ..Default::default() };
    let s1 = pollster::block_on(rt.step_async(WorldActionValue::Discrete(1), step_opts.clone())).unwrap();
    let s2 = pollster::block_on(rt.step_async(WorldActionValue::Discrete(2), step_opts.clone())).unwrap();
    let ref_s1 = ref_eng.step(&Action::Discrete(1)).unwrap();
    let ref_ant = ref_s1
        .anticipated_detections(
            ref_eng.omni_model(),
            &NmsConfig { conf: 0.01, ..Default::default() },
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .unwrap();
    assert_eq!(
        (s1.step, s2.step, s1.anticipated_detections.len(), s1.reward),
        (1, 2, ref_ant.len(), ref_s1.reward().unwrap())
    );
    assert!(s1.shadow_rgba.is_some() && s1.done_prob.is_some_and(|p| (0.0..=1.0).contains(&p)));

    rt.restore_snapshot(snap).unwrap();
    let r1 = pollster::block_on(rt.step_async(WorldActionValue::Discrete(1), step_opts.clone())).unwrap();
    let r2 = pollster::block_on(rt.step_async(WorldActionValue::Discrete(2), step_opts)).unwrap();
    assert_eq!(
        (&r1.rgba, &r1.shadow_rgba, r1.reward, r1.done, &r1.anticipated_detections),
        (&s1.rgba, &s1.shadow_rgba, s1.reward, s1.done, &s1.anticipated_detections)
    );
    assert_eq!((&r2.rgba, &r2.shadow_rgba), (&s2.rgba, &s2.shadow_rgba));

    let (_h2, _h3, h4) =
        (rt.fork_snapshot().unwrap(), rt.fork_snapshot().unwrap(), rt.fork_snapshot().unwrap());
    assert_eq!((rt.snapshot_count(), MAX_OMNI_SNAPSHOTS), (3, 64));
    assert!(rt.restore_snapshot(snap).is_err() && rt.restore_snapshot(h4).is_ok());
    rt.drop_snapshot(h4);
    assert_eq!(rt.snapshot_count(), 2);

    // Resized reset_rgba stays in output coordinate space and clears shadow_env.
    let rr = rt.reset_rgba(&pattern_rgba(64, 64, 23), 64, 64, 42).unwrap();
    assert_eq!((rr.width, rr.height, rr.shadow_env), (32, 32, None));
    assert!(
        rr.detections
            .iter()
            .chain(&rr.anticipated_detections)
            .all(|b| b.x1 >= 0.0 && b.x2 <= 32.0 && b.y1 >= 0.0 && b.y2 <= 32.0)
    );
    let rr2 = rt.reset_rgba(&rr.rgba, 32, 32, 42).unwrap();
    assert_eq!((rr.detections, rr.anticipated_detections), (rr2.detections, rr2.anticipated_detections));
    assert!(
        pollster::block_on(rt.step_async(WorldActionValue::Discrete(0), OmniStepOptions::default()))
            .unwrap()
            .shadow_rgba
            .is_none()
    );

    // Streaming temporal detection parity + sample config override non-persistence.
    let ref_rt = load_cpu(&bytes);
    let r_env = rt.reset_env("arena", 42).unwrap();
    ref_rt.reset_env("arena", 42).unwrap();
    let (f1, f2) = (pattern_rgba(32, 32, 13), pattern_rgba(32, 32, 29));
    let t1 = pollster::block_on(rt.detect_next_rgba(
        &f1,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions { conf: Some(0.01), use_predictive_fusion: Some(true), ..Default::default() },
    ))
    .unwrap();
    let t2 = pollster::block_on(rt.detect_next_rgba(
        &f2,
        32,
        32,
        None,
        OmniTemporalOptions { conf: Some(0.01), use_predictive_fusion: Some(false), ..Default::default() },
    ))
    .unwrap();
    assert_eq!((t1.frame_index, t1.used_prior, t2.frame_index, t2.used_prior), (1, true, 2, false));

    let nms = NmsConfig { conf: 0.01, ..Default::default() };
    let mut ref_temp = TemporalDetectEngine::new(
        load_omni_weights_from_bytes(bytes).unwrap().0,
        nms.clone(),
        DEFAULT_IOU_FUSION_ALPHA,
    )
    .unwrap();
    ref_temp.reset(&rgba_to_image(&r_env.rgba, 32, 32).unwrap(), 42).unwrap();
    ref_temp.set_nms_config(nms);
    ref_temp.set_use_predictive_fusion(true);
    let rt1 = ref_temp.detect_next(&rgba_to_image(&f1, 32, 32).unwrap(), Some(&Action::Discrete(1))).unwrap();
    ref_temp.set_use_predictive_fusion(false);
    let rt2 = ref_temp.detect_next(&rgba_to_image(&f2, 32, 32).unwrap(), None).unwrap();
    assert_eq!(
        (t1.detections.len(), t1.anticipated_detections.len(), t1.reward, t2.detections.len()),
        (rt1.detections.len(), rt1.anticipated_detections.len(), rt1.reward, rt2.detections.len())
    );

    // Heun/3 override must not persist on success OR error.
    rt.reset_env("arena", 42).unwrap();
    let heun = pollster::block_on(rt.detect_next_rgba(
        &f1,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions {
            conf: Some(0.01),
            solver: Some(OdeSolver::Heun),
            denoise_steps: Some(3),
            ..Default::default()
        },
    ))
    .unwrap();
    assert!(
        heun.reward != t1.reward
            || heun.done_prob != t1.done_prob
            || heun.anticipated_detections != t1.anticipated_detections
    );
    rt.reset_env("arena", 42).unwrap();
    let a1 = pollster::block_on(rt.detect_next_rgba(
        &f1,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    let b1 = pollster::block_on(ref_rt.detect_next_rgba(
        &f1,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    assert_eq!((a1.detections, a1.reward, a1.done_prob), (b1.detections, b1.reward, b1.done_prob));
    assert!(
        pollster::block_on(rt.detect_next_rgba(
            &f2,
            32,
            32,
            Some(WorldActionValue::Discrete(999)),
            OmniTemporalOptions {
                conf: Some(0.01),
                solver: Some(OdeSolver::Heun),
                denoise_steps: Some(3),
                ..Default::default()
            }
        ))
        .is_err()
    );
    let a2 = pollster::block_on(rt.detect_next_rgba(
        &f2,
        32,
        32,
        Some(WorldActionValue::Discrete(0)),
        OmniTemporalOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    let b2 = pollster::block_on(ref_rt.detect_next_rgba(
        &f2,
        32,
        32,
        Some(WorldActionValue::Discrete(0)),
        OmniTemporalOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    assert_eq!((a2.detections, a2.reward, a2.done_prob), (b2.detections, b2.reward, b2.done_prob));
}

#[test]
fn omni_objectives_continuous_and_gpu_parity() {
    let bytes = arena_omni_bytes();
    let rt = load_cpu(&bytes);
    rt.reset_env("arena", 42).unwrap();

    for (idx, objectives) in [
        vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
        vec![
            OmniPlanObjective::Approach {
                actor_class: "player".into(),
                target_class: "goal".into(),
                weight: 1.5,
            },
            OmniPlanObjective::Avoid {
                actor_class: "player".into(),
                hazard_class: "hazard".into(),
                min_dist_norm: 0.2,
                penalty: 2.0,
            },
        ],
        vec![
            OmniPlanObjective::AlignAxis {
                actor_class: "player".into(),
                target_class: "goal".into(),
                axis: OmniAxis::X,
                weight: 1.0,
            },
            OmniPlanObjective::KeepVisible { class_name: "goal".into(), bonus: 0.5 },
        ],
    ]
    .into_iter()
    .enumerate()
    {
        let out = pollster::block_on(rt.plan_and_step(OmniPlanOptions {
            world: WorldPlanOptions {
                strategy: Some(WorldPlanStrategy::Beam),
                horizon: Some(2),
                beam_width: Some(1),
                denoise_steps: Some(1),
                solver: Some(OdeSolver::Euler),
                ..Default::default()
            },
            objectives: Some(objectives),
            conf: Some(0.05),
            ..Default::default()
        }))
        .unwrap();
        assert_eq!(
            (out.plan.strategy, out.plan.action_sequence.len(), out.step.step),
            (WorldPlanStrategy::Beam, 2, (idx + 1) as u64)
        );
        assert!(out.step.shadow_rgba.is_some());
    }

    // Also verify `serde_json::from_value` (used by JS bindings) with flattened aliases and explicit nulls.
    let via_val: OmniPlanOptions = serde_json::from_value(serde_json::json!({
        "strategy": "cem",
        "numSamples": 8,
        "numElites": 2,
        "valueWeight": null,
        "policyPriorFraction": null
    }))
    .unwrap();
    assert_eq!(
        (via_val.world.strategy, via_val.world.branches, via_val.world.elites, via_val.value_weight),
        (Some(WorldPlanStrategy::Cem), Some(8), Some(2), None)
    );
    // camelCase JSON deserialization of OmniPlanOptions (objectives + wave-2 policy fields).
    let parsed: OmniPlanOptions = serde_json::from_str(
        r#"{"strategy":"beam","horizon":3,"beamWidth":2,"valueWeight":0.75,"policyPriorFraction":0.35,"policyPriorWeight":0.2,"fastFuturePrior":true,"fastFutureRlFeatures":true,"objectives":[{"kind":"neuralReward","weight":0.5},{"kind":"approach","actorClass":"player","targetClass":"goal"},{"kind":"avoid","actorClass":"player","hazardClass":"hazard","minDistNorm":0.25,"penalty":3.0},{"kind":"alignAxis","actorClass":"player","targetClass":"goal","axis":"y"},{"kind":"keepVisible","className":"goal","bonus":0.75}]}"#,
    ).unwrap();
    assert_eq!(
        (
            parsed.world.strategy,
            parsed.world.horizon,
            parsed.world.beam_width,
            parsed.objectives.as_ref().map(Vec::len),
            parsed.value_weight,
            parsed.policy_prior_fraction,
            parsed.policy_prior_weight,
            parsed.fast_future_prior,
            parsed.fast_future_rl_features
        ),
        (
            Some(WorldPlanStrategy::Beam),
            Some(3),
            Some(2),
            Some(5),
            Some(0.75),
            Some(0.35),
            Some(0.2),
            Some(true),
            Some(true)
        )
    );

    // Continuous (`drive`) step, temporal, and CEM plan_and_step.
    let dspace =
        create_env("drive", EnvConfig { resolution: [32, 32], continuous: Some(true), ..Default::default() })
            .unwrap()
            .action_space();
    let dim = dspace.size();
    let dcfg =
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, WorldActionConfig::Continuous { dim })
            .with_class_names(class_names())
            .with_reward_done(true)
            .with_predictive_fusion(true);
    let dmodel = FoloOmniModel::new(dcfg.clone(), &mut Rng::seed(71)).unwrap();
    perturb_zero_inits(&dmodel, 73);
    let crt = load_cpu(
        &write_omni_weights_to_bytes(
            &dmodel,
            &OmniWeightsMeta::new(dcfg, OdeSolver::Euler, 1, Some(dspace)).unwrap(),
            None,
        )
        .unwrap(),
    );
    assert_eq!(crt.reset_env("drive", 7).unwrap().shadow_env.as_deref(), Some("drive"));
    let act = WorldActionValue::Continuous(vec![0.1; dim]);
    assert!(
        pollster::block_on(crt.step_async(act.clone(), OmniStepOptions::default()))
            .unwrap()
            .shadow_rgba
            .is_some()
    );
    assert_eq!(
        pollster::block_on(crt.detect_next_rgba(
            &pattern_rgba(32, 32, 5),
            32,
            32,
            Some(act),
            OmniTemporalOptions { conf: Some(0.05), ..Default::default() }
        ))
        .unwrap()
        .frame_index,
        1
    );
    let cps = pollster::block_on(crt.plan_and_step(cem_plan_opts(false))).unwrap();
    assert!(matches!(cps.plan.action, WorldActionValue::Continuous(ref v) if v.len() == dim));

    if !has_gpu() {
        return;
    }
    let cpu = load_cpu(&bytes);
    let gpu = load_omni(&bytes, OmniLoadOptions { backend: BackendChoice::Webgpu, ..Default::default() });
    assert_eq!((gpu.backend(), gpu.info().supports_planning), (Backend::Webgpu, true));
    let img = pattern_rgba(32, 32, 17);
    let (dc, dg) = (
        pollster::block_on(cpu.detect_rgba(&img, 32, 32, DetectOptions { conf: 0.01, ..Default::default() }))
            .unwrap(),
        pollster::block_on(gpu.detect_rgba(&img, 32, 32, DetectOptions { conf: 0.01, ..Default::default() }))
            .unwrap(),
    );
    assert_eq!(dg.boxes.len(), dc.boxes.len());
    for (g, c) in dg.boxes.iter().zip(&dc.boxes) {
        assert_eq!(g.class, c.class);
        assert!((g.score - c.score).abs() < 1e-2 && (g.x1 - c.x1).abs() < 0.5 && (g.y2 - c.y2).abs() < 0.5);
    }

    assert_eq!(cpu.reset_env("arena", 42).unwrap().rgba, gpu.reset_env("arena", 42).unwrap().rgba);
    let snap = gpu.fork_snapshot().unwrap();
    let so = OmniStepOptions { conf: Some(0.01), ..Default::default() };
    let (sc, sg) = (
        pollster::block_on(cpu.step_async(WorldActionValue::Discrete(1), so.clone())).unwrap(),
        pollster::block_on(gpu.step_async(WorldActionValue::Discrete(1), so.clone())).unwrap(),
    );
    assert!(sg.rgba.iter().zip(&sc.rgba).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0) <= 2);
    assert!(
        (sg.reward.unwrap() - sc.reward.unwrap()).abs() < 1e-2
            && (sg.done_prob.unwrap() - sc.done_prob.unwrap()).abs() < 1e-2
            && sg.done == sc.done
            && sg.anticipated_detections.len() == sc.anticipated_detections.len()
    );
    gpu.restore_snapshot(snap).unwrap();
    assert_eq!(pollster::block_on(gpu.step_async(WorldActionValue::Discrete(1), so)).unwrap().rgba, sg.rgba);

    for (f, act, fuse) in [
        (pattern_rgba(32, 32, 21), Some(WorldActionValue::Discrete(1)), true),
        (pattern_rgba(32, 32, 35), None, false),
    ] {
        let to =
            OmniTemporalOptions { conf: Some(0.01), use_predictive_fusion: Some(fuse), ..Default::default() };
        let (tc, tg) = (
            pollster::block_on(cpu.detect_next_rgba(&f, 32, 32, act.clone(), to.clone())).unwrap(),
            pollster::block_on(gpu.detect_next_rgba(&f, 32, 32, act, to)).unwrap(),
        );
        assert_eq!((tg.used_prior, tg.detections.len()), (fuse, tc.detections.len()));
        assert!(
            (tg.reward.unwrap() - tc.reward.unwrap()).abs() < 1e-2
                && (tg.done_prob.unwrap() - tc.done_prob.unwrap()).abs() < 1e-2
        );
    }
    assert_eq!(
        pollster::block_on(gpu.plan_and_step(OmniPlanOptions {
            world: WorldPlanOptions {
                strategy: Some(WorldPlanStrategy::Beam),
                horizon: Some(2),
                beam_width: Some(1),
                denoise_steps: Some(1),
                ..Default::default()
            },
            objectives: Some(vec![OmniPlanObjective::Approach {
                actor_class: "player".into(),
                target_class: "goal".into(),
                weight: 1.0
            }]),
            ..Default::default()
        }))
        .unwrap()
        .step
        .rgba
        .len(),
        32 * 32 * 4
    );
}

#[test]
fn omni_v1_v2_policy_lifecycle_isolation_and_continuous_bounds() {
    let bytes = arena_omni_bytes();
    let space = arena_space();
    let mcfg = arena_cfg(space.size());
    let v1_bytes = build_policy_bytes(&mcfg, &space, false, 901);
    let v2_bytes = build_policy_bytes(&mcfg, &space, true, 902);

    let rt = load_cpu(&bytes);
    rt.reset_env("arena", 42).unwrap();
    assert!(rt.select_policy_action(true, 7).unwrap_err().contains("no omni-rl policy"));

    // Prime cached planner before policy attach, then attach v1, verify JSON + plan_and_step, hot-swap v2, detach.
    assert!(
        matches!(pollster::block_on(rt.plan(cem_plan_opts(true))).unwrap().best_action(), Action::Discrete(i) if (i as usize) < space.size())
    );
    let m1 = rt.load_policy_from_bytes(&v1_bytes).unwrap();
    assert_eq!(
        (m1.spec, m1.config.feature_mode, m1.config.use_q_critic, m1.config.twohot.num_bins),
        (1, OmniRlFeatureMode::LegacyPool, false, 255)
    );
    let j1 = serde_json::to_value(OmniPolicyInfo::from(&m1)).unwrap();
    assert_eq!(
        (&j1["family"], &j1["featureMode"], &j1["useQCritic"], &j1["twohotBins"]),
        (
            &serde_json::json!("folo-omni-rl"),
            &serde_json::json!("legacy_pool"),
            &serde_json::json!(false),
            &serde_json::json!(255)
        )
    );
    assert!(
        matches!(rt.select_policy_action(true, 7).unwrap(), Action::Discrete(i) if (i as usize) < space.size())
    );
    assert!(
        matches!(rt.select_policy_action(false, 13).unwrap(), Action::Discrete(i) if (i as usize) < space.size())
    );
    assert_eq!(pollster::block_on(rt.plan_and_step(cem_plan_opts(true))).unwrap().step.step, 1);

    let m2 = rt.load_policy_from_bytes(&v2_bytes).unwrap();
    assert_eq!(
        (m2.config.feature_mode, m2.config.simnorm_groups, m2.config.use_q_critic, m2.config.twohot.num_bins),
        (OmniRlFeatureMode::GeoSpatial, 8, true, 65)
    );
    let baseline_act = rt.select_policy_action(true, 7).unwrap();

    // Policy load errors never clobber active policy.
    let mut wrong_feat_cfg = mcfg.clone();
    wrong_feat_cfg.memory_channels = 0;
    let renamed = ActionSpace::Discrete { names: (0..space.size()).map(|i| format!("r{i}")).collect() };
    let wrong_cnt_space = ActionSpace::Discrete { names: vec!["x0".into(), "x1".into()] };
    for bad in [
        Vec::new(),
        b"not a folo file".to_vec(),
        v2_bytes[..32.min(v2_bytes.len())].to_vec(),
        detector_only_bytes(),
        bytes,
        build_policy_bytes(&wrong_feat_cfg, &space, true, 903),
        build_policy_bytes(&mcfg, &renamed, true, 904),
        build_policy_bytes(&arena_cfg(2), &wrong_cnt_space, true, 905),
    ] {
        assert!(rt.load_policy_from_bytes(&bad).is_err());
        assert!(rt.has_policy() && rt.select_policy_action(true, 7).unwrap() == baseline_act);
    }

    assert!(
        matches!(pollster::block_on(rt.plan(cem_plan_opts(true))).unwrap().best_action(), Action::Discrete(i) if (i as usize) < space.size())
    );
    rt.clear_policy();
    assert!(!rt.has_policy() && rt.select_policy_action(true, 7).is_err());
    assert!(
        matches!(pollster::block_on(rt.plan(cem_plan_opts(true))).unwrap().best_action(), Action::Discrete(i) if (i as usize) < space.size())
    );

    // Continuous custom bounds preservation when model omits action_space, rejection when named mismatches,
    // and atomic snapshot restore rejection on shadow_env conflict.
    let cmcfg =
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, WorldActionConfig::Continuous { dim: 2 })
            .with_class_names(class_names())
            .with_reward_done(true)
            .with_object_prior(true);
    let cmodel = FoloOmniModel::new(cmcfg.clone(), &mut Rng::seed(920)).unwrap();
    perturb_zero_inits(&cmodel, 921);
    let unnamed_bytes = write_omni_weights_to_bytes(
        &cmodel,
        &OmniWeightsMeta::new(cmcfg.clone(), OdeSolver::Euler, 1, None).unwrap(),
        None,
    )
    .unwrap();
    let custom_space = ActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![2.0, -5.0],
        high: vec![4.0, -2.0],
    };
    let policy_bytes = build_policy_bytes(&cmcfg, &custom_space, true, 922);

    let crt = load_cpu(&unnamed_bytes);
    crt.reset_rgba(&pattern_rgba(32, 32, 3), 32, 32, 11).unwrap();
    assert!(
        matches!(pollster::block_on(crt.plan(cem_plan_opts(false))).unwrap().best_action(), Action::Continuous(v) if v.iter().all(|x| (-1.0..=1.0).contains(x)))
    );
    crt.load_policy_from_bytes(&policy_bytes).unwrap();
    assert_eq!(crt.info().action_space, custom_space);
    let in_custom = |a: Action| matches!(a, Action::Continuous(v) if (2.0..=4.0).contains(&v[0]) && (-5.0..=-2.0).contains(&v[1]));
    assert!(
        in_custom(crt.select_policy_action(true, 7).unwrap())
            && in_custom(crt.select_policy_action(false, 19).unwrap())
    );
    assert!(in_custom(pollster::block_on(crt.plan(cem_plan_opts(true))).unwrap().best_action()));
    crt.clear_policy();
    assert!(
        matches!(pollster::block_on(crt.plan(cem_plan_opts(false))).unwrap().best_action(), Action::Continuous(v) if v.iter().all(|x| (-1.0..=1.0).contains(x)))
    );

    let unit_space = ActionSpace::Continuous {
        dim: 2,
        names: vec!["steer".into(), "throttle".into()],
        low: vec![-1.0, -1.0],
        high: vec![1.0, 1.0],
    };
    let named_rt = load_cpu(
        &write_omni_weights_to_bytes(
            &cmodel,
            &OmniWeightsMeta::new(cmcfg, OdeSolver::Euler, 1, Some(unit_space)).unwrap(),
            None,
        )
        .unwrap(),
    );
    assert!(
        named_rt.load_policy_from_bytes(&policy_bytes).unwrap_err().contains("action space")
            && !named_rt.has_policy()
    );

    crt.reset_env("drive", 7).unwrap();
    let drive_snap = crt.fork_snapshot().unwrap();
    crt.reset_rgba(&vec![96u8; 32 * 32 * 4], 32, 32, 9).unwrap();
    crt.load_policy_from_bytes(&policy_bytes).unwrap();
    assert!(crt.restore_snapshot(drive_snap).unwrap_err().contains("action space"));
    assert!(
        crt.info().shadow_env.is_none()
            && crt.has_policy()
            && in_custom(crt.select_policy_action(true, 11).unwrap())
    );
    crt.clear_policy();
    crt.restore_snapshot(drive_snap).unwrap();
    assert_eq!(crt.info().shadow_env.as_deref(), Some("drive"));
}
