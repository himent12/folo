//! Native integration tests for `folo-wasm`'s [`OmniRuntime`]: pixel-space & paired `WorldVae`
//! loading (including F16 exports), `detect_rgba`, `reset_env` / `reset_rgba` + `step_async` +
//! O(1) snapshots, streaming `detect_next_rgba` (`use_predictive_fusion`), aspect-preserving
//! `FrameFitMode::Letterbox`, action-free passive `anticipate_passive_async`, Object-Aware MPC
//! `plan_and_step` across all objectives, GPU async parity, and v1/v2 `omni-rl` policy lifecycle.

#[macro_use]
#[path = "../common/mod.rs"]
mod common;
mod letterbox_passive;
mod policy;

use std::sync::OnceLock;

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};
use folo_omni::{
    FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig, OmniRolloutEngine, OmniScale,
    OmniWeightsMeta, TemporalDetectEngine, export_omni_f16, load_omni_weights_from_bytes,
    write_omni_actor_critic_to_bytes, write_omni_weights_to_bytes,
};
use folo_test_support::TestDir;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{
    Backend, BackendChoice, DetectOptions, FrameFitMode, MAX_OMNI_SNAPSHOTS, OmniAnticipateOptions,
    OmniAnticipateOutput, OmniDetectOutput, OmniLoadOptions, OmniPlanAndStepOutput, OmniPlanOptions,
    OmniRuntime, OmniStepOptions, OmniStepOutput, OmniTemporalOptions, OmniTemporalOutput, WorldActionValue,
    WorldPlanResult, WorldPlanStrategy, WorldPrecision,
};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldVaeConfig};

pub(crate) use common::{
    assert_boxes_close_ordered, assert_boxes_valid_in_bounds, assert_opt_f32_close, assert_rgba_close,
    block_on, build_vae_bytes, detector_only_bytes, env_space, fill_named, from_json, has_gpu, pattern_rgba,
    perturb_named, rgb_to_rgba,
};

pub(crate) fn class_names() -> Vec<String> {
    vec!["player".into(), "goal".into(), "hazard".into()]
}

pub(crate) fn perturb_zero_inits(model: &FoloOmniModel, seed: u64) {
    perturb_named(
        model,
        seed,
        0.2,
        &["spatial_proj.", "cond_fc2.", "out_conv.", "film.proj.", "fuse_out.", ".gamma", "cls.p3.out.bias"],
    );
}

pub(crate) fn arena_space() -> ActionSpace {
    env_space("arena", [32, 32], false)
}

pub(crate) fn arena_cfg(num_actions: usize) -> OmniModelConfig {
    OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, WorldActionConfig::Discrete { num_actions })
        .with_class_names(class_names())
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_iou_head(true)
        .with_o2o_head(true)
        .with_object_prior(true)
        .with_predictive_fusion(true)
}

pub(crate) fn encode_omni(
    model: &FoloOmniModel,
    cfg: OmniModelConfig,
    space: Option<ActionSpace>,
) -> Vec<u8> {
    write_omni_weights_to_bytes(model, &OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, space).unwrap(), None)
        .unwrap()
}

pub(crate) fn build_omni(cfg: OmniModelConfig, space: ActionSpace, seed: u64, perturb_seed: u64) -> Vec<u8> {
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(seed)).unwrap();
    perturb_zero_inits(&model, perturb_seed);
    encode_omni(&model, cfg, Some(space))
}

cached_bytes!(pub(crate) arena_omni_bytes, {
    let space = arena_space();
    build_omni(arena_cfg(space.size()), space, 11, 113)
});

cached_bytes!(pub(crate) drive_omni_bytes, {
    let space = env_space("drive", [32, 32], true);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        3,
        2,
        WorldActionConfig::Continuous { dim: space.size() },
    )
    .with_class_names(class_names())
    .with_reward_done(true)
    .with_predictive_fusion(true);
    build_omni(cfg, space, 71, 73)
});

cached_bytes!(unnamed_omni_bytes, {
    let space = arena_space();
    build_omni(arena_cfg(space.size()).with_class_names(Vec::new()), space, 11, 113)
});

pub(crate) fn latent_omni_and_vae_bytes() -> (Vec<u8>, Vec<u8>) {
    static P: OnceLock<(Vec<u8>, Vec<u8>)> = OnceLock::new();
    P.get_or_init(|| {
        let space = env_space("arena", [128, 128], false);
        let vae_bytes = build_vae_bytes(
            WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.8),
            41,
        );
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
        (build_omni(cfg, space, 43, 47), vae_bytes)
    })
    .clone()
}

pub(crate) fn load_omni(bytes: &[u8], opts: OmniLoadOptions) -> OmniRuntime {
    block_on(OmniRuntime::load_from_bytes(bytes, opts)).unwrap()
}

pub(crate) fn load_cpu(bytes: &[u8]) -> OmniRuntime {
    load_omni(bytes, OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() })
}

pub(crate) fn load_gpu(bytes: &[u8]) -> OmniRuntime {
    load_omni(bytes, OmniLoadOptions { backend: BackendChoice::Webgpu, ..Default::default() })
}

pub(crate) fn detect_rt(
    rt: &OmniRuntime,
    rgba: &[u8],
    w: u32,
    h: u32,
    opts: DetectOptions,
) -> OmniDetectOutput {
    block_on(rt.detect_rgba(rgba, w, h, opts)).unwrap()
}

pub(crate) fn step_rt(rt: &OmniRuntime, act: WorldActionValue, opts: OmniStepOptions) -> OmniStepOutput {
    block_on(rt.step_async(act, opts)).unwrap()
}

pub(crate) fn detect_next_rt(
    rt: &OmniRuntime,
    rgba: &[u8],
    w: u32,
    h: u32,
    act: Option<WorldActionValue>,
    opts: OmniTemporalOptions,
) -> OmniTemporalOutput {
    block_on(rt.detect_next_rgba(rgba, w, h, act, opts)).unwrap()
}

pub(crate) fn anticipate_rt(
    rt: &OmniRuntime,
    horizon: usize,
    opts: OmniAnticipateOptions,
) -> OmniAnticipateOutput {
    block_on(rt.anticipate_passive_async(horizon, opts)).unwrap()
}

pub(crate) fn plan_rt(rt: &OmniRuntime, opts: OmniPlanOptions) -> WorldPlanResult {
    block_on(rt.plan(opts)).unwrap()
}

pub(crate) fn plan_step_rt(rt: &OmniRuntime, opts: OmniPlanOptions) -> OmniPlanAndStepOutput {
    block_on(rt.plan_and_step(opts)).unwrap()
}

pub(crate) fn ref_temporal(
    bytes: &[u8],
    init_rgba: &[u8],
    nms: NmsConfig,
    seed: u64,
) -> TemporalDetectEngine<FoloOmniModel> {
    let mut eng = TemporalDetectEngine::new(
        load_omni_weights_from_bytes(bytes.to_vec()).unwrap().0,
        nms,
        DEFAULT_IOU_FUSION_ALPHA,
    )
    .unwrap();
    eng.reset(&rgba_to_image(init_rgba, 32, 32).unwrap(), seed).unwrap();
    eng
}

pub(crate) fn temporal_opts(conf: f32, fuse: bool, fit_mode: FrameFitMode) -> OmniTemporalOptions {
    OmniTemporalOptions {
        conf: Some(conf),
        use_predictive_fusion: Some(fuse),
        fit_mode,
        ..Default::default()
    }
}

pub(crate) fn build_policy_bytes(
    mcfg: &OmniModelConfig,
    space: &ActionSpace,
    sota: bool,
    seed: u64,
) -> Vec<u8> {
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

pub(crate) fn cem_plan_opts(policy_guided: bool) -> OmniPlanOptions {
    from_json(if policy_guided {
        r#"{"strategy":"cem","horizon":2,"branches":4,"iterations":1,"elites":2,"policyPriorFraction":0.5,"fastFuturePrior":true,"fastFutureRlFeatures":true}"#
    } else {
        r#"{"strategy":"cem","horizon":2,"branches":4,"iterations":1,"elites":2}"#
    })
}

#[test]
fn omni_load_f32_f16_latent_and_rejects_malformed() {
    let bytes = arena_omni_bytes();
    let i = load_cpu(&bytes).info();
    assert_eq!(
        (i.backend, i.device.as_str(), i.precision, i.arch.as_str(), i.scale.as_str()),
        (Backend::Cpu, "cpu", WorldPrecision::F32, "folo-omni-tiny", "tiny")
    );
    assert_eq!((i.width, i.height, i.num_classes, i.context_len, i.memory_channels), (32, 32, 3, 2, 8));
    assert!(
        i.has_reward_done
            && i.has_iou_head
            && i.has_o2o
            && !i.latent_space
            && i.object_prior
            && i.predictive_fusion
            && i.supports_planning
    );

    let f16_cpu = load_omni(&bytes, from_json(r#"{"backend":"cpu","precision":"f16"}"#));
    assert!(f16_cpu.info().precision == WorldPrecision::F32 && f16_cpu.info().precision_fallback.is_some());

    // F16-exported container loads and detects cleanly.
    let (model, meta) = load_omni_weights_from_bytes(bytes.clone()).unwrap();
    let dir = TestDir::new("wasm-omni-f16");
    let p = dir.join("omni-f16.folo");
    export_omni_f16(&p, &model, &meta, None).unwrap();
    let rt_f16 = load_cpu(&std::fs::read(&p).unwrap());
    let det_opts: DetectOptions = from_json(r#"{"conf":0.01}"#);
    assert_eq!(detect_rt(&rt_f16, &pattern_rgba(32, 32, 5), 32, 32, det_opts.clone()).width, 32);

    // Malformed bytes & invalid options reject cleanly.
    let cpu_opts: OmniLoadOptions = from_json(r#"{"backend":"cpu"}"#);
    for bad in [Vec::new(), b"not a folo file".to_vec(), bytes[..24].to_vec(), detector_only_bytes()] {
        assert!(block_on(OmniRuntime::load_from_bytes(&bad, cpu_opts.clone())).is_err());
    }
    for j in [r#"{"backend":"cpu","denoiseSteps":0}"#, r#"{"backend":"cpu","maxSnapshots":0}"#] {
        assert!(block_on(OmniRuntime::load_from_bytes(&bytes, from_json(j))).is_err());
    }

    // Latent model requires paired vae_bytes; pixel model rejects vae_bytes.
    let (lat_bytes, vae_bytes) = latent_omni_and_vae_bytes();
    assert!(block_on(OmniRuntime::load_from_bytes(&lat_bytes, cpu_opts.clone())).is_err());
    let with_vae = |v| OmniLoadOptions { vae_bytes: Some(v), ..cpu_opts.clone() };
    assert!(block_on(OmniRuntime::load_from_bytes(&bytes, with_vae(vae_bytes.clone()))).is_err());
    let rt_lat = load_omni(&lat_bytes, with_vae(vae_bytes));
    assert!(rt_lat.info().latent_space && rt_lat.info().width == 128);
    assert_eq!(rt_lat.reset_rgba(&pattern_rgba(128, 128, 3), 128, 128, 9).unwrap().rgba.len(), 128 * 128 * 4);
    assert_eq!(detect_rt(&rt_lat, &pattern_rgba(128, 128, 5), 128, 128, det_opts).width, 128);
    assert_eq!(
        step_rt(&rt_lat, WorldActionValue::Discrete(0), OmniStepOptions::default()).rgba.len(),
        128 * 128 * 4
    );
    let lat_t = detect_next_rt(
        &rt_lat,
        &pattern_rgba(128, 128, 11),
        128,
        128,
        Some(WorldActionValue::Discrete(0)),
        temporal_opts(0.01, false, FrameFitMode::Stretch),
    );
    assert_eq!(lat_t.frame_index, 1);
}

#[test]
fn omni_detect_step_snapshots_and_temporal_parity() {
    let bytes = arena_omni_bytes();
    let rt = load_omni(&bytes, from_json(r#"{"backend":"cpu","maxSnapshots":3}"#));

    // Single-frame detect parity + resized scaling + invalid length.
    let rgba = pattern_rgba(32, 32, 17);
    let out = detect_rt(&rt, &rgba, 32, 32, from_json(r#"{"conf":0.01,"iou":0.7,"maxDet":100}"#));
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
    let class = out.boxes[0].class;
    let one = format!(r#"{{"conf":0.01,"iou":0.7,"classes":[{class}],"agnosticNms":true}}"#);
    let one = detect_rt(&rt, &rgba, 32, 32, from_json(&one)).boxes;
    assert!(one[0] == out.boxes[0] && one.iter().all(|b| b.class == class));
    assert!(block_on(rt.detect_rgba(&rgba, 32, 32, from_json(r#"{"classes":["nothing"]}"#))).is_err());
    assert_boxes_valid_in_bounds(
        &detect_rt(&rt, &pattern_rgba(64, 48, 17), 64, 48, from_json(r#"{"conf":0.01}"#)).boxes,
        64,
        48,
    );
    assert!(block_on(rt.detect_rgba(&[0u8; 16], 32, 32, DetectOptions::default())).is_err());
    assert!(
        block_on(rt.detect_next_rgba(&pattern_rgba(32, 32, 1), 32, 32, None, OmniTemporalOptions::default()))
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
    let step_opts: OmniStepOptions = from_json(r#"{"conf":0.01}"#);
    let s1 = step_rt(&rt, WorldActionValue::Discrete(1), step_opts.clone());
    let s2 = step_rt(&rt, WorldActionValue::Discrete(2), step_opts.clone());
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
    let r1 = step_rt(&rt, WorldActionValue::Discrete(1), step_opts.clone());
    let r2 = step_rt(&rt, WorldActionValue::Discrete(2), step_opts);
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
    assert_boxes_valid_in_bounds(&rr.detections, 32, 32);
    assert_boxes_valid_in_bounds(&rr.anticipated_detections, 32, 32);
    let rr2 = rt.reset_rgba(&rr.rgba, 32, 32, 42).unwrap();
    assert_eq!((rr.detections, rr.anticipated_detections), (rr2.detections, rr2.anticipated_detections));
    assert!(step_rt(&rt, WorldActionValue::Discrete(0), OmniStepOptions::default()).shadow_rgba.is_none());

    // Streaming temporal detection parity + sample config override non-persistence.
    let dn = |r: &OmniRuntime, f: &[u8], a, o| detect_next_rt(r, f, 32, 32, a, o);
    let ref_rt = load_cpu(&bytes);
    let r_env = rt.reset_env("arena", 42).unwrap();
    ref_rt.reset_env("arena", 42).unwrap();
    let (f1, f2) = (pattern_rgba(32, 32, 13), pattern_rgba(32, 32, 29));
    let t1 =
        dn(&rt, &f1, Some(WorldActionValue::Discrete(1)), temporal_opts(0.01, true, FrameFitMode::Stretch));
    let t2 = dn(&rt, &f2, None, temporal_opts(0.01, false, FrameFitMode::Stretch));
    assert_eq!((t1.frame_index, t1.used_prior, t2.frame_index, t2.used_prior), (1, true, 2, false));

    let nms = NmsConfig { conf: 0.01, ..Default::default() };
    let mut ref_temp = ref_temporal(&bytes, &r_env.rgba, nms.clone(), 42);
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
    let heun_opts: OmniTemporalOptions = from_json(r#"{"conf":0.01,"solver":"heun","denoiseSteps":3}"#);
    let plain_opts: OmniTemporalOptions = from_json(r#"{"conf":0.01}"#);
    rt.reset_env("arena", 42).unwrap();
    let heun = dn(&rt, &f1, Some(WorldActionValue::Discrete(1)), heun_opts.clone());
    assert!(
        heun.reward != t1.reward
            || heun.done_prob != t1.done_prob
            || heun.anticipated_detections != t1.anticipated_detections
    );
    rt.reset_env("arena", 42).unwrap();
    let pair = |f: &[u8], act: u32| {
        let a = dn(&rt, f, Some(WorldActionValue::Discrete(act)), plain_opts.clone());
        let b = dn(&ref_rt, f, Some(WorldActionValue::Discrete(act)), plain_opts.clone());
        assert_eq!((a.detections, a.reward, a.done_prob), (b.detections, b.reward, b.done_prob));
    };
    pair(&f1, 1);
    assert!(
        block_on(rt.detect_next_rgba(&f2, 32, 32, Some(WorldActionValue::Discrete(999)), heun_opts)).is_err()
    );
    pair(&f2, 0);
}

#[test]
fn omni_objectives_continuous_and_gpu_parity() {
    let bytes = arena_omni_bytes();
    let rt = load_cpu(&bytes);
    rt.reset_env("arena", 42).unwrap();

    for (idx, obj_json) in [
        r#"[{"kind":"neuralReward","weight":1.0}]"#,
        r#"[{"kind":"approach","actorClass":"player","targetClass":"goal","weight":1.5},{"kind":"avoid","actorClass":"player","hazardClass":"hazard","minDistNorm":0.2,"penalty":2.0}]"#,
        r#"[{"kind":"alignAxis","actorClass":"player","targetClass":"goal","axis":"x","weight":1.0},{"kind":"keepVisible","className":"goal","bonus":0.5}]"#,
    ]
    .into_iter()
    .enumerate()
    {
        let opts: OmniPlanOptions = from_json(&format!(
            r#"{{"strategy":"beam","horizon":2,"beamWidth":1,"denoiseSteps":1,"solver":"euler","conf":0.05,"objectives":{obj_json}}}"#
        ));
        let out = plan_step_rt(&rt, opts);
        assert_eq!((out.plan.strategy, out.plan.action_sequence.len(), out.step.step), (WorldPlanStrategy::Beam, 2, (idx + 1) as u64));
        assert!(out.step.shadow_rgba.is_some());
    }

    // `serde_json::from_value` (flattened aliases & nulls) + camelCase JSON deserialization.
    let via_val: OmniPlanOptions = serde_json::from_value(serde_json::json!({
        "strategy": "cem", "numSamples": 8, "numElites": 2, "valueWeight": null, "policyPriorFraction": null
    }))
    .unwrap();
    assert_eq!(
        (via_val.world.strategy, via_val.world.branches, via_val.world.elites, via_val.value_weight),
        (Some(WorldPlanStrategy::Cem), Some(8), Some(2), None)
    );

    let parsed: OmniPlanOptions = from_json(
        r#"{"strategy":"beam","horizon":3,"beamWidth":2,"valueWeight":0.75,"policyPriorFraction":0.35,"policyPriorWeight":0.2,"fastFuturePrior":true,"fastFutureRlFeatures":true,"objectives":[{"kind":"neuralReward","weight":0.5},{"kind":"approach","actorClass":"player","targetClass":"goal"},{"kind":"avoid","actorClass":"player","hazardClass":"hazard","minDistNorm":0.25,"penalty":3.0},{"kind":"alignAxis","actorClass":"player","targetClass":"goal","axis":"y"},{"kind":"keepVisible","className":"goal","bonus":0.75}]}"#,
    );
    assert_eq!(
        (
            parsed.world.strategy,
            parsed.world.horizon,
            parsed.world.beam_width,
            parsed.objectives.as_ref().map(Vec::len)
        ),
        (Some(WorldPlanStrategy::Beam), Some(3), Some(2), Some(5))
    );
    assert_eq!(
        (
            parsed.value_weight,
            parsed.policy_prior_fraction,
            parsed.policy_prior_weight,
            parsed.fast_future_prior,
            parsed.fast_future_rl_features
        ),
        (Some(0.75), Some(0.35), Some(0.2), Some(true), Some(true))
    );

    // Continuous (`drive`) step, temporal, and CEM plan_and_step.
    let crt = load_cpu(&drive_omni_bytes());
    let dim = env_space("drive", [32, 32], true).size();
    assert_eq!(crt.reset_env("drive", 7).unwrap().shadow_env.as_deref(), Some("drive"));
    let act = WorldActionValue::Continuous(vec![0.1; dim]);
    assert!(step_rt(&crt, act.clone(), OmniStepOptions::default()).shadow_rgba.is_some());
    assert_eq!(
        detect_next_rt(&crt, &pattern_rgba(32, 32, 5), 32, 32, Some(act), from_json(r#"{"conf":0.05}"#))
            .frame_index,
        1
    );
    assert!(
        matches!(plan_step_rt(&crt, cem_plan_opts(false)).plan.action, WorldActionValue::Continuous(ref v) if v.len() == dim)
    );

    if !has_gpu() {
        return;
    }
    let (cpu, gpu) = (load_cpu(&bytes), load_gpu(&bytes));
    assert_eq!((gpu.backend(), gpu.info().supports_planning), (Backend::Webgpu, true));
    let img = pattern_rgba(32, 32, 17);
    let bad = OmniTemporalOptions { denoise_steps: Some(0), ..Default::default() };
    let err = block_on(gpu.detect_next_rgba(&img, 32, 32, None, bad)).err().unwrap();
    assert_eq!(err, "detect_next_rgba: call reset_env or reset_rgba before calling detect_next_rgba");

    let d_opts: DetectOptions = from_json(r#"{"conf":0.01}"#);
    let (dc, dg) = (detect_rt(&cpu, &img, 32, 32, d_opts.clone()), detect_rt(&gpu, &img, 32, 32, d_opts));
    assert_boxes_close_ordered(&dg.boxes, &dc.boxes, 1e-2, 0.5, "omni gpu detect");

    assert_eq!(cpu.reset_env("arena", 42).unwrap().rgba, gpu.reset_env("arena", 42).unwrap().rgba);
    let snap = gpu.fork_snapshot().unwrap();
    let so: OmniStepOptions = from_json(r#"{"conf":0.01}"#);
    let (sc, sg) = (
        step_rt(&cpu, WorldActionValue::Discrete(1), so.clone()),
        step_rt(&gpu, WorldActionValue::Discrete(1), so.clone()),
    );
    assert_rgba_close(&sg.rgba, &sc.rgba, 2, "omni gpu step");
    assert_opt_f32_close(sg.reward, sc.reward, 1e-2, "omni gpu reward");
    assert_opt_f32_close(sg.done_prob, sc.done_prob, 1e-2, "omni gpu done_prob");
    assert_eq!((sg.done, sg.anticipated_detections.len()), (sc.done, sc.anticipated_detections.len()));
    gpu.restore_snapshot(snap).unwrap();
    assert_eq!(step_rt(&gpu, WorldActionValue::Discrete(1), so).rgba, sg.rgba);

    for (f, act, fuse) in [
        (pattern_rgba(32, 32, 21), Some(WorldActionValue::Discrete(1)), true),
        (pattern_rgba(32, 32, 35), None, false),
    ] {
        let to = temporal_opts(0.01, fuse, FrameFitMode::Stretch);
        let (tc, tg) = (
            detect_next_rt(&cpu, &f, 32, 32, act.clone(), to.clone()),
            detect_next_rt(&gpu, &f, 32, 32, act, to),
        );
        assert_eq!((tg.used_prior, tg.detections.len()), (fuse, tc.detections.len()));
        assert_opt_f32_close(tg.reward, tc.reward, 1e-2, "omni gpu temporal reward");
        assert_opt_f32_close(tg.done_prob, tc.done_prob, 1e-2, "omni gpu temporal done_prob");
    }
    let gpu_plan = from_json(
        r#"{"strategy":"beam","horizon":2,"beamWidth":1,"denoiseSteps":1,"objectives":[{"kind":"approach","actorClass":"player","targetClass":"goal","weight":1.0}]}"#,
    );
    assert_eq!(plan_step_rt(&gpu, gpu_plan).step.rgba.len(), 32 * 32 * 4);
}

#[test]
fn p2_head_load_step_detect_and_anticipate() {
    let space = arena_space();
    let cfg = arena_cfg(space.size()).with_p2_head(true);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(1131)).unwrap();
    perturb_zero_inits(&model, 1132);
    fill_named(&model, 1.5, |n| {
        (n.contains("detect_head.cls.p2.") || n.contains("detect_head.o2o.p2.")) && n.ends_with(".out.bias")
    });
    let bytes = encode_omni(&model, cfg, Some(space));

    let rt = load_cpu(&bytes);
    assert_eq!(rt.backend(), Backend::Cpu);
    let det = detect_rt(&rt, &pattern_rgba(32, 32, 11), 32, 32, from_json(r#"{"conf":0.05}"#));
    assert!(!det.boxes.is_empty(), "p2_head=true detect_rgba must produce detections");
    assert_eq!(rt.reset_env("arena", 7).unwrap().rgba.len(), 32 * 32 * 4);
    let step = step_rt(&rt, WorldActionValue::Discrete(1), from_json(r#"{"conf":0.05}"#));
    assert!(step.rgba.len() == 32 * 32 * 4 && step.reward.is_some() && step.done_prob.is_some());
    let t_out = detect_next_rt(
        &rt,
        &pattern_rgba(32, 32, 23),
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        temporal_opts(0.05, true, FrameFitMode::Stretch),
    );
    assert!(t_out.used_prior && !t_out.detections.is_empty());
    assert_eq!(anticipate_rt(&rt, 2, from_json(r#"{"conf":0.05}"#)).steps.len(), 2);
}

#[test]
fn classes_of_a_model_without_names_are_ids_and_apply_before_max_det() {
    let rgba = pattern_rgba(32, 32, 17);
    let loaders = [(load_cpu as fn(&[u8]) -> OmniRuntime, true), (load_gpu, has_gpu())];
    for (load, _) in loaders.into_iter().filter(|l| l.1) {
        let rt = load(&unnamed_omni_bytes());
        let run = |json: &str| detect_rt(&rt, &rgba, 32, 32, from_json(json)).boxes;
        let all = run(r#"{"conf":0,"maxDet":100}"#);
        assert!(all.iter().all(|b| b.name == b.class.to_string()));
        let mut outranked = 0;
        for class in 0..3 {
            let best: Vec<_> = all.iter().filter(|b| b.class == class).take(1).cloned().collect();
            for one in [format!("{class}"), format!("\"{class}\"")] {
                assert_eq!(run(&format!(r#"{{"conf":0,"maxDet":1,"classes":[{one}]}}"#)), best, "{one}");
            }
            outranked += usize::from(best.first().is_some_and(|b| *b != all[0]));
        }
        assert!(outranked > 0, "needs boxes of two classes: {all:?}");
        // The threshold of a class acts after the cut, so no other box takes the place of the best one.
        let (best, other) = (all[0].class, all.iter().find(|b| b.class != all[0].class).unwrap().class);
        let two = format!(r#""conf":0,"maxDet":1,"classes":[{best},{other}]"#);
        assert_eq!(run(&format!("{{{two}}}")), all[..1]);
        assert_eq!(run(&format!(r#"{{{two},"perClassConf":{{"{best}":1}}}}"#)), []);
        let unknown = block_on(rt.detect_rgba(&rgba, 32, 32, from_json(r#"{"classes":[3]}"#)));
        assert_eq!(unknown.err().unwrap(), "classes: the model has no class 3, its ids are below 3");
    }
}
