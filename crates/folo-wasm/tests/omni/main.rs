//! Native integration tests for `folo-wasm`'s [`OmniRuntime`]:
//! CPU & WebGPU loading from `.folo` (`folo.task = "omni"`) bytes (including F16 exported weights,
//! paired `WorldVae` latent-space models, and malformed/mismatched byte rejection), `detect_rgba`
//! parity & resizing, `reset_env` (`arena`) + `step_async` (RGBA + shadow RGBA + anticipated
//! detections + reward/done) + O(1) `fork_snapshot` / `restore_snapshot` determinism & bounded
//! eviction, `detect_next_rgba` streaming temporal detection (`use_predictive_fusion: true/false`),
//! and `plan_and_step` with `OmniPlanObjective::{NeuralReward, Approach, Avoid, AlignAxis, KeepVisible}`.

mod policy;

use std::sync::OnceLock;

use folo_api::{OmniAxis, OmniPlanObjective};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::world::{Action, ActionSpace, EnvConfig, create_env};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, OmniModelConfig, OmniRolloutEngine, OmniScale, OmniWeightsMeta, TemporalDetectEngine,
    export_omni_f16, load_omni_weights_from_bytes, write_omni_weights_to_bytes,
};
use folo_test_support::TestDir;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_vision::{FoloModel, ModelConfig};
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{
    Backend, BackendChoice, DetectOptions, MAX_OMNI_SNAPSHOTS, OmniLoadOptions, OmniPlanOptions, OmniRuntime,
    OmniStepOptions, OmniTemporalOptions, WorldActionValue, WorldPlanStrategy, WorldPrecision,
    WorldPrecisionChoice,
};
use folo_world::{
    OdeSolver, SampleConfig, WorldActionConfig, WorldVae, WorldVaeConfig, WorldVaeMeta,
    write_world_vae_to_bytes,
};

pub(crate) fn class_names() -> Vec<String> {
    vec!["player".into(), "goal".into(), "hazard".into()]
}

pub(crate) fn perturb_omni_zero_inits(model: &FoloOmniModel, seed: u64) {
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

pub(crate) fn arena_omni_bytes() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES
        .get_or_init(|| {
            let env = create_env(
                "arena",
                EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
            )
            .unwrap();
            let space = env.action_space();
            let cfg = OmniModelConfig::new(
                OmniScale::TinyTest,
                [32, 32],
                3,
                2,
                WorldActionConfig::Discrete { num_actions: space.size() },
            )
            .with_class_names(class_names())
            .with_memory_channels(8)
            .with_reward_done(true)
            .with_iou_head(true)
            .with_o2o_head(true)
            .with_object_prior(true)
            .with_predictive_fusion(true);
            let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(11)).unwrap();
            perturb_omni_zero_inits(&model, 113);
            let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap();
            write_omni_weights_to_bytes(&model, &meta, None).unwrap()
        })
        .clone()
}

fn latent_omni_and_vae_bytes() -> (Vec<u8>, Vec<u8>) {
    static PAIR: OnceLock<(Vec<u8>, Vec<u8>)> = OnceLock::new();
    PAIR.get_or_init(|| {
        let env = create_env(
            "arena",
            EnvConfig { resolution: [128, 128], continuous: Some(false), ..Default::default() },
        )
        .unwrap();
        let space = env.action_space();
        // 128x128 RGB with downsample=4 -> 32x32 latent operating size (minimum valid omni latent grid).
        let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.8);
        let vae = WorldVae::new(vae_cfg.clone(), &mut Rng::seed(41)).unwrap();
        let vae_bytes = write_world_vae_to_bytes(&vae, &WorldVaeMeta::new(vae_cfg).unwrap(), None).unwrap();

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
        perturb_omni_zero_inits(&model, 47);
        let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap();
        let model_bytes = write_omni_weights_to_bytes(&model, &meta, None).unwrap();
        (model_bytes, vae_bytes)
    })
    .clone()
}

pub(crate) fn detector_only_bytes() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES
        .get_or_init(|| {
            let mut m = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(3)).unwrap();
            m.set_classes(vec!["a".into(), "b".into()]).unwrap();
            let dir = TestDir::new("wasm-omni-detect-reject");
            let path = dir.join("det.folo");
            m.save(&path).unwrap();
            std::fs::read(&path).unwrap()
        })
        .clone()
}

pub(crate) fn pattern_rgba(w: u32, h: u32, offset: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            out.extend_from_slice(&[
                ((x * 7 + offset) % 256) as u8,
                ((y * 11 + offset) % 256) as u8,
                (((x + y) * 5 + offset) % 256) as u8,
                ((x ^ y) % 251) as u8,
            ]);
        }
    }
    out
}

fn has_gpu() -> bool {
    match folo_gpu::GpuContext::shared() {
        Ok(ctx) if ctx.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok() => {
            true
        }
        Ok(ctx) => {
            eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
            false
        }
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            false
        }
    }
}

#[test]
fn omni_load_f32_f16_latent_and_rejects_malformed_bytes() {
    let bytes = arena_omni_bytes();
    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    let info = rt.info();
    assert_eq!(info.backend, Backend::Cpu);
    assert_eq!(info.device, "cpu");
    assert_eq!(info.precision, WorldPrecision::F32);
    assert_eq!(info.arch, "folo-omni-tiny");
    assert_eq!(info.scale, "tiny");
    assert_eq!((info.width, info.height), (32, 32));
    assert_eq!(info.num_classes, 3);
    assert_eq!(info.class_names, class_names());
    assert_eq!(info.context_len, 2);
    assert_eq!(info.memory_channels, 8);
    assert!(info.has_reward_done);
    assert!(info.has_iou_head);
    assert!(info.has_o2o);
    assert!(!info.latent_space);
    assert!(info.object_prior);
    assert!(info.predictive_fusion);
    assert!(matches!(info.action_space, ActionSpace::Discrete { .. }));
    assert!(info.params > 0);
    assert_eq!(info.shadow_env, None);
    assert!(info.supports_planning);

    // Requesting f16 on CPU records precision_fallback and stays in f32.
    let f16_cpu = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions {
            backend: BackendChoice::Cpu,
            precision: WorldPrecisionChoice::F16,
            ..Default::default()
        },
    ))
    .unwrap();
    assert_eq!(f16_cpu.info().precision, WorldPrecision::F32);
    assert!(f16_cpu.info().precision_fallback.is_some());

    // F16-exported `.folo` container loads cleanly through `OmniRuntime::load_from_bytes`.
    let (model, meta) = load_omni_weights_from_bytes(bytes.clone()).unwrap();
    let dir = TestDir::new("wasm-omni-f16");
    let f16_path = dir.join("omni-f16.folo");
    export_omni_f16(&f16_path, &model, &meta, None).unwrap();
    let f16_bytes = std::fs::read(&f16_path).unwrap();
    let rt_f16 = pollster::block_on(OmniRuntime::load_from_bytes(
        &f16_bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    assert_eq!(rt_f16.info().arch, "folo-omni-tiny");
    let det_f16 = pollster::block_on(rt_f16.detect_rgba(
        &pattern_rgba(32, 32, 5),
        32,
        32,
        DetectOptions { conf: 0.01, ..Default::default() },
    ))
    .unwrap();
    assert_eq!((det_f16.width, det_f16.height), (32, 32));

    // Malformed & non-omni `.folo` bytes must reject cleanly.
    for bad in [Vec::new(), b"not a folo file".to_vec(), bytes[..24].to_vec(), detector_only_bytes()] {
        assert!(
            pollster::block_on(OmniRuntime::load_from_bytes(
                &bad,
                OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
            ))
            .is_err()
        );
    }

    // Invalid load options reject cleanly.
    assert!(
        pollster::block_on(OmniRuntime::load_from_bytes(
            &bytes,
            OmniLoadOptions { backend: BackendChoice::Cpu, denoise_steps: Some(0), ..Default::default() },
        ))
        .is_err()
    );
    assert!(
        pollster::block_on(OmniRuntime::load_from_bytes(
            &bytes,
            OmniLoadOptions { backend: BackendChoice::Cpu, max_snapshots: Some(0), ..Default::default() },
        ))
        .is_err()
    );

    // Latent-space omni model: rejected without `vae_bytes`, succeeds with `vae_bytes`.
    let (lat_bytes, vae_bytes) = latent_omni_and_vae_bytes();
    assert!(
        pollster::block_on(OmniRuntime::load_from_bytes(
            &lat_bytes,
            OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
        ))
        .is_err()
    );
    // Pixel-space model with unexpected `vae_bytes` must reject cleanly.
    assert!(
        pollster::block_on(OmniRuntime::load_from_bytes(
            &bytes,
            OmniLoadOptions {
                backend: BackendChoice::Cpu,
                vae_bytes: Some(vae_bytes.clone()),
                ..Default::default()
            },
        ))
        .is_err()
    );
    let rt_lat = pollster::block_on(OmniRuntime::load_from_bytes(
        &lat_bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, vae_bytes: Some(vae_bytes), ..Default::default() },
    ))
    .unwrap();
    assert!(rt_lat.info().latent_space);
    assert_eq!((rt_lat.info().width, rt_lat.info().height), (128, 128));
    let lat_reset = rt_lat.reset_rgba(&pattern_rgba(128, 128, 3), 128, 128, 9).unwrap();
    assert_eq!(lat_reset.rgba.len(), 128 * 128 * 4);
    let lat_det = pollster::block_on(rt_lat.detect_rgba(
        &pattern_rgba(128, 128, 5),
        128,
        128,
        DetectOptions { conf: 0.01, ..Default::default() },
    ))
    .unwrap();
    assert_eq!((lat_det.width, lat_det.height), (128, 128));
    let lat_step =
        pollster::block_on(rt_lat.step_async(WorldActionValue::Discrete(0), OmniStepOptions::default()))
            .unwrap();
    assert_eq!(lat_step.rgba.len(), 128 * 128 * 4);
    let lat_temp = pollster::block_on(rt_lat.detect_next_rgba(
        &pattern_rgba(128, 128, 11),
        128,
        128,
        Some(WorldActionValue::Discrete(0)),
        OmniTemporalOptions { conf: Some(0.01), use_predictive_fusion: Some(false), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(lat_temp.frame_index, 1);
    assert_eq!((lat_temp.width, lat_temp.height), (128, 128));
}

#[test]
fn omni_detect_rgba_parity_and_resizing() {
    let bytes = arena_omni_bytes();
    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    let rgba = pattern_rgba(32, 32, 17);
    let opts = DetectOptions { conf: 0.01, iou: 0.7, max_det: 100, ..Default::default() };
    let out = pollster::block_on(rt.detect_rgba(&rgba, 32, 32, opts)).unwrap();
    assert_eq!((out.width, out.height), (32, 32));
    assert_eq!(out.backend, Backend::Cpu);
    assert_eq!(out.device, "cpu");
    assert!(out.timing_ms >= 0.0);

    // Exact parity against native `FoloOmniModel::detect_image`.
    let (model, _) = load_omni_weights_from_bytes(bytes).unwrap();
    let img = rgba_to_image(&rgba, 32, 32).unwrap();
    let nms = NmsConfig { conf: 0.01, iou: 0.7, max_det: 100, ..NmsConfig::default() };
    let ref_dets = model.detect_image(&img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    assert_eq!(out.boxes.len(), ref_dets.len());
    for (got, want) in out.boxes.iter().zip(&ref_dets) {
        assert_eq!(got.class, want.class);
        assert_eq!(got.name, class_names()[want.class as usize]);
        assert!((got.score - want.score).abs() < 1e-6);
        assert!((got.x1 - want.bbox.x1).abs() < 1e-5);
        assert!((got.y1 - want.bbox.y1).abs() < 1e-5);
        assert!((got.x2 - want.bbox.x2).abs() < 1e-5);
        assert!((got.y2 - want.bbox.y2).abs() < 1e-5);
    }

    // Resized RGBA input scales boxes back to caller coordinates cleanly.
    let big_rgba = pattern_rgba(64, 48, 17);
    let resized = pollster::block_on(rt.detect_rgba(
        &big_rgba,
        64,
        48,
        DetectOptions { conf: 0.01, ..Default::default() },
    ))
    .unwrap();
    assert_eq!((resized.width, resized.height), (64, 48));
    for b in &resized.boxes {
        assert!(b.x1 >= 0.0 && b.x2 <= 64.0 && b.y1 >= 0.0 && b.y2 <= 48.0);
    }

    // Wrong byte length rejects cleanly.
    assert!(pollster::block_on(rt.detect_rgba(&[0u8; 16], 32, 32, DetectOptions::default())).is_err());
}

#[test]
fn omni_reset_env_step_shadow_and_snapshots_determinism() {
    let bytes = arena_omni_bytes();
    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, max_snapshots: Some(3), ..Default::default() },
    ))
    .unwrap();

    let reset = rt.reset_env("arena", 42).unwrap();
    assert_eq!((reset.width, reset.height), (32, 32));
    assert_eq!(reset.rgba.len(), 32 * 32 * 4);
    assert_eq!(reset.shadow_env.as_deref(), Some("arena"));
    assert_eq!(rt.info().shadow_env.as_deref(), Some("arena"));

    // Reference native rollout engine for parity check.
    let (ref_model, meta) = load_omni_weights_from_bytes(bytes).unwrap();
    let mut ref_eng = OmniRolloutEngine::new(
        ref_model,
        SampleConfig::new(meta.default_solver, meta.default_denoise_steps),
        42,
    )
    .unwrap();
    let init_img = rgba_to_image(&reset.rgba, 32, 32).unwrap();
    ref_eng.reset_frames(&[init_img], Some(42)).unwrap();

    let snap = rt.fork_snapshot().unwrap();
    assert_eq!(rt.snapshot_count(), 1);

    let step_opts = OmniStepOptions { conf: Some(0.01), ..Default::default() };
    let s1 = pollster::block_on(rt.step_async(WorldActionValue::Discrete(1), step_opts.clone())).unwrap();
    let s2 = pollster::block_on(rt.step_async(WorldActionValue::Discrete(2), step_opts.clone())).unwrap();
    assert_eq!((s1.step, s2.step), (1, 2));
    assert_eq!(s1.rgba.len(), 32 * 32 * 4);
    assert_eq!(s1.shadow_rgba.as_ref().map(Vec::len), Some(32 * 32 * 4));
    assert!(s1.shadow_reward.is_some());
    assert!(s1.shadow_done.is_some());
    assert!(s1.reward.is_some());
    assert!(s1.done_prob.is_some_and(|p| (0.0..=1.0).contains(&p)));
    assert!(s1.done.is_some());
    assert!(s1.step_ms >= 0.0);

    // Check parity of step 1 anticipated detections against native `OmniRolloutEngine`.
    let ref_s1 = ref_eng.step(&Action::Discrete(1)).unwrap();
    let ref_ant = ref_s1
        .anticipated_detections(
            ref_eng.omni_model(),
            &NmsConfig { conf: 0.01, ..NmsConfig::default() },
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .unwrap();
    assert_eq!(s1.anticipated_detections.len(), ref_ant.len());
    assert_eq!(s1.reward, ref_s1.reward().unwrap());

    // Restore snapshot and replay: must be bit-exact across model RGBA, shadow RGBA, reward, done, boxes.
    rt.restore_snapshot(snap).unwrap();
    let r1 = pollster::block_on(rt.step_async(WorldActionValue::Discrete(1), step_opts.clone())).unwrap();
    let r2 = pollster::block_on(rt.step_async(WorldActionValue::Discrete(2), step_opts)).unwrap();
    assert_eq!(r1.rgba, s1.rgba);
    assert_eq!(r1.shadow_rgba, s1.shadow_rgba);
    assert_eq!(r1.reward, s1.reward);
    assert_eq!(r1.done_prob, s1.done_prob);
    assert_eq!(r1.done, s1.done);
    assert_eq!(r1.anticipated_detections, s1.anticipated_detections);
    assert_eq!(r2.rgba, s2.rgba);
    assert_eq!(r2.shadow_rgba, s2.shadow_rgba);

    // Bounded snapshot capacity (`max_snapshots = 3`) evicts oldest handle cleanly.
    let h2 = rt.fork_snapshot().unwrap();
    let h3 = rt.fork_snapshot().unwrap();
    let h4 = rt.fork_snapshot().unwrap();
    assert_eq!(rt.snapshot_count(), 3);
    assert!(rt.restore_snapshot(snap).is_err(), "oldest snapshot should be evicted at capacity");
    assert!(rt.restore_snapshot(h2).is_ok());
    assert!(rt.restore_snapshot(h3).is_ok());
    assert!(rt.restore_snapshot(h4).is_ok());
    rt.drop_snapshot(h4);
    assert_eq!(rt.snapshot_count(), 2);
    assert_eq!(MAX_OMNI_SNAPSHOTS, 64);

    // `reset_rgba` clears active shadow environment.
    let rr = rt.reset_rgba(&pattern_rgba(32, 32, 9), 32, 32, 7).unwrap();
    assert_eq!(rr.shadow_env, None);
    let s_no_shadow =
        pollster::block_on(rt.step_async(WorldActionValue::Discrete(0), OmniStepOptions::default())).unwrap();
    assert_eq!(s_no_shadow.shadow_rgba, None);
}

#[test]
fn omni_detect_next_rgba_predictive_fusion_and_parity() {
    let bytes = arena_omni_bytes();
    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();

    // Calling detect_next_rgba before reset must return a clear error.
    let f0 = pattern_rgba(32, 32, 1);
    assert!(
        pollster::block_on(rt.detect_next_rgba(&f0, 32, 32, None, OmniTemporalOptions::default())).is_err()
    );

    let reset = rt.reset_env("arena", 42).unwrap();
    let f1 = pattern_rgba(32, 32, 13);
    let f2 = pattern_rgba(32, 32, 29);

    let t1 = pollster::block_on(rt.detect_next_rgba(
        &f1,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions { conf: Some(0.01), use_predictive_fusion: Some(true), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(t1.frame_index, 1);
    assert!(t1.used_prior);
    assert!(t1.reward.is_some());
    assert!(t1.done_prob.is_some_and(|p| (0.0..=1.0).contains(&p)));

    let t2 = pollster::block_on(rt.detect_next_rgba(
        &f2,
        32,
        32,
        None,
        OmniTemporalOptions { conf: Some(0.01), use_predictive_fusion: Some(false), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(t2.frame_index, 2);
    assert!(!t2.used_prior);

    // Parity against native `TemporalDetectEngine`.
    let (ref_model, _) = load_omni_weights_from_bytes(bytes).unwrap();
    let nms = NmsConfig { conf: 0.01, ..NmsConfig::default() };
    let mut ref_temp = TemporalDetectEngine::new(ref_model, nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    ref_temp.reset(&rgba_to_image(&reset.rgba, 32, 32).unwrap(), 42).unwrap();
    ref_temp.set_nms_config(nms.clone());
    ref_temp.set_use_predictive_fusion(true);
    let ref_t1 =
        ref_temp.detect_next(&rgba_to_image(&f1, 32, 32).unwrap(), Some(&Action::Discrete(1))).unwrap();
    assert_eq!(t1.detections.len(), ref_t1.detections.len());
    assert_eq!(t1.anticipated_detections.len(), ref_t1.anticipated_detections.len());
    assert_eq!(t1.reward, ref_t1.reward);
    ref_temp.set_use_predictive_fusion(false);
    let ref_t2 = ref_temp.detect_next(&rgba_to_image(&f2, 32, 32).unwrap(), None).unwrap();
    assert_eq!(t2.detections.len(), ref_t2.detections.len());
    assert_eq!(t2.used_prior, ref_t2.used_prior);
}

#[test]
fn omni_reset_rgba_resized_keeps_output_coordinate_space() {
    let bytes = arena_omni_bytes();
    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    // 64x64 input into a 32x32 model: returned detections must be in [0..out.width, 0..out.height]
    // matching `out.rgba` (32x32), NOT scaled up to 64x64.
    let big = pattern_rgba(64, 64, 23);
    let out = rt.reset_rgba(&big, 64, 64, 42).unwrap();
    assert_eq!((out.width, out.height), (32, 32));
    assert_eq!(out.rgba.len(), 32 * 32 * 4);
    for b in out.detections.iter().chain(&out.anticipated_detections) {
        assert!(
            b.x1 >= 0.0 && b.x2 <= out.width as f32 && b.y1 >= 0.0 && b.y2 <= out.height as f32,
            "reset_rgba box {b:?} escaped output bounds {}x{}",
            out.width,
            out.height
        );
    }

    // Passing the already-fitted 32x32 RGBA back into `reset_rgba` yields identical boxes.
    let ref_out = rt.reset_rgba(&out.rgba, 32, 32, 42).unwrap();
    assert_eq!(out.detections, ref_out.detections);
    assert_eq!(out.anticipated_detections, ref_out.anticipated_detections);
}

#[test]
fn omni_detect_next_cpu_does_not_persist_sample_config_override() {
    let bytes = arena_omni_bytes();
    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    let ref_rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();

    rt.reset_env("arena", 42).unwrap();
    ref_rt.reset_env("arena", 42).unwrap();
    let f1 = pattern_rgba(32, 32, 13);
    let f2 = pattern_rgba(32, 32, 29);

    let heun_out = pollster::block_on(rt.detect_next_rgba(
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
    let default_out = pollster::block_on(ref_rt.detect_next_rgba(
        &f1,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    assert!(
        heun_out.reward != default_out.reward
            || heun_out.done_prob != default_out.done_prob
            || heun_out.anticipated_detections != default_out.anticipated_detections,
        "Heun/3 override should measurably change the temporal prior output"
    );

    // After resetting both runtimes, a subsequent default call on `rt` must match `ref_rt` bit-for-bit
    // (the earlier Heun/3 override must not have leaked into `TemporalDetectEngine`).
    rt.reset_env("arena", 42).unwrap();
    ref_rt.reset_env("arena", 42).unwrap();
    let rt_t1 = pollster::block_on(rt.detect_next_rgba(
        &f1,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    let ref_t1 = pollster::block_on(ref_rt.detect_next_rgba(
        &f1,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(rt_t1.detections, ref_t1.detections);
    assert_eq!(rt_t1.anticipated_detections, ref_t1.anticipated_detections);
    assert_eq!(rt_t1.reward, ref_t1.reward);
    assert_eq!(rt_t1.done_prob, ref_t1.done_prob);

    // A failing call with invalid `prev_action` + Heun/3 override must ALSO restore `sample_config`
    // before returning Err, so the next default call (without reset) still matches `ref_rt`.
    let err = pollster::block_on(rt.detect_next_rgba(
        &f2,
        32,
        32,
        Some(WorldActionValue::Discrete(999)),
        OmniTemporalOptions {
            conf: Some(0.01),
            solver: Some(OdeSolver::Heun),
            denoise_steps: Some(3),
            ..Default::default()
        },
    ));
    assert!(err.is_err(), "out-of-range prev_action must fail");

    let rt_t2 = pollster::block_on(rt.detect_next_rgba(
        &f2,
        32,
        32,
        Some(WorldActionValue::Discrete(0)),
        OmniTemporalOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    let ref_t2 = pollster::block_on(ref_rt.detect_next_rgba(
        &f2,
        32,
        32,
        Some(WorldActionValue::Discrete(0)),
        OmniTemporalOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(rt_t2.detections, ref_t2.detections);
    assert_eq!(rt_t2.anticipated_detections, ref_t2.anticipated_detections);
    assert_eq!(rt_t2.reward, ref_t2.reward);
    assert_eq!(rt_t2.done_prob, ref_t2.done_prob);
}

#[test]
fn omni_continuous_action_step_temporal_and_plan() {
    let env =
        create_env("drive", EnvConfig { resolution: [32, 32], continuous: Some(true), ..Default::default() })
            .unwrap();
    let space = env.action_space();
    let dim = space.size();
    let cfg =
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, WorldActionConfig::Continuous { dim })
            .with_class_names(class_names())
            .with_reward_done(true)
            .with_predictive_fusion(true);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(71)).unwrap();
    perturb_omni_zero_inits(&model, 73);
    let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(space)).unwrap();
    let bytes = write_omni_weights_to_bytes(&model, &meta, None).unwrap();

    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    assert!(matches!(rt.info().action_space, ActionSpace::Continuous { dim: d, .. } if d == dim));

    let reset = rt.reset_env("drive", 7).unwrap();
    assert_eq!(reset.shadow_env.as_deref(), Some("drive"));
    let act = WorldActionValue::Continuous(vec![0.1; dim]);
    let step = pollster::block_on(rt.step_async(act.clone(), OmniStepOptions::default())).unwrap();
    assert_eq!(step.rgba.len(), 32 * 32 * 4);
    assert!(step.shadow_rgba.is_some());

    let temp = pollster::block_on(rt.detect_next_rgba(
        &pattern_rgba(32, 32, 5),
        32,
        32,
        Some(act),
        OmniTemporalOptions { conf: Some(0.05), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(temp.frame_index, 1);

    let ps = pollster::block_on(rt.plan_and_step(OmniPlanOptions {
        strategy: Some(WorldPlanStrategy::Cem),
        horizon: Some(2),
        branches: Some(4),
        iterations: Some(1),
        elites: Some(2),
        denoise_steps: Some(1),
        solver: Some(OdeSolver::Euler),
        ..Default::default()
    }))
    .unwrap();
    assert_eq!(ps.plan.strategy, WorldPlanStrategy::Cem);
    assert!(matches!(ps.plan.action, WorldActionValue::Continuous(ref v) if v.len() == dim));
    assert_eq!(ps.step.rgba.len(), 32 * 32 * 4);
}

#[test]
fn omni_plan_and_step_all_objectives() {
    let bytes = arena_omni_bytes();
    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    rt.reset_env("arena", 42).unwrap();

    // 1. NeuralReward + Approach + Avoid + AlignAxis + KeepVisible objectives.
    let objectives_sets = vec![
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
    ];

    for (idx, objectives) in objectives_sets.into_iter().enumerate() {
        let out = pollster::block_on(rt.plan_and_step(OmniPlanOptions {
            strategy: Some(WorldPlanStrategy::Beam),
            horizon: Some(2),
            beam_width: Some(1),
            denoise_steps: Some(1),
            solver: Some(OdeSolver::Euler),
            objectives: Some(objectives),
            conf: Some(0.05),
            ..Default::default()
        }))
        .unwrap();
        assert_eq!(out.plan.strategy, WorldPlanStrategy::Beam);
        assert_eq!(out.plan.action_sequence.len(), 2);
        assert!(out.plan.branches_evaluated >= 1);
        assert!(out.plan.imagined_steps >= 1);
        assert_eq!(out.step.step, (idx + 1) as u64);
        assert_eq!(out.step.rgba.len(), 32 * 32 * 4);
        assert_eq!(out.step.shadow_rgba.as_ref().map(Vec::len), Some(32 * 32 * 4));
    }

    // Verify camelCase JS JSON deserialization of `OmniPlanOptions` with objectives.
    let parsed: OmniPlanOptions = serde_json::from_str(
        r#"{
            "strategy": "beam",
            "horizon": 2,
            "beamWidth": 2,
            "objectives": [
                {"kind": "neuralReward", "weight": 0.5},
                {"kind": "approach", "actorClass": "player", "targetClass": "goal", "weight": 2.0},
                {"kind": "avoid", "actorClass": "player", "hazardClass": "hazard", "minDistNorm": 0.25, "penalty": 3.0},
                {"kind": "alignAxis", "actorClass": "player", "targetClass": "goal", "axis": "y", "weight": 1.0},
                {"kind": "keepVisible", "className": "goal", "bonus": 0.75}
            ]
        }"#,
    )
    .unwrap();
    assert_eq!(parsed.objectives.as_ref().map(Vec::len), Some(5));
}

#[test]
fn omni_gpu_async_detect_step_temporal_and_plan() {
    if !has_gpu() {
        return;
    }
    let bytes = arena_omni_bytes();
    let cpu_rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    let rt = pollster::block_on(OmniRuntime::load_from_bytes(
        &bytes,
        OmniLoadOptions { backend: BackendChoice::Webgpu, ..Default::default() },
    ))
    .unwrap();
    assert_eq!(rt.backend(), Backend::Webgpu);
    assert_eq!(rt.info().backend, Backend::Webgpu);
    assert!(rt.info().supports_planning);

    // 1. Async WebGPU `detect_rgba` via `download_many_async` + CPU vs GPU box parity.
    let rgba = pattern_rgba(32, 32, 17);
    let det_cpu = pollster::block_on(cpu_rt.detect_rgba(
        &rgba,
        32,
        32,
        DetectOptions { conf: 0.01, ..Default::default() },
    ))
    .unwrap();
    let det =
        pollster::block_on(rt.detect_rgba(&rgba, 32, 32, DetectOptions { conf: 0.01, ..Default::default() }))
            .unwrap();
    assert_eq!(det.backend, Backend::Webgpu);
    assert_eq!(det.boxes.len(), det_cpu.boxes.len());
    for (g, c) in det.boxes.iter().zip(&det_cpu.boxes) {
        assert_eq!(g.class, c.class);
        assert!((g.score - c.score).abs() < 1e-2, "gpu={} cpu={}", g.score, c.score);
        assert!((g.x1 - c.x1).abs() < 0.5 && (g.y1 - c.y1).abs() < 0.5);
        assert!((g.x2 - c.x2).abs() < 0.5 && (g.y2 - c.y2).abs() < 0.5);
    }

    // 2. `reset_env` + `step_async` + CPU vs GPU parity + O(1) snapshot determinism on WebGPU.
    let init_cpu = cpu_rt.reset_env("arena", 42).unwrap();
    let init = rt.reset_env("arena", 42).unwrap();
    assert_eq!(init.rgba, init_cpu.rgba);
    let snap = rt.fork_snapshot().unwrap();
    let s1_cpu = pollster::block_on(cpu_rt.step_async(
        WorldActionValue::Discrete(1),
        OmniStepOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    let s1 = pollster::block_on(rt.step_async(
        WorldActionValue::Discrete(1),
        OmniStepOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(s1.rgba.len(), 32 * 32 * 4);
    assert_eq!(s1.shadow_rgba, s1_cpu.shadow_rgba);
    assert_eq!(s1.done, s1_cpu.done);
    let max_px_diff = s1.rgba.iter().zip(&s1_cpu.rgba).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert!(max_px_diff <= 2, "step RGBA max pixel diff cpu vs gpu: {max_px_diff}");
    assert!(
        (s1.reward.unwrap() - s1_cpu.reward.unwrap()).abs() < 1e-2,
        "step reward gpu={:?} cpu={:?}",
        s1.reward,
        s1_cpu.reward
    );
    assert!(
        (s1.done_prob.unwrap() - s1_cpu.done_prob.unwrap()).abs() < 1e-2,
        "step done_prob gpu={:?} cpu={:?}",
        s1.done_prob,
        s1_cpu.done_prob
    );
    assert_eq!(s1.anticipated_detections.len(), s1_cpu.anticipated_detections.len());

    rt.restore_snapshot(snap).unwrap();
    let s1_replay = pollster::block_on(rt.step_async(
        WorldActionValue::Discrete(1),
        OmniStepOptions { conf: Some(0.01), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(s1_replay.rgba, s1.rgba);
    assert_eq!(s1_replay.shadow_rgba, s1.shadow_rgba);

    // 3. Async WebGPU `detect_next_rgba` with `use_predictive_fusion: true` & `false` + CPU parity.
    let f1 = pattern_rgba(32, 32, 21);
    let f2 = pattern_rgba(32, 32, 35);
    let t1_cpu = pollster::block_on(cpu_rt.detect_next_rgba(
        &f1,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions { conf: Some(0.01), use_predictive_fusion: Some(true), ..Default::default() },
    ))
    .unwrap();
    let t1 = pollster::block_on(rt.detect_next_rgba(
        &f1,
        32,
        32,
        Some(WorldActionValue::Discrete(1)),
        OmniTemporalOptions { conf: Some(0.01), use_predictive_fusion: Some(true), ..Default::default() },
    ))
    .unwrap();
    assert_eq!(t1.frame_index, 1);
    assert!(t1.used_prior);
    assert!(
        (t1.reward.unwrap() - t1_cpu.reward.unwrap()).abs() < 1e-2,
        "temporal reward gpu={:?} cpu={:?}",
        t1.reward,
        t1_cpu.reward
    );
    assert!(
        (t1.done_prob.unwrap() - t1_cpu.done_prob.unwrap()).abs() < 1e-2,
        "temporal done_prob gpu={:?} cpu={:?}",
        t1.done_prob,
        t1_cpu.done_prob
    );
    assert_eq!(t1.detections.len(), t1_cpu.detections.len());

    let t2_cpu = pollster::block_on(cpu_rt.detect_next_rgba(
        &f2,
        32,
        32,
        None,
        OmniTemporalOptions { conf: Some(0.01), use_predictive_fusion: Some(false), ..Default::default() },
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
    assert_eq!(t2.frame_index, 2);
    assert!(!t2.used_prior);
    assert_eq!(t2.detections.len(), t2_cpu.detections.len());
    assert!(
        (t2.reward.unwrap() - t2_cpu.reward.unwrap()).abs() < 1e-2,
        "temporal t2 reward gpu={:?} cpu={:?}",
        t2.reward,
        t2_cpu.reward
    );

    // 4. `plan_and_step` on native GPU.
    let ps = pollster::block_on(rt.plan_and_step(OmniPlanOptions {
        strategy: Some(WorldPlanStrategy::Beam),
        horizon: Some(2),
        beam_width: Some(1),
        denoise_steps: Some(1),
        objectives: Some(vec![OmniPlanObjective::Approach {
            actor_class: "player".into(),
            target_class: "goal".into(),
            weight: 1.0,
        }]),
        ..Default::default()
    }))
    .unwrap();
    assert_eq!(ps.step.rgba.len(), 32 * 32 * 4);
}
