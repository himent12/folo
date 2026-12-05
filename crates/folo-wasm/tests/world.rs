//! Native integration tests for `folo-wasm`'s [`WorldRuntime`]:
//! CPU & WebGPU loading from `.folo` (`TaskKind::World`) bytes, bit-exact RGBA / reward / done parity against
//! native [`folo_world::RolloutEngine`], discrete & continuous actions, `reset_rgba` (native + resized +
//! multi-frame), `reset_env` (`arena` / `breakout` / `drive`) with shadow real-vs-model stepping, O(1)
//! counterfactual `fork` / `restore` / `drop_snapshot` + capacity eviction, `set_sample_config`, strict
//! validation, non-world `.folo` rejection, and `f16` WebGPU precision.

use std::sync::OnceLock;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::world::{Action, ActionSpace, EnvConfig, ResizeMode, create_env, resize_frame};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::{FoloModel, ModelConfig};
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{
    Backend, BackendChoice, MAX_WORLD_SNAPSHOTS, WorldLoadOptions, WorldPrecision, WorldPrecisionChoice,
    WorldRuntime, WorldStepOptions,
};
use folo_world::{
    FlowWorldModel, LatentFlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig,
    WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig, WorldVaeMeta, WorldWeightsMeta,
    load_world_vae_from_bytes, load_world_weights_from_bytes, write_world_vae_to_bytes,
    write_world_weights_to_bytes,
};

fn build_world_bytes(
    cfg: WorldModelConfig,
    solver: OdeSolver,
    steps: usize,
    space: Option<ActionSpace>,
    seed: u64,
) -> Vec<u8> {
    let model = FlowWorldModel::new(cfg.clone(), &mut Rng::seed(seed)).unwrap();
    // Perturb zero-initialised output projection, FiLM, and recurrent memory fusion weights so predictions
    // depend visibly on actions, recurrent memory, and noise rather than collapsing to an identity copy.
    let mut rng = Rng::seed(seed.wrapping_add(101));
    {
        let _g = no_grad();
        for (name, p) in model.named_parameters() {
            if name.starts_with("out_conv.") || name.contains("film.proj.") || name.contains("fuse_out.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.12, &mut rng)).unwrap();
            }
        }
    }
    let meta = WorldWeightsMeta::new(cfg, solver, steps, space).unwrap();
    write_world_weights_to_bytes(&model, &meta, None).unwrap()
}

fn build_vae_bytes(cfg: WorldVaeConfig, seed: u64) -> Vec<u8> {
    let vae = WorldVae::new(cfg.clone(), &mut Rng::seed(seed)).unwrap();
    let meta = WorldVaeMeta::new(cfg).unwrap();
    write_world_vae_to_bytes(&vae, &meta, None).unwrap()
}

fn latent_world_and_vae_bytes() -> (Vec<u8>, Vec<u8>) {
    static PAIR: OnceLock<(Vec<u8>, Vec<u8>)> = OnceLock::new();
    PAIR.get_or_init(|| {
        let env = create_env(
            "arena",
            EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
        )
        .unwrap();
        let space = env.action_space();
        // 32x32 RGB with downsample=4 -> 8x8 latent grid (minimum valid 4-level UNet latent grid).
        let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.8);
        let model_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: space.size() },
        )
        .with_latent_channels(4)
        .with_memory_channels(8)
        .with_reward_done(true);
        let model_bytes = build_world_bytes(model_cfg, OdeSolver::Euler, 1, Some(space), 31);
        let vae_bytes = build_vae_bytes(vae_cfg, 37);
        (model_bytes, vae_bytes)
    })
    .clone()
}

fn discrete_world_bytes() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES
        .get_or_init(|| {
            let env = create_env(
                "arena",
                EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
            )
            .unwrap();
            let space = env.action_space();
            let cfg = WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                2,
                WorldActionConfig::Discrete { num_actions: space.size() },
            )
            .with_reward_done(true);
            build_world_bytes(cfg, OdeSolver::Euler, 2, Some(space), 7)
        })
        .clone()
}

fn continuous_world_bytes() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES
        .get_or_init(|| {
            let env = create_env(
                "drive",
                EnvConfig { resolution: [32, 32], continuous: Some(true), ..Default::default() },
            )
            .unwrap();
            let space = env.action_space();
            let cfg = WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                2,
                WorldActionConfig::Continuous { dim: space.size() },
            )
            .with_reward_done(false);
            build_world_bytes(cfg, OdeSolver::Midpoint, 1, Some(space), 19)
        })
        .clone()
}

fn detection_model_bytes() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES
        .get_or_init(|| {
            let mut m = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(3)).unwrap();
            m.set_classes(vec!["a".into(), "b".into()]).unwrap();
            let dir = TestDir::new("wasm-world-detect-reject");
            let path = dir.join("det.folo");
            m.save(&path).unwrap();
            std::fs::read(&path).unwrap()
        })
        .clone()
}

fn pattern_rgba(w: u32, h: u32, offset: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            out.extend_from_slice(&[
                ((x * 7 + offset) % 256) as u8,
                ((y * 11 + offset) % 256) as u8,
                (((x + y) * 5 + offset) % 256) as u8,
                ((x ^ y) % 251) as u8, // varying alpha must be ignored on input
            ]);
        }
    }
    out
}

fn rgb_to_rgba(rgb: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgb.len() / 3 * 4);
    for px in rgb.as_chunks::<3>().0 {
        out.extend_from_slice(&[px[0], px[1], px[2], 255]);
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
fn cpu_discrete_reset_rgba_and_step_match_native_rollout_engine() {
    let bytes = discrete_world_bytes();
    let rt = pollster::block_on(WorldRuntime::load(
        bytes.clone(),
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            precision: WorldPrecisionChoice::Auto,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(2),
            seed: Some(123),
        },
    ))
    .unwrap();
    assert_eq!(rt.backend(), Backend::Cpu);

    // Verify WorldInfo fields and JSON camelCase contract.
    let info = rt.info();
    assert_eq!(
        (
            info.arch.as_str(),
            info.width,
            info.height,
            info.context_frames,
            info.latent_space,
            info.memory_channels,
        ),
        ("folo-world-tiny", 32, 32, 2, false, 0)
    );
    assert_eq!(
        (
            info.default_solver,
            info.default_denoise_steps,
            info.predict_reward,
            info.predict_done,
            info.backend,
            info.precision,
            info.device.as_str(),
        ),
        (OdeSolver::Euler, 2, true, true, Backend::Cpu, WorldPrecision::F32, "cpu")
    );
    assert!(info.params > 0);
    assert!(info.shadow_env.is_none());
    let info_json = serde_json::to_value(&info).unwrap();
    assert_eq!(info_json["width"], 32);
    assert_eq!(info_json["height"], 32);
    assert_eq!(info_json["contextFrames"], 2);
    assert_eq!(info_json["latentSpace"], false);
    assert_eq!(info_json["memoryChannels"], 0);
    assert_eq!(info_json["defaultSolver"], "euler");
    assert_eq!(info_json["defaultDenoiseSteps"], 2);
    assert_eq!(info_json["predictReward"], true);
    assert_eq!(info_json["predictDone"], true);
    assert_eq!(info_json["actionSpace"]["kind"], "discrete");
    assert_eq!(info_json["backend"], "cpu");
    assert_eq!(info_json["precision"], "f32");

    // Native RolloutEngine baseline using the exact same resized multi-frame RGBA inputs.
    let (native_model, _) = load_world_weights_from_bytes(bytes).unwrap();
    let mut native = RolloutEngine::new(native_model, SampleConfig::new(OdeSolver::Euler, 2), 123).unwrap();

    // Seed with 2 non-matching-size RGBA frames (48x40 -> resized to 32x32).
    let f0_rgba = pattern_rgba(48, 40, 0);
    let f1_rgba = pattern_rgba(48, 40, 33);
    rt.reset_rgba(&[&f0_rgba, &f1_rgba], 48, 40, Some(77)).unwrap();
    let f0_rgb = resize_frame(&rgba_to_image(&f0_rgba, 48, 40).unwrap(), [32, 32], ResizeMode::Stretch);
    let f1_rgb = resize_frame(&rgba_to_image(&f1_rgba, 48, 40).unwrap(), [32, 32], ResizeMode::Stretch);
    native.reset_frames(&[f0_rgb, f1_rgb], Some(77)).unwrap();

    // Step across Euler, Midpoint + CFG, and Heun and verify bit-exact RGBA + reward + done parity.
    let cases = [
        (1u32, WorldStepOptions::default(), SampleConfig::new(OdeSolver::Euler, 2)),
        (
            4u32,
            WorldStepOptions {
                solver: Some(OdeSolver::Midpoint),
                denoise_steps: Some(1),
                cfg_scale: Some(1.5),
            },
            SampleConfig::new(OdeSolver::Midpoint, 1).with_cfg_scale(1.5),
        ),
        (
            2u32,
            WorldStepOptions { solver: Some(OdeSolver::Heun), denoise_steps: Some(2), cfg_scale: None },
            SampleConfig::new(OdeSolver::Heun, 2),
        ),
    ];
    for (idx, (act, step_opts, native_cfg)) in cases.into_iter().enumerate() {
        let got = pollster::block_on(rt.step_discrete(act, step_opts)).unwrap();
        let want = native.step_with_config(&Action::Discrete(act), &native_cfg).unwrap();
        assert_eq!((got.step, got.width, got.height), ((idx + 1) as u64, 32, 32));
        assert_eq!(got.rgba, rgb_to_rgba(&want.frame_image().unwrap().data), "step {idx} RGBA mismatch");
        assert_eq!(got.reward, want.reward().unwrap(), "step {idx} reward mismatch");
        assert_eq!(got.done, want.done().unwrap().map(|d| d.is_done()), "step {idx} done mismatch");
        assert!(got.latency_ms >= 0.0);
        assert!(got.real_rgba.is_none());
    }

    // `set_sample_config` updates active defaults reflected by `info()`.
    rt.set_sample_config(Some(OdeSolver::Heun), Some(3), Some(1.25)).unwrap();
    let updated = rt.info();
    assert_eq!((updated.default_solver, updated.default_denoise_steps), (OdeSolver::Heun, 3));
}

#[test]
fn cpu_continuous_step_matches_native_rollout_engine() {
    let bytes = continuous_world_bytes();
    let rt = pollster::block_on(WorldRuntime::load(
        bytes.clone(),
        WorldLoadOptions { backend: BackendChoice::Cpu, seed: Some(55), ..Default::default() },
    ))
    .unwrap();
    let info = rt.info();
    assert_eq!((info.predict_reward, info.predict_done), (false, false));
    assert!(matches!(info.action_space, ActionSpace::Continuous { dim: 2, .. }));

    let (native_model, meta) = load_world_weights_from_bytes(bytes).unwrap();
    let mut native = RolloutEngine::new(
        native_model,
        SampleConfig::new(meta.default_solver, meta.default_denoise_steps),
        55,
    )
    .unwrap();

    let init_rgba = rt.reset_env("drive", 99).unwrap();
    assert_eq!(init_rgba.len(), 32 * 32 * 4);
    assert_eq!(rt.info().shadow_env.as_deref(), Some("drive"));

    let mut shadow_ref =
        create_env("drive", EnvConfig { resolution: [32, 32], continuous: Some(true), ..Default::default() })
            .unwrap();
    let ref_init = shadow_ref.reset(99);
    assert_eq!(init_rgba, rgb_to_rgba(&ref_init.frame.data));
    native.reset_frames(&[ref_init.frame], Some(99)).unwrap();

    // Out-of-bounds continuous action must be rejected BEFORE advancing either model or shadow env.
    let err = pollster::block_on(rt.step_continuous(&[1.5, 0.0], WorldStepOptions::default())).unwrap_err();
    assert!(err.contains("outside active shadow environment"), "{err}");

    for action in [[0.5f32, 0.8], [-0.4, 0.3]] {
        let got = pollster::block_on(rt.step_continuous(&action, WorldStepOptions::default())).unwrap();
        let want = native.step(&Action::Continuous(action.to_vec())).unwrap();
        let ref_env = shadow_ref.step(&Action::Continuous(action.to_vec()));
        assert_eq!(got.rgba, rgb_to_rgba(&want.frame_image().unwrap().data));
        assert_eq!((got.reward, got.done), (None, None));
        assert_eq!(got.real_rgba.as_deref(), Some(rgb_to_rgba(&ref_env.frame.data).as_slice()));
        assert_eq!(got.real_reward, Some(ref_env.reward));
        assert_eq!(got.real_done, Some(ref_env.done.is_done()));
    }
}

#[test]
fn reset_env_fork_restore_and_bounded_snapshots() {
    let rt = pollster::block_on(WorldRuntime::load(
        discrete_world_bytes(),
        WorldLoadOptions { backend: BackendChoice::Cpu, denoise_steps: Some(1), ..Default::default() },
    ))
    .unwrap();

    // Seeding a 9-action Arena model with 3-action `breakout` must be rejected so Real & Model stay in sync.
    let mismatch = rt.reset_env("breakout", 5).unwrap_err();
    assert!(mismatch.contains("does not match model"), "{mismatch}");
    assert_eq!(rt.info().shadow_env, None);

    // Seed from matching built-in pure-Rust `arena` environment.
    let arena_init = rt.reset_env("arena", 42).unwrap();
    assert_eq!(arena_init.len(), 32 * 32 * 4);
    assert_eq!(rt.info().shadow_env.as_deref(), Some("arena"));

    let s1 = pollster::block_on(rt.step_discrete(1, WorldStepOptions::default())).unwrap();
    assert_eq!(s1.step, 1);
    assert!(s1.real_rgba.is_some());

    // Fork at step 1, run branch A (action 2 -> 3), restore same handle, run branch B (action 5 -> 6),
    // restore again and replay branch A — both model RGBA AND shadow env real_rgba must match bit-for-bit!
    let h = rt.fork();
    let a1 = pollster::block_on(rt.step_discrete(2, WorldStepOptions::default())).unwrap();
    let a2 = pollster::block_on(rt.step_discrete(3, WorldStepOptions::default())).unwrap();

    rt.restore(h).unwrap();
    let b1 = pollster::block_on(rt.step_discrete(5, WorldStepOptions::default())).unwrap();
    assert_eq!(b1.step, 2);
    assert_ne!(b1.rgba, a1.rgba, "different actions from the same fork should diverge");
    assert_ne!(b1.real_rgba, a1.real_rgba, "shadow env must also branch counterfactually");

    rt.restore(h).unwrap();
    let a1_replay = pollster::block_on(rt.step_discrete(2, WorldStepOptions::default())).unwrap();
    let a2_replay = pollster::block_on(rt.step_discrete(3, WorldStepOptions::default())).unwrap();
    assert_eq!(
        (a1_replay.step, a1_replay.rgba, a1_replay.reward, a1_replay.done),
        (a1.step, a1.rgba, a1.reward, a1.done)
    );
    assert_eq!(a1_replay.real_rgba, a1.real_rgba);
    assert_eq!((a2_replay.step, a2_replay.rgba, a2_replay.real_rgba), (a2.step, a2.rgba, a2.real_rgba));

    // Dropping the handle makes restore fail; unknown handle 0 also fails cleanly.
    rt.drop_snapshot(h);
    assert!(rt.restore(h).is_err());
    assert!(rt.restore(0).is_err());
    assert!(rt.restore(999_999).is_err());

    // Snapshot map stays strictly bounded at MAX_WORLD_SNAPSHOTS by evicting oldest handles.
    let mut handles = Vec::new();
    for _ in 0..(MAX_WORLD_SNAPSHOTS + 5) {
        handles.push(rt.fork());
    }
    assert_eq!(rt.snapshot_count(), MAX_WORLD_SNAPSHOTS);
    assert!(rt.restore(handles[0]).is_err(), "oldest handle should have been evicted");
    assert!(rt.restore(handles[4]).is_err(), "fifth oldest handle should have been evicted");
    assert!(rt.restore(handles[5]).is_ok(), "newest MAX_WORLD_SNAPSHOTS handles must remain valid");
    assert!(rt.restore(*handles.last().unwrap()).is_ok());

    // `reset_rgba` clears shadow_env cleanly.
    let raw = pattern_rgba(32, 32, 1);
    rt.reset_rgba(&[&raw], 32, 32, None).unwrap();
    assert!(rt.info().shadow_env.is_none());
}

#[test]
fn rejects_non_world_files_and_invalid_options_and_actions() {
    // Non-world (detection) `.folo` file and garbage bytes reject cleanly.
    let det_err = pollster::block_on(WorldRuntime::load(
        detection_model_bytes(),
        WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .err()
    .unwrap();
    assert!(det_err.contains("world"), "expected world task mismatch error, got: {det_err}");
    assert!(
        pollster::block_on(WorldRuntime::load(
            b"not a folo file".to_vec(),
            WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
        ))
        .is_err()
    );

    // Invalid load options reject before touching the model.
    assert!(
        pollster::block_on(WorldRuntime::load(
            discrete_world_bytes(),
            WorldLoadOptions { backend: BackendChoice::Cpu, denoise_steps: Some(0), ..Default::default() },
        ))
        .is_err()
    );

    // JS JSON options parsing + unknown enum rejection.
    let lo: WorldLoadOptions = serde_json::from_str(
        r#"{"backend":"webgpu","precision":"f16","solver":"heun","denoiseSteps":3,"seed":7,"extra":1}"#,
    )
    .unwrap();
    assert_eq!(
        (lo.backend, lo.precision, lo.solver, lo.denoise_steps, lo.seed),
        (BackendChoice::Webgpu, WorldPrecisionChoice::F16, Some(OdeSolver::Heun), Some(3), Some(7))
    );
    assert!(serde_json::from_str::<WorldLoadOptions>(r#"{"precision":"int8"}"#).is_err());
    assert!(serde_json::from_str::<WorldLoadOptions>(r#"{"solver":"rk4"}"#).is_err());

    let so: WorldStepOptions =
        serde_json::from_str(r#"{"solver":"midpoint","denoiseSteps":2,"cfgScale":1.5,"unknown":true}"#)
            .unwrap();
    assert_eq!((so.solver, so.denoise_steps, so.cfg_scale), (Some(OdeSolver::Midpoint), Some(2), Some(1.5)));

    let rt = pollster::block_on(WorldRuntime::load(
        discrete_world_bytes(),
        WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    assert!(rt.reset_rgba(&[], 32, 32, None).is_err());
    assert!(rt.reset_rgba(&[&[0u8; 10]], 32, 32, None).is_err());
    assert!(rt.reset_rgba(&[&[]], 0, 32, None).is_err());
    assert!(rt.reset_env("nonexistent_env", 0).is_err());

    // Out-of-range discrete action and mismatched continuous action reject cleanly.
    assert!(pollster::block_on(rt.step_discrete(99, WorldStepOptions::default())).is_err());
    assert!(pollster::block_on(rt.step_continuous(&[0.0, 0.0], WorldStepOptions::default())).is_err());

    // Invalid step / sample config options reject cleanly.
    for bad in [
        WorldStepOptions { denoise_steps: Some(0), ..Default::default() },
        WorldStepOptions { cfg_scale: Some(-0.5), ..Default::default() },
        WorldStepOptions { cfg_scale: Some(f32::NAN), ..Default::default() },
        WorldStepOptions { cfg_scale: Some(f32::INFINITY), ..Default::default() },
    ] {
        assert!(pollster::block_on(rt.step_discrete(0, bad.clone())).is_err(), "{bad:?}");
        assert!(rt.set_sample_config(bad.solver, bad.denoise_steps, bad.cfg_scale).is_err(), "{bad:?}");
    }

    // Continuous model rejects discrete actions, wrong length, and non-finite elements.
    let crt = pollster::block_on(WorldRuntime::load(
        continuous_world_bytes(),
        WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .unwrap();
    assert!(pollster::block_on(crt.step_discrete(0, WorldStepOptions::default())).is_err());
    assert!(pollster::block_on(crt.step_continuous(&[0.0], WorldStepOptions::default())).is_err());
    assert!(pollster::block_on(crt.step_continuous(&[f32::NAN, 0.0], WorldStepOptions::default())).is_err());
    assert!(
        pollster::block_on(crt.step_continuous(&[0.0, f32::INFINITY], WorldStepOptions::default())).is_err()
    );
}

#[test]
fn gpu_parity_with_cpu_and_f16_precision_option() {
    let bytes = discrete_world_bytes();

    // Requesting f16 on CPU must fall back to f32 and explain why.
    let cpu_f16 = pollster::block_on(WorldRuntime::load(
        bytes.clone(),
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            precision: WorldPrecisionChoice::F16,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(2),
            seed: Some(11),
        },
    ))
    .unwrap();
    let cinfo = cpu_f16.info();
    assert_eq!((cinfo.backend, cinfo.precision), (Backend::Cpu, WorldPrecision::F32));
    assert!(cinfo.precision_fallback.as_deref().is_some_and(|w| w.contains("GPU")), "{cinfo:?}");

    if !has_gpu() {
        return;
    }

    let gpu_f32 = pollster::block_on(WorldRuntime::load(
        bytes.clone(),
        WorldLoadOptions {
            backend: BackendChoice::Webgpu,
            precision: WorldPrecisionChoice::F32,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(2),
            seed: Some(11),
        },
    ))
    .unwrap();
    assert_eq!(gpu_f32.backend(), Backend::Webgpu);
    assert_eq!(gpu_f32.info().precision, WorldPrecision::F32);
    assert_eq!(gpu_f32.info().device, "gpu:0");

    // Seed both CPU and WebGPU runtimes identically via `reset_env("arena", 42)`.
    let init_c = cpu_f16.reset_env("arena", 42).unwrap();
    let init_g = gpu_f32.reset_env("arena", 42).unwrap();
    assert_eq!(init_c, init_g);

    for act in [1u32, 3, 2] {
        let sc = pollster::block_on(cpu_f16.step_discrete(act, WorldStepOptions::default())).unwrap();
        let sg = pollster::block_on(gpu_f32.step_discrete(act, WorldStepOptions::default())).unwrap();
        assert_eq!((sg.step, sg.width, sg.height), (sc.step, sc.width, sc.height));
        assert_eq!(sg.rgba.len(), sc.rgba.len());
        let max_px_diff = sg.rgba.iter().zip(&sc.rgba).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_px_diff <= 2, "GPU vs CPU RGBA max diff {max_px_diff} > 2 on action {act}");
        let rc = sc.reward.unwrap();
        let rg = sg.reward.unwrap();
        assert!((rg - rc).abs() < 5e-3, "GPU vs CPU reward diff: gpu={rg}, cpu={rc}");
        assert_eq!(sg.done, sc.done);
    }

    // Also test WebGPU `precision: "f16"` load + step (or clean fallback if adapter lacks shader-f16).
    let gpu_f16 = pollster::block_on(WorldRuntime::load(
        bytes,
        WorldLoadOptions {
            backend: BackendChoice::Webgpu,
            precision: WorldPrecisionChoice::F16,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(1),
            seed: Some(11),
        },
    ))
    .unwrap();
    let ginfo = gpu_f16.info();
    if let Some(why) = &ginfo.precision_fallback {
        eprintln!("note: {why}");
    } else {
        assert_eq!(ginfo.precision, WorldPrecision::F16);
    }
    let _ = gpu_f16.reset_env("arena", 42).unwrap();
    let sf16 = pollster::block_on(gpu_f16.step_discrete(1, WorldStepOptions::default())).unwrap();
    assert_eq!(sf16.rgba.len(), 32 * 32 * 4);
    assert!(sf16.reward.is_some_and(f32::is_finite));
}

#[test]
fn latent_load_with_vae_step_info_and_fork_restore_determinism() {
    let (model_bytes, vae_bytes) = latent_world_and_vae_bytes();

    let rt = pollster::block_on(WorldRuntime::load_with_vae(
        &model_bytes,
        &vae_bytes,
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            precision: WorldPrecisionChoice::Auto,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(1),
            seed: Some(71),
        },
    ))
    .unwrap();
    assert_eq!(rt.backend(), Backend::Cpu);

    // Verify WorldInfo reports latent_space=true, memory_channels=8, and includes VAE parameters.
    let info = rt.info();
    assert_eq!(
        (
            info.width,
            info.height,
            info.latent_space,
            info.memory_channels,
            info.predict_reward,
            info.predict_done
        ),
        (32, 32, true, 8, true, true)
    );
    let info_json = serde_json::to_value(&info).unwrap();
    assert_eq!(info_json["width"], 32);
    assert_eq!(info_json["height"], 32);
    assert_eq!(info_json["latentSpace"], true);
    assert_eq!(info_json["memoryChannels"], 8);

    // Native LatentFlowWorldModel + RolloutEngine baseline for bit-exact parity.
    let (native_flow, _) = load_world_weights_from_bytes(model_bytes.clone()).unwrap();
    let (native_vae, _) = load_world_vae_from_bytes(vae_bytes.clone()).unwrap();
    let expected_params = native_flow.num_parameters() + native_vae.num_parameters();
    assert_eq!(info.params, expected_params);
    let native_latent = LatentFlowWorldModel::new(native_flow, native_vae).unwrap();
    let mut native = RolloutEngine::new(native_latent, SampleConfig::new(OdeSolver::Euler, 1), 71).unwrap();

    let f0 = pattern_rgba(32, 32, 3);
    let f1 = pattern_rgba(32, 32, 17);
    rt.reset_rgba(&[&f0, &f1], 32, 32, Some(101)).unwrap();
    native
        .reset_frames(&[rgba_to_image(&f0, 32, 32).unwrap(), rgba_to_image(&f1, 32, 32).unwrap()], Some(101))
        .unwrap();

    // Advance one step so recurrent memory state is non-zero before forking.
    let s1 = pollster::block_on(rt.step_discrete(1, WorldStepOptions::default())).unwrap();
    let n1 = native.step(&Action::Discrete(1)).unwrap();
    assert_eq!((s1.step, s1.width, s1.height), (1, 32, 32));
    assert_eq!(s1.rgba, rgb_to_rgba(&n1.frame_image().unwrap().data));
    assert_eq!(s1.reward, n1.reward().unwrap());
    assert_eq!(s1.done, n1.done().unwrap().map(|d| d.is_done()));

    // O(1) fork / restore must preserve latent context AND recurrent SpatialMemoryCell state bit-for-bit.
    let snap = rt.fork();
    let a1 = pollster::block_on(rt.step_discrete(2, WorldStepOptions::default())).unwrap();
    let a2 = pollster::block_on(rt.step_discrete(4, WorldStepOptions::default())).unwrap();

    rt.restore(snap).unwrap();
    let b1 = pollster::block_on(rt.step_discrete(6, WorldStepOptions::default())).unwrap();
    assert_eq!(b1.step, 2);
    assert_ne!(b1.rgba, a1.rgba, "different actions from the same latent fork must diverge");

    rt.restore(snap).unwrap();
    let a1_replay = pollster::block_on(rt.step_discrete(2, WorldStepOptions::default())).unwrap();
    let a2_replay = pollster::block_on(rt.step_discrete(4, WorldStepOptions::default())).unwrap();
    assert_eq!(
        (a1_replay.step, a1_replay.rgba, a1_replay.reward, a1_replay.done),
        (a1.step, a1.rgba, a1.reward, a1.done)
    );
    assert_eq!(
        (a2_replay.step, a2_replay.rgba, a2_replay.reward, a2_replay.done),
        (a2.step, a2.rgba, a2.reward, a2.done)
    );

    // Also verify WebGPU f32 & f16 paths for LatentFlowWorldModel + WorldVae when a hardware adapter is present.
    if !has_gpu() {
        return;
    }
    let gpu_rt = pollster::block_on(WorldRuntime::load_with_vae(
        &model_bytes,
        &vae_bytes,
        WorldLoadOptions {
            backend: BackendChoice::Webgpu,
            precision: WorldPrecisionChoice::F32,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(1),
            seed: Some(71),
        },
    ))
    .unwrap();
    assert_eq!(gpu_rt.backend(), Backend::Webgpu);
    assert!(gpu_rt.info().latent_space);
    assert_eq!(gpu_rt.info().memory_channels, 8);
    gpu_rt.reset_rgba(&[&f0, &f1], 32, 32, Some(101)).unwrap();
    let gs1 = pollster::block_on(gpu_rt.step_discrete(1, WorldStepOptions::default())).unwrap();
    assert_eq!(gs1.rgba.len(), 32 * 32 * 4);
    let max_diff = gs1.rgba.iter().zip(&s1.rgba).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    assert!(max_diff <= 2, "latent WebGPU vs CPU RGBA max diff {max_diff} > 2");

    let gpu_f16 = pollster::block_on(WorldRuntime::load_with_vae(
        &model_bytes,
        &vae_bytes,
        WorldLoadOptions {
            backend: BackendChoice::Webgpu,
            precision: WorldPrecisionChoice::F16,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(1),
            seed: Some(71),
        },
    ))
    .unwrap();
    gpu_f16.reset_rgba(&[&f0, &f1], 32, 32, Some(101)).unwrap();
    let gf16 = pollster::block_on(gpu_f16.step_discrete(1, WorldStepOptions::default())).unwrap();
    assert_eq!(gf16.rgba.len(), 32 * 32 * 4);
    assert!(gf16.reward.is_some_and(f32::is_finite));
}

#[test]
fn rejects_latent_model_without_vae_and_mismatched_vae_pairs() {
    let (model_bytes, vae_bytes) = latent_world_and_vae_bytes();

    // Passing a latent-space model to `WorldRuntime::load` without VAE weights must fail clearly.
    let err = pollster::block_on(WorldRuntime::load(
        model_bytes.clone(),
        WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .err()
    .unwrap();
    assert!(
        err.contains("load_with_vae") && err.contains("latent"),
        "expected clear latent/load_with_vae guidance, got: {err}"
    );

    // Passing a pixel-space model to `load_with_vae` must also reject cleanly.
    let px_err = pollster::block_on(WorldRuntime::load_with_vae(
        &discrete_world_bytes(),
        &vae_bytes,
        WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .err()
    .unwrap();
    assert!(px_err.contains("pixel-space") || px_err.contains("latent_space"), "{px_err}");

    // Mismatched VAE `latent_channels` (8 vs model's 4) must reject cleanly.
    let bad_vae = build_vae_bytes(WorldVaeConfig::new(8, 4).with_base_channels(8).with_groups(4), 91);
    let ch_err = pollster::block_on(WorldRuntime::load_with_vae(
        &model_bytes,
        &bad_vae,
        WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .err()
    .unwrap();
    assert!(ch_err.contains("latent_channels"), "{ch_err}");

    // Non-VAE bytes passed as `vae_bytes` must reject cleanly.
    let not_vae_err = pollster::block_on(WorldRuntime::load_with_vae(
        &model_bytes,
        &discrete_world_bytes(),
        WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    ))
    .err()
    .unwrap();
    assert!(not_vae_err.contains("world-vae"), "{not_vae_err}");
}

#[test]
fn pixel_recurrent_memory_steps_and_fork_restore_preserve_memory() {
    let cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 16],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(8)
    .with_reward_done(true);
    let bytes = build_world_bytes(cfg, OdeSolver::Euler, 1, None, 53);

    let rt = pollster::block_on(WorldRuntime::load(
        bytes.clone(),
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            denoise_steps: Some(1),
            seed: Some(13),
            ..Default::default()
        },
    ))
    .unwrap();
    let info = rt.info();
    assert_eq!((info.width, info.height, info.latent_space, info.memory_channels), (16, 16, false, 8));
    let json = serde_json::to_value(&info).unwrap();
    assert_eq!(json["latentSpace"], false);
    assert_eq!(json["memoryChannels"], 8);

    // Native baseline check.
    let (native_model, _) = load_world_weights_from_bytes(bytes).unwrap();
    let mut native = RolloutEngine::new(native_model, SampleConfig::new(OdeSolver::Euler, 1), 13).unwrap();

    let f0 = pattern_rgba(16, 16, 5);
    let f1 = pattern_rgba(16, 16, 21);
    rt.reset_rgba(&[&f0, &f1], 16, 16, Some(29)).unwrap();
    native
        .reset_frames(&[rgba_to_image(&f0, 16, 16).unwrap(), rgba_to_image(&f1, 16, 16).unwrap()], Some(29))
        .unwrap();

    let s1 = pollster::block_on(rt.step_discrete(1, WorldStepOptions::default())).unwrap();
    let n1 = native.step(&Action::Discrete(1)).unwrap();
    assert_eq!(s1.rgba, rgb_to_rgba(&n1.frame_image().unwrap().data));

    // Fork with live non-zero ConvGRU memory, diverge along branch B, restore, and verify branch A is bit-exact.
    let snap = rt.fork();
    let a1 = pollster::block_on(rt.step_discrete(2, WorldStepOptions::default())).unwrap();
    let a2 = pollster::block_on(rt.step_discrete(3, WorldStepOptions::default())).unwrap();

    rt.restore(snap).unwrap();
    let b1 = pollster::block_on(rt.step_discrete(0, WorldStepOptions::default())).unwrap();
    let _b2 = pollster::block_on(rt.step_discrete(1, WorldStepOptions::default())).unwrap();
    assert_ne!(b1.rgba, a1.rgba);

    rt.restore(snap).unwrap();
    let a1_again = pollster::block_on(rt.step_discrete(2, WorldStepOptions::default())).unwrap();
    let a2_again = pollster::block_on(rt.step_discrete(3, WorldStepOptions::default())).unwrap();
    assert_eq!(
        (a1_again.step, a1_again.rgba, a1_again.reward, a1_again.done),
        (a1.step, a1.rgba, a1.reward, a1.done)
    );
    assert_eq!(
        (a2_again.step, a2_again.rgba, a2_again.reward, a2_again.done),
        (a2.step, a2.rgba, a2.reward, a2.done)
    );
}

#[test]
fn non_square_rectangular_models_load_and_step_cleanly() {
    // 1. Pixel-space 16x8 rectangular model.
    let px_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 8],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(4)
    .with_reward_done(true);
    let px_bytes = build_world_bytes(px_cfg, OdeSolver::Euler, 1, None, 61);
    let px_rt = pollster::block_on(WorldRuntime::load(
        px_bytes.clone(),
        WorldLoadOptions { backend: BackendChoice::Cpu, seed: Some(17), ..Default::default() },
    ))
    .unwrap();
    let px_info = px_rt.info();
    assert_eq!(
        (px_info.width, px_info.height, px_info.latent_space, px_info.memory_channels),
        (16, 8, false, 4)
    );
    let px_json = serde_json::to_value(&px_info).unwrap();
    assert_eq!((px_json["width"].as_u64(), px_json["height"].as_u64()), (Some(16), Some(8)));

    let (native_px, _) = load_world_weights_from_bytes(px_bytes).unwrap();
    let mut native_px_eng =
        RolloutEngine::new(native_px, SampleConfig::new(OdeSolver::Euler, 1), 17).unwrap();

    let rect_f0 = pattern_rgba(16, 8, 2);
    let rect_f1 = pattern_rgba(16, 8, 9);
    px_rt.reset_rgba(&[&rect_f0, &rect_f1], 16, 8, Some(44)).unwrap();
    native_px_eng
        .reset_frames(
            &[rgba_to_image(&rect_f0, 16, 8).unwrap(), rgba_to_image(&rect_f1, 16, 8).unwrap()],
            Some(44),
        )
        .unwrap();

    let px_step = pollster::block_on(px_rt.step_discrete(2, WorldStepOptions::default())).unwrap();
    let native_px_step = native_px_eng.step(&Action::Discrete(2)).unwrap();
    assert_eq!((px_step.width, px_step.height, px_step.rgba.len()), (16, 8, 16 * 8 * 4));
    assert_eq!(px_step.rgba, rgb_to_rgba(&native_px_step.frame_image().unwrap().data));

    // 2. Latent-space 64x32 rectangular model (downsample=4 -> 16x8 latent grid).
    let lat_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [64, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_latent_channels(4)
    .with_memory_channels(4);
    let lat_bytes = build_world_bytes(lat_cfg, OdeSolver::Euler, 1, None, 67);
    let vae_bytes = build_vae_bytes(WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4), 73);
    let lat_rt = pollster::block_on(WorldRuntime::load_with_vae(
        &lat_bytes,
        &vae_bytes,
        WorldLoadOptions { backend: BackendChoice::Cpu, seed: Some(23), ..Default::default() },
    ))
    .unwrap();
    let lat_info = lat_rt.info();
    assert_eq!(
        (lat_info.width, lat_info.height, lat_info.latent_space, lat_info.memory_channels),
        (64, 32, true, 4)
    );
    let lat_f0 = pattern_rgba(64, 32, 4);
    lat_rt.reset_rgba(&[&lat_f0], 64, 32, Some(88)).unwrap();
    let lat_step = pollster::block_on(lat_rt.step_discrete(1, WorldStepOptions::default())).unwrap();
    assert_eq!((lat_step.width, lat_step.height, lat_step.rgba.len()), (64, 32, 64 * 32 * 4));
}
