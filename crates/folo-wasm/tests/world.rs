//! Native integration tests for `folo-wasm`'s [`WorldRuntime`] (rollouts, VAE latent models,
//! recurrent memory, rectangular frames, snapshots, GPU f32/f16 parity, and MPC planning).

use std::sync::OnceLock;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::world::{Action, ActionSpace, EnvConfig, ResizeMode, create_env, resize_frame};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::{FoloModel, ModelConfig};
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{
    Backend, BackendChoice, MAX_WORLD_SNAPSHOTS, WorldActionValue, WorldLoadOptions, WorldPlanOptions,
    WorldPlanStrategy, WorldPrecision, WorldPrecisionChoice, WorldRuntime, WorldStepOptions,
};
use folo_world::{
    FlowWorldModel, LatentFlowWorldModel, OdeSolver, PlannerConfig, PlannerKind, RolloutEngine, SampleConfig,
    WorldActionConfig, WorldModelConfig, WorldPlanner, WorldScale, WorldVae, WorldVaeConfig, WorldVaeMeta,
    WorldWeightsMeta, load_world_vae_from_bytes, load_world_weights_from_bytes, write_world_vae_to_bytes,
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
    let mut rng = Rng::seed(seed.wrapping_add(101));
    let _g = no_grad();
    for (name, p) in model.named_parameters() {
        if name.starts_with("out_conv.")
            || name.contains("film.proj.")
            || name.contains("fuse_out.")
            || name.contains("reward_done_head.")
        {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.14, &mut rng)).unwrap();
        }
    }
    write_world_weights_to_bytes(&model, &WorldWeightsMeta::new(cfg, solver, steps, space).unwrap(), None)
        .unwrap()
}

fn build_vae_bytes(cfg: WorldVaeConfig, seed: u64) -> Vec<u8> {
    let vae = WorldVae::new(cfg.clone(), &mut Rng::seed(seed)).unwrap();
    write_world_vae_to_bytes(&vae, &WorldVaeMeta::new(cfg).unwrap(), None).unwrap()
}

fn env_space(env_id: &str, continuous: bool) -> ActionSpace {
    create_env(env_id, EnvConfig { resolution: [32, 32], continuous: Some(continuous), ..Default::default() })
        .unwrap()
        .action_space()
}

fn discrete_world_bytes() -> Vec<u8> {
    static B: OnceLock<Vec<u8>> = OnceLock::new();
    B.get_or_init(|| {
        let space = env_space("arena", false);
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

fn breakout_world_bytes() -> Vec<u8> {
    static B: OnceLock<Vec<u8>> = OnceLock::new();
    B.get_or_init(|| {
        let space = env_space("breakout", false);
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: space.size() },
        )
        .with_reward_done(true);
        build_world_bytes(cfg, OdeSolver::Euler, 1, Some(space), 17)
    })
    .clone()
}

fn continuous_world_bytes() -> Vec<u8> {
    static B: OnceLock<Vec<u8>> = OnceLock::new();
    B.get_or_init(|| {
        let space = env_space("drive", true);
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Continuous { dim: space.size() },
        )
        .with_reward_done(true);
        build_world_bytes(cfg, OdeSolver::Midpoint, 1, Some(space), 19)
    })
    .clone()
}

fn latent_world_and_vae_bytes(env_id: &str) -> (Vec<u8>, Vec<u8>) {
    let space = env_space(env_id, false);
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
    (build_world_bytes(model_cfg, OdeSolver::Euler, 1, Some(space), 31), build_vae_bytes(vae_cfg, 37))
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

fn rgb_to_rgba(rgb: &[u8]) -> Vec<u8> {
    rgb.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect()
}

fn has_gpu() -> bool {
    matches!(folo_gpu::GpuContext::shared(), Ok(ctx) if ctx.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok())
}

fn load_world(bytes: Vec<u8>, opts: WorldLoadOptions) -> WorldRuntime {
    pollster::block_on(WorldRuntime::load(bytes, opts)).unwrap()
}

fn assert_fork_restore_determinism(
    rt: &WorldRuntime,
    a1_act: u32,
    a2_act: u32,
    b_act: u32,
    expect_shadow: bool,
) {
    let h = rt.fork();
    let a1 = pollster::block_on(rt.step_discrete(a1_act, WorldStepOptions::default())).unwrap();
    let a2 = pollster::block_on(rt.step_discrete(a2_act, WorldStepOptions::default())).unwrap();

    rt.restore(h).unwrap();
    let b1 = pollster::block_on(rt.step_discrete(b_act, WorldStepOptions::default())).unwrap();
    assert_eq!(b1.step, a1.step);
    assert_ne!(b1.rgba, a1.rgba, "different actions from the same fork should diverge");
    if expect_shadow {
        assert_ne!(b1.real_rgba, a1.real_rgba, "shadow env must also diverge");
    }

    rt.restore(h).unwrap();
    let a1_r = pollster::block_on(rt.step_discrete(a1_act, WorldStepOptions::default())).unwrap();
    let a2_r = pollster::block_on(rt.step_discrete(a2_act, WorldStepOptions::default())).unwrap();
    assert_eq!(
        (a1_r.step, a1_r.rgba, a1_r.reward, a1_r.done, a1_r.real_rgba),
        (a1.step, a1.rgba, a1.reward, a1.done, a1.real_rgba)
    );
    assert_eq!(
        (a2_r.step, a2_r.rgba, a2_r.reward, a2_r.done, a2_r.real_rgba),
        (a2.step, a2.rgba, a2.reward, a2.done, a2.real_rgba)
    );
    rt.drop_snapshot(h);
    assert!(rt.restore(h).is_err());
}

#[test]
fn cpu_discrete_and_continuous_rollouts_match_native_engine() {
    let bytes = discrete_world_bytes();
    let rt = load_world(
        bytes.clone(),
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(2),
            seed: Some(123),
            ..Default::default()
        },
    );
    let info = rt.info();
    assert_eq!(
        (
            info.arch.as_str(),
            info.width,
            info.height,
            info.context_frames,
            info.latent_space,
            info.memory_channels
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
            info.precision
        ),
        (OdeSolver::Euler, 2, true, true, Backend::Cpu, WorldPrecision::F32)
    );
    assert!(info.params > 0 && info.shadow_env.is_none());
    let j = serde_json::to_value(&info).unwrap();
    assert_eq!(
        (&j["width"], &j["contextFrames"], &j["latentSpace"], &j["defaultSolver"], &j["actionSpace"]["kind"]),
        (
            &serde_json::json!(32),
            &serde_json::json!(2),
            &serde_json::json!(false),
            &serde_json::json!("euler"),
            &serde_json::json!("discrete")
        )
    );

    let (native_model, _) = load_world_weights_from_bytes(bytes).unwrap();
    let mut native = RolloutEngine::new(native_model, SampleConfig::new(OdeSolver::Euler, 2), 123).unwrap();
    let (f0, f1) = (pattern_rgba(48, 40, 0), pattern_rgba(48, 40, 33));
    rt.reset_rgba(&[&f0, &f1], 48, 40, Some(77)).unwrap();
    native
        .reset_frames(
            &[
                resize_frame(&rgba_to_image(&f0, 48, 40).unwrap(), [32, 32], ResizeMode::Stretch),
                resize_frame(&rgba_to_image(&f1, 48, 40).unwrap(), [32, 32], ResizeMode::Stretch),
            ],
            Some(77),
        )
        .unwrap();

    for (idx, (act, step_opts, native_cfg)) in [
        (1u32, WorldStepOptions::default(), SampleConfig::new(OdeSolver::Euler, 2)),
        (
            4,
            WorldStepOptions {
                solver: Some(OdeSolver::Midpoint),
                denoise_steps: Some(1),
                cfg_scale: Some(1.5),
            },
            SampleConfig::new(OdeSolver::Midpoint, 1).with_cfg_scale(1.5),
        ),
        (
            2,
            WorldStepOptions { solver: Some(OdeSolver::Heun), denoise_steps: Some(2), cfg_scale: None },
            SampleConfig::new(OdeSolver::Heun, 2),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let got = pollster::block_on(rt.step_discrete(act, step_opts)).unwrap();
        let want = native.step_with_config(&Action::Discrete(act), &native_cfg).unwrap();
        assert_eq!(
            (got.step, got.width, got.height, got.real_rgba.is_none()),
            ((idx + 1) as u64, 32, 32, true)
        );
        assert_eq!(got.rgba, rgb_to_rgba(&want.frame_image().unwrap().data));
        assert_eq!(
            (got.reward, got.done),
            (want.reward().unwrap(), want.done().unwrap().map(|d| d.is_done()))
        );
    }
    rt.set_sample_config(Some(OdeSolver::Heun), Some(3), Some(1.25)).unwrap();
    assert_eq!((rt.info().default_solver, rt.info().default_denoise_steps), (OdeSolver::Heun, 3));

    // Continuous (`drive`) + shadow env + out-of-bounds rejection.
    let cbytes = continuous_world_bytes();
    let crt = load_world(
        cbytes.clone(),
        WorldLoadOptions { backend: BackendChoice::Cpu, seed: Some(55), ..Default::default() },
    );
    assert!(matches!(crt.info().action_space, ActionSpace::Continuous { dim: 2, .. }));
    let init_rgba = crt.reset_env("drive", 99).unwrap();
    assert_eq!(crt.info().shadow_env.as_deref(), Some("drive"));
    let (nm, meta) = load_world_weights_from_bytes(cbytes).unwrap();
    let mut ncont =
        RolloutEngine::new(nm, SampleConfig::new(meta.default_solver, meta.default_denoise_steps), 55)
            .unwrap();
    let mut shadow =
        create_env("drive", EnvConfig { resolution: [32, 32], continuous: Some(true), ..Default::default() })
            .unwrap();
    let ref_init = shadow.reset(99);
    assert_eq!(init_rgba, rgb_to_rgba(&ref_init.frame.data));
    ncont.reset_frames(&[ref_init.frame], Some(99)).unwrap();

    assert!(
        pollster::block_on(crt.step_continuous(&[1.5, 0.0], WorldStepOptions::default()))
            .unwrap_err()
            .contains("outside active shadow environment")
    );
    for action in [[0.5f32, 0.8], [-0.4, 0.3]] {
        let got = pollster::block_on(crt.step_continuous(&action, WorldStepOptions::default())).unwrap();
        let want = ncont.step(&Action::Continuous(action.to_vec())).unwrap();
        let ref_env = shadow.step(&Action::Continuous(action.to_vec()));
        assert_eq!(got.rgba, rgb_to_rgba(&want.frame_image().unwrap().data));
        assert_eq!(
            (got.real_rgba.as_deref(), got.real_reward, got.real_done),
            (
                Some(rgb_to_rgba(&ref_env.frame.data).as_slice()),
                Some(ref_env.reward),
                Some(ref_env.done.is_done())
            )
        );
    }
}

#[test]
fn snapshots_shadow_env_and_validation_errors() {
    let rt = load_world(
        discrete_world_bytes(),
        WorldLoadOptions { backend: BackendChoice::Cpu, denoise_steps: Some(1), ..Default::default() },
    );
    assert!(rt.reset_env("breakout", 5).unwrap_err().contains("does not match model"));
    assert_eq!(rt.reset_env("arena", 42).unwrap().len(), 32 * 32 * 4);
    assert!(
        pollster::block_on(rt.step_discrete(1, WorldStepOptions::default())).unwrap().real_rgba.is_some()
    );

    assert_fork_restore_determinism(&rt, 2, 3, 5, true);
    assert!(rt.restore(0).is_err() && rt.restore(999_999).is_err());

    let handles: Vec<u32> = (0..MAX_WORLD_SNAPSHOTS + 5).map(|_| rt.fork()).collect();
    assert_eq!(rt.snapshot_count(), MAX_WORLD_SNAPSHOTS);
    assert!(
        rt.restore(handles[0]).is_err() && rt.restore(handles[4]).is_err() && rt.restore(handles[5]).is_ok()
    );

    rt.reset_rgba(&[&pattern_rgba(32, 32, 1)], 32, 32, None).unwrap();
    assert!(rt.info().shadow_env.is_none());

    // Non-world file, garbage bytes, invalid options & actions reject cleanly.
    let det_bytes = {
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(3)).unwrap();
        m.set_classes(vec!["a".into(), "b".into()]).unwrap();
        let dir = TestDir::new("wasm-world-detect-reject");
        let p = dir.join("det.folo");
        m.save(&p).unwrap();
        std::fs::read(&p).unwrap()
    };
    assert!(
        pollster::block_on(WorldRuntime::load(
            det_bytes,
            WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() }
        ))
        .err()
        .unwrap()
        .contains("world")
    );
    assert!(
        pollster::block_on(WorldRuntime::load(
            b"not a folo file".to_vec(),
            WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() }
        ))
        .is_err()
    );
    assert!(
        pollster::block_on(WorldRuntime::load(
            discrete_world_bytes(),
            WorldLoadOptions { backend: BackendChoice::Cpu, denoise_steps: Some(0), ..Default::default() }
        ))
        .is_err()
    );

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
        serde_json::from_str(r#"{"solver":"midpoint","denoiseSteps":2,"cfgScale":1.5}"#).unwrap();
    assert_eq!((so.solver, so.denoise_steps, so.cfg_scale), (Some(OdeSolver::Midpoint), Some(2), Some(1.5)));

    assert!(
        rt.reset_rgba(&[], 32, 32, None).is_err()
            && rt.reset_rgba(&[&[0u8; 10]], 32, 32, None).is_err()
            && rt.reset_env("nonexistent_env", 0).is_err()
    );
    assert!(pollster::block_on(rt.step_discrete(99, WorldStepOptions::default())).is_err());
    assert!(pollster::block_on(rt.step_continuous(&[0.0, 0.0], WorldStepOptions::default())).is_err());
    for bad in [
        WorldStepOptions { denoise_steps: Some(0), ..Default::default() },
        WorldStepOptions { cfg_scale: Some(-0.5), ..Default::default() },
        WorldStepOptions { cfg_scale: Some(f32::NAN), ..Default::default() },
    ] {
        assert!(pollster::block_on(rt.step_discrete(0, bad.clone())).is_err());
        assert!(rt.set_sample_config(bad.solver, bad.denoise_steps, bad.cfg_scale).is_err());
    }
    let crt = load_world(
        continuous_world_bytes(),
        WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() },
    );
    assert!(pollster::block_on(crt.step_discrete(0, WorldStepOptions::default())).is_err());
    assert!(pollster::block_on(crt.step_continuous(&[0.0], WorldStepOptions::default())).is_err());
    assert!(pollster::block_on(crt.step_continuous(&[f32::NAN, 0.0], WorldStepOptions::default())).is_err());
}

#[test]
fn latent_vae_recurrent_memory_and_rectangular_models() {
    let (model_bytes, vae_bytes) = latent_world_and_vae_bytes("arena");
    let rt = pollster::block_on(WorldRuntime::load_with_vae(
        &model_bytes,
        &vae_bytes,
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(1),
            seed: Some(71),
            ..Default::default()
        },
    ))
    .unwrap();
    let info = rt.info();
    assert_eq!((info.width, info.height, info.latent_space, info.memory_channels), (32, 32, true, 8));

    let (nf, _) = load_world_weights_from_bytes(model_bytes.clone()).unwrap();
    let (nv, _) = load_world_vae_from_bytes(vae_bytes.clone()).unwrap();
    assert_eq!(info.params, nf.num_parameters() + nv.num_parameters());
    let mut native = RolloutEngine::new(
        LatentFlowWorldModel::new(nf, nv).unwrap(),
        SampleConfig::new(OdeSolver::Euler, 1),
        71,
    )
    .unwrap();

    let (f0, f1) = (pattern_rgba(32, 32, 3), pattern_rgba(32, 32, 17));
    rt.reset_rgba(&[&f0, &f1], 32, 32, Some(101)).unwrap();
    native
        .reset_frames(&[rgba_to_image(&f0, 32, 32).unwrap(), rgba_to_image(&f1, 32, 32).unwrap()], Some(101))
        .unwrap();
    let s1 = pollster::block_on(rt.step_discrete(1, WorldStepOptions::default())).unwrap();
    let n1 = native.step(&Action::Discrete(1)).unwrap();
    assert_eq!(
        (&s1.rgba, s1.reward, s1.done),
        (
            &rgb_to_rgba(&n1.frame_image().unwrap().data),
            n1.reward().unwrap(),
            n1.done().unwrap().map(|d| d.is_done())
        )
    );
    assert_fork_restore_determinism(&rt, 2, 4, 6, false);

    // Reject missing/mismatched VAE pairs.
    let bad_vae = build_vae_bytes(WorldVaeConfig::new(8, 4).with_base_channels(8).with_groups(4), 91);
    assert!(
        pollster::block_on(WorldRuntime::load(
            model_bytes.clone(),
            WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() }
        ))
        .err()
        .unwrap()
        .contains("load_with_vae")
    );
    assert!(
        pollster::block_on(WorldRuntime::load_with_vae(
            &discrete_world_bytes(),
            &vae_bytes,
            WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() }
        ))
        .err()
        .unwrap()
        .contains("latent_space")
    );
    assert!(
        pollster::block_on(WorldRuntime::load_with_vae(
            &model_bytes,
            &bad_vae,
            WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() }
        ))
        .err()
        .unwrap()
        .contains("latent_channels")
    );
    assert!(
        pollster::block_on(WorldRuntime::load_with_vae(
            &model_bytes,
            &discrete_world_bytes(),
            WorldLoadOptions { backend: BackendChoice::Cpu, ..Default::default() }
        ))
        .err()
        .unwrap()
        .contains("world-vae")
    );

    // Pixel recurrent memory (16x8 rectangular) + latent rectangular (64x32).
    let px_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [16, 8],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_memory_channels(8)
    .with_reward_done(true);
    let px_bytes = build_world_bytes(px_cfg, OdeSolver::Euler, 1, None, 61);
    let px_rt = load_world(
        px_bytes.clone(),
        WorldLoadOptions { backend: BackendChoice::Cpu, seed: Some(17), ..Default::default() },
    );
    assert_eq!(
        (px_rt.info().width, px_rt.info().height, px_rt.info().latent_space, px_rt.info().memory_channels),
        (16, 8, false, 8)
    );
    let mut npx = RolloutEngine::new(
        load_world_weights_from_bytes(px_bytes).unwrap().0,
        SampleConfig::new(OdeSolver::Euler, 1),
        17,
    )
    .unwrap();
    let (rf0, rf1) = (pattern_rgba(16, 8, 2), pattern_rgba(16, 8, 9));
    px_rt.reset_rgba(&[&rf0, &rf1], 16, 8, Some(44)).unwrap();
    npx.reset_frames(&[rgba_to_image(&rf0, 16, 8).unwrap(), rgba_to_image(&rf1, 16, 8).unwrap()], Some(44))
        .unwrap();
    assert_eq!(
        pollster::block_on(px_rt.step_discrete(2, WorldStepOptions::default())).unwrap().rgba,
        rgb_to_rgba(&npx.step(&Action::Discrete(2)).unwrap().frame_image().unwrap().data)
    );
    assert_fork_restore_determinism(&px_rt, 1, 3, 0, false);

    let lat_cfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [64, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_latent_channels(4)
    .with_memory_channels(4);
    let lat_rt = pollster::block_on(WorldRuntime::load_with_vae(
        &build_world_bytes(lat_cfg, OdeSolver::Euler, 1, None, 67),
        &vae_bytes,
        WorldLoadOptions { backend: BackendChoice::Cpu, seed: Some(23), ..Default::default() },
    ))
    .unwrap();
    lat_rt.reset_rgba(&[&pattern_rgba(64, 32, 4)], 64, 32, Some(88)).unwrap();
    let ls = pollster::block_on(lat_rt.step_discrete(1, WorldStepOptions::default())).unwrap();
    assert_eq!((ls.width, ls.height, ls.rgba.len()), (64, 32, 64 * 32 * 4));

    if !has_gpu() {
        return;
    }
    for prec in [WorldPrecisionChoice::F32, WorldPrecisionChoice::F16] {
        let grt = pollster::block_on(WorldRuntime::load_with_vae(
            &model_bytes,
            &vae_bytes,
            WorldLoadOptions {
                backend: BackendChoice::Webgpu,
                precision: prec,
                solver: Some(OdeSolver::Euler),
                denoise_steps: Some(1),
                seed: Some(71),
            },
        ))
        .unwrap();
        grt.reset_rgba(&[&f0, &f1], 32, 32, Some(101)).unwrap();
        let gs = pollster::block_on(grt.step_discrete(1, WorldStepOptions::default())).unwrap();
        assert_eq!(gs.rgba.len(), 32 * 32 * 4);
        if prec == WorldPrecisionChoice::F32 {
            let max_diff = gs.rgba.iter().zip(&s1.rgba).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
            assert!(max_diff <= 2, "latent WebGPU vs CPU RGBA max diff {max_diff}");
        }
    }
}

#[test]
fn cpu_and_gpu_mpc_planner_match_native_world_planner() {
    let bytes = breakout_world_bytes();
    let rt = load_world(
        bytes.clone(),
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(1),
            seed: Some(9),
            ..Default::default()
        },
    );
    rt.reset_env("breakout", 42).unwrap();

    let (nm, meta) = load_world_weights_from_bytes(bytes.clone()).unwrap();
    let space = meta.action_space.unwrap();
    let init = create_env(
        "breakout",
        EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
    )
    .unwrap()
    .reset(42);
    let mut neng = RolloutEngine::new(nm, SampleConfig::new(OdeSolver::Euler, 1), 42).unwrap();
    neng.reset_frames(std::slice::from_ref(&init.frame), Some(42)).unwrap();

    let strategies = [
        (WorldPlanStrategy::Exhaustive, PlannerKind::Exhaustive, 16, 8, 1, 1),
        (WorldPlanStrategy::Beam, PlannerKind::BeamSearch, 8, 2, 1, 1),
        (WorldPlanStrategy::Cem, PlannerKind::Cem, 6, 8, 2, 2),
        (WorldPlanStrategy::Mppi, PlannerKind::Mppi, 6, 8, 2, 2),
    ];
    for (strategy, kind, branches, beam_width, iterations, elites) in strategies {
        let p_cfg = PlannerConfig {
            kind,
            horizon: 2,
            discount: 0.95,
            warm_start: false,
            seed: 77,
            max_branches: if kind == PlannerKind::Exhaustive { branches } else { 1024 },
            beam_width,
            num_samples: branches,
            num_elites: elites,
            iterations,
            temperature: if kind == PlannerKind::Mppi { 0.8 } else { 1.0 },
            ..PlannerConfig::default()
        };
        let mut nplan = WorldPlanner::new(
            load_world_weights_from_bytes(bytes.clone()).unwrap().0,
            SampleConfig::new(OdeSolver::Euler, 1),
            space.clone(),
            p_cfg,
        )
        .unwrap();
        let ref_res = nplan.plan_from_state(neng.state()).unwrap();
        let opts = WorldPlanOptions {
            strategy: Some(strategy),
            horizon: Some(2),
            branches: Some(branches),
            beam_width: Some(beam_width),
            iterations: Some(iterations),
            elites: Some(elites),
            temperature: (strategy == WorldPlanStrategy::Mppi).then_some(0.8),
            discount: Some(0.95),
            warm_start: Some(false),
            seed: Some(77),
            ..Default::default()
        };
        let got = pollster::block_on(rt.plan(opts)).unwrap();
        assert_eq!(
            (
                got.strategy,
                got.best_action(),
                got.branches_evaluated,
                got.imagined_steps,
                got.action_sequence.len()
            ),
            (strategy, ref_res.best_action, ref_res.branches_evaluated, ref_res.imagined_steps, 2)
        );
        assert!((got.expected_return - ref_res.expected_return).abs() <= 1e-6 && got.action_name.is_some());
        let j = serde_json::to_value(&got).unwrap();
        assert!(
            j["action"].is_u64()
                && j["actionIndex"].is_u64()
                && j["expectedReturn"].is_f64()
                && j["survivalProb"].is_f64()
        );
    }

    let ps = pollster::block_on(rt.plan_and_step(
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Beam),
            horizon: Some(2),
            beam_width: Some(2),
            seed: Some(11),
            ..Default::default()
        },
        WorldStepOptions::default(),
    ))
    .unwrap();
    assert_eq!((ps.step.step, ps.step.rgba.len(), ps.step.real_rgba.is_some()), (1, 32 * 32 * 4, true));

    // Continuous (`drive`) + latent VAE planning.
    let crt = load_world(
        continuous_world_bytes(),
        WorldLoadOptions { backend: BackendChoice::Cpu, denoise_steps: Some(1), ..Default::default() },
    );
    crt.reset_env("drive", 5).unwrap();
    let cr = pollster::block_on(crt.plan(WorldPlanOptions {
        horizon: Some(2),
        branches: Some(4),
        iterations: Some(2),
        ..Default::default()
    }))
    .unwrap();
    assert_eq!((cr.strategy, cr.action_index, cr.action_name), (WorldPlanStrategy::Cem, None, None));
    assert!(matches!(cr.action, WorldActionValue::Continuous(ref v) if v.len() == 2));
    assert_eq!(
        pollster::block_on(crt.plan_and_step(
            WorldPlanOptions {
                strategy: Some(WorldPlanStrategy::Mppi),
                horizon: Some(2),
                branches: Some(4),
                ..Default::default()
            },
            WorldStepOptions::default()
        ))
        .unwrap()
        .step
        .step,
        1
    );
    crt.reset_planner();

    let (lmb, lvb) = latent_world_and_vae_bytes("breakout");
    let lrt = pollster::block_on(WorldRuntime::load_with_vae(
        &lmb,
        &lvb,
        WorldLoadOptions { backend: BackendChoice::Cpu, denoise_steps: Some(1), ..Default::default() },
    ))
    .unwrap();
    lrt.reset_env("breakout", 12).unwrap();
    let (fl1, lmeta) = load_world_weights_from_bytes(lmb.clone()).unwrap();
    let (va1, _) = load_world_vae_from_bytes(lvb.clone()).unwrap();
    let (fl2, _) = load_world_weights_from_bytes(lmb).unwrap();
    let (va2, _) = load_world_vae_from_bytes(lvb).unwrap();
    let mut leng = RolloutEngine::new(
        LatentFlowWorldModel::new(fl1, va1).unwrap(),
        SampleConfig::new(OdeSolver::Euler, 1),
        12,
    )
    .unwrap();
    let binit = create_env(
        "breakout",
        EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
    )
    .unwrap()
    .reset(12);
    leng.reset_frames(std::slice::from_ref(&binit.frame), Some(12)).unwrap();
    let ref_l = WorldPlanner::new(
        LatentFlowWorldModel::new(fl2, va2).unwrap(),
        SampleConfig::new(OdeSolver::Euler, 1),
        lmeta.action_space.unwrap(),
        PlannerConfig::beam_search(2, 2).with_seed(9),
    )
    .unwrap()
    .plan_from_state(leng.state())
    .unwrap();
    let lps = pollster::block_on(lrt.plan_and_step(
        WorldPlanOptions {
            strategy: Some(WorldPlanStrategy::Beam),
            horizon: Some(2),
            beam_width: Some(2),
            seed: Some(9),
            ..Default::default()
        },
        WorldStepOptions::default(),
    ))
    .unwrap();
    assert_eq!(lps.plan.best_action(), ref_l.best_action);
    assert!((lps.plan.expected_return - ref_l.expected_return).abs() <= 1e-6 && lps.step.step == 1);

    if !has_gpu() {
        return;
    }
    let grt = load_world(
        bytes.clone(),
        WorldLoadOptions {
            backend: BackendChoice::Webgpu,
            precision: WorldPrecisionChoice::F32,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(1),
            seed: Some(3),
        },
    );
    let crt2 = load_world(
        bytes,
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            precision: WorldPrecisionChoice::F32,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(1),
            seed: Some(3),
        },
    );
    grt.reset_env("breakout", 42).unwrap();
    crt2.reset_env("breakout", 42).unwrap();
    for (strategy, _, branches, beam_width, iterations, elites) in strategies {
        let opts = WorldPlanOptions {
            strategy: Some(strategy),
            horizon: Some(2),
            branches: Some(branches),
            beam_width: Some(beam_width),
            iterations: Some(iterations),
            elites: Some(elites),
            temperature: (strategy == WorldPlanStrategy::Mppi).then_some(0.8),
            warm_start: Some(false),
            seed: Some(19),
            ..Default::default()
        };
        let (g, c) = (
            pollster::block_on(grt.plan(opts.clone())).unwrap(),
            pollster::block_on(crt2.plan(opts)).unwrap(),
        );
        assert_eq!(
            (g.strategy, g.branches_evaluated, g.imagined_steps),
            (c.strategy, c.branches_evaluated, c.imagined_steps)
        );
        assert!((g.expected_return - c.expected_return).abs() <= 1e-2);
    }
    assert_eq!(
        pollster::block_on(grt.plan_and_step(
            WorldPlanOptions {
                strategy: Some(WorldPlanStrategy::Beam),
                horizon: Some(2),
                beam_width: Some(2),
                ..Default::default()
            },
            WorldStepOptions::default()
        ))
        .unwrap()
        .step
        .step,
        1
    );
}

#[test]
fn gpu_rollout_parity_with_cpu_and_f16_precision_option() {
    let bytes = discrete_world_bytes();
    let cpu = load_world(
        bytes.clone(),
        WorldLoadOptions {
            backend: BackendChoice::Cpu,
            precision: WorldPrecisionChoice::F16,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(2),
            seed: Some(11),
        },
    );
    assert_eq!((cpu.info().backend, cpu.info().precision), (Backend::Cpu, WorldPrecision::F32));
    assert!(cpu.info().precision_fallback.as_deref().is_some_and(|w| w.contains("GPU")));
    if !has_gpu() {
        return;
    }
    let gpu = load_world(
        bytes.clone(),
        WorldLoadOptions {
            backend: BackendChoice::Webgpu,
            precision: WorldPrecisionChoice::F32,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(2),
            seed: Some(11),
        },
    );
    assert_eq!(cpu.reset_env("arena", 42).unwrap(), gpu.reset_env("arena", 42).unwrap());
    for act in [1u32, 3, 2] {
        let (sc, sg) = (
            pollster::block_on(cpu.step_discrete(act, WorldStepOptions::default())).unwrap(),
            pollster::block_on(gpu.step_discrete(act, WorldStepOptions::default())).unwrap(),
        );
        assert!(sg.rgba.iter().zip(&sc.rgba).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0) <= 2);
        assert!((sg.reward.unwrap() - sc.reward.unwrap()).abs() < 5e-3 && sg.done == sc.done);
    }
    let gpu_f16 = load_world(
        bytes,
        WorldLoadOptions {
            backend: BackendChoice::Webgpu,
            precision: WorldPrecisionChoice::F16,
            solver: Some(OdeSolver::Euler),
            denoise_steps: Some(1),
            seed: Some(11),
        },
    );
    let _ = gpu_f16.reset_env("arena", 42).unwrap();
    let sf = pollster::block_on(gpu_f16.step_discrete(1, WorldStepOptions::default())).unwrap();
    assert_eq!(sf.rgba.len(), 32 * 32 * 4);
    assert!(sf.reward.is_some_and(f32::is_finite));
}
