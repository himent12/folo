//! Native integration tests for `folo-wasm`'s [`WorldRuntime`] (rollouts, VAE latent models,
//! recurrent memory, rectangular frames, snapshots, GPU f32/f16 parity, and MPC planning).

#[macro_use]
mod common;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::world::{Action, ActionSpace, EnvConfig, ResizeMode, create_env, resize_frame};
use folo_nn::Module;
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{
    Backend, BackendChoice, MAX_WORLD_SNAPSHOTS, WorldActionValue, WorldLoadOptions, WorldPlanAndStepOutput,
    WorldPlanOptions, WorldPlanResult, WorldPlanStrategy, WorldPrecision, WorldPrecisionChoice, WorldRuntime,
    WorldStepOptions, WorldStepOutput,
};
use folo_world::{
    FlowWorldModel, LatentFlowWorldModel, OdeSolver, PlannerConfig, PlannerKind, RolloutEngine, RolloutStep,
    SampleConfig, WorldActionConfig, WorldModelConfig, WorldPlanner, WorldScale, WorldVae, WorldVaeConfig,
    WorldVaeMeta, WorldWeightsMeta, load_world_vae_from_bytes, load_world_weights_from_bytes,
    write_world_vae_to_bytes, write_world_weights_to_bytes,
};

use common::{
    assert_close_f32, assert_opt_f32_close, assert_rgba_close, detector_only_bytes, env_space, from_json,
    has_gpu, pattern_rgba, rgb_to_rgba,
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

fn tiny_world_bytes(env_id: &str, continuous: bool, solver: OdeSolver, steps: usize, seed: u64) -> Vec<u8> {
    let space = env_space(env_id, [32, 32], continuous);
    let act = if continuous {
        WorldActionConfig::Continuous { dim: space.size() }
    } else {
        WorldActionConfig::Discrete { num_actions: space.size() }
    };
    let cfg = WorldModelConfig::new(WorldScale::TinyTest, [32, 32], 2, act).with_reward_done(true);
    build_world_bytes(cfg, solver, steps, Some(space), seed)
}

cached_bytes!(discrete_world_bytes, tiny_world_bytes("arena", false, OdeSolver::Euler, 2, 7));
cached_bytes!(breakout_world_bytes, tiny_world_bytes("breakout", false, OdeSolver::Euler, 1, 17));
cached_bytes!(continuous_world_bytes, tiny_world_bytes("drive", true, OdeSolver::Midpoint, 1, 19));

fn latent_world_and_vae_bytes(env_id: &str) -> (Vec<u8>, Vec<u8>) {
    let space = env_space(env_id, [32, 32], false);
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

fn cpu_load(steps: Option<u32>, seed: Option<u64>) -> WorldLoadOptions {
    WorldLoadOptions { backend: BackendChoice::Cpu, denoise_steps: steps, seed, ..Default::default() }
}

fn load_world(bytes: Vec<u8>, opts: WorldLoadOptions) -> WorldRuntime {
    pollster::block_on(WorldRuntime::load(bytes, opts)).unwrap()
}

fn load_world_vae(model: &[u8], vae: &[u8], opts: WorldLoadOptions) -> WorldRuntime {
    pollster::block_on(WorldRuntime::load_with_vae(model, vae, opts)).unwrap()
}

fn step_d(rt: &WorldRuntime, act: u32, opts: WorldStepOptions) -> WorldStepOutput {
    pollster::block_on(rt.step_discrete(act, opts)).unwrap()
}

fn step_d0(rt: &WorldRuntime, act: u32) -> WorldStepOutput {
    step_d(rt, act, WorldStepOptions::default())
}

fn step_c(rt: &WorldRuntime, act: &[f32], opts: WorldStepOptions) -> WorldStepOutput {
    pollster::block_on(rt.step_continuous(act, opts)).unwrap()
}

fn plan_rt(rt: &WorldRuntime, opts: WorldPlanOptions) -> WorldPlanResult {
    pollster::block_on(rt.plan(opts)).unwrap()
}

fn plan_step_rt(rt: &WorldRuntime, p_opts: WorldPlanOptions) -> WorldPlanAndStepOutput {
    pollster::block_on(rt.plan_and_step(p_opts, WorldStepOptions::default())).unwrap()
}

fn native_pixel_engine(
    bytes: Vec<u8>,
    solver: OdeSolver,
    steps: usize,
    seed: u64,
) -> RolloutEngine<FlowWorldModel> {
    RolloutEngine::new(
        load_world_weights_from_bytes(bytes).unwrap().0,
        SampleConfig::new(solver, steps),
        seed,
    )
    .unwrap()
}

fn reset_rgba_native<W: folo_world::WorldModel>(
    eng: &mut RolloutEngine<W>,
    frames: &[&[u8]],
    w: u32,
    h: u32,
    target: [u32; 2],
    seed: u64,
) {
    let imgs: Vec<_> = frames
        .iter()
        .map(|f| {
            let img = rgba_to_image(f, w, h).unwrap();
            if [w, h] == target { img } else { resize_frame(&img, target, ResizeMode::Stretch) }
        })
        .collect();
    eng.reset_frames(&imgs, Some(seed)).unwrap();
}

#[track_caller]
fn assert_step_matches_native(got: &WorldStepOutput, want: &RolloutStep) {
    assert_eq!(got.rgba, rgb_to_rgba(&want.frame_image().unwrap().data));
    assert_eq!((got.reward, got.done), (want.reward().unwrap(), want.done().unwrap().map(|d| d.is_done())));
}

#[track_caller]
fn assert_fork_restore_determinism(
    rt: &WorldRuntime,
    a1_act: u32,
    a2_act: u32,
    b_act: u32,
    expect_shadow: bool,
) {
    let h = rt.fork();
    let (a1, a2) = (step_d0(rt, a1_act), step_d0(rt, a2_act));

    rt.restore(h).unwrap();
    let b1 = step_d0(rt, b_act);
    assert!(b1.step == a1.step && b1.rgba != a1.rgba, "different actions from the same fork should diverge");
    assert!(!expect_shadow || b1.real_rgba != a1.real_rgba, "shadow env must also diverge");

    rt.restore(h).unwrap();
    let (a1_r, a2_r) = (step_d0(rt, a1_act), step_d0(rt, a2_act));
    for (r, a) in [(a1_r, a1), (a2_r, a2)] {
        assert_eq!(
            (r.step, r.rgba, r.reward, r.done, r.real_rgba),
            (a.step, a.rgba, a.reward, a.done, a.real_rgba)
        );
    }
    rt.drop_snapshot(h);
    assert!(rt.restore(h).is_err());
}

#[test]
fn cpu_discrete_and_continuous_rollouts_match_native_engine() {
    let bytes = discrete_world_bytes();
    let rt = load_world(
        bytes.clone(),
        WorldLoadOptions { solver: Some(OdeSolver::Euler), ..cpu_load(Some(2), Some(123)) },
    );
    let i = rt.info();
    assert_eq!(
        (i.arch.as_str(), i.width, i.height, i.context_frames, i.latent_space, i.memory_channels),
        ("folo-world-tiny", 32, 32, 2, false, 0)
    );
    assert_eq!(
        (i.default_solver, i.default_denoise_steps, i.predict_reward, i.predict_done, i.backend, i.precision),
        (OdeSolver::Euler, 2, true, true, Backend::Cpu, WorldPrecision::F32)
    );
    assert!(i.params > 0 && i.shadow_env.is_none());
    let j = serde_json::to_value(&i).unwrap();
    assert_eq!(
        (&j["width"], &j["contextFrames"], &j["latentSpace"], &j["defaultSolver"], &j["actionSpace"]["kind"]),
        (
            &serde_json::json!(32),
            &serde_json::json!(2),
            &serde_json::json!(false),
            &serde_json::json!("euler"),
            &serde_json::json!("discrete"),
        )
    );

    let mut native = native_pixel_engine(bytes, OdeSolver::Euler, 2, 123);
    let (f0, f1) = (pattern_rgba(48, 40, 0), pattern_rgba(48, 40, 33));
    rt.reset_rgba(&[&f0, &f1], 48, 40, Some(77)).unwrap();
    reset_rgba_native(&mut native, &[&f0, &f1], 48, 40, [32, 32], 77);

    for (idx, (act, step_j, native_cfg)) in [
        (1u32, "{}", SampleConfig::new(OdeSolver::Euler, 2)),
        (
            4,
            r#"{"solver":"midpoint","denoiseSteps":1,"cfgScale":1.5}"#,
            SampleConfig::new(OdeSolver::Midpoint, 1).with_cfg_scale(1.5),
        ),
        (2, r#"{"solver":"heun","denoiseSteps":2}"#, SampleConfig::new(OdeSolver::Heun, 2)),
    ]
    .into_iter()
    .enumerate()
    {
        let got = step_d(&rt, act, from_json(step_j));
        let want = native.step_with_config(&Action::Discrete(act), &native_cfg).unwrap();
        assert_eq!(
            (got.step, got.width, got.height, got.real_rgba.is_none()),
            ((idx + 1) as u64, 32, 32, true)
        );
        assert_step_matches_native(&got, &want);
    }
    rt.set_sample_config(Some(OdeSolver::Heun), Some(3), Some(1.25)).unwrap();
    assert_eq!((rt.info().default_solver, rt.info().default_denoise_steps), (OdeSolver::Heun, 3));

    // Continuous (`drive`) + shadow env + out-of-bounds rejection.
    let cbytes = continuous_world_bytes();
    let crt = load_world(cbytes.clone(), cpu_load(None, Some(55)));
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
        let got = step_c(&crt, &action, WorldStepOptions::default());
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
    let rt = load_world(discrete_world_bytes(), cpu_load(Some(1), None));
    assert!(rt.reset_env("breakout", 5).unwrap_err().contains("does not match model"));
    assert_eq!(rt.reset_env("arena", 42).unwrap().len(), 32 * 32 * 4);
    assert!(step_d0(&rt, 1).real_rgba.is_some());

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
    let cpu_opts: WorldLoadOptions = from_json(r#"{"backend":"cpu"}"#);
    assert!(
        pollster::block_on(WorldRuntime::load(detector_only_bytes(), cpu_opts.clone()))
            .err()
            .unwrap()
            .contains("world")
    );
    assert!(pollster::block_on(WorldRuntime::load(b"not a folo file".to_vec(), cpu_opts)).is_err());
    assert!(
        pollster::block_on(WorldRuntime::load(
            discrete_world_bytes(),
            from_json(r#"{"backend":"cpu","denoiseSteps":0}"#)
        ))
        .is_err()
    );

    let lo: WorldLoadOptions = from_json(
        r#"{"backend":"webgpu","precision":"f16","solver":"heun","denoiseSteps":3,"seed":7,"extra":1}"#,
    );
    assert_eq!(
        (lo.backend, lo.precision, lo.solver, lo.denoise_steps, lo.seed),
        (BackendChoice::Webgpu, WorldPrecisionChoice::F16, Some(OdeSolver::Heun), Some(3), Some(7))
    );
    for bad in [r#"{"precision":"int8"}"#, r#"{"solver":"rk4"}"#] {
        assert!(serde_json::from_str::<WorldLoadOptions>(bad).is_err());
    }
    let so: WorldStepOptions = from_json(r#"{"solver":"midpoint","denoiseSteps":2,"cfgScale":1.5}"#);
    assert_eq!((so.solver, so.denoise_steps, so.cfg_scale), (Some(OdeSolver::Midpoint), Some(2), Some(1.5)));

    assert!(
        rt.reset_rgba(&[], 32, 32, None).is_err()
            && rt.reset_rgba(&[&[0u8; 10]], 32, 32, None).is_err()
            && rt.reset_env("nonexistent_env", 0).is_err()
    );
    assert!(pollster::block_on(rt.step_discrete(99, WorldStepOptions::default())).is_err());
    assert!(pollster::block_on(rt.step_continuous(&[0.0, 0.0], WorldStepOptions::default())).is_err());
    for bad in [
        from_json(r#"{"denoiseSteps":0}"#),
        from_json(r#"{"cfgScale":-0.5}"#),
        WorldStepOptions { cfg_scale: Some(f32::NAN), ..Default::default() },
    ] {
        assert!(pollster::block_on(rt.step_discrete(0, bad.clone())).is_err());
        assert!(rt.set_sample_config(bad.solver, bad.denoise_steps, bad.cfg_scale).is_err());
    }
    let crt = load_world(continuous_world_bytes(), cpu_load(None, None));
    assert!(pollster::block_on(crt.step_discrete(0, WorldStepOptions::default())).is_err());
    assert!(pollster::block_on(crt.step_continuous(&[0.0], WorldStepOptions::default())).is_err());
    assert!(pollster::block_on(crt.step_continuous(&[f32::NAN, 0.0], WorldStepOptions::default())).is_err());
}

#[test]
fn latent_vae_recurrent_memory_and_rectangular_models() {
    let (model_bytes, vae_bytes) = latent_world_and_vae_bytes("arena");
    let rt = load_world_vae(
        &model_bytes,
        &vae_bytes,
        WorldLoadOptions { solver: Some(OdeSolver::Euler), ..cpu_load(Some(1), Some(71)) },
    );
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
    reset_rgba_native(&mut native, &[&f0, &f1], 32, 32, [32, 32], 101);
    let s1 = step_d0(&rt, 1);
    assert_step_matches_native(&s1, &native.step(&Action::Discrete(1)).unwrap());
    assert_fork_restore_determinism(&rt, 2, 4, 6, false);

    // Reject missing/mismatched VAE pairs.
    let cpu_opts = cpu_load(None, None);
    let bad_vae = build_vae_bytes(WorldVaeConfig::new(8, 4).with_base_channels(8).with_groups(4), 91);
    assert!(
        pollster::block_on(WorldRuntime::load(model_bytes.clone(), cpu_opts.clone()))
            .err()
            .unwrap()
            .contains("load_with_vae")
    );
    for (m, v, needle) in [
        (discrete_world_bytes(), vae_bytes.clone(), "latent_space"),
        (model_bytes.clone(), bad_vae, "latent_channels"),
        (model_bytes.clone(), discrete_world_bytes(), "world-vae"),
    ] {
        assert!(
            pollster::block_on(WorldRuntime::load_with_vae(&m, &v, cpu_opts.clone()))
                .err()
                .unwrap()
                .contains(needle),
            "expected `{needle}`"
        );
    }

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
    let px_rt = load_world(px_bytes.clone(), cpu_load(None, Some(17)));
    let pi = px_rt.info();
    assert_eq!((pi.width, pi.height, pi.latent_space, pi.memory_channels), (16, 8, false, 8));
    let mut npx = native_pixel_engine(px_bytes, OdeSolver::Euler, 1, 17);
    let (rf0, rf1) = (pattern_rgba(16, 8, 2), pattern_rgba(16, 8, 9));
    px_rt.reset_rgba(&[&rf0, &rf1], 16, 8, Some(44)).unwrap();
    reset_rgba_native(&mut npx, &[&rf0, &rf1], 16, 8, [16, 8], 44);
    assert_eq!(
        step_d0(&px_rt, 2).rgba,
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
    let lat_rt = load_world_vae(
        &build_world_bytes(lat_cfg, OdeSolver::Euler, 1, None, 67),
        &vae_bytes,
        cpu_load(None, Some(23)),
    );
    lat_rt.reset_rgba(&[&pattern_rgba(64, 32, 4)], 64, 32, Some(88)).unwrap();
    let ls = step_d0(&lat_rt, 1);
    assert_eq!((ls.width, ls.height, ls.rgba.len()), (64, 32, 64 * 32 * 4));

    if !has_gpu() {
        return;
    }
    for (prec_j, check_close) in [
        (r#"{"backend":"webgpu","precision":"f32","solver":"euler","denoiseSteps":1,"seed":71}"#, true),
        (r#"{"backend":"webgpu","precision":"f16","solver":"euler","denoiseSteps":1,"seed":71}"#, false),
    ] {
        let grt = load_world_vae(&model_bytes, &vae_bytes, from_json(prec_j));
        grt.reset_rgba(&[&f0, &f1], 32, 32, Some(101)).unwrap();
        let gs = step_d0(&grt, 1);
        assert_eq!(gs.rgba.len(), 32 * 32 * 4);
        if check_close {
            assert_rgba_close(&gs.rgba, &s1.rgba, 2, "latent WebGPU vs CPU");
        }
    }
}

#[test]
fn cpu_and_gpu_mpc_planner_match_native_world_planner() {
    let bytes = breakout_world_bytes();
    let rt = load_world(
        bytes.clone(),
        from_json(r#"{"backend":"cpu","solver":"euler","denoiseSteps":1,"seed":9}"#),
    );
    rt.reset_env("breakout", 42).unwrap();

    let (nm, meta) = load_world_weights_from_bytes(bytes.clone()).unwrap();
    let space = meta.action_space.unwrap();
    let breakout_init = |seed| {
        create_env(
            "breakout",
            EnvConfig { resolution: [32, 32], continuous: Some(false), ..Default::default() },
        )
        .unwrap()
        .reset(seed)
        .frame
    };
    let mut neng = RolloutEngine::new(nm, SampleConfig::new(OdeSolver::Euler, 1), 42).unwrap();
    neng.reset_frames(&[breakout_init(42)], Some(42)).unwrap();

    let strategies = [
        (WorldPlanStrategy::Exhaustive, PlannerKind::Exhaustive, 16, 8, 1, 1),
        (WorldPlanStrategy::Beam, PlannerKind::BeamSearch, 8, 2, 1, 1),
        (WorldPlanStrategy::Cem, PlannerKind::Cem, 6, 8, 2, 2),
        (WorldPlanStrategy::Mppi, PlannerKind::Mppi, 6, 8, 2, 2),
    ];
    let make_opts = |strategy, branches, beam_width, iterations, elites, discount, seed| WorldPlanOptions {
        strategy: Some(strategy),
        horizon: Some(2),
        branches: Some(branches),
        beam_width: Some(beam_width),
        iterations: Some(iterations),
        elites: Some(elites),
        temperature: (strategy == WorldPlanStrategy::Mppi).then_some(0.8),
        discount,
        warm_start: Some(false),
        seed: Some(seed),
        ..Default::default()
    };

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
        let fm = load_world_weights_from_bytes(bytes.clone()).unwrap().0;
        let mut nplan =
            WorldPlanner::new(fm, SampleConfig::new(OdeSolver::Euler, 1), space.clone(), p_cfg).unwrap();
        let ref_res = nplan.plan_from_state(neng.state()).unwrap();
        let got = plan_rt(&rt, make_opts(strategy, branches, beam_width, iterations, elites, Some(0.95), 77));
        assert_eq!(
            (got.strategy, got.best_action(), got.action_sequence.len()),
            (strategy, ref_res.best_action, 2)
        );
        assert_eq!(
            (got.branches_evaluated, got.imagined_steps),
            (ref_res.branches_evaluated, ref_res.imagined_steps)
        );
        assert_close_f32(got.expected_return, ref_res.expected_return, 1e-6, "cpu plan return");
        assert!(got.action_name.is_some());
        let j = serde_json::to_value(&got).unwrap();
        assert!(
            j["action"].is_u64()
                && j["actionIndex"].is_u64()
                && j["expectedReturn"].is_f64()
                && j["survivalProb"].is_f64()
        );
    }

    let ps = plan_step_rt(&rt, from_json(r#"{"strategy":"beam","horizon":2,"beamWidth":2,"seed":11}"#));
    assert_eq!((ps.step.step, ps.step.rgba.len(), ps.step.real_rgba.is_some()), (1, 32 * 32 * 4, true));

    // Continuous (`drive`) + latent VAE planning.
    let crt = load_world(continuous_world_bytes(), cpu_load(Some(1), None));
    crt.reset_env("drive", 5).unwrap();
    let cr = plan_rt(&crt, from_json(r#"{"horizon":2,"branches":4,"iterations":2}"#));
    assert_eq!((cr.strategy, cr.action_index, cr.action_name), (WorldPlanStrategy::Cem, None, None));
    assert!(matches!(cr.action, WorldActionValue::Continuous(ref v) if v.len() == 2));
    assert_eq!(plan_step_rt(&crt, from_json(r#"{"strategy":"mppi","horizon":2,"branches":4}"#)).step.step, 1);
    crt.reset_planner();

    let (lmb, lvb) = latent_world_and_vae_bytes("breakout");
    let lrt = load_world_vae(&lmb, &lvb, cpu_load(Some(1), None));
    lrt.reset_env("breakout", 12).unwrap();
    let mk_latent = || {
        let (fl, m) = load_world_weights_from_bytes(lmb.clone()).unwrap();
        let (va, _) = load_world_vae_from_bytes(lvb.clone()).unwrap();
        (LatentFlowWorldModel::new(fl, va).unwrap(), m.action_space.unwrap())
    };
    let (lm1, lspace) = mk_latent();
    let mut leng = RolloutEngine::new(lm1, SampleConfig::new(OdeSolver::Euler, 1), 12).unwrap();
    leng.reset_frames(&[breakout_init(12)], Some(12)).unwrap();
    let ref_l = WorldPlanner::new(
        mk_latent().0,
        SampleConfig::new(OdeSolver::Euler, 1),
        lspace,
        PlannerConfig::beam_search(2, 2).with_seed(9),
    )
    .unwrap()
    .plan_from_state(leng.state())
    .unwrap();
    let lps = plan_step_rt(&lrt, from_json(r#"{"strategy":"beam","horizon":2,"beamWidth":2,"seed":9}"#));
    assert_eq!((lps.plan.best_action(), lps.step.step), (ref_l.best_action, 1));
    assert_close_f32(lps.plan.expected_return, ref_l.expected_return, 1e-6, "latent plan return");

    if !has_gpu() {
        return;
    }
    let grt = load_world(
        bytes.clone(),
        from_json(r#"{"backend":"webgpu","precision":"f32","solver":"euler","denoiseSteps":1,"seed":3}"#),
    );
    let crt2 = load_world(
        bytes,
        from_json(r#"{"backend":"cpu","precision":"f32","solver":"euler","denoiseSteps":1,"seed":3}"#),
    );
    grt.reset_env("breakout", 42).unwrap();
    crt2.reset_env("breakout", 42).unwrap();
    for (strategy, _, branches, beam_width, iterations, elites) in strategies {
        let opts = make_opts(strategy, branches, beam_width, iterations, elites, None, 19);
        let (g, c) = (plan_rt(&grt, opts.clone()), plan_rt(&crt2, opts));
        assert_eq!(
            (g.strategy, g.branches_evaluated, g.imagined_steps),
            (c.strategy, c.branches_evaluated, c.imagined_steps)
        );
        assert_close_f32(g.expected_return, c.expected_return, 1e-2, "gpu vs cpu plan");
    }
    assert_eq!(
        plan_step_rt(&grt, from_json(r#"{"strategy":"beam","horizon":2,"beamWidth":2}"#)).step.step,
        1
    );
}

#[test]
fn gpu_rollout_parity_with_cpu_and_f16_precision_option() {
    let bytes = discrete_world_bytes();
    let cpu = load_world(
        bytes.clone(),
        from_json(r#"{"backend":"cpu","precision":"f16","solver":"euler","denoiseSteps":2,"seed":11}"#),
    );
    assert_eq!((cpu.info().backend, cpu.info().precision), (Backend::Cpu, WorldPrecision::F32));
    assert!(cpu.info().precision_fallback.as_deref().is_some_and(|w| w.contains("GPU")));
    if !has_gpu() {
        return;
    }
    let gpu = load_world(
        bytes.clone(),
        from_json(r#"{"backend":"webgpu","precision":"f32","solver":"euler","denoiseSteps":2,"seed":11}"#),
    );
    assert_eq!(cpu.reset_env("arena", 42).unwrap(), gpu.reset_env("arena", 42).unwrap());
    for act in [1u32, 3, 2] {
        let (sc, sg) = (step_d0(&cpu, act), step_d0(&gpu, act));
        assert_rgba_close(&sg.rgba, &sc.rgba, 2, "gpu rollout");
        assert_opt_f32_close(sg.reward, sc.reward, 5e-3, "gpu reward");
        assert_eq!(sg.done, sc.done);
    }
    let gpu_f16 = load_world(
        bytes,
        from_json(r#"{"backend":"webgpu","precision":"f16","solver":"euler","denoiseSteps":1,"seed":11}"#),
    );
    let _ = gpu_f16.reset_env("arena", 42).unwrap();
    let sf = step_d0(&gpu_f16, 1);
    assert_eq!(sf.rgba.len(), 32 * 32 * 4);
    assert!(sf.reward.is_some_and(f32::is_finite));
}
