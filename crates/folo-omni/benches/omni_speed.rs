//! GPU (and CPU fallback) microbenchmark suite for `folo-omni` (`folo-omni-n` @ `Nano` scale):
//!
//! 1. Single-image detection (`FoloOmniModel::detect_image` vs standalone `FoloV2Model` via `Predictor`)
//!    at `64x64` and `256x256` (F32 & F16, ms/frame & FPS).
//! 2. Autoregressive rollout (`OmniRolloutEngine` with `ForwardPlans`, 1-step & 3-step Euler) vs
//!    standalone `FlowWorldModel` `RolloutEngine` at `64x64` (F32 & F16, ms/step & FPS).
//! 3. Streaming temporal detection (`TemporalDetectEngine`, `use_predictive_fusion = true` vs `false`)
//!    at `64x64` (F32 & F16, ms/frame & FPS).
//! 4. Parallel batched rollout (`BatchedOmniRolloutEngine`, `B = 16`, 1-step Euler) vs standalone
//!    `BatchedRolloutEngine` (`B = 16`, 1-step Euler) at `64x64` (branches/sec & ms/step).
//! 5. Model Predictive Control (`OmniPlanner`: `BeamSearch`, `CEM`, `MPPI`, horizon = 6 — both
//!    `NeuralReward` fast path and Object-Aware `Approach + Avoid + NeuralReward`) vs standalone
//!    `WorldPlanner` at `64x64` (ms/decision & planning Hz).
//!
//! Run on GPU in release mode: `cargo bench -p folo-omni --bench omni_speed`

use std::time::Instant;

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace, EnvConfig, create_env, env_entity_classes};
use folo_nn::Module;
use folo_omni::engine::BatchedPriorMode;
use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, OmniActorCritic, OmniActorCriticConfig, OmniModelConfig,
    OmniPlanner, OmniPlannerConfig, OmniReflexRunner, OmniRolloutEngine, OmniScale, TemporalDetectEngine,
};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model};
use folo_vision::nms::NmsConfig;
use folo_vision::{PredictConfig, Predictor};
use folo_world::{
    BatchedRolloutEngine, FlowWorldModel, OdeSolver, PlannerConfig, RolloutEngine, SampleConfig,
    WorldActionConfig, WorldModelConfig, WorldPlanner, WorldScale,
};

fn sync(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        ctx.sync().expect("GPU sync");
    }
}

fn measure_ms(dev: Device, warmup: usize, iters: usize, mut f: impl FnMut(usize)) -> f64 {
    for i in 0..warmup {
        f(i);
    }
    sync(dev);
    let t0 = Instant::now();
    for i in 0..iters {
        f(warmup + i);
    }
    sync(dev);
    t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64)
}

fn place_eval<M: Module>(mut m: M, dtype: DType, dev: Device) -> M {
    if dtype != DType::F32 {
        m.to_dtype(dtype).expect("to_dtype");
    }
    if !dev.is_cpu() {
        m.to_device(dev).expect("to_device");
    }
    m.eval();
    m
}

fn arena_classes() -> Vec<String> {
    env_entity_classes("arena").expect("arena classes").iter().map(|s| (*s).to_string()).collect()
}

fn discrete_space(n: usize) -> ActionSpace {
    ActionSpace::Discrete { names: (0..n).map(|i| format!("a{i}")).collect() }
}

fn default_nms() -> NmsConfig {
    NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() }
}

fn opt_refusal(label: &str, r: Option<String>) -> String {
    r.map_or_else(String::new, |s| format!(" | {label}={s}"))
}

fn make_arena_frames(size: u32, count: usize) -> Vec<Image> {
    let env_cfg = EnvConfig {
        resolution: [size, size],
        fps: 15.0,
        max_steps: (count + 8) as u32,
        continuous: Some(false),
    };
    let mut env = create_env("arena", env_cfg).expect("create arena");
    let mut frames = Vec::with_capacity(count);
    frames.push(env.reset(42).frame);
    for i in 1..count {
        frames.push(env.step(&Action::Discrete((i % 9) as u32)).frame);
    }
    frames
}

fn make_omni_nano(size: usize, num_actions: usize, dtype: DType, dev: Device) -> FoloOmniModel {
    let classes = arena_classes();
    let cfg = OmniModelConfig::new(
        OmniScale::Nano,
        [size, size],
        classes.len(),
        4,
        WorldActionConfig::Discrete { num_actions },
    )
    .with_class_names(classes)
    .with_reward_done(true);
    place_eval(FoloOmniModel::new(cfg, &mut Rng::seed(42)).expect("FoloOmniModel::new"), dtype, dev)
}

fn make_world_nano(size: u32, num_actions: usize, dtype: DType, dev: Device) -> FlowWorldModel {
    let cfg =
        WorldModelConfig::new(WorldScale::Nano, [size, size], 4, WorldActionConfig::Discrete { num_actions })
            .with_reward_done(true);
    place_eval(FlowWorldModel::new(cfg, &mut Rng::seed(42)).expect("FlowWorldModel::new"), dtype, dev)
}

fn make_v2_nano_predictor(size: u32, dtype: DType, dev: Device) -> Predictor {
    let v2_cfg = FoloV2Config::new("n", arena_classes().len()).expect("FoloV2Config").with_iou_head(true);
    let mut m = FoloV2Model::new(v2_cfg).expect("FoloV2Model::new");
    m.fuse().expect("fuse FoloV2Model");
    let m = place_eval(m, dtype, dev);
    let pcfg = PredictConfig { imgsz: size, conf: 0.25, iou: 0.45, rect: false, ..PredictConfig::default() };
    Predictor::new_v2(m, pcfg).expect("Predictor::new_v2")
}

fn bench_single_image_detection(dtypes: &[(&str, DType)], dev: Device) {
    println!("\n=== 1. Single-Image Detection: FoloOmniModel::detect_image vs FoloV2Model (Nano) ===");
    println!("{:-<96}", "");
    let (nms, warmup, iters) = (default_nms(), 6usize, 40usize);

    for &size in &[64usize, 256usize] {
        let frame = make_arena_frames(size as u32, 1).pop().expect("frame");
        for &(dt_name, dtype) in dtypes {
            let omni = make_omni_nano(size, 9, dtype, dev);
            for _ in 0..warmup {
                let _ = omni.detect_image(&frame, &nms, DEFAULT_IOU_FUSION_ALPHA).expect("omni detect");
            }
            let rep0 = omni.vision_plan_replays();
            let omni_ms = measure_ms(dev, 0, iters, |_| {
                let _ = omni.detect_image(&frame, &nms, DEFAULT_IOU_FUSION_ALPHA).expect("omni detect");
            });
            let omni_rep = omni.vision_plan_replays() - rep0;

            let pred = make_v2_nano_predictor(size as u32, dtype, dev);
            let v2_ms = measure_ms(dev, warmup, iters, |_| {
                let _ = pred.predict(&frame).expect("v2 detect");
            });
            println!(
                "{dt_name} {size:3}x{size:<3} | FoloOmniModel: {omni_ms:6.3} ms ({:7.1} FPS, rep {omni_rep}/{iters}) | FoloV2Model: {v2_ms:6.3} ms ({:7.1} FPS) | ratio: {:.2}x{}",
                1000.0 / omni_ms,
                1000.0 / v2_ms,
                v2_ms / omni_ms,
                opt_refusal("refusal", omni.vision_plan_refusal())
            );
        }
    }
}

fn bench_rollout_engines(dtypes: &[(&str, DType)], dev: Device) {
    println!(
        "\n=== 2. Autoregressive Rollout @ 64x64 (ForwardPlans): OmniRolloutEngine vs FlowWorldModel ==="
    );
    println!("{:-<108}", "");
    let (warmup, iters) = (4usize, 30usize);
    let init_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));

    for &(dt_name, dtype) in dtypes {
        for (solver_label, sample) in [
            ("1-step Euler", SampleConfig::new(OdeSolver::Euler, 1)),
            ("3-step Euler", SampleConfig::new(OdeSolver::Euler, 3)),
            ("3-step CFG1.5", SampleConfig::new(OdeSolver::Euler, 3).with_cfg_scale(1.5)),
        ] {
            let mut omni_eng = OmniRolloutEngine::new(make_omni_nano(64, 9, dtype, dev), sample, 123)
                .expect("OmniRolloutEngine::new");
            omni_eng.reset_tensor(init_ctx.clone(), Some(123)).expect("reset");
            for i in 0..warmup {
                let _ = omni_eng.step(&Action::Discrete((i % 9) as u32)).expect("omni warmup");
            }
            let omni_rep0 = omni_eng.plan_replays();
            let omni_ms = measure_ms(dev, 0, iters, |i| {
                let _ = omni_eng.step(&Action::Discrete(((i - warmup) % 9) as u32)).expect("omni step");
            });
            let omni_rep = omni_eng.plan_replays() - omni_rep0;

            let mut world_eng =
                RolloutEngine::new(make_world_nano(64, 9, dtype, dev), sample, 123).expect("RolloutEngine");
            world_eng.reset_tensor(init_ctx.clone(), Some(123)).expect("reset");
            for i in 0..warmup {
                let _ = world_eng.step(&Action::Discrete((i % 9) as u32)).expect("world warmup");
            }
            let world_rep0 = world_eng.plan_replays();
            let world_ms = measure_ms(dev, 0, iters, |i| {
                let _ = world_eng.step(&Action::Discrete(((i - warmup) % 9) as u32)).expect("world step");
            });
            let world_rep = world_eng.plan_replays() - world_rep0;

            println!(
                "{dt_name} {solver_label:<13} | Omni: {omni_ms:6.3} ms ({:6.1} FPS, rep {omni_rep}/{iters}) | World: {world_ms:6.3} ms ({:6.1} FPS, rep {world_rep}/{iters}){}",
                1000.0 / omni_ms,
                1000.0 / world_ms,
                opt_refusal("omni_refusal", omni_eng.plan_refusal())
            );
        }
    }
}

fn bench_temporal_detect(dtypes: &[(&str, DType)], dev: Device) {
    println!("\n=== 3. TemporalDetectEngine @ 64x64 (Nano): Predictive Fusion ON vs OFF ===");
    println!("{:-<96}", "");
    let (nms, warmup, iters) = (default_nms(), 4usize, 25usize);
    let frames = make_arena_frames(64, warmup + iters + 2);

    for &(dt_name, dtype) in dtypes {
        for (tag, fusion, emit_ant, emit_rd) in [
            ("fusion=ON  ant=ON  rd=ON ", true, true, true),
            ("fusion=ON  ant=ON  rd=OFF", true, true, false),
            ("fusion=OFF ant=ON  rd=ON ", false, true, true),
            ("fusion=ON  ant=OFF rd=OFF", true, false, false),
        ] {
            let mut eng = TemporalDetectEngine::new(
                make_omni_nano(64, 9, dtype, dev),
                nms.clone(),
                DEFAULT_IOU_FUSION_ALPHA,
            )
            .expect("TemporalDetectEngine::new")
            .with_predictive_fusion(fusion)
            .with_emit_anticipated(emit_ant)
            .with_emit_reward_done(emit_rd);
            let _ = eng.reset(&frames[0], 42).expect("reset");
            for i in 0..warmup {
                let _ = eng.detect_next(&frames[i + 1], Some(&Action::Discrete((i % 9) as u32))).expect("w");
            }
            let rep0 = eng.plan_replays();
            let ms = measure_ms(dev, 0, iters, |i| {
                let _ = eng
                    .detect_next(&frames[warmup + i + 1], Some(&Action::Discrete(((warmup + i) % 9) as u32)))
                    .expect("detect_next");
            });
            println!(
                "{dt_name} {tag} | {ms:7.3} ms/frame | {:7.1} FPS | rep {}/{iters}{}",
                1000.0 / ms,
                eng.plan_replays() - rep0,
                opt_refusal("refusal", eng.plan_refusal())
            );
        }
    }
}

fn bench_batched_rollout(dtypes: &[(&str, DType)], dev: Device) {
    println!("\n=== 4. BatchedOmniRolloutEngine (B=16, 1-step Euler) @ 64x64 vs BatchedRolloutEngine ===");
    println!("{:-<112}", "");
    let (batch, warmup, iters) = (16usize, 4usize, 20usize);
    let sample = SampleConfig::new(OdeSolver::Euler, 1);
    let init_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));
    let actions: Vec<Action> = (0..batch).map(|b| Action::Discrete((b % 9) as u32)).collect();
    let nms = default_nms();

    for &(dt_name, dtype) in dtypes {
        for (mode, step_tag, det_tag, show_p_rep) in [
            (BatchedPriorMode::FullEncode, "FullEncode step ", "FullEnc lat+det ", false),
            (BatchedPriorMode::FuturePyramidReuse, "FutureReuse step", "FutReuse lat+det", true),
        ] {
            let mut bat =
                BatchedOmniRolloutEngine::new(make_omni_nano(64, 9, dtype, dev), sample, batch, 123)
                    .expect("BatchedOmniRolloutEngine::new")
                    .with_prior_mode(mode);
            bat.reset_tensor_broadcast(init_ctx.clone(), Some(123)).expect("reset");
            for _ in 0..warmup {
                let _ = bat.step_batch(&actions).expect("warmup");
            }
            let (rep0, prep0) = (bat.plan_replays(), bat.perception_plan_replays());
            let step_ms = measure_ms(dev, 0, iters, |_| {
                let _ = bat.step_batch(&actions).expect("step_batch");
            });
            let (rep, prep) = (bat.plan_replays() - rep0, bat.perception_plan_replays() - prep0);
            let extra = if show_p_rep {
                format!(", p_rep={prep}/{iters}")
            } else {
                opt_refusal("refusal", bat.plan_refusal())
            };
            println!(
                "{dt_name} Omni B={batch} {step_tag} | {step_ms:6.2} ms/step | {:7.0} br/s | replays={rep}/{iters}{extra}",
                (batch as f64) * 1000.0 / step_ms
            );

            let run_lat_det = |b: &mut BatchedOmniRolloutEngine<FoloOmniModel>| {
                let st = b.step_batch_latents(&actions).expect("step_batch_latents");
                let _ = b
                    .decode_branch_detections(
                        st.future_pyramid.as_ref().expect("future_pyramid"),
                        &nms,
                        DEFAULT_IOU_FUSION_ALPHA,
                    )
                    .expect("decode");
            };
            for _ in 0..warmup {
                run_lat_det(&mut bat);
            }
            let frep0 = bat.future_head_plan_replays();
            let det_ms = measure_ms(dev, 0, iters, |_| run_lat_det(&mut bat));
            let frep = bat.future_head_plan_replays() - frep0;
            println!(
                "{dt_name} Omni B={batch} {det_tag} | {det_ms:6.2} ms/step | {:7.0} br/s | future_rep={frep}/{iters}",
                (batch as f64) * 1000.0 / det_ms
            );
        }

        let mut world_bat = BatchedRolloutEngine::new(make_world_nano(64, 9, dtype, dev), sample, batch, 123)
            .expect("BatchedRolloutEngine::new");
        world_bat.reset_tensor_broadcast(init_ctx.clone(), Some(123)).expect("reset");
        for _ in 0..warmup {
            let _ = world_bat.step_batch(&actions).expect("warmup");
        }
        let w_rep0 = world_bat.plan_replays();
        let world_ms = measure_ms(dev, 0, iters, |_| {
            let _ = world_bat.step_batch(&actions).expect("step_batch");
        });
        println!(
            "{dt_name} World B={batch} step_batch      | {world_ms:6.2} ms/step | {:7.0} br/s | replays={}/{iters}",
            (batch as f64) * 1000.0 / world_ms,
            world_bat.plan_replays() - w_rep0
        );
    }
}

fn bench_planners(dtypes: &[(&str, DType)], dev: Device) {
    println!("\n=== 5. MPC Planners (horizon=6, 1-step Euler) @ 64x64: OmniPlanner vs WorldPlanner ===");
    println!("{:-<112}", "");
    let decisions = 10usize;
    let action_space = discrete_space(4);
    let sample = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let init_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));
    let obj_reward = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
    let obj_aware = vec![
        OmniPlanObjective::NeuralReward { weight: 1.0 },
        OmniPlanObjective::Approach {
            actor_class: "player".into(),
            target_class: "star".into(),
            weight: 0.5,
        },
        OmniPlanObjective::Avoid {
            actor_class: "player".into(),
            hazard_class: "bouncer".into(),
            min_dist_norm: 0.2,
            penalty: 1.0,
        },
    ];
    let configs = [
        ("BeamSearch (H=6, W=4, A=4 -> B=16)", PlannerConfig::beam_search(6, 4).with_seed(42), 16usize),
        ("CEM        (H=6, N=16, E=4, it=2)", PlannerConfig::cem(6, 16, 4, 2).with_seed(42), 16usize),
        ("MPPI       (H=6, N=16, it=1)", PlannerConfig::mppi(6, 16, 1.0).with_seed(42), 16usize),
    ];

    for &(dt_name, dtype) in dtypes {
        println!("\n--- {dt_name} Pixel 64x64 (Nano, horizon=6) ---");
        for (label, pcfg, batch_size) in &configs {
            let run_omni = |ocfg: OmniPlannerConfig, ac: Option<OmniActorCritic>| {
                let mut eng =
                    BatchedOmniRolloutEngine::new(make_omni_nano(64, 4, dtype, dev), sample, *batch_size, 42)
                        .expect("eng");
                eng.reset_tensor_broadcast(init_ctx.clone(), Some(42)).expect("reset");
                let root = eng.state().branch_state(0).expect("root");
                let mut pl = OmniPlanner::from_engine(eng, action_space.clone(), ocfg).expect("pl");
                if let Some(ac) = ac {
                    pl = pl.with_actor_critic(ac).expect("with_actor_critic");
                }
                for _ in 0..2 {
                    let _ = pl.plan_from_state(&root).expect("warmup");
                }
                let (r0, f0) = (pl.engine().plan_replays(), pl.engine().future_head_plan_replays());
                let ms = measure_ms(dev, 0, decisions, |_| {
                    let _ = pl.plan_from_state(&root).expect("plan");
                });
                (
                    ms,
                    1000.0 / ms,
                    pl.engine().plan_replays() - r0,
                    pl.engine().future_head_plan_replays() - f0,
                )
            };

            let (fast_ms, fast_hz, _, _) =
                run_omni(OmniPlannerConfig::new(pcfg.clone(), obj_reward.clone()), None);
            let (obj_ms, obj_hz, _, frep_o) =
                run_omni(OmniPlannerConfig::new(pcfg.clone(), obj_aware.clone()), None);

            let ac_cfg = OmniActorCriticConfig::for_model(make_omni_nano(64, 4, dtype, dev).config());
            let ac = place_eval(OmniActorCritic::new(ac_cfg, &mut Rng::seed(99)).expect("ac"), dtype, dev);
            let ac_fast = ac.clone_weights().expect("ac clone");
            let (pol_ms, pol_hz, rep_p, _) =
                run_omni(OmniPlannerConfig::new(pcfg.clone(), obj_aware.clone()), Some(ac));
            let (pfast_ms, pfast_hz, rep_pf, _) = run_omni(
                OmniPlannerConfig::new(pcfg.clone(), obj_aware.clone())
                    .with_fast_future_prior(true)
                    .with_fast_future_rl_features(true),
                Some(ac_fast),
            );

            let mut eng_w =
                BatchedRolloutEngine::new(make_world_nano(64, 4, dtype, dev), sample, *batch_size, 42)
                    .expect("eng");
            eng_w.reset_tensor_broadcast(init_ctx.clone(), Some(42)).expect("reset");
            let root_w = eng_w.state().branch_state(0).expect("root");
            let mut pl_w = WorldPlanner::from_engine(eng_w, action_space.clone(), pcfg.clone()).expect("pl");
            let w_ms = measure_ms(dev, 2, decisions, |_| {
                let _ = pl_w.plan_from_state(&root_w).expect("plan");
            });

            println!(
                "{label:<35} | Rew: {fast_ms:6.2}ms ({fast_hz:4.1}Hz) | Obj: {obj_ms:6.2}ms ({obj_hz:4.1}Hz, f={frep_o}) | PolObj: {pol_ms:6.2}ms ({pol_hz:4.1}Hz, r={rep_p}) | PolFast: {pfast_ms:6.2}ms ({pfast_hz:4.1}Hz, r={rep_pf}) | World: {w_ms:6.2}ms ({:4.1}Hz)",
                1000.0 / w_ms
            );
        }
    }
}

/// Compare per-class cutoffs on the reference and cached paths with identical images and weights.
fn bench_reflex_thresholds(dtypes: &[(&str, DType)], dev: Device) {
    let frames = make_arena_frames(256, 8);
    let nms =
        NmsConfig { conf: 0.25, per_class_conf: Some([(1, 0.14), (2, 0.45)].into()), ..NmsConfig::default() };
    for &(label, dtype) in dtypes {
        let model = make_omni_nano(256, 9, dtype, dev);
        for planned in [false, true] {
            let mut runner = OmniReflexRunner::new(nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
            runner.set_plans_enabled(planned);
            for frame in &frames {
                runner.step(&model, None, frame).unwrap();
            }
            let before = runner.plan_replays();
            let mut elapsed: Vec<f64> = frames
                .iter()
                .cycle()
                .take(40)
                .map(|frame| {
                    let start = Instant::now();
                    std::hint::black_box(runner.step(&model, None, frame).unwrap());
                    start.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            elapsed.sort_by(f64::total_cmp);
            println!(
                "Reflex 256x256 {label} plans={planned} replays={}/40 median={:.3} ms p90={:.3} ms",
                runner.plan_replays() - before,
                (elapsed[19] + elapsed[20]) * 0.5,
                elapsed[35]
            );
        }
    }
}

fn main() {
    let force_cpu = std::env::args().any(|a| a == "--cpu");
    if std::env::args().any(|a| a == "--tensor-cores") && !force_cpu {
        println!("Requested tensor cores (coop_f16): accepted={}", folo_gpu::request_tensor_cores());
    }
    let (dev, dtypes): (Device, Vec<(&str, DType)>) = if force_cpu {
        println!("=== FOLO-Omni Speed Microbenchmarks (CPU mode) ===");
        (Device::Cpu, vec![("F32", DType::F32)])
    } else if let Ok(ctx) = folo_gpu::GpuContext::shared() {
        let dev = folo_gpu::init().expect("init folo-gpu");
        let sum = ctx.summary();
        println!("=== FOLO-Omni Speed Microbenchmarks (GPU mode) ===");
        println!(
            "Adapter: {} ({}, shader_f16={}, tensor_cores={})",
            sum.name,
            sum.backend,
            ctx.caps().shader_f16,
            ctx.tensor_cores()
        );
        let mut list = vec![("F32", DType::F32)];
        if ctx.caps().shader_f16 {
            list.push(("F16", DType::F16));
        }
        (dev, list)
    } else {
        eprintln!("No GPU adapter available; falling back to CPU (F32).");
        (Device::Cpu, vec![("F32", DType::F32)])
    };

    if std::env::args().any(|a| a == "--reflex-thresholds") {
        bench_reflex_thresholds(&dtypes, dev);
        return;
    }
    println!("\n=== Parameter counts (64x64, context=4, discrete=9, 4 classes, reward/done=true) ===");
    let classes = arena_classes();
    for scale in OmniScale::ALL {
        let cfg = OmniModelConfig::new(
            scale,
            [64, 64],
            classes.len(),
            4,
            WorldActionConfig::Discrete { num_actions: 9 },
        )
        .with_class_names(classes.clone());
        let p = FoloOmniModel::new(cfg, &mut Rng::seed(0)).expect("init").num_parameters();
        println!("  {:<18}: {:>10} params", scale.as_str(), p);
    }
    let world_p = FlowWorldModel::new(
        WorldModelConfig::new(WorldScale::Nano, [64, 64], 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_reward_done(true),
        &mut Rng::seed(0),
    )
    .expect("world")
    .num_parameters();
    let v2_p = FoloV2Model::new(FoloV2Config::new("n", classes.len()).expect("v2cfg").with_iou_head(true))
        .expect("v2")
        .num_parameters();
    println!("  {:<18}: {:>10} params", "folo-world-n", world_p);
    println!("  {:<18}: {:>10} params", "folo2-n (iou)", v2_p);

    bench_single_image_detection(&dtypes, dev);
    bench_rollout_engines(&dtypes, dev);
    bench_temporal_detect(&dtypes, dev);
    bench_batched_rollout(&dtypes, dev);
    bench_planners(&dtypes, dev);
}
