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
//! Run on GPU in release mode:
//! ```sh
//! cargo bench -p folo-omni --bench omni_speed
//! ```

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

fn arena_classes() -> Vec<String> {
    env_entity_classes("arena").expect("arena classes").iter().map(|s| (*s).to_string()).collect()
}

fn discrete_space(n: usize) -> ActionSpace {
    ActionSpace::Discrete { names: (0..n).map(|i| format!("a{i}")).collect() }
}

fn make_arena_frames(size: u32, count: usize) -> Vec<Image> {
    let env_cfg = EnvConfig {
        resolution: [size, size],
        fps: 15.0,
        max_steps: (count + 8) as u32,
        continuous: Some(false),
    };
    let mut env = create_env("arena", env_cfg).expect("create arena");
    let init = env.reset(42);
    let mut frames = Vec::with_capacity(count);
    frames.push(init.frame);
    for i in 1..count {
        let out = env.step(&Action::Discrete((i % 9) as u32));
        frames.push(out.frame);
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
    let mut m = FoloOmniModel::new(cfg, &mut Rng::seed(42)).expect("FoloOmniModel::new");
    if dtype != DType::F32 {
        m.to_dtype(dtype).expect("to_dtype");
    }
    if !dev.is_cpu() {
        m.to_device(dev).expect("to_device");
    }
    m.eval();
    m
}

fn make_world_nano(size: u32, num_actions: usize, dtype: DType, dev: Device) -> FlowWorldModel {
    let cfg =
        WorldModelConfig::new(WorldScale::Nano, [size, size], 4, WorldActionConfig::Discrete { num_actions })
            .with_reward_done(true);
    let mut m = FlowWorldModel::new(cfg, &mut Rng::seed(42)).expect("FlowWorldModel::new");
    if dtype != DType::F32 {
        m.to_dtype(dtype).expect("to_dtype");
    }
    if !dev.is_cpu() {
        m.to_device(dev).expect("to_device");
    }
    m.eval();
    m
}

fn make_v2_nano_predictor(size: u32, dtype: DType, dev: Device) -> Predictor {
    let num_classes = arena_classes().len();
    let v2_cfg = FoloV2Config::new("n", num_classes).expect("FoloV2Config").with_iou_head(true);
    let mut m = FoloV2Model::new(v2_cfg).expect("FoloV2Model::new");
    m.fuse().expect("fuse FoloV2Model");
    if dtype != DType::F32 {
        m.to_dtype(dtype).expect("to_dtype");
    }
    if !dev.is_cpu() {
        m.to_device(dev).expect("to_device");
    }
    m.eval();
    let pcfg = PredictConfig { imgsz: size, conf: 0.25, iou: 0.45, rect: false, ..PredictConfig::default() };
    Predictor::new_v2(m, pcfg).expect("Predictor::new_v2")
}

fn bench_single_image_detection(dtypes: &[(&str, DType)], dev: Device) {
    println!("\n=== 1. Single-Image Detection: FoloOmniModel::detect_image vs FoloV2Model (Nano) ===");
    println!("{:-<96}", "");
    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
    let warmup = 6usize;
    let iters = 40usize;

    for &size in &[64usize, 256usize] {
        let frame = make_arena_frames(size as u32, 1).pop().expect("frame");
        for &(dt_name, dtype) in dtypes {
            let omni = make_omni_nano(size, 9, dtype, dev);
            for _ in 0..warmup {
                let _ = omni.detect_image(&frame, &nms, DEFAULT_IOU_FUSION_ALPHA).expect("omni detect");
            }
            sync(dev);
            let omni_rep0 = omni.vision_plan_replays();
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = omni.detect_image(&frame, &nms, DEFAULT_IOU_FUSION_ALPHA).expect("omni detect");
            }
            sync(dev);
            let omni_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let omni_fps = 1000.0 / omni_ms;
            let omni_rep = omni.vision_plan_replays() - omni_rep0;

            let pred = make_v2_nano_predictor(size as u32, dtype, dev);
            for _ in 0..warmup {
                let _ = pred.predict(&frame).expect("v2 detect");
            }
            sync(dev);
            let t1 = Instant::now();
            for _ in 0..iters {
                let _ = pred.predict(&frame).expect("v2 detect");
            }
            sync(dev);
            let v2_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let v2_fps = 1000.0 / v2_ms;

            println!(
                "{dt_name} {size:3}x{size:<3} | FoloOmniModel: {omni_ms:6.3} ms ({omni_fps:7.1} FPS, rep {omni_rep}/{iters}) | FoloV2Model: {v2_ms:6.3} ms ({v2_fps:7.1} FPS) | ratio: {:.2}x{}",
                v2_ms / omni_ms,
                omni.vision_plan_refusal().map_or_else(String::new, |r| format!(" | refusal={r}"))
            );
        }
    }
}

fn bench_rollout_engines(dtypes: &[(&str, DType)], dev: Device) {
    println!(
        "\n=== 2. Autoregressive Rollout @ 64x64 (ForwardPlans): OmniRolloutEngine vs FlowWorldModel ==="
    );
    println!("{:-<108}", "");
    let warmup = 4usize;
    let iters = 30usize;
    let init_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));

    for &(dt_name, dtype) in dtypes {
        for (solver_label, sample) in [
            ("1-step Euler", SampleConfig::new(OdeSolver::Euler, 1)),
            ("3-step Euler", SampleConfig::new(OdeSolver::Euler, 3)),
            ("3-step CFG1.5", SampleConfig::new(OdeSolver::Euler, 3).with_cfg_scale(1.5)),
        ] {
            // FoloOmniModel OmniRolloutEngine
            let omni = make_omni_nano(64, 9, dtype, dev);
            let mut omni_eng = OmniRolloutEngine::new(omni, sample, 123).expect("OmniRolloutEngine::new");
            omni_eng.reset_tensor(init_ctx.clone(), Some(123)).expect("reset");
            for i in 0..warmup {
                let _ = omni_eng.step(&Action::Discrete((i % 9) as u32)).expect("omni warmup");
            }
            sync(dev);
            let omni_rep0 = omni_eng.plan_replays();
            let t0 = Instant::now();
            for i in 0..iters {
                let _ = omni_eng.step(&Action::Discrete((i % 9) as u32)).expect("omni step");
            }
            sync(dev);
            let omni_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let omni_fps = 1000.0 / omni_ms;
            let omni_rep = omni_eng.plan_replays() - omni_rep0;

            // Standalone FlowWorldModel RolloutEngine
            let world = make_world_nano(64, 9, dtype, dev);
            let mut world_eng = RolloutEngine::new(world, sample, 123).expect("RolloutEngine::new");
            world_eng.reset_tensor(init_ctx.clone(), Some(123)).expect("reset");
            for i in 0..warmup {
                let _ = world_eng.step(&Action::Discrete((i % 9) as u32)).expect("world warmup");
            }
            sync(dev);
            let world_rep0 = world_eng.plan_replays();
            let t1 = Instant::now();
            for i in 0..iters {
                let _ = world_eng.step(&Action::Discrete((i % 9) as u32)).expect("world step");
            }
            sync(dev);
            let world_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let world_fps = 1000.0 / world_ms;
            let world_rep = world_eng.plan_replays() - world_rep0;

            println!(
                "{dt_name} {solver_label:<13} | Omni: {omni_ms:6.3} ms ({omni_fps:6.1} FPS, rep {omni_rep}/{iters}) | World: {world_ms:6.3} ms ({world_fps:6.1} FPS, rep {world_rep}/{iters}){}",
                omni_eng.plan_refusal().map_or_else(String::new, |r| format!(" | omni_refusal={r}"))
            );
        }
    }
}

fn bench_temporal_detect(dtypes: &[(&str, DType)], dev: Device) {
    println!("\n=== 3. TemporalDetectEngine @ 64x64 (Nano): Predictive Fusion ON vs OFF ===");
    println!("{:-<96}", "");
    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
    let warmup = 4usize;
    let iters = 25usize;
    let frames = make_arena_frames(64, warmup + iters + 2);

    for &(dt_name, dtype) in dtypes {
        for (tag, fusion, emit_ant, emit_rd) in [
            ("fusion=ON  ant=ON  rd=ON ", true, true, true),
            ("fusion=ON  ant=ON  rd=OFF", true, true, false),
            ("fusion=OFF ant=ON  rd=ON ", false, true, true),
            ("fusion=ON  ant=OFF rd=OFF", true, false, false),
        ] {
            let omni = make_omni_nano(64, 9, dtype, dev);
            let mut eng = TemporalDetectEngine::new(omni, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .expect("TemporalDetectEngine::new")
                .with_predictive_fusion(fusion)
                .with_emit_anticipated(emit_ant)
                .with_emit_reward_done(emit_rd);
            let _ = eng.reset(&frames[0], 42).expect("reset");
            for i in 0..warmup {
                let act = Action::Discrete((i % 9) as u32);
                let _ = eng.detect_next(&frames[i + 1], Some(&act)).expect("warmup");
            }
            sync(dev);
            let rep0 = eng.plan_replays();
            let t0 = Instant::now();
            for i in 0..iters {
                let act = Action::Discrete(((warmup + i) % 9) as u32);
                let _ = eng.detect_next(&frames[warmup + i + 1], Some(&act)).expect("detect_next");
            }
            sync(dev);
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let fps = 1000.0 / ms;
            let rep = eng.plan_replays() - rep0;
            println!(
                "{dt_name} {tag} | {ms:7.3} ms/frame | {fps:7.1} FPS | rep {rep}/{iters}{}",
                eng.plan_refusal().map_or_else(String::new, |r| format!(" | refusal={r}"))
            );
        }
    }
}

fn bench_batched_rollout(dtypes: &[(&str, DType)], dev: Device) {
    println!("\n=== 4. BatchedOmniRolloutEngine (B=16, 1-step Euler) @ 64x64 vs BatchedRolloutEngine ===");
    println!("{:-<112}", "");
    let batch = 16usize;
    let warmup = 4usize;
    let iters = 20usize;
    let sample = SampleConfig::new(OdeSolver::Euler, 1);
    let init_ctx = Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(7));
    let actions: Vec<Action> = (0..batch).map(|b| Action::Discrete((b % 9) as u32)).collect();
    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };

    for &(dt_name, dtype) in dtypes {
        // 1. BatchedOmniRolloutEngine (step_batch)
        let omni = make_omni_nano(64, 9, dtype, dev);
        let mut omni_bat =
            BatchedOmniRolloutEngine::new(omni, sample, batch, 123).expect("BatchedOmniRolloutEngine::new");
        omni_bat.reset_tensor_broadcast(init_ctx.clone(), Some(123)).expect("reset");
        for _ in 0..warmup {
            let _ = omni_bat.step_batch(&actions).expect("warmup");
        }
        sync(dev);
        let rep0 = omni_bat.plan_replays();
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = omni_bat.step_batch(&actions).expect("step_batch");
        }
        sync(dev);
        let omni_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let omni_br_s = (batch as f64) * 1000.0 / omni_ms;
        let omni_rep = omni_bat.plan_replays() - rep0;

        // 2. BatchedOmniRolloutEngine (step_batch_latents + decode_branch_detections)
        for _ in 0..warmup {
            let st = omni_bat.step_batch_latents(&actions).expect("warmup lat");
            let fp = st.future_pyramid.as_ref().expect("future_pyramid");
            let _ = omni_bat.decode_branch_detections(fp, &nms, DEFAULT_IOU_FUSION_ALPHA).expect("decode");
        }
        sync(dev);
        let frep0 = omni_bat.future_head_plan_replays();
        let t_det = Instant::now();
        for _ in 0..iters {
            let st = omni_bat.step_batch_latents(&actions).expect("step_batch_latents");
            let fp = st.future_pyramid.as_ref().expect("future_pyramid");
            let _ = omni_bat.decode_branch_detections(fp, &nms, DEFAULT_IOU_FUSION_ALPHA).expect("decode");
        }
        sync(dev);
        let omni_det_ms = t_det.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let omni_det_br_s = (batch as f64) * 1000.0 / omni_det_ms;
        let omni_frep = omni_bat.future_head_plan_replays() - frep0;

        // 3. BatchedOmniRolloutEngine (FuturePyramidReuse: step_batch & lat+future_det)
        let omni_fp = make_omni_nano(64, 9, dtype, dev);
        let mut omni_bat_fp = BatchedOmniRolloutEngine::new(omni_fp, sample, batch, 123)
            .expect("BatchedOmniRolloutEngine::new")
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        omni_bat_fp.reset_tensor_broadcast(init_ctx.clone(), Some(123)).expect("reset");
        for _ in 0..warmup {
            let _ = omni_bat_fp.step_batch(&actions).expect("warmup fp");
        }
        sync(dev);
        let fp_rep0 = omni_bat_fp.plan_replays();
        let fp_prep0 = omni_bat_fp.perception_plan_replays();
        let t_fp = Instant::now();
        for _ in 0..iters {
            let _ = omni_bat_fp.step_batch(&actions).expect("step_batch fp");
        }
        sync(dev);
        let omni_fp_ms = t_fp.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let omni_fp_br_s = (batch as f64) * 1000.0 / omni_fp_ms;
        let omni_fp_rep = omni_bat_fp.plan_replays() - fp_rep0;
        let omni_fp_prep = omni_bat_fp.perception_plan_replays() - fp_prep0;

        for _ in 0..warmup {
            let st = omni_bat_fp.step_batch_latents(&actions).expect("warmup fp lat");
            let fp = st.future_pyramid.as_ref().expect("future_pyramid");
            let _ = omni_bat_fp.decode_branch_detections(fp, &nms, DEFAULT_IOU_FUSION_ALPHA).expect("decode");
        }
        sync(dev);
        let fp_frep0 = omni_bat_fp.future_head_plan_replays();
        let t_fp_det = Instant::now();
        for _ in 0..iters {
            let st = omni_bat_fp.step_batch_latents(&actions).expect("step_batch_latents fp");
            let fp = st.future_pyramid.as_ref().expect("future_pyramid");
            let _ = omni_bat_fp.decode_branch_detections(fp, &nms, DEFAULT_IOU_FUSION_ALPHA).expect("decode");
        }
        sync(dev);
        let omni_fp_det_ms = t_fp_det.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let omni_fp_det_br_s = (batch as f64) * 1000.0 / omni_fp_det_ms;
        let omni_fp_frep = omni_bat_fp.future_head_plan_replays() - fp_frep0;

        // 4. Standalone BatchedRolloutEngine (FlowWorldModel)
        let world = make_world_nano(64, 9, dtype, dev);
        let mut world_bat =
            BatchedRolloutEngine::new(world, sample, batch, 123).expect("BatchedRolloutEngine::new");
        world_bat.reset_tensor_broadcast(init_ctx.clone(), Some(123)).expect("reset");
        for _ in 0..warmup {
            let _ = world_bat.step_batch(&actions).expect("warmup");
        }
        sync(dev);
        let w_rep0 = world_bat.plan_replays();
        let t1 = Instant::now();
        for _ in 0..iters {
            let _ = world_bat.step_batch(&actions).expect("step_batch");
        }
        sync(dev);
        let world_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let world_br_s = (batch as f64) * 1000.0 / world_ms;
        let world_rep = world_bat.plan_replays() - w_rep0;

        println!(
            "{dt_name} Omni B={batch} FullEncode step  | {omni_ms:6.2} ms/step | {omni_br_s:7.0} br/s | replays={omni_rep}/{iters}{}",
            omni_bat.plan_refusal().map_or_else(String::new, |r| format!(" | refusal={r}"))
        );
        println!(
            "{dt_name} Omni B={batch} FutureReuse step | {omni_fp_ms:6.2} ms/step | {omni_fp_br_s:7.0} br/s | replays={omni_fp_rep}/{iters}, p_rep={omni_fp_prep}/{iters}"
        );
        println!(
            "{dt_name} Omni B={batch} FullEnc lat+det  | {omni_det_ms:6.2} ms/step | {omni_det_br_s:7.0} br/s | future_rep={omni_frep}/{iters}"
        );
        println!(
            "{dt_name} Omni B={batch} FutReuse lat+det | {omni_fp_det_ms:6.2} ms/step | {omni_fp_det_br_s:7.0} br/s | future_rep={omni_fp_frep}/{iters}"
        );
        println!(
            "{dt_name} World B={batch} step_batch      | {world_ms:6.2} ms/step | {world_br_s:7.0} br/s | replays={world_rep}/{iters}",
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
    let obj_reward_only = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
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
            // 1. OmniPlanner (NeuralReward fast path)
            let m_fast = make_omni_nano(64, 4, dtype, dev);
            let mut eng_fast = BatchedOmniRolloutEngine::new(m_fast, sample, *batch_size, 42).expect("eng");
            eng_fast.reset_tensor_broadcast(init_ctx.clone(), Some(42)).expect("reset");
            let root_omni = eng_fast.state().branch_state(0).expect("root");
            let ocfg_fast = OmniPlannerConfig::new(pcfg.clone(), obj_reward_only.clone());
            let mut pl_fast =
                OmniPlanner::from_engine(eng_fast, action_space.clone(), ocfg_fast).expect("pl");
            for _ in 0..2 {
                let _ = pl_fast.plan_from_state(&root_omni).expect("warmup");
            }
            sync(dev);
            let rep_f0 = pl_fast.engine().plan_replays();
            let t0 = Instant::now();
            for _ in 0..decisions {
                let _ = pl_fast.plan_from_state(&root_omni).expect("plan");
            }
            sync(dev);
            let fast_ms = t0.elapsed().as_secs_f64() * 1000.0 / (decisions as f64);
            let fast_hz = 1000.0 / fast_ms;
            let rep_f = pl_fast.engine().plan_replays() - rep_f0;

            // 2. OmniPlanner (Object-Aware: Approach + Avoid + NeuralReward)
            let m_obj = make_omni_nano(64, 4, dtype, dev);
            let mut eng_obj = BatchedOmniRolloutEngine::new(m_obj, sample, *batch_size, 42).expect("eng");
            eng_obj.reset_tensor_broadcast(init_ctx.clone(), Some(42)).expect("reset");
            let ocfg_obj = OmniPlannerConfig::new(pcfg.clone(), obj_aware.clone());
            let mut pl_obj = OmniPlanner::from_engine(eng_obj, action_space.clone(), ocfg_obj).expect("pl");
            for _ in 0..2 {
                let _ = pl_obj.plan_from_state(&root_omni).expect("warmup");
            }
            sync(dev);
            let rep_o0 = pl_obj.engine().plan_replays();
            let frep_o0 = pl_obj.engine().future_head_plan_replays();
            let t1 = Instant::now();
            for _ in 0..decisions {
                let _ = pl_obj.plan_from_state(&root_omni).expect("plan");
            }
            sync(dev);
            let obj_ms = t1.elapsed().as_secs_f64() * 1000.0 / (decisions as f64);
            let obj_hz = 1000.0 / obj_ms;
            let rep_o = pl_obj.engine().plan_replays() - rep_o0;
            let frep_o = pl_obj.engine().future_head_plan_replays() - frep_o0;

            // 3. OmniPlanner (Policy-Guided Object-Aware, exact default RL features)
            let m_pol = make_omni_nano(64, 4, dtype, dev);
            let ac_cfg = OmniActorCriticConfig::for_model(m_pol.config());
            let mut ac = OmniActorCritic::new(ac_cfg, &mut Rng::seed(99)).expect("OmniActorCritic::new");
            if dtype != DType::F32 {
                ac.to_dtype(dtype).expect("ac to_dtype");
            }
            if !dev.is_cpu() {
                ac.to_device(dev).expect("ac to_device");
            }
            ac.eval();
            let ac_fast = ac.clone_weights().expect("ac clone");
            let mut eng_pol = BatchedOmniRolloutEngine::new(m_pol, sample, *batch_size, 42).expect("eng");
            eng_pol.reset_tensor_broadcast(init_ctx.clone(), Some(42)).expect("reset");
            let ocfg_pol = OmniPlannerConfig::new(pcfg.clone(), obj_aware.clone());
            let mut pl_pol = OmniPlanner::from_engine(eng_pol, action_space.clone(), ocfg_pol)
                .expect("pl")
                .with_actor_critic(ac)
                .expect("with_actor_critic");
            for _ in 0..2 {
                let _ = pl_pol.plan_from_state(&root_omni).expect("warmup");
            }
            sync(dev);
            let rep_p0 = pl_pol.engine().plan_replays();
            let t_pol = Instant::now();
            for _ in 0..decisions {
                let _ = pl_pol.plan_from_state(&root_omni).expect("plan");
            }
            sync(dev);
            let pol_ms = t_pol.elapsed().as_secs_f64() * 1000.0 / (decisions as f64);
            let pol_hz = 1000.0 / pol_ms;
            let rep_p = pl_pol.engine().plan_replays() - rep_p0;

            // 4. OmniPlanner (Policy-Guided Object-Aware + fast_future_prior + fast_future_rl_features)
            let m_pfast = make_omni_nano(64, 4, dtype, dev);
            let mut eng_pfast = BatchedOmniRolloutEngine::new(m_pfast, sample, *batch_size, 42).expect("eng");
            eng_pfast.reset_tensor_broadcast(init_ctx.clone(), Some(42)).expect("reset");
            let ocfg_pfast = OmniPlannerConfig::new(pcfg.clone(), obj_aware.clone())
                .with_fast_future_prior(true)
                .with_fast_future_rl_features(true);
            let mut pl_pfast = OmniPlanner::from_engine(eng_pfast, action_space.clone(), ocfg_pfast)
                .expect("pl")
                .with_actor_critic(ac_fast)
                .expect("with_actor_critic");
            for _ in 0..2 {
                let _ = pl_pfast.plan_from_state(&root_omni).expect("warmup");
            }
            sync(dev);
            let rep_pf0 = pl_pfast.engine().plan_replays();
            let t_pfast = Instant::now();
            for _ in 0..decisions {
                let _ = pl_pfast.plan_from_state(&root_omni).expect("plan");
            }
            sync(dev);
            let pfast_ms = t_pfast.elapsed().as_secs_f64() * 1000.0 / (decisions as f64);
            let pfast_hz = 1000.0 / pfast_ms;
            let rep_pf = pl_pfast.engine().plan_replays() - rep_pf0;

            // 5. Standalone WorldPlanner (FlowWorldModel)
            let m_world = make_world_nano(64, 4, dtype, dev);
            let mut eng_w = BatchedRolloutEngine::new(m_world, sample, *batch_size, 42).expect("eng");
            eng_w.reset_tensor_broadcast(init_ctx.clone(), Some(42)).expect("reset");
            let root_w = eng_w.state().branch_state(0).expect("root");
            let mut pl_w = WorldPlanner::from_engine(eng_w, action_space.clone(), pcfg.clone()).expect("pl");
            for _ in 0..2 {
                let _ = pl_w.plan_from_state(&root_w).expect("warmup");
            }
            sync(dev);
            let t2 = Instant::now();
            for _ in 0..decisions {
                let _ = pl_w.plan_from_state(&root_w).expect("plan");
            }
            sync(dev);
            let w_ms = t2.elapsed().as_secs_f64() * 1000.0 / (decisions as f64);
            let w_hz = 1000.0 / w_ms;

            println!(
                "{label:<35} | Rew: {fast_ms:6.2}ms ({fast_hz:4.1}Hz) | Obj: {obj_ms:6.2}ms ({obj_hz:4.1}Hz, f={frep_o}) | PolObj: {pol_ms:6.2}ms ({pol_hz:4.1}Hz, r={rep_p}) | PolFast: {pfast_ms:6.2}ms ({pfast_hz:4.1}Hz, r={rep_pf}) | World: {w_ms:6.2}ms ({w_hz:4.1}Hz)"
            );
            let _ = (rep_f, rep_o);
        }
    }
}

/// Compare per-class cutoffs on the reference and cached paths with identical images and weights.
fn bench_reflex_thresholds(dtypes: &[(&str, DType)], dev: Device) {
    let frames = make_arena_frames(256, 8);
    let nms = NmsConfig {
        conf: 0.25,
        per_class_conf: Some([(1, 0.14), (2, 0.45)].into()),
        conf_inclusive: true,
        ..NmsConfig::default()
    };
    for &(label, dtype) in dtypes {
        let model = make_omni_nano(256, 9, dtype, dev);
        for planned in [false, true] {
            let mut runner = OmniReflexRunner::new(nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
            runner.set_plans_enabled(planned);
            for frame in &frames {
                runner.step(&model, None, frame).unwrap();
            }
            let before = runner.plan_replays();
            let mut elapsed = Vec::with_capacity(40);
            for frame in frames.iter().cycle().take(40) {
                let start = Instant::now();
                std::hint::black_box(runner.step(&model, None, frame).unwrap());
                elapsed.push(start.elapsed().as_secs_f64() * 1e3);
            }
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
    let use_tensor_cores = std::env::args().any(|a| a == "--tensor-cores");
    if use_tensor_cores && !force_cpu {
        let ok = folo_gpu::request_tensor_cores();
        println!("Requested tensor cores (coop_f16): accepted={ok}");
    }
    let (dev, dtypes): (Device, Vec<(&str, DType)>) = if force_cpu {
        println!("=== FOLO-Omni Speed Microbenchmarks (CPU mode) ===");
        (Device::Cpu, vec![("F32", DType::F32)])
    } else {
        match folo_gpu::GpuContext::shared() {
            Ok(ctx) => {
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
            }
            Err(e) => {
                eprintln!("No GPU adapter available ({e}); falling back to CPU (F32).");
                (Device::Cpu, vec![("F32", DType::F32)])
            }
        }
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
