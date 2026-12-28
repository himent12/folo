//! Paired GPU timing of eager and planned temporal detection with RGB perception and d4 dynamics.
//! Run with `cargo bench -p folo-omni --bench temporal_stream`.

mod common;

use common::{init_bench_device, measure_ms, paired_medians, place_eval, to_f32_vec};
use folo_core::rng::Rng;
use folo_core::{DType, Device};
use folo_data::Image;
use folo_data::world::{Action, EnvConfig, create_env};
use folo_omni::{
    FoloOmniModel, LatentOmniModel, OmniModelConfig, OmniScale, TemporalDetectEngine, TemporalDetectOutput,
};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{WorldActionConfig, WorldVae, WorldVaeConfig};

type Engine = TemporalDetectEngine<LatentOmniModel>;
const WARMUP: usize = 4;
const STEPS: usize = 24;
const PAIRS: usize = 9;

fn engine(size: [usize; 2], dev: Device, dtype: DType) -> Engine {
    let cfg =
        OmniModelConfig::new(OmniScale::Nano, size, 4, 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_latent(4, 4)
            .with_pixel_perception(true)
            .with_spd_stem(true)
            .with_memory_channels(16);
    let omni = FoloOmniModel::new(cfg, &mut Rng::seed(42)).unwrap();
    let vae = WorldVae::new(WorldVaeConfig::new(4, 4), &mut Rng::seed(77)).unwrap();
    let model = LatentOmniModel::new(place_eval(omni, dtype, dev), place_eval(vae, dtype, dev)).unwrap();
    // Exercise sparse decoding with the low class-bias prior of an untrained model.
    let nms = NmsConfig { conf: 0.14, iou: 0.45, ..Default::default() };
    Engine::new(model, nms, DEFAULT_IOU_FUSION_ALPHA).unwrap()
}

fn sequence([w, h]: [usize; 2]) -> Vec<(Image, Option<Action>)> {
    let cfg = EnvConfig {
        resolution: [w as u32, h as u32],
        fps: 30.0,
        max_steps: (WARMUP + STEPS + 1) as u32,
        continuous: Some(false),
    };
    let mut env = create_env("arena", cfg).unwrap();
    let mut frames = vec![(env.reset(42).frame, None)];
    for i in 1..=WARMUP + STEPS {
        let action = Action::Discrete((i % 9) as u32);
        frames.push((env.step(&action).frame, (i % 2 == 0).then_some(action)));
    }
    frames
}

fn bench(size: [usize; 2], dev: Device, dtype: DType) {
    let frames = sequence(size);
    let step = |eng: &mut Engine, i: usize| -> TemporalDetectOutput {
        let (frame, action) = &frames[i + 1];
        eng.detect_next(frame, action.as_ref()).unwrap()
    };
    let mut eager = engine(size, dev, dtype);
    eager.set_plans_enabled(false);
    let mut planned = engine(size, dev, dtype);
    for eng in [&mut eager, &mut planned] {
        eng.reset(&frames[0].0, 19).unwrap();
    }
    let mut counts = [0, 0];
    for i in 0..WARMUP + STEPS {
        let (a, b) = (step(&mut eager, i), step(&mut planned, i));
        assert_eq!(a.detections, b.detections, "frame {i}");
        assert_eq!(a.anticipated_detections, b.anticipated_detections, "future {i}");
        assert_eq!(
            (a.frame_index, a.reward, a.done_prob, a.used_prior),
            (b.frame_index, b.reward, b.done_prob, b.used_prior)
        );
        counts[0] += a.detections.len();
        counts[1] += a.anticipated_detections.len();
    }
    let (a, b) = (eager.rollout_state(), planned.rollout_state());
    assert_eq!((a.step, a.philox_counter), (b.step, b.philox_counter));
    assert_eq!(
        a.action_history.to_device(Device::Cpu).unwrap().to_vec::<u32>().unwrap(),
        b.action_history.to_device(Device::Cpu).unwrap().to_vec::<u32>().unwrap()
    );
    let (fa, fb) = (a.last_future.as_ref().unwrap(), b.last_future.as_ref().unwrap());
    for (lhs, rhs) in [
        (&a.context, &b.context),
        (a.memory.as_ref().unwrap(), b.memory.as_ref().unwrap()),
        (eager.latest_prev_n3().unwrap(), planned.latest_prev_n3().unwrap()),
        (&fa.f3, &fb.f3),
        (&fa.f4, &fb.f4),
        (&fa.f5, &fb.f5),
    ] {
        assert_eq!(lhs.dims(), rhs.dims());
        assert!(to_f32_vec(lhs) == to_f32_vec(rhs), "state mismatch at shape {:?}", lhs.dims());
    }
    let mut replays = (0, 0);
    let (base, cand) = paired_medians(PAIRS, |use_plans| {
        let eng = if use_plans { &mut planned } else { &mut eager };
        eng.reset(&frames[0].0, 19).unwrap();
        for i in 0..WARMUP {
            step(eng, i);
        }
        let before = (eng.plan_replays(), eng.dynamics_plan_replays());
        let ms = measure_ms(dev, 0, STEPS, |i| {
            step(eng, WARMUP + i);
        });
        if use_plans {
            replays.0 += eng.plan_replays() - before.0;
            replays.1 += eng.dynamics_plan_replays() - before.1;
        }
        ms
    });
    println!(
        "{size:?} {dtype:?} current/future={counts:?} eager={base:.3} planned={cand:.3} ms/frame ({:.2}x) replays={replays:?} refusal={:?}",
        base / cand,
        planned.plan_refusal(),
    );
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let (dev, dtypes) = init_bench_device(&args, Some("Temporal RGB + d4"), false);
    if dev.is_cpu() {
        println!("GPU required for plan replay, skipping.");
        return;
    }
    println!("{PAIRS} pairs, {WARMUP} warmup + {STEPS} timed frames per sequence");
    for (_, dtype) in dtypes {
        for size in [[256, 256], [512, 288]] {
            bench(size, dev, dtype);
        }
    }
}
