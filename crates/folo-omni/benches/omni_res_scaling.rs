//! Resolution-scaling microbenchmark comparing pixel-space `FoloOmniModel` vs VAE latent-space
//! `LatentOmniModel` (`d4` and `d8`) across practical video resolutions (`64x64`, `256x256`,
//! `512x256`, `512x288`, `640x384`) for:
//! 1. Streaming temporal predictive detection (`TemporalDetectEngine::detect_next`, split plans)
//! 2. Autoregressive rollout (`OmniRolloutEngine::step`, 1-step Euler)
//!
//! Run on GPU in release mode:
//!   `cargo bench -p folo-omni --bench omni_res_scaling`
//! Quick smoke check (CPU or GPU):
//!   `cargo bench -p folo-omni --bench omni_res_scaling -- --smoke`
//!   `cargo bench -p folo-omni --bench omni_res_scaling -- --cpu --smoke`

mod common;

use common::{default_nms, init_bench_device, measure_ms, measure_replays, place_eval};
use folo_core::rng::Rng;
use folo_core::{DType, Device};
use folo_data::Image;
use folo_data::world::Action;
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, LatentOmniModel, OmniModel, OmniModelConfig, OmniRolloutEngine, OmniScale,
    TemporalDetectEngine,
};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldVae, WorldVaeConfig};

const RESOLUTIONS: [[usize; 2]; 5] = [[64, 64], [256, 256], [512, 256], [512, 288], [640, 384]];
const NUM_CLASSES: usize = 4;
const CONTEXT_LEN: usize = 4;
const NUM_ACTIONS: usize = 9;
const LATENT_CHANNELS: usize = 4;

#[derive(Clone, Copy)]
enum Mode {
    Pixel,
    LatentD4,
    LatentD8,
}

impl Mode {
    const ALL: [Self; 3] = [Self::Pixel, Self::LatentD4, Self::LatentD8];
    const fn label(self) -> &'static str {
        match self {
            Self::Pixel => "pixel",
            Self::LatentD4 => "latent-d4",
            Self::LatentD8 => "latent-d8",
        }
    }
    const fn downsample(self) -> usize {
        match self {
            Self::Pixel => 1,
            Self::LatentD4 => 4,
            Self::LatentD8 => 8,
        }
    }
    fn op_size(self, [w, h]: [usize; 2]) -> Option<[usize; 2]> {
        let ds = self.downsample();
        (w.is_multiple_of(ds) && h.is_multiple_of(ds))
            .then_some([w / ds, h / ds])
            .filter(|&[lw, lh]| lw >= 32 && lh >= 32 && lw.is_multiple_of(32) && lh.is_multiple_of(32))
    }
}

fn make_frames([w, h]: [usize; 2], count: usize) -> Vec<Image> {
    (0..count)
        .map(|i| {
            let mut img = Image::new(w as u32, h as u32, [24, 36, 52]);
            let (px, py) = (
                ((i * 11) % w.saturating_sub(8).max(1)) as i64,
                ((i * 7) % h.saturating_sub(8).max(1)) as i64,
            );
            img.fill_rect(px, py, px + 8, py + 8, [220, 180, 60]);
            img
        })
        .collect()
}

fn reset_case_vram(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        let _ = ctx.release_memory();
        ctx.reset_peak_memory();
    }
}

fn mem_report(dev: Device, param_bytes: u64) -> String {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        let pm = ctx.take_peak_memory();
        format!("{:6.1}/{:6.1} MiB", pm.live_bytes as f64 / 1048576.0, pm.peak_live_bytes as f64 / 1048576.0)
    } else {
        format!("{:6.2} MiB (wt)", param_bytes as f64 / 1048576.0)
    }
}

fn param_bytes<M: Module>(m: &M, dtype: DType) -> u64 {
    (m.num_parameters() as u64) * if dtype == DType::F16 { 2 } else { 4 }
}

fn base_omni_cfg(scale: OmniScale, size: [usize; 2]) -> OmniModelConfig {
    OmniModelConfig::new(
        scale,
        size,
        NUM_CLASSES,
        CONTEXT_LEN,
        WorldActionConfig::Discrete { num_actions: NUM_ACTIONS },
    )
    .with_reward_done(true)
}

fn make_pixel_model(scale: OmniScale, size: [usize; 2], dtype: DType, dev: Device) -> FoloOmniModel {
    place_eval(FoloOmniModel::new(base_omni_cfg(scale, size), &mut Rng::seed(42)).expect("omni"), dtype, dev)
}

fn make_latent_model(
    scale: OmniScale,
    size: [usize; 2],
    ds: usize,
    dtype: DType,
    dev: Device,
) -> LatentOmniModel {
    let omni = place_eval(
        FoloOmniModel::new(base_omni_cfg(scale, size).with_latent(LATENT_CHANNELS, ds), &mut Rng::seed(42))
            .expect("latent omni"),
        dtype,
        dev,
    );
    let (base_ch, groups) = if scale == OmniScale::TinyTest { (16, 4) } else { (32, 8) };
    let vae = place_eval(
        WorldVae::new(
            WorldVaeConfig::new(LATENT_CHANNELS, ds).with_base_channels(base_ch).with_groups(groups),
            &mut Rng::seed(77),
        )
        .expect("WorldVae::new"),
        dtype,
        dev,
    );
    LatentOmniModel::new(omni, vae).expect("LatentOmniModel::new")
}

struct RowStats {
    det_ms: f64,
    det_rep: u64,
    dyn_rep: u64,
    det_refusal: Option<String>,
    roll_ms: f64,
    roll_rep: u64,
    roll_refusal: Option<String>,
    mem: String,
}

fn bench_pair<M: OmniModel>(
    make_model: impl Fn() -> M,
    frames: &[Image],
    dtype: DType,
    dev: Device,
    warmup: usize,
    iters: usize,
) -> RowStats {
    let (nms, sample) = (default_nms(), SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true));
    let (det_ms, det_rep, dyn_rep, det_refusal, det_mem) = {
        reset_case_vram(dev);
        let model = make_model();
        let wt_bytes = param_bytes(&model, dtype);
        let mut eng =
            TemporalDetectEngine::new(model, nms, DEFAULT_IOU_FUSION_ALPHA).expect("TemporalDetectEngine");
        let _ = eng.reset(&frames[0], 42).expect("reset");
        let step = |e: &mut TemporalDetectEngine<M>, i: usize| {
            let act = Action::Discrete((i % NUM_ACTIONS) as u32);
            let _ = e.detect_next(&frames[(i + 1) % frames.len()], Some(&act)).expect("detect_next");
        };
        for i in 0..warmup {
            step(&mut eng, i);
        }
        let (r0, d0) = (eng.plan_replays(), eng.dynamics_plan_replays());
        let ms = measure_ms(dev, 0, iters, |i| step(&mut eng, warmup + i));
        (
            ms,
            eng.plan_replays() - r0,
            eng.dynamics_plan_replays() - d0,
            eng.plan_refusal(),
            mem_report(dev, wt_bytes),
        )
    };
    let (roll_ms, roll_rep, roll_refusal, roll_mem) = {
        reset_case_vram(dev);
        let model = make_model();
        let wt_bytes = param_bytes(&model, dtype);
        let mut eng = OmniRolloutEngine::new(model, sample, 42).expect("OmniRolloutEngine");
        eng.reset_frames(&frames[..2], Some(42)).expect("reset_frames");
        let (ms, rep) =
            measure_replays(dev, warmup, iters, &mut eng, OmniRolloutEngine::plan_replays, |e, i| {
                let _ = e.step(&Action::Discrete((i % NUM_ACTIONS) as u32)).expect("step");
            });
        (ms, rep, eng.plan_refusal(), mem_report(dev, wt_bytes))
    };
    RowStats {
        det_ms,
        det_rep,
        dyn_rep,
        det_refusal,
        roll_ms,
        roll_rep,
        roll_refusal,
        mem: format!("det {det_mem} | roll {roll_mem}"),
    }
}

fn parse_scale(args: &[String], smoke: bool, is_cpu: bool) -> OmniScale {
    args.windows(2)
        .find(|w| w[0] == "--scale")
        .map_or(if smoke && is_cpu { OmniScale::TinyTest } else { OmniScale::Nano }, |w| {
            OmniScale::parse(&w[1]).expect("valid --scale (tiny|nano|small|medium)")
        })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let smoke = args.iter().any(|a| a == "--smoke");
    let (dev, dtypes) = init_bench_device(&args, None, smoke);
    let scale = parse_scale(&args, smoke, dev.is_cpu());
    let (warmup, iters) = if smoke {
        (2, 2)
    } else if dev.is_cpu() {
        (1, 3)
    } else {
        (3, 10)
    };
    let resolutions: &[[usize; 2]] =
        if smoke && dev.is_cpu() { &[[64, 64], [256, 256]] } else { &RESOLUTIONS };

    println!(
        "=== FOLO-Omni Resolution Scaling Benchmark (scale={}, warmup={warmup}, iters={iters}, device={dev:?}) ===",
        scale.as_str()
    );
    for &(dt_label, dtype) in &dtypes {
        println!("\n--- {dt_label} ---");
        println!(
            "{:<9} | {:<9} | {:<7} | {:>10} | {:>7} | {:>9} | {:>10} | {:>7} | {:>6} | {:<18} | notes",
            "res",
            "mode",
            "op_hw",
            "detect_ms",
            "det_fps",
            "det/dyn",
            "rollout_ms",
            "rol_fps",
            "r_rep",
            "memory"
        );
        println!("{:-<126}", "");

        for &res in resolutions {
            let frames = make_frames(res, warmup + iters + 2);
            let res_s = format!("{}x{}", res[0], res[1]);
            for mode in Mode::ALL {
                let Some([lw, lh]) = mode.op_size(res) else {
                    println!(
                        "{res_s:<9} | {:<9} | n/a     |          - |       - |         - |          - |       - |      - | -                  | latent W/H must be >=32 & %32",
                        mode.label()
                    );
                    continue;
                };
                let s = match mode {
                    Mode::Pixel => bench_pair(
                        || make_pixel_model(scale, res, dtype, dev),
                        &frames,
                        dtype,
                        dev,
                        warmup,
                        iters,
                    ),
                    Mode::LatentD4 | Mode::LatentD8 => bench_pair(
                        || make_latent_model(scale, res, mode.downsample(), dtype, dev),
                        &frames,
                        dtype,
                        dev,
                        warmup,
                        iters,
                    ),
                };
                let notes: Vec<String> = [("det_ref", &s.det_refusal), ("roll_ref", &s.roll_refusal)]
                    .into_iter()
                    .filter_map(|(k, v)| v.as_ref().map(|r| format!("{k}={r}")))
                    .collect();
                println!(
                    "{res_s:<9} | {:<9} | {:<7} | {:>10.2} | {:>7.1} | {:>4}/{:<4} | {:>10.2} | {:>7.1} | {:>6} | {:<18} | {}",
                    mode.label(),
                    format!("{lw}x{lh}"),
                    s.det_ms,
                    1000.0 / s.det_ms.max(1e-9),
                    s.det_rep,
                    s.dyn_rep,
                    s.roll_ms,
                    1000.0 / s.roll_ms.max(1e-9),
                    s.roll_rep,
                    s.mem,
                    if notes.is_empty() { "ok".to_string() } else { notes.join("; ") }
                );
            }
        }
    }
}
