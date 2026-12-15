//! Matched GPU sampler latency and numerical parity. Run with `cargo bench -p folo-world --bench sampling`.

mod common;
#[path = "../tests/common/full_forward.rs"]
mod full_forward;

use std::time::Instant;

use common::{GpuBenchEnv, nano_pixel_cfg, prep_eval, sync};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_gpu::ForwardPlans;
use folo_world::{
    DiTScale, DiTWorldConfig, DiTWorldModel, FlowWorldModel, OdeSolver, SampleConfig, WorldActionConfig,
    WorldError, WorldModel, sample_next_frame_from_noise,
};
use full_forward::FullForward;

const ROUNDS: usize = 7;
const ITERS: usize = 16;

fn measure<W: WorldModel>(name: &str, model: W, dtype: DType, dev: Device) {
    // Make the predicted delta and its dependence on conditioning nontrivial.
    let mut rng = Rng::seed(19);
    for (key, p) in model.named_parameters() {
        if ["out_conv.", "film.proj.", "final_proj.", "adaln.proj."].iter().any(|s| key.contains(s)) {
            p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.01, &mut rng)).unwrap();
        }
    }
    let reference = FullForward(prep_eval(model, dtype, dev));
    let model = &reference.0;
    let params = model.named_tensors();
    let list = |visit: &mut dyn FnMut(&Tensor)| {
        for nt in &params {
            visit(&nt.tensor);
        }
    };
    let context = Tensor::randn_on([1, 12, 64, 64], 0.0, 0.3, dtype, dev, &mut rng).unwrap();
    let noise = Tensor::randn_on([1, 3, 64, 64], 0.0, 1.0, dtype, dev, &mut rng).unwrap();
    let action = Tensor::from_slice(&[1u32, 5, 0, 3], [1, 4]).unwrap().to_device(dev).unwrap();
    let heads = model.config().predict_reward_done;
    for cfg in [
        SampleConfig::new(OdeSolver::Euler, 4),
        SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.8).with_context_noise_level(0.12),
    ] {
        if !heads && cfg.uses_cfg() {
            continue;
        }
        // Each variant has its own plan and fixed config. Include all device work from
        // context, history and z0 to the frame and both heads. Exclude downloads and warmup.
        let plans = [ForwardPlans::new(), ForwardPlans::new()];
        let run = |i: usize| {
            let m: &dyn WorldModel = if i == 0 { &reference } else { model };
            plans[i]
                .run_many::<WorldError>(&[], &[&context, &action, &noise], &list, |xs| {
                    let out = sample_next_frame_from_noise(m, xs[0], xs[1], xs[2], &cfg)?;
                    let mut outputs = vec![out.raw_frame, out.frame];
                    if heads {
                        outputs.extend([out.reward.unwrap(), out.done_logits.unwrap()]);
                    }
                    Ok(outputs)
                })
                .unwrap()
        };
        // Trace eager GPU operations separately. Tracing disables plan capture and replay.
        let gpu = folo_gpu::context_for(dev).unwrap();
        let [full_ops, fast_ops] = [0, 1].map(|i| {
            gpu.trace_begin();
            run(i);
            gpu.trace_end().len()
        });
        assert!(fast_ops < full_ops);
        for _ in 0..4 {
            run(0);
            run(1);
        }
        let values = |i| {
            run(i)
                .iter()
                .flat_map(|t| {
                    t.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
                })
                .collect::<Vec<_>>()
        };
        let (baseline, factored) = (values(0), values(1));
        assert_eq!(baseline.len(), factored.len());
        let mut max_abs = 0.0f32;
        for (x, y) in baseline.iter().zip(factored) {
            assert!(x.is_finite() && y.is_finite());
            max_abs = max_abs.max((x - y).abs());
        }
        assert_eq!(max_abs, 0.0);
        let mut ms = [Vec::with_capacity(ROUNDS), Vec::with_capacity(ROUNDS)];
        let before = plans.each_ref().map(ForwardPlans::replays);
        sync(dev);
        for r in 0..ROUNDS {
            for i in [r % 2, 1 - r % 2] {
                let start = Instant::now();
                for _ in 0..ITERS {
                    run(i);
                }
                sync(dev);
                ms[i].push(start.elapsed().as_secs_f64() * 1000.0 / ITERS as f64);
            }
        }
        for i in 0..2 {
            assert_eq!(plans[i].replays() - before[i], (ROUNDS * ITERS) as u64, "{:?}", plans[i].refusal());
            ms[i].sort_by(f64::total_cmp);
        }
        let [full, fast] = ms.map(|a| a[ROUNDS / 2]);
        println!(
            "{name} {dtype:?} heads={heads} {:?} x{} CFG={} | full {full:.3} ms | factored {fast:.3} ms | {:.3}x | traced ops {full_ops} -> {fast_ops} | max_abs={max_abs:e}",
            cfg.solver,
            cfg.num_steps,
            cfg.cfg_scale,
            full / fast
        );
    }
}

fn main() {
    let Some(env) = GpuBenchEnv::init() else { return };
    let _guard = no_grad();
    env.print_adapter();
    println!("B=1 L=4 64x64, median of {ROUNDS} alternating rounds of {ITERS} replays per graph");
    for (_, dtype) in env.dtypes() {
        for heads in [false, true] {
            let unet = FlowWorldModel::new(nano_pixel_cfg(9, heads, 0), &mut Rng::seed(42)).unwrap();
            measure("UNet-N", unet, dtype, env.dev);
            let cfg = DiTWorldConfig::from_scale(
                DiTScale::Nano,
                [64, 64],
                4,
                WorldActionConfig::Discrete { num_actions: 9 },
            )
            .with_patch_size(4)
            .with_reward_done(heads);
            measure("DiT-N", DiTWorldModel::new(cfg, &mut Rng::seed(42)).unwrap(), dtype, env.dev);
        }
    }
}
