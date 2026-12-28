//! Matched GPU sampler latency and numerical parity. Run with `cargo bench -p folo-world --bench sampling`.

mod common;
#[path = "../tests/common/full_forward.rs"]
mod full_forward;

use common::{
    GpuBenchEnv, alternating_rounds, dit_cfg, median_f64, nano_pixel_cfg, perturb_named, prep_eval,
    to_cpu_f32, trace_ops,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_gpu::ForwardPlans;
use folo_world::{
    DiTScale, DiTWorldModel, FlowWorldModel, OdeSolver, SampleConfig, WorldError, WorldModel,
    sample_next_frame_from_noise,
};
use full_forward::FullForward;

const ROUNDS: usize = 7;
const ITERS: usize = 16;

fn measure<W: WorldModel>(name: &str, model: W, dtype: DType, dev: Device) {
    // Make the predicted delta and its dependence on conditioning nontrivial.
    let mut rng = Rng::seed(19);
    perturb_named(&model, &["out_conv.", "film.proj.", "final_proj.", "adaln.proj."], 0.01, &mut rng);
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
        let [full_ops, fast_ops] = [0, 1].map(|i| trace_ops(dev, || run(i)).1);
        assert!(fast_ops < full_ops);
        for _ in 0..4 {
            run(0);
            run(1);
        }
        let values = |i| run(i).iter().flat_map(to_cpu_f32).collect::<Vec<_>>();
        let (baseline, factored) = (values(0), values(1));
        assert_eq!(baseline.len(), factored.len());
        let max_abs = baseline.iter().zip(factored).fold(0.0f32, |m, (&x, y)| {
            assert!(x.is_finite() && y.is_finite());
            m.max((x - y).abs())
        });
        assert_eq!(max_abs, 0.0);
        let before = plans.each_ref().map(ForwardPlans::replays);
        let ms = alternating_rounds(dev, ROUNDS, ITERS, 1000.0, |i, _| {
            run(i);
        });
        for i in 0..2 {
            assert_eq!(plans[i].replays() - before[i], (ROUNDS * ITERS) as u64, "{:?}", plans[i].refusal());
        }
        let [full, fast] = ms.map(|mut a| median_f64(&mut a));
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
            measure(
                "DiT-N",
                DiTWorldModel::new(dit_cfg(DiTScale::Nano, [64, 64], 4, None, heads), &mut Rng::seed(42))
                    .unwrap(),
                dtype,
                env.dev,
            );
        }
    }
}
