//! Compare paired forecast readout alone, separate from trajectory generation.
//! Run with `cargo bench -p folo-world --bench endpoint`.

#[cfg(not(target_arch = "wasm32"))]
mod common;

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    native::run();
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::common::{GpuBenchEnv, sync};
    use folo_core::{DType, Device, Tensor, no_grad, rng::Rng};
    use folo_gpu::ForwardPlans;
    use folo_world::{WorldError, sampler::trajectory_midpoint};
    use std::time::Instant;

    const ROUNDS: usize = 12;
    const REPLAYS: usize = 64;

    fn composite(a: &Tensor, b: &Tensor) -> folo_core::Result<Tensor> {
        if a.dtype() == DType::F16 {
            a.to_dtype(DType::F32)?.add(&b.to_dtype(DType::F32)?)?.mul_scalar(0.5)?.to_dtype(DType::F16)
        } else {
            let large = a.abs()?.maximum(&b.abs()?)?.gt_scalar(f32::MAX / 2.)?;
            let scaled = |x: &Tensor| large.where_cond(&x.mul_scalar(0.5)?, x);
            let sum = scaled(a)?.add(&scaled(b)?)?;
            large.where_cond(&sum, &sum.mul_scalar(0.5)?)
        }
    }

    fn measure(name: &str, counts: &[usize], dt: DType, dev: Device) {
        let mut rng = Rng::seed(1188);
        let inputs: Vec<_> = counts
            .iter()
            .flat_map(|&n| [n, n])
            .map(|n| Tensor::randn_on([n], 0.0, 0.5, dt, dev, &mut rng).unwrap())
            .collect();
        let tensors: Vec<_> = inputs.iter().collect();
        let plans = [ForwardPlans::new(), ForwardPlans::new()];
        let execute = |i: usize| {
            plans[i]
                .run_many::<WorldError>(&[], &tensors, &|_| {}, |xs| {
                    xs.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|ab| {
                            if i == 0 {
                                Ok(composite(ab[0], ab[1])?)
                            } else {
                                trajectory_midpoint(ab[0], ab[1])
                            }
                        })
                        .collect()
                })
                .unwrap()
        };
        let ctx = folo_gpu::context_for(dev).unwrap();
        let ops = [0, 1].map(|i| {
            ctx.trace_begin();
            execute(i);
            ctx.trace_end().len()
        });
        assert_eq!(ops[1], counts.len());
        assert!(ops[0] > ops[1]);
        for _ in 0..4 {
            execute(0);
            execute(1);
        }
        let bits = |i| {
            execute(i)
                .into_iter()
                .flat_map(|y| {
                    y.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
                })
                .map(|v| {
                    assert!(v.is_finite());
                    v.to_bits()
                })
                .collect::<Vec<_>>()
        };
        let reference = bits(0);
        assert_eq!(reference.len(), counts.iter().sum::<usize>());
        assert!(reference == bits(1), "forecast output mismatch for {name} {dt:?}");
        let before = plans.each_ref().map(ForwardPlans::replays);
        let mut us = [Vec::with_capacity(ROUNDS), Vec::with_capacity(ROUNDS)];
        sync(dev);
        for r in 0..ROUNDS {
            for i in [r % 2, 1 - r % 2] {
                let start = Instant::now();
                for _ in 0..REPLAYS {
                    execute(i);
                }
                sync(dev);
                us[i].push(start.elapsed().as_secs_f64() * 1e6 / REPLAYS as f64);
            }
        }
        for (i, plan) in plans.iter().enumerate() {
            assert_eq!(plan.replays() - before[i], (ROUNDS * REPLAYS) as u64, "{:?}", plan.refusal());
        }
        let wins = us[0].iter().zip(&us[1]).filter(|(a, b)| a > b).count();
        let [old, new] = us.map(|mut t| {
            t.sort_by(f64::total_cmp);
            (t[ROUNDS / 2 - 1] + t[ROUNDS / 2]) * 0.5
        });
        println!(
            "{name} {dt:?} ops={ops:?} {old:.3} -> {new:.3} us, {:.3}x, wins={wins}/{ROUNDS}",
            old / new
        );
    }

    pub(super) fn run() {
        let Some(env) = GpuBenchEnv::init() else { return };
        let _guard = no_grad();
        env.print_adapter();
        println!("Median of {ROUNDS} alternating rounds of {REPLAYS} replays, identical output bits");
        for (_, dt) in env.dtypes() {
            measure("RGB-64", &[3 * 64 * 64], dt, env.dev);
            measure("RGB-320", &[3 * 320 * 96], dt, env.dev);
            measure("RGB-640", &[3 * 640 * 192], dt, env.dev);
            measure("RGB-64+memory+heads", &[3 * 64 * 64, 64 * 8 * 8, 1, 2], dt, env.dev);
            measure(
                "RGB-320+pyramid",
                &[3 * 320 * 96, 64 * 40 * 12, 128 * 20 * 6, 256 * 10 * 3],
                dt,
                env.dev,
            );
        }
    }
}
