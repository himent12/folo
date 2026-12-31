//! Compare generic and vectorized split-K dW on the four wide FOLO2-X projections.
//! Run with `FOLO_GPU_BACKEND=vulkan cargo bench -p folo-gpu --bench wide_wgrad`.

use std::time::Instant;

use folo_gpu::kernels::conv::{Conv2dDesc, conv2d_backward_weight_as};
use folo_gpu::kernels::coop::CoopConfig;
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::{DType, GpuContext, GpuOptions, GpuTensor, UnaryOp};
use folo_test_support::FixtureRng;

fn main() {
    let options = GpuOptions { tensor_cores: Some(true), profile: false, ..GpuOptions::from_env() };
    let ctx = match GpuContext::with_options(&options) {
        Ok(ctx) => ctx,
        Err(e) => {
            eprintln!("Skipping wide_wgrad, no GPU context ({e})");
            return;
        }
    };
    println!("{}", ctx.summary());
    if !ctx.tensor_cores() || ctx.caps().max_workgroup_storage < CoopConfig::C64X128.workgroup_bytes() {
        eprintln!("Skipping wide_wgrad, C64X128 cooperative matrix support required");
        return;
    }
    for (side, ci, co, splits) in
        [(20, 960, 960, 5), (20, 1600, 960, 3), (20, 1920, 960, 3), (40, 1280, 640, 6)]
    {
        let d = Conv2dDesc {
            n: 32,
            c_in: ci,
            h: side,
            w: side,
            c_out: co,
            groups: 1,
            win: Window2d::square(1, 1, 0),
            act: UnaryOp::Identity,
            dtype: DType::F16,
        };
        // A 1×1 window has a single tap at (0, 0). Dilation cannot move it, but
        // non-unit dilation selects the generic loader without a production switch.
        let mut reference = d.clone();
        reference.win.dilation = (2, 2);
        let mut rng = FixtureRng::new(3081);
        let mut input = |channels| {
            let len = d.n * channels * side * side;
            let values: Vec<_> = (0..len).map(|_| half::f16::from_f32(rng.range(-0.5, 0.5))).collect();
            GpuTensor::from_f16(&ctx, &values, &[len]).unwrap()
        };
        let (x, dy) = (input(ci), input(co));
        let dw = [(); 2].map(|_| GpuTensor::empty(&ctx, &[co, ci], DType::F32).unwrap());
        let run = |arm: usize| {
            let desc = if arm == 0 { &reference } else { &d };
            conv2d_backward_weight_as(&ctx, desc, x.raw(), dy.raw(), dw[arm].raw(), DType::F32).unwrap();
        };
        // Validate dispatches and values before timing. A fallback is not a valid comparison.
        for (arm, vector) in ["VEC_B=0", "VEC_B=1"].into_iter().enumerate() {
            ctx.trace_begin();
            run(arm);
            let ops = ctx.trace_end();
            assert_eq!(ops.len(), 2);
            assert_eq!((ops[0].name, ops[1].name), ("coop_gemm", "conv2d_wgrad_reduce"));
            assert_eq!(ops[0].groups[2], splits);
            for key in ["CONV_MODE=3", "OUT_F16=0", vector] {
                assert!(ops[0].spec.contains(key), "missing {key} in {}", ops[0].spec);
            }
        }
        let a = dw[0].to_vec().unwrap();
        let b = dw[1].to_vec().unwrap();
        assert!(a.iter().any(|&v| v != 0.0));
        for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
            assert!(x.is_finite() && x.to_bits() == y.to_bits(), "dW[{i}] generic={x}, vector={y}");
        }
        println!("B32 {side}x{side} {ci}->{co} splits={splits} bitwise equal, {} weights", a.len());
        const REPS: usize = 12;
        let mut samples = [Vec::new(), Vec::new()];
        for round in 0..12 {
            for j in 0..2 {
                let arm = (round + j) % 2;
                let start = Instant::now();
                for _ in 0..REPS {
                    run(arm);
                }
                ctx.sync().unwrap();
                let us = start.elapsed().as_secs_f64() * 1e6 / REPS as f64;
                if round >= 2 {
                    samples[arm].push(us);
                }
            }
        }
        assert!(ctx.tensor_cores(), "{}", ctx.tensor_cores_status());
        let [a, b] = samples.map(|mut v| {
            v.sort_by(f64::total_cmp);
            (v[4] + v[5]) * 0.5
        });
        println!(
            "B32 {side}x{side} {ci}->{co} median us/dW generic={a:.2} vector={b:.2} speedup={:.3}x",
            a / b
        );
    }
}
