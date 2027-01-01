//! Prints the GPUs of this machine and compares one 3x3 convolution with and without split-K.
use folo_gpu::kernels::conv::{Conv2dDesc, ConvPlan, conv2d_with_plan};
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::{DType, GpuContext, GpuOptions, GpuTensor, UnaryOp};
use std::time::Instant;

fn noise(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max)
}

fn main() {
    for a in GpuContext::enumerate(&GpuOptions::default()) {
        println!(
            "card: {} | {} | {} | software: {} | tensor cores: {} | f16: {}",
            a.name,
            a.backend,
            a.device_type,
            a.is_software(),
            a.tensor_cores,
            a.shader_f16
        );
        println!("adapter: {a:?}");
    }
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return println!("no usable GPU: {e}"),
    };
    println!("used: {}\n{:?}\n{:?}", ctx.summary(), ctx.summary(), ctx.caps());
    let (c, s) = (64usize, 20usize);
    let (x, w, b) = (noise(c * s * s, 1, 1.0), noise(c * c * 9, 2, 0.1), noise(c, 3, 0.5));
    // Plain loops on the CPU as the reference.
    let mut want = vec![0f32; c * s * s];
    for o in 0..c {
        for r in 0..s {
            for q in 0..s {
                let mut v = 0f64;
                for i in 0..c {
                    for (kr, kq) in (0..3).flat_map(|a| (0..3).map(move |b| (a, b))) {
                        let (rr, qq) = ((r + kr).wrapping_sub(1), (q + kq).wrapping_sub(1));
                        if rr < s && qq < s {
                            v += f64::from(x[(i * s + rr) * s + qq] * w[((o * c + i) * 3 + kr) * 3 + kq]);
                        }
                    }
                }
                let v = v + f64::from(b[o]);
                want[(o * s + r) * s + q] = (v / (1.0 + (-v).exp())) as f32;
            }
        }
    }
    for dtype in [DType::F32, DType::F16] {
        if dtype == DType::F16 && !ctx.caps().shader_f16 {
            println!("no f16 on this card");
            continue;
        }
        let up = |v: &[f32], shape: &[usize]| {
            if dtype == DType::F16 {
                let h: Vec<half::f16> = v.iter().map(|&v| half::f16::from_f32(v)).collect();
                GpuTensor::from_f16(&ctx, &h, shape).unwrap()
            } else {
                GpuTensor::from_slice(&ctx, v, shape).unwrap()
            }
        };
        let (gx, gw, gb) = (up(&x, &[1, c, s, s]), up(&w, &[c, c, 3, 3]), up(&b, &[c]));
        let win = Window2d { kernel: (3, 3), stride: (1, 1), padding: (1, 1), dilation: (1, 1) };
        let d = Conv2dDesc { n: 1, c_in: c, h: s, w: s, c_out: c, groups: 1, win, act: UnaryOp::Silu, dtype };
        let plans = [("split", ConvPlan::default()), ("unsplit", ConvPlan { tiles: None, splits: Some(1) })];
        let run = |plan| {
            let y = GpuTensor::empty(&ctx, &[1, c, s, s], dtype).unwrap();
            let got = conv2d_with_plan(&ctx, &d, gx.raw(), gw.raw(), Some(gb.raw()), y.raw(), plan).unwrap();
            (got, y)
        };
        let read = |y: &GpuTensor| -> Vec<f32> {
            if dtype == DType::F16 {
                y.to_f16_vec().unwrap().iter().map(|v| v.to_f32()).collect()
            } else {
                y.to_vec().unwrap()
            }
        };
        let out: Vec<Vec<f32>> = plans
            .iter()
            .map(|&(name, plan)| {
                ctx.trace_begin();
                let (got, y) = run(plan);
                let ops = ctx.trace_end();
                let v = read(&y);
                println!(
                    "{dtype:?} {name}: plan {got:?}, steps {:?}",
                    ops.iter().map(|o| (o.name, o.groups)).collect::<Vec<_>>()
                );
                println!("{dtype:?} {name}: largest difference to the CPU {:.3e}", worst(&v, &want));
                v
            })
            .collect();
        let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let moved = out[0].iter().zip(&out[1]).filter(|(a, b)| a != b).count();
        println!(
            "{dtype:?} split against unsplit: largest difference {:.3e} of {size:.2}, {moved} of {} values differ",
            worst(&out[0], &out[1]),
            want.len()
        );
        // A hint only: blocks of both plans in turns.
        let mut ms = [Vec::new(), Vec::new()];
        for round in 0..12 {
            for k in 0..2 {
                let i = (k + round) % 2;
                let t = Instant::now();
                let mut last = None;
                for _ in 0..200 {
                    last = Some(run(plans[i].1).1);
                }
                read(&last.unwrap());
                if round > 1 {
                    ms[i].push(t.elapsed().as_secs_f64() * 1e3 / 200.0);
                }
            }
        }
        for (v, (name, _)) in ms.iter_mut().zip(plans) {
            v.sort_by(f64::total_cmp);
            println!(
                "{dtype:?} {name}: median {:.4} ms per call, {:.4} to {:.4} (hint only)",
                v[v.len() / 2],
                v[0],
                v[v.len() - 1]
            );
        }
    }
}
