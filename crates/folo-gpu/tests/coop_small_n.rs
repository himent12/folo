//! Parity and dispatch tests for `coop` small-`N` batched tile selection, split-K thresholds, and zero-permute
//! `dx` weight loading on a private Tensor Core `GpuContext`.

use std::sync::{Mutex, MutexGuard, OnceLock};

use folo_core::rng::Rng;
use folo_gpu::kernels::conv::{self, Conv2dDesc};
use folo_gpu::kernels::coop::{self, CoopConfig};
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::{DType, GpuContext, GpuOptions, GpuTensor, TracedOp, UnaryOp};

/// Returns a private Tensor Core `GpuContext` (never tracing or mutating `GpuContext::shared()`),
/// explicitly opting into `tensor_cores: true` so CI runs live coop tests even without `FOLO_GPU_TENSOR_CORES=1`.
fn private_coop_ctx() -> Option<(GpuContext, MutexGuard<'static, ()>)> {
    static CTX: OnceLock<Option<GpuContext>> = OnceLock::new();
    static LOCK: Mutex<()> = Mutex::new(());
    let ctx = CTX
        .get_or_init(|| {
            let base = match GpuContext::shared() {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("skipping tensor-core conv test (no adapter): {e}");
                    return None;
                }
            };
            if base.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
                eprintln!("skipping tensor-core conv test on software adapter {}", base.summary().name);
                return None;
            }
            if !GpuOptions::from_env().enable_f16 {
                eprintln!("skipping tensor-core conv test (FOLO_GPU_NO_F16 set)");
                return None;
            }
            if let Some(reason) = coop::adapter_unavailable_reason(base.adapter()) {
                eprintln!("skipping tensor-core conv test ({reason})");
                return None;
            }
            let opts = GpuOptions { tensor_cores: true, ..GpuOptions::from_env() };
            let ctx = GpuContext::with_options(&opts).expect("private coop context on qualifying adapter");
            assert!(
                ctx.caps().coop_f16 && ctx.tensor_cores(),
                "{}: {}",
                base.summary().name,
                ctx.tensor_cores_status()
            );
            eprintln!("running tensor-core conv test on {} (private coop context)", ctx.summary().name);
            Some(ctx)
        })
        .clone()?;
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(ctx.set_tensor_cores(true), "expected tensor cores to enable: {}", ctx.tensor_cores_status());
    Some((ctx, guard))
}

/// RAII guard ensuring `trace_end()` always runs even if a closure panics mid-trace.
struct TraceGuard<'a> {
    ctx: &'a GpuContext,
    active: bool,
}

impl<'a> TraceGuard<'a> {
    fn begin(ctx: &'a GpuContext) -> Self {
        ctx.trace_begin();
        Self { ctx, active: true }
    }

    fn end(mut self) -> Vec<TracedOp> {
        self.active = false;
        self.ctx.trace_end()
    }
}

impl Drop for TraceGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.ctx.trace_end();
        }
    }
}

fn trace_ops<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> Vec<TracedOp> {
    let trace = TraceGuard::begin(ctx);
    let _ = f();
    trace.end()
}

/// Parallel f64 CPU reference for conv2d forward, input gradient, and weight gradient.
fn cpu_conv_ref(
    d: &Conv2dDesc,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    g: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let ((oh, ow), (kh, kw), (sh, sw)) = (d.output().unwrap(), d.win.kernel, d.win.stride);
    let ((ph, pw), (dh, dw), (cin_g, cout_g)) =
        (d.win.padding, d.win.dilation, (d.c_in / d.groups, d.c_out / d.groups));
    let per_co = cin_g * kh * kw;
    let hw_out = oh * ow;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(d.c_out).max(1);
    let cos = d.c_out.div_ceil(threads);
    let mut gw = vec![0.0f64; w.len()];
    let partials: Vec<_> = std::thread::scope(|scope| {
        let hs: Vec<_> = gw
            .chunks_mut(cos * per_co)
            .enumerate()
            .map(|(t, gw_chunk)| {
                scope.spawn(move || {
                    let c0 = t * cos;
                    let c1 = (c0 + cos).min(d.c_out);
                    let mut y_part = vec![0.0f32; d.n * (c1 - c0) * hw_out];
                    let mut gx_part = vec![0.0f64; x.len()];
                    for n in 0..d.n {
                        for (off, &b_val) in b[c0..c1].iter().enumerate() {
                            let co = c0 + off;
                            let grp = co / cout_g;
                            let b_co = b_val as f64;
                            let g_off = (n * d.c_out + co) * hw_out;
                            let y_off = (n * (c1 - c0) + off) * hw_out;
                            let w_co_base = off * per_co;
                            for oy in 0..oh {
                                for ox in 0..ow {
                                    let p = oy * ow + ox;
                                    let (mut acc, gv) = (b_co, g[g_off + p] as f64);
                                    for ky in 0..kh {
                                        let iy = (oy * sh + ky * dh) as isize - ph as isize;
                                        if iy < 0 || iy >= d.h as isize {
                                            continue;
                                        }
                                        for kx in 0..kw {
                                            let ix = (ox * sw + kx * dw) as isize - pw as isize;
                                            if ix < 0 || ix >= d.w as isize {
                                                continue;
                                            }
                                            for ci in 0..cin_g {
                                                let xi = ((n * d.c_in + grp * cin_g + ci) * d.h
                                                    + iy as usize)
                                                    * d.w
                                                    + ix as usize;
                                                let wi_rel = (ci * kh + ky) * kw + kx;
                                                let wi = co * per_co + wi_rel;
                                                acc += x[xi] as f64 * w[wi] as f64;
                                                gx_part[xi] += gv * w[wi] as f64;
                                                gw_chunk[w_co_base + wi_rel] += gv * x[xi] as f64;
                                            }
                                        }
                                    }
                                    y_part[y_off + p] = acc as f32;
                                }
                            }
                        }
                    }
                    (c0, c1, y_part, gx_part)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut y = vec![0.0f32; d.n * d.c_out * hw_out];
    let mut gx = vec![0.0f64; x.len()];
    for (c0, c1, y_part, gx_part) in &partials {
        let span = c1 - c0;
        for n in 0..d.n {
            let src = n * span * hw_out;
            let dst = (n * d.c_out + c0) * hw_out;
            y[dst..dst + span * hw_out].copy_from_slice(&y_part[src..src + span * hw_out]);
        }
        for (acc, &v) in gx.iter_mut().zip(gx_part) {
            *acc += v;
        }
    }
    (y, gx.into_iter().map(|v| v as f32).collect(), gw.into_iter().map(|v| v as f32).collect())
}

fn f16_round_slice(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect()
}

fn upload_dt(ctx: &GpuContext, data: &[f32], dt: DType) -> GpuTensor {
    let t = GpuTensor::from_slice(ctx, data, &[data.len()]).unwrap();
    if dt == DType::F16 { t.to_dtype(DType::F16).unwrap() } else { t }
}

#[test]
fn coop_conv_small_n_and_dx_parity_vs_cpu() {
    let Some((ctx, _guard)) = private_coop_ctx() else { return };

    let s1 = Window2d::square(3, 1, 1);
    let s2 = Window2d::square(3, 2, 1);
    let p1 = Window2d::square(1, 1, 0);
    let dil = Window2d { kernel: (3, 3), stride: (1, 1), padding: (2, 2), dilation: (2, 2) };
    let dil_s2 = Window2d { kernel: (3, 3), stride: (2, 2), padding: (2, 2), dilation: (2, 2) };
    let rect = Window2d { kernel: (1, 3), stride: (1, 1), padding: (0, 1), dilation: (1, 1) };
    let pad0 = Window2d::square(3, 1, 0);

    // P3 (8x8 n=64), P4 (4x4 n=16), P5 (2x2 n=4) at B=1,8 + C16X32/C16X64/C32X32/C32X64/C64X64
    // + groups/dilation/pad0/stride2/1x1/rect/ragged/split-K/F32.
    type ConvCase = (usize, usize, usize, usize, usize, usize, Window2d, DType);
    let cases: &[ConvCase] = &[
        (1, 64, 8, 8, 64, 1, s1, DType::F16),
        (8, 64, 8, 8, 64, 1, s1, DType::F16),
        (1, 128, 4, 4, 128, 1, s1, DType::F16),
        (8, 128, 4, 4, 128, 1, s1, DType::F16),
        (1, 128, 2, 2, 128, 1, s1, DType::F16),
        (8, 128, 2, 2, 128, 1, s1, DType::F16),
        (8, 16, 4, 4, 16, 1, s1, DType::F16),
        (8, 16, 8, 8, 16, 1, s1, DType::F16),
        (8, 32, 4, 4, 32, 1, s1, DType::F16),
        (8, 64, 4, 4, 128, 1, p1, DType::F16),
        (16, 128, 2, 2, 64, 1, p1, DType::F16),
        (8, 64, 8, 8, 128, 1, s2, DType::F16),
        (8, 128, 4, 4, 128, 1, s2, DType::F16),
        (4, 64, 16, 16, 64, 1, s1, DType::F16),
        (4, 128, 8, 8, 128, 1, s1, DType::F16),
        (4, 64, 8, 8, 96, 2, s1, DType::F16),
        (4, 32, 8, 8, 48, 1, dil, DType::F16),
        (2, 19, 8, 8, 29, 1, dil_s2, DType::F16),
        (4, 35, 6, 6, 43, 1, rect, DType::F16),
        (4, 24, 6, 6, 36, 1, pad0, DType::F16),
        (1, 64, 20, 20, 128, 1, s1, DType::F16),
        (4, 32, 8, 8, 64, 1, s1, DType::F32),
        (4, 32, 8, 8, 64, 2, s2, DType::F32),
    ];

    for (i, &(n, c_in, h, w, c_out, groups, win, dt)) in cases.iter().enumerate() {
        let d = Conv2dDesc { n, c_in, h, w, c_out, groups, win, act: UnaryOp::Identity, dtype: dt };
        let (oh, ow) = d.output().unwrap();
        let mut rng = Rng::seed(2000 + i as u64);
        let mk = |len: usize, rng: &mut Rng| {
            let v: Vec<f32> = (0..len).map(|_| rng.uniform(-0.5, 0.5)).collect();
            if dt == DType::F16 { f16_round_slice(&v) } else { v }
        };
        let x = mk(n * c_in * h * w, &mut rng);
        let wt = mk(c_out * (c_in / groups) * win.kernel.0 * win.kernel.1, &mut rng);
        let bias = mk(c_out, &mut rng);
        let grad = mk(n * c_out * oh * ow, &mut rng);

        let (want_y, want_dx, want_dw) = cpu_conv_ref(&d, &x, &wt, &bias, &grad);

        let gx = upload_dt(&ctx, &x, dt);
        let gw = upload_dt(&ctx, &wt, dt);
        let gb = upload_dt(&ctx, &bias, dt);
        let gg = upload_dt(&ctx, &grad, dt);
        let gy = GpuTensor::zeros(&ctx, &[want_y.len()], dt).unwrap();
        let gdx = GpuTensor::zeros(&ctx, &[want_dx.len()], dt).unwrap();
        let gdw = GpuTensor::zeros(&ctx, &[want_dw.len()], DType::F32).unwrap();

        conv::conv2d(&ctx, &d, gx.raw(), gw.raw(), Some(gb.raw()), gy.raw()).unwrap();
        conv::conv2d_backward_input(&ctx, &d, gg.raw(), gw.raw(), gdx.raw()).unwrap();
        conv::conv2d_backward_weight_as(&ctx, &d, gx.raw(), gg.raw(), gdw.raw(), DType::F32).unwrap();

        let (atol, rtol) = if dt == DType::F16 { (2e-2, 2e-2) } else { (1e-3, 1e-4) };
        for (name, got, want) in [
            ("fwd", gy.to_vec().unwrap(), &want_y),
            ("dx", gdx.to_vec().unwrap(), &want_dx),
            ("dw", gdw.to_vec().unwrap(), &want_dw),
        ] {
            for (j, (&a, &b)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= atol + rtol * b.abs(),
                    "case {i} ({n}x{c_in}x{h}x{w}->{c_out} g={groups} {dt:?}) {name}[{j}]: got {a} want {b}"
                );
            }
        }
    }
}

#[test]
fn coop_tile_selection_zero_permute_dx_and_split_threshold() {
    // 1. Batched & unbatched small-N tile selection.
    assert_eq!(coop::pick_config_conv_batched(16, 4, 8), CoopConfig::C16X32);
    assert_eq!(coop::pick_config_conv_batched(16, 16, 16), CoopConfig::C16X32);
    assert_eq!(coop::pick_config_conv_batched(16, 64, 8), CoopConfig::C16X64);
    assert_eq!(coop::pick_config_conv_batched(32, 16, 8), CoopConfig::C32X32);
    assert_eq!(coop::pick_config_conv_batched(32, 64, 8), CoopConfig::C32X64);
    assert_eq!(coop::pick_config_conv_batched(128, 4, 16), CoopConfig::C32X32);
    assert_eq!(coop::pick_config_conv_batched(128, 16, 8), CoopConfig::C32X32);
    assert_eq!(coop::pick_config_conv_batched(128, 64, 8), CoopConfig::C32X64);
    assert_eq!(coop::pick_config_conv_batched(128, 400, 1), CoopConfig::C32X32);
    assert_eq!(coop::pick_config_conv_batched(128, 400, 16), CoopConfig::C64X64);
    assert_eq!(coop::pick_config_conv_batched(128, 6400, 16), CoopConfig::C64X128);

    let Some((ctx, _guard)) = private_coop_ctx() else { return };
    let s1 = Window2d::square(3, 1, 1);

    // 2. Zero-permute dx + compact tiles on 64x64 B=8 P4 (n=16), P5 (n=4), P3 (n=64) and split-K 20x20.
    for (n, c_in, h, w, c_out, want_bm, want_bn, want_split) in [
        (1, 256, 2, 2, 256, 32, 32, false),
        (1, 128, 4, 4, 128, 32, 32, false),
        (8, 128, 4, 4, 128, 32, 32, true),
        (8, 64, 8, 8, 64, 32, 64, true),
        (8, 16, 4, 4, 16, 16, 32, false),
        (1, 64, 20, 20, 128, 32, 32, true),
    ] {
        let d = Conv2dDesc {
            n,
            c_in,
            h,
            w,
            c_out,
            groups: 1,
            win: s1,
            act: UnaryOp::Identity,
            dtype: DType::F16,
        };
        let x = GpuTensor::zeros(&ctx, &[n * c_in * h * w], DType::F16).unwrap();
        let wt = GpuTensor::zeros(&ctx, &[c_out * c_in * 9], DType::F16).unwrap();
        let y = GpuTensor::zeros(&ctx, &[n * c_out * h * w], DType::F16).unwrap();

        let fwd_ops = trace_ops(&ctx, || conv::conv2d(&ctx, &d, x.raw(), wt.raw(), None, y.raw()).unwrap());
        let fwd_has_split = fwd_ops.iter().any(|o| o.name == "conv_split_finish");
        if n == 1 && c_out * h * w < 8_000 {
            assert!(!fwd_has_split, "tiny {n}x{c_out}x{h}x{w} fwd should not launch conv_split_finish");
        }

        let dx_ops =
            trace_ops(&ctx, || conv::conv2d_backward_input(&ctx, &d, y.raw(), wt.raw(), x.raw()).unwrap());
        assert!(!dx_ops.iter().any(|o| o.name == "permute"), "coop dx {n}x{c_in}x{h}x{w} must not permute");
        let coop_op = dx_ops.iter().find(|o| o.name == "coop_gemm").expect("expected coop_gemm in dx");
        assert!(coop_op.spec.contains("DX_DIRECT_W=1"), "missing DX_DIRECT_W=1: {}", coop_op.spec);
        assert!(
            coop_op.spec.contains(&format!("BM={want_bm}"))
                && coop_op.spec.contains(&format!("BN={want_bn}")),
            "dx {n}x{c_in}x{h}x{w}->{c_out}: expected {want_bm}x{want_bn}, got {}",
            coop_op.spec
        );
        let dx_has_split = dx_ops.iter().any(|o| o.name == "conv_split_finish");
        assert_eq!(dx_has_split, want_split, "dx {n}x{c_in}x{h}x{w}->{c_out}: split mismatch");
    }
}
