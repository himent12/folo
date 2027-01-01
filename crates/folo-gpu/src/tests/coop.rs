//! Tensor-core (cooperative-matrix) GEMM kernels against the f64 CPU reference with per-element error bounds.

use std::sync::{Mutex, MutexGuard, OnceLock};

use super::gemm::{TRANS, cpu_gemm, gemm_inputs, strided_desc};
use super::{Rng, conv_desc, draw, sq, tensor, trace_names, upload_tensor, zeros};
use crate::kernels::coop::{self as coop_k, CoopConfig as CC};
use crate::kernels::gemm::{self, BatchStrides, GemmBias, GemmDesc};
use crate::{DType, GpuContext, GpuOptions, UnaryOp};

pub(super) fn coop_ctx() -> Option<(GpuContext, MutexGuard<'static, ()>)> {
    static CTX: OnceLock<Option<GpuContext>> = OnceLock::new();
    static LOCK: Mutex<()> = Mutex::new(());
    let ctx = CTX
        .get_or_init(|| {
            let base = super::ctx()?;
            let reason = coop_k::adapter_unavailable_reason(base.adapter())
                .or_else(|| (!GpuOptions::from_env().enable_f16).then(|| "f16 is disabled".into()));
            if let Some(reason) = reason {
                eprintln!("skipping tensor-core tests on {}: {reason}", base.summary());
                return None;
            }
            let opts = GpuOptions { tensor_cores: Some(true), ..GpuOptions::from_env() };
            let ctx = GpuContext::with_options(&opts).expect("a context on a qualifying adapter");
            assert!(ctx.tensor_cores(), "{}: {}", base.summary().name, ctx.tensor_cores_status());
            Some(ctx)
        })
        .clone()?;
    let guard = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    ctx.set_tensor_cores(true);
    Some((ctx, guard))
}

macro_rules! coop {
    () => {{
        let Some(c) = $crate::tests::coop::coop_ctx() else { return };
        c
    }};
}
pub(super) use coop;

const U32: f64 = 1.0 / (1u64 << 23) as f64;
pub(super) const CONFIGS: [CC; 11] = [
    CC::C128X128,
    CC::C64X128,
    CC::C64X128_S4,
    CC::C128X64_S4,
    CC::C64X64,
    CC::C32X128,
    CC::C32X64,
    CC::C32X32,
    CC::C16X256,
    CC::C16X64,
    CC::C16X32,
];

pub(super) fn bound(y: f32, s: f64, k: usize, bias: f32, out: DType) -> f64 {
    let acc = k.max(1) as f64 * U32 * s + U32 * bias.abs() as f64;
    let act = 1.1 * acc + 8.0 * U32 * y.abs() as f64;
    let round = if out == DType::F16 { y.abs() as f64 / 2048.0 + 1.0 / (1u64 << 24) as f64 } else { 0.0 };
    2.0 * (act + round) + 1e-7
}

#[track_caller]
pub(super) fn assert_within(got: &[f32], want: &[f32], tol: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for i in 0..got.len() {
        let err = (got[i] as f64 - want[i] as f64).abs();
        assert!(err <= tol[i], "{what}[{i}]: got {}, want {} (err {err:e} > {:e})", got[i], want[i], tol[i]);
    }
}

fn run_gemm(ctx: &GpuContext, d: &GemmDesc, out: DType, cfg: Option<CC>, route: bool, seed: u64) {
    assert_eq!(d.dtype, DType::F16);
    let (a, b, bias) = gemm_inputs(d, out, &mut Rng::new(seed));
    let want = cpu_gemm(d, &a, &b, Some(&bias));
    let dabs = GemmDesc { bias: GemmBias::None, act: UnaryOp::Identity, alpha: d.alpha.abs(), ..d.clone() };
    let abs = |v: &[f32]| v.iter().map(|x| x.abs()).collect::<Vec<_>>();
    let sums = cpu_gemm(&dabs, &abs(&a), &abs(&b), None);
    let bmax = bias.iter().fold(0f32, |m, x| m.max(x.abs()));
    let tol: Vec<f64> = want.iter().zip(&sums).map(|(&y, &s)| bound(y, s as f64, d.k, bmax, out)).collect();

    let (ga, gb) = (upload_tensor(ctx, &a, DType::F16), upload_tensor(ctx, &b, DType::F16));
    let (gbias, gc) = (upload_tensor(ctx, &bias, out), zeros(ctx, want.len(), out));
    let bp = (d.bias != GemmBias::None).then(|| gbias.raw());
    if route {
        assert_eq!(out, DType::F16);
        gemm::gemm(ctx, d, ga.raw(), gb.raw(), bp, gc.raw()).unwrap();
        assert!(ctx.tensor_cores(), "{}", ctx.tensor_cores_status());
    } else {
        coop_k::gemm(ctx, d, out, ga.raw(), gb.raw(), bp, gc.raw(), cfg).unwrap();
    }
    let mut touched = vec![false; want.len()];
    for b1 in 0..d.batch.0 {
        for b2 in 0..d.batch.1 {
            let oc = d.c.offset + b1 * d.c.outer + b2 * d.c.inner;
            (0..d.m).for_each(|i| touched[oc + i * d.ldc..oc + i * d.ldc + d.n].fill(true));
        }
    }
    let want: Vec<f32> = want.iter().zip(&touched).map(|(&w, &t)| if t { w } else { 0.0 }).collect();
    assert_within(&gc.to_vec().unwrap(), &want, &tol, "coop gemm");
}

fn fd(m: usize, n: usize, k: usize, ta: bool, tb: bool, batch: usize) -> GemmDesc {
    GemmDesc { dtype: DType::F16, ..GemmDesc::new(m, n, k, ta, tb, batch) }
}

#[test]
fn tensor_cores_run_unasked_only_on_tested_drivers() {
    use wgpu::Backend::{Dx12, Vulkan};
    let info = |backend, vendor, driver: &str, version: &str| wgpu::AdapterInfo {
        vendor,
        driver: driver.into(),
        driver_info: version.into(),
        ..wgpu::AdapterInfo::new(wgpu::DeviceType::DiscreteGpu, backend)
    };
    for version in ["621.01", "580.82.07", "1000.1"] {
        assert!(coop_k::tested_on(&info(Vulkan, 0x10de, "NVIDIA", version)), "{version}");
    }
    for (backend, vendor, driver, version) in [
        (Vulkan, 0x10de, "NVIDIA", "579.99"),
        (Vulkan, 0x10de, "NVIDIA", ""),
        (Vulkan, 0x10de, "NVK", "Mesa 26.1.0"),
        (Vulkan, 0x10de, "NVK", "621.01"),
        (Vulkan, 0x1002, "radv", "Mesa 26.1.0"),
        (Vulkan, 0x1002, "NVIDIA", "621.01"),
        (Dx12, 0x10de, "NVIDIA", "621.01"),
    ] {
        assert!(
            !coop_k::tested_on(&info(backend, vendor, driver, version)),
            "{backend:?} {driver} {version}"
        );
    }
}

#[test]
fn each_tensor_core_choice_reports_what_it_did() {
    let Some(shared) = super::ctx() else { return };
    let with = |tensor_cores| {
        let opts = GpuOptions { tensor_cores, ..GpuOptions::from_env() };
        GpuContext::with_options(&opts).unwrap()
    };
    let off = with(Some(false));
    assert_eq!(off.tensor_cores_status(), crate::context::TENSOR_CORES_TURNED_OFF);
    let opts = GpuOptions { tensor_cores: Some(false), ..GpuOptions::from_env() };
    let left_out = GpuContext::with_options_inner(&opts, true).unwrap();
    assert_eq!(left_out.tensor_cores_status(), crate::context::TENSOR_CORES_LEFT_OUT);
    assert!(left_out.device().is_some() && !left_out.tensor_cores() && !left_out.set_tensor_cores(true));
    assert!(off.device().is_some() && !off.tensor_cores() && !off.set_tensor_cores(true));
    let f16 = GpuOptions::from_env().enable_f16;
    let missing = coop_k::adapter_unavailable_reason(shared.adapter()).is_some() || !f16;
    let (auto, status) = (with(None), |c: &GpuContext| c.tensor_cores_status());
    if missing {
        assert!(status(&auto).starts_with("off: ") && auto.device().is_some(), "{}", status(&auto));
    } else if coop_k::tested_on(&shared.adapter().get_info()) {
        assert!(status(&auto) == "on" && auto.tensor_cores(), "{}", status(&auto));
    } else {
        assert_eq!(status(&auto), crate::context::TENSOR_CORES_NOT_REQUESTED);
    }
}

#[test]
fn self_test_passes_and_reports() {
    let ((ctx, _g), plain) = (coop!(), super::ctx().unwrap());
    assert!(ctx.caps().coop_f16 && ctx.experimental_features() && ctx.device().is_none());
    assert!((plain.experimental_features() || plain.device().is_some()) && ctx.tensor_cores_status() == "on");
    assert!(!ctx.set_tensor_cores(false) && !ctx.tensor_cores());
    assert!(ctx.tensor_cores_status().contains("switched off") && ctx.set_tensor_cores(true));
    assert!(CONFIGS.iter().all(|c| c.valid() && c.workgroup_bytes() <= ctx.caps().max_workgroup_storage));
    assert!(!CC { bm: 48, bn: 128, bk: 32, wgm: 2, wgn: 4 }.valid());
    assert!(!CC { bm: 64, bn: 64, bk: 24, wgm: 4, wgn: 2 }.valid());
}

#[test]
fn coop_gemm_every_config_and_transpose() {
    let (ctx, _g) = coop!();
    for (seed, (m, n, k)) in [(67, 45, 33), (132, 260, 52)].into_iter().enumerate() {
        for (ta, tb) in TRANS {
            let d = fd(m, n, k, ta, tb, 1);
            CONFIGS.into_iter().for_each(|cfg| run_gemm(&ctx, &d, DType::F16, Some(cfg), false, seed as u64));
        }
    }
    for cfg in CONFIGS {
        let (m, n) = (cfg.bm as usize * 2, cfg.bn as usize);
        for (ta, tb) in TRANS {
            run_gemm(&ctx, &fd(m, n, 64, ta, tb, 1), DType::F16, Some(cfg), false, 3);
        }
        run_gemm(&ctx, &fd(m, n + 3, 64, true, false, 1), DType::F16, Some(cfg), false, 4);
        run_gemm(&ctx, &fd(m + 3, n, 64, false, true, 1), DType::F16, Some(cfg), false, 5);
    }
}

#[test]
fn coop_gemm_odd_shapes_f16_and_f32_out() {
    let (ctx, _g) = coop!();
    let shapes =
        [(1, 1, 1), (3, 5, 7), (17, 33, 9), (31, 200, 27), (16, 300, 40), (130, 129, 17), (200, 70, 300)];
    for (seed, (m, n, k)) in shapes.into_iter().enumerate() {
        for (ta, tb) in TRANS {
            let d = fd(m, n, k, ta, tb, 1);
            for out in [DType::F16, DType::F32] {
                run_gemm(&ctx, &d, out, None, false, 10 + seed as u64);
            }
        }
    }
    run_gemm(&ctx, &fd(64, 96, 4608, false, false, 1), DType::F32, None, false, 20);
}

#[test]
fn coop_gemm_epilogue_bias_act_alpha_batches() {
    let (ctx, _g) = coop!();
    let acts = [UnaryOp::Silu, UnaryOp::Relu, UnaryOp::Identity, UnaryOp::Sigmoid];
    for (i, act) in acts.into_iter().enumerate() {
        for (j, bias) in [GemmBias::Row, GemmBias::Col, GemmBias::None].into_iter().enumerate() {
            let d = GemmDesc { act, bias, alpha: 0.75, ..fd(70, 90, 48, false, false, 1) };
            for out in [DType::F16, DType::F32] {
                run_gemm(&ctx, &d, out, None, false, (i * 3 + j) as u64);
            }
        }
    }
    let mut d = GemmDesc {
        ldc: 48,
        c: BatchStrides { offset: 8, outer: 3 * 24 * 48, inner: 24 * 48 },
        bias: GemmBias::Row,
        bias_strides: BatchStrides { offset: 2, outer: 3 * 24, inner: 24 },
        act: UnaryOp::Silu,
        ..strided_desc(DType::F16)
    };
    [DType::F16, DType::F32].into_iter().for_each(|out| run_gemm(&ctx, &d, out, None, false, 30));
    (d.a.offset, d.c.offset) = (3, 5);
    run_gemm(&ctx, &d, DType::F16, None, false, 31);
    let d32 = GemmDesc { alpha: 0.125, ..fd(400, 400, 64, true, false, 2) };
    run_gemm(&ctx, &d32, DType::F16, None, false, 32);
    run_gemm(&ctx, &fd(64, 400, 400, false, true, 2), DType::F16, None, false, 33);
}

#[test]
fn crowded_and_split_gemms_take_the_large_tiles() {
    let (ctx, _g) = coop!();
    let spec_of = |d: &GemmDesc, out: DType, a: usize, b: usize| {
        let (ga, gb) = (zeros(&ctx, a, DType::F16), zeros(&ctx, b, DType::F16));
        let gc = zeros(&ctx, d.m * d.n, out);
        ctx.trace_begin();
        coop_k::gemm(&ctx, d, out, ga.raw(), gb.raw(), None, gc.raw(), None).unwrap();
        ctx.trace_end().into_iter().map(|o| format!("{} {}", o.name, o.spec)).collect::<Vec<_>>()
    };
    let has = |op: &str, keys: &[&str]| keys.iter().all(|k| op.contains(k));
    // A crowded forward GEMM: single-buffered 64x128 tiles, equal to the regular kernel.
    let (m, n, k) = (32_768, 128, 35);
    let fwd = fd(m, n, k, false, true, 1);
    let ops = spec_of(&fwd, DType::F16, m * k, n * k);
    assert!(ops.len() == 1 && has(&ops[0], &["BM=64", "BN=128", "WGN=2", "DOUBLE_BUF=0"]), "{ops:?}");
    let mut rng = Rng::new(50);
    let [a, b] = [m * k, n * k].map(|l| upload_tensor(&ctx, &draw(&mut rng, l, 1.0, DType::F16), DType::F16));
    let [tc, plain] = [true, false].map(|on| {
        ctx.set_tensor_cores(on);
        let c = zeros(&ctx, m * n, DType::F16);
        gemm::gemm(&ctx, &fwd, a.raw(), b.raw(), None, c.raw()).unwrap();
        c.to_vec().unwrap()
    });
    ctx.set_tensor_cores(true);
    assert!(tc.iter().zip(&plain).all(|(t, p)| (t - p).abs() <= 1e-3 * (1.0 + p.abs())));
    // A long-K weight gradient: 64x64 tiles and split-K instead of 32x32 tiles.
    let dw = fd(256, 256, 1_797, true, false, 1);
    let ops = spec_of(&dw, DType::F32, 256 * 1_797, 256 * 1_797);
    assert!(ops.len() == 2 && has(&ops[0], &["coop_gemm", "BM=64", "BN=64", "SPLIT=1"]), "{ops:?}");
    assert!(ops[1].starts_with("gemm_split_finish"));
    run_gemm(&ctx, &dw, DType::F32, None, false, 51);
    // At a short K the reduction would cost more than the larger tiles save.
    let ops = spec_of(&fd(512, 512, 512, false, false, 1), DType::F16, 512 * 512, 512 * 512);
    assert!(ops.len() == 1 && has(&ops[0], &["coop_gemm", "BM=32", "BN=32"]), "{ops:?}");
}

#[test]
fn coop_gemm_keeps_non_finite_inputs_in_their_rows() {
    let (ctx, _g) = coop!();
    let (m, n) = (70, 130);
    let mut rng = Rng::new(55);
    // Scalar staging, then `vec4<f16>` staging.
    for k in [45, 48] {
        let (mut a, b) = (draw(&mut rng, m * k, 1.0, DType::F16), draw(&mut rng, n * k, 1.0, DType::F16));
        a[k + 3] = f32::NAN;
        a[65 * k + 44] = f32::INFINITY;
        let (ga, gb) = (upload_tensor(&ctx, &a, DType::F16), upload_tensor(&ctx, &b, DType::F16));
        for cfg in [CC::C64X128_S4, CC::C128X64_S4, CC::C64X64] {
            for out in [DType::F16, DType::F32] {
                let gc = zeros(&ctx, m * n, out);
                let d = fd(m, n, k, false, true, 1);
                coop_k::gemm(&ctx, &d, out, ga.raw(), gb.raw(), None, gc.raw(), Some(cfg)).unwrap();
                for (i, row) in gc.to_vec().unwrap().chunks(n).enumerate() {
                    let bad = row.iter().filter(|v| !v.is_finite()).count();
                    assert_eq!(bad, if i == 1 || i == 65 { n } else { 0 }, "{cfg:?} {out:?} k {k} row {i}");
                }
            }
        }
    }
}

#[test]
fn gemm_routes_f16_to_tensor_cores() {
    let (ctx, _g) = coop!();
    let d = GemmDesc { bias: GemmBias::Col, act: UnaryOp::Silu, ..fd(70, 90, 75, false, true, 3) };
    run_gemm(&ctx, &d, DType::F16, None, true, 40);
    let mut rng = Rng::new(41);
    let up = |n, rng: &mut Rng| upload_tensor(&ctx, &draw(rng, n, 1.0, DType::F16), DType::F16);
    let (a, b, bias) = (up(70 * 75 * 3, &mut rng), up(90 * 75 * 3, &mut rng), up(90 * 3, &mut rng));
    let run_mode = |mode: Option<bool>| {
        let c = zeros(&ctx, 70 * 90 * 3, DType::F16);
        match mode {
            Some(on) => {
                ctx.set_tensor_cores(on);
                gemm::gemm(&ctx, &d, a.raw(), b.raw(), Some(bias.raw()), c.raw()).unwrap();
            }
            None => {
                coop_k::gemm(&ctx, &d, DType::F16, a.raw(), b.raw(), Some(bias.raw()), c.raw(), None).unwrap()
            }
        }
        c.to_vec().unwrap()
    };
    let [o0, o1, o2] = [Some(true), None, Some(false)].map(run_mode);
    ctx.set_tensor_cores(true);
    assert!(o0 == o1 && o0 != o2);
    let (x, y) = (tensor(&ctx, &[1.0; 64], &[64]), zeros(&ctx, 64, DType::F32));
    gemm::gemm(&ctx, &GemmDesc::new(8, 8, 8, false, false, 1), x.raw(), x.raw(), None, y.raw()).unwrap();
    assert_eq!(y.to_vec().unwrap(), [8.0; 64]);
}

#[test]
fn coop_rejects_misuse() {
    let (ctx, _g) = coop!();
    let (buf, sm, ok) =
        (zeros(&ctx, 64, DType::F32), zeros(&ctx, 4, DType::F16), zeros(&ctx, 64, DType::F16));
    let (d, d32) = (fd(8, 8, 8, false, false, 1), GemmDesc::new(8, 8, 8, false, false, 1));
    let (d64, bad) = (fd(64, 64, 64, false, false, 1), CC { bm: 48, bn: 128, bk: 32, wgm: 2, wgn: 4 });
    assert!(coop_k::gemm(&ctx, &d32, DType::F32, buf.raw(), buf.raw(), None, buf.raw(), None).is_err());
    assert!(coop_k::gemm(&ctx, &d64, DType::F16, sm.raw(), sm.raw(), None, sm.raw(), None).is_err());
    for bad in [bad, CC { bm: u32::MAX, ..bad }, CC { bn: u32::MAX, ..bad }] {
        assert!(coop_k::gemm(&ctx, &d, DType::F16, ok.raw(), ok.raw(), None, ok.raw(), Some(bad)).is_err());
    }
    let plain = super::ctx().unwrap();
    if !plain.caps().coop_f16 {
        let p = zeros(&plain, 64, DType::F16);
        let r = coop_k::gemm(&plain, &d, DType::F16, p.raw(), p.raw(), None, p.raw(), None);
        assert!(matches!(r, Err(crate::GpuError::Unsupported(_))));
    }
    let dw = conv_desc((1, 4, 4, 4, 4, 4, sq(3, 1, 1)), UnaryOp::Identity, DType::F16);
    assert!(coop_k::conv2d(&ctx, &dw, DType::F16, ok.raw(), ok.raw(), None, ok.raw(), None).is_err());
}

#[test]
fn coop_gemm_thin_and_split_k_with_residual() {
    let (ctx, _g) = coop!();
    // 1. Thin-M routing with tensor cores enabled (M <= 4 uses gemm_thin; M = 5..8 uses C16X32 coop).
    for &(m, n, k, want_op) in &[
        (1, 1536, 256, "gemm_thin"),
        (4, 256, 680, "gemm_thin"),
        (5, 256, 256, "coop_gemm"),
        (8, 384, 384, "coop_gemm"),
    ] {
        let d =
            GemmDesc { bias: GemmBias::Col, act: UnaryOp::Silu, alpha: 0.75, ..fd(m, n, k, false, true, 1) };
        let (ga, gb, gbias, gc) = (
            zeros(&ctx, m * k, DType::F16),
            zeros(&ctx, n * k, DType::F16),
            zeros(&ctx, n, DType::F16),
            zeros(&ctx, m * n, DType::F16),
        );
        let ops = trace_names(&ctx, || {
            gemm::gemm(&ctx, &d, ga.raw(), gb.raw(), Some(gbias.raw()), gc.raw()).unwrap()
        });
        assert_eq!(ops, [want_op], "expected {want_op} for TC {m}x{n}x{k}, got {ops:?}");
        run_gemm(&ctx, &d, DType::F16, None, true, 60 + m as u64);
    }
    // Verify plain Split-K dispatch routing through public `gemm::gemm` on tensor cores.
    {
        let d = GemmDesc { bias: GemmBias::Col, ..fd(256, 256, 680, false, true, 1) };
        let (ga, gb, gbias, gc) = (
            zeros(&ctx, 256 * 680, DType::F16),
            zeros(&ctx, 256 * 680, DType::F16),
            zeros(&ctx, 256, DType::F16),
            zeros(&ctx, 256 * 256, DType::F16),
        );
        let ops = trace_names(&ctx, || {
            gemm::gemm(&ctx, &d, ga.raw(), gb.raw(), Some(gbias.raw()), gc.raw()).unwrap()
        });
        assert_eq!(ops, ["coop_gemm", "gemm_split_finish"], "expected coop split-K, got {ops:?}");
    }
    // 2. Plain Split-K via coop_gemm (both F16 and F32 output, aligned and ragged N/K, batched).
    let split_shapes = [
        (256, 256, 680, false, true, 1, GemmBias::Col, UnaryOp::Identity),
        (256, 384, 1024, false, true, 1, GemmBias::Col, UnaryOp::Gelu),
        (64, 67, 683, true, false, 2, GemmBias::Row, UnaryOp::Silu),
    ];
    for (i, &(m, n, k, ta, tb, batch, bias, act)) in split_shapes.iter().enumerate() {
        let bias_strides = if batch > 1 {
            BatchStrides { offset: 1, outer: if bias == GemmBias::Row { m } else { n }, inner: 0 }
        } else {
            BatchStrides::default()
        };
        let d = GemmDesc { bias, bias_strides, act, alpha: 0.5, ..fd(m, n, k, ta, tb, batch) };
        let cfg = coop_k::pick_config(m, n, batch);
        assert!(
            gemm::split::plan(&d, (cfg.bm, cfg.bn, cfg.bk), true).0 > 1,
            "expected coop split-K for {d:?} with {cfg:?}"
        );
        for out in [DType::F16, DType::F32] {
            run_gemm(&ctx, &d, out, None, false, 70 + i as u64);
        }
    }
    // 3. Plain Split-K with fused residual (`encode_gemm_res` -> `GEMM_SPLIT_FINISH_RES`), both VEC and scalar.
    for (i, &(m, n, k, out)) in
        [(64, 64, 680, DType::F16), (64, 67, 683, DType::F16), (64, 64, 680, DType::F32)].iter().enumerate()
    {
        let mut rng = Rng::new(90 + i as u64);
        let d =
            GemmDesc { bias: GemmBias::Col, act: UnaryOp::Silu, alpha: 0.5, ..fd(m, n, k, false, true, 1) };
        let cfg = coop_k::pick_config(m, n, 1);
        assert!(gemm::split::plan(&d, (cfg.bm, cfg.bn, cfg.bk), true).0 > 1);
        let (a, b, bias) = gemm_inputs(&d, out, &mut rng);
        let res = draw(&mut rng, m * n, 1.0, out);
        // Reference: act(alpha * (A @ B^T) + bias + res).
        let d_no_act = GemmDesc { act: UnaryOp::Identity, ..d.clone() };
        let lin = cpu_gemm(&d_no_act, &a, &b, Some(&bias));
        let want: Vec<f32> = lin.iter().zip(&res).map(|(&x, &r)| d.act.apply(x + r)).collect();
        let (ga, gb) = (upload_tensor(&ctx, &a, DType::F16), upload_tensor(&ctx, &b, DType::F16));
        let (gbias, gres) = (upload_tensor(&ctx, &bias, out), upload_tensor(&ctx, &res, out));
        let gc = upload_tensor(&ctx, &vec![f32::NAN; m * n], out);
        let (ran, ops) = {
            ctx.trace_begin();
            let ran = coop_k::encode_gemm_res(
                &ctx,
                &d,
                out,
                ga.raw(),
                gb.raw(),
                gbias.raw(),
                Some(gres.raw()),
                gc.raw(),
                None,
            )
            .unwrap();
            let ops: Vec<&'static str> = ctx.trace_end().into_iter().map(|o| o.name).collect();
            (ran, ops)
        };
        assert!(ran);
        assert_eq!(ops, ["coop_gemm", "gemm_split_finish_res"], "expected residual split-K, got {ops:?}");
        let (atol, rtol) = if out == DType::F16 { (8e-3, 3e-3) } else { (3e-3, 2e-3) };
        super::assert_close(&gc.to_vec().unwrap(), &want, atol, rtol, "coop split-k residual");
    }
    assert!(
        ctx.kernels_without_registry().is_empty(),
        "unregistered kernels: {:?}",
        ctx.kernels_without_registry()
    );
}
