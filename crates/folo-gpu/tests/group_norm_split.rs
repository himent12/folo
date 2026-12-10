//! Integration tests for spatial-split two-pass GroupNorm (+ optional FiLM + GELU/SiLU)
//! forward and backward `dx` kernels.

use std::sync::{Mutex, MutexGuard};

use folo_core::rng::Rng;
use folo_core::{DType, Device, NormAct, Tensor};
use folo_gpu::{ForwardPlans, GpuContext};

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn gpu_dev() -> Option<(MutexGuard<'static, ()>, GpuContext, Device)> {
    let ctx = match GpuContext::shared() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping group_norm_split GPU test: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping group_norm_split GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    let dev = match folo_gpu::init() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("note: skipping group_norm_split GPU test: {e}");
            return None;
        }
    };
    let guard = GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    Some((guard, ctx, dev))
}

fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 0.0, 1.0, &mut Rng::seed(seed))
}

fn f16_round(t: &Tensor) -> Tensor {
    t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap()
}

fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let g = got.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    let w = want.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
    let mut worst = 0.0f32;
    let mut worst_i = 0usize;
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "{label}: expected NaN at {i}, got {a}");
            continue;
        }
        let lim = atol + rtol * b.abs();
        let diff = (a - b).abs();
        if diff > lim || !a.is_finite() {
            panic!("{label}: mismatch at idx {i}: got {a}, want {b}, diff {diff} > tol {lim}");
        }
        if diff > worst {
            worst = diff;
            worst_i = i;
        }
    }
    let _ = (worst, worst_i);
}

fn trace_names<R>(ctx: &folo_gpu::GpuContext, f: impl FnOnce() -> R) -> (R, Vec<(&'static str, [u32; 3])>) {
    ctx.trace_begin();
    let r = f();
    let ops = ctx.trace_end().into_iter().map(|o| (o.name, o.groups)).collect();
    (r, ops)
}

#[test]
fn spatial_split_f32_and_f16_shapes_acts_and_film_match_cpu() {
    let Some((_guard, ctx, dev)) = gpu_dev() else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);

    // Covers S=32 and S=16 HW_VEC4, B=2 strided FiLM, multi-iteration step_s wrap,
    // cross-channel VEC4, scalar !VEC4, and non-power-of-two odd tail splits while staying fast in debug.
    let cases: &[([usize; 4], usize, &str)] = &[
        ([1, 32, 128, 64], 8, "S=32 hw_vec4 units=8192"),
        ([1, 32, 64, 64], 8, "S=16 hw_vec4 units=4096"),
        ([2, 32, 64, 64], 8, "B=2 S=16 hw_vec4 units=4096"),
        ([1, 32, 12, 28], 1, "S=10 hw_vec4 multi-iter step_s wrap"),
        ([1, 8, 45, 47], 2, "odd cross-ch vec4 hw=2115"),
        ([1, 3, 45, 47], 3, "odd scalar hw=2115"),
        ([1, 16, 47, 49], 4, "odd tail split hw=2303"),
    ];

    for (idx, &(shape, g, label)) in cases.iter().enumerate() {
        let (n, c) = (shape[0], shape[1]);
        let ng = (n * g) as u32;
        let x = randn(&shape, 100 + idx as u64 * 7);
        let w = randn(&[c], 101 + idx as u64 * 7).add_scalar(1.0).unwrap();
        let b = randn(&[c], 102 + idx as u64 * 7);
        let fs = randn(&[n, c], 103 + idx as u64 * 7).mul_scalar(0.25).unwrap();
        let fb = randn(&[n, c], 104 + idx as u64 * 7).mul_scalar(0.25).unwrap();
        let go = randn(&shape, 105 + idx as u64 * 7);

        // Plain + Act (None, Silu, Gelu) in F32 (forward + backward).
        let acts: &[NormAct] = if idx < 3 {
            &[NormAct::None, NormAct::Silu, NormAct::Gelu]
        } else {
            &[NormAct::None, NormAct::Silu]
        };
        for &act in acts {
            let (xc, wc, bc) =
                (x.detach().requires_grad_(), w.detach().requires_grad_(), b.detach().requires_grad_());
            let yc = if act == NormAct::None {
                xc.group_norm(g, Some(&wc), Some(&bc), 1e-5).unwrap()
            } else {
                xc.group_norm_act(g, Some(&wc), Some(&bc), 1e-5, act).unwrap()
            };
            let gc = yc.backward_with(&go).unwrap();

            let (xg, wg, bg) = (
                x.to_device(dev).unwrap().detach().requires_grad_(),
                w.to_device(dev).unwrap().detach().requires_grad_(),
                b.to_device(dev).unwrap().detach().requires_grad_(),
            );
            let go_g = go.to_device(dev).unwrap();
            let ((yg, gg), ops) = trace_names(&ctx, || {
                let y = if act == NormAct::None {
                    xg.group_norm(g, Some(&wg), Some(&bg), 1e-5).unwrap()
                } else {
                    xg.group_norm_act(g, Some(&wg), Some(&bg), 1e-5, act).unwrap()
                };
                let gr = y.backward_with(&go_g).unwrap();
                (y, gr)
            });

            // Verify spatial-split forward & backward dx kernels actually dispatched.
            assert!(
                ops.iter().any(|&(name, grp)| name == "gn_stats_part" && grp[0] >= 2 && grp[1] == ng),
                "{label} {act:?}: expected gn_stats_part in {ops:?}"
            );
            assert!(
                ops.iter().any(|&(name, grp)| name == "gn_apply_split" && grp[0] >= 2 && grp[1] == ng),
                "{label} {act:?}: expected gn_apply_split in {ops:?}"
            );
            let want_part = if act == NormAct::None { "gn_bwd_dx_part" } else { "gn_act_bwd_dx_part" };
            let want_apply = if act == NormAct::None { "gn_bwd_dx_apply" } else { "gn_act_bwd_dx_apply" };
            assert!(
                ops.iter().any(|&(name, grp)| name == want_part && grp[0] >= 2 && grp[1] == ng),
                "{label} {act:?}: expected {want_part} in {ops:?}"
            );
            assert!(
                ops.iter().any(|&(name, grp)| name == want_apply && grp[0] >= 2 && grp[1] == ng),
                "{label} {act:?}: expected {want_apply} in {ops:?}"
            );

            assert_close(&yg, &yc, 5e-4, 5e-4, &format!("f32 fwd {label} {act:?}"));
            assert_close(
                gg.get(&xg).unwrap(),
                gc.get(&xc).unwrap(),
                5e-4,
                5e-4,
                &format!("f32 dx {label} {act:?}"),
            );
            assert_close(
                gg.get(&wg).unwrap(),
                gc.get(&wc).unwrap(),
                5e-3,
                1e-3,
                &format!("f32 dw {label} {act:?}"),
            );
            assert_close(
                gg.get(&bg).unwrap(),
                gc.get(&bc).unwrap(),
                5e-3,
                1e-3,
                &format!("f32 db {label} {act:?}"),
            );
        }

        // FiLM + Act (Silu & Gelu) with strided narrow([N, 2*C]) view on representative shapes.
        if idx == 0 || idx == 2 || idx == 3 || idx == 4 || idx == 5 {
            let proj = Tensor::cat(&[&fs, &fb], 1).unwrap();
            for act in [NormAct::None, NormAct::Silu, NormAct::Gelu] {
                let (xc, wc, bc, pc) = (
                    x.detach().requires_grad_(),
                    w.detach().requires_grad_(),
                    b.detach().requires_grad_(),
                    proj.detach().requires_grad_(),
                );
                let fsc = pc.narrow(1, 0, c).unwrap();
                let fbc = pc.narrow(1, c, c).unwrap();
                let yc = xc
                    .group_norm_film_act(g, Some(&wc), Some(&bc), Some(&fsc), Some(&fbc), 1e-5, act)
                    .unwrap();
                let gc = yc.backward_with(&go).unwrap();

                let (xg, wg, bg, pg) = (
                    x.to_device(dev).unwrap().detach().requires_grad_(),
                    w.to_device(dev).unwrap().detach().requires_grad_(),
                    b.to_device(dev).unwrap().detach().requires_grad_(),
                    proj.to_device(dev).unwrap().detach().requires_grad_(),
                );
                let go_g = go.to_device(dev).unwrap();
                let ((yg, gg), ops) = trace_names(&ctx, || {
                    let fsg = pg.narrow(1, 0, c).unwrap();
                    let fbg = pg.narrow(1, c, c).unwrap();
                    let y = xg
                        .group_norm_film_act(g, Some(&wg), Some(&bg), Some(&fsg), Some(&fbg), 1e-5, act)
                        .unwrap();
                    let gr = y.backward_with(&go_g).unwrap();
                    (y, gr)
                });
                assert!(
                    ops.iter()
                        .any(|&(name, grp)| name == "gn_film_apply_split" && grp[0] >= 2 && grp[1] == ng),
                    "{label} film {act:?}: expected gn_film_apply_split in {ops:?}"
                );
                assert!(
                    ops.iter()
                        .any(|&(name, grp)| name == "gn_film_bwd_dx_part" && grp[0] >= 2 && grp[1] == ng),
                    "{label} film {act:?}: expected gn_film_bwd_dx_part in {ops:?}"
                );
                assert!(
                    ops.iter()
                        .any(|&(name, grp)| name == "gn_film_bwd_dx_apply" && grp[0] >= 2 && grp[1] == ng),
                    "{label} film {act:?}: expected gn_film_bwd_dx_apply in {ops:?}"
                );
                assert_close(&yg, &yc, 5e-4, 5e-4, &format!("f32 film fwd {label} {act:?}"));
                assert_close(
                    gg.get(&xg).unwrap(),
                    gc.get(&xc).unwrap(),
                    5e-4,
                    5e-4,
                    &format!("f32 film dx {label} {act:?}"),
                );
                assert_close(
                    gg.get(&wg).unwrap(),
                    gc.get(&wc).unwrap(),
                    8e-3,
                    1e-3,
                    &format!("f32 film dw {label} {act:?}"),
                );
                assert_close(
                    gg.get(&bg).unwrap(),
                    gc.get(&bc).unwrap(),
                    8e-3,
                    1e-3,
                    &format!("f32 film db {label} {act:?}"),
                );
                assert_close(
                    gg.get(&pg).unwrap(),
                    gc.get(&pc).unwrap(),
                    8e-3,
                    1e-3,
                    &format!("f32 film dproj(dscale+dshift) {label} {act:?}"),
                );
            }
        }

        // F16 (pure F16 + mixed AMP F32 params) forward + backward on all shapes.
        if has_f16 {
            let xq = f16_round(&x);
            let goq = f16_round(&go);
            let fsq = f16_round(&fs);
            let fbq = f16_round(&fb);
            let wq = f16_round(&w);
            let bq = f16_round(&b);
            for (param_dt, act, with_film) in [
                (DType::F32, NormAct::None, false),
                (DType::F16, NormAct::Silu, false),
                (DType::F32, NormAct::Gelu, true),
                (DType::F16, NormAct::Silu, true),
            ] {
                if idx >= 4 && with_film && param_dt == DType::F16 {
                    continue;
                }
                let w_ref = if param_dt == DType::F16 { &wq } else { &w };
                let b_ref = if param_dt == DType::F16 { &bq } else { &b };
                let (xc, wc, bc, fsc, fbc) = (
                    xq.detach().requires_grad_(),
                    w_ref.detach().requires_grad_(),
                    b_ref.detach().requires_grad_(),
                    fsq.detach().requires_grad_(),
                    fbq.detach().requires_grad_(),
                );
                let yc = if with_film {
                    xc.group_norm_film_act(g, Some(&wc), Some(&bc), Some(&fsc), Some(&fbc), 1e-5, act)
                        .unwrap()
                } else {
                    xc.group_norm_act(g, Some(&wc), Some(&bc), 1e-5, act).unwrap()
                };
                let gc = yc.backward_with(&goq).unwrap();

                let lift = |t: &Tensor, dt: DType| {
                    t.to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_()
                };
                let (xg, wg, bg, fsg, fbg) = (
                    lift(&xq, DType::F16),
                    lift(w_ref, param_dt),
                    lift(b_ref, param_dt),
                    lift(&fsq, param_dt),
                    lift(&fbq, param_dt),
                );
                let go_g = goq.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
                let yg = if with_film {
                    xg.group_norm_film_act(g, Some(&wg), Some(&bg), Some(&fsg), Some(&fbg), 1e-5, act)
                        .unwrap()
                } else {
                    xg.group_norm_act(g, Some(&wg), Some(&bg), 1e-5, act).unwrap()
                };
                assert_eq!(yg.dtype(), DType::F16);
                assert_close(
                    &yg,
                    &yc,
                    2e-2,
                    2e-2,
                    &format!("f16 fwd {label} {act:?} film={with_film} pdt={param_dt:?}"),
                );
                let gg = yg.backward_with(&go_g).unwrap();
                assert_eq!(gg.get(&xg).unwrap().dtype(), DType::F16);
                assert_close(
                    gg.get(&xg).unwrap(),
                    gc.get(&xc).unwrap(),
                    4e-2,
                    3e-2,
                    &format!("f16 dx {label} {act:?} film={with_film}"),
                );
                // Larger spatial tensors accumulate more F16 rounding over N*H*W for dw/db/dfilm.
                let sum_atol = if shape[0] * shape[2] * shape[3] >= 8192 { 5e-1 } else { 1e-1 };
                assert_close(
                    gg.get(&wg).unwrap(),
                    gc.get(&wc).unwrap(),
                    sum_atol,
                    2e-2,
                    &format!("f16 dw {label} {act:?} film={with_film}"),
                );
                assert_close(
                    gg.get(&bg).unwrap(),
                    gc.get(&bc).unwrap(),
                    sum_atol,
                    2e-2,
                    &format!("f16 db {label} {act:?} film={with_film}"),
                );
                if with_film {
                    assert_close(
                        gg.get(&fsg).unwrap(),
                        gc.get(&fsc).unwrap(),
                        sum_atol,
                        2e-2,
                        &format!("f16 dscale {label} {act:?}"),
                    );
                    assert_close(
                        gg.get(&fbg).unwrap(),
                        gc.get(&fbc).unwrap(),
                        sum_atol,
                        2e-2,
                        &format!("f16 dshift {label} {act:?}"),
                    );
                }
            }
        }
    }

    // Optional weight/bias/FiLM subsets on spatial-split shape (`[1, 16, 64, 64]`, `G=4`).
    let (x, w, b, fs, fb, go) = (
        randn(&[1, 16, 64, 64], 501),
        randn(&[16], 502).add_scalar(1.0).unwrap(),
        randn(&[16], 503),
        randn(&[1, 16], 504).mul_scalar(0.3).unwrap(),
        randn(&[1, 16], 505).mul_scalar(0.3).unwrap(),
        randn(&[1, 16, 64, 64], 506),
    );
    for (hw_on, hb_on, hfs_on, hfb_on, act) in [
        (false, false, false, false, NormAct::None),
        (true, false, false, false, NormAct::Silu),
        (false, true, false, false, NormAct::Gelu),
        (false, false, true, false, NormAct::Silu),
        (false, false, false, true, NormAct::Gelu),
        (true, false, false, true, NormAct::None),
    ] {
        let run = |d: Device| {
            let xd = x.to_device(d).unwrap().detach().requires_grad_();
            let wd = hw_on.then(|| w.to_device(d).unwrap().detach().requires_grad_());
            let bd = hb_on.then(|| b.to_device(d).unwrap().detach().requires_grad_());
            let fsd = hfs_on.then(|| fs.to_device(d).unwrap().detach().requires_grad_());
            let fbd = hfb_on.then(|| fb.to_device(d).unwrap().detach().requires_grad_());
            let y = xd
                .group_norm_film_act(4, wd.as_ref(), bd.as_ref(), fsd.as_ref(), fbd.as_ref(), 1e-5, act)
                .unwrap();
            let gr = y.backward_with(&go.to_device(d).unwrap()).unwrap();
            (y, gr.get(&xd).unwrap().clone())
        };
        let ((yc, dxc), (yg, dxg)) = (run(Device::Cpu), run(dev));
        let tag = format!("opt w={hw_on} b={hb_on} fs={hfs_on} fb={hfb_on} {act:?}");
        assert_close(&yg, &yc, 5e-4, 5e-4, &format!("fwd {tag}"));
        assert_close(&dxg, &dxc, 5e-4, 5e-4, &format!("dx {tag}"));
    }

    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

#[test]
fn spatial_split_matches_nonsplit_gpu_path() {
    let Some((_guard, ctx, dev)) = gpu_dev() else { return };
    // Row 0 of N=32, G=8 (ng=256 -> non-split path) must match N=1, G=8 (ng=8 -> spatial-split path).
    // Shape [N, 32, 32, 64] -> cpg=4, hw=2048, m=8192, units=2048 > GN_CACHE_MAX(1024).
    let (c, h, w_dim, g) = (32usize, 32usize, 64usize, 8usize);
    let x1 = randn(&[1, c, h, w_dim], 701);
    let go1 = randn(&[1, c, h, w_dim], 702);
    let wt = randn(&[c], 703).add_scalar(1.0).unwrap();
    let bs = randn(&[c], 704);
    let fs1 = randn(&[1, c], 705).mul_scalar(0.25).unwrap();
    let fb1 = randn(&[1, c], 706).mul_scalar(0.25).unwrap();

    // Repeat along batch dimension to N=32 so row 0 is identical while ng = 32 * 8 = 256.
    let x32 = Tensor::cat(&vec![&x1; 32], 0).unwrap();
    let go32 = Tensor::cat(&vec![&go1; 32], 0).unwrap();
    let fs32 = Tensor::cat(&vec![&fs1; 32], 0).unwrap();
    let fb32 = Tensor::cat(&vec![&fb1; 32], 0).unwrap();

    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dtypes {
        for (with_film, act) in [
            (false, NormAct::None),
            (false, NormAct::Silu),
            (false, NormAct::Gelu),
            (true, NormAct::Silu),
            (true, NormAct::Gelu),
        ] {
            let lift = |t: &Tensor| t.to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_();
            let (xg1, wg, bg, fsg1, fbg1) = (lift(&x1), lift(&wt), lift(&bs), lift(&fs1), lift(&fb1));
            let go_g1 = go1.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let ((y1, dx1), ops1) = trace_names(&ctx, || {
                let y = if with_film {
                    xg1.group_norm_film_act(g, Some(&wg), Some(&bg), Some(&fsg1), Some(&fbg1), 1e-5, act)
                        .unwrap()
                } else {
                    xg1.group_norm_act(g, Some(&wg), Some(&bg), 1e-5, act).unwrap()
                };
                let gr = y.backward_with(&go_g1).unwrap();
                (y, gr.get(&xg1).unwrap().clone())
            });
            assert!(
                ops1.iter().any(|&(name, _)| name == "gn_stats_part"),
                "expected split path for N=1, got {ops1:?}"
            );

            let (xg32, fsg32, fbg32) = (lift(&x32), lift(&fs32), lift(&fb32));
            let go_g32 = go32.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let ((y32, dx32), ops32) = trace_names(&ctx, || {
                let y = if with_film {
                    xg32.group_norm_film_act(g, Some(&wg), Some(&bg), Some(&fsg32), Some(&fbg32), 1e-5, act)
                        .unwrap()
                } else {
                    xg32.group_norm_act(g, Some(&wg), Some(&bg), 1e-5, act).unwrap()
                };
                let gr = y.backward_with(&go_g32).unwrap();
                (y, gr.get(&xg32).unwrap().clone())
            });
            let want_ns = if with_film { "gn_film_fwd" } else { "gn_fwd" };
            assert!(
                ops32.iter().any(|&(name, _)| name == want_ns),
                "expected non-split path {want_ns} for N=32, got {ops32:?}"
            );

            let y32_row0 = y32.narrow(0, 0, 1).unwrap();
            let dx32_row0 = dx32.narrow(0, 0, 1).unwrap();
            let tol = if dt == DType::F16 { 5e-3 } else { 5e-5 };
            assert_close(
                &y1,
                &y32_row0,
                tol,
                tol,
                &format!("split vs nonsplit fwd {dt:?} film={with_film} {act:?}"),
            );
            assert_close(
                &dx1,
                &dx32_row0,
                tol,
                tol,
                &format!("split vs nonsplit dx {dt:?} film={with_film} {act:?}"),
            );
        }
    }
}

#[test]
fn spatial_split_large_offset_and_extreme_stability() {
    let Some((_guard, ctx, dev)) = gpu_dev() else { return };

    // 1. Large-offset inputs where naive `E[x^2] - E[x]^2` suffers catastrophic cancellation
    //    (`1e4 + noise`, `1e3 + 1e-2*noise`, `1e4 + 1e-2*noise`, `1e6 + noise`):
    //    Chan/Welford preserves variance precision (std matches CPU to < 1e-3, and elementwise
    //    error stays within a few F32 mean-ULP * rstd) and backward translation invariance (`sum(dx) == 0`).
    for (offset, scale, fwd_tol, shape, g) in [
        (10_000.0f32, 1.0f32, 4e-3f32, [1usize, 32, 64, 64], 8usize),
        (1_000.0, 1e-2, 2.5e-2, [1, 32, 64, 64], 8),
        (10_000.0, 1e-2, 4e-1, [1, 16, 64, 64], 4),
        (1_000_000.0, 1.0, 3e-1, [1, 8, 64, 64], 4),
    ] {
        let x = randn(&shape, 900 + offset as u64).mul_scalar(scale).unwrap().add_scalar(offset).unwrap();
        let yc = x.group_norm(g, None, None, 1e-5).unwrap();
        let xg = x.to_device(dev).unwrap().detach().requires_grad_();
        let ((yg, dxg), ops) = trace_names(&ctx, || {
            let y = xg.group_norm(g, None, None, 1e-5).unwrap();
            let gr = y.sum_all().unwrap().backward().unwrap();
            (y, gr.get(&xg).unwrap().clone())
        });
        assert!(ops.iter().any(|&(n, _)| n == "gn_stats_part"), "expected split path for {shape:?}");
        assert_close(&yg, &yc, fwd_tol, 2e-3, &format!("large offset {offset}/{scale} fwd"));
        // Verify Chan's variance accuracy directly: per-group std of `yg` must match CPU `yc` tightly
        // (naive E[x^2] - E[x]^2 catastrophically cancels to NaN or >10x wrong std here).
        let yg_v = yg.to_vec::<f32>().unwrap();
        let yc_v = yc.to_vec::<f32>().unwrap();
        let group_len = yg_v.len() / g;
        for gi in 0..g {
            let std_of = |sl: &[f32]| -> f64 {
                let n = sl.len() as f64;
                let mu = sl.iter().map(|&v| v as f64).sum::<f64>() / n;
                (sl.iter().map(|&v| (v as f64 - mu).powi(2)).sum::<f64>() / n).sqrt()
            };
            let sg_val = std_of(&yg_v[gi * group_len..(gi + 1) * group_len]);
            let sc_val = std_of(&yc_v[gi * group_len..(gi + 1) * group_len]);
            let std_tol = if offset / scale >= 1e5 { 1e-2 } else { 1e-3 };
            assert!(
                (sg_val - sc_val).abs() < std_tol,
                "offset {offset}/{scale} group {gi}: Chan std mismatch got {sg_val} vs want {sc_val}"
            );
        }
        // Constant upstream grad = 1 -> exact `dx` sums to 0 per group up to `O(M * rstd * eps_f32)`
        // (without the `s3 = sum(x_hat)` correction this blows up to `O(M * rstd * mean_ulp)` ~ 1e4).
        let dx_v = dxg.to_vec::<f32>().unwrap();
        assert!(dx_v.iter().all(|v| v.is_finite()), "non-finite dx for offset {offset}");
        let rstd_approx = 1.0 / (scale * scale + 1e-5).sqrt();
        let sum_lim = 1e-4 * (group_len as f32) * rstd_approx;
        for gi in 0..g {
            let sum: f32 = dx_v[gi * group_len..(gi + 1) * group_len].iter().sum();
            assert!(sum.abs() < sum_lim, "offset {offset}/{scale} group {gi}: sum(dx) = {sum} >= {sum_lim}");
        }
    }

    // 2. Extreme finite magnitudes & mixed-scale splits on the split path (`units = 2048`, `ng = 1`).
    let m = 8192usize;
    let huge: Vec<f32> = (0..m).map(|i| if i < m / 2 { 1e37 } else { -1e37 }).collect();
    let mid_huge: Vec<f32> = (0..m).map(|i| if i < m / 2 { 2e18 } else { -2e18 }).collect();
    let tiny: Vec<f32> = (0..m).map(|i| if i < m / 2 { 1e-23 } else { -1e-23 }).collect();
    let mut min_pos_mixed = vec![0.0f32; m];
    // Place non-zero MIN_POSITIVE only in the last split so split 0..S-2 are all-zero!
    min_pos_mixed[m - 2] = f32::MIN_POSITIVE;
    min_pos_mixed[m - 1] = -f32::MIN_POSITIVE;

    for (label, vals) in [("huge 1e37", huge), ("huge 2e18", mid_huge), ("tiny 1e-23", tiny)] {
        let xc = Tensor::from_vec(vals, [1, 1, 1, m]).unwrap();
        let yc = xc.group_norm(1, None, None, 0.0).unwrap();
        let xg = xc.to_device(dev).unwrap().detach().requires_grad_();
        let go = randn(&[1, 1, 1, m], 950).to_device(dev).unwrap();
        let yg = xg.group_norm(1, None, None, 0.0).unwrap();
        assert_close(&yg, &yc, 1e-4, 1e-4, &format!("extreme {label} fwd"));
        let gr = yg.backward_with(&go).unwrap();
        let dxg = gr.get(&xg).unwrap().to_vec::<f32>().unwrap();
        assert!(dxg.iter().all(|v| v.is_finite()), "extreme {label}: non-finite dx");
    }

    // Sub-rstd mixed-split case (`1/std > f32::MAX`): GPU scale-normalized path must match
    // the exact analytical result (`0.0` elsewhere, `±sqrt(m / 2) = ±64.0` at the last two indices).
    {
        let xg = Tensor::from_vec(min_pos_mixed, [1, 1, 1, m])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .detach()
            .requires_grad_();
        // Scale upstream grad by 1e-2 so true `dx ~ 1e-2 * sqrt(m/2) / MIN_POSITIVE ~ 5e37` fits in F32.
        let go = randn(&[1, 1, 1, m], 951).mul_scalar(1e-2).unwrap().to_device(dev).unwrap();
        let ((yg, dxg), ops) = trace_names(&ctx, || {
            let y = xg.group_norm(1, None, None, 0.0).unwrap();
            let gr = y.backward_with(&go).unwrap();
            (y, gr.get(&xg).unwrap().clone())
        });
        assert!(ops.iter().any(|&(n, _)| n == "gn_stats_part"), "min_pos expected split path: {ops:?}");
        let yv = yg.to_vec::<f32>().unwrap();
        let want_s = ((m / 2) as f32).sqrt();
        assert!(yv[..m - 2].iter().all(|&v| v == 0.0), "expected zeros before last 2");
        assert!(
            (yv[m - 2] - want_s).abs() < 1e-3 && (yv[m - 1] + want_s).abs() < 1e-3,
            "min_pos mixed-split tail: got {:?}, want ±{want_s}",
            &yv[m - 2..]
        );
        let dxg = dxg.to_vec::<f32>().unwrap();
        assert!(dxg.iter().all(|v| v.is_finite()), "min_pos mixed-split: non-finite dx");
    }

    // 3. NaN and +Inf propagation across splits match CPU.
    let mut nan_v = vec![1.0f32; m];
    nan_v[m - 13] = f32::NAN;
    let mut inf_v = vec![1.0f32; m];
    inf_v[m / 3] = f32::INFINITY;
    for (label, vals) in [("nan", nan_v), ("inf", inf_v)] {
        let xc = Tensor::from_vec(vals, [1, 1, 1, m]).unwrap();
        let yc = xc.group_norm(1, None, None, 1e-5).unwrap();
        let yg = xc.to_device(dev).unwrap().group_norm(1, None, None, 1e-5).unwrap();
        assert_close(&yg, &yc, 0.0, 0.0, &format!("special {label}"));
    }
}

#[test]
fn spatial_split_mixed_scale_and_constant_eps_stability() {
    let Some((_guard, ctx, dev)) = gpu_dev() else { return };
    // `[1, 1, 1, 8192]`, `G = 1` -> `units = 2048`, `splits = 8`, `chunk = 256` (1024 elems/split).
    // Splits 0..4 cover `0..m/2` and splits 4..8 cover `m/2..m`.
    let m = 8192usize;
    let half_mix = |lo: f32, hi: f32| -> Vec<f32> {
        (0..m)
            .map(|i| {
                let mag = if i < m / 2 { lo } else { hi };
                if i % 2 == 0 { mag } else { -mag }
            })
            .collect()
    };

    // 1. Mixed-threshold cross-chunk `ldexp` rescale cases:
    //    - `±1e13` (sh=0) vs `±1.01e13` (sh=-64): `dsh = -64i` (2*dsh = -128 would flush without decomposition).
    //    - `±9.9e-12` (sh=+64) vs `±1.01e-11` (sh=0) at `eps = 0.0`: `dsh = -64i`.
    //    - Wide spread `±1e-28` (sh=+96) vs `±1e25` (sh=-96) at `eps = 0.0`: `dsh = -192i` (two-stage `h1/h2`).
    for (label, vals, eps, dx_atol) in [
        ("mixed 1e13/1.01e13 (dsh=-64)", half_mix(1e13, 1.01e13), 1e-5f32, 1e-17f32),
        ("mixed 9.9e-12/1.01e-11 (dsh=-64)", half_mix(9.9e-12, 1.01e-11), 0.0, 1e7),
        ("wide spread 1e-28/1e25 (dsh=-192)", half_mix(1e-28, 1e25), 0.0, 1e-29),
    ] {
        let x = Tensor::from_vec(vals, [1, 1, 1, m]).unwrap();
        let go = randn(&[1, 1, 1, m], 1501);
        let xc = x.detach().requires_grad_();
        let yc = xc.group_norm(1, None, None, eps).unwrap();
        let dxc = yc.backward_with(&go).unwrap().get(&xc).unwrap().clone();

        let xg = x.to_device(dev).unwrap().detach().requires_grad_();
        let go_g = go.to_device(dev).unwrap();
        let ((yg, dxg), ops) = trace_names(&ctx, || {
            let y = xg.group_norm(1, None, None, eps).unwrap();
            let gr = y.backward_with(&go_g).unwrap();
            (y, gr.get(&xg).unwrap().clone())
        });
        assert!(
            ops.iter().any(|&(n, grp)| n == "gn_stats_part" && grp[0] >= 2)
                && ops.iter().any(|&(n, grp)| n == "gn_apply_split" && grp[0] >= 2)
                && ops.iter().any(|&(n, grp)| n == "gn_bwd_dx_part" && grp[0] >= 2)
                && ops.iter().any(|&(n, grp)| n == "gn_bwd_dx_apply" && grp[0] >= 2),
            "{label}: expected spatial-split fwd+bwd in {ops:?}"
        );
        assert_close(&yg, &yc, 1e-4, 1e-4, &format!("{label} fwd"));
        assert_close(&dxg, &dxc, dx_atol, 1e-4, &format!("{label} dx"));
    }

    // 2. Constant large inputs (`x_i = 1e14` and `2^47 ≈ 1.41e14`) with `eps = 3e-7`:
    //    `es = ldexp(sqrt(3e-7), -64)` squares into F32 subnormals (~8.8e-46 -> 1.4e-45, ~20.7% rstd error)
    //    unless `target_shift < 0 && m2 == 0` uses `1.0 / eps_sqrt`.
    {
        let w = Tensor::from_slice(&[1.5f32], [1]).unwrap();
        let b = Tensor::from_slice(&[-0.25f32], [1]).unwrap();
        let go = randn(&[1, 1, 1, m], 1502);
        let eps = 3e-7f32;

        // Exact power-of-2 `2^47 ≈ 1.407e14` triggers `shift = -64` and avoids F32 mean drift in CPU fallback.
        let x_p2 = Tensor::from_vec(vec![(1u64 << 47) as f32; m], [1, 1, 1, m]).unwrap();
        let (xc, wc, bc) =
            (x_p2.detach().requires_grad_(), w.detach().requires_grad_(), b.detach().requires_grad_());
        let yc = xc.group_norm(1, Some(&wc), Some(&bc), eps).unwrap();
        let gc = yc.backward_with(&go).unwrap();

        let (xg, wg, bg) = (
            x_p2.to_device(dev).unwrap().detach().requires_grad_(),
            w.to_device(dev).unwrap().detach().requires_grad_(),
            b.to_device(dev).unwrap().detach().requires_grad_(),
        );
        let go_g = go.to_device(dev).unwrap();
        let ((yg, gg), ops) = trace_names(&ctx, || {
            let y = xg.group_norm(1, Some(&wg), Some(&bg), eps).unwrap();
            let gr = y.backward_with(&go_g).unwrap();
            (y, gr)
        });
        assert!(ops.iter().any(|&(n, grp)| n == "gn_stats_part" && grp[0] >= 2), "{ops:?}");
        assert_close(&yg, &yc, 1e-4, 1e-4, "const 2^47 eps=3e-7 fwd");
        assert_close(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), 1e-1, 1e-4, "const 2^47 eps=3e-7 dx");
        assert_close(gg.get(&wg).unwrap(), gc.get(&wc).unwrap(), 1e-4, 1e-4, "const 2^47 eps=3e-7 dw");
        assert_close(gg.get(&bg).unwrap(), gc.get(&bc).unwrap(), 1e-2, 1e-4, "const 2^47 eps=3e-7 db");

        // Exact `1e14` constant input verified against exact analytical f64 (`y = b`, `dx = (w*g - mean(w*g)) / sqrt(eps)`).
        let x_1e14 = Tensor::from_vec(vec![1e14f32; m], [1, 1, 1, m]).unwrap();
        let xg = x_1e14.to_device(dev).unwrap().detach().requires_grad_();
        let wg = w.to_device(dev).unwrap().detach().requires_grad_();
        let bg = b.to_device(dev).unwrap().detach().requires_grad_();
        let ((yg, gg), ops) = trace_names(&ctx, || {
            let y = xg.group_norm(1, Some(&wg), Some(&bg), eps).unwrap();
            let gr = y.backward_with(&go_g).unwrap();
            (y, gr)
        });
        assert!(ops.iter().any(|&(n, grp)| n == "gn_stats_part" && grp[0] >= 2), "{ops:?}");
        let go_v = go.to_vec::<f32>().unwrap();
        let mean_gw = go_v.iter().map(|&v| 1.5f64 * v as f64).sum::<f64>() / m as f64;
        let inv_sqrt_eps = 1.0f64 / (eps as f64).sqrt();
        let want_y = Tensor::from_vec(vec![-0.25f32; m], [1, 1, 1, m]).unwrap();
        let want_dx = Tensor::from_vec(
            go_v.iter().map(|&v| ((1.5f64 * v as f64 - mean_gw) * inv_sqrt_eps) as f32).collect(),
            [1, 1, 1, m],
        )
        .unwrap();
        assert_close(&yg, &want_y, 1e-4, 1e-4, "const 1e14 eps=3e-7 fwd");
        assert_close(gg.get(&xg).unwrap(), &want_dx, 1e-1, 1e-4, "const 1e14 eps=3e-7 dx");
    }
}

#[test]
fn spatial_split_forward_plans_replay_bit_identical() {
    let Some((_guard, ctx, dev)) = gpu_dev() else { return };
    let _ng = folo_core::no_grad();

    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dtypes {
        let lift = |t: &Tensor| t.to_device(dev).unwrap().to_dtype(dt).unwrap();
        let x = lift(&randn(&[1, 32, 128, 64], 1201));
        let w = lift(&randn(&[32], 1202).add_scalar(1.0).unwrap());
        let b = lift(&randn(&[32], 1203));
        let proj = lift(&randn(&[1, 64], 1204).mul_scalar(0.25).unwrap());

        let plans = ForwardPlans::new();
        plans.set_enabled(true);
        let mut outs = Vec::new();
        for _ in 0..4 {
            let res = plans
                .run_many(
                    &[if dt == DType::F16 { 2 } else { 1 }],
                    &[&x, &proj],
                    &|visit: &mut dyn FnMut(&Tensor)| {
                        visit(&w);
                        visit(&b);
                    },
                    |ins| -> folo_core::Result<Vec<Tensor>> {
                        let fs = ins[1].narrow(1, 0, 32)?;
                        let fb = ins[1].narrow(1, 32, 32)?;
                        let y1 = ins[0].group_norm_film_act(
                            8,
                            Some(&w),
                            Some(&b),
                            Some(&fs),
                            Some(&fb),
                            1e-5,
                            NormAct::Silu,
                        )?;
                        let y2 = y1.group_norm_act(8, Some(&w), Some(&b), 1e-5, NormAct::Gelu)?;
                        Ok(vec![y2])
                    },
                )
                .unwrap();
            outs.push(res[0].to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap());
        }
        assert!(
            plans.replays() >= 2,
            "dt={dt:?}: expected ForwardPlans replays >= 2, got {}, refusal={:?}",
            plans.replays(),
            plans.refusal()
        );
        assert!(plans.refusal().is_none(), "dt={dt:?}: unexpected plan refusal={:?}", plans.refusal());
        assert_eq!(outs[0], outs[3], "dt={dt:?}: ForwardPlans replay must be bit-identical");
    }

    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
