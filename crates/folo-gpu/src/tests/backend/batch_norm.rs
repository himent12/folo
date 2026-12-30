//! Train-mode `BatchNorm2d` + fused activation parity tests across all dispatch tiers, zero-copy channel-slice
//! views, subgroup vs portable fallbacks, `F32`/`F16`, and central finite-difference gradient checks.

use folo_core::backend::{Backend, UnaryOp, View};
use folo_core::{DType, Layout, Shape, Tensor, no_grad};

use super::fixtures::{FreshCtx, assert_registered, dev, f16_round, force_no_subgroups, randn};
use crate::kernels::norm::TEST_BAND_BYTES;
use crate::tests::amp::{assert_bn_close, cpu_bn_f64, run_bn, tols};
use crate::tests::{alloc_private_dev, on_dev};

fn check_fd(vals: &mut [f32], analytic: &[f32], fd_h: f32, eval: impl Fn(&[f32]) -> f32, label: &str) {
    for i in 0..vals.len() {
        let orig = vals[i];
        vals[i] = orig + fd_h;
        let lp = eval(vals);
        vals[i] = orig - fd_h;
        let lm = eval(vals);
        vals[i] = orig;
        let fd = (lp - lm) / (2.0 * fd_h);
        assert!(
            (analytic[i] - fd).abs() < 3e-3 * fd.abs().max(1.0),
            "fd {label}[{i}]: {} vs {fd}",
            analytic[i]
        );
    }
}

#[test]
fn batch_norm_tiers_strided_and_finite_diff() {
    let (dev, _ng, eps) = (dev!(), no_grad(), 1e-3f64);
    let has_f16 = folo_core::backend::computes_f16(dev);

    // 1. Dense + channel-slice (`narrow(1, ...)`) parity across every dispatch tier.
    let cases = [
        ([3, 17, 7, 11], 5, Some(UnaryOp::Silu), false, "odd small WG256 REGS4"),
        ([16, 64, 20, 20], 16, Some(UnaryOp::Silu), true, "WG512 REGS4 bwd"),
        ([8, 288, 24, 24], 32, Some(UnaryOp::Relu), false, "C>256 WG256 REGS8"),
        ([16, 32, 40, 40], 16, Some(UnaryOp::Silu), true, "streaming med C=32"),
        ([16, 64, 80, 80], 0, Some(UnaryOp::Silu), false, "streaming large C=64"),
        ([16, 16, 40, 40], 8, Some(UnaryOp::Silu), true, "3-dispatch GRID3D vec4"),
        ([4, 16, 25, 29], 4, None, true, "3-dispatch GRID3D odd tail"),
    ];
    for (idx, &(shape @ [n, c, h, w_dim], pad_c, act, test_portable, label)) in cases.iter().enumerate() {
        let s0 = 900 + idx as u64 * 4;
        let (x_p, g_p) =
            (randn(&[n, c + pad_c * 2, h, w_dim], s0), randn(&[n, c + pad_c * 2, h, w_dim], s0 + 1));
        let (w_c, b_c) = (randn(&[c], s0 + 2).add_scalar(1.0).unwrap(), randn(&[c], s0 + 3));
        let sl_c = |t: &Tensor| {
            if pad_c > 0 { t.narrow(1, pad_c, c).unwrap().contiguous().unwrap() } else { t.clone() }
        };
        let (x_sc, g_sc) = (sl_c(&x_p), sl_c(&g_p));
        let ref32 =
            cpu_bn_f64(shape, &[x_sc.clone(), g_sc.clone(), w_c.clone(), b_c.clone()], eps, act, None);
        let (w_g, b_g, x_pg, g_pg) =
            (on_dev(w_c.clone(), dev), on_dev(b_c.clone(), dev), on_dev(x_p, dev), on_dev(g_p, dev));
        let sl_g = |t: &Tensor| if pad_c > 0 { t.narrow(1, pad_c, c).unwrap() } else { t.clone() };
        let ins32 = [sl_g(&x_pg), sl_g(&g_pg), w_g.clone(), b_g.clone()];
        let stat_tol = if n * h * w_dim > 50_000 { 5e-3 } else { 2e-3 };
        let mut ts32 = tols((2e-4, 2e-4), (3e-4, 3e-4), (stat_tol, stat_tol), (0.0, 0.0));
        ts32[3] = (5e-4, 5e-4);
        for &portable in if test_portable { &[false, true][..] } else { &[false][..] } {
            let (_fg, tag) =
                (force_no_subgroups(portable), format!("bn {label} strided={} p={portable}", pad_c > 0));
            assert_bn_close(
                &run_bn(&ins32, DType::F32, eps, act, None),
                &ref32,
                DType::F32,
                DType::F32,
                &ts32,
                &tag,
            );
            if has_f16 && !portable && label != "C>256 WG256 REGS8" {
                let ref16 = cpu_bn_f64(
                    shape,
                    &[f16_round(&x_sc), f16_round(&g_sc), w_c.clone(), b_c.clone()],
                    eps,
                    act,
                    None,
                );
                let ins16 = [
                    sl_g(&x_pg.to_dtype(DType::F16).unwrap()),
                    sl_g(&g_pg.to_dtype(DType::F16).unwrap()),
                    w_g.clone(),
                    b_g.clone(),
                ];
                let mut ts16 = tols((5e-4, 5e-4), (4e-3, 4e-3), (stat_tol, stat_tol), (0.0, 0.0));
                ts16[3] = (5e-3, 5e-3);
                assert_bn_close(
                    &run_bn(&ins16, DType::F16, eps, act, None),
                    &ref16,
                    DType::F16,
                    DType::F32,
                    &ts16,
                    &format!("{tag} f16"),
                );
            }
        }
    }

    // 2. Trace check on a fresh context: channel-slice views across all 3 tiers run zero-copy.
    let f = FreshCtx::new(dev);
    let mbwd: &[&str] = &["bn_bwd_reduce", "bn_bwd_finalize", "bn_bwd_dx"];
    let fbwd: &[&str] = if f.ctx.caps().max_storage_buffers >= 9 { &["bn_fused_bwd"] } else { mbwd };
    for ([n, c_parent, c_off, c, h, w_dim], exp_fwd, exp_bwd) in [
        ([8usize, 64, 16, 32, 8, 8], &["bn_fused_fwd"][..], fbwd),
        ([16, 64, 16, 32, 40, 40], &["bn_fused_fwd"][..], fbwd),
        ([16, 32, 8, 16, 40, 40], &["bn_stats", "bn_finalize", "bn_apply"][..], mbwd),
    ] {
        let hw = h * w_dim;
        let parent = f.backend.full(dev, DType::F32, n * c_parent * hw, 1.0).unwrap();
        let l_slice =
            Layout::new(Shape::new(&[n, c, h, w_dim]), vec![c_parent * hw, hw, w_dim, 1].into(), c_off * hw);
        let ((_, lc, w), b) =
            (f.full(&[c], DType::F32, 1.0), f.backend.full(dev, DType::F32, c, 0.0).unwrap());
        let (vs, vw, vb) = (View::new(&parent, &l_slice), View::new(&w, &lc), View::new(&b, &lc));
        let (_, mean, inv) = f.assert_ops(exp_fwd, || {
            f.backend.batch_norm_act(vs, vw, vb, eps as f32, Some(UnaryOp::Silu), None).unwrap()
        });
        f.assert_ops(exp_bwd, || {
            f.backend
                .batch_norm_act_backward(
                    vs,
                    vs,
                    vw,
                    vb,
                    View::new(&mean, &lc),
                    View::new(&inv, &lc),
                    Some(UnaryOp::Silu),
                )
                .unwrap()
        });
    }
    f.assert_registered();

    // 3. Central finite-difference gradient check on GPU (SiLU, ReLU, Identity; channel-sliced views).
    let eval_loss = |x_v: &[f32], w_v: &[f32], b_v: &[f32], g_v: &[f32], shape: [usize; 4], act| -> f32 {
        let (xt, wt, bt) = (
            on_dev(Tensor::from_slice(x_v, shape).unwrap(), dev),
            on_dev(Tensor::from_slice(w_v, [shape[1]]).unwrap(), dev),
            on_dev(Tensor::from_slice(b_v, [shape[1]]).unwrap(), dev),
        );
        xt.batch_norm_act_train(&wt, &bt, eps, act, None)
            .unwrap()
            .unwrap()
            .y
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(g_v)
            .map(|(&yi, &gi)| yi * gi)
            .sum()
    };
    for (act_idx, act) in [None, Some(UnaryOp::Silu), Some(UnaryOp::Relu)].into_iter().enumerate() {
        let shape @ [n, c, h, w_dim] = [2usize, 3, 2, 3];
        let x_vec: Vec<f32> = randn(&shape, 950 + act_idx as u64)
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(|v| if v.abs() < 0.25 { v.signum() * 0.5 + 0.3 } else { v })
            .collect();
        let g_vec = randn(&shape, 960 + act_idx as u64).to_vec::<f32>().unwrap();
        let w_vec = randn(&[c], 970 + act_idx as u64).add_scalar(1.2).unwrap().to_vec::<f32>().unwrap();
        let b_vec = randn(&[c], 980 + act_idx as u64).add_scalar(0.4).unwrap().to_vec::<f32>().unwrap();
        let pad_slice = |src: &[f32], fill: f32| {
            let mut pad = vec![fill; n * (c + 2) * h * w_dim];
            for bi in 0..n {
                for ch in 0..c {
                    let dst = (bi * (c + 2) + ch + 1) * h * w_dim;
                    pad[dst..dst + h * w_dim].copy_from_slice(&src[(bi * c + ch) * h * w_dim..][..h * w_dim]);
                }
            }
            on_dev(Tensor::from_vec(pad, [n, c + 2, h, w_dim]).unwrap(), dev).narrow(1, 1, c).unwrap()
        };
        let ins = [
            pad_slice(&x_vec, 99.0),
            pad_slice(&g_vec, -77.0),
            on_dev(Tensor::from_slice(&w_vec, [c]).unwrap(), dev),
            on_dev(Tensor::from_slice(&b_vec, [c]).unwrap(), dev),
        ];
        let ([_, _, _, dx_t, dw_t, db_t], _) = run_bn(&ins, DType::F32, eps, act, None);
        check_fd(
            &mut x_vec.clone(),
            &dx_t.to_vec::<f32>().unwrap(),
            1e-3,
            |m| eval_loss(m, &w_vec, &b_vec, &g_vec, shape, act),
            "dx",
        );
        check_fd(
            &mut w_vec.clone(),
            &dw_t.to_vec::<f32>().unwrap(),
            1e-3,
            |m| eval_loss(&x_vec, m, &b_vec, &g_vec, shape, act),
            "dw",
        );
        check_fd(
            &mut b_vec.clone(),
            &db_t.to_vec::<f32>().unwrap(),
            1e-3,
            |m| eval_loss(&x_vec, &w_vec, m, &g_vec, shape, act),
            "db",
        );
    }
    assert_registered(&crate::GpuContext::shared().unwrap());
}

/// Bands channels until dropped as if the cache held `bytes`.
struct SmallCache(Option<usize>);
impl SmallCache {
    fn new(bytes: usize) -> Self {
        Self(TEST_BAND_BYTES.replace(Some(bytes)))
    }
}
impl Drop for SmallCache {
    fn drop(&mut self) {
        TEST_BAND_BYTES.set(self.0);
    }
}

#[test]
fn batch_norm_bands_match_the_reference() {
    // A context of its own: other tests record traces of the shared one and reuse its idle buffers.
    let Some((ctx, dev)) = alloc_private_dev() else { return };
    let (_ng, eps) = (no_grad(), 1e-3f64);
    let f = FreshCtx { backend: crate::GpuBackend::new(ctx.clone(), dev), ctx, dev };
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    // `(shape, channels before and after the slice, activation, channels per forward / backward band in f32)`.
    // The forward of the 64-channel case stays on the streaming tier; the last band of most cases is short.
    let cases = [
        ([4usize, 20, 40, 40], 0usize, Some(UnaryOp::Silu), 3usize),
        ([8, 64, 40, 40], 8, Some(UnaryOp::Silu), 24),
        ([4, 16, 25, 29], 4, Some(UnaryOp::Relu), 5),
        ([2, 5, 16, 200], 0, None, 1),
        ([3, 7, 37, 41], 2, Some(UnaryOp::Silu), 4),
    ];
    for (idx, &(shape @ [n, c, h, w], pad, act, per_band)) in cases.iter().enumerate() {
        let s0 = 1300 + idx as u64 * 4;
        let wide = |s| randn(&[n, c + 2 * pad, h, w], s);
        let (x, g) = (wide(s0).mul_scalar(1.5).unwrap().add_scalar(0.7).unwrap(), wide(s0 + 1));
        let (wt, bias) = (randn(&[c], s0 + 2).add_scalar(1.0).unwrap(), randn(&[c], s0 + 3));
        let slice = |t: &Tensor| t.narrow(1, pad, c).unwrap();
        for (&dt, portable) in dtypes.iter().flat_map(|d| [(d, false), (d, true)]) {
            let label = format!("bn bands {shape:?} pad {pad} {dt:?} portable={portable}");
            let round = |t: &Tensor| if dt == DType::F16 { f16_round(t) } else { t.clone() };
            let init = (0.25f32, 0.75f32, 0.1f64);
            let host = |t: &Tensor| round(&slice(t).contiguous().unwrap());
            let want =
                cpu_bn_f64(shape, &[host(&x), host(&g), wt.clone(), bias.clone()], eps, act, Some(init));
            let gpu = |t: &Tensor| slice(&on_dev(t.clone(), dev).to_dtype(dt).unwrap());
            let ins = [gpu(&x), gpu(&g), on_dev(wt.clone(), dev), on_dev(bias.clone(), dev)];
            let run =
                (on_dev(Tensor::full([c], init.0), dev), on_dev(Tensor::full([c], init.1), dev), init.2);
            let _portable = force_no_subgroups(portable);
            let _bands = SmallCache::new(per_band * n * h * w * 2 * dt.size_in_bytes());
            let got = run_bn(&ins, dt, eps, act, Some(run));
            let ((), ops) = f.groups(|| {
                let (parent, hw) = (f.backend.full(dev, dt, n * (c + 2 * pad) * h * w, 1.0).unwrap(), h * w);
                let strides = vec![(c + 2 * pad) * hw, hw, w, 1];
                let slice = Layout::new(Shape::new(&shape), strides.into(), pad * hw);
                let ((_, lc, one), x) = (f.full(&[c], DType::F32, 1.0), View::new(&parent, &slice));
                let one = View::new(&one, &lc);
                let (_, mean, inv) = f.backend.batch_norm_act(x, one, one, eps as f32, act, None).unwrap();
                let (mean, inv) = (View::new(&mean, &lc), View::new(&inv, &lc));
                f.backend.batch_norm_act_backward(x, x, one, one, mean, inv, act).unwrap();
            });
            let count = |name: &str| ops.iter().filter(|o| o.0 == name).count();
            let bands = c.div_ceil(per_band);
            // The backward holds three operands where the forward holds two.
            let back = c.div_ceil((per_band * 2 / 3).max(1));
            let fwd = if c >= 64 { (0, 0) } else { (bands + 1, 1) };
            assert_eq!((count("bn_band_fwd"), count("bn_band_stats")), fwd, "{label}: {ops:?}");
            assert_eq!((count("bn_band_bwd"), count("bn_band_sums")), (back + 1, 1), "{label}: {ops:?}");
            let ts = if dt == DType::F16 {
                tols((5e-4, 5e-4), (4e-3, 4e-3), (5e-3, 2e-3), (5e-4, 5e-4))
            } else {
                tols((2e-4, 2e-4), (3e-4, 3e-4), (3e-3, 1e-3), (2e-4, 2e-4))
            };
            assert_bn_close(&got, &want, dt, DType::F32, &ts, &label);
        }
    }

    // The statistics survive a mean seven orders above the deviation, the largest f16 and a huge constant.
    let (c, hw) = (3usize, 16_384usize);
    let _bands = SmallCache::new(1);
    let stats = |x: Tensor| {
        let (w, b) = (on_dev(Tensor::ones([c]), dev), on_dev(Tensor::zeros([c]), dev));
        let o = x.batch_norm_act_train(&w, &b, eps, None, None).unwrap().unwrap();
        let v = |t: &Tensor| t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        (v(&o.mean), v(&o.invstd), v(&o.y))
    };
    for portable in [false, true] {
        let _portable = force_no_subgroups(portable);
        let far: Vec<f32> =
            (0..c * hw).map(|i| if i % hw < hw / 2 { 10_000_000.0 } else { 10_000_002.0 }).collect();
        let (mean, inv, y) = stats(on_dev(Tensor::from_vec(far, [1, c, 1, hw]).unwrap(), dev));
        let want = (1.0f32 + 1e-3).sqrt().recip();
        for ch in 0..c {
            assert!((mean[ch] - 10_000_001.0).abs() <= 1.0, "mean {}", mean[ch]);
            assert!((inv[ch] - want).abs() < 1e-4, "invstd {}", inv[ch]);
            assert!((y[ch * hw + hw - 1] - y[ch * hw] - 2.0 * want).abs() < 1e-3);
        }
        for (&dt, big) in dtypes.iter().zip([1e37f32, 65504.0]) {
            let x = on_dev(Tensor::full([1, c, 1, hw], big), dev).to_dtype(dt).unwrap();
            let (mean, inv, y) = stats(x);
            assert!(mean.iter().all(|&m| (m - big).abs() <= 1e-5 * big), "{dt:?} mean {mean:?}");
            assert!(inv.iter().all(|v| v.is_finite()) && y.iter().all(|v| v.is_finite()), "{dt:?} {inv:?}");
        }
        // One NaN poisons its channel's statistics, running ones included, and no other channel.
        for &dt in dtypes {
            let mut v: Vec<f32> = (0..c * hw).map(|i| (i % 7) as f32).collect();
            v[hw + 5000] = f32::NAN;
            let x = on_dev(Tensor::from_vec(v, [1, c, 1, hw]).unwrap(), dev).to_dtype(dt).unwrap();
            let [w, b, rm, rv] = [1.0f32, 0.0, 0.0, 1.0].map(|v| on_dev(Tensor::full([c], v), dev));
            let o = x.batch_norm_act_train(&w, &b, eps, None, Some((&rm, &rv, 0.1))).unwrap().unwrap();
            for (what, t) in [("mean", &o.mean), ("invstd", &o.invstd), ("rm", &rm), ("rv", &rv)] {
                let nan: Vec<bool> = t.to_vec::<f32>().unwrap().iter().map(|v| v.is_nan()).collect();
                assert_eq!(nan, [false, true, false], "{dt:?} portable={portable} {what}");
            }
        }
    }
    f.assert_registered();
}

/// The parts of a channel have different means here, which `f32` cannot tell apart at 1e7: their statistics only merge
/// to the right variance if every part measures from the same anchor.
#[test]
fn batch_norm_bands_share_an_anchor() {
    let Some((_ctx, dev)) = alloc_private_dev() else { return };
    let (_ng, eps) = (no_grad(), 1e-3f64);
    let (c, h, w) = (64usize, 256usize, 512usize);
    // 32 channels per band give 32 parts of 1,024 `vec4` units, as `[1, 128, 256, 512]` gets without the override.
    let _bands = SmallCache::new(32 * h * w * 2 * 4);
    let step = |i: usize| [0.0f32, 2.0, 0.0, 2.0, 0.0, 0.0, 2.0, 2.0][i / 1024 % 8];
    let x: Vec<f32> = (0..c * h * w).map(|i| 1e7 + step(i)).collect();
    let x = on_dev(Tensor::from_vec(x, [1, c, h, w]).unwrap(), dev);
    let (wt, b) = (on_dev(Tensor::ones([c]), dev), on_dev(Tensor::zeros([c]), dev));
    let want = (1.0f32 + 1e-3).sqrt().recip();
    for portable in [false, true] {
        let _portable = force_no_subgroups(portable);
        let o = x.batch_norm_act_train(&wt, &b, eps, None, None).unwrap().unwrap();
        let v = |t: &Tensor| t.to_vec::<f32>().unwrap();
        assert_eq!(v(&o.mean), vec![10_000_001.0; c], "portable={portable}");
        assert!(
            v(&o.invstd).iter().all(|i| (i - want).abs() < 1e-5),
            "portable={portable} {:?}",
            v(&o.invstd)
        );
        let bad = v(&o.y).into_iter().enumerate().find(|&(i, y)| (y - (step(i) - 1.0) * want).abs() > 1e-5);
        assert_eq!(bad, None, "portable={portable}");
    }
}

/// Without running statistics their two writable bindings still need a buffer each: WebGPU rejects a dispatch that
/// binds one buffer to both.
#[test]
fn batch_norm_never_aliases_a_writable_binding() {
    let (dev, _ng) = (dev!(), no_grad());
    let f = FreshCtx::new(dev);
    for (shape, band, tier) in [
        ([8usize, 32, 8, 8], None, "bn_fused_fwd"),
        ([16, 32, 40, 40], None, "bn_fused_fwd"),
        ([16, 16, 40, 40], None, "bn_finalize"),
        ([4, 20, 40, 40], Some(3 * 4 * 1600 * 2 * 4), "bn_band_stats"),
    ] {
        let _bands = band.map(SmallCache::new);
        let ((_, lx, x), (_, lc, one)) =
            (f.full(&shape, DType::F32, 1.0), f.full(&[shape[1]], DType::F32, 1.0));
        let (x, one) = (View::new(&x, &lx), View::new(&one, &lc));
        f.ctx.trace_begin();
        let (_, mean, inv) = f.backend.batch_norm_act(x, one, one, 1e-3, None, None).unwrap();
        let (mean, inv) = (View::new(&mean, &lc), View::new(&inv, &lc));
        f.backend.batch_norm_act_backward(x, x, one, one, mean, inv, None).unwrap();
        let ops = f.ctx.trace_end();
        let names: Vec<_> = ops.iter().map(|o| o.name).collect();
        assert!(names.contains(&tier), "{shape:?}: {names:?}");
        let bad: Vec<_> = ops.iter().filter(|o| o.aliases_a_write()).map(|o| o.name).collect();
        assert!(bad.is_empty(), "{shape:?}: {bad:?} bind a buffer twice for writing");
    }
}
