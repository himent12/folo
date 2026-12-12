//! Mixed-precision training ops: fused BatchNorm on f16/f32 (subgroup, portable, cached, streaming,
//! multi-chunk), f16 pooling/upsampling gradients, and `autocast` conv/matmul.

use folo_core::backend::UnaryOp;
use folo_core::{DType, Device as Dev, Tensor as T, autocast, no_grad};

use super::backend::{assert_close_t, dev, randn};
use super::{
    assert_registered, dev16, f32_v, on_dev, on16, private_gpu, q_tensor, sg_guard as norm_guard,
    trace_names, trace_with,
};

pub(crate) type Tol = (f32, f32);
pub(crate) type RunCfg = Option<(T, T, f64)>;
pub(crate) type RunInit = Option<(f32, f32, f64)>;
/// `[mean, invstd, y, dx, dw, db]` plus optional `[running_mean, running_var]`.
pub(crate) type BnOut = ([T; 6], Option<[T; 2]>);

pub(crate) fn tols(st: Tol, yd: Tol, gr: Tol, rn: Tol) -> [Tol; 8] {
    [st, st, yd, yd, gr, gr, rn, rn]
}
pub(crate) fn run_bn(ins: &[T; 4], dt: DType, eps: f64, act: Option<UnaryOp>, run: RunCfg) -> BnOut {
    let (x, g) = (ins[0].to_dtype(dt).unwrap(), ins[1].to_dtype(dt).unwrap());
    let r = run.as_ref().map(|(rm, rv, m)| (rm, rv, *m));
    let o = x.batch_norm_act_train(&ins[2], &ins[3], eps, act, r).unwrap().expect("kernels");
    let b = x.batch_norm_act_train_backward(&g, &ins[2], &ins[3], &o.mean, &o.invstd, act).unwrap().unwrap();
    ([o.mean, o.invstd, o.y, b.0, b.1, b.2], run.map(|(rm, rv, _)| [rm, rv]))
}
fn bn_plain(dev: Dev, x: &T, c: usize, eps: f64, run: Option<(&T, &T, f64)>) -> [Vec<f32>; 3] {
    let (w, b) = (on_dev(T::ones([c]), dev), on_dev(T::zeros([c]), dev));
    let o = x.batch_norm_act_train(&w, &b, eps, None, run).unwrap().unwrap();
    [f32_v(&o.mean), f32_v(&o.invstd), f32_v(&o.y)]
}
fn bn_inputs(shape: [usize; 4], s0: u64, scale: f32, shift: f32, quant: bool) -> [T; 4] {
    let mut x = randn(&shape, s0).mul_scalar(scale).unwrap().add_scalar(shift).unwrap();
    let mut g = randn(&shape, s0 + 1);
    if quant {
        (x, g) = (q_tensor(&x), q_tensor(&g));
    }
    [x, g, randn(&[shape[1]], s0 + 2).add_scalar(1.0).unwrap(), randn(&[shape[1]], s0 + 3)]
}

/// Independent f64 CPU reference for train-mode BatchNorm + optional activation + running stats.
pub(crate) fn cpu_bn_f64(
    shape: [usize; 4],
    ins: &[T; 4],
    eps: f64,
    act: Option<UnaryOp>,
    run: RunInit,
) -> BnOut {
    let ([n, c, h, w_dim], [xv, gv, wv, bv]) = (shape, ins.each_ref().map(|t| t.to_vec::<f32>().unwrap()));
    let (hw, m) = (h * w_dim, (n * h * w_dim) as f64);
    let (mut mv, mut iv, mut dwv, mut dbv) = (vec![0.0; c], vec![0.0; c], vec![0.0; c], vec![0.0; c]);
    let (mut yv, mut dxv, mut dzb) = (vec![0.0; xv.len()], vec![0.0; xv.len()], vec![0.0f64; n * hw]);
    let (mut rmv, mut rvv) = run.map_or((Vec::new(), Vec::new()), |(r0, v0, _)| (vec![r0; c], vec![v0; c]));
    for ch in 0..c {
        let idxs: Vec<usize> = (0..n).flat_map(|bi| (0..hw).map(move |j| (bi * c + ch) * hw + j)).collect();
        let mean = idxs.iter().map(|&i| xv[i] as f64).sum::<f64>() / m;
        let var_b = idxs.iter().map(|&i| (xv[i] as f64 - mean).powi(2)).sum::<f64>() / m;
        let inv = 1.0 / (var_b + eps).sqrt();
        (mv[ch], iv[ch]) = (mean as f32, inv as f32);
        if let Some((_, _, mom)) = run {
            let unbias = if n * hw > 1 { m / (m - 1.0) } else { 1.0 };
            rmv[ch] = (rmv[ch] as f64 * (1.0 - mom) + mom * mean) as f32;
            rvv[ch] = (rvv[ch] as f64 * (1.0 - mom) + mom * unbias * var_b) as f32;
        }
        let ((wc, bc), mut db, mut dw) = ((wv[ch] as f64, bv[ch] as f64), 0.0, 0.0);
        for (k, &i) in idxs.iter().enumerate() {
            let (xh, z) = ((xv[i] as f64 - mean) * inv, (xv[i] as f64 - mean) * inv * wc + bc);
            let (y, da) = match act {
                None => (z, 1.0),
                Some(UnaryOp::Relu) => (z.max(0.0), if z > 0.0 { 1.0 } else { 0.0 }),
                Some(UnaryOp::Silu) => {
                    let s = 1.0 / (1.0 + (-z).exp());
                    (z * s, s * (1.0 + z * (1.0 - s)))
                }
                _ => unreachable!(),
            };
            let dz = gv[i] as f64 * da;
            (yv[i], dzb[k], db, dw) = (y as f32, dz, db + dz, dw + dz * xh);
        }
        (dbv[ch], dwv[ch]) = (db as f32, dw as f32);
        for (k, &i) in idxs.iter().enumerate() {
            let xh = (xv[i] as f64 - mean) * inv;
            dxv[i] = (wc * inv * (dzb[k] - db / m - xh * dw / m)) as f32;
        }
    }
    let mk = |v| T::from_vec(v, [c]).unwrap();
    let (y, dx) = (T::from_vec(yv, shape).unwrap(), T::from_vec(dxv, shape).unwrap());
    ([mk(mv), mk(iv), y, dx, mk(dwv), mk(dbv)], run.map(|_| [mk(rmv), mk(rvv)]))
}

#[track_caller]
pub(crate) fn assert_bn_close(
    got: &BnOut,
    want: &BnOut,
    got_dt: DType,
    want_dt: DType,
    ts: &[Tol],
    tag: &str,
) {
    for (i, (g, w)) in got.0.iter().zip(&want.0).enumerate() {
        let (eg, ew) = if i == 2 || i == 3 { (got_dt, want_dt) } else { (DType::F32, DType::F32) };
        assert_eq!((g.dtype(), w.dtype()), (eg, ew), "{tag}[{i}] dtype");
        if eg != ew {
            assert_close_t(
                &g.to_dtype(DType::F32).unwrap(),
                &w.to_dtype(DType::F32).unwrap(),
                ts[i].0,
                ts[i].1,
                tag,
            );
        } else {
            assert_close_t(g, w, ts[i].0, ts[i].1, tag);
        }
    }
    if let (Some(g), Some(w)) = (&got.1, &want.1) {
        for i in 0..2 {
            assert_eq!((g[i].dtype(), w[i].dtype()), (DType::F32, DType::F32), "{tag} running[{i}] dtype");
            assert_close_t(&g[i], &w[i], ts[6 + i].0, ts[6 + i].1, tag);
        }
    }
}

type BnSpec = ([usize; 4], Option<UnaryOp>);
type BnCfg = (u64, f32, f32, RunInit);
fn check_bn(
    dev: Dev,
    (s, act): BnSpec,
    (s0, sc, sh, ri): BnCfg,
    ts: &[Tol],
    fbs: &[bool],
) -> ([T; 4], BnOut) {
    let ins_c = bn_inputs(s, s0, sc, sh, false);
    let (want, ins, mut last) = (cpu_bn_f64(s, &ins_c, 1e-3, act, ri), ins_c.map(|t| on_dev(t, dev)), None);
    for &fb in fbs {
        let _g = norm_guard(fb);
        let run = ri.map(|(r, v, m)| (on_dev(T::full([s[1]], r), dev), on_dev(T::full([s[1]], v), dev), m));
        let got = run_bn(&ins, DType::F32, 1e-3, act, run);
        assert_bn_close(&got, &want, DType::F32, DType::F32, ts, &format!("bn {s:?} fb={fb}"));
        last = Some(got);
    }
    (ins, last.unwrap())
}

#[test]
fn batch_norm_on_f16_data_matches_f32() {
    let (dev, _g) = (dev16!(), no_grad());
    let ts = tols((1e-5, 1e-5), (2e-3, 2e-3), (1e-4, 1e-4), (1e-6, 1e-5));
    let cases =
        [([4, 6, 9, 11], Some(UnaryOp::Silu)), ([2, 5, 8, 8], None), ([3, 4, 4, 4], Some(UnaryOp::Relu))];
    for (shape, act) in cases {
        let ins = bn_inputs(shape, 1, 3.0, 0.5, true).map(|t| on_dev(t, dev));
        let mk = || Some((on_dev(T::zeros([shape[1]]), dev), on_dev(T::ones([shape[1]]), dev), 0.03));
        let (o16, o32) =
            (run_bn(&ins, DType::F16, 1e-3, act, mk()), run_bn(&ins, DType::F32, 1e-3, act, mk()));
        assert_bn_close(&o16, &o32, DType::F16, DType::F32, &ts, &format!("{shape:?} {act:?}"));
    }
}

#[test]
fn pooling_and_upsampling_gradients_in_f16() {
    let dev = dev16!();
    let qd = |s: &[usize], seed| on_dev(q_tensor(&randn(s, seed)), dev);
    let x = qd(&[2, 3, 9, 10], 5);
    let gs = [qd(&[2, 3, 9, 10], 6), qd(&[2, 3, 5, 5], 60), qd(&[2, 3, 18, 30], 7), qd(&[2, 3, 18, 20], 61)];
    let grads = |dt: DType| {
        let xl = x.to_dtype(dt).unwrap().detach().requires_grad_();
        let outs = [
            xl.max_pool2d(5, 1, 2).unwrap(),
            xl.avg_pool2d(3, 2, 1).unwrap(),
            xl.upsample_nearest2d_hw([2, 3]).unwrap(),
            xl.upsample_nearest2d(2).unwrap(),
        ];
        assert_eq!((outs[1].dtype(), outs[3].dtype()), (dt, dt));
        let terms =
            outs.iter().zip(&gs).map(|(o, g)| o.mul(&g.to_dtype(dt).unwrap()).unwrap().sum_all().unwrap());
        let gx =
            terms.reduce(|a, b| a.add(&b).unwrap()).unwrap().backward().unwrap().get(&xl).unwrap().clone();
        assert_eq!(gx.dtype(), dt);
        gx.to_dtype(DType::F32).unwrap()
    };
    assert_close_t(&grads(DType::F16), &grads(DType::F32), 2e-3, 2e-3, "max/avg/upsample f16 grad");
}

#[test]
fn autocast_conv_and_matmul_train_f32_leaves() {
    let dev = dev16!();
    let qd = |t: T| on_dev(q_tensor(&t), dev);
    let base = [
        qd(randn(&[2, 8, 12, 12], 8)),
        qd(randn(&[16, 8, 3, 3], 9).mul_scalar(0.2).unwrap()),
        qd(randn(&[16], 10)),
        qd(randn(&[16, 16], 11).mul_scalar(0.1).unwrap()),
    ];
    let run = |amp: bool| {
        let l = base.each_ref().map(|t| t.detach().requires_grad_());
        let y = {
            let _a = amp.then(autocast);
            let y = l[0].conv2d(&l[1], Some(&l[2]), 2, 1, 1, 1).unwrap();
            assert_eq!(y.dtype(), if amp { DType::F16 } else { DType::F32 });
            y.reshape([2, 16, 36]).unwrap().transpose(1, 2).unwrap().matmul(&l[3]).unwrap()
        };
        let gr = y.to_dtype(DType::F32).unwrap().square().unwrap().sum_all().unwrap().backward().unwrap();
        let out: Vec<T> = l.iter().map(|t| gr.get(t).unwrap().clone()).collect();
        assert!(out.iter().all(|g| g.dtype() == DType::F32));
        (y.to_dtype(DType::F32).unwrap(), out)
    };
    let ((y16, g16), (y32, g32)) = (run(true), run(false));
    assert_close_t(&y16, &y32, 1e-2, 1e-2, "autocast forward");
    for (name, (a, b)) in ["x", "weight", "bias", "matmul rhs"].iter().zip(g16.iter().zip(&g32)) {
        let scale = b.abs().unwrap().max_all().unwrap().item::<f32>().unwrap();
        assert_close_t(a, b, 1e-2 * scale, 2e-2, name);
    }
    assert_eq!(base[0].conv2d(&base[1], Some(&base[2]), 1, 1, 1, 1).unwrap().dtype(), DType::F32);
    let _a = autocast();
    let (cx, cw) = (randn(&[1, 2, 5, 5], 12), randn(&[3, 2, 3, 3], 13));
    assert_eq!(cx.conv2d(&cw, None, 1, 1, 1, 1).unwrap().dtype(), DType::F32);
}

#[test]
fn batch_norm_subgroups_and_portable_fallback_agree() {
    let (dev, _g) = (dev16!(), no_grad());
    let mut sg_ts = tols((1e-4, 1e-4), (2e-3, 2e-3), (2e-3, 2e-3), (0.0, 0.0));
    (sg_ts[0], sg_ts[4]) = ((1e-4, 1e-5), (2e-3, 1e-3));
    let cases = [
        ([4, 16, 20, 20], Some(UnaryOp::Silu), 500.0f32),
        ([3, 8, 9, 11], Some(UnaryOp::Silu), 120.0),
        ([2, 12, 8, 8], Some(UnaryOp::Relu), -300.0),
        ([2, 8, 16, 16], None, 0.0),
    ];
    for (shape, act, shift) in cases {
        let ins = bn_inputs(shape, 41, 1.0, shift, true).map(|t| on_dev(t, dev));
        for dt in [DType::F32, DType::F16] {
            let go = |fb| {
                let _g = norm_guard(fb);
                run_bn(&ins, dt, 1e-3, act, None)
            };
            assert_bn_close(&go(false), &go(true), dt, dt, &sg_ts, "sg/fb");
        }
    }

    let mut spike = vec![0.0f32; 2048];
    let mut outlier: Vec<f32> = (0..1024).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
    (spike[0], outlier[0]) = (1e19, 1e5);
    for vals in [spike, vec![1e37f32; 1024], outlier] {
        let n = vals.len();
        let mr = vals.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        let vr = vals.iter().map(|&v| (v as f64 - mr).powi(2)).sum::<f64>() / n as f64;
        let ir = (vr + 1e-5).sqrt().recip() as f32;
        let x = on_dev(T::from_vec(vals, [1, 1, 1, n]).unwrap(), dev);
        for fb in [false, true] {
            let _g = norm_guard(fb);
            let [mv, iv, _] = bn_plain(dev, &x, 1, 1e-5, None);
            assert!(mv[0].is_finite() && (mv[0] - mr as f32).abs() <= 1e-4 * (mr.abs() as f32).max(1.0));
            assert!(iv[0].is_finite() && iv[0] > 0.0 && (iv[0] - ir).abs() <= 1e-3 * ir);
        }
    }
    let exp_inv = (1e-5f64).sqrt().recip() as f32;
    for (dt, val) in [(DType::F16, 65504.0f32), (DType::F32, 1e37f32)] {
        let x = on_dev(T::from_vec(vec![val; 3], [1, 1, 1, 3]).unwrap(), dev).to_dtype(dt).unwrap();
        for fb in [false, true] {
            let _g = norm_guard(fb);
            let [mv, iv, yv] = bn_plain(dev, &x, 1, 1e-5, None);
            assert!(mv[0] == val && (iv[0] - exp_inv).abs() <= 1e-3 * exp_inv);
            assert!(yv.iter().all(|&v| v.abs() < 1e-4));
        }
    }

    let ins = bn_inputs([4, 2, 64, 320], 51, 1.0, 25.0, false).map(|t| on_dev(t, dev));
    let run_mc = |fb| {
        let _g = norm_guard(fb);
        let rm = on_dev(T::from_slice(&[1.0f32, -2.0], [2]).unwrap(), dev);
        let rv = on_dev(T::from_slice(&[0.5f32, 1.5], [2]).unwrap(), dev);
        run_bn(&ins, DType::F32, 1e-3, Some(UnaryOp::Silu), Some((rm, rv, 0.03)))
    };
    let mut mc_ts = tols((1e-4, 1e-4), (1e-4, 1e-4), (1e-3, 1e-4), (1e-4, 1e-4));
    (mc_ts[0], mc_ts[6]) = ((1e-4, 1e-5), (1e-4, 1e-5));
    assert_bn_close(&run_mc(false), &run_mc(true), DType::F32, DType::F32, &mc_ts, "bn multi-chunk");
}

#[test]
fn batch_norm_fused_single_dispatch_parity_and_trace() {
    use folo_core::backend::{Backend, RunningUpdate, View};
    use folo_core::{Layout, Shape};

    let (dev, _g) = (dev!(), no_grad());
    let ctx = crate::context_for(dev).unwrap();
    let mut ts = tols((1e-4, 1e-4), (5e-4, 2e-4), (2e-3, 5e-4), (1e-4, 1e-4));
    (ts[1], ts[7]) = ((2e-4, 1e-4), (2e-4, 1e-4));
    let cases = [
        ([4, 32, 8, 8], Some(UnaryOp::Silu), true),
        ([16, 32, 16, 16], Some(UnaryOp::Relu), true),
        ([16, 32, 20, 20], Some(UnaryOp::Silu), false),
        ([32, 32, 16, 16], None, true),
        ([4, 37, 7, 9], Some(UnaryOp::Silu), true),
        ([4, 32, 21, 21], Some(UnaryOp::Silu), true),
        ([3, 1, 1, 2049], Some(UnaryOp::Silu), false),
        ([1, 3, 1, 1], Some(UnaryOp::Silu), true),
    ];
    for (shape, act, with_run) in cases {
        let (s0, ri) = (100 + (shape[1] + shape[2] * shape[3]) as u64, with_run.then_some((0.25, 0.75, 0.1)));
        check_bn(dev, (shape, act), (s0, 1.0, 0.0, ri), &ts, &[false, true]);
    }
    if ctx.caps().shader_f16 {
        let f_ts = tols((1e-4, 1e-4), (3e-3, 3e-3), (2e-3, 1e-3), (0.0, 0.0));
        for shape in [[16usize, 32, 20, 20], [4, 32, 9, 11]] {
            let ins = bn_inputs(shape, 501, 1.0, 0.0, true).map(|t| on_dev(t, dev));
            let o32 = run_bn(&ins, DType::F32, 1e-3, Some(UnaryOp::Silu), None);
            let o16 = run_bn(&ins, DType::F16, 1e-3, Some(UnaryOp::Silu), None);
            assert_bn_close(&o16, &o32, DType::F16, DType::F32, &f_ts, "f16 fused");
        }
    }

    let (c, hw) = (32usize, 8192usize);
    let mut data = vec![0.0f32; c * hw];
    for ch in 0..c {
        for (blk, &delta) in [-1.0f32, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0].iter().enumerate() {
            let d = if ch == 1 { if blk == 0 { -1.0 } else { 1.0 } } else { delta };
            data[ch * hw + blk * 1024..ch * hw + (blk + 1) * 1024].fill(10_000_000.0 + d);
        }
    }
    let [mv, iv, yv] = bn_plain(dev, &on_dev(T::from_vec(data, [1, c, 1, hw]).unwrap(), dev), c, 1e-3, None);
    let (wi0, wi1) = (1.0f32 / (1.001f32).sqrt(), 1.0f32 / (0.4385f32).sqrt());
    assert!(mv[0] == 10_000_000.0 && (iv[0] - wi0).abs() < 1e-6);
    assert!((yv[0] + wi0).abs() < 1e-5 && (iv[1] - wi1).abs() < 1e-5);

    let fresh = private_gpu!();
    let backend = crate::GpuBackend::new(fresh.clone(), dev);
    let mbwd: &[&str] = &["bn_bwd_reduce", "bn_bwd_finalize", "bn_bwd_dx"];
    let fbwd: &[&str] = if fresh.caps().max_storage_buffers >= 9 { &["bn_fused_bwd"] } else { mbwd };
    let (ffwd, mfwd): (&[&str], &[&str]) = (&["bn_fused_fwd"], &["bn_stats", "bn_finalize", "bn_apply"]);
    let trace_cases: &[([usize; 4], bool)] = &[
        ([4, 32, 8, 8], true),
        ([16, 32, 20, 20], true),
        ([16, 64, 40, 40], true),
        ([16, 32, 40, 40], true),
        ([16, 64, 80, 80], true),
        ([16, 16, 40, 40], false),
        ([16, 32, 80, 80], false),
    ];
    for &(dims, fused) in trace_cases {
        let (ef, eb) = if fused { (ffwd, fbwd) } else { (mfwd, mbwd) };
        let (s, c) = (Shape::new(&dims), dims[1]);
        let (lx, lc) = (Layout::contiguous(s.clone()), Layout::contiguous(Shape::new(&[c])));
        let full = |n, v| backend.full(dev, DType::F32, n, v).unwrap();
        let (x, g, w, b) = (full(s.numel(), 1.0), full(s.numel(), 0.5), full(c, 1.0), full(c, 0.0));
        let (mut rm, mut rv) = (full(c, 0.0), full(c, 1.0));
        let (vx, vg) = (View::new(&x, &lx), View::new(&g, &lx));
        let (vw, vb) = (View::new(&w, &lc), View::new(&b, &lc));
        let ru = Some(RunningUpdate { mean: &mut rm, var: &mut rv, momentum: 0.03 });
        let f_fwd = || backend.batch_norm_act(vx, vw, vb, 1e-3, Some(UnaryOp::Silu), ru).unwrap();
        let ((_, mean, inv), nf) = trace_with(&fresh, f_fwd);
        assert_eq!(nf, ef);
        let (vm, vi) = (View::new(&mean, &lc), View::new(&inv, &lc));
        let f_bwd =
            || _ = backend.batch_norm_act_backward(vx, vg, vw, vb, vm, vi, Some(UnaryOp::Silu)).unwrap();
        assert_eq!(trace_names(&fresh, f_bwd), eb);
    }
    assert_registered(&fresh);
}

#[test]
fn batch_norm_streaming_fused_matches_cpu_f32_and_f16() {
    let (dev, _g) = (dev!(), no_grad());
    let has_f16 = folo_core::backend::computes_f16(dev);
    let mut s_ts = tols((1e-4, 1e-4), (1e-4, 1e-4), (2e-3, 2e-3), (1e-4, 1e-4));
    s_ts[3] = (2e-4, 2e-4);
    let f_ts = tols((2e-3, 2e-3), (4e-3, 4e-3), (5e-2, 5e-3), (0.0, 0.0));
    let cases = [
        ([16usize, 64, 40, 40], Some(UnaryOp::Silu), false),
        ([8, 64, 17, 17], Some(UnaryOp::Relu), false),
        ([16, 64, 40, 40], Some(UnaryOp::Silu), true),
    ];
    for (shape, act, fb) in cases {
        let cr = shape == [16, 64, 40, 40];
        let (ins, got) =
            check_bn(dev, (shape, act), (71, 2.5, -0.3, cr.then_some((0.25, 1.5, 0.1))), &s_ts, &[fb]);
        if has_f16 && !fb && cr {
            assert_bn_close(
                &run_bn(&ins, DType::F16, 1e-3, act, None),
                &got,
                DType::F16,
                DType::F32,
                &f_ts,
                "streaming f16",
            );
        }
    }

    let (c, hw, wi) = (64usize, 16_384usize, 1.0f32 / (1.001f32).sqrt());
    let data: Vec<f32> =
        (0..c * hw).map(|k| if k % hw < hw / 2 { 10_000_000.0 } else { 10_000_002.0 }).collect();
    let x = on_dev(T::from_vec(data, [1, c, 1, hw]).unwrap(), dev);
    for fb in [false, true] {
        let _g = norm_guard(fb);
        let (rm, rv) = (on_dev(T::zeros([c]), dev), on_dev(T::zeros([c]), dev));
        let [mv, iv, yv] = bn_plain(dev, &x, c, 1e-3, Some((&rm, &rv, 1.0)));
        assert!((mv[0] - 10_000_001.0).abs() < 1e-3 && (iv[0] - wi).abs() < 1e-4);
        assert!((yv[0] + wi).abs() < 1e-4 && (yv[hw - 1] - wi).abs() < 1e-4);
        assert!((f32_v(&rm)[0] - 10_000_001.0).abs() < 1e-3 && (f32_v(&rv)[0] - 1.0).abs() < 1e-3);
    }
}

#[test]
fn autocast_matmul_keeps_f32_weight_grad_without_f16_overflow() {
    let dev = dev16!();
    let x = on16(T::ones([16, 4]), dev).requires_grad_();
    let w = on_dev(T::full([4, 4], 0.25f32), dev).requires_grad_();
    let y = {
        let _a = autocast();
        x.matmul(&w.t().unwrap()).unwrap()
    };
    let gu = on16(T::full([16, 4], 8192.0f32), dev);
    let gr = y.mul(&gu).unwrap().to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap();
    let (gw, gx) = (gr.get(&w).unwrap(), gr.get(&x).unwrap());
    assert_eq!((y.dtype(), gw.dtype(), gx.dtype()), (DType::F16, DType::F32, DType::F16));
    assert!(f32_v(gw).iter().all(|&v| v.is_finite() && (v - 131_072.0).abs() < 1e-1));
    assert!(f32_v(gx).iter().all(|&v| (v - 8192.0).abs() < 1.0));

    let a = on_dev(T::from_slice(&[2049.0f32], [1, 1]).unwrap(), dev).requires_grad_();
    let b = on_dev(T::from_slice(&[1.0f32], [1, 1]).unwrap(), dev).requires_grad_();
    let _a = autocast();
    let prod = a.matmul(&b).unwrap();
    assert_eq!((prod.dtype(), f32_v(&prod)), (DType::F16, vec![2048.0]));
    let g_ab = prod.to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap();
    let (ga, gb) = (g_ab.get(&a).unwrap(), g_ab.get(&b).unwrap());
    assert_eq!((ga.dtype(), gb.dtype()), (DType::F32, DType::F32));
    assert_eq!((f32_v(ga), f32_v(gb)), (vec![1.0], vec![2048.0]));

    let x3 = on16(T::ones([2, 8, 4]), dev).requires_grad_();
    let w2 = on_dev(T::full([4, 3], 0.5f32), dev).requires_grad_();
    let y3 = x3.matmul(&w2).unwrap();
    assert_eq!(y3.dtype(), DType::F16);
    let gu = on16(T::full([2, 8, 3], 8192.0f32), dev);
    let g3 = y3.mul(&gu).unwrap().to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap();
    let gw2 = g3.get(&w2).unwrap();
    assert!(gw2.dtype() == DType::F32 && f32_v(gw2).iter().all(|&v| (v - 131_072.0).abs() < 1e-1));
}
