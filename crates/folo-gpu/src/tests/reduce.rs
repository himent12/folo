//! Reductions along every dim, softmax/log-softmax, multi-tensor optimizer & detection-loss subgroup parity.

use super::{
    Rng, assert_registered, close, f16_round, gpu, on_dev, raw_buf, read_dtype, read_pod, sg_guard, tensor,
    try_register_private_dev, upload_dtype, upload_pod,
};
use crate::kernels::optim::{
    ManyItem, NormPartial, OptimUpdate, norm_partials_len, norm_partials_many, optimizer_step,
    optimizer_step_many, reduce_scaled_norm, reduce_scaled_norm_clip, scale_many, unscale_check,
    unscale_check_and_norm_many, unscale_check_many,
};
use crate::kernels::reduce::{ReduceOp, reduce_split};
use crate::{DType, GpuBuffer, GpuContext as Ctx};
use wgpu::Buffer as Buf;

const ALL_OPS: [ReduceOp; 4] = [ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Max, ReduceOp::Min];

fn cpu_reduce(op: ReduceOp, x: &[f32], shape: &[usize], dim: usize) -> Vec<f32> {
    let (outer, r, inner): (usize, usize, usize) =
        (shape[..dim].iter().product(), shape[dim], shape[dim + 1..].iter().product());
    (0..outer * inner)
        .map(|p| {
            let (o, i) = (p / inner, p % inner);
            let vals = (0..r).map(|k| x[(o * r + k) * inner + i] as f64);
            match op {
                ReduceOp::Sum => vals.sum::<f64>() as f32,
                ReduceOp::Mean => (vals.sum::<f64>() / r as f64) as f32,
                ReduceOp::Max => vals.fold(f64::NEG_INFINITY, f64::max) as f32,
                ReduceOp::Min => vals.fold(f64::INFINITY, f64::min) as f32,
            }
        })
        .collect()
}

fn run_split(ctx: &Ctx, op: ReduceOp, bx: &Buf, [o, r, i]: [usize; 3], dt: DType) -> Vec<f32> {
    let by = ctx.alloc(dt.bytes(o * i).max(4)).unwrap();
    reduce_split(ctx, op, bx, by.raw(), o, r, i, dt).unwrap();
    read_dtype(ctx, by.raw(), o * i, dt)
}

/// `mode`: `0` = single tail NaN, `1` = 4-lane row tail, `2` = 4-lane col tail.
fn check_split(ctx: &Ctx, seed: u64, cases: &[[usize; 3]], f16s: &[[usize; 3]], mode: u8) {
    let mut rng = Rng::new(seed);
    for &s @ [o, r, i] in cases {
        let x = rng.vec(o * r * i, -2.0, 2.0);
        let bx = upload_pod(ctx, &x);
        for op in ALL_OPS {
            let at = if op == ReduceOp::Sum { 2e-3 } else { 1e-4 };
            close(&run_split(ctx, op, bx.raw(), s, DType::F32), &cpu_reduce(op, &x, &s, 1), at, 1e-4);
        }
        for lane in 0..if mode == 0 { 1 } else { 4 } {
            let mut xn = x.clone();
            let pos = match mode {
                0 => xn.len() - 1,
                1 => (o - 1) * r + r - 4 + lane,
                _ => ((o - 1) * r + r - 1) * i + i - 4 + lane,
            };
            xn[pos] = f32::NAN;
            let bxn = upload_pod(ctx, &xn);
            for op in ALL_OPS {
                let got = run_split(ctx, op, bxn.raw(), s, DType::F32);
                if mode == 2 {
                    assert!((0..4).all(|l| {
                        let v = got[(o - 1) * i + i - 4 + l];
                        if l == lane { v.is_nan() } else { v.is_finite() }
                    }));
                } else {
                    assert!(got[o * i - 1].is_nan() && (o * i == 1 || got[0].is_finite()));
                }
            }
        }
    }
    if ctx.caps().shader_f16 {
        for &s in f16s {
            let xf = f16_round(&rng.vec(s[0] * s[1] * s[2], -1.0, 1.0));
            let bx = upload_dtype(ctx, &xf, DType::F16);
            for op in ALL_OPS {
                let want = f16_round(&cpu_reduce(op, &xf, &s, 1));
                close(&run_split(ctx, op, bx.raw(), s, DType::F16), &want, 2e-2, 5e-3);
            }
        }
    }
}

#[test]
fn reductions_along_each_dim() {
    let (ctx, mut rng) = (gpu!(), Rng::new(5));
    for shape in [&[3usize, 70, 5][..], &[2, 1000], &[513], &[4, 3, 2, 67], &[1, 300, 1]] {
        let x = rng.vec(shape.iter().product(), -2.0, 2.0);
        let gx = tensor(&ctx, &x, shape);
        for dim in 0..shape.len() {
            let ws: Vec<_> = shape.iter().enumerate().filter(|&(i, _)| i != dim).map(|(_, &d)| d).collect();
            for op in ALL_OPS {
                let got = gx.reduce(op, dim, false).unwrap();
                assert_eq!(got.shape(), ws.as_slice());
                close(&got.to_vec().unwrap(), &cpu_reduce(op, &x, shape, dim), 1e-4, 1e-5);
            }
        }
    }
    let gx = tensor(&ctx, &[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    assert_eq!(
        (gx.sum(1, true).unwrap().shape(), gx.max(0, false).unwrap().to_vec().unwrap()),
        (&[2, 1][..], vec![3.0, 4.0])
    );
    assert!(gx.sum(2, false).is_err());
}

#[test]
fn max_handles_infinities() {
    let gx = tensor(&gpu!(), &[f32::NEG_INFINITY, f32::NEG_INFINITY, -1.0, f32::INFINITY], &[2, 2]);
    assert_eq!(gx.max(1, false).unwrap().to_vec().unwrap(), [f32::NEG_INFINITY, f32::INFINITY]);
    assert_eq!(gx.reduce(ReduceOp::Min, 0, false).unwrap().to_vec().unwrap(), [f32::NEG_INFINITY; 2]);
}

fn cpu_softmax(x: &[f32], n: usize, log: bool) -> Vec<f32> {
    x.chunks(n)
        .flat_map(|row| {
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let s: f64 = row.iter().map(|&v| (v as f64 - m).exp()).sum();
            let lse = m + s.ln();
            row.iter()
                .map(move |&v| if log { (v as f64 - lse) as f32 } else { ((v as f64 - m).exp() / s) as f32 })
        })
        .collect()
}

#[test]
fn softmax_and_log_softmax() {
    let (ctx, mut rng) = (gpu!(), Rng::new(6));
    for (rows, n) in [(1, 1), (7, 80), (3, 1000), (130, 16), (2, 257)] {
        let mut x = rng.vec(rows * n, -10.0, 10.0);
        x[0] = 500.0;
        let gx = tensor(&ctx, &x, &[rows, n]);
        close(&gx.softmax().unwrap().to_vec().unwrap(), &cpu_softmax(&x, n, false), 1e-6, 1e-5);
        close(&gx.log_softmax().unwrap().to_vec().unwrap(), &cpu_softmax(&x, n, true), 1e-4, 1e-5);
    }
}

fn partials(ctx: &Ctx, op: NormPartial, xs: &[(&Buf, usize)], (h, n, fb): (&Buf, usize, bool)) -> Vec<f32> {
    let (_g, part) = (sg_guard(fb), ctx.alloc((n * 4) as u64).unwrap());
    norm_partials_many(ctx, op, xs, (op == NormPartial::ScaledSquares).then_some(h), part.raw()).unwrap();
    read_pod(ctx, part.raw(), n)
}

fn check_partials_sg(ctx: &Ctx, ts: &[Vec<f32>], h: &Buf, nans: &[(usize, bool)]) {
    let lens: Vec<usize> = ts.iter().map(Vec::len).collect();
    let (bs, plen) = (ts.iter().map(|v| upload_pod(ctx, v)).collect::<Vec<_>>(), norm_partials_len(&lens));
    let xs: Vec<_> = bs.iter().zip(&lens).map(|(b, &n)| (b.raw(), n)).collect();
    for op in [NormPartial::AbsMax, NormPartial::ScaledSquares] {
        let (sg, fb) = (partials(ctx, op, &xs, (h, plen, false)), partials(ctx, op, &xs, (h, plen, true)));
        let ok = |(i, n): &(usize, bool)| {
            if *n { sg[*i].is_nan() && fb[*i].is_nan() } else { sg[*i].is_finite() && fb[*i].is_finite() }
        };
        assert!(sg.len() == plen && nans.iter().all(ok));
        close(&sg, &fb, 1e-4, 1e-5);
    }
}

fn unscale(ctx: &Ctx, (x0, x1): (&[f32], &[f32]), f: f32, many: bool, fb: bool) -> (u32, Vec<f32>, Vec<f32>) {
    let (_g, b0, b1, flag) =
        (sg_guard(fb), upload_pod(ctx, x0), upload_pod(ctx, x1), upload_pod(ctx, &[0u32]));
    if many {
        unscale_check_many(ctx, &[(b0.raw(), x0.len()), (b1.raw(), x1.len())], f, flag.raw()).unwrap();
    } else {
        unscale_check(ctx, b0.raw(), x0.len(), f, flag.raw()).unwrap();
    }
    (
        read_pod::<u32>(ctx, flag.raw(), 1)[0],
        read_pod(ctx, b0.raw(), x0.len()),
        read_pod(ctx, b1.raw(), x1.len()),
    )
}

fn bits_eq(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().zip(b).all(|(&x, &y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())));
}

#[test]
fn optim_norm_partials_and_unscale_subgroups_match_portable() {
    let (ctx, mut rng) = (gpu!(), Rng::new(42));
    let (t0, mut t1, t2) = (rng.vec(300, -3.0, 3.0), rng.vec(600, -5.0, 5.0), rng.vec(17, -2.0, 2.0));
    t1[513] = f32::NAN;
    let h = upload_pod(&ctx, &[0.5f32]);
    check_partials_sg(&ctx, &[t0, t1, t2], h.raw(), &[(4, true)]);

    let (mut tail_nan, mut small_nan) = (vec![2.0f32; 300], vec![3.0f32; 19]);
    (tail_nan[299], small_nan[18]) = (f32::NAN, f32::NAN);
    for (x0, x1, factor, exp_s, exp_m) in [
        (vec![1.0f32; 300], vec![2.0f32; 19], 0.5f32, 0u32, 0u32),
        (vec![1e38f32; 300], vec![2.0f32; 19], 10.0, 1, 1),
        (tail_nan, vec![2.0f32; 19], 0.5, 1, 1),
        (vec![1.0f32; 300], small_nan, 0.5, 0, 1),
    ] {
        for (many, exp) in [(false, exp_s), (true, exp_m)] {
            let ((fs, a0, a1), (fp, b0, b1)) = (
                unscale(&ctx, (&x0, &x1), factor, many, false),
                unscale(&ctx, (&x0, &x1), factor, many, true),
            );
            assert_eq!((fs, fp), (exp, exp));
            bits_eq(&a0, &b0);
            if many {
                bits_eq(&a1, &b1);
            }
        }
    }
}

#[test]
fn reduce_split_ceil_div_and_mean_match_cpu() {
    let cs = [[2, 8193, 1], [1, 10007, 1], [2, 8193, 5], [2, 10007, 70]];
    check_split(&gpu!(), 71, &cs, &[[2, 8193, 1], [2, 8193, 5]], 0);
}

#[test]
fn reduce_rows_vec4_matches_cpu_and_propagates_nan() {
    let ctx = gpu!();
    let cs = [[3, 4, 1], [2, 256, 1], [4, 1024, 1], [2, 8192, 1], [2, 8196, 1], [1, 16388, 1]];
    check_split(&ctx, 97, &cs, &[[3, 1024, 1], [2, 8196, 1]], 1);
    assert_registered(&ctx);
}

#[test]
fn detect_cached_anchors_and_subgroup_loss_match_portable() {
    use crate::detect::{
        AnchorTable, BoxLossKind, ClsLossKind, ImageGt, LossSettings, TalSettings, detection_loss,
    };
    use folo_core::Tensor;

    let Some((ctx, dev)) = try_register_private_dev(8) else { return };
    let pts: Vec<[f32; 2]> = (0..1200).map(|i| [(i % 40) as f32 + 0.5, (i / 40) as f32 + 0.5]).collect();
    let strides = vec![8.0f32; pts.len()];
    assert_eq!(ctx.cached_anchors(&pts, &strides).unwrap(), ctx.cached_anchors(&pts, &strides).unwrap());
    assert_eq!(ctx.anchor_cache_len(), 1);
    let first = ctx.cached_anchors(&pts, &strides).unwrap();
    for side in (480..=800).step_by(32) {
        let n = (side / 32) * (side / 32) * 21;
        ctx.cached_anchors(&vec![[0.5, 0.5]; n], &vec![8.0; n]).unwrap();
    }
    assert_eq!(first, ctx.cached_anchors(&pts, &strides).unwrap());
    (0..20).for_each(|k| _ = ctx.cached_anchors(&[[k as f32 + 0.5, 0.5]; 16], &[8.0f32; 16]).unwrap());
    assert_eq!(ctx.anchor_cache_len(), 16);
    ctx.release_memory().unwrap();
    assert_eq!(ctx.anchor_cache_len(), 0);

    let (mut rng, b, a, nc) = (Rng::new(1234), 2usize, pts.len(), 3usize);
    let box_t = on_dev(Tensor::from_slice(&rng.vec(b * 64 * a, -1.5, 1.5), [b, 64, a]).unwrap(), dev);
    let cls_data = rng.vec(b * nc * a, -2.0, 2.0);
    let cls_t = on_dev(Tensor::from_slice(&cls_data, [b, nc, a]).unwrap(), dev);
    let anchors = AnchorTable { points: &pts, strides: &strides };
    let gts = [
        ImageGt {
            boxes: &[[16.0, 16.0, 96.0, 88.0], [120.0, 40.0, 220.0, 160.0]],
            labels: &[0, 2],
            ..Default::default()
        },
        ImageGt { boxes: &[[32.0, 48.0, 160.0, 180.0]], labels: &[1], ..Default::default() },
    ];
    let tal = TalSettings {
        topk: 10,
        topk2: None,
        alpha: 0.5,
        beta: 6.0,
        eps: 1e-9,
        min_box_size: 16.0,
        eps_free: false,
        nwd_weight: 0.0,
        stal_min_px: 0.0,
    };
    let mk = |mal_gamma, dfl_ot_weight| LossSettings {
        reg_max: 16,
        gains: [7.5, 0.5, 1.5],
        tal,
        mal_gamma,
        cls_loss: ClsLossKind::Bce,
        vfl_alpha: 0.75,
        vfl_gamma: 2.0,
        qfl_beta: 2.0,
        nwd_weight: 0.0,
        box_loss: BoxLossKind::Ciou,
        rpiou_beta: 0.5,
        rpiou_kappa: 2.0,
        rpiou_delta: 0.5,
        dfl_ot_weight,
        dfl_crps_weight: 0.0,
    };
    let run = |cls: &Tensor, s: &LossSettings, fb| {
        let _g = sg_guard(fb);
        detection_loss(&box_t, cls, &anchors, &gts, s).unwrap().stats.to_vec::<f32>().unwrap()
    };
    for (mal, ot) in [(0.0f32, 0.0f32), (1.5, 0.25)] {
        let s = mk(mal, ot);
        let (sg, fb) = (run(&cls_t, &s, false), run(&cls_t, &s, true));
        close(&sg, &fb, 1e-4, 1e-5);
        assert!(sg[0].is_finite() && sg[4] > 0.0);
    }
    assert_eq!(ctx.anchor_cache_len(), 1);
    let mut bad_cls = cls_data;
    bad_cls[1199] = f32::INFINITY;
    let (bad_t, s) = (on_dev(Tensor::from_slice(&bad_cls, [b, nc, a]).unwrap(), dev), mk(0.0, 0.0));
    for fb in [false, true] {
        let stats = run(&bad_t, &s, fb);
        assert!(stats[0].is_nan() && stats[6] == 1.0, "fb={fb}: {stats:?}");
    }
    assert_registered(&ctx);
}

#[test]
fn reduce_cols_vec4_matches_cpu_and_propagates_nan() {
    let ctx = gpu!();
    // From 128 rows on, a column is reduced in chunks unless there are enough columns to fill the GPU.
    let cs = [
        [3, 17, 4],
        [2, 70, 260],
        [2, 127, 12],
        [2, 128, 512],
        [3, 1031, 17],
        [1, 4096, 48],
        [2, 8193, 4],
        [2, 8193, 260],
    ];
    check_split(&ctx, 131, &cs, &[[2, 70, 260], [3, 1031, 17], [1, 4096, 48], [2, 8193, 16]], 2);
    let tiny = raw_buf(ctx.wgpu_device(), 4, wgpu::BufferUsages::STORAGE);
    assert_eq!(run_split(&ctx, ReduceOp::Sum, &tiny, [1, 0, 4], DType::F32), [0.0; 4]);
    assert_registered(&ctx);
}

type OptState = Option<(Vec<f32>, GpuBuffer)>;

fn cpu_optim_step(u: &OptimUpdate, p: &mut [f32], g: &[f32], [s0, s1]: &mut [OptState; 2]) {
    use OptimUpdate::*;
    let same_sign = |a: f32, b: f32| (a > 0.0 && b > 0.0) || (a < 0.0 && b < 0.0);
    let mom_step = |buf: &mut OptState, i, m, nes, d| match buf {
        Some((v, _)) => {
            v[i] = m * v[i] + d;
            if nes { d + m * v[i] } else { v[i] }
        }
        None => d,
    };
    let mom_read = |buf: &OptState, i, m, nes, d| match buf {
        Some((v, _)) => {
            if nes {
                d + m * v[i]
            } else {
                v[i]
            }
        }
        None => d,
    };
    if let SgdCautious { lr, momentum, nesterov, .. } | SgdDecoupledCautious { lr, momentum, nesterov, .. } =
        *u
    {
        if p.is_empty() {
            return;
        }
        let (wd, wd_step, cautious_wd) = match *u {
            SgdCautious { weight_decay, .. } => (weight_decay, 0.0, false),
            SgdDecoupledCautious { wd_step, cautious_wd, .. } => (0.0, wd_step, cautious_wd),
            _ => unreachable!(),
        };
        let active: usize = (0..p.len())
            .map(|i| {
                let d = if wd != 0.0 { g[i] + wd * p[i] } else { g[i] };
                usize::from(same_sign(mom_step(s0, i, momentum, nesterov, d), d))
            })
            .sum();
        let neg_lr = (p.len() as f32 / active.max(1) as f32) * (-lr);
        for i in 0..p.len() {
            let d = if wd != 0.0 { g[i] + wd * p[i] } else { g[i] };
            let uv = mom_read(s0, i, momentum, nesterov, d);
            let u_m = uv * if same_sign(uv, d) { 1.0 } else { 0.0 };
            let dec = if wd_step != 0.0 && (!cautious_wd || u_m * p[i] > 0.0) { wd_step * p[i] } else { 0.0 };
            p[i] += u_m * neg_lr;
            if wd_step != 0.0 {
                p[i] += -dec;
            }
        }
        return;
    }
    for i in 0..p.len() {
        let (gi, mut pi) = (g[i], p[i]);
        match *u {
            Sgd { lr, momentum, weight_decay, nesterov } => {
                let d = if weight_decay != 0.0 { gi + weight_decay * pi } else { gi };
                pi += (-lr) * mom_step(s0, i, momentum, nesterov, d);
            }
            SgdDecoupled { lr, momentum, wd_step, nesterov, cautious } => {
                let uv = mom_step(s0, i, momentum, nesterov, gi);
                let dec = if wd_step != 0.0 && (!cautious || uv * pi > 0.0) { wd_step * pi } else { 0.0 };
                pi = pi - lr * uv - dec;
            }
            AdamW { decay, beta1, one_minus_beta1, beta2, one_minus_beta2, step_size, bc2_sqrt, eps } => {
                if let Some(d) = decay {
                    pi *= d;
                }
                let (b0, b1) = (&mut s0.as_mut().unwrap().0, &mut s1.as_mut().unwrap().0);
                (b0[i], b1[i]) =
                    (beta1 * b0[i] + one_minus_beta1 * gi, beta2 * b1[i] + one_minus_beta2 * gi * gi);
                pi += (-step_size) * (b0[i] / (b1[i].sqrt() / bc2_sqrt + eps));
            }
            Axpby { a, b } => pi = pi * a + gi * b,
            SgdCautious { .. } | SgdDecoupledCautious { .. } => unreachable!(),
        }
        p[i] = pi;
    }
}

struct OptimSlot(Vec<f32>, Vec<f32>, GpuBuffer, GpuBuffer, [OptState; 2]);
impl OptimSlot {
    fn new(ctx: &Ctx, rng: &mut Rng, n: usize, ns: usize, probe: bool) -> Self {
        let (mut p, mut g) = (rng.vec(n, -2.0, 2.0), rng.vec(n, -2.0, 2.0));
        let (mut s0, s1) =
            ((ns >= 1).then(|| rng.vec(n, -1.0, 1.0)), (ns >= 2).then(|| rng.vec(n, 0.01, 2.0)));
        if probe {
            p[..4].copy_from_slice(&[1.5, 1.5, 1.5, -1.5]);
            g[..4].copy_from_slice(&[0.5, -0.5, 0.0, -0.5]);
            if let Some(v) = &mut s0 {
                v[2] = 0.0;
            }
        }
        let mk = |o: Option<Vec<f32>>| o.map(|v| (upload_pod(ctx, &v), v)).map(|(b, v)| (v, b));
        let (bp, bg) = (upload_pod(ctx, &p), upload_pod(ctx, &g));
        Self(p, g, bp, bg, [mk(s0), mk(s1)])
    }
    fn item(&self) -> ManyItem<'_> {
        let raw = |i: usize| self.4[i].as_ref().map(|(_, b)| b.raw());
        ManyItem { p: self.2.raw(), g: self.3.raw(), s0: raw(0), s1: raw(1), n: self.0.len() }
    }
    fn verify(&mut self, ctx: &Ctx, u: &OptimUpdate) {
        cpu_optim_step(u, &mut self.0, &self.1, &mut self.4);
        if !self.0.is_empty() {
            close(&read_pod::<f32>(ctx, self.2.raw(), self.0.len()), &self.0, 1e-6, 1e-6);
            self.4
                .iter()
                .flatten()
                .for_each(|(r, b)| close(&read_pod::<f32>(ctx, b.raw(), r.len()), r, 1e-6, 1e-6));
        }
    }
}

#[test]
fn optim_vec4_and_mixed_many_match_cpu() {
    let (ctx, mut rng) = (gpu!(), Rng::new(211));
    let sd = |momentum, wd_step, nesterov, cautious| OptimUpdate::SgdDecoupled {
        lr: 0.02,
        momentum,
        wd_step,
        nesterov,
        cautious,
    };
    let sdc = |lr, momentum, wd_step, nesterov| OptimUpdate::SgdDecoupledCautious {
        lr,
        momentum,
        wd_step,
        nesterov,
        cautious_wd: true,
    };
    let adamw = OptimUpdate::AdamW {
        decay: Some(0.998),
        beta1: 0.9,
        one_minus_beta1: 0.1,
        beta2: 0.999,
        one_minus_beta2: 0.001,
        step_size: 1e-3,
        bc2_sqrt: 0.95,
        eps: 1e-8,
    };
    let updates = [
        (OptimUpdate::Sgd { lr: 0.01, momentum: 0.0, weight_decay: 0.05, nesterov: false }, 0usize),
        (OptimUpdate::Sgd { lr: 0.01, momentum: 0.9, weight_decay: 0.05, nesterov: true }, 1),
        (sd(0.0, 0.001, false, false), 0),
        (sd(0.85, 0.001, true, false), 1),
        (sd(0.0, 0.003, false, true), 0),
        (sd(0.85, 0.003, true, true), 1),
        (OptimUpdate::SgdCautious { lr: 0.01, momentum: 0.0, weight_decay: 0.05, nesterov: false }, 0),
        (OptimUpdate::SgdCautious { lr: 0.01, momentum: 0.9, weight_decay: 0.05, nesterov: true }, 1),
        (sdc(0.02, 0.0, 0.003, false), 0),
        (sdc(0.02, 0.85, 0.003, true), 1),
        (adamw, 2),
        (OptimUpdate::Axpby { a: 0.999, b: 0.001 }, 0),
    ];
    for (u, ns) in updates {
        for n in [1028usize, 1027] {
            let mut sl = OptimSlot::new(&ctx, &mut rng, n, ns, true);
            let it = sl.item();
            optimizer_step(&ctx, &u, it.p, it.g, it.s0, it.s1, n).unwrap();
            sl.verify(&ctx, &u);
        }
        for lens in [&[4usize, 1028, 256, 0][..], &[4, 1028, 7, 256, 3, 0][..]] {
            let mut slots: Vec<_> =
                lens.iter().map(|&n| OptimSlot::new(&ctx, &mut rng, n, ns, false)).collect();
            let items: Vec<_> = slots.iter().map(OptimSlot::item).collect();
            optimizer_step_many(&ctx, &u, &items).unwrap();
            slots.iter_mut().for_each(|sl| sl.verify(&ctx, &u));
        }
    }

    for u in [
        OptimUpdate::SgdCautious { lr: 0.05, momentum: 0.9, weight_decay: 0.01, nesterov: true },
        sdc(0.05, 0.9, 0.002, true),
    ] {
        let (mut p, g, s0) = (
            vec![0.5f32; 8],
            vec![0.2, -0.2, f32::NAN, -1.0, 0.3, 0.3, 0.3, 0.3],
            vec![0.1, 0.1, 0.1, f32::INFINITY, 0.1, 0.1, 0.1, 0.1],
        );
        let (bp, bg, bs) = (upload_pod(&ctx, &p), upload_pod(&ctx, &g), upload_pod(&ctx, &s0));
        optimizer_step(&ctx, &u, bp.raw(), bg.raw(), Some(bs.raw()), None, 8).unwrap();
        let mut states = [Some((s0.clone(), upload_pod(&ctx, &s0))), None];
        cpu_optim_step(&u, &mut p, &g, &mut states);
        let got = read_pod::<f32>(&ctx, bp.raw(), 8);
        assert!(got[2].is_nan() && p[2].is_nan() && got[3].is_nan() && p[3].is_nan());
        close(&got[..2], &p[..2], 1e-6, 1e-6);
        close(&got[4..], &p[4..], 1e-6, 1e-6);
    }

    let ok20 = vec![3.0f32; 20];
    for (lane, bad) in (0..4).flat_map(|l| [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].map(move |b| (l, b)))
    {
        let mut x = vec![2.0f32; 1028];
        x[1024 + lane] = bad;
        for fb in [false, true] {
            assert_eq!(
                (unscale(&ctx, (&x, &ok20), 0.5, false, fb).0, unscale(&ctx, (&x, &ok20), 0.5, true, fb).0),
                (1, 1)
            );
        }
    }

    let (bf1, bf2) = (upload_pod(&ctx, &[0.3f32]), upload_pod(&ctx, &[1.7f32]));
    for s_lens in [&[4usize, 1028, 256][..], &[4, 1028, 7, 256, 3][..]] {
        let s_in: Vec<_> = s_lens.iter().map(|&n| rng.vec(n, -5.0, 5.0)).collect();
        let s_bufs: Vec<_> = s_in.iter().map(|v| upload_pod(&ctx, v)).collect();
        let s_xs: Vec<_> = s_bufs.iter().zip(s_lens).map(|(b, &n)| (b.raw(), n)).collect();
        scale_many(&ctx, &s_xs, bf1.raw(), bf2.raw()).unwrap();
        for (i, (&n, orig)) in s_lens.iter().zip(&s_in).enumerate() {
            let want: Vec<f32> = orig.iter().map(|&x| (x * 0.3f32) * 1.7f32).collect();
            assert_eq!(read_pod::<f32>(&ctx, s_bufs[i].raw(), n), want);
        }
    }

    let h_max = 1.0f32 / f32::MAX.sqrt();
    let (bmax, bh_max, t_max) =
        (upload_pod(&ctx, &[f32::MAX; 4]), upload_pod(&ctx, &[h_max]), (f32::MAX * h_max) * h_max);
    close(
        &partials(&ctx, NormPartial::ScaledSquares, &[(bmax.raw(), 4)], (bh_max.raw(), 1, false)),
        &[4.0 * t_max * t_max],
        1e-4,
        1e-4,
    );

    let (bh, np_lens) = (upload_pod(&ctx, &[0.5f32]), [4usize, 256, 260, 1024]);
    for lane in 0..4 {
        let mut ts: Vec<_> = np_lens.iter().map(|&n| rng.vec(n, -3.0, 3.0)).collect();
        (ts[0][lane], ts[1][252 + lane], ts[2][256 + lane]) = (f32::NAN, f32::NAN, f32::NAN);
        check_partials_sg(&ctx, &ts, bh.raw(), &[(0, true), (1, true), (2, false), (3, true), (4, false)]);
    }
    assert_registered(&ctx);
}

fn check_topk_exact(ctx: &Ctx, data: &[f32], rows: usize, d: usize, k: usize, tag: &str) {
    use folo_core::Tensor;

    let t = Tensor::from_slice(data, [rows, d]).unwrap();
    let bx = upload_pod(ctx, data);
    let bv = ctx.alloc(DType::F32.bytes((rows * k).max(1))).unwrap();
    let bi = ctx.alloc(DType::F32.bytes((rows * k * 2).max(2))).unwrap();
    for largest in [true, false] {
        let (cv, ci) = t.topk(k, largest).unwrap();
        let want_v: Vec<u32> = cv.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        let want_i = ci.to_vec::<i64>().unwrap();
        for portable in [false, true] {
            let _g = sg_guard(portable);
            crate::kernels::reduce::topk(ctx, bx.raw(), bv.raw(), bi.raw(), rows, d, k, largest).unwrap();
            let got_v: Vec<u32> =
                if rows * k == 0 { Vec::new() } else { read_pod::<u32>(ctx, bv.raw(), rows * k) };
            let got_i: Vec<i64> =
                if rows * k == 0 { Vec::new() } else { read_pod::<i64>(ctx, bi.raw(), rows * k) };
            assert_eq!(got_i, want_i, "topk idx {tag} [{rows},{d}] k={k} largest={largest} fb={portable}");
            assert_eq!(
                got_v, want_v,
                "topk val bits {tag} [{rows},{d}] k={k} largest={largest} fb={portable}"
            );
        }
    }
}

#[test]
fn topk_large_shapes_match_cpu_bit_identically() {
    let (ctx, mut rng) = (gpu!(), Rng::new(777));
    // Covers d = 513, 1024, 2100, 8400, 13125; k = 1, 16, 64, 128, 300, 512, 1000 (+ k > 1024 and k == d);
    // B = 1, 2, 16 (+ B = 64 non-split radix path).
    let cases: &[(usize, usize, &[usize])] = &[
        (1, 513, &[1, 2, 3, 16, 64, 128, 300, 512, 513]),
        (2, 1024, &[1, 16, 64, 128, 300, 512, 513, 1000, 1024]),
        (1, 2100, &[1, 2, 3, 16, 64, 128, 300, 512, 513, 1000, 1024, 1025, 1500, 2100]),
        (2, 2100, &[16, 300, 512, 1000]),
        (2, 4200, &[2049]),
        (1, 8400, &[1, 2, 3, 16, 64, 128, 300, 512, 513, 1000, 1024, 1025, 1500]),
        (2, 8400, &[16, 300, 512, 1000]),
        (16, 8400, &[1, 16, 64, 128, 300, 512, 1000]),
        (64, 8400, &[300]),
        (1, 13125, &[1, 16, 64, 128, 300, 512, 1000]),
        (2, 13125, &[300, 1000]),
        (16, 13125, &[300]),
        (1, 65537, &[300]),
    ];
    for &(rows, d, ks) in cases {
        let data = rng.vec(rows * d, -5.0, 5.0);
        for &k in ks {
            check_topk_exact(&ctx, &data, rows, d, k, "rand");
        }
    }
    // Empty rows / k == 0 and k > d error guard.
    let tiny = upload_pod(&ctx, &[1.0f32; 4]);
    crate::kernels::reduce::topk(&ctx, tiny.raw(), tiny.raw(), tiny.raw(), 0, 8400, 300, true).unwrap();
    crate::kernels::reduce::topk(&ctx, tiny.raw(), tiny.raw(), tiny.raw(), 2, 2, 0, true).unwrap();
    assert!(crate::kernels::reduce::topk(&ctx, tiny.raw(), tiny.raw(), tiny.raw(), 1, 2, 3, true).is_err());
    assert_registered(&ctx);
}

#[test]
fn topk_adversarial_ties_specials_and_orderings_match_cpu() {
    let ctx = gpu!();
    // 1. All-equal rows across single-stage (d=1024, d=8400 B=64), split-D (d=8400 B=1, d=13125 B=2), and k > 1024.
    for &(rows, d, k) in &[
        (1usize, 1024usize, 300usize),
        (1, 8400, 300),
        (1, 8400, 512),
        (1, 8400, 1000),
        (1, 13125, 1000),
        (1, 2200, 1500),
        (2, 13125, 300),
        (64, 4100, 300),
    ] {
        check_topk_exact(&ctx, &vec![2.5f32; rows * d], rows, d, k, "all-equal");
    }

    // 2. Heavy duplicates straddling the k-th threshold (exact smallest-index tie-break!), across split boundaries.
    for &(rows, d, k) in
        &[(2usize, 2100usize, 300usize), (2, 8400, 300), (1, 8400, 512), (1, 8400, 1000), (1, 13125, 1000)]
    {
        let mut data = vec![0.0f32; rows * d];
        for r in 0..rows {
            for j in 0..d {
                // ~200 elements strictly better, ~4000 tied at threshold 1.0, rest strictly worse.
                let v = match (j + r * 37) % 19 {
                    0 if j < 3600 => 5.0 + (j % 7) as f32 * 0.1,
                    1..=9 => 1.0,
                    _ => -3.0 - (j % 5) as f32 * 0.1,
                };
                data[r * d + j] = v;
            }
        }
        check_topk_exact(&ctx, &data, rows, d, k, "straddle-ties");
    }

    // 2b. Explicit early-exit case with k < cand_total < n_pad_k (k=300, n_pad_k=512, cand_total=400).
    // 250 values sit strictly above/below, 150 share one Pass-0 11-bit bucket ([2.0, 2.5) / (-2.5, -2.0]),
    // so Pass 0 triggers early exit with cand_total=400 and bitonic sort trims to exact k=300.
    {
        let mut early = vec![0.0f32; 2048];
        for (i, slot) in early.iter_mut().enumerate() {
            *slot = if i < 250 {
                10.0 + i as f32 * 0.01
            } else if i < 400 {
                2.0 + (i - 250) as f32 * 0.002
            } else if i < 650 {
                -10.0 - (i - 400) as f32 * 0.01
            } else if i < 800 {
                -2.0 - (i - 650) as f32 * 0.002
            } else {
                0.0
            };
        }
        check_topk_exact(&ctx, &early, 1, 2048, 300, "early-exit-mid-bucket");
    }

    // 3. Special IEEE-754 bit patterns: ±NaN payloads (max 0x7fffffff/0xffffffff, signaling NaNs), ±Inf,
    // true subnormals, and -0.0/+0.0.
    let specials = [
        f32::from_bits(0x7fff_ffff),
        f32::from_bits(0xffff_ffff),
        f32::from_bits(0x7fa0_0001),
        f32::from_bits(0xffa0_0001),
        f32::from_bits(0x7fc0_0123),
        f32::from_bits(0xffc0_0456),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007f_ffff),
        f32::from_bits(0x807f_ffff),
        -0.0f32,
        0.0f32,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
    ];
    for &(d, k) in &[(1024usize, 300usize), (8400, 300), (8400, 512), (2200, 1500)] {
        let mut data = vec![0.0f32; 2 * d];
        for j in 0..d {
            // Row 0: dense mix of all special values (including interleaved -0.0 and +0.0).
            data[j] = specials[j % specials.len()];
            // Row 1: all -0.0 / +0.0 alternating (exact tie on key 0x80000000, distinct sign bits!).
            data[d + j] = if j % 2 == 0 { -0.0f32 } else { 0.0f32 };
        }
        check_topk_exact(&ctx, &data, 2, d, k, "specials");
    }

    // 4. All-max-NaN (okey == 0u or 0xffffffffu, testing TOPK_EMPTY sentinel non-collision).
    check_topk_exact(&ctx, &vec![f32::from_bits(0x7fff_ffff); 8400], 1, 8400, 300, "all-pos-max-nan");
    check_topk_exact(&ctx, &vec![f32::from_bits(0xffff_ffff); 8400], 1, 8400, 300, "all-neg-max-nan");

    // 5. Strictly sorted and reverse-sorted inputs.
    let asc: Vec<f32> = (0..8400).map(|i| i as f32 * 0.01 - 40.0).collect();
    let desc: Vec<f32> = (0..8400).map(|i| (8400 - i) as f32 * 0.01 - 40.0).collect();
    check_topk_exact(&ctx, &asc, 1, 8400, 300, "sorted-asc");
    check_topk_exact(&ctx, &desc, 1, 8400, 300, "sorted-desc");
    assert_registered(&ctx);
}

#[test]
fn topk_large_forward_plans_capture_and_replay_bit_identically() {
    use crate::ForwardPlans;
    use folo_core::{Tensor, no_grad};

    let Some((ctx, dev)) = super::alloc_private_dev() else { return };
    let (_ng, mut rng) = (no_grad(), Rng::new(909));
    // Test single-stage (2100), split-D (8400, k=300), k=1000 (10-bit radix), and k=1500 (global bitonic).
    for (key, rows, d, k) in [
        (1u64, 1usize, 2100usize, 300usize),
        (2, 1, 8400, 300),
        (3, 4, 8400, 512),
        (4, 1, 8400, 1000),
        (5, 1, 2200, 1500),
    ] {
        let plans = ForwardPlans::new();
        let x1_cpu = Tensor::from_vec(rng.vec(rows * d, -5.0, 5.0), [rows, d]).unwrap();
        let x2_cpu = Tensor::from_vec(rng.vec(rows * d, -5.0, 5.0), [rows, d]).unwrap();
        let (x1, x2) = (on_dev(x1_cpu.clone(), dev), on_dev(x2_cpu.clone(), dev));
        let ((cv1, ci1), (cv2, ci2)) = (x1_cpu.topk(k, true).unwrap(), x2_cpu.topk(k, true).unwrap());
        let call = |x: &Tensor| -> folo_core::Result<Vec<Tensor>> {
            let (v, i) = x.topk(k, true)?;
            Ok(vec![v, i])
        };
        let to_bits =
            |t: &Tensor| -> Vec<u32> { t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect() };
        let (wv1, wi1) = (to_bits(&cv1), ci1.to_vec::<i64>().unwrap());
        let (wv2, wi2) = (to_bits(&cv2), ci2.to_vec::<i64>().unwrap());

        let held: Vec<_> = (0..4).map(|_| plans.run(&[key], &x1, &|_| {}, call).unwrap()).collect();
        assert_eq!(plans.refusal(), None, "plan refused for [{rows},{d}] k={k}: {:?}", plans.refusal());
        assert_eq!(plans.replays(), 2, "expected 2 replays for [{rows},{d}] k={k}");
        for out in &held {
            assert_eq!(to_bits(&out[0]), wv1);
            assert_eq!(out[1].to_vec::<i64>().unwrap(), wi1);
        }
        let out2 = plans.run(&[key], &x2, &|_| {}, call).unwrap();
        assert_eq!(plans.replays(), 3);
        assert_eq!(to_bits(&out2[0]), wv2);
        assert_eq!(out2[1].to_vec::<i64>().unwrap(), wi2);
        // Verify every earlier replay output remains isolated and intact.
        for out in &held {
            assert_eq!(to_bits(&out[0]), wv1);
            assert_eq!(out[1].to_vec::<i64>().unwrap(), wi1);
        }
    }
    assert_registered(&ctx);
}

#[test]
fn fused_unscale_check_and_norm_subgroups_match_portable() {
    let (ctx, mut rng) = (gpu!(), Rng::new(777));
    let min_norm = f32::MIN_POSITIVE;
    type FusedCase<'a> = (&'a str, Vec<Vec<f32>>, f32, f32, bool);
    let cases: Vec<FusedCase<'_>> = vec![
        (
            "mixed_aligned_odd",
            vec![rng.vec(1028, -4.0, 4.0), rng.vec(259, -3.0, 3.0), rng.vec(17, -2.0, 2.0)],
            0.25,
            1.0,
            true,
        ),
        ("two_stage_reduce", vec![rng.vec(266_240, -1.5, 1.5), rng.vec(515, -2.0, 2.0)], 0.5, 5.0, true),
        ("huge_finite", vec![vec![f32::MAX; 260], vec![f32::MAX * 0.5; 7]], 1.0, 1.0, false),
        ("extreme_clip", vec![vec![1e38; 260], vec![1e38; 7]], 1.0, 1e-30, false),
        ("min_positive", vec![vec![min_norm; 260], vec![min_norm * 2.0; 19]], 1.0, 1.0, false),
        ("zeros", vec![vec![0.0; 260], vec![-0.0; 13]], 0.5, 1.0, true),
        (
            "tail_nan",
            {
                let mut a = vec![1.0; 300];
                a[299] = f32::NAN;
                vec![a, vec![2.0; 19]]
            },
            0.5,
            1.0,
            true,
        ),
        (
            "odd_inf",
            {
                let mut b = vec![2.0; 19];
                b[18] = f32::NEG_INFINITY;
                vec![vec![1.0; 300], b]
            },
            0.5,
            1.0,
            true,
        ),
    ];
    for (tag, ts, factor, max_norm, write_unscaled) in cases {
        let lens: Vec<usize> = ts.iter().map(Vec::len).collect();
        let n_part = norm_partials_len(&lens);
        let run = |portable: bool| {
            let _g = sg_guard(portable);
            let bs: Vec<_> = ts.iter().map(|v| upload_pod(&ctx, v)).collect();
            let xs: Vec<_> = bs.iter().zip(&lens).map(|(b, &n)| (b.raw(), n)).collect();
            let part = ctx.alloc((n_part.max(1) * 2 * 4) as u64).unwrap();
            let flag = upload_pod(&ctx, &[0u32]);
            let ss = ctx.alloc(8).unwrap();
            let (fin, f1, f2) = (ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap(), ctx.alloc(4).unwrap());
            unscale_check_and_norm_many(&ctx, &xs, factor, write_unscaled, Some(flag.raw()), part.raw())
                .unwrap();
            reduce_scaled_norm(&ctx, part.raw(), n_part, ss.raw()).unwrap();
            reduce_scaled_norm_clip(&ctx, part.raw(), n_part, max_norm, fin.raw(), f1.raw(), f2.raw())
                .unwrap();
            let outs: Vec<Vec<f32>> =
                bs.iter().zip(&lens).map(|(b, &n)| read_pod(&ctx, b.raw(), n)).collect();
            (
                read_pod::<u32>(&ctx, flag.raw(), 1)[0],
                read_pod::<f32>(&ctx, ss.raw(), 2),
                [
                    read_pod::<f32>(&ctx, fin.raw(), 1)[0],
                    read_pod::<f32>(&ctx, f1.raw(), 1)[0],
                    read_pod::<f32>(&ctx, f2.raw(), 1)[0],
                ],
                outs,
            )
        };
        let (fl_s, ss_s, cl_s, o_s) = run(false);
        let (fl_p, ss_p, cl_p, o_p) = run(true);
        let want_flag = u32::from(ts.iter().flatten().any(|&x| !(x * factor).is_finite()));
        assert_eq!((fl_s, fl_p), (want_flag, want_flag), "{tag}: flag mismatch");
        for (a, b) in o_s.iter().zip(&o_p) {
            bits_eq(a, b);
        }
        if ss_s[0].is_nan() {
            assert!(ss_p[0].is_nan() && cl_s[0].is_nan() && cl_p[0].is_nan(), "{tag}: expected NaN");
            assert_eq!((cl_s[1], cl_s[2], cl_p[1], cl_p[2]), (1.0, 1.0, 1.0, 1.0), "{tag}: bad clip factors");
        } else if ss_s[0].is_infinite() {
            assert!(ss_p[0].is_infinite() && cl_s[0].is_infinite() && cl_p[0].is_infinite(), "{tag}: Inf");
            assert_eq!((cl_s[1], cl_s[2], cl_p[1], cl_p[2]), (1.0, 1.0, 1.0, 1.0), "{tag}: Inf clip factors");
        } else {
            assert_eq!(ss_s[0].to_bits(), ss_p[0].to_bits(), "{tag}: scale mismatch");
            close(&[ss_s[1]], &[ss_p[1]], 1e-4, 1e-4);
            close(&cl_s, &cl_p, 1e-4, 1e-4);
            if tag == "extreme_clip" {
                assert!(cl_s[1] > 0.0 && cl_s[2] > 0.0, "{tag}: clip factors underflowed: {cl_s:?}");
                assert_eq!(cl_s[1].to_bits(), cl_p[1].to_bits(), "{tag}: f1 bits");
                assert!((cl_s[2] - cl_p[2]).abs() <= cl_s[2].abs() * 1e-5, "{tag}: f2 {cl_s:?} vs {cl_p:?}");
            }
        }
    }
    assert_registered(&ctx);
}
