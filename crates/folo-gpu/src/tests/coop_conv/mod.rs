//! Tensor-core conv2d tests: shared fixtures, split into [`forward`] and [`backward`].

mod backward;
mod forward;

pub(super) use super::conv::cpu_conv;
pub(super) use super::coop::coop;
pub(crate) use backward::cpu_conv_grads;

use super::coop::{assert_within, bound};
use super::{ConvSpec, Rng, conv_desc, draw, empty, f16_round, traced_splits, upload_tensor};
use crate::kernels::conv::{self, Conv2dDesc, split};
use crate::kernels::coop::{self as coop_k, CoopConfig};
use crate::{DType, GpuContext as Ctx, UnaryOp};

pub(super) fn cd(c: ConvSpec) -> Conv2dDesc {
    conv_desc(c, UnaryOp::Silu, DType::F16)
}

type B = bool;
type Cfg = Option<CoopConfig>;
pub(super) fn conv_ref_tol(
    d: &Conv2dDesc,
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    out: DType,
) -> (Vec<f32>, Vec<f64>) {
    let (want, sums) = (cpu_conv(d, x, w, b, false), cpu_conv(d, x, w, None, true));
    let k = d.c_in / d.groups * d.win.kernel.0 * d.win.kernel.1;
    let bmax = b.map_or(0.0f32, |b| b.iter().fold(0f32, |m, v| m.max(v.abs())));
    let tol = want.iter().zip(&sums).map(|(&y, &s)| bound(y, s as f64, k, bmax, out)).collect();
    (want, tol)
}
pub(super) fn run_conv(ctx: &Ctx, d: &Conv2dDesc, b: B, out: DType, cfg: Cfg, seed: u64) {
    run_conv_split(ctx, d, (b, out, cfg), (seed, None));
}
pub(super) fn run_conv_split(
    ctx: &Ctx,
    d: &Conv2dDesc,
    (bias, out, cfg): (B, DType, Cfg),
    (seed, sp): (u64, Option<usize>),
) -> [usize; 2] {
    let (mut rng, (kh, kw)) = (Rng::new(seed), d.win.kernel);
    let x = draw(&mut rng, d.n * d.c_in * d.h * d.w, 1.0, DType::F16);
    let w = draw(&mut rng, d.c_out * (d.c_in / d.groups) * kh * kw, 1.0, DType::F16);
    let b = draw(&mut rng, d.c_out, 1.0, out);
    let (want, tol) = conv_ref_tol(d, &x, &w, bias.then_some(b.as_slice()), out);
    let (gx, gw) = (upload_tensor(ctx, &x, DType::F16), upload_tensor(ctx, &w, DType::F16));
    let (gb, gy, mut chunks) = (upload_tensor(ctx, &b, out), empty(ctx, want.len(), out), [0; 2]);
    let bp = bias.then(|| gb.raw());
    if out == DType::F16 && cfg.is_none() {
        let plan = conv::ConvPlan { tiles: None, splits: sp };
        chunks[0] = traced_splits(ctx, || {
            conv::conv2d_with_plan(ctx, d, gx.raw(), gw.raw(), bp, gy.raw(), plan).unwrap()
        });
        assert!(ctx.tensor_cores(), "{}", ctx.tensor_cores_status());
        assert_eq!(chunks[0], planned_splits(d, None, sp));
        assert_within(&gy.to_vec().unwrap(), &want, &tol, "routed");
    }
    if !d.is_depthwise() {
        chunks[1] = traced_splits(ctx, || {
            coop_k::conv2d(ctx, d, out, gx.raw(), gw.raw(), bp, gy.raw(), cfg).unwrap()
        });
        assert_eq!(chunks[1], planned_splits(d, cfg, None));
        assert_within(&gy.to_vec().unwrap(), &want, &tol, "coop");
    }
    chunks
}

pub(super) fn planned_splits(d: &Conv2dDesc, cfg: Option<CoopConfig>, want: Option<usize>) -> usize {
    if d.is_depthwise() || d.is_pointwise() {
        return 1;
    }
    let ((oh, ow), (m, n, k, batch)) = (d.output().unwrap(), gemm_dims(d));
    let cfg = cfg.unwrap_or_else(|| picked_config(d));
    splits_on(cfg, (m, n, k), batch, d.n * d.c_out * oh * ow, want)
}

fn splits_on(
    cfg: CoopConfig,
    (m, n, k): (usize, usize, usize),
    batch: usize,
    out_elems: usize,
    want: Option<usize>,
) -> usize {
    let tiles = m.div_ceil(cfg.bm as usize) * n.div_ceil(cfg.bn as usize);
    split::plan(cfg.bk as usize, k, tiles, batch, out_elems, want).0
}

pub(super) fn gemm_dims(d: &Conv2dDesc) -> (usize, usize, usize, usize) {
    let (oh, ow) = d.output().unwrap();
    (d.c_out / d.groups, oh * ow, d.c_in / d.groups * d.win.kernel.0 * d.win.kernel.1, d.n * d.groups)
}

pub(super) fn picked_config(d: &Conv2dDesc) -> CoopConfig {
    let (m, n, k, batch) = gemm_dims(d);
    let wide = coop_k::windowed_config((m, n, k), batch, true);
    if batch > 1 {
        return wide;
    }
    coop_k::busier_tile(wide, (m, n, k), splits_on(wide, (m, n, k), 1, m * n, None))
}

pub(super) fn embed(
    x: &[f32],
    (n, c, hw): (usize, usize, usize),
    (big, at): (usize, usize),
    r: &mut Rng,
) -> Vec<f32> {
    let mut out = r.vec(n * big * hw, -1.0, 1.0);
    for i in 0..n {
        out[(i * big + at) * hw..(i * big + at + c) * hw].copy_from_slice(&x[i * c * hw..(i + 1) * c * hw]);
    }
    out
}

#[track_caller]
pub(super) fn traced_tile<R>(ctx: &Ctx, f: impl FnOnce() -> R) -> (u32, u32) {
    ctx.trace_begin();
    let _ = f();
    let ops = ctx.trace_end();
    let gemms: Vec<_> = ops.iter().filter(|op| op.name.starts_with("coop_gemm")).collect();
    assert_eq!(gemms.len(), 1);
    let get =
        |k: &str| gemms[0].spec.split(' ').find_map(|p| p.strip_prefix(k)).unwrap().parse::<u32>().unwrap();
    (get("BM="), get("BN="))
}

#[track_caller]
pub(super) fn assert_trace_spec<R>(ctx: &Ctx, f: impl FnOnce() -> R, want: &[&str], idx: usize, sub: &str) {
    ctx.trace_begin();
    let _ = f();
    let ops = ctx.trace_end();
    assert_eq!(ops.iter().map(|o| o.name).collect::<Vec<_>>(), want);
    assert!(ops[idx].spec.contains(sub), "missing {sub:?} in {:?}", ops[idx].spec);
}

pub(super) fn f16_rand(rng: &mut Rng, n: usize) -> Vec<f32> {
    f16_round(&rng.vec(n, -1.0, 1.0))
}
