//! Pooling and upsampling kernels with the exact semantics of folo-core's CPU backend, and their gradients:
//! max pooling with argmax indices, average and adaptive average pooling, nearest-upsampling's backward.
//!
//! All gradients are gathers (one thread per input element sums the outputs that read it), so they are
//! deterministic and need no float atomics. Planes are dense NCHW; max pooling, average pooling, their
//! gradients, and upsample backward run natively in f32 or f16 (accumulated/compared in f32), while adaptive
//! average pooling runs in f32. Windows have no dilation; padding is at most half the kernel, so every window
//! holds at least one real element.

mod max_tiled;

use super::pooling::{
    PLANE_VEC4_SMALL_CAP, gen_maxpool_plane_vec4, gen_maxpool_tiled_16x16, gen_maxpool_tiled_vec4,
    try_stride1_maxpool,
};
use super::reduce::{self, ReduceOp};
use super::{WGSL_ISNAN1, WGSL_MAIN_1D, check_buf, emit_binds, prod};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};
pub(crate) use max_tiled::pool_tiled_fits;
use max_tiled::{gen_pool_bw_idx_plane_vec4, gen_pool_bw_idx_tiled, gen_pool_bw_idx_tiled_vec4};

/// Pooling window: kernel, stride and padding per axis `(h, w)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool2d {
    /// Kernel `(h, w)`.
    pub kernel: (usize, usize),
    /// Stride `(h, w)`.
    pub stride: (usize, usize),
    /// Padding `(h, w)` on both sides.
    pub padding: (usize, usize),
}

impl Pool2d {
    /// Output size for an `h × w` plane (floor mode).
    pub fn output(&self, h: usize, w: usize) -> Result<(usize, usize)> {
        let axis = |i: usize, k: usize, s: usize, p: usize| {
            if k == 0 || s == 0 || 2 * p > k {
                return Err(shape_err(format!("pooling window {self:?} is invalid")));
            }
            (i + 2 * p)
                .checked_sub(k)
                .map(|v| v / s + 1)
                .ok_or_else(|| shape_err(format!("pooling window {self:?} does not fit a {h}x{w} plane")))
        };
        Ok((
            axis(h, self.kernel.0, self.stride.0, self.padding.0)?,
            axis(w, self.kernel.1, self.stride.1, self.padding.1)?,
        ))
    }
}

const COMMON: &str = "\
fn first_out(i: u32, k: u32, s: u32, p: u32) -> u32 { let num = i32(i + p) - i32(k) + 1; if (num <= 0) { return 0u; } return (u32(num) + s - 1u) / s; }\n\
fn last_out(i: u32, s: u32, p: u32, n: u32) -> i32 { return min(i32((i + p) / s), i32(n) - 1); }\n\
fn astart(o: u32, inp: u32, outp: u32) -> u32 { return (o * inp) / outp; }\n\
fn aend(o: u32, inp: u32, outp: u32) -> u32 { return ((o + 1u) * inp + outp - 1u) / outp; }\n";

/// Vectorized 2×2 stride-2 reduction shared by `upsample_nearest2d_backward(2, 2)` and `avg_pool2d(2, 2, 0)`.
fn gen_pool_2x2_s2_vec4(spec: &Spec) -> String {
    let addr = if spec.get_bool("STRIDED") {
        "  let ch_rows = pu(5u); let n = t / ch_rows; let in0 = pu(3u) + n * pu(4u) + (t - n * ch_rows) * (2u * w2) + x2;\n"
    } else {
        "  let in0 = t * (2u * w2) + x2;\n"
    };
    format!(
        "{}{WGSL_MAIN_1D}  let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let w2 = pu(1u); let x2 = i % w2; let t = i / w2;\n{addr}\
         \x20 let r0 = vec4<f32>(X[in0]); let r1 = vec4<f32>(X[in0 + w2]); let s = pf(2u);\n\
         \x20 Y[i] = vec2<T>(T(((((0.0 + r0.x) + r0.y) + r1.x) + r1.y) * s), T(((((0.0 + r0.z) + r0.w) + r1.z) + r1.w) * s));\n}}\n",
        emit_binds(&[("X", "vec4<T>")], &[("Y", "vec2<T>")]),
    )
}

/// Vectorized 2×2 stride-2 `avg_pool2d_backward` for exact 2× input dims and even `ow`.
const AVG_2X2_S2_BWD_VEC4_SRC: &str = "\
@group(0) @binding(1) var<storage, read> X: array<vec2<T>>;\n\
@group(0) @binding(2) var<storage, read_write> Y: array<vec4<T>>;\n\
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {\n\
  let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) { return; }\n\
  let w2 = pu(1u); let v = vec2<f32>(X[i]) * 0.25; let vx = T(0.0 + v.x); let vy = T(0.0 + v.y);\n\
  let v4 = vec4<T>(vx, vx, vy, vy); let out0 = (i / w2) * (2u * w2) + (i % w2); Y[out0] = v4; Y[out0 + w2] = v4;\n}\n";

/// Global average pooling (`1×1`) backward fill: broadcasts `0.0 + X[p] / f32(H * W)` across each plane.
fn gen_adaptive_gap_bwd(spec: &Spec) -> String {
    let (ty, val) = if spec.get_bool("VEC4") {
        ("vec4<f32>", "vec4<f32>(0.0 + X[p] / pf(2u))")
    } else {
        ("f32", "0.0 + X[p] / pf(2u)")
    };
    format!(
        "{}{WGSL_MAIN_1D}  let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n  let p = i / pu(1u); Y[i] = {val};\n}}\n",
        emit_binds(&[("X", "f32")], &[("Y", ty)]),
    )
}

/// Spec: MODE (0 max fwd, 1 max bwd, 2 avg fwd, 3 avg bwd, 4 adaptive fwd, 5 adaptive bwd, 6 upsample bwd).
fn gen_pool(spec: &Spec) -> String {
    let (mode, kh, kw) = (spec.get_u32("MODE", 0), spec.get_u32("KH", 5), spec.get_u32("KW", 5));
    match (mode, spec.get_bool("PLANE_VEC4"), spec.get_bool("TILED_VEC4"), spec.get_bool("TILED")) {
        (0, true, _, _) => {
            return gen_maxpool_plane_vec4(
                kh,
                kw,
                spec.get_u32("PLANE_CAP", PLANE_VEC4_SMALL_CAP as u32),
                true,
            );
        }
        (1, true, _, _) => {
            return gen_pool_bw_idx_plane_vec4(
                kh,
                kw,
                spec.get_u32("PLANE_CAP", PLANE_VEC4_SMALL_CAP as u32),
            );
        }
        (0, _, true, _) => return gen_maxpool_tiled_vec4(kh, kw, true),
        (1, _, true, _) => return gen_pool_bw_idx_tiled_vec4(kh, kw),
        (0, _, _, true) => return gen_maxpool_tiled_16x16(true),
        (1, _, _, true) => return gen_pool_bw_idx_tiled(),
        _ => {}
    }
    let binds = match mode {
        0 => emit_binds(&[("X", "T")], &[("Y", "T"), ("YI", "u32")]),
        1 => emit_binds(&[("X", "T"), ("IDX", "u32")], &[("Y", "T")]),
        2 | 3 | 6 => emit_binds(&[("X", "T")], &[("Y", "T")]),
        _ => emit_binds(&[("X", "f32")], &[("Y", "f32")]),
    };
    let body = match mode {
        0 | 2 | 4 => {
            let rest = match mode {
                0 => {
                    "  let y0 = i32(oy * sh) - i32(ph); let x0 = i32(ox * sw) - i32(pw); var best = pf(11u); var bi = -1;\n\
                      \x20 for (var ky = 0u; ky < kh; ky++) { let yy = y0 + i32(ky); if (yy < 0 || yy >= i32(h)) { continue; }\n\
                      \x20   for (var kx = 0u; kx < kw; kx++) { let xx = x0 + i32(kx); if (xx < 0 || xx >= i32(w)) { continue; }\n\
                      \x20     let at = yy * i32(w) + xx; let v = f32(X[base + u32(at)]); if (v > best || bi < 0 || (isnan1(v) && !isnan1(best))) { best = v; bi = at; } } }\n\
                      \x20 Y[i] = T(best); YI[2u * i] = u32(max(bi, 0)); YI[2u * i + 1u] = 0u;\n"
                }
                2 => {
                    "  let y0 = i32(oy * sh) - i32(ph); let x0 = i32(ox * sw) - i32(pw); var acc = 0.0;\n\
                      \x20 for (var ky = 0u; ky < kh; ky++) { let yy = y0 + i32(ky); if (yy < 0 || yy >= i32(h)) { continue; }\n\
                      \x20   for (var kx = 0u; kx < kw; kx++) { let xx = x0 + i32(kx); if (xx < 0 || xx >= i32(w)) { continue; } acc += f32(X[base + u32(yy) * w + u32(xx)]); } }\n\
                      \x20 Y[i] = T(acc * (1.0 / f32(kh * kw)));\n"
                }
                _ => {
                    "  let ya = astart(oy, h, oh); let yb = aend(oy, h, oh); let xa = astart(ox, w, ow); let xb = aend(ox, w, ow); var acc = 0.0;\n\
                      \x20 for (var yy = ya; yy < yb; yy++) { for (var xx = xa; xx < xb; xx++) { acc += X[base + yy * w + xx]; } }\n\
                      \x20 Y[i] = acc / f32((yb - ya) * (xb - xa));\n"
                }
            };
            format!(
                "  let ox = i % ow; let t = i / ow; let oy = t % oh; let base = (t / oh) * h * w;\n{rest}"
            )
        }
        _ => {
            let rest = match mode {
                1 => {
                    "  let own = iy * w + ix; let yb = last_out(iy, sh, ph, oh); let xb = last_out(ix, sw, pw, ow);\n\
                      \x20 for (var oy = i32(first_out(iy, kh, sh, ph)); oy <= yb; oy++) { for (var ox = i32(first_out(ix, kw, sw, pw)); ox <= xb; ox++) {\n\
                      \x20   let o = gbase + u32(oy) * ow + u32(ox); if (IDX[2u * o] == own) { acc += f32(X[o]); } } }\n"
                }
                3 => {
                    "  let yb = last_out(iy, sh, ph, oh); let xb = last_out(ix, sw, pw, ow); let inv = 1.0 / f32(kh * kw);\n\
                      \x20 for (var oy = i32(first_out(iy, kh, sh, ph)); oy <= yb; oy++) { for (var ox = i32(first_out(ix, kw, sw, pw)); ox <= xb; ox++) {\n\
                      \x20   acc += f32(X[gbase + u32(oy) * ow + u32(ox)]) * inv; } }\n"
                }
                5 => {
                    "  var ya = (iy * oh) / h; var yb = ya;\n\
                      \x20 loop { if (ya == 0u || aend(ya - 1u, h, oh) <= iy) { break; } ya -= 1u; }\n\
                      \x20 loop { if (yb + 1u >= oh || astart(yb + 1u, h, oh) > iy) { break; } yb += 1u; }\n\
                      \x20 var xa = (ix * ow) / w; var xb = xa;\n\
                      \x20 loop { if (xa == 0u || aend(xa - 1u, w, ow) <= ix) { break; } xa -= 1u; }\n\
                      \x20 loop { if (xb + 1u >= ow || astart(xb + 1u, w, ow) > ix) { break; } xb += 1u; }\n\
                      \x20 for (var oy = ya; oy <= yb; oy++) { let ny = aend(oy, h, oh) - astart(oy, h, oh);\n\
                      \x20   for (var ox = xa; ox <= xb; ox++) { acc += X[gbase + oy * ow + ox] / f32(ny * (aend(ox, w, ow) - astart(ox, w, ow))); } }\n"
                }
                _ => {
                    "  for (var a = 0u; a < kh; a++) { for (var b = 0u; b < kw; b++) { acc += f32(X[gbase + (iy * kh + a) * ow + ix * kw + b]); } }\n"
                }
            };
            format!(
                "  let ix = i % w; let t = i / w; let iy = t % h; let gbase = (t / h) * oh * ow; var acc = 0.0;\n{rest}  Y[i] = T(acc);\n"
            )
        }
    };
    format!(
        "{binds}{WGSL_ISNAN1}{COMMON}{WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let h = pu(1u); let w = pu(2u); let oh = pu(3u); let ow = pu(4u); let kh = pu(5u); let kw = pu(6u);\n\
         \x20 let sh = pu(7u); let sw = pu(8u); let ph = pu(9u); let pw = pu(10u);\n{body}}}\n"
    )
}

use Access::{Read as R, ReadWrite as RW};
macro_rules! pdef {
    ($id:ident, $name:literal, $st:expr, $src:expr) => {
        static $id: KernelDef = KernelDef { name: $name, storage: $st, source: $src };
    };
}
pdef!(POOL_IDX, "pool_idx", &[R, RW, RW], Source::Generated(gen_pool));
pdef!(POOL_BW_IDX, "pool_bw_idx", &[R, R, RW], Source::Generated(gen_pool));
pdef!(POOL, "pool", &[R, RW], Source::Generated(gen_pool));
pdef!(POOL_2X2_S2_VEC4, "pool_2x2_s2_vec4", &[R, RW], Source::Generated(gen_pool_2x2_s2_vec4));
pdef!(AVG_2X2_S2_BWD_VEC4, "avg_2x2_s2_bwd_vec4", &[R, RW], Source::Static(AVG_2X2_S2_BWD_VEC4_SRC));
pdef!(ADAPTIVE_GAP_BWD, "adaptive_gap_bwd", &[R, RW], Source::Generated(gen_adaptive_gap_bwd));

#[allow(clippy::too_many_arguments)]
fn launch(
    ctx: &GpuContext,
    def: &'static KernelDef,
    mode: u32,
    bufs: &[&wgpu::Buffer],
    threads: usize,
    (h, w, oh, ow): (usize, usize, usize, usize),
    kernel: (usize, usize),
    stride: (usize, usize),
    pad: (usize, usize),
    half: bool,
) -> Result<()> {
    if threads == 0 {
        return Ok(());
    }
    let k = ctx.kernel(def, Spec::new().u32("MODE", mode).f16(half))?;
    let mut p = Params::new();
    for v in [threads, h, w, oh, ow, kernel.0, kernel.1, stride.0, stride.1, pad.0, pad.1] {
        p = p.uz(v)?;
    }
    ctx.dispatch(&k, bufs, &p.f(f32::NEG_INFINITY), ctx.grid_1d(threads as u64, 256)?)
}

fn check_maxpool_limits(in_elems: usize, n: usize, h: usize, w: usize, op: &str) -> Result<()> {
    if in_elems > u32::MAX as usize || n > i32::MAX as usize {
        return Err(GpuError::Limit(format!("{op}: tensor exceeds u32 indexing")));
    }
    if h.checked_mul(w).is_none_or(|hw| hw > i32::MAX as usize) {
        return Err(GpuError::Limit(format!("{op}: plane size exceeds i32 indexing")));
    }
    Ok(())
}

fn max_pool_impl(
    ctx: &GpuContext,
    bwd: bool,
    bufs: &[&wgpu::Buffer],
    (planes, h, w): (usize, usize, usize),
    win: &Pool2d,
    dtype: DType,
) -> Result<(usize, usize)> {
    let op = if bwd { "max_pool2d_backward" } else { "max_pool2d" };
    check_dtype(ctx, dtype, op)?;
    let (oh, ow) = win.output(h, w)?;
    let (in_e, out_e) = (prod(&[planes, h, w])?, prod(&[planes, oh, ow])?);
    let (b0, b1, b2) = (bufs[0], bufs[1], bufs[2]);
    if bwd {
        check_buf(b0, out_e, dtype, "max_pool2d_backward grad")?;
        check_buf(b1, prod(&[out_e, 2])?, DType::F32, "max_pool2d_backward indices")?;
        check_buf(b2, in_e, dtype, "max_pool2d_backward output")?;
    } else {
        check_buf(b0, in_e, dtype, "max_pool2d input")?;
        check_buf(b1, out_e, dtype, "max_pool2d output")?;
        check_buf(b2, prod(&[out_e, 2])?, DType::F32, "max_pool2d indices")?;
    }
    let threads = if bwd { in_e } else { out_e };
    if threads == 0 {
        return Ok((oh, ow));
    }
    check_maxpool_limits(in_e, out_e, h, w, op)?;
    let (half, def, mode) = (dtype == DType::F16, if bwd { &POOL_BW_IDX } else { &POOL_IDX }, u32::from(bwd));
    let (smem, neg_inf, tile_dims) = if bwd { (32, false, (h, w)) } else { (48, true, (oh, ow)) };
    if win.stride == (1, 1)
        && try_stride1_maxpool(
            ctx,
            def,
            Some(mode),
            bufs,
            (planes, h, w, oh, ow),
            win.kernel,
            win.padding,
            half,
            smem,
            neg_inf,
            tile_dims,
        )?
    {
        return Ok((oh, ow));
    }
    launch(ctx, def, mode, bufs, threads, (h, w, oh, ow), win.kernel, win.stride, win.padding, half)?;
    Ok((oh, ow))
}

/// Max pooling of `planes` dense `h × w` planes of `dtype` (f32 or f16) into `y`, with the flat in-plane index
/// `h * W + w` of each chosen element written as `i64` to `indices` (first maximum in window order wins; NaN
/// wins). Returns `(OH, OW)`.
#[allow(clippy::too_many_arguments)]
pub fn max_pool2d_indices(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    indices: &wgpu::Buffer,
    dims: (usize, usize, usize),
    win: &Pool2d,
    dtype: DType,
) -> Result<(usize, usize)> {
    max_pool_impl(ctx, false, &[x, y, indices], dims, win, dtype)
}

/// Gradient of [`max_pool2d_indices`]: `gx[p, i] = Σ g[p, o]` over the outputs `o` whose index is `i`. `g` and
/// `gx` are stored as `dtype` (f32 or f16; the sum is f32).
pub fn max_pool2d_backward(
    ctx: &GpuContext,
    g: &wgpu::Buffer,
    indices: &wgpu::Buffer,
    gx: &wgpu::Buffer,
    dims: (usize, usize, usize),
    win: &Pool2d,
    dtype: DType,
) -> Result<()> {
    max_pool_impl(ctx, true, &[g, indices, gx], dims, win, dtype)?;
    Ok(())
}

fn dispatch_2x2_s2_vec4(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    (units, w2): (usize, usize),
    scale: f32,
    half: bool,
    strided: Option<(usize, usize, usize)>,
) -> Result<()> {
    let mut spec = Spec::new().f16(half);
    let mut p = Params::new().uz(units)?.uz(w2)?.f(scale);
    if let Some((x_off, x_ns, ch_rows)) = strided {
        spec = spec.bool("STRIDED", true);
        p = p.uz(x_off)?.uz(x_ns)?.uz(ch_rows)?;
    }
    let k = ctx.kernel(&POOL_2X2_S2_VEC4, spec)?;
    ctx.dispatch(&k, &[src, dst], &p, ctx.grid_1d(units as u64, 256)?)
}

/// Average pooling (padding zeros count toward the divisor `KH · KW`), stored as `dtype` (f32 or f16;
/// accumulated in f32). Returns `(OH, OW)`.
pub fn avg_pool2d(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    (planes, h, w): (usize, usize, usize),
    win: &Pool2d,
    dtype: DType,
) -> Result<(usize, usize)> {
    check_dtype(ctx, dtype, "avg_pool2d")?;
    let (oh, ow) = win.output(h, w)?;
    let in_elems = prod(&[planes, h, w])?;
    let n = prod(&[planes, oh, ow])?;
    check_buf(x, in_elems, dtype, "avg_pool2d input")?;
    check_buf(y, n, dtype, "avg_pool2d output")?;
    if n == 0 {
        return Ok((oh, ow));
    }
    let half = dtype == DType::F16;
    if win.kernel == (2, 2)
        && win.stride == (2, 2)
        && win.padding == (0, 0)
        && h.is_multiple_of(2)
        && w.is_multiple_of(4)
        && in_elems <= u32::MAX as usize
    {
        dispatch_2x2_s2_vec4(ctx, x, y, (planes * oh * (ow / 2), ow / 2), 0.25, half, None)?;
        return Ok((oh, ow));
    }
    launch(ctx, &POOL, 2, &[x, y], n, (h, w, oh, ow), win.kernel, win.stride, win.padding, half)?;
    Ok((oh, ow))
}

/// Gradient of [`avg_pool2d`] into `gx` (`planes × h × w`), stored as `dtype` (f32 or f16; accumulated in f32).
pub fn avg_pool2d_backward(
    ctx: &GpuContext,
    g: &wgpu::Buffer,
    gx: &wgpu::Buffer,
    (planes, h, w): (usize, usize, usize),
    win: &Pool2d,
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "avg_pool2d_backward")?;
    let (oh, ow) = win.output(h, w)?;
    check_buf(g, prod(&[planes, oh, ow])?, dtype, "avg_pool2d_backward grad")?;
    let total = prod(&[planes, h, w])?;
    check_buf(gx, total, dtype, "avg_pool2d_backward output")?;
    if total == 0 {
        return Ok(());
    }
    let half = dtype == DType::F16;
    if win.kernel == (2, 2)
        && win.stride == (2, 2)
        && win.padding == (0, 0)
        && h == 2 * oh
        && w == 2 * ow
        && ow.is_multiple_of(2)
        && total <= u32::MAX as usize
    {
        let w2 = ow / 2;
        let units = planes * oh * w2;
        let k = ctx.kernel(&AVG_2X2_S2_BWD_VEC4, Spec::new().f16(half))?;
        let p = Params::new().uz(units)?.uz(w2)?;
        return ctx.dispatch(&k, &[g, gx], &p, ctx.grid_1d(units as u64, 256)?);
    }
    launch(ctx, &POOL, 3, &[g, gx], total, (h, w, oh, ow), win.kernel, win.stride, win.padding, half)
}

/// The shader computes adaptive window bounds as `(o + 1) · in + out - 1` in `u32`; reject sizes where that wraps.
fn check_adaptive((h, w): (usize, usize), (oh, ow): (usize, usize), op: &str) -> Result<()> {
    if h == 0 || w == 0 || oh == 0 || ow == 0 {
        return Err(shape_err(format!("{op}: empty plane")));
    }
    let fits = |i: usize, o: usize| (o as u64).saturating_mul(i as u64 + 1) <= u32::MAX as u64;
    if !fits(h, oh) || !fits(w, ow) {
        return Err(shape_err(format!(
            "adaptive_avg_pool2d: {h}x{w} -> {oh}x{ow} overflows the window arithmetic (input · output must stay below 2^32)"
        )));
    }
    Ok(())
}

/// Adaptive average pooling of `planes × h × w` to `oh × ow` (PyTorch's window rule). Fails when
/// `(output + 1) · input` would exceed `u32` on either axis.
pub fn adaptive_avg_pool2d(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    (planes, h, w): (usize, usize, usize),
    (oh, ow): (usize, usize),
) -> Result<()> {
    check_adaptive((h, w), (oh, ow), "adaptive_avg_pool2d")?;
    let in_elems = prod(&[planes, h, w])?;
    let n = prod(&[planes, oh, ow])?;
    check_buf(x, in_elems, DType::F32, "adaptive_avg_pool2d input")?;
    check_buf(y, n, DType::F32, "adaptive_avg_pool2d output")?;
    if n == 0 {
        return Ok(());
    }
    if oh == 1 && ow == 1 && in_elems <= u32::MAX as usize {
        return reduce::reduce_split(ctx, ReduceOp::Mean, x, y, planes, h * w, 1, DType::F32);
    }
    launch(ctx, &POOL, 4, &[x, y], n, (h, w, oh, ow), (1, 1), (1, 1), (0, 0), false)
}

/// Gradient of [`adaptive_avg_pool2d`] into `gx` (`planes × h × w`).
pub fn adaptive_avg_pool2d_backward(
    ctx: &GpuContext,
    g: &wgpu::Buffer,
    gx: &wgpu::Buffer,
    (planes, h, w): (usize, usize, usize),
    (oh, ow): (usize, usize),
) -> Result<()> {
    check_adaptive((h, w), (oh, ow), "adaptive_avg_pool2d_backward")?;
    check_buf(g, prod(&[planes, oh, ow])?, DType::F32, "adaptive_avg_pool2d_backward grad")?;
    let total = prod(&[planes, h, w])?;
    check_buf(gx, total, DType::F32, "adaptive_avg_pool2d_backward output")?;
    if total == 0 {
        return Ok(());
    }
    if oh == 1 && ow == 1 && total <= u32::MAX as usize {
        let hw = h * w;
        let vec4 = hw.is_multiple_of(4);
        let units_hw = if vec4 { hw / 4 } else { hw };
        let units = planes * units_hw;
        let k = ctx.kernel(&ADAPTIVE_GAP_BWD, Spec::new().bool("VEC4", vec4))?;
        let p = Params::new().uz(units)?.uz(units_hw)?.f(hw as f32);
        return ctx.dispatch(&k, &[g, gx], &p, ctx.grid_1d(units as u64, 256)?);
    }
    launch(ctx, &POOL, 5, &[g, gx], total, (h, w, oh, ow), (1, 1), (1, 1), (0, 0), false)
}

/// Gradient of nearest upsampling by integer factors `(sh, sw)`: each input element sums its `sh × sw` block
/// of `g` (`planes × h·sh × w·sw`) into `gx` (`planes × h × w`), both stored as `dtype` (f32 or f16; the sum
/// is f32).
pub fn upsample_nearest2d_backward(
    ctx: &GpuContext,
    g: &wgpu::Buffer,
    gx: &wgpu::Buffer,
    (planes, h, w): (usize, usize, usize),
    (sh, sw): (usize, usize),
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "upsample_nearest2d_backward")?;
    let (oh, ow) = (prod(&[h, sh])?, prod(&[w, sw])?);
    let in_elems = prod(&[planes, oh, ow])?;
    check_buf(g, in_elems, dtype, "upsample_backward grad")?;
    let total = prod(&[planes, h, w])?;
    check_buf(gx, total, dtype, "upsample_backward output")?;
    if total == 0 {
        return Ok(());
    }
    let half = dtype == DType::F16;
    if sh == 2 && sw == 2 && w.is_multiple_of(2) && in_elems <= u32::MAX as usize {
        return dispatch_2x2_s2_vec4(ctx, g, gx, (planes * h * (w / 2), w / 2), 1.0, half, None);
    }
    launch(ctx, &POOL, 6, &[g, gx], total, (h, w, oh, ow), (sh, sw), (1, 1), (0, 0), half)
}

/// Fast 2×2 nearest-upsampling backward reading `g` directly from a 4-aligned NCHW channel-slice view
/// `(g_offset, g_n_stride)` (e.g. a `narrow` along dim 1 from `Tensor::cat` backward) with zero pre-copy.
/// Returns `Ok(true)` if dispatched, or `Ok(false)` when alignment/limits require the dense fallback.
#[allow(clippy::too_many_arguments)]
pub fn try_upsample_2x2_backward_strided(
    ctx: &GpuContext,
    g: &wgpu::Buffer,
    (g_offset, g_n_stride): (usize, usize),
    gx: &wgpu::Buffer,
    (n, c, h, w): (usize, usize, usize, usize),
    dtype: DType,
) -> Result<bool> {
    check_dtype(ctx, dtype, "upsample_nearest2d_backward")?;
    let total = prod(&[n, c, h, w])?;
    check_buf(gx, total, dtype, "upsample_backward output")?;
    if total == 0 {
        return Ok(true);
    }
    let (oh, ow) = (prod(&[h, 2])?, prod(&[w, 2])?);
    let image = prod(&[c, oh, ow])?;
    if !w.is_multiple_of(2)
        || g_n_stride < image
        || !g_offset.is_multiple_of(4)
        || !g_n_stride.is_multiple_of(4)
    {
        return Ok(false);
    }
    let Some(span) = (n - 1)
        .checked_mul(g_n_stride)
        .and_then(|s| s.checked_add(image))
        .and_then(|s| s.checked_add(g_offset))
    else {
        return Ok(false);
    };
    if span > u32::MAX as usize {
        return Ok(false);
    }
    check_buf(g, span, dtype, "upsample_backward grad")?;
    let strided = (g_offset != 0 || g_n_stride != image).then_some((g_offset / 4, g_n_stride / 4, c * h));
    dispatch_2x2_s2_vec4(ctx, g, gx, (n * c * h * (w / 2), w / 2), 1.0, dtype == DType::F16, strided)?;
    Ok(true)
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] =
    &[&POOL_IDX, &POOL_BW_IDX, &POOL, &POOL_2X2_S2_VEC4, &AVG_2X2_S2_BWD_VEC4, &ADAPTIVE_GAP_BWD];
