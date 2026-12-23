//! 2-D max pooling (NCHW).

use std::fmt::Write as _;

use super::{WGSL_ISNAN1, WGSL_ISNAN4, WGSL_MAIN_1D, check_buf, emit_binds, prod};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec, SpecVal};

/// Window geometry shared by pooling and convolution: kernel, stride, padding and dilation per axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window2d {
    /// Kernel size `(h, w)`.
    pub kernel: (usize, usize),
    /// Stride `(h, w)`.
    pub stride: (usize, usize),
    /// Zero padding `(h, w)` on each side.
    pub padding: (usize, usize),
    /// Dilation `(h, w)`.
    pub dilation: (usize, usize),
}

impl Window2d {
    /// Square window with the given kernel, stride and padding, dilation 1.
    pub fn square(kernel: usize, stride: usize, padding: usize) -> Self {
        Self {
            kernel: (kernel, kernel),
            stride: (stride, stride),
            padding: (padding, padding),
            dilation: (1, 1),
        }
    }

    /// Output size for an `h × w` input (floor mode, as PyTorch with `ceil_mode = false`).
    pub fn output(&self, h: usize, w: usize) -> Result<(usize, usize)> {
        let axis = |n: usize, k: usize, s: usize, p: usize, d: usize| -> Result<usize> {
            if k == 0 || s == 0 || d == 0 {
                return Err(shape_err(format!(
                    "window {self:?}: kernel, stride and dilation must be non-zero"
                )));
            }
            let span = d.checked_mul(k - 1).and_then(|v| v.checked_add(1));
            let padded = p.checked_mul(2).and_then(|v| v.checked_add(n));
            let (Some(span), Some(padded)) = (span, padded) else {
                return Err(shape_err(format!("window {self:?} overflows for a {h}x{w} input")));
            };
            if padded < span {
                return Err(shape_err(format!("window {self:?} does not fit a {h}x{w} input")));
            }
            Ok((padded - span) / s + 1)
        };
        Ok((
            axis(h, self.kernel.0, self.stride.0, self.padding.0, self.dilation.0)?,
            axis(w, self.kernel.1, self.stride.1, self.padding.1, self.dilation.1)?,
        ))
    }

    pub(crate) fn spec(&self) -> Spec {
        Spec::new()
            .u32("KH", self.kernel.0 as u32)
            .u32("KW", self.kernel.1 as u32)
            .u32("SH", self.stride.0 as u32)
            .u32("SW", self.stride.1 as u32)
            .i32("PH", self.padding.0 as i32)
            .i32("PW", self.padding.1 as i32)
            .u32("DH", self.dilation.0 as u32)
            .u32("DW", self.dilation.1 as u32)
    }

    pub(crate) fn check_limits(&self) -> Result<()> {
        if [self.kernel, self.stride, self.padding, self.dilation]
            .iter()
            .any(|&(a, b)| a > 1 << 16 || b > 1 << 16)
        {
            return Err(shape_err(format!("window {self:?} is implausibly large")));
        }
        Ok(())
    }
}

/// Maximum kernel dimension supported by the separable `16×16` shared-memory tiled stride-1 max-pool path.
pub(crate) const TILED_MAX_K: usize = 7;
/// Maximum `vec4` units (`h * (w / 4)`) per plane for the single-workgroup whole-plane `vec4` stride-1
/// max-pool path (256 units = 128-thread WG covering `20×20` SPPF through `32×32`; 512 units = 256-thread WG
/// covering `40×40` SPPF at 1280px when the device's workgroup storage holds the tile).
pub(crate) const PLANE_VEC4_SMALL_CAP: usize = 256;
pub(crate) const PLANE_VEC4_LARGE_CAP: usize = 512;

/// Odd symmetric kernel widths supported by the `vec4` same-padded stride-1 max-pool kernels (`3×3 p1`,
/// `5×5 p2`, `7×7 p3`, where `ow == w` implies `2 * pad == k - 1` and halo fits in 1 `vec4` per side).
pub(crate) fn is_same_vec4_k(k: usize) -> bool {
    matches!(k, 3 | 5 | 7)
}

/// Selects `(plane_cap, workgroup_size)` for whole-plane `vec4` pooling when `hw4` fits in workgroup storage
/// (`smem_per_unit` bytes per `vec4` slot).
pub(crate) fn plane_vec4_plan(ctx: &GpuContext, hw4: usize, smem_per_unit: u32) -> Option<(u32, u32)> {
    let (cap, wg) = if hw4 <= PLANE_VEC4_SMALL_CAP {
        (PLANE_VEC4_SMALL_CAP as u32, 128u32)
    } else if hw4 <= PLANE_VEC4_LARGE_CAP {
        (PLANE_VEC4_LARGE_CAP as u32, 256u32)
    } else {
        return None;
    };
    (cap.saturating_mul(smem_per_unit) <= ctx.caps().max_workgroup_storage).then_some((cap, wg))
}

/// Computes a 2-D tile dispatch grid for `planes × dim_y × dim_x` with `(tx, ty)` tile size and `wg` threads.
pub(crate) fn tile_grid(
    ctx: &GpuContext,
    planes: usize,
    dim_y: usize,
    dim_x: usize,
    tx: usize,
    ty: usize,
    wg: u32,
) -> Option<(usize, usize, usize, [u32; 3])> {
    let (tiles_x, tiles_y) = (dim_x.div_ceil(tx), dim_y.div_ceil(ty));
    let total_tiles = prod(&[planes, tiles_y, tiles_x]).ok()?;
    if total_tiles > u32::MAX as usize {
        return None;
    }
    let threads = (total_tiles as u64).checked_mul(wg as u64)?;
    let grid = ctx.grid_1d(threads, wg).ok()?;
    Some((total_tiles, tiles_x, tiles_y, grid))
}

/// Shared stride-1 fast-path dispatcher (`PLANE_VEC4` -> `TILED_VEC4` -> `TILED`) used by `max_pool2d`,
/// `max_pool2d_indices`, and `max_pool2d_backward`. Returns `Ok(true)` if a fast path was dispatched.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_stride1_maxpool(
    ctx: &GpuContext,
    def: &'static KernelDef,
    mode: Option<u32>,
    bufs: &[&wgpu::Buffer],
    (planes, h, w, oh, ow): (usize, usize, usize, usize, usize),
    (kh, kw): (usize, usize),
    (ph, pw): (usize, usize),
    half: bool,
    smem_per_unit: u32,
    has_neg_inf: bool,
    tile_dims: (usize, usize),
) -> Result<bool> {
    if h > i32::MAX as usize - 64 || w > i32::MAX as usize - 64 {
        return Ok(false);
    }
    let mk_spec = |flag: &'static str| {
        let mut s = Spec::new();
        if let Some(m) = mode {
            s = s.u32("MODE", m);
        }
        s.bool(flag, true).u32("KH", kh as u32).u32("KW", kw as u32).f16(half)
    };
    if is_same_vec4_k(kh) && is_same_vec4_k(kw) && oh == h && ow == w && w.is_multiple_of(4) {
        let w4 = w / 4;
        let hw4 = h * w4;
        if let Some((cap, wg)) = plane_vec4_plan(ctx, hw4, smem_per_unit)
            && planes <= u32::MAX as usize
            && let Some(threads) = (planes as u64).checked_mul(wg as u64)
            && let Ok(grid) = ctx.grid_1d(threads, wg)
        {
            let k = ctx.kernel(def, mk_spec("PLANE_VEC4").u32("PLANE_CAP", cap))?;
            let mut p = Params::new().uz(planes)?.uz(h)?.uz(w4)?.uz(hw4)?;
            if has_neg_inf {
                p = p.f(f32::NEG_INFINITY);
            }
            ctx.dispatch(&k, bufs, &p, grid)?;
            return Ok(true);
        }
        if let Some((total_tiles, tiles_x, tiles_y, grid)) = tile_grid(ctx, planes, h, w4, 8, 16, 128) {
            let k = ctx.kernel(def, mk_spec("TILED_VEC4"))?;
            let mut p = Params::new().uz(total_tiles)?.uz(h)?.uz(w4)?;
            if has_neg_inf {
                p = p.f(f32::NEG_INFINITY);
            }
            let p = p.uz(tiles_x)?.uz(tiles_y)?;
            ctx.dispatch(&k, bufs, &p, grid)?;
            return Ok(true);
        }
    }
    if (2..=TILED_MAX_K).contains(&kh)
        && (2..=TILED_MAX_K).contains(&kw)
        && let Some((total_tiles, tiles_x, tiles_y, grid)) =
            tile_grid(ctx, planes, tile_dims.0, tile_dims.1, 16, 16, 256)
    {
        let k = ctx.kernel(def, mk_spec("TILED"))?;
        let mut p = Params::new().uz(total_tiles)?.uz(h)?.uz(w)?.uz(oh)?.uz(ow)?;
        if has_neg_inf {
            p = p.f(f32::NEG_INFINITY);
        }
        let p = p.uz(ph)?.uz(pw)?.uz(tiles_x)?.uz(tiles_y)?;
        ctx.dispatch(&k, bufs, &p, grid)?;
        return Ok(true);
    }
    Ok(false)
}

const MAX_NAN_SCALAR: &str =
    "fn max_nan(a: f32, b: f32) -> f32 { return select(select(a, b, b > a || isnan1(b)), a, isnan1(a)); }\n";
const VI_HELPERS: &str = "struct VI { v: f32, i: i32 }\nstruct VI4 { v: vec4<f32>, i: vec4<i32> }\n\
fn pick_vi(a: VI, b: VI) -> VI { if (b.i < 0) { return a; } if (a.i < 0) { return b; } let take_b = !isnan1(a.v) && (isnan1(b.v) || b.v > a.v); return VI(select(a.v, b.v, take_b), select(a.i, b.i, take_b)); }\n\
fn take_vi4(av: vec4<f32>, ai: vec4<i32>, bv: vec4<f32>, bi: vec4<i32>) -> vec4<bool> { return (bi >= vec4<i32>(0)) & ((ai < vec4<i32>(0)) | (!isnan4(av) & (isnan4(bv) | (bv > av)))); }\n";
const VEC4_IDX_STORE: &str = "Y[out4] = vec4<T>(best); let bi_u = vec4<u32>(max(bi, vec4<i32>(0))); \
    YI[2u * out4] = vec4<u32>(bi_u.x, 0u, bi_u.y, 0u); YI[2u * out4 + 1u] = vec4<u32>(bi_u.z, 0u, bi_u.w, 0u);";

fn emit_horiz_tree(kw: u32, op: &str) -> String {
    match kw {
        3 => format!(
            "  let m12 = {op}(a1, a2); let m23 = {op}(a2, a3); let m34 = {op}(a3, a4); let r0 = {op}(a0, m12); let r1 = {op}(m12, a3); let r2 = {op}(m23, a4); let r3 = {op}(m34, a5);\n"
        ),
        5 => format!(
            "  let m234 = {op}({op}(a2, a3), a4); let m345 = {op}({op}(a3, a4), a5); let r0 = {op}({op}(a0, a1), m234); let r1 = {op}({op}(a1, a2), m345); let r2 = {op}(m234, {op}(a5, a6)); let r3 = {op}(m345, {op}(a6, a7));\n"
        ),
        7 => format!(
            "  let m3456 = {op}({op}(a3, a4), {op}(a5, a6)); let m23456 = {op}(a2, m3456); let m34567 = {op}(m3456, a7); let r0 = {op}({op}(a0, a1), m23456); let r1 = {op}(a1, {op}(m23456, a7)); let r2 = {op}(a2, {op}(m34567, a8)); let r3 = {op}(m34567, {op}(a8, a9));\n"
        ),
        _ => unreachable!("is_same_vec4_k only allows 3, 5, 7"),
    }
}

fn emit_horiz_vec4(kw: u32, with_idx: bool) -> String {
    let (pw, lanes) = (kw / 2, ['x', 'y', 'z', 'w']);
    let mut s = String::from(if with_idx {
        "fn horiz_vi_vec4(left: vec4<f32>, mid: vec4<f32>, right: vec4<f32>, b: i32, hl: bool, hr: bool) -> VI4 {\n"
    } else {
        "fn horiz_max_vec4(left: vec4<f32>, mid: vec4<f32>, right: vec4<f32>) -> vec4<f32> {\n"
    });
    let mut k = 0u32;
    let mut push = |val: String, idx: String| {
        let _ = if with_idx {
            writeln!(s, "  let a{k} = VI({val}, {idx});")
        } else {
            writeln!(s, "  let a{k} = {val};")
        };
        k += 1;
    };
    for d in (1..=pw).rev() {
        push(format!("left.{}", lanes[(4 - d) as usize]), format!("select(-1, b - {d}, hl)"));
    }
    for (j, &ch) in lanes.iter().enumerate() {
        push(format!("mid.{ch}"), format!("b + {j}"));
    }
    for d in 0..pw {
        push(format!("right.{}", lanes[d as usize]), format!("select(-1, b + {}, hr)", 4 + d));
    }
    s.push_str(&emit_horiz_tree(kw, if with_idx { "pick_vi" } else { "max_nan" }));
    s.push_str(if with_idx {
        "  return VI4(vec4<f32>(r0.v, r1.v, r2.v, r3.v), vec4<i32>(r0.i, r1.i, r2.i, r3.i));\n}\n"
    } else {
        "  return vec4<f32>(r0, r1, r2, r3);\n}\n"
    });
    s
}

fn vec4_pool_hdr(with_idx: bool, in_n: u32, h_n: u32, kw: u32) -> String {
    let rws: &[(&str, &str)] =
        if with_idx { &[("Y", "vec4<T>"), ("YI", "vec4<u32>")] } else { &[("Y", "vec4<T>")] };
    let sh_hi =
        if with_idx { format!("var<workgroup> sh_hi: array<vec4<i32>, {h_n}u>;\n") } else { String::new() };
    let extra = if with_idx {
        VI_HELPERS
    } else {
        concat!(
            "fn max_nan(a: f32, b: f32) -> f32 { return select(select(a, b, b > a || isnan1(b)), a, isnan1(a)); }\n",
            "fn max_nan4(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> { return select(select(a, b, (b > a) | isnan4(b)), a, isnan4(a)); }\n"
        )
    };
    format!(
        "{}var<workgroup> sh_in: array<vec4<f32>, {in_n}u>; var<workgroup> sh_h: array<vec4<f32>, {h_n}u>;\n{sh_hi}{WGSL_ISNAN1}{WGSL_ISNAN4}{extra}{}",
        emit_binds(&[("X", "vec4<T>")], rws),
        emit_horiz_vec4(kw, with_idx)
    )
}

/// Whole-plane `vec4` stride-1 same-padded max-pool (`!with_idx` = values only, `with_idx` = values + i64 indices).
pub(crate) fn gen_maxpool_plane_vec4(kh: u32, kw: u32, cap: u32, with_idx: bool) -> String {
    let (ph, wg) = (kh / 2, if cap > 256 { 256u32 } else { 128u32 });
    let h_step = if with_idx {
        "let r = horiz_vi_vec4(left, sh_in[u], right, i32(u << 2u), hl, hr); sh_h[u] = r.v; sh_hi[u] = r.i;"
    } else {
        "sh_h[u] = horiz_max_vec4(left, sh_in[u], right);"
    };
    let v_body = if with_idx {
        format!(
            "var best = neg_inf; var bi = vec4<i32>(-1); for (var ky = 0u; ky < {kh}u; ky++) {{ let iy = i32(y) + i32(ky) - {ph}; \
             if (iy >= 0 && iy < i32(h)) {{ let off = u32(iy) * w4 + x4; let rv = sh_h[off]; let ri = sh_hi[off]; let take = take_vi4(best, bi, rv, ri); best = select(best, rv, take); bi = select(bi, ri, take); }} }} \
             let out4 = base4 + u; {VEC4_IDX_STORE}"
        )
    } else {
        format!(
            "var m = neg_inf; for (var ky = 0u; ky < {kh}u; ky++) {{ let iy = i32(y) + i32(ky) - {ph}; \
             if (iy >= 0 && iy < i32(h)) {{ m = max_nan4(m, sh_h[u32(iy) * w4 + x4]); }} }} Y[base4 + u] = vec4<T>(m);"
        )
    };
    let b = |s: &mut String, base: &str, h_step: &str, v_body: &str, wg: u32| {
        let _ = writeln!(
            s,
            "{base}@compute @workgroup_size({wg}) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n  let p = wid.y * nwg.x + wid.x; let valid = p < pu(0u); let h = pu(1u); let w4 = pu(2u); let hw4 = pu(3u); let neg_inf = vec4<f32>(pf(4u)); let base4 = p * hw4;\n  if (valid) {{ for (var u = lid; u < hw4; u += {wg}u) {{ sh_in[u] = vec4<f32>(X[base4 + u]); }} }} workgroupBarrier();\n  if (valid) {{ for (var u = lid; u < hw4; u += {wg}u) {{ let y = u / w4; let x4 = u - y * w4; let hl = x4 > 0u; let hr = x4 + 1u < w4; var left = neg_inf; if (hl) {{ left = sh_in[u - 1u]; }} var right = neg_inf; if (hr) {{ right = sh_in[u + 1u]; }} {h_step} }} }}\n  workgroupBarrier(); if (!valid) {{ return; }} for (var u = lid; u < hw4; u += {wg}u) {{ let y = u / w4; let x4 = u - y * w4; {v_body} }}\n}}"
        );
    };
    let mut s = String::new();
    b(&mut s, &vec4_pool_hdr(with_idx, cap, cap, kw), h_step, &v_body, wg);
    s
}

/// Shared-memory `32×16` (`8×16` threads of `vec4`) separable stride-1 same-padded max-pool.
pub(crate) fn gen_maxpool_tiled_vec4(kh: u32, kw: u32, with_idx: bool) -> String {
    let (ph, load_h) = (kh / 2, 16 + kh - 1);
    let (load_n, h_n) = (load_h * 10, load_h * 8);
    let h_loop = if with_idx {
        format!(
            "let ly = idx >> 3u; let lx = idx & 7u; let iy = i32(ty0 + ly) - {ph}; let ix4 = tx4_0 + lx; \
             if (iy >= 0 && iy < i32(h) && ix4 < w4) {{ let row = ly * 10u + lx; let r = horiz_vi_vec4(sh_in[row], sh_in[row + 1u], sh_in[row + 2u], i32((u32(iy) * w4 + ix4) << 2u), ix4 > 0u, ix4 + 1u < w4); sh_h[idx] = r.v; sh_hi[idx] = r.i; }} \
             else {{ sh_h[idx] = neg_inf; sh_hi[idx] = vec4<i32>(-1); }}"
        )
    } else {
        "let row = (idx >> 3u) * 10u + (idx & 7u); sh_h[idx] = horiz_max_vec4(sh_in[row], sh_in[row + 1u], sh_in[row + 2u]);".into()
    };
    let v_body = if with_idx {
        format!(
            "let col = lid.y * 8u + lid.x; var best = sh_h[col]; var bi = sh_hi[col]; \
             for (var ky = 1u; ky < {kh}u; ky++) {{ let off = (lid.y + ky) * 8u + lid.x; let rv = sh_h[off]; let ri = sh_hi[off]; let take = take_vi4(best, bi, rv, ri); best = select(best, rv, take); bi = select(bi, ri, take); }} \
             let out4 = base4 + oy * w4 + ox4; {VEC4_IDX_STORE}"
        )
    } else {
        format!(
            "var m = sh_h[lid.y * 8u + lid.x]; for (var ky = 1u; ky < {kh}u; ky++) {{ m = max_nan4(m, sh_h[(lid.y + ky) * 8u + lid.x]); }} Y[base4 + oy * w4 + ox4] = vec4<T>(m);"
        )
    };
    format!(
        "{}@compute @workgroup_size(8, 16) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let tile_id = wid.y * nwg.x + wid.x; let valid = tile_id < pu(0u); let h = pu(1u); let w4 = pu(2u); let neg_inf = vec4<f32>(pf(3u)); let tiles_x = pu(4u); let tiles_y = pu(5u);\n\
         \x20 let tx4_0 = (tile_id % tiles_x) * 8u; let tmp = tile_id / tiles_x; let ty0 = (tmp % tiles_y) * 16u; let base4 = (tmp / tiles_y) * h * w4; let tid = lid.y * 8u + lid.x;\n\
         \x20 if (valid) {{ for (var idx = tid; idx < {load_n}u; idx += 128u) {{\n\
         \x20   let ly = idx / 10u; let iy = i32(ty0 + ly) - {ph}; let ix4 = i32(tx4_0 + idx - ly * 10u) - 1;\n\
         \x20   if (iy >= 0 && iy < i32(h) && ix4 >= 0 && ix4 < i32(w4)) {{ sh_in[idx] = vec4<f32>(X[base4 + u32(iy) * w4 + u32(ix4)]); }} else {{ sh_in[idx] = neg_inf; }}\n  }} }}\n\
         \x20 workgroupBarrier(); if (valid) {{ for (var idx = tid; idx < {h_n}u; idx += 128u) {{ {h_loop} }} }}\n\
         \x20 workgroupBarrier(); if (!valid) {{ return; }}\n\
         \x20 let ox4 = tx4_0 + lid.x; let oy = ty0 + lid.y; if (oy < h && ox4 < w4) {{ {v_body} }}\n}}\n",
        vec4_pool_hdr(with_idx, load_n, h_n, kw),
    )
}

/// Shared-memory separable `16×16` tiled stride-1 max-pool (`!with_idx` = values only, `with_idx` = values + i64 indices).
pub(crate) fn gen_maxpool_tiled_16x16(with_idx: bool) -> String {
    let rws: &[(&str, &str)] = if with_idx { &[("Y", "T"), ("YI", "u32")] } else { &[("Y", "T")] };
    let (hdr, sh_i, ld_ok, ld_oob, h_body, v_body) = if with_idx {
        (
            format!("{WGSL_ISNAN1}{WGSL_ISNAN4}{VI_HELPERS}"),
            "var<workgroup> sh_in_i: array<i32, LOAD_N>; var<workgroup> sh_h_i: array<i32, H_N>;\n",
            "let at = iy * i32(w) + ix; sh_in[idx] = f32(X[base + u32(at)]); sh_in_i[idx] = at;",
            "sh_in[idx] = neg_inf; sh_in_i[idx] = -1;",
            "var best = VI(sh_in[row], sh_in_i[row]); for (var kx = 1u; kx < KW; kx++) { best = pick_vi(best, VI(sh_in[row + kx], sh_in_i[row + kx])); } sh_h[idx] = best.v; sh_h_i[idx] = best.i;",
            "let col = lid.y * 16u + lid.x; var best = VI(sh_h[col], sh_h_i[col]); for (var ky = 1u; ky < KH; ky++) { let off = (lid.y + ky) * 16u + lid.x; best = pick_vi(best, VI(sh_h[off], sh_h_i[off])); } \
             let out_i = (p * oh + oy) * ow + ox; Y[out_i] = T(best.v); YI[2u * out_i] = u32(max(best.i, 0)); YI[2u * out_i + 1u] = 0u;",
        )
    } else {
        (
            format!("{WGSL_ISNAN1}{MAX_NAN_SCALAR}"),
            "",
            "sh_in[idx] = f32(X[base + u32(iy) * w + u32(ix)]);",
            "sh_in[idx] = neg_inf;",
            "var m = sh_in[row]; for (var kx = 1u; kx < KW; kx++) { m = max_nan(m, sh_in[row + kx]); } sh_h[idx] = m;",
            "var m = sh_h[lid.y * 16u + lid.x]; for (var ky = 1u; ky < KH; ky++) { m = max_nan(m, sh_h[(lid.y + ky) * 16u + lid.x]); } Y[(p * oh + oy) * ow + ox] = T(m);",
        )
    };
    format!(
        "{hdr}{}const LOAD_H: u32 = 16u + KH - 1u; const LOAD_W: u32 = 16u + KW - 1u; const LOAD_N: u32 = LOAD_H * LOAD_W; const H_N: u32 = LOAD_H * 16u;\n\
         var<workgroup> sh_in: array<f32, LOAD_N>; var<workgroup> sh_h: array<f32, H_N>;\n{sh_i}\
         @compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let tile_id = wid.y * nwg.x + wid.x; let valid = tile_id < pu(0u); let h = pu(1u); let w = pu(2u); let oh = pu(3u); let ow = pu(4u);\n\
         \x20 let neg_inf = pf(5u); let ph = i32(pu(6u)); let pw = i32(pu(7u)); let tiles_x = pu(8u); let tiles_y = pu(9u);\n\
         \x20 let tx0 = (tile_id % tiles_x) * 16u; let tmp = tile_id / tiles_x; let ty0 = (tmp % tiles_y) * 16u; let p = tmp / tiles_y; let base = p * h * w; let tid = lid.y * 16u + lid.x;\n\
         \x20 if (valid) {{ for (var idx = tid; idx < LOAD_N; idx += 256u) {{ let iy = i32(ty0 + idx / LOAD_W) - ph; let ix = i32(tx0 + idx % LOAD_W) - pw;\n\
         \x20   if (iy >= 0 && iy < i32(h) && ix >= 0 && ix < i32(w)) {{ {ld_ok} }} else {{ {ld_oob} }} }} }}\n\
         \x20 workgroupBarrier(); if (valid) {{ for (var idx = tid; idx < H_N; idx += 256u) {{ let row = (idx / 16u) * LOAD_W + idx % 16u; {h_body} }} }}\n\
         \x20 workgroupBarrier(); if (!valid) {{ return; }}\n\
         \x20 let ox = tx0 + lid.x; let oy = ty0 + lid.y; if (oy < oh && ox < ow) {{ {v_body} }}\n}}\n",
        emit_binds(&[("X", "T")], rws),
    )
}

fn gen_maxpool(spec: &Spec) -> String {
    let (kh, kw) = (spec.get_u32("KH", 5), spec.get_u32("KW", 5));
    if spec.get_bool("S2_VEC4") {
        format!(
            "{WGSL_ISNAN1}{MAX_NAN_SCALAR}{}{WGSL_MAIN_1D}\
             \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
             \x20 let w2 = pu(1u); let in0 = (i / w2) * (2u * w2) + (i % w2); let r0 = vec4<f32>(X[in0]); let r1 = vec4<f32>(X[in0 + w2]);\n\
             \x20 Y[i] = vec2<T>(T(max_nan(max_nan(r0.x, r0.y), max_nan(r1.x, r1.y))), T(max_nan(max_nan(r0.z, r0.w), max_nan(r1.z, r1.w))));\n}}\n",
            emit_binds(&[("X", "vec4<T>")], &[("Y", "vec2<T>")]),
        )
    } else if spec.get_bool("PLANE_VEC4") {
        gen_maxpool_plane_vec4(kh, kw, spec.get_u32("PLANE_CAP", PLANE_VEC4_SMALL_CAP as u32), false)
    } else if spec.get_bool("TILED_VEC4") {
        gen_maxpool_tiled_vec4(kh, kw, false)
    } else if spec.get_bool("TILED") {
        gen_maxpool_tiled_16x16(false)
    } else {
        include_str!("../shaders/maxpool.wgsl").into()
    }
}

/// Bounds check for precompiling `"max_pool2d"` (and tiled `"pool_idx"` / `"pool_bw_idx"`) from a kernel list.
pub(crate) fn maxpool_fits(spec: &Spec) -> bool {
    let k_ok = |f: fn(usize) -> bool| {
        matches!(spec.get("KH"), Some(SpecVal::U32(k)) if f(k as usize))
            && matches!(spec.get("KW"), Some(SpecVal::U32(k)) if f(k as usize))
    };
    if spec.get_bool("PLANE_VEC4") {
        matches!(spec.get("PLANE_CAP"), Some(SpecVal::U32(256 | 512))) && k_ok(is_same_vec4_k)
    } else if spec.get_bool("TILED_VEC4") {
        k_ok(is_same_vec4_k)
    } else if spec.get_bool("TILED") {
        k_ok(|k| (2..=TILED_MAX_K).contains(&k))
    } else {
        true
    }
}

static MAXPOOL: KernelDef = KernelDef {
    name: "max_pool2d",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_maxpool),
};

/// `max_pool2d` over `planes = N·C` planes of `h × w`; padded positions are ignored (−∞) and NaN wins
/// (matching the CPU reference and [`super::pool_grad::max_pool2d_indices`]).
#[allow(clippy::too_many_arguments)]
pub fn max_pool2d(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    planes: usize,
    h: usize,
    w: usize,
    win: &Window2d,
    dtype: DType,
) -> Result<(usize, usize)> {
    check_dtype(ctx, dtype, "max_pool2d")?;
    win.check_limits()?;
    if win.padding.0 * 2 > win.kernel.0 || win.padding.1 * 2 > win.kernel.1 {
        return Err(shape_err(format!("max_pool2d: padding must be at most half the kernel, got {win:?}")));
    }
    let (oh, ow) = win.output(h, w)?;
    let in_elems = prod(&[planes, h, w])?;
    let n = prod(&[planes, oh, ow])?;
    check_buf(x, in_elems, dtype, "max_pool2d input")?;
    check_buf(y, n, dtype, "max_pool2d output")?;
    if n == 0 {
        return Ok((oh, ow));
    }
    if in_elems > u32::MAX as usize || n > u32::MAX as usize {
        return Err(GpuError::Limit("max_pool2d: tensor exceeds u32 indexing".into()));
    }
    if h > i32::MAX as usize - 2 * win.padding.0 || w > i32::MAX as usize - 2 * win.padding.1 {
        return Err(GpuError::Limit("max_pool2d: plane dimensions exceed i32 indexing".into()));
    }
    let half = dtype == DType::F16;
    if *win == Window2d::square(2, 2, 0) && h == 2 * oh && w == 2 * ow && ow.is_multiple_of(2) {
        let w2 = ow / 2;
        let units = planes * oh * w2;
        let k = ctx.kernel(&MAXPOOL, Spec::new().bool("S2_VEC4", true).f16(half))?;
        let p = Params::new().uz(units)?.uz(w2)?;
        ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(units as u64, 256)?)?;
        return Ok((oh, ow));
    }
    if win.stride == (1, 1)
        && win.dilation == (1, 1)
        && try_stride1_maxpool(
            ctx,
            &MAXPOOL,
            None,
            &[x, y],
            (planes, h, w, oh, ow),
            win.kernel,
            win.padding,
            half,
            32,
            true,
            (oh, ow),
        )?
    {
        return Ok((oh, ow));
    }
    let k = ctx.kernel(&MAXPOOL, win.spec().f16(half))?;
    let p = Params::new().uz(n)?.uz(h)?.uz(w)?.uz(oh)?.uz(ow)?.f(f32::NEG_INFINITY);
    ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(n as u64, 256)?)?;
    Ok((oh, ow))
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&MAXPOOL, &SPPF_MAXPOOL3];

const SPPF_VEC4_TINY_CAP: u32 = 100; // 2 * 100 * 16 = 3,200 B (~3.1 KiB, covers 20x20 & 12x20)
const SPPF_SCALAR_CAPS: [u32; 4] = [256, 512, 1024, 2048];
const SPPF_TILED_SMEM_BYTES: u32 = (28 * 28 + 28 * 24) * 4; // 5,824 B

fn sppf_vec4_plan(ctx: &GpuContext, hw4: usize) -> Option<(u32, u32)> {
    let (cap, wg) = if hw4 <= SPPF_VEC4_TINY_CAP as usize {
        (SPPF_VEC4_TINY_CAP, 128u32)
    } else if hw4 <= PLANE_VEC4_SMALL_CAP {
        (PLANE_VEC4_SMALL_CAP as u32, 128u32)
    } else if hw4 <= PLANE_VEC4_LARGE_CAP {
        (PLANE_VEC4_LARGE_CAP as u32, 256u32)
    } else {
        return None;
    };
    (cap.saturating_mul(32) <= ctx.caps().max_workgroup_storage).then_some((cap, wg))
}

fn sppf_scalar_plan(ctx: &GpuContext, hw: usize) -> Option<(u32, u32)> {
    let cap = SPPF_SCALAR_CAPS.into_iter().find(|&c| hw <= c as usize)?;
    let wg = if cap <= 256 { 128u32 } else { 256u32 };
    (cap.saturating_mul(8) <= ctx.caps().max_workgroup_storage).then_some((cap, wg))
}

fn gen_sppf_vec4(cap: u32) -> String {
    let wg = if cap > 256 { 256u32 } else { 128u32 };
    let hdr = format!(
        "{}var<workgroup> sh_a: array<vec4<f32>, {cap}u>; var<workgroup> sh_b: array<vec4<f32>, {cap}u>;\n\
         {WGSL_ISNAN1}{WGSL_ISNAN4}\
         fn max_nan(a: f32, b: f32) -> f32 {{ return select(select(a, b, b > a || isnan1(b)), a, isnan1(a)); }}\n\
         fn max_nan4(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {{ return select(select(a, b, (b > a) | isnan4(b)), a, isnan4(a)); }}\n\
         {}",
        emit_binds(&[("X", "vec4<T>")], &[("Y", "vec4<T>")]),
        emit_horiz_vec4(5, false),
    );
    if cap <= wg {
        // Every active thread owns exactly one vec4 slot: hoist geometry & clamp vertical indices once.
        let stage = |s: u32, write_back: bool| {
            let store_sh = if write_back { " sh_a[lid] = m;" } else { "" };
            let bar_end = if write_back { "\n  workgroupBarrier();" } else { "" };
            format!(
                "  if (live) {{ let left = select(neg_inf, sh_a[l_idx], hl); let right = select(neg_inf, sh_a[r_idx], hr); sh_b[lid] = horiz_max_vec4(left, sh_a[lid], right); }}\n\
                 \x20 workgroupBarrier();\n\
                 \x20 if (live) {{ let m = max_nan4(max_nan4(max_nan4(max_nan4(sh_b[r0], sh_b[r1]), sh_b[lid]), sh_b[r3]), sh_b[r4]);{store_sh} Y[y_base4 + {s}u * c_stride4 + lid] = vec4<T>(m); }}{bar_end}\n"
            )
        };
        return format!(
            "{hdr}@compute @workgroup_size({wg}) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
             \x20 let p = wid.y * nwg.x + wid.x; let c = pu(1u); let h = pu(2u); let w4 = pu(3u); let hw4 = pu(4u); let neg_inf = vec4<f32>(pf(5u));\n\
             \x20 let live = p < pu(0u) && lid < hw4;\n\
             \x20 let bi = p / c; let ci = p - bi * c; let x_base4 = p * hw4; let y_base4 = (bi * 4u * c + ci) * hw4; let c_stride4 = c * hw4;\n\
             \x20 let y = lid / w4; let x4 = lid - y * w4; let hl = x4 > 0u; let hr = x4 + 1u < w4;\n\
             \x20 let l_idx = select(0u, lid - 1u, hl); let r_idx = select(0u, lid + 1u, hr);\n\
             \x20 let yi = i32(y); let h_max = i32(h) - 1;\n\
             \x20 let r0 = u32(max(yi - 2, 0)) * w4 + x4; let r1 = u32(max(yi - 1, 0)) * w4 + x4;\n\
             \x20 let r3 = u32(min(yi + 1, h_max)) * w4 + x4; let r4 = u32(min(yi + 2, h_max)) * w4 + x4;\n\
             \x20 if (live) {{ let v = vec4<f32>(X[x_base4 + lid]); sh_a[lid] = v; Y[y_base4 + lid] = vec4<T>(v); }}\n\
             \x20 workgroupBarrier();\n{}{}{}}}\n",
            stage(1, true),
            stage(2, true),
            stage(3, false),
        );
    }
    // Unroll the 3 pooling stages so every `workgroupBarrier()` sits in top-level uniform control flow
    // (FXC rejects `workgroupBarrier()` inside loops / `if (s < 3u)` with error X3663).
    let stage = |s: u32, write_back: bool| {
        let store_sh = if write_back { " sh_a[u] = m;" } else { "" };
        let bar_end = if write_back { "\n  workgroupBarrier();" } else { "" };
        format!(
            "  if (valid) {{ for (var u = lid; u < hw4; u += {wg}u) {{ let y = u / w4; let x4 = u - y * w4; let hl = x4 > 0u; let hr = x4 + 1u < w4; let left = select(neg_inf, sh_a[select(0u, u - 1u, hl)], hl); let right = select(neg_inf, sh_a[select(0u, u + 1u, hr)], hr); sh_b[u] = horiz_max_vec4(left, sh_a[u], right); }} }}\n\
             \x20 workgroupBarrier();\n\
             \x20 if (valid) {{ let dst_base4 = y_base4 + {s}u * c_stride4; for (var u = lid; u < hw4; u += {wg}u) {{ let y = u / w4; let x4 = u - y * w4; let yi = i32(y); let r0 = u32(max(yi - 2, 0)) * w4 + x4; let r1 = u32(max(yi - 1, 0)) * w4 + x4; let r3 = u32(min(yi + 1, h_max)) * w4 + x4; let r4 = u32(min(yi + 2, h_max)) * w4 + x4; let m = max_nan4(max_nan4(max_nan4(max_nan4(sh_b[r0], sh_b[r1]), sh_b[u]), sh_b[r3]), sh_b[r4]);{store_sh} Y[dst_base4 + u] = vec4<T>(m); }} }}{bar_end}\n"
        )
    };
    format!(
        "{hdr}@compute @workgroup_size({wg}) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let p = wid.y * nwg.x + wid.x; let valid = p < pu(0u); let c = pu(1u); let h = pu(2u); let w4 = pu(3u); let hw4 = pu(4u); let neg_inf = vec4<f32>(pf(5u));\n\
         \x20 let bi = p / c; let ci = p - bi * c; let x_base4 = p * hw4; let y_base4 = (bi * 4u * c + ci) * hw4; let c_stride4 = c * hw4; let h_max = i32(h) - 1;\n\
         \x20 if (valid) {{ for (var u = lid; u < hw4; u += {wg}u) {{ let v = vec4<f32>(X[x_base4 + u]); sh_a[u] = v; Y[y_base4 + u] = vec4<T>(v); }} }}\n\
         \x20 workgroupBarrier();\n{}{}{}}}\n",
        stage(1, true),
        stage(2, true),
        stage(3, false),
    )
}

fn gen_sppf_scalar(cap: u32) -> String {
    let wg = if cap <= 256 { 128u32 } else { 256u32 };
    let stage = |s: u32, write_back: bool| {
        let store_sh = if write_back { " sh_a[u] = m;" } else { "" };
        let bar_end = if write_back { "\n  workgroupBarrier();" } else { "" };
        format!(
            "  if (valid) {{ for (var u = lid; u < hw; u += {wg}u) {{ let y = u / w; let x = u - y * w; let row = y * w; var m = neg_inf; for (var dx = -2; dx <= 2; dx++) {{ let ix = i32(x) + dx; if (ix >= 0 && ix < i32(w)) {{ m = max_nan(m, sh_a[row + u32(ix)]); }} }} sh_b[u] = m; }} }}\n\
             \x20 workgroupBarrier();\n\
             \x20 if (valid) {{ let dst_base = y_base + {s}u * c_stride; for (var u = lid; u < hw; u += {wg}u) {{ let y = u / w; let x = u - y * w; var m = neg_inf; for (var dy = -2; dy <= 2; dy++) {{ let iy = i32(y) + dy; if (iy >= 0 && iy < i32(h)) {{ m = max_nan(m, sh_b[u32(iy) * w + x]); }} }}{store_sh} Y[dst_base + u] = T(m); }} }}{bar_end}\n"
        )
    };
    format!(
        "{WGSL_ISNAN1}{MAX_NAN_SCALAR}{}var<workgroup> sh_a: array<f32, {cap}u>; var<workgroup> sh_b: array<f32, {cap}u>;\n\
         @compute @workgroup_size({wg}) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let p = wid.y * nwg.x + wid.x; let valid = p < pu(0u); let c = pu(1u); let h = pu(2u); let w = pu(3u); let hw = pu(4u); let neg_inf = pf(5u);\n\
         \x20 let bi = p / c; let ci = p - bi * c; let x_base = p * hw; let y_base = (bi * 4u * c + ci) * hw; let c_stride = c * hw;\n\
         \x20 if (valid) {{ for (var u = lid; u < hw; u += {wg}u) {{ let v = f32(X[x_base + u]); sh_a[u] = v; Y[y_base + u] = T(v); }} }}\n\
         \x20 workgroupBarrier();\n{}{}{}}}\n",
        emit_binds(&[("X", "T")], &[("Y", "T")]),
        stage(1, true),
        stage(2, true),
        stage(3, false),
    )
}

fn gen_sppf_tiled() -> String {
    format!(
        "{WGSL_ISNAN1}{MAX_NAN_SCALAR}\
         fn max5(a0: f32, a1: f32, a2: f32, a3: f32, a4: f32) -> f32 {{ return max_nan(max_nan(max_nan(max_nan(a0, a1), a2), a3), a4); }}\n\
         {}var<workgroup> sh_a: array<f32, 784u>; var<workgroup> sh_b: array<f32, 672u>;\n\
         @compute @workgroup_size(16, 16) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let tile_id = wid.y * nwg.x + wid.x; let valid = tile_id < pu(0u); let c = pu(1u); let h = pu(2u); let w = pu(3u);\n\
         \x20 let tiles_x = pu(4u); let tiles_y = pu(5u); let neg_inf = pf(6u);\n\
         \x20 let tx0 = (tile_id % tiles_x) * 16u; let tmp = tile_id / tiles_x; let ty0 = (tmp % tiles_y) * 16u; let p = tmp / tiles_y;\n\
         \x20 let bi = p / c; let ci = p - bi * c; let hw = h * w; let x_base = p * hw; let y_base = (bi * 4u * c + ci) * hw; let c_stride = c * hw;\n\
         \x20 let tid = lid.y * 16u + lid.x; let ox = tx0 + lid.x; let oy = ty0 + lid.y; let in_out = valid && oy < h && ox < w; let out_off = oy * w + ox;\n\
         \x20 if (valid) {{ for (var idx = tid; idx < 784u; idx += 256u) {{ let ly = idx / 28u; let lx = idx - ly * 28u; let iy = i32(ty0 + ly) - 6; let ix = i32(tx0 + lx) - 6;\n\
         \x20   if (iy >= 0 && iy < i32(h) && ix >= 0 && ix < i32(w)) {{ sh_a[idx] = f32(X[x_base + u32(iy) * w + u32(ix)]); }} else {{ sh_a[idx] = neg_inf; }} }} }}\n\
         \x20 workgroupBarrier();\n\
         \x20 if (in_out) {{ Y[y_base + out_off] = T(sh_a[(lid.y + 6u) * 28u + (lid.x + 6u)]); }}\n\
         \x20 if (valid) {{ for (var idx = tid; idx < 672u; idx += 256u) {{ let ly = idx / 24u; let lx = idx - ly * 24u; let r = ly * 28u + lx; sh_b[idx] = max5(sh_a[r], sh_a[r + 1u], sh_a[r + 2u], sh_a[r + 3u], sh_a[r + 4u]); }} }}\n\
         \x20 workgroupBarrier();\n\
         \x20 if (valid) {{ for (var idx = tid; idx < 576u; idx += 256u) {{ let ly = idx / 24u; let lx = idx - ly * 24u; let gy = i32(ty0 + ly) - 4; let gx = i32(tx0 + lx) - 4;\n\
         \x20   if (gy >= 0 && gy < i32(h) && gx >= 0 && gx < i32(w)) {{ sh_a[idx] = max5(sh_b[ly * 24u + lx], sh_b[(ly + 1u) * 24u + lx], sh_b[(ly + 2u) * 24u + lx], sh_b[(ly + 3u) * 24u + lx], sh_b[(ly + 4u) * 24u + lx]); }} else {{ sh_a[idx] = neg_inf; }} }} }}\n\
         \x20 workgroupBarrier();\n\
         \x20 if (in_out) {{ Y[y_base + c_stride + out_off] = T(sh_a[(lid.y + 4u) * 24u + (lid.x + 4u)]); }}\n\
         \x20 if (valid) {{ for (var idx = tid; idx < 480u; idx += 256u) {{ let ly = idx / 20u; let lx = idx - ly * 20u; let r = ly * 24u + lx; sh_b[idx] = max5(sh_a[r], sh_a[r + 1u], sh_a[r + 2u], sh_a[r + 3u], sh_a[r + 4u]); }} }}\n\
         \x20 workgroupBarrier();\n\
         \x20 if (valid) {{ for (var idx = tid; idx < 400u; idx += 256u) {{ let ly = idx / 20u; let lx = idx - ly * 20u; let gy = i32(ty0 + ly) - 2; let gx = i32(tx0 + lx) - 2;\n\
         \x20   if (gy >= 0 && gy < i32(h) && gx >= 0 && gx < i32(w)) {{ sh_a[idx] = max5(sh_b[ly * 20u + lx], sh_b[(ly + 1u) * 20u + lx], sh_b[(ly + 2u) * 20u + lx], sh_b[(ly + 3u) * 20u + lx], sh_b[(ly + 4u) * 20u + lx]); }} else {{ sh_a[idx] = neg_inf; }} }} }}\n\
         \x20 workgroupBarrier();\n\
         \x20 if (in_out) {{ Y[y_base + 2u * c_stride + out_off] = T(sh_a[(lid.y + 2u) * 20u + (lid.x + 2u)]); }}\n\
         \x20 if (valid) {{ for (var idx = tid; idx < 320u; idx += 256u) {{ let ly = idx / 16u; let lx = idx - ly * 16u; let r = ly * 20u + lx; sh_b[idx] = max5(sh_a[r], sh_a[r + 1u], sh_a[r + 2u], sh_a[r + 3u], sh_a[r + 4u]); }} }}\n\
         \x20 workgroupBarrier();\n\
         \x20 if (in_out) {{ Y[y_base + 3u * c_stride + out_off] = T(max5(sh_b[lid.y * 16u + lid.x], sh_b[(lid.y + 1u) * 16u + lid.x], sh_b[(lid.y + 2u) * 16u + lid.x], sh_b[(lid.y + 3u) * 16u + lid.x], sh_b[(lid.y + 4u) * 16u + lid.x])); }}\n}}\n",
        emit_binds(&[("X", "T")], &[("Y", "T")]),
    )
}

fn gen_sppf_maxpool3(spec: &Spec) -> String {
    match spec.get_u32("MODE", 0) {
        0 => gen_sppf_vec4(spec.get_u32("PLANE_CAP", SPPF_VEC4_TINY_CAP)),
        1 => gen_sppf_scalar(spec.get_u32("PLANE_CAP", 256)),
        _ => gen_sppf_tiled(),
    }
}

/// Bounds check for precompiling `"sppf_maxpool3"` from a kernel list.
pub(crate) fn sppf_maxpool3_fits(spec: &Spec) -> bool {
    match spec.get("MODE") {
        Some(SpecVal::U32(0)) => matches!(
            spec.get("PLANE_CAP"),
            Some(SpecVal::U32(c)) if c == SPPF_VEC4_TINY_CAP || c == PLANE_VEC4_SMALL_CAP as u32 || c == PLANE_VEC4_LARGE_CAP as u32
        ),
        Some(SpecVal::U32(1)) => {
            matches!(spec.get("PLANE_CAP"), Some(SpecVal::U32(c)) if SPPF_SCALAR_CAPS.contains(&c))
        }
        Some(SpecVal::U32(2)) => true,
        _ => false,
    }
}

static SPPF_MAXPOOL3: KernelDef = KernelDef {
    name: "sppf_maxpool3",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_sppf_maxpool3),
};

/// Fused single-dispatch 3-stage `5×5` stride-1 pad-2 max-pool-and-concat:
/// `[B, C, H, W] -> [B, 4*C, H, W]` matching `cat([x, p(x), p(p(x)), p(p(p(x)))], dim=1)` bit for bit
/// (including `NaN` propagation) for `F32` and `F16`.
#[allow(clippy::too_many_arguments)]
pub fn sppf_maxpool3(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    [b, c, h, w]: [usize; 4],
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "sppf_maxpool3")?;
    let hw = prod(&[h, w])?;
    let planes = prod(&[b, c])?;
    let in_elems = prod(&[planes, hw])?;
    let out_elems = prod(&[4, in_elems])?;
    check_buf(x, in_elems, dtype, "sppf_maxpool3 input")?;
    check_buf(y, out_elems, dtype, "sppf_maxpool3 output")?;
    if out_elems == 0 {
        return Ok(());
    }
    if out_elems > u32::MAX as usize {
        return Err(GpuError::Limit("sppf_maxpool3: tensor exceeds u32 indexing".into()));
    }
    if h > i32::MAX as usize - 64 || w > i32::MAX as usize - 64 {
        return Err(GpuError::Limit("sppf_maxpool3: plane dimensions exceed i32 indexing".into()));
    }
    let half = dtype == DType::F16;
    if w.is_multiple_of(4) {
        let w4 = w / 4;
        let hw4 = h * w4;
        if let Some((cap, wg)) = sppf_vec4_plan(ctx, hw4)
            && let Some(threads) = (planes as u64).checked_mul(wg as u64)
            && let Ok(grid) = ctx.grid_1d(threads, wg)
        {
            let k = ctx.kernel(&SPPF_MAXPOOL3, Spec::new().u32("MODE", 0).u32("PLANE_CAP", cap).f16(half))?;
            let p = Params::new().uz(planes)?.uz(c)?.uz(h)?.uz(w4)?.uz(hw4)?.f(f32::NEG_INFINITY);
            return ctx.dispatch(&k, &[x, y], &p, grid);
        }
    }
    if let Some((cap, wg)) = sppf_scalar_plan(ctx, hw)
        && let Some(threads) = (planes as u64).checked_mul(wg as u64)
        && let Ok(grid) = ctx.grid_1d(threads, wg)
    {
        let k = ctx.kernel(&SPPF_MAXPOOL3, Spec::new().u32("MODE", 1).u32("PLANE_CAP", cap).f16(half))?;
        let p = Params::new().uz(planes)?.uz(c)?.uz(h)?.uz(w)?.uz(hw)?.f(f32::NEG_INFINITY);
        return ctx.dispatch(&k, &[x, y], &p, grid);
    }
    if ctx.caps().max_workgroup_storage < SPPF_TILED_SMEM_BYTES {
        return Err(GpuError::Limit("sppf_maxpool3: insufficient workgroup storage".into()));
    }
    let (total_tiles, tiles_x, tiles_y, grid) = tile_grid(ctx, planes, h, w, 16, 16, 256)
        .ok_or_else(|| GpuError::Limit("sppf_maxpool3: dispatch grid exceeds limits".into()))?;
    let k = ctx.kernel(&SPPF_MAXPOOL3, Spec::new().u32("MODE", 2).f16(half))?;
    let p =
        Params::new().uz(total_tiles)?.uz(c)?.uz(h)?.uz(w)?.uz(tiles_x)?.uz(tiles_y)?.f(f32::NEG_INFINITY);
    ctx.dispatch(&k, &[x, y], &p, grid)
}
