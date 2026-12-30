//! Fused `Gated-Residual (+ optional delta_bias) + LayerNorm/AdaLN` (`norm_res_fwd`) and standalone
//! `Gated-Residual Add (+ optional delta_bias)` (`gated_res_add`) GPU kernels.
//!
//! Designed for transformer residual-to-norm pipelines (`DiTBlock` / `DiTWorldModel`, `AifiBlock`,
//! `VitBlock`) and NCHW LayerScale residuals (`AreaAttentionBlock`):
//! - `norm_res_fwd` (8 storage buffers, WebGPU baseline compatible): computes
//!   `x_out = x + gate * (delta + delta_bias)` in `F32`, optionally writes `x_out` (`WRITE_X`), and
//!   normalizes `x_out` with LayerNorm + AdaLN (`(1 + scale) * x_hat + shift`, `ADALN = true`) or affine
//!   LayerNorm (`weight * x_hat + bias`, `ADALN = false`) in a single dispatch with zero `stats` buffer
//!   allocation or writes. Uses 2-row 64-thread warp-per-row execution (zero barriers, zero shared memory)
//!   when 32-wide subgroups are available and `units <= NORM_WARP_CACHE_MAX`, falling back cleanly to
//!   256-thread register-cached / streaming execution and portable non-subgroup trees.
//! - `gated_res_add` (5 storage buffers, 100% WebGPU portable): computes
//!   `y = x + gate * (delta + delta_bias)` in `F32` over `[B, S, D]` token tensors (`NCHW = false`) or
//!   `[B, C, H, W]` spatial tensors (`NCHW = true`, scalar per-channel `gate`/`delta_bias`), supporting
//!   mixed `F32`/`F16` inputs and outputs with a single IEEE-754-safe output conversion.

use super::shader::{LANE_HELPERS, REDUCE_EXTRA_PORTABLE, REDUCE_EXTRA_SG};
use super::{AdalnBuf, NORM_ROW_CACHE_MAX, NORM_WARP_CACHE_MAX, check_eps};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::kernels::{
    WGSL_LANE_SUM, WGSL_MAIN_1D, check_storage_buf, check_storage_slots, check_strided_view, check_u32_span,
    emit_binds, prod, push_uz, scalar_io, spec_opt_flags, typed_io, use_subgroups, wg_entry, wg256_entry,
    wg256_reduce_sum_fn, wgsl_sh_decls,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

static NORM_RES_FWD: KernelDef =
    KernelDef::generated("norm_res_fwd", &[R, R, R, R, R, R, RW, RW], |s| gen_norm_res_fwd(s, false));
static NORM_RES_TRAIN_FWD: KernelDef =
    KernelDef::generated("norm_res_train_fwd", &[R, R, R, R, R, R, RW, RW, RW], |s| {
        gen_norm_res_fwd(s, true)
    });
static GATED_RES_ADD: KernelDef = KernelDef::generated("gated_res_add", &[R, R, R, R, RW], gen_gated_res_add);

/// Residual-fusion kernel definitions registered into `layer_norm::DEFS`.
pub(super) static RESIDUAL_DEFS: &[&KernelDef] = &[&NORM_RES_FWD, &NORM_RES_TRAIN_FWD, &GATED_RES_ADD];

/// Shape, dtype, and mode configuration for [`norm_residual_forward`].
#[derive(Clone, Copy, Debug)]
pub struct NormResConfig {
    /// Batch size `B`.
    pub batch: usize,
    /// Sequence length `S` (outer rows = `B * S`).
    pub s_len: usize,
    /// Feature / embedding dimension `D` (`D > 0`).
    pub d: usize,
    /// LayerNorm variance epsilon (`>= 0.0`, finite).
    pub eps: f32,
    /// When `true`, apply AdaLN `(1 + sc) * x_hat + sh`; when `false`, apply affine `sc * x_hat + sh`.
    pub adaln: bool,
    /// Storage dtype of `x` and optional `x_out` (`F32` or `F16`).
    pub x_dtype: DType,
    /// Storage dtype of `delta` (`F32` or `F16`).
    pub delta_dtype: DType,
    /// Storage dtype of normalized output `y` (`F32` or `F16`).
    pub y_dtype: DType,
}

/// Shape, layout, and dtype configuration for [`gated_residual_add`].
#[derive(Clone, Copy, Debug)]
pub struct GatedResAddConfig {
    /// Batch size `B`.
    pub batch: usize,
    /// Sequence length `S` when `!nchw`, or channel count `C` when `nchw`.
    pub mid: usize,
    /// Feature width `D` when `!nchw`, or spatial area `H * W` when `nchw`.
    pub inner: usize,
    /// `false` for `[B, S, D]` token layout; `true` for `[B, C, H*W]` spatial layout.
    pub nchw: bool,
    /// Storage dtype of `x` (`F32` or `F16`).
    pub x_dtype: DType,
    /// Storage dtype of `delta` (`F32` or `F16`).
    pub delta_dtype: DType,
    /// Storage dtype of output `y` (`F32` or `F16`).
    pub y_dtype: DType,
}

/// Emits a storage element alias `alias`, a load-to-`vec4<f32>` helper `load`, and an optional
/// `vec4<f32>`-to-`alias` store helper `store`, reusing [`typed_io`] for fast-math-safe `f16` stores.
pub(super) fn vec4_io(alias: &str, load: &str, store: Option<&str>, f16: bool, vec4: bool) -> String {
    if vec4 {
        return typed_io(alias, load, store, f16, true);
    }
    let raw_load = format!("{load}_s");
    let raw_store = store.map(|st| format!("{st}_s"));
    let mut s = typed_io(alias, &raw_load, raw_store.as_deref(), f16, false);
    s.push_str(&format!("fn {load}(x: {alias}) -> vec4<f32> {{ return vec4<f32>({raw_load}(x)); }}\n"));
    if let (Some(st), Some(rst)) = (store, raw_store) {
        s.push_str(&format!("fn {st}(v: vec4<f32>) -> {alias} {{ return {rst}(v.x); }}\n"));
    }
    s
}

fn gen_norm_res_fwd(s: &Spec, write_stats: bool) -> String {
    let vec = s.get_bool("VEC4");
    let f16 = s.is_f16();
    let adaln = s.get_bool("ADALN");
    let warp = s.get_bool("WARP_ROW");
    let sg = s.is_subgroups();
    let vec_const = if vec { "const VEC: bool = true;\n" } else { "const VEC: bool = false;\n" };
    let x_f16 = f16 && s.get_bool("X_F16");
    let x_round = if x_f16 {
        let store_r = if vec {
            "fn XOUT_R(v: vec4<f32>) -> EX { return vec4<f16>(v); }\n"
        } else {
            "fn XOUT_R(v: vec4<f32>) -> EX { return f16(v.x); }\n"
        };
        format!(
            "fn XROUND(v: vec4<f32>) -> vec4<f32> {{\n\
             \x20 let b = bitcast<vec4<u32>>(v); let a = b & vec4<u32>(0x7fffffffu);\n\
             \x20 let norm_r = bitcast<vec4<f32>>((b + vec4<u32>(0x0fffu) + ((b >> vec4<u32>(13u)) & vec4<u32>(1u))) & vec4<u32>(0xffffe000u));\n\
             \x20 if (all(((a == vec4<u32>(0u)) | (a >= vec4<u32>(0x38800000u))) & (a < vec4<u32>(0x477ff000u)))) {{ return norm_r; }}\n\
             \x20 let sign = b & vec4<u32>(0x80000000u);\n\
             \x20 let inf = bitcast<vec4<f32>>(sign | vec4<u32>(0x7f800000u));\n\
             \x20 let sh = clamp(vec4<u32>(126u) - min(a >> vec4<u32>(23u), vec4<u32>(112u)), vec4<u32>(14u), vec4<u32>(24u));\n\
             \x20 let mant = (a & vec4<u32>(0x007fffffu)) | vec4<u32>(0x00800000u);\n\
             \x20 let half_m = (vec4<u32>(1u) << (sh - vec4<u32>(1u))) - vec4<u32>(1u);\n\
             \x20 let q = select(vec4<u32>(0u), (mant + half_m + ((mant >> sh) & vec4<u32>(1u))) >> sh, a >= vec4<u32>(0x33000000u));\n\
             \x20 let sub_r = bitcast<vec4<f32>>(sign | bitcast<vec4<u32>>(ldexp(vec4<f32>(q), vec4<i32>(-24))));\n\
             \x20 let fin = select(sub_r, norm_r, a >= vec4<u32>(0x38800000u));\n\
             \x20 return select(select(fin, inf, a >= vec4<u32>(0x477ff000u)), v, a > vec4<u32>(0x7f800000u));\n\
             }}\n{store_r}"
        )
    } else {
        let store_r = if vec {
            "fn XOUT_R(v: vec4<f32>) -> EX { return v; }\n"
        } else {
            "fn XOUT_R(v: vec4<f32>) -> EX { return v.x; }\n"
        };
        format!("fn XROUND(v: vec4<f32>) -> vec4<f32> {{ return v; }}\n{store_r}")
    };
    let io_pre = [
        vec4_io("EX", "VX", None, x_f16, vec),
        vec4_io("ED", "VD", None, f16 && s.get_bool("D_F16"), vec),
        vec4_io("EDB", "VDB", None, f16 && s.get_bool("DB_F16"), vec),
        vec4_io("EG", "VG", None, f16 && s.get_bool("G_F16"), vec),
        vec4_io("ESC", "VSC", None, f16 && s.get_bool("SC_F16"), vec),
        vec4_io("ESH", "VSH", None, f16 && s.get_bool("SH_F16"), vec),
        vec4_io("EY", "VY", Some("YOUT"), f16 && s.get_bool("Y_F16"), vec),
        x_round,
    ]
    .concat();
    let mut rws = vec![("X_OUT", "EX"), ("Y", "EY")];
    if write_stats {
        rws.push(("STATS", "f32"));
    }
    let binds = emit_binds(
        &[("X", "EX"), ("DELTA", "ED"), ("DB", "EDB"), ("GATE", "EG"), ("SC", "ESC"), ("SH", "ESH")],
        &rws,
    );
    let sc_expr = if adaln { "vec4<f32>(1.0) + VSC(SC[r.sc + idx])" } else { "VSC(SC[r.sc + idx])" };
    let write_stats_body = if write_stats {
        "let rstd = select(rstd_s, ldexp(rstd_s, shift_s), need_scale); STATS[row * 2u] = mean; STATS[row * 2u + 1u] = rstd;"
    } else {
        ""
    };
    let hooks = format!(
        "{binds}struct NormFwdRow {{ inv_m: f32, eps: f32, eps_sqrt: f32, g: u32, sc: u32, sh: u32 }};\n\
         fn norm_fwd_row(row: u32) -> NormFwdRow {{\n\
           let b = row / pu(5u);\n\
           return NormFwdRow(pf(2u), pf(3u), pf(4u), pu(6u) + b * pu(7u), pu(8u) + b * pu(9u), pu(10u) + b * pu(11u));\n\
         }}\n\
         fn norm_load_in_nowrite(idx: u32, u: u32, r: NormFwdRow) -> vec4<f32> {{\n\
           var d = VD(DELTA[idx]);\n\
           if (HAS_DB) {{ d += VDB(DB[u]); }}\n\
           if (HAS_GATE) {{ d *= VG(GATE[r.g + u]); }}\n\
           return XROUND(VX(X[idx]) + d);\n\
         }}\n\
         fn norm_load_in_write(idx: u32, u: u32, r: NormFwdRow) -> vec4<f32> {{\n\
           let vr = norm_load_in_nowrite(idx, u, r);\n\
           if (WRITE_X) {{ X_OUT[idx] = XOUT_R(vr); }}\n\
           return vr;\n\
         }}\n\
         fn norm_write_stats(row: u32, mean: f32, rstd_s: f32, scale_pow: f32, shift_s: i32, need_scale: bool) {{ {write_stats_body} }}\n\
         fn norm_apply_out(xh: vec4<f32>, idx: u32, r: NormFwdRow) -> EY {{\n\
           var v = xh;\n\
           if (HAS_SC) {{ v *= {sc_expr}; }}\n\
           if (HAS_SH) {{ v += VSH(SH[r.sh + idx]); }}\n\
           return YOUT(v);\n\
         }}\n"
    );
    if warp {
        let warp_hooks = format!(
            "{hooks}fn norm_load_in(idx: u32, u: u32, r: NormFwdRow) -> vec4<f32> {{ return norm_load_in_write(idx, u, r); }}\n"
        );
        format!(
            "{vec_const}{io_pre}const RMS: bool = false;\n{WGSL_LANE_SUM}{LANE_HELPERS}{warp_hooks}{}{}",
            include_str!("../../shaders/layer_norm_warp_fwd.wgsl"),
            wg_entry(64, "norm_warp_fwd_run", true),
        )
    } else {
        let n = if sg { 8 } else { 256 };
        let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
        format!(
            "{vec_const}{io_pre}const RMS: bool = false;\nconst CACHE_ROW: bool = {};\n{WGSL_LANE_SUM}{LANE_HELPERS}\
             {}var<workgroup> sh_u: vec2<f32>;\n\
             {}{extra}{hooks}{}{}",
            s.get_bool("CACHE"),
            wgsl_sh_decls(&["sh_a", "sh_b", "sh_c"], "f32", n),
            wg256_reduce_sum_fn("reduce_sum1", "sh_a", sg, true),
            include_str!("../../shaders/norm_res_fwd.wgsl"),
            wg256_entry("norm_res_fwd_run", sg),
        )
    }
}

fn gen_gated_res_add(s: &Spec) -> String {
    let vec = s.get_bool("VEC4");
    let f16 = s.is_f16();
    let nchw = s.get_bool("NCHW");
    let io_pre = [
        vec4_io("EX", "VX", None, f16 && s.get_bool("X_F16"), vec),
        vec4_io("ED", "VD", None, f16 && s.get_bool("D_F16"), vec),
        if nchw {
            scalar_io("EDB", "VDB", None, f16 && s.get_bool("DB_F16"))
        } else {
            vec4_io("EDB", "VDB", None, f16 && s.get_bool("DB_F16"), vec)
        },
        if nchw {
            scalar_io("EG", "VG", None, f16 && s.get_bool("G_F16"))
        } else {
            vec4_io("EG", "VG", None, f16 && s.get_bool("G_F16"), vec)
        },
        vec4_io("EY", "VY", Some("YOUT"), f16 && s.get_bool("Y_F16"), vec),
    ]
    .concat();
    let binds = emit_binds(&[("X", "EX"), ("DELTA", "ED"), ("DB", "EDB"), ("GATE", "EG")], &[("Y", "EY")]);
    let body = if nchw {
        "    let bc = gid / units;\n\
         \x20   let b = bc / mid;\n\
         \x20   let c = bc - b * mid;\n\
         \x20   var d = VD(DELTA[gid]);\n\
         \x20   if (HAS_DB) { d += vec4<f32>(VDB(DB[c])); }\n\
         \x20   if (HAS_GATE) { d *= vec4<f32>(VG(GATE[g_off + b * g_stride + c])); }\n\
         \x20   Y[gid] = YOUT(VX(X[gid]) + d);\n"
    } else {
        "    let row = gid / units;\n\
         \x20   let u = gid - row * units;\n\
         \x20   let b = row / mid;\n\
         \x20   var d = VD(DELTA[gid]);\n\
         \x20   if (HAS_DB) { d += VDB(DB[u]); }\n\
         \x20   if (HAS_GATE) { d *= VG(GATE[g_off + b * g_stride + u]); }\n\
         \x20   Y[gid] = YOUT(VX(X[gid]) + d);\n"
    };
    format!(
        "{io_pre}{binds}{WGSL_MAIN_1D}\
         \x20   let gid = (wid.y * nwg.x + wid.x) * 256u + lid;\n\
         \x20   let total = pu(0u);\n\
         \x20   if (gid >= total) {{ return; }}\n\
         \x20   let units = pu(1u); let mid = pu(2u); let g_off = pu(3u); let g_stride = pu(4u);\n\
         {body}}}\n"
    )
}

fn check_mixed_strided(
    ctx: &GpuContext,
    param: Option<AdalnBuf<'_>>,
    rows: usize,
    cols: usize,
    require_vec4: bool,
    op: &'static str,
) -> Result<()> {
    let Some(p) = param else { return Ok(()) };
    check_dtype(ctx, p.dtype, op)?;
    if require_vec4 && (!p.offset.is_multiple_of(4) || !p.row_stride.is_multiple_of(4)) {
        return Err(GpuError::Shape(format!(
            "{op}: vec4 parameter offset ({}) and row_stride ({}) must be multiples of 4",
            p.offset, p.row_stride
        )));
    }
    check_strided_view(p.buf, p.offset, p.row_stride, rows, cols, p.dtype, op)
}

pub(super) fn check_no_rw_alias(
    reads: &[&wgpu::Buffer],
    writes: &[&wgpu::Buffer],
    op: &'static str,
) -> Result<()> {
    for (i, w) in writes.iter().enumerate() {
        if writes[i + 1..].contains(w) {
            return Err(GpuError::Shape(format!("{op}: writable output buffers must not alias each other")));
        }
        if reads.contains(w) {
            return Err(GpuError::Shape(format!(
                "{op}: writable output buffer must not alias an input buffer"
            )));
        }
    }
    Ok(())
}

/// Verify `(wid.y * nwg.x + wid.x) * 2u + sg` cannot overflow `u32` across 2-D `grid_1d` padding.
pub(super) fn check_warp_row_grid(grid: [u32; 3], op: &'static str) -> Result<()> {
    let max_rows = (grid[0] as u64).saturating_mul(grid[1] as u64).saturating_mul(2);
    if max_rows > u32::MAX as u64 {
        return Err(GpuError::Shape(format!(
            "{op}: warp-row dispatch grid {grid:?} overflows u32 row index"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn norm_residual_forward_impl(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    delta: &wgpu::Buffer,
    delta_bias: Option<(&wgpu::Buffer, DType)>,
    gate: Option<AdalnBuf<'_>>,
    scale: Option<AdalnBuf<'_>>,
    shift: Option<AdalnBuf<'_>>,
    x_out: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    stats: Option<&wgpu::Buffer>,
    cfg: NormResConfig,
) -> Result<()> {
    let op = if stats.is_some() { "norm_res_train_fwd" } else { "norm_res_fwd" };
    check_eps(cfg.eps, op)?;
    if cfg.d == 0 {
        return Err(GpuError::Shape(format!("{op}: d must be > 0")));
    }
    if stats.is_some() && x_out.is_none() {
        return Err(GpuError::Shape(format!("{op}: stats output requires x_out")));
    }
    check_storage_slots(ctx, if stats.is_some() { 9 } else { 8 }, op)?;
    check_dtype(ctx, cfg.x_dtype, op)?;
    check_dtype(ctx, cfg.delta_dtype, op)?;
    check_dtype(ctx, cfg.y_dtype, op)?;
    if let Some((_, dt)) = delta_bias {
        check_dtype(ctx, dt, op)?;
    }
    let outer = prod(&[cfg.batch, cfg.s_len])?;
    let total = prod(&[outer, cfg.d])?;
    let stats_len = prod(&[outer, 2])?;
    check_storage_buf(x, total, cfg.x_dtype, op)?;
    check_storage_buf(delta, total, cfg.delta_dtype, op)?;
    if let Some(xo) = x_out {
        check_storage_buf(xo, total, cfg.x_dtype, op)?;
    }
    check_storage_buf(y, total, cfg.y_dtype, op)?;
    if let Some(st) = stats {
        check_storage_buf(st, stats_len, DType::F32, op)?;
    }
    if let Some((db, dt)) = delta_bias {
        check_storage_buf(db, cfg.d, dt, op)?;
    }
    let vec4 = cfg.d.is_multiple_of(4);
    check_mixed_strided(ctx, gate, cfg.batch, cfg.d, vec4, op)?;
    check_mixed_strided(ctx, scale, cfg.batch, cfg.d, vec4, op)?;
    check_mixed_strided(ctx, shift, cfg.batch, cfg.d, vec4, op)?;
    let db_buf = delta_bias.map_or(ctx.dummy(), |(b, _)| b);
    let gate_buf = gate.map_or(ctx.dummy(), |g| g.buf);
    let scale_buf = scale.map_or(ctx.dummy(), |s| s.buf);
    let shift_buf = shift.map_or(ctx.dummy(), |s| s.buf);
    let reads = [x, delta, db_buf, gate_buf, scale_buf, shift_buf];
    match (x_out, stats) {
        (Some(xo), Some(st)) => check_no_rw_alias(&reads, &[xo, y, st], op)?,
        (Some(xo), None) => check_no_rw_alias(&reads, &[xo, y], op)?,
        (None, None) => check_no_rw_alias(&reads, &[y], op)?,
        (None, Some(_)) => unreachable!(),
    }
    if total == 0 {
        return Ok(());
    }
    let div = if vec4 { 4 } else { 1 };
    let units = cfg.d / div;
    check_u32_span(prod(&[outer, units])?, op)?;
    if stats.is_some() {
        check_u32_span(stats_len, op)?;
    }
    let sg = use_subgroups(ctx);
    let warp_row = sg && units <= NORM_WARP_CACHE_MAX;
    let grid = if warp_row {
        let g = ctx.grid_1d(outer.div_ceil(2) as u64 * 64, 64)?;
        check_warp_row_grid(g, op)?;
        g
    } else {
        ctx.grid_1d(outer as u64 * 256, 256)?
    };
    let f16_flags = [
        ("X_F16", cfg.x_dtype == DType::F16),
        ("D_F16", cfg.delta_dtype == DType::F16),
        ("DB_F16", delta_bias.is_some_and(|(_, dt)| dt == DType::F16)),
        ("G_F16", gate.is_some_and(|p| p.dtype == DType::F16)),
        ("SC_F16", scale.is_some_and(|p| p.dtype == DType::F16)),
        ("SH_F16", shift.is_some_and(|p| p.dtype == DType::F16)),
        ("Y_F16", cfg.y_dtype == DType::F16),
    ];
    let any_f16 = f16_flags.iter().any(|&(_, on)| on);
    let mut spec = Spec::new()
        .bool("ADALN", cfg.adaln)
        .bool("WRITE_X", x_out.is_some())
        .bool("HAS_DB", delta_bias.is_some())
        .bool("HAS_GATE", gate.is_some())
        .bool("HAS_SC", scale.is_some())
        .bool("HAS_SH", shift.is_some())
        .bool("VEC4", vec4)
        .bool("CACHE", units <= NORM_ROW_CACHE_MAX)
        .f16(any_f16)
        .subgroups(sg);
    spec = spec_opt_flags(spec, &[("WARP_ROW", warp_row)]);
    spec = spec_opt_flags(spec, &f16_flags);
    let def = if stats.is_some() { &NORM_RES_TRAIN_FWD } else { &NORM_RES_FWD };
    let k = ctx.kernel(def, spec)?;
    let p = push_uz(
        Params::new().uz(outer)?.uz(units)?.f((1.0 / cfg.d as f64) as f32).f(cfg.eps).f(cfg.eps.sqrt()),
        &[
            cfg.s_len,
            gate.map_or(0, |g| g.offset / div),
            gate.map_or(0, |g| g.row_stride / div),
            scale.map_or(0, |s| s.offset / div),
            scale.map_or(0, |s| s.row_stride / div),
            shift.map_or(0, |s| s.offset / div),
            shift.map_or(0, |s| s.row_stride / div),
        ],
    )?;
    if let Some(st) = stats {
        let xo = x_out.expect("checked above");
        ctx.dispatch(&k, &[x, delta, db_buf, gate_buf, scale_buf, shift_buf, xo, y, st], &p, grid)
    } else {
        // Dedicated 16-byte scratch avoids aliasing any RW slot with `ctx.dummy()` in R bindings.
        let scratch = x_out.is_none().then(|| ctx.alloc(16)).transpose()?;
        let x_out_buf = x_out.unwrap_or_else(|| scratch.as_ref().unwrap().raw());
        ctx.dispatch(&k, &[x, delta, db_buf, gate_buf, scale_buf, shift_buf, x_out_buf, y], &p, grid)
    }
}

/// Fused `x_out = x + gate * (delta + delta_bias)` + LayerNorm / AdaLN (`y`) over dense `[B, S, D]`.
///
/// Evaluates `x + gate * (delta + delta_bias)` in `F32`, rounds once to `x_dtype` (`x_out`), optionally
/// writes `x_out`, and normalizes that exact `x_out` value so `WRITE_X = true` and `WRITE_X = false`
/// produce identical `y` matching `LayerNorm(x_out)`. Supports independent `F32`/`F16` per-operand dtypes
/// and zero-copy strided `[B, D]` / broadcast `[D]` (`row_stride = 0`) views for `gate`, `scale`, and `shift`.
#[allow(clippy::too_many_arguments)]
pub fn norm_residual_forward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    delta: &wgpu::Buffer,
    delta_bias: Option<(&wgpu::Buffer, DType)>,
    gate: Option<AdalnBuf<'_>>,
    scale: Option<AdalnBuf<'_>>,
    shift: Option<AdalnBuf<'_>>,
    x_out: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    cfg: NormResConfig,
) -> Result<()> {
    norm_residual_forward_impl(ctx, x, delta, delta_bias, gate, scale, shift, x_out, y, None, cfg)
}

/// Training variant of [`norm_residual_forward`] that always writes `x_out` and interleaved `F32`
/// `stats [B * S, 2]` (`(mean, rstd)`) in the same single dispatch (9 storage buffers).
#[allow(clippy::too_many_arguments)]
pub fn norm_residual_train_forward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    delta: &wgpu::Buffer,
    delta_bias: Option<(&wgpu::Buffer, DType)>,
    gate: Option<AdalnBuf<'_>>,
    scale: Option<AdalnBuf<'_>>,
    shift: Option<AdalnBuf<'_>>,
    x_out: &wgpu::Buffer,
    y: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    cfg: NormResConfig,
) -> Result<()> {
    norm_residual_forward_impl(
        ctx,
        x,
        delta,
        delta_bias,
        gate,
        scale,
        shift,
        Some(x_out),
        y,
        Some(stats),
        cfg,
    )
}

/// Fused `y = x + gate * (delta + delta_bias)` in `F32` over dense `[B, S, D]` (`!nchw`) or
/// `[B, C, H*W]` (`nchw`), supporting mixed `F32`/`F16` operands and strided/broadcast `gate`.
#[allow(clippy::too_many_arguments)]
pub fn gated_residual_add(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    delta: &wgpu::Buffer,
    delta_bias: Option<(&wgpu::Buffer, DType)>,
    gate: Option<AdalnBuf<'_>>,
    y: &wgpu::Buffer,
    cfg: GatedResAddConfig,
) -> Result<()> {
    const OP: &str = "gated_res_add";
    check_storage_slots(ctx, 5, OP)?;
    check_dtype(ctx, cfg.x_dtype, OP)?;
    check_dtype(ctx, cfg.delta_dtype, OP)?;
    check_dtype(ctx, cfg.y_dtype, OP)?;
    if let Some((_, dt)) = delta_bias {
        check_dtype(ctx, dt, OP)?;
    }
    let outer = prod(&[cfg.batch, cfg.mid])?;
    let total = prod(&[outer, cfg.inner])?;
    let param_w = if cfg.nchw { cfg.mid } else { cfg.inner };
    check_storage_buf(x, total, cfg.x_dtype, OP)?;
    check_storage_buf(delta, total, cfg.delta_dtype, OP)?;
    check_storage_buf(y, total, cfg.y_dtype, OP)?;
    if let Some((db, dt)) = delta_bias {
        check_storage_buf(db, param_w, dt, OP)?;
    }
    let vec4 = cfg.inner.is_multiple_of(4);
    let gate_vec4 = !cfg.nchw && vec4;
    check_mixed_strided(ctx, gate, cfg.batch, param_w, gate_vec4, OP)?;
    let db_buf = delta_bias.map_or(ctx.dummy(), |(b, _)| b);
    let gate_buf = gate.map_or(ctx.dummy(), |g| g.buf);
    check_no_rw_alias(&[x, delta, db_buf, gate_buf], &[y], OP)?;
    if total == 0 {
        return Ok(());
    }
    let div = if vec4 { 4 } else { 1 };
    let gate_div = if gate_vec4 { 4 } else { 1 };
    let units = cfg.inner / div;
    let total_units = prod(&[outer, units])?;
    check_u32_span(total_units, OP)?;
    let f16_flags = [
        ("X_F16", cfg.x_dtype == DType::F16),
        ("D_F16", cfg.delta_dtype == DType::F16),
        ("DB_F16", delta_bias.is_some_and(|(_, dt)| dt == DType::F16)),
        ("G_F16", gate.is_some_and(|p| p.dtype == DType::F16)),
        ("Y_F16", cfg.y_dtype == DType::F16),
    ];
    let any_f16 = f16_flags.iter().any(|&(_, on)| on);
    let spec = spec_opt_flags(
        Spec::new()
            .bool("NCHW", cfg.nchw)
            .bool("HAS_DB", delta_bias.is_some())
            .bool("HAS_GATE", gate.is_some())
            .bool("VEC4", vec4)
            .f16(any_f16),
        &f16_flags,
    );
    let k = ctx.kernel(&GATED_RES_ADD, spec)?;
    let p = push_uz(
        Params::new(),
        &[
            total_units,
            units,
            cfg.mid,
            gate.map_or(0, |g| g.offset / gate_div),
            gate.map_or(0, |g| g.row_stride / gate_div),
        ],
    )?;
    ctx.dispatch(&k, &[x, delta, db_buf, gate_buf, y], &p, ctx.grid_1d(total_units as u64, 256)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_res_and_gated_add_portable_emit_no_subgroup_tokens() {
        for (def, spec) in [
            (
                &NORM_RES_FWD,
                Spec::new().flags(
                    &["ADALN", "WRITE_X", "HAS_DB", "HAS_GATE", "HAS_SC", "HAS_SH", "VEC4", "CACHE"],
                    true,
                ),
            ),
            (
                &NORM_RES_FWD,
                Spec::new()
                    .flags(&["ADALN", "WRITE_X", "HAS_DB", "HAS_GATE", "HAS_SC", "HAS_SH"], false)
                    .flags(&["VEC4", "CACHE"], false),
            ),
            (
                &NORM_RES_TRAIN_FWD,
                Spec::new()
                    .flags(&["WRITE_X", "HAS_DB", "HAS_GATE", "HAS_SC", "HAS_SH", "VEC4", "CACHE"], true)
                    .bool("ADALN", false),
            ),
            (
                &NORM_RES_TRAIN_FWD,
                Spec::new()
                    .flags(&["ADALN", "HAS_DB", "HAS_GATE", "HAS_SC", "HAS_SH", "VEC4", "CACHE"], false)
                    .bool("WRITE_X", true),
            ),
            (&GATED_RES_ADD, Spec::new().flags(&["NCHW", "HAS_DB", "HAS_GATE", "VEC4"], true)),
            (&GATED_RES_ADD, Spec::new().flags(&["NCHW", "HAS_DB", "HAS_GATE", "VEC4"], false)),
        ] {
            // Browsers run half-precision models without subgroups too.
            let half = spec.clone().f16(true).flags(&["X_F16", "D_F16", "Y_F16"], true);
            crate::pipeline::portable_wgsl(def, half);
            let wgsl = crate::pipeline::portable_wgsl(def, spec);
            if matches!(def.name, "norm_res_fwd" | "norm_res_train_fwd") {
                assert!(
                    wgsl.contains("workgroupUniformLoad"),
                    "{} portable must return uniform reduction via workgroupUniformLoad",
                    def.name
                );
            }
        }
    }
}
