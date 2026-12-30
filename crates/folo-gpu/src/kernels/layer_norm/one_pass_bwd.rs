//! Single-pass LayerNorm / RMSNorm backward (`norm_bwd_one_pass`): `dx`, `dweight` and `dbias` from one read of the
//! saved input and the gradient.
//!
//! The two-pass route (`norm_bwd_dx` or `norm_res_bwd_dx`, then `*_dwb`) reads both `[outer, d]` operands twice, and
//! once they outgrow the last-level cache that second read costs as much as `dx` does. Here each 32-wide subgroup walks
//! `chunk` rows. It holds a whole row in registers (up to [`MAX_COLS`] units per lane), so a row needs three
//! `subgroupAdd`s and no barrier or workgroup memory, and it sums its rows' `g * x_hat` and `g` on the way.
//! `split_col_sum_finish` then adds the subgroups' partial rows. Callers keep the two-pass route without 32-wide
//! subgroups, for wide rows, for few rows, and when not every gradient is wanted.

use std::fmt::Write as _;

use super::residual::vec4_io;
use super::shader::{LANE_HELPERS, param_f32_prelude};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{
    WGSL_LANE_SUM, check_u32_span, emit_binds, prod, push_uz, spec_opt_flags, split_sum, use_subgroups,
    wg_entry,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

/// Most units (`vec4`s, or scalars when `d % 4 != 0`) of a row that one lane holds: rows of `d <= 1024` when
/// `d % 4 == 0`, else of `d <= 256`.
pub(crate) const MAX_COLS: usize = 8;
/// Fewest rows worth splitting over subgroups.
const MIN_OUTER: usize = 256;
/// Subgroups to aim for: enough to keep the memory busy, few enough that the partial rows stay small.
const TARGET_SUBGROUPS: usize = 512;

static NORM_BWD_ONE_PASS: KernelDef =
    KernelDef::generated("norm_bwd_one_pass", &[R, R, R, R, R, RW, RW, RW], gen_norm_bwd_one_pass);

pub(super) static ONE_PASS_DEFS: &[&KernelDef] = &[&NORM_BWD_ONE_PASS];

/// The saved row statistics.
#[derive(Clone, Copy)]
pub(super) enum RowStats<'a> {
    /// `[outer, 2]` pairs of `(mean, rstd)`.
    Pairs(&'a wgpu::Buffer),
    /// `[outer]` means (`None` for RMSNorm) and `[outer]` reciprocal deviations.
    Split(Option<&'a wgpu::Buffer>, &'a wgpu::Buffer),
}

/// One LayerNorm backward (RMSNorm without a mean and `dbias`). The caller has checked the buffers.
pub(super) struct OnePassBwd<'a> {
    pub x: (&'a wgpu::Buffer, DType),
    pub g: (&'a wgpu::Buffer, DType),
    pub weight: Option<(&'a wgpu::Buffer, DType)>,
    pub stats: RowStats<'a>,
    /// Written as `x`'s dtype.
    pub dx: &'a wgpu::Buffer,
    pub dweight: &'a wgpu::Buffer,
    pub dbias: Option<&'a wgpu::Buffer>,
    pub outer: usize,
    pub d: usize,
}

fn gen_norm_bwd_one_pass(s: &Spec) -> String {
    let (vec, f16, rms) = (s.get_bool("VEC4"), s.is_f16(), s.get_bool("RMS"));
    let cols = s.get_u32("COLS", 1);
    let each = |f: &dyn Fn(u32) -> String| -> String { (0..cols).map(f).collect() };
    let sum = |v: &str| {
        (0..cols)
            .map(|c| format!("lane_sum({})", v.replace('#', &c.to_string())))
            .collect::<Vec<_>>()
            .join(" + ")
    };
    let mut w = format!("const VEC: bool = {vec};\n{WGSL_LANE_SUM}{LANE_HELPERS}{}", param_f32_prelude(vec));
    for (ty, load, store, key) in
        [("EX", "VX", Some("XOUT"), "X_F16"), ("EG", "VG_IN", None, "G_F16"), ("EW", "VW", None, "W_F16")]
    {
        w.push_str(&vec4_io(ty, load, store, f16 && s.get_bool(key), vec));
    }
    w.push_str(&emit_binds(
        &[("X", "EX"), ("G", "EG"), ("W", "EW"), ("ST", "f32"), ("RSTD", "f32")],
        &[("DX", "EX"), ("PART_W", "PF"), ("PART_B", "PF")],
    ));
    let load_stats = match (s.get_bool("PAIRS"), rms) {
        (true, _) => "mean = ST[row * 2u]; rstd = ST[row * 2u + 1u];",
        (false, false) => "mean = ST[row]; rstd = RSTD[row];",
        (false, true) => "rstd = RSTD[row];",
    };
    let _ = write!(
        w,
        "fn one_pass_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
         \x20 let part = (wid.y * nwg.x + wid.x) * 2u + min(sgid, 1u);\n\
         \x20 let rows = pu(0u); let units = pu(1u); let chunk = pu(2u); let inv_m = pf(4u);\n\
         \x20 let live = part < pu(3u); let start = part * chunk; let out = part * units;\n\
         {}\
         \x20 for (var k = 0u; k < chunk; k += 1u) {{\n\
         \x20   let row = start + k; let on = live && row < rows; let base = row * units;\n\
         \x20   var mean = 0.0; var rstd = 0.0; if (on) {{ {load_stats} }}\n\
         {}{}\
         \x20   let c2 = subgroupAdd({}) * inv_m;\n",
        each(&|c| format!(
            "  let u{c} = lane + {}u; let in{c} = live && u{c} < units;\n\
             \x20 var w{c} = vec4<f32>(1.0); if (HAS_W && in{c}) {{ w{c} = VW(W[u{c}]); }}\n\
             \x20 var aw{c} = vec4<f32>(0.0); var ab{c} = vec4<f32>(0.0);\n",
            c * 32
        )),
        // Every load of the row first, without branches, so that they overlap.
        each(&|c| format!(
            "    let on{c} = on && in{c}; let i{c} = select(0u, base + u{c}, on{c});\n\
             \x20   let rg{c} = VG_IN(G[i{c}]); let rx{c} = VX(X[i{c}]);\n"
        )),
        each(&|c| format!(
            "    let g{c} = select(vec4<f32>(0.0), rg{c}, on{c}); let gw{c} = g{c} * w{c};\n\
             \x20   let h{c} = select(vec4<f32>(0.0), norm_xh(rx{c}, mean, rstd), on{c});\n"
        )),
        sum("gw# * h#"),
    );
    if rms {
        w.push_str("    let c1 = 0.0;\n");
    } else {
        let _ = write!(
            w,
            "    let sum_g = subgroupAdd({}); let sum_h = subgroupAdd({});\n\
             \x20   let c1 = sum_g * inv_m - (sum_h * inv_m) * c2;\n",
            sum("gw#"),
            sum("h#")
        );
    }
    w.push_str(&each(&|c| {
        let bias = if rms { String::new() } else { format!(" ab{c} += g{c};") };
        format!(
            "    if (on{c}) {{ DX[base + u{c}] = XOUT(rstd * (gw{c} - (vec4<f32>(c1) + h{c} * c2))); }}\n\
             \x20   aw{c} += g{c} * h{c};{bias}\n"
        )
    }));
    w.push_str("  }\n");
    w.push_str(&each(&|c| {
        let bias = if rms { String::new() } else { format!(" PART_B[out + u{c}] = PFOUT(ab{c});") };
        format!("  if (in{c}) {{ PART_W[out + u{c}] = PFOUT(aw{c});{bias} }}\n")
    }));
    w.push_str("}\n");
    w.push_str(&wg_entry(64, "one_pass_run", true));
    w
}

/// Whether [`norm_backward_one_pass`] can run rows of `units` on this adapter, and is worth it for `outer` of them.
pub(super) fn one_pass_fits(ctx: &GpuContext, outer: usize, units: usize) -> bool {
    outer >= MIN_OUTER
        && units.div_ceil(32) <= MAX_COLS
        && use_subgroups(ctx)
        && crate::backend::ctx_storage_slots(ctx) >= 8
}

/// `dx`, `dweight` and `dbias` in one pass over `x` and `g`, plus the small finishing pass (see [`one_pass_fits`]).
pub(super) fn norm_backward_one_pass(ctx: &GpuContext, b: &OnePassBwd<'_>) -> Result<()> {
    const OP: &str = "norm_bwd_one_pass";
    let vec4 = b.d.is_multiple_of(4);
    let units = if vec4 { b.d / 4 } else { b.d };
    let chunk = b.outer.div_ceil(TARGET_SUBGROUPS);
    let splits = b.outer.div_ceil(chunk);
    check_u32_span(prod(&[splits + 1, chunk])?, OP)?;
    check_u32_span(prod(&[splits + 1, units])?, OP)?;
    let part_bytes = DType::F32.bytes(prod(&[splits, b.d])?);
    let part_w = ctx.alloc(part_bytes)?;
    let part_b = ctx.alloc(if b.dbias.is_some() { part_bytes } else { 16 })?;
    let (pairs, rms, st, rstd) = match b.stats {
        RowStats::Pairs(st) => (true, false, st, ctx.dummy()),
        RowStats::Split(mean, rstd) => (false, mean.is_none(), mean.unwrap_or(ctx.dummy()), rstd),
    };
    debug_assert_eq!(rms, b.dbias.is_none());
    let flags = [
        ("X_F16", b.x.1 == DType::F16),
        ("G_F16", b.g.1 == DType::F16),
        ("W_F16", b.weight.is_some_and(|(_, dt)| dt == DType::F16)),
    ];
    let spec = Spec::new()
        .bool("RMS", rms)
        .bool("PAIRS", pairs)
        .bool("HAS_W", b.weight.is_some())
        .bool("VEC4", vec4)
        .u32("COLS", units.div_ceil(32) as u32)
        .f16(flags.iter().any(|&(_, on)| on))
        .subgroups(true);
    let k = ctx.kernel(&NORM_BWD_ONE_PASS, spec_opt_flags(spec, &flags))?;
    let p = push_uz(Params::new(), &[b.outer, units, chunk, splits])?.f((1.0 / b.d as f64) as f32);
    let w = b.weight.map_or(ctx.dummy(), |(w, _)| w);
    let grid = ctx.grid_1d(splits.div_ceil(2) as u64 * 64, 64)?;
    ctx.dispatch(&k, &[b.x.0, b.g.0, w, st, rstd, b.dx, part_w.raw(), part_b.raw()], &p, grid)?;
    let part_b = b.dbias.map(|_| part_b.raw());
    split_sum::split_col_sum_finish(
        ctx,
        (Some(part_w.raw()), part_b),
        (Some(b.dweight), b.dbias),
        splits,
        b.d,
    )
}
