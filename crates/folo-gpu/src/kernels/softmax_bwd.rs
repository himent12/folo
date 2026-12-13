//! Fused WGSL `softmax` and `log_softmax` backward kernels over any dimension (`[outer, d, inner]`), f32 and f16.
//!
//! - `inner == 1` (`softmax_bwd_rows`): one 256-thread workgroup per row, `vec4` loads/stores when `d % 4 == 0`,
//!   per-thread register caching up to 4 units (`d <= 4096` with `VEC4`, `d <= 1024` scalar), and 1-barrier
//!   32-wide subgroup reduction with a portable 8-barrier shared-memory tree fallback.
//! - `inner > 1` (`softmax_bwd_cols`): coalesced column kernel (`vec4` when `inner % 4 == 0`), one thread per
//!   `(outer, col_unit)` walking `d` in two passes.

use std::fmt::Write as _;

use super::{
    WGSL_LANE_SUM, WGSL_MAIN_1D, check_buf, emit_binds, prod, use_subgroups, vec_prelude_for, wg256_entry,
    wg256_reduce_sum_fn,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

const SOFTMAX_BWD_CACHE_MAX: usize = 1024;

fn bwd_binds() -> String {
    emit_binds(&[("Y", "E"), ("G", "E")], &[("DX", "E")])
}

fn gen_rows(s: &Spec) -> String {
    let sg = s.is_subgroups();
    let mut out = format!(
        "{}{WGSL_LANE_SUM}var<workgroup> sh: array<f32, {}>;\n{}{}fn softmax_bwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
         \x20 let row = wid.y * nwg.x + wid.x; let valid = row < pu(0u); let units = pu(1u); let base = row * units; var acc = 0.0;\n",
        vec_prelude_for(s),
        if sg { 8 } else { 256 },
        wg256_reduce_sum_fn("reduce_sum", "sh", sg, false),
        bwd_binds(),
    );
    if s.get_bool("CACHE") {
        for r in 0..4u32 {
            let _ = writeln!(
                out,
                "  var y{r} = vec4<f32>(0.0); var g{r} = vec4<f32>(0.0); let i{r} = lid + {}u; let h{r} = valid && i{r} < units; if (h{r}) {{ y{r} = V4(Y[base + i{r}]); g{r} = V4(G[base + i{r}]); acc += lane_sum(select(g{r} * y{r}, g{r}, LOG)); }}",
                r * 256
            );
        }
        out.push_str(
            "  let rv = vec4<f32>(reduce_sum(lid, sgid, lane, acc)); if (!valid) { return; }\n  if (LOG) {\n",
        );
        for r in 0..4u32 {
            let _ = writeln!(out, "    if (h{r}) {{ DX[base + i{r}] = OUT(g{r} - exp(y{r}) * rv); }}");
        }
        out.push_str("  } else {\n");
        for r in 0..4u32 {
            let _ = writeln!(out, "    if (h{r}) {{ DX[base + i{r}] = OUT(y{r} * (g{r} - rv)); }}");
        }
        out.push_str("  }\n}\n");
    } else {
        out.push_str(
            "  if (valid) {\n\
             \x20   if (LOG) { for (var i = lid; i < units; i += 256u) { acc += lane_sum(V4(G[base + i])); } }\n\
             \x20   else { for (var i = lid; i < units; i += 256u) { acc += lane_sum(V4(G[base + i]) * V4(Y[base + i])); } }\n\
             \x20 }\n\
             \x20 let rv = vec4<f32>(reduce_sum(lid, sgid, lane, acc)); if (!valid) { return; }\n\
             \x20 if (LOG) { for (var i = lid; i < units; i += 256u) { DX[base + i] = OUT(V4(G[base + i]) - exp(V4(Y[base + i])) * rv); } }\n\
             \x20 else { for (var i = lid; i < units; i += 256u) { let yv = V4(Y[base + i]); DX[base + i] = OUT(yv * (V4(G[base + i]) - rv)); } }\n}\n",
        );
    }
    out.push_str(&wg256_entry("softmax_bwd_run", sg));
    out
}

fn gen_cols(s: &Spec) -> String {
    format!(
        "{}{}{WGSL_MAIN_1D}  let t = linear_id(wid, nwg, lid, 256u); if (t >= pu(0u)) {{ return; }}\n\
         \x20 let d = pu(1u); let inner = pu(2u); let base = (t / inner) * d * inner + t % inner; var acc = vec4<f32>(0.0);\n\
         \x20 if (LOG) {{ for (var i = 0u; i < d; i++) {{ acc += V4(G[base + i * inner]); }} }}\n\
         \x20 else {{ for (var i = 0u; i < d; i++) {{ let o = base + i * inner; acc += V4(G[o]) * V4(Y[o]); }} }}\n\
         \x20 if (LOG) {{ for (var i = 0u; i < d; i++) {{ let o = base + i * inner; DX[o] = OUT(V4(G[o]) - exp(V4(Y[o])) * acc); }} }}\n\
         \x20 else {{ for (var i = 0u; i < d; i++) {{ let o = base + i * inner; let yv = V4(Y[o]); DX[o] = OUT(yv * (V4(G[o]) - acc)); }} }}\n}}\n",
        vec_prelude_for(s),
        bwd_binds(),
    )
}

use Access::{Read as R, ReadWrite as RW};
static SOFTMAX_BWD_ROWS: KernelDef =
    KernelDef { name: "softmax_bwd_rows", storage: &[R, R, RW], source: Source::Generated(gen_rows) };
static SOFTMAX_BWD_COLS: KernelDef =
    KernelDef { name: "softmax_bwd_cols", storage: &[R, R, RW], source: Source::Generated(gen_cols) };

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&SOFTMAX_BWD_ROWS, &SOFTMAX_BWD_COLS];

/// Fused backward of `softmax` (`!log`) or `log_softmax` (`log`) over `[outer, d, inner]` (`dtype`: f32 or f16).
#[allow(clippy::too_many_arguments)]
pub fn softmax_backward_dim(
    ctx: &GpuContext,
    y: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    (outer, d, inner): (usize, usize, usize),
    log: bool,
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "softmax_backward")?;
    let total = prod(&[outer, d, inner])?;
    check_buf(y, total, dtype, "softmax_backward y")?;
    check_buf(grad, total, dtype, "softmax_backward grad")?;
    check_buf(dx, total, dtype, "softmax_backward dx")?;
    if total == 0 {
        return Ok(());
    }
    let half = dtype == DType::F16;
    if inner == 1 {
        let vec4 = d.is_multiple_of(4);
        let units = if vec4 { d / 4 } else { d };
        let k = ctx.kernel(
            &SOFTMAX_BWD_ROWS,
            Spec::new()
                .bool("LOG", log)
                .bool("VEC4", vec4)
                .bool("CACHE", units <= SOFTMAX_BWD_CACHE_MAX)
                .f16(half)
                .subgroups(use_subgroups(ctx)),
        )?;
        let p = Params::new().uz(outer)?.uz(units)?;
        ctx.dispatch(&k, &[y, grad, dx], &p, ctx.grid_1d(outer as u64 * 256, 256)?)
    } else {
        let vec4 = inner.is_multiple_of(4);
        let units_inner = if vec4 { inner / 4 } else { inner };
        let cols = prod(&[outer, units_inner])?;
        let k = ctx.kernel(&SOFTMAX_BWD_COLS, Spec::new().bool("LOG", log).bool("VEC4", vec4).f16(half))?;
        let p = Params::new().uz(cols)?.uz(d)?.uz(units_inner)?;
        ctx.dispatch(&k, &[y, grad, dx], &p, ctx.grid_1d(cols as u64, 256)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_bwd_portable_emits_no_subgroup_tokens() {
        let spec = Spec::new().bool("LOG", false).bool("VEC4", true).bool("CACHE", true).subgroups(false);
        let wgsl = crate::pipeline::render(&SOFTMAX_BWD_ROWS, &spec);
        assert!(!wgsl.contains("subgroup"), "portable softmax_bwd_rows emitted subgroup token:\n{wgsl}");
    }
}
