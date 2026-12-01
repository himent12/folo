//! Fused WGSL `softmax` and `log_softmax` backward kernels over any dimension (`[outer, d, inner]`), f32 and f16.
//!
//! - `inner == 1` (`softmax_bwd_rows`): one 256-thread workgroup per row, `vec4` loads/stores when `d % 4 == 0`,
//!   per-thread register caching up to 4 units (`d <= 4096` with `VEC4`, `d <= 1024` scalar), and 1-barrier
//!   32-wide subgroup reduction with a portable 8-barrier shared-memory tree fallback.
//! - `inner > 1` (`softmax_bwd_cols`): coalesced column kernel (`vec4` when `inner % 4 == 0`), one thread per
//!   `(outer, col_unit)` walking `d` in two passes.

use std::fmt::Write as _;

use super::{
    WGSL_LANE_SUM, check_buf, prod, use_subgroups, vec_prelude_for, wg256_entry, wg256_reduce_sum_fn,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

/// Max per-row units cached in per-thread registers (4 units × 256 threads).
const SOFTMAX_BWD_CACHE_MAX: usize = 1024;

const COLS_BODY: &str = r#"
@group(0) @binding(1) var<storage, read> Y: array<E>;
@group(0) @binding(2) var<storage, read> G: array<E>;
@group(0) @binding(3) var<storage, read_write> DX: array<E>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    let t = linear_id(wid, nwg, lid, 256u);
    if (t >= pu(0u)) { return; }
    let d = pu(1u);
    let inner = pu(2u);
    let base = (t / inner) * d * inner + t % inner;
    var acc = vec4<f32>(0.0);
    for (var i = 0u; i < d; i++) {
        let o = base + i * inner;
        let gv = V4(G[o]);
        if (LOG) { acc += gv; } else { acc += gv * V4(Y[o]); }
    }
    for (var i = 0u; i < d; i++) {
        let o = base + i * inner;
        let yv = V4(Y[o]);
        let gv = V4(G[o]);
        if (LOG) { DX[o] = OUT(gv - exp(yv) * acc); } else { DX[o] = OUT(yv * (gv - acc)); }
    }
}
"#;

fn gen_rows(s: &Spec) -> String {
    let sg = s.is_subgroups();
    let cache = s.get_bool("CACHE");
    let sh_len = if sg { 8 } else { 256 };
    let mut out = format!(
        "{}{WGSL_LANE_SUM}var<workgroup> sh: array<f32, {sh_len}>;\n{}\
         @group(0) @binding(1) var<storage, read> Y: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read_write> DX: array<E>;\n\
         fn softmax_bwd_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
         \x20 let row = wid.y * nwg.x + wid.x;\n\
         \x20 let valid = row < pu(0u);\n\
         \x20 let units = pu(1u);\n\
         \x20 let base = row * units;\n\
         \x20 var acc = 0.0;\n",
        vec_prelude_for(s),
        wg256_reduce_sum_fn("reduce_sum", "sh", sg, false),
    );
    if cache {
        for r in 0..4u32 {
            let off = r * 256;
            let _ = writeln!(
                out,
                "  var y{r} = vec4<f32>(0.0); var g{r} = vec4<f32>(0.0);\n\
                 \x20 let i{r} = lid + {off}u; let h{r} = valid && i{r} < units;\n\
                 \x20 if (h{r}) {{ y{r} = V4(Y[base + i{r}]); g{r} = V4(G[base + i{r}]); acc += lane_sum(select(g{r} * y{r}, g{r}, LOG)); }}"
            );
        }
        out.push_str(
            "  let rv = vec4<f32>(reduce_sum(lid, sgid, lane, acc));\n\
             \x20 if (!valid) { return; }\n\
             \x20 if (LOG) {\n",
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
             \x20   for (var i = lid; i < units; i += 256u) {\n\
             \x20     let gv = V4(G[base + i]);\n\
             \x20     if (LOG) { acc += lane_sum(gv); } else { acc += lane_sum(gv * V4(Y[base + i])); }\n\
             \x20   }\n  }\n\
             \x20 let rv = vec4<f32>(reduce_sum(lid, sgid, lane, acc));\n\
             \x20 if (!valid) { return; }\n\
             \x20 for (var i = lid; i < units; i += 256u) {\n\
             \x20   let yv = V4(Y[base + i]); let gv = V4(G[base + i]);\n\
             \x20   if (LOG) { DX[base + i] = OUT(gv - exp(yv) * rv); } else { DX[base + i] = OUT(yv * (gv - rv)); }\n\
             \x20 }\n}\n",
        );
    }
    out.push_str(&wg256_entry("softmax_bwd_run", sg));
    out
}

fn gen_cols(s: &Spec) -> String {
    format!("{}{COLS_BODY}", vec_prelude_for(s))
}

static SOFTMAX_BWD_ROWS: KernelDef = KernelDef {
    name: "softmax_bwd_rows",
    storage: &[Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_rows),
};
static SOFTMAX_BWD_COLS: KernelDef = KernelDef {
    name: "softmax_bwd_cols",
    storage: &[Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_cols),
};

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
