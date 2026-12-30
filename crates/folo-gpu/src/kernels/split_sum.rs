//! The finishing pass of split-K column reductions (`split_col_sum_finish`), shared by the LayerNorm / RMSNorm,
//! GroupNorm, gated-residual, `bias + activation` and ViT QKV backward kernels.
//!
//! Those kernels sum `[outer, d]` over `outer` into `splits` partial rows, so that enough workgroups run at once. This
//! pass adds the partial rows up, one or two `[splits, d]` buffers in one dispatch. A column is shared by 8 threads
//! that each load 4 partial rows before adding: the pass reads little (about 1.5 MB after a ViT-S LayerNorm), so its
//! time is the latency of loads that wait for one another, not their bandwidth.

use super::{emit_binds, layer_norm, prod, push_uz, wgsl_sum8_col};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

static SPLIT_COL_SUM_FINISH: KernelDef =
    KernelDef::generated("split_col_sum_finish", &[R, R, RW, RW], gen_split_col_sum_finish);

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(super) static DEFS: &[&KernelDef] = &[&SPLIT_COL_SUM_FINISH];

fn gen_split_col_sum_finish(s: &Spec) -> String {
    let mode = s.get_u32("MODE", 3);
    let on: Vec<char> =
        [(1, 'a'), (2, 'b')].into_iter().filter(|(bit, _)| mode & bit != 0).map(|p| p.1).collect();
    let each = |f: &dyn Fn(char, char) -> String| -> String {
        on.iter().map(|&c| f(c, c.to_ascii_uppercase())).collect()
    };
    format!(
        "{}{}{}\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let units = pu(0u); let splits = pu(1u);\n\
         \x20 let col = (wid.y * nwg.x + wid.x) * 32u + lid.x; let valid = col < units;\n\
         {}\
         \x20 if (valid) {{\n\
         \x20   var sp = lid.y;\n\
         \x20   for (; sp + 24u < splits; sp += 32u) {{\n\
         \x20     let p0 = sp * units + col; let p1 = p0 + 8u * units; let p2 = p1 + 8u * units; let p3 = p2 + 8u * units;\n\
         {}\
         \x20   }}\n\
         \x20   for (; sp < splits; sp += 8u) {{ let p = sp * units + col;{} }}\n\
         \x20 }}\n\
         \x20 let slot = lid.y * 32u + lid.x;{}\n\
         \x20 workgroupBarrier();\n\
         \x20 if (lid.y == 0u && valid) {{\n{}\x20 }}\n\
         }}\n",
        layer_norm::param_f32_prelude(s.get_bool("VEC4")),
        emit_binds(&[("PA", "PF"), ("PB", "PF")], &[("OA", "PF"), ("OB", "PF")]),
        each(&|c, _| format!("var<workgroup> sh_{c}: array<vec4<f32>, 256>;\n")),
        each(&|c, _| format!("  var s{c} = vec4<f32>(0.0);\n")),
        each(&|c, u| format!(
            "      s{c} += (PF4(P{u}[p0]) + PF4(P{u}[p1])) + (PF4(P{u}[p2]) + PF4(P{u}[p3]));\n"
        )),
        each(&|c, u| format!(" s{c} += PF4(P{u}[p]);")),
        each(&|c, _| format!(" sh_{c}[slot] = s{c};")),
        each(&|c, u| format!("    O{u}[col] = PFOUT({});\n", wgsl_sum8_col(&format!("sh_{c}")))),
    )
}

/// Sums one or two `F32` partials `[splits, cols]` over `splits` into `[cols]`. Each of `parts` pairs with the same
/// place in `outs`; at least one pair is present.
pub(crate) fn split_col_sum_finish(
    ctx: &GpuContext,
    parts: (Option<&wgpu::Buffer>, Option<&wgpu::Buffer>),
    outs: (Option<&wgpu::Buffer>, Option<&wgpu::Buffer>),
    splits: usize,
    cols: usize,
) -> Result<()> {
    let (pa, pb) = parts;
    debug_assert!(pa.is_some() == outs.0.is_some() && pb.is_some() == outs.1.is_some());
    let mode = u32::from(pa.is_some()) | (u32::from(pb.is_some()) << 1);
    debug_assert!(mode != 0);
    let vec4 = cols.is_multiple_of(4);
    let units = if vec4 { cols / 4 } else { cols };
    let scratch = (mode != 3).then(|| ctx.alloc(16)).transpose()?;
    let sc = scratch.as_ref().map(|b| b.raw());
    let (oa, ob) = (outs.0.or(sc).expect("out or scratch"), outs.1.or(sc).expect("out or scratch"));
    let k = ctx.kernel(&SPLIT_COL_SUM_FINISH, Spec::new().u32("MODE", mode).bool("VEC4", vec4))?;
    let p = push_uz(Params::new(), &[units, splits])?;
    let grid = ctx.grid_1d(units.div_ceil(32) as u64 * 256, 256)?;
    ctx.dispatch(&k, &[pa.unwrap_or(ctx.dummy()), pb.unwrap_or(ctx.dummy()), oa, ob], &p, grid)
}

/// Runs `dispatch` into `outs` (each `[cols]`, `F32`), or into `splits` partial rows that it then sums into `outs`.
pub(crate) fn run_split_sum_pair(
    ctx: &GpuContext,
    splits: usize,
    cols: usize,
    outs: (&wgpu::Buffer, Option<&wgpu::Buffer>),
    dispatch: impl FnOnce(&wgpu::Buffer, Option<&wgpu::Buffer>) -> Result<()>,
) -> Result<()> {
    if splits == 1 {
        return dispatch(outs.0, outs.1);
    }
    let bytes = DType::F32.bytes(prod(&[splits, cols])?);
    let p0 = ctx.alloc(bytes)?;
    let p1 = outs.1.map(|_| ctx.alloc(bytes)).transpose()?;
    let p1 = p1.as_ref().map(|b| b.raw());
    dispatch(p0.raw(), p1)?;
    split_col_sum_finish(ctx, (Some(p0.raw()), p1), (Some(outs.0), outs.1), splits, cols)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_col_sum_finish_is_portable() {
        for (mode, vec4) in (1..=3).flat_map(|m| [(m, false), (m, true)]) {
            let spec = Spec::new().u32("MODE", mode).bool("VEC4", vec4);
            let _ = crate::pipeline::portable_wgsl(&SPLIT_COL_SUM_FINISH, spec);
        }
    }
}
