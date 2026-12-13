//! Arg-reductions (`argmax` / `argmin`) over dense f32 `[outer, r, inner]`:
//! - Contiguous rows (`inner == 1` above the dispatch threshold): 256-thread workgroup-parallel `vec4` +
//!   1-barrier 32-wide subgroup reduction (or portable shared-memory tree), with 2-pass split-K for long `r`.
//! - General (`inner > 1` or tiny `r`): one coalesced thread per output column (`shaders/arg_reduce.wgsl`).

use super::split_plan;
use crate::DType;
use crate::context::GpuContext;
use crate::error::{Result, shape_err};
use crate::kernels::{check_buf, emit_binds, prod, use_subgroups, wg256_entry};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

pub(super) static ARG: KernelDef = KernelDef {
    name: "arg_reduce",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Static(include_str!("../../shaders/arg_reduce.wgsl")),
};

fn gen_arg_rows(spec: &Spec) -> String {
    let (mode, sg) = (spec.get_u32("MODE", 0), spec.is_subgroups());
    let vec4 = mode < 2 && spec.get_bool("VEC4");
    let x_ty = match (mode, vec4) {
        (2, _) => "u32",
        (_, true) => "vec4<f32>",
        _ => "f32",
    };
    let loop_hdr = match mode {
        0 => "let r = pu(1u); let base = row * r; for (var i = lid; i < r; i += 256u)",
        1 => {
            "let r = pu(1u); let splits = pu(2u); let chunk = pu(3u); let start = (row % splits) * chunk; let end = min(start + chunk, r); let base = (row / splits) * r; for (var i = start + lid; i < end; i += 256u)"
        }
        _ => "let splits = pu(1u); let base = row * splits; for (var i = lid; i < splits; i += 256u)",
    };
    let step = match (mode, vec4) {
        (2, _) => {
            "let o = 2u * (base + i); let v = bitcast<f32>(X[o]); let idx = X[o + 1u]; if (arg_better(v, idx, bv, bi)) { bv = v; bi = idx; }"
        }
        (_, true) => {
            "let v = X[base + i]; let b = i * 4u; \
            if (arg_better(v.x, b, bv, bi)) { bv = v.x; bi = b; } if (arg_better(v.y, b + 1u, bv, bi)) { bv = v.y; bi = b + 1u; } \
            if (arg_better(v.z, b + 2u, bv, bi)) { bv = v.z; bi = b + 2u; } if (arg_better(v.w, b + 3u, bv, bi)) { bv = v.w; bi = b + 3u; }"
        }
        _ => "let v = X[base + i]; if (arg_better(v, i, bv, bi)) { bv = v; bi = i; }",
    };
    let (sh_n, finish) = if sg {
        (
            8u32,
            "  for (var off = 16u; off > 0u; off >>= 1u) { let ov = subgroupShuffleDown(bv, off); let oi = subgroupShuffleDown(bi, off); if (lane < off && arg_better(ov, oi, bv, bi)) { bv = ov; bi = oi; } }\n\
             \x20 if (lane == 0u) { sh_v[min(sgid, 7u)] = bv; sh_i[min(sgid, 7u)] = bi; } workgroupBarrier();\n\
             \x20 if (lid == 0u && valid) { var fv = sh_v[0]; var fi = sh_i[0]; for (var s = 1u; s < 8u; s += 1u) { if (arg_better(sh_v[s], sh_i[s], fv, fi)) { fv = sh_v[s]; fi = sh_i[s]; } } arg_write(row, fv, fi); }\n",
        )
    } else {
        (
            256u32,
            "  sh_v[lid] = bv; sh_i[lid] = bi; workgroupBarrier();\n\
             \x20 for (var s = 128u; s > 0u; s >>= 1u) { if (lid < s && arg_better(sh_v[lid + s], sh_i[lid + s], sh_v[lid], sh_i[lid])) { sh_v[lid] = sh_v[lid + s]; sh_i[lid] = sh_i[lid + s]; } workgroupBarrier(); }\n\
             \x20 if (lid == 0u && valid) { arg_write(row, sh_v[0], sh_i[0]); }\n",
        )
    };
    format!(
        "{}{}var<workgroup> sh_v: array<f32, {sh_n}>; var<workgroup> sh_i: array<u32, {sh_n}>;\n\
         fn arg_rows_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
         \x20 let row = wid.y * nwg.x + wid.x; let valid = row < pu(0u); var bv = 0.0; var bi = ARG_EMPTY;\n\
         \x20 if (valid) {{ {loop_hdr} {{ {step} }} }}\n{finish}}}{}",
        emit_binds(&[("X", x_ty)], &[("Y", "u32")]),
        include_str!("../../shaders/arg_reduce_rows.wgsl"),
        wg256_entry("arg_rows_run", sg),
    )
}

pub(super) static ARG_ROWS: KernelDef = KernelDef {
    name: "arg_reduce_rows",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_arg_rows),
};

/// Index of the first maximum (`max`) or minimum over the middle axis of dense f32 `[outer, r, inner]`, as
/// `i64` (two words per element) into `y` (`[outer, inner]`). NaN counts as the extreme (the first NaN wins).
pub fn arg_reduce(
    ctx: &GpuContext,
    max: bool,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    outer: usize,
    r: usize,
    inner: usize,
) -> Result<()> {
    check_buf(x, prod(&[outer, r, inner])?, DType::F32, "arg_reduce input")?;
    check_buf(y, prod(&[outer, inner, 2])?, DType::F32, "arg_reduce output")?;
    let n = outer * inner;
    if n == 0 {
        return Ok(());
    }
    if r == 0 {
        return Err(shape_err("arg_reduce over an empty dimension"));
    }
    let use_rows = inner == 1
        && r < u32::MAX as usize
        && (r >= 256 || (!r.is_multiple_of(4) && r >= 128) || (outer < 256 && r >= 64));
    if use_rows {
        let (sg, vec4) = (use_subgroups(ctx), r.is_multiple_of(4));
        let (q, (splits, chunk)) = (if vec4 { 4 } else { 1 }, split_plan(outer, r, 1));
        let run_rows = |mode, v4, bufs: &[&wgpu::Buffer], p: &Params, rows: usize| -> Result<()> {
            let k = ctx.kernel(
                &ARG_ROWS,
                Spec::new().bool("MAX", max).u32("MODE", mode).bool("VEC4", v4).subgroups(sg),
            )?;
            ctx.dispatch(&k, bufs, p, ctx.grid_1d(rows as u64 * 256, 256)?)
        };
        if splits > 1 {
            let outer_s = prod(&[outer, splits])?;
            let part = ctx.alloc(DType::F32.bytes(prod(&[outer_s, 2])?))?;
            run_rows(
                1,
                vec4,
                &[x, part.raw()],
                &Params::new().uz(outer_s)?.uz(r / q)?.uz(splits)?.uz(chunk / q)?,
                outer_s,
            )?;
            return run_rows(2, false, &[part.raw(), y], &Params::new().uz(outer)?.uz(splits)?, outer);
        }
        return run_rows(0, vec4, &[x, y], &Params::new().uz(outer)?.uz(r / q)?, outer);
    }
    let k = ctx.kernel(&ARG, Spec::new().bool("MAX", max))?;
    let p = Params::new().uz(n)?.uz(r)?.uz(inner)?;
    ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(n as u64, 256)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arg_rows_portable_emits_no_subgroup_tokens() {
        for mode in [0u32, 1, 2] {
            let spec =
                Spec::new().bool("MAX", true).u32("MODE", mode).bool("VEC4", mode < 2).subgroups(false);
            let wgsl = crate::pipeline::render(&ARG_ROWS, &spec);
            assert!(
                !wgsl.contains("subgroup"),
                "portable arg_reduce_rows mode={mode} emitted subgroup token:\n{wgsl}"
            );
        }
    }
}
