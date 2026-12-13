//! Fast paths for [`super`]: branchless integer `vec4` `f16` <-> `f32` cast, packed-`u32` `u8 -> f32/f16`
//! cast, 16-byte `vec4<u32>` strided gather / `index_select` / scatter / fill, and shared-memory padded 32×32
//! batched 2-D transpose.

use super::{
    Elem, FN_ATOMIC_ADD, FN_F16_DECODE, FN_F16_ENCODE, Indices, Strided, check_rank, coords, index_at_fn,
    push_dims, scale_inner_aligned,
};
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{WGSL_MAIN_1D, emit_binds};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

const RW: &[Access] = &[Access::Read, Access::ReadWrite];
const RRW: &[Access] = &[Access::Read, Access::Read, Access::ReadWrite];

fn gen_cast_f16_vec4(spec: &Spec) -> String {
    if spec.get_bool("TO_F16") {
        format!(
            "{}{FN_F16_ENCODE}{WGSL_MAIN_1D}  let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }} let bx = X[pu(1u) + i]; let ax = bx & vec4<u32>(0x7fffffffu); let is_zero = ax == vec4<u32>(0u);\n\
             \x20 if (all(((ax >= vec4<u32>(0x38800000u)) & (ax < vec4<u32>(0x477ff000u))) | is_zero)) {{ let sgn = (bx >> vec4<u32>(16u)) & vec4<u32>(0x8000u); let norm = ((ax - vec4<u32>(0x38000000u)) + vec4<u32>(0x0fffu) + ((ax >> vec4<u32>(13u)) & vec4<u32>(1u))) >> vec4<u32>(13u); let h = sgn | select(norm, vec4<u32>(0u), is_zero); Y[i] = vec2<u32>(h.x | (h.y << 16u), h.z | (h.w << 16u)); return; }}\n\
             \x20 Y[i] = vec2<u32>(f16bits_u32(bx.x) | (f16bits_u32(bx.y) << 16u), f16bits_u32(bx.z) | (f16bits_u32(bx.w) << 16u));\n}}\n",
            emit_binds(&[("X", "vec4<u32>")], &[("Y", "vec2<u32>")]),
        )
    } else {
        format!(
            "{}{FN_F16_DECODE}{WGSL_MAIN_1D}  let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }} let w = X[pu(1u) + i]; let h = vec4<u32>(w.x & 0xffffu, w.x >> 16u, w.y & 0xffffu, w.y >> 16u); let a = h & vec4<u32>(0x7fffu); let is_zero = a == vec4<u32>(0u);\n\
             \x20 if (all(((a >= vec4<u32>(0x0400u)) & (a < vec4<u32>(0x7c00u))) | is_zero)) {{ let sgn = (h & vec4<u32>(0x8000u)) << vec4<u32>(16u); Y[i] = sgn | select((a << vec4<u32>(13u)) + vec4<u32>(0x38000000u), vec4<u32>(0u), is_zero); return; }}\n\
             \x20 Y[i] = vec4<u32>(f16tof32_bits(h.x), f16tof32_bits(h.y), f16tof32_bits(h.z), f16tof32_bits(h.w));\n}}\n",
            emit_binds(&[("X", "vec2<u32>")], &[("Y", "vec4<u32>")]),
        )
    }
}

const FILL_VEC4_SRC: &str = "@group(0) @binding(1) var<storage, read_write> Y: array<vec4<u32>>;\n\
@compute @workgroup_size(256) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) { let t = linear_id(wid, nwg, lid, 256u); if (t >= pu(0u)) { return; } let p0 = pu(1u); let p1 = pu(2u); Y[t] = vec4<u32>(p0, p1, p0, p1); }\n";

fn gen_move_vec4(spec: &Spec) -> String {
    let (mode, rank) = (spec.get_u32("MODE", 0), spec.get_u32("RANK", 0));
    let idx_fn = if mode == 1 { index_at_fn(spec.get_bool("IDX64")) } else { "" };
    let body = if mode == 0 {
        format!("  var src = pu(1u);\n{}  Y[t] = X[src];\n", coords(rank, 4, &[12], &["src"], "t"))
    } else {
        "  let size = pu(1u); let inner = pu(2u); let l = pu(3u); let j = t % inner; let q = t / inner; let v = index_at(q % l, size); if (v == BAD) { Y[t] = vec4<u32>(0u); } else { Y[t] = X[((q / l) * size + v) * inner + j]; }\n".into()
    };
    format!(
        "{}const BAD: u32 = 0xffffffffu;\n{idx_fn}{WGSL_MAIN_1D}  let t = linear_id(wid, nwg, lid, 256u); if (t >= pu(0u)) {{ return; }}\n{body}}}\n",
        emit_binds(&[("X", "vec4<u32>"), ("IDX", "u32")], &[("Y", "vec4<u32>")])
    )
}

fn gen_scatter_vec4(spec: &Spec) -> String {
    format!(
        "{}{WGSL_MAIN_1D}  let e = linear_id(wid, nwg, lid, 256u); if (e >= pu(0u)) {{ return; }} var src = pu(1u); var dst = pu(2u);\n{}  Y[dst] = X[src];\n}}\n",
        emit_binds(&[("X", "vec4<u32>")], &[("Y", "vec4<u32>")]),
        coords(spec.get_u32("RANK", 0), 4, &[12, 20], &["src", "dst"], "e")
    )
}

fn gen_strided_transpose(spec: &Spec) -> String {
    let ty = match spec.get_u32("EB", 4) {
        2 => "T",
        8 => "vec2<u32>",
        _ => "u32",
    };
    format!(
        "{}var<workgroup> tile: array<{ty}, 1056>;\n@compute @workgroup_size(32, 8) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n  let r = pu(0u); let c = pu(1u); let base_in = pu(2u) + wid.z * pu(3u); let row_st = pu(4u); let base_out = wid.z * c * r; let c0 = wid.x * 32u; let r0 = wid.y * 32u;\n  for (var k = 0u; k < 4u; k += 1u) {{ let j = lid.y + k * 8u; let row = r0 + j; let col = c0 + lid.x; if (row < r && col < c) {{ tile[j * 33u + lid.x] = X[base_in + row * row_st + col]; }} }}\n  workgroupBarrier();\n  for (var k = 0u; k < 4u; k += 1u) {{ let j = lid.y + k * 8u; let col = c0 + j; let row = r0 + lid.x; if (row < r && col < c) {{ Y[base_out + col * r + row] = tile[lid.x * 33u + j]; }} }}\n}}\n",
        emit_binds(&[("X", ty)], &[("Y", ty)]),
    )
}

fn gen_cast_u8_vec4(spec: &Spec) -> String {
    let (out_ty, store) = if spec.get_bool("TO_F16") {
        ("vec2<u32>", "vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw))")
    } else {
        ("vec4<f32>", "v")
    };
    format!(
        "{}{WGSL_MAIN_1D}  let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }} let w = X[pu(1u) + i]; let v = vec4<f32>(f32(w & 0xffu), f32((w >> 8u) & 0xffu), f32((w >> 16u) & 0xffu), f32(w >> 24u)); Y[i] = {store};\n}}\n",
        emit_binds(&[("X", "u32")], &[("Y", out_ty)])
    )
}

fn load_idx_vec4(idx64: bool) -> &'static str {
    if idx64 {
        "  let a = IDX[2u * t]; let b = IDX[2u * t + 1u]; let i0 = select(BAD, a.x, a.y == 0u && a.x < size); let i1 = select(BAD, a.z, a.w == 0u && a.z < size); let i2 = select(BAD, b.x, b.y == 0u && b.x < size); let i3 = select(BAD, b.z, b.w == 0u && b.z < size);\n"
    } else {
        "  let iv = IDX[t]; let i0 = select(BAD, iv.x, iv.x < size); let i1 = select(BAD, iv.y, iv.y < size); let i2 = select(BAD, iv.z, iv.z < size); let i3 = select(BAD, iv.w, iv.w < size);\n"
    }
}

fn gen_indexed4_vec4(spec: &Spec, scatter_add: bool) -> String {
    let (binds, helper, body) = if scatter_add {
        (
            emit_binds(&[("SRC", "vec4<f32>"), ("IDX", "vec4<u32>")], &[("Y", "atomic<u32>")]),
            FN_ATOMIC_ADD,
            "  let s4 = SRC[t]; if (i0 != BAD) { add(base + i0 * inner, s4.x); } if (i1 != BAD) { add(base + i1 * inner + 1u, s4.y); } if (i2 != BAD) { add(base + i2 * inner + 2u, s4.z); } if (i3 != BAD) { add(base + i3 * inner + 3u, s4.w); }\n",
        )
    } else {
        (
            emit_binds(&[("X", "u32"), ("IDX", "vec4<u32>")], &[("Y", "vec4<u32>")]),
            "",
            "  var v0 = 0u; if (i0 != BAD) { v0 = X[base + i0 * inner]; } var v1 = 0u; if (i1 != BAD) { v1 = X[base + i1 * inner + 1u]; } var v2 = 0u; if (i2 != BAD) { v2 = X[base + i2 * inner + 2u]; } var v3 = 0u; if (i3 != BAD) { v3 = X[base + i3 * inner + 3u]; } Y[t] = vec4<u32>(v0, v1, v2, v3);\n",
        )
    };
    format!(
        "{binds}const BAD: u32 = 0xffffffffu;\n{helper}{WGSL_MAIN_1D}  let t = linear_id(wid, nwg, lid, 256u); if (t >= pu(0u)) {{ return; }} let size = pu(1u); let inner4 = pu(2u); let di = pu(3u); let inner = inner4 * 4u; let base = ((t / inner4) / di) * size * inner + (t % inner4) * 4u;\n{}{body}}}\n",
        load_idx_vec4(spec.get_bool("IDX64"))
    )
}

fn gen_index_add_vec4(spec: &Spec) -> String {
    format!(
        "{}const BAD: u32 = 0xffffffffu;\n{}{FN_ATOMIC_ADD}{WGSL_MAIN_1D}  let t = linear_id(wid, nwg, lid, 256u); if (t >= pu(0u)) {{ return; }} let size = pu(1u); let inner4 = pu(2u); let l = pu(3u); let j4 = t % inner4; let q = t / inner4; let v = index_at(q % l, size); if (v == BAD) {{ return; }} let s4 = SRC[t]; let dst = (((q / l) * size + v) * inner4 + j4) * 4u; add(dst, s4.x); add(dst + 1u, s4.y); add(dst + 2u, s4.z); add(dst + 3u, s4.w);\n}}\n",
        emit_binds(&[("SRC", "vec4<f32>"), ("IDX", "u32")], &[("Y", "atomic<u32>")]),
        index_at_fn(spec.get_bool("IDX64")),
    )
}

macro_rules! kdef {
    ($id:ident, $name:literal, $st:expr, $src:expr) => {
        static $id: KernelDef = KernelDef { name: $name, storage: $st, source: $src };
    };
}
kdef!(CAST_F16_VEC4, "cast_f16_vec4", RW, Source::Generated(gen_cast_f16_vec4));
kdef!(CAST_U8_VEC4, "cast_u8_vec4", RW, Source::Generated(gen_cast_u8_vec4));
kdef!(FILL_VEC4, "fill_vec4", &[Access::ReadWrite], Source::Static(FILL_VEC4_SRC));
kdef!(MOVE_VEC4, "move_vec4", RRW, Source::Generated(gen_move_vec4));
kdef!(SCATTER_VEC4, "scatter_vec4", RW, Source::Generated(gen_scatter_vec4));
kdef!(STRIDED_TRANSPOSE, "strided_transpose", RW, Source::Generated(gen_strided_transpose));
kdef!(GATHER_VEC4, "gather_vec4", RRW, Source::Generated(|s| gen_indexed4_vec4(s, false)));
kdef!(INDEX_ADD_VEC4, "index_add_vec4", RRW, Source::Generated(gen_index_add_vec4));
kdef!(SCATTER_ADD_VEC4, "scatter_add_vec4", RRW, Source::Generated(|s| gen_indexed4_vec4(s, true)));

pub(super) static FAST_DEFS: &[&KernelDef] = &[
    &CAST_F16_VEC4,
    &FILL_VEC4,
    &MOVE_VEC4,
    &SCATTER_VEC4,
    &STRIDED_TRANSPOSE,
    &CAST_U8_VEC4,
    &GATHER_VEC4,
    &INDEX_ADD_VEC4,
    &SCATTER_ADD_VEC4,
];

const fn elems_per_vec4(elem: Elem) -> usize {
    16 / elem.bytes()
}

fn dispatch_1d(
    ctx: &GpuContext,
    def: &'static KernelDef,
    spec: Spec,
    bufs: &[&wgpu::Buffer],
    p: &Params,
    units: usize,
) -> Result<bool> {
    let k = ctx.kernel(def, spec)?;
    ctx.dispatch(&k, bufs, p, ctx.grid_1d(units as u64, 256)?)?;
    Ok(true)
}

/// Attempts the `vec4` `f16 <-> f32` or `u8 -> f32/f16` cast fast path; returns `Ok(true)` if dispatched.
pub(super) fn try_cast_vec4(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    from: Elem,
    offset: usize,
    dst: &wgpu::Buffer,
    to: Elem,
    n: usize,
) -> Result<bool> {
    let (def, to_f16) = match (from, to) {
        (Elem::F32, Elem::F16) => (&CAST_F16_VEC4, true),
        (Elem::F16, Elem::F32) => (&CAST_F16_VEC4, false),
        (Elem::U8, Elem::F16) => (&CAST_U8_VEC4, true),
        (Elem::U8, Elem::F32) => (&CAST_U8_VEC4, false),
        _ => return Ok(false),
    };
    if !n.is_multiple_of(4) || !offset.is_multiple_of(4) {
        return Ok(false);
    }
    dispatch_1d(
        ctx,
        def,
        Spec::new().bool("TO_F16", to_f16),
        &[src, dst],
        &Params::new().uz(n / 4)?.uz(offset / 4)?,
        n / 4,
    )
}

/// Attempts the 16-byte `vec4<u32>` fill fast path; returns `Ok(true)` if dispatched.
pub(super) fn try_fill_vec4(
    ctx: &GpuContext,
    dst: &wgpu::Buffer,
    words: usize,
    p0: u32,
    p1: u32,
) -> Result<bool> {
    if !words.is_multiple_of(4) {
        return Ok(false);
    }
    dispatch_1d(ctx, &FILL_VEC4, Spec::new(), &[dst], &Params::new().uz(words / 4)?.u(p0).u(p1), words / 4)
}

/// Attempts the 16-byte `vec4<u32>` strided gather fast path; returns `Ok(true)` if dispatched.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_gather_vec4(
    ctx: &GpuContext,
    elem: Elem,
    src: &wgpu::Buffer,
    dims: &[usize],
    st: &[usize],
    offset: usize,
    dst: &wgpu::Buffer,
    n: usize,
) -> Result<bool> {
    let Some((cd, cs, offs)) = scale_inner_aligned(elems_per_vec4(elem), dims, &[st], &[offset], true) else {
        return Ok(false);
    };
    check_rank("gather_strided", cd.len())?;
    let units = n / elems_per_vec4(elem);
    let p = push_dims(push_dims(Params::new().uz(units)?.uz(offs[0])?, 4, &cd, 1)?, 12, &cs[0], 0)?;
    dispatch_1d(
        ctx,
        &MOVE_VEC4,
        Spec::new().u32("MODE", 0).u32("RANK", cd.len() as u32).bool("IDX64", false),
        &[src, ctx.dummy(), dst],
        &p,
        units,
    )
}

/// Attempts the 16-byte `vec4<u32>` `index_select` fast path; returns `Ok(true)` if dispatched.
pub(super) fn try_index_select_vec4(
    ctx: &GpuContext,
    elem: Elem,
    x: &wgpu::Buffer,
    (_outer, d, inner): (usize, usize, usize),
    idx: Indices<'_>,
    out: &wgpu::Buffer,
    n: usize,
) -> Result<bool> {
    let per = elems_per_vec4(elem);
    if d == 0 || !inner.is_multiple_of(per) {
        return Ok(false);
    }
    let units = n / per;
    let p = Params::new().uz(units)?.uz(d)?.uz(inner / per)?.uz(idx.len)?;
    dispatch_1d(
        ctx,
        &MOVE_VEC4,
        Spec::new().u32("MODE", 1).u32("RANK", 0).bool("IDX64", idx.i64),
        &[x, idx.buf, out],
        &p,
        units,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_idx_vec4(
    ctx: &GpuContext,
    def: &'static KernelDef,
    (outer, d, inner): (usize, usize, usize),
    idx: Indices<'_>,
    l: usize,
    n: usize,
    bufs: &[&wgpu::Buffer],
) -> Result<bool> {
    if d == 0
        || !inner.is_multiple_of(4)
        || super::prod(&[outer, d, inner])? > u32::MAX as usize
        || n > u32::MAX as usize
    {
        return Ok(false);
    }
    dispatch_1d(
        ctx,
        def,
        Spec::new().bool("IDX64", idx.i64),
        bufs,
        &Params::new().uz(n / 4)?.uz(d)?.uz(inner / 4)?.uz(l)?,
        n / 4,
    )
}

/// Attempts the 16-byte `vec4<u32>` `gather` fast path for 4-byte elements (`F32`/`U32`) with `inner % 4 == 0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_gather_op_vec4(
    ctx: &GpuContext,
    elem: Elem,
    x: &wgpu::Buffer,
    dims: (usize, usize, usize),
    idx: Indices<'_>,
    di: usize,
    out: &wgpu::Buffer,
    n: usize,
) -> Result<bool> {
    if elem.bytes() != 4 {
        Ok(false)
    } else {
        dispatch_idx_vec4(ctx, &GATHER_VEC4, dims, idx, di, n, &[x, idx.buf, out])
    }
}

/// Attempts the `vec4<f32>` `index_add` (`mode == 0`) or `scatter_add` (`mode == 1`) fast path.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_add_vec4(
    ctx: &GpuContext,
    mode: u32,
    out: &wgpu::Buffer,
    dims: (usize, usize, usize),
    idx: Indices<'_>,
    l: usize,
    src: &wgpu::Buffer,
    n: usize,
) -> Result<bool> {
    dispatch_idx_vec4(
        ctx,
        if mode == 0 { &INDEX_ADD_VEC4 } else { &SCATTER_ADD_VEC4 },
        dims,
        idx,
        l,
        n,
        &[src, idx.buf, out],
    )
}

/// Attempts the 16-byte `vec4<u32>` strided scatter fast path; returns `Ok(true)` if dispatched.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_scatter_vec4(
    ctx: &GpuContext,
    elem: Elem,
    src: &wgpu::Buffer,
    dims: &[usize],
    ss: &[usize],
    ds: &[usize],
    src_off: usize,
    dst: &wgpu::Buffer,
    dst_off: usize,
    n: usize,
) -> Result<bool> {
    let Some((cd, cs, offs)) =
        scale_inner_aligned(elems_per_vec4(elem), dims, &[ss, ds], &[src_off, dst_off], true)
    else {
        return Ok(false);
    };
    check_rank("scatter_strided", cd.len())?;
    let units = n / elems_per_vec4(elem);
    let p = push_dims(
        push_dims(push_dims(Params::new().uz(units)?.uz(offs[0])?.uz(offs[1])?, 4, &cd, 1)?, 12, &cs[0], 0)?,
        20,
        &cs[1],
        0,
    )?;
    dispatch_1d(ctx, &SCATTER_VEC4, Spec::new().u32("RANK", cd.len() as u32), &[src, dst], &p, units)
}

/// Attempts the shared-memory 32×32 padded tiled transpose fast path for `[B, R, C] -> [B, C, R]` gathers.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_tiled_transpose(
    ctx: &GpuContext,
    elem: Elem,
    src: &wgpu::Buffer,
    view: &Strided,
    dims: &[usize],
    st: &[usize],
    dst: &wgpu::Buffer,
    n: usize,
) -> Result<bool> {
    if !matches!(elem, Elem::F32 | Elem::U32 | Elem::I64) && !(elem == Elem::F16 && ctx.caps().shader_f16) {
        return Ok(false);
    }
    let (b, c, r, b_stride, row_stride) = match dims.len() {
        2 if st[0] == 1 => (1, dims[0], dims[1], 0, st[1]),
        3 if st[1] == 1 => (dims[0], dims[1], dims[2], st[0], st[2]),
        _ => return Ok(false),
    };
    let max_wg = ctx.caps().max_workgroups_per_dim as usize;
    if c.div_ceil(32) > max_wg
        || r.div_ceil(32) > max_wg
        || b > max_wg
        || n > u32::MAX as usize
        || view.extent()? > u32::MAX as usize
    {
        return Ok(false);
    }
    let k =
        ctx.kernel(&STRIDED_TRANSPOSE, Spec::new().u32("EB", elem.bytes() as u32).f16(elem == Elem::F16))?;
    let p = Params::new().uz(r)?.uz(c)?.uz(view.offset)?.uz(b_stride)?.uz(row_stride)?;
    ctx.dispatch(&k, &[src, dst], &p, [c.div_ceil(32) as u32, r.div_ceil(32) as u32, b as u32])?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_vec4_words_aligns_and_collapses() {
        let p =
            scale_inner_aligned(elems_per_vec4(Elem::F32), &[2, 3, 8], &[&[32, 8, 1]], &[4], true).unwrap();
        assert_eq!(p, (vec![2, 6], vec![vec![8, 1]], vec![1]));

        let p = scale_inner_aligned(elems_per_vec4(Elem::F16), &[3, 8], &[&[16, 1], &[8, 1]], &[8, 0], true)
            .unwrap();
        assert_eq!(p, (vec![3], vec![vec![2], vec![1]], vec![1, 0]));

        let p = scale_inner_aligned(elems_per_vec4(Elem::I64), &[2, 4], &[&[6, 1]], &[2], true).unwrap();
        assert_eq!(p, (vec![2, 2], vec![vec![3, 1]], vec![1]));

        assert!(scale_inner_aligned(elems_per_vec4(Elem::F32), &[2, 8], &[&[8, 1]], &[2], true).is_none());
        assert!(scale_inner_aligned(elems_per_vec4(Elem::F32), &[2, 8], &[&[10, 1]], &[0], true).is_none());
        assert!(scale_inner_aligned(elems_per_vec4(Elem::F16), &[2, 4], &[&[4, 1]], &[0], true).is_none());
    }
}
