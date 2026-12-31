//! Fast paths for [`super`]: branchless integer `vec4` `f16` <-> `f32` cast, packed-`u32` `u8 -> f32/f16`
//! cast, 16-byte `vec4<u32>` strided gather / `index_select` / scatter / fill, and batched 2-D transposes: 4×4 values in
//! registers with a cast, or shared-memory padded 32×32 tiles.

use super::{
    Elem, FN_F16_DECODE, FN_F16_ENCODE, IDX_FNS, Indices, Strided, check_rank, coords, index_at_fn,
    push_dims_all, scale_inner_aligned,
};
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{emit_binds, wgsl_1d};
use crate::pipeline::{Access, KernelDef, Params, Spec};

const RW: &[Access] = &[Access::Read, Access::ReadWrite];
const RRW: &[Access] = &[Access::Read, Access::Read, Access::ReadWrite];

/// `encode4(f32 bits) -> packed f16 bits`, with a branchless path for four zero or normal results.
const FN_ENCODE4: &str = "fn encode4(bx: vec4<u32>) -> vec2<u32> {\n\
  let ax = bx & vec4<u32>(0x7fffffffu); let is_zero = ax == vec4<u32>(0u);\n\
  if (all(((ax >= vec4<u32>(0x38800000u)) & (ax < vec4<u32>(0x477ff000u))) | is_zero)) { let sgn = (bx >> vec4<u32>(16u)) & vec4<u32>(0x8000u); let norm = ((ax - vec4<u32>(0x38000000u)) + vec4<u32>(0x0fffu) + ((ax >> vec4<u32>(13u)) & vec4<u32>(1u))) >> vec4<u32>(13u); return pack4(sgn | select(norm, vec4<u32>(0u), is_zero)); }\n\
  return pack4(vec4<u32>(f16bits_u32(bx.x), f16bits_u32(bx.y), f16bits_u32(bx.z), f16bits_u32(bx.w)));\n}\n";

/// `decode4(packed f16 bits) -> f32 bits`, with a branchless path for four zero or normal values.
const FN_DECODE4: &str = "fn decode4(w: vec2<u32>) -> vec4<u32> {\n\
  let h = unpack4(w); let a = h & vec4<u32>(0x7fffu); let is_zero = a == vec4<u32>(0u);\n\
  if (all(((a >= vec4<u32>(0x0400u)) & (a < vec4<u32>(0x7c00u))) | is_zero)) { let sgn = (h & vec4<u32>(0x8000u)) << vec4<u32>(16u); return sgn | select((a << vec4<u32>(13u)) + vec4<u32>(0x38000000u), vec4<u32>(0u), is_zero); }\n\
  return vec4<u32>(f16tof32_bits(h.x), f16tof32_bits(h.y), f16tof32_bits(h.z), f16tof32_bits(h.w));\n}\n";

/// Four 16-bit values in one `vec2<u32>` and one by one.
const FN_PACK4: &str = "fn pack4(h: vec4<u32>) -> vec2<u32> { return h.xz | (h.yw << vec2<u32>(16u)); }\n\
fn unpack4(w: vec2<u32>) -> vec4<u32> { return vec4<u32>(w.x & 0xffffu, w.x >> 16u, w.y & 0xffffu, w.y >> 16u); }\n";

fn gen_cast_f16_vec4(spec: &Spec) -> String {
    let (x, y, fns, f) = if spec.get_bool("TO_F16") {
        ("vec4<u32>", "vec2<u32>", [FN_F16_ENCODE, FN_ENCODE4], "encode4")
    } else {
        ("vec2<u32>", "vec4<u32>", [FN_F16_DECODE, FN_DECODE4], "decode4")
    };
    let pre = format!("{}{FN_PACK4}{}", fns[0], fns[1]);
    wgsl_1d(&[("X", x)], &[("Y", y)], &pre, "pu(0u)", &format!("  Y[i] = {f}(X[pu(1u) + i]);\n"))
}

/// `cast_f16_vec4` of a transposed view: each thread transposes 4×4 values in registers, 32×32 per workgroup.
fn gen_cast_transpose_vec4(spec: &Spec) -> String {
    let (x, y, load, store, fns) = if spec.get_bool("TO_F16") {
        ("vec4<u32>", "vec2<u32>", "", "encode4", [FN_F16_ENCODE, FN_ENCODE4])
    } else {
        ("vec2<u32>", "vec4<u32>", "decode4", "", [FN_F16_DECODE, FN_DECODE4])
    };
    let row = |j: u32| format!("  let v{j} = {load}(X[src + {j}u * row_st]);\n");
    let col =
        |j: u32| format!("  Y[dst + {j}u * r4] = {store}(vec4<u32>(v0[{j}], v1[{j}], v2[{j}], v3[{j}]));\n");
    format!(
        "{}{}{FN_PACK4}{}@compute @workgroup_size(8, 8) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let r4 = pu(0u); let c4 = pu(1u); let row_st = pu(4u); let c = wid.x * 8u + lid.x; let r = wid.y * 8u + lid.y;\n\
         \x20 if (r >= r4 || c >= c4) {{ return; }}\n\
         \x20 let src = pu(2u) + wid.z * pu(3u) + r * 4u * row_st + c; let dst = (wid.z * c4 + c) * 4u * r4 + r;\n{}{}}}\n",
        emit_binds(&[("X", x)], &[("Y", y)]),
        fns[0],
        fns[1],
        (0..4).map(row).collect::<String>(),
        (0..4).map(col).collect::<String>(),
    )
}

fn gen_fill_vec4(_: &Spec) -> String {
    wgsl_1d(
        &[],
        &[("Y", "vec4<u32>")],
        "",
        "pu(0u)",
        "  let p0 = pu(1u); let p1 = pu(2u); Y[i] = vec4<u32>(p0, p1, p0, p1);\n",
    )
}

fn gen_move_vec4(spec: &Spec) -> String {
    let (mode, rank) = (spec.get_u32("MODE", 0), spec.get_u32("RANK", 0));
    let pre = format!(
        "const BAD: u32 = 0xffffffffu;\n{}",
        if mode == 1 { index_at_fn(spec.get_bool("IDX64")) } else { "" }
    );
    let body = if mode == 0 {
        format!("  var src = pu(1u);\n{}  Y[i] = X[src];\n", coords(rank, 4, &[12], &["src"], "i"))
    } else {
        "  let size = pu(1u); let inner = pu(2u); let l = pu(3u); let j = i % inner; let q = i / inner; let v = index_at(q % l, size); if (v == BAD) { Y[i] = vec4<u32>(0u); } else { Y[i] = X[((q / l) * size + v) * inner + j]; }\n".into()
    };
    wgsl_1d(&[("X", "vec4<u32>"), ("IDX", "u32")], &[("Y", "vec4<u32>")], &pre, "pu(0u)", &body)
}

fn gen_scatter_vec4(spec: &Spec) -> String {
    let body = format!(
        "  var src = pu(1u); var dst = pu(2u);\n{}  Y[dst] = X[src];\n",
        coords(spec.get_u32("RANK", 0), 4, &[12, 20], &["src", "dst"], "i")
    );
    wgsl_1d(&[("X", "vec4<u32>")], &[("Y", "vec4<u32>")], "", "pu(0u)", &body)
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
    wgsl_1d(
        &[("X", "u32")],
        &[("Y", out_ty)],
        "",
        "pu(0u)",
        &format!(
            "  let w = X[pu(1u) + i]; let v = vec4<f32>(f32(w & 0xffu), f32((w >> 8u) & 0xffu), f32((w >> 16u) & 0xffu), f32(w >> 24u)); Y[i] = {store};\n"
        ),
    )
}

fn load_idx_vec4(idx64: bool) -> &'static str {
    if idx64 {
        "  let a = IDX[2u * i]; let b = IDX[2u * i + 1u]; let i0 = select(BAD, a.x, a.y == 0u && a.x < size); let i1 = select(BAD, a.z, a.w == 0u && a.z < size); let i2 = select(BAD, b.x, b.y == 0u && b.x < size); let i3 = select(BAD, b.z, b.w == 0u && b.z < size);\n"
    } else {
        "  let iv = IDX[i]; let i0 = select(BAD, iv.x, iv.x < size); let i1 = select(BAD, iv.y, iv.y < size); let i2 = select(BAD, iv.z, iv.z < size); let i3 = select(BAD, iv.w, iv.w < size);\n"
    }
}

fn gen_gather_vec4(spec: &Spec) -> String {
    let body = format!(
        "  let size = pu(1u); let inner4 = pu(2u); let di = pu(3u); let inner = inner4 * 4u; let base = ((i / inner4) / di) * size * inner + (i % inner4) * 4u;\n{}\
         \x20 var v0 = 0u; if (i0 != BAD) {{ v0 = X[base + i0 * inner]; }} var v1 = 0u; if (i1 != BAD) {{ v1 = X[base + i1 * inner + 1u]; }} var v2 = 0u; if (i2 != BAD) {{ v2 = X[base + i2 * inner + 2u]; }} var v3 = 0u; if (i3 != BAD) {{ v3 = X[base + i3 * inner + 3u]; }} Y[i] = vec4<u32>(v0, v1, v2, v3);\n",
        load_idx_vec4(spec.get_bool("IDX64")),
    );
    wgsl_1d(&[("X", "u32"), ("IDX", "vec4<u32>")], &[("Y", "vec4<u32>")], IDX_FNS, "pu(0u)", &body)
}

static CAST_F16_VEC4: KernelDef = KernelDef::generated("cast_f16_vec4", RW, gen_cast_f16_vec4);
static CAST_U8_VEC4: KernelDef = KernelDef::generated("cast_u8_vec4", RW, gen_cast_u8_vec4);
static FILL_VEC4: KernelDef = KernelDef::generated("fill_vec4", &[Access::ReadWrite], gen_fill_vec4);
static MOVE_VEC4: KernelDef = KernelDef::generated("move_vec4", RRW, gen_move_vec4);
static SCATTER_VEC4: KernelDef = KernelDef::generated("scatter_vec4", RW, gen_scatter_vec4);
static STRIDED_TRANSPOSE: KernelDef = KernelDef::generated("strided_transpose", RW, gen_strided_transpose);
static CAST_TRANSPOSE_VEC4: KernelDef =
    KernelDef::generated("cast_transpose_vec4", RW, gen_cast_transpose_vec4);
static GATHER_VEC4: KernelDef = KernelDef::generated("gather_vec4", RRW, gen_gather_vec4);

pub(super) static FAST_DEFS: &[&KernelDef] = &[
    &CAST_F16_VEC4,
    &FILL_VEC4,
    &MOVE_VEC4,
    &SCATTER_VEC4,
    &STRIDED_TRANSPOSE,
    &CAST_U8_VEC4,
    &GATHER_VEC4,
    &CAST_TRANSPOSE_VEC4,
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
    let p = push_dims_all(Params::new().uz(units)?.uz(offs[0])?, &cd, &[&cs[0]])?;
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

/// Attempts the 16-byte `vec4` fast path for a 4-byte `gather`; returns `Ok(true)` if dispatched.
pub(super) fn try_gather_idx_vec4(
    ctx: &GpuContext,
    elem: Elem,
    x: &wgpu::Buffer,
    (outer, d, inner): (usize, usize, usize),
    idx: Indices<'_>,
    di: usize,
    out: &wgpu::Buffer,
) -> Result<bool> {
    if elem.bytes() != 4
        || d == 0
        || !inner.is_multiple_of(4)
        || super::prod(&[outer, d, inner])? > u32::MAX as usize
        || idx.len > u32::MAX as usize
    {
        return Ok(false);
    }
    let units = idx.len / 4;
    dispatch_1d(
        ctx,
        &GATHER_VEC4,
        Spec::new().bool("IDX64", idx.i64),
        &[x, idx.buf, out],
        &Params::new().uz(units)?.uz(d)?.uz(inner / 4)?.uz(di)?,
        units,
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
    let p = push_dims_all(Params::new().uz(units)?.uz(offs[0])?.uz(offs[1])?, &cd, &[&cs[0], &cs[1]])?;
    dispatch_1d(ctx, &SCATTER_VEC4, Spec::new().u32("RANK", cd.len() as u32), &[src, dst], &p, units)
}

/// `([B, C, R], [batch stride, row stride])` of a view that reads `[B, R, C]` rows as `[B, C, R]`.
fn transposed(dims: &[usize], st: &[usize]) -> Option<([usize; 3], [usize; 2])> {
    match dims.len() {
        2 if st[0] == 1 => Some(([1, dims[0], dims[1]], [0, st[1]])),
        3 if st[1] == 1 => Some(([dims[0], dims[1], dims[2]], [st[0], st[2]])),
        _ => None,
    }
}

/// Whether one dispatch of 32×32 tiles covers the transpose and `u32` indices reach all of it.
fn transpose_fits(ctx: &GpuContext, [b, c, r]: [usize; 3], view: &Strided) -> Result<bool> {
    let max_wg = ctx.caps().max_workgroups_per_dim as usize;
    let max = u32::MAX as usize;
    Ok([b, c.div_ceil(32), r.div_ceil(32)].iter().all(|&n| n <= max_wg)
        && super::prod(&[b, c, r])? <= max
        && view.extent()? <= max)
}

/// Attempts the cast between F32 and F16 of a `[B, R, C]` tensor read as `[B, C, R]` in one pass; returns `Ok(true)` if
/// dispatched. Rows and columns must be multiples of 4.
pub(super) fn try_cast_transpose_vec4(
    ctx: &GpuContext,
    (from, to): (Elem, Elem),
    src: &wgpu::Buffer,
    view: &Strided,
    dims: &[usize],
    st: &[usize],
    dst: &wgpu::Buffer,
) -> Result<bool> {
    let to_f16 = match (from, to) {
        (Elem::F32, Elem::F16) => true,
        (Elem::F16, Elem::F32) => false,
        _ => return Ok(false),
    };
    let Some((dims @ [b, c, r], [b_stride, row_stride])) = transposed(dims, st) else { return Ok(false) };
    if [c, r, b_stride, row_stride, view.offset].iter().any(|n| !n.is_multiple_of(4))
        || !transpose_fits(ctx, dims, view)?
    {
        return Ok(false);
    }
    let k = ctx.kernel(&CAST_TRANSPOSE_VEC4, Spec::new().bool("TO_F16", to_f16))?;
    let p = Params::new().uz(r / 4)?.uz(c / 4)?.uz(view.offset / 4)?.uz(b_stride / 4)?.uz(row_stride / 4)?;
    ctx.dispatch(&k, &[src, dst], &p, [c.div_ceil(32) as u32, r.div_ceil(32) as u32, b as u32])?;
    Ok(true)
}

/// Attempts the shared-memory 32×32 padded tiled transpose fast path for `[B, R, C] -> [B, C, R]` gathers.
pub(super) fn try_tiled_transpose(
    ctx: &GpuContext,
    elem: Elem,
    src: &wgpu::Buffer,
    view: &Strided,
    dims: &[usize],
    st: &[usize],
    dst: &wgpu::Buffer,
) -> Result<bool> {
    if !matches!(elem, Elem::F32 | Elem::U32 | Elem::I64) && !(elem == Elem::F16 && ctx.caps().shader_f16) {
        return Ok(false);
    }
    let Some((dims @ [b, c, r], [b_stride, row_stride])) = transposed(dims, st) else { return Ok(false) };
    if !transpose_fits(ctx, dims, view)? {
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
