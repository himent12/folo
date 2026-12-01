//! Fast paths for [`super`]: branchless integer `vec4` `f16` <-> `f32` cast, packed-`u32` `u8 -> f32/f16`
//! cast, 16-byte `vec4<u32>` strided gather / `index_select` / scatter / fill, and shared-memory padded 32×32
//! batched 2-D transpose.

use super::{
    Elem, FN_ATOMIC_ADD, FN_F16_DECODE, FN_F16_ENCODE, Indices, Strided, check_rank, coords, index_at_fn,
    push_dims, scale_inner_aligned,
};
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::WGSL_MAIN_1D;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

const RW: &[Access] = &[Access::Read, Access::ReadWrite];
const RRW: &[Access] = &[Access::Read, Access::Read, Access::ReadWrite];

/// Branchless integer `vec4` `f16` <-> `f32` cast (reuses exact scalar helpers on rare lanes).
/// Spec: `TO_F16` (bool). Params: 0 = vec4 units (`n / 4`), 1 = source vec4 offset (`offset / 4`).
fn gen_cast_f16_vec4(spec: &Spec) -> String {
    if spec.get_bool("TO_F16") {
        format!(
            "@group(0) @binding(1) var<storage, read> X: array<vec4<u32>>;\n\
             @group(0) @binding(2) var<storage, read_write> Y: array<vec2<u32>>;\n\
             {FN_F16_ENCODE}{WGSL_MAIN_1D}\
             \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
             \x20 let bx = X[pu(1u) + i]; let ax = bx & vec4<u32>(0x7fffffffu);\n\
             \x20 let is_zero = ax == vec4<u32>(0u);\n\
             \x20 let is_norm = (ax >= vec4<u32>(0x38800000u)) & (ax < vec4<u32>(0x477ff000u));\n\
             \x20 if (all(is_norm | is_zero)) {{\n\
             \x20   let sgn = (bx >> vec4<u32>(16u)) & vec4<u32>(0x8000u);\n\
             \x20   let norm = ((ax - vec4<u32>(0x38000000u)) + vec4<u32>(0x0fffu) + ((ax >> vec4<u32>(13u)) & vec4<u32>(1u))) >> vec4<u32>(13u);\n\
             \x20   let h = sgn | select(norm, vec4<u32>(0u), is_zero);\n\
             \x20   Y[i] = vec2<u32>(h.x | (h.y << 16u), h.z | (h.w << 16u)); return;\n\
             \x20 }}\n\
             \x20 Y[i] = vec2<u32>(f16bits_u32(bx.x) | (f16bits_u32(bx.y) << 16u), f16bits_u32(bx.z) | (f16bits_u32(bx.w) << 16u));\n}}\n"
        )
    } else {
        format!(
            "@group(0) @binding(1) var<storage, read> X: array<vec2<u32>>;\n\
             @group(0) @binding(2) var<storage, read_write> Y: array<vec4<u32>>;\n\
             {FN_F16_DECODE}{WGSL_MAIN_1D}\
             \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
             \x20 let w = X[pu(1u) + i];\n\
             \x20 let h = vec4<u32>(w.x & 0xffffu, w.x >> 16u, w.y & 0xffffu, w.y >> 16u);\n\
             \x20 let a = h & vec4<u32>(0x7fffu); let is_zero = a == vec4<u32>(0u);\n\
             \x20 let is_norm = (a >= vec4<u32>(0x0400u)) & (a < vec4<u32>(0x7c00u));\n\
             \x20 if (all(is_norm | is_zero)) {{\n\
             \x20   let sgn = (h & vec4<u32>(0x8000u)) << vec4<u32>(16u);\n\
             \x20   let norm = (a << vec4<u32>(13u)) + vec4<u32>(0x38000000u);\n\
             \x20   Y[i] = sgn | select(norm, vec4<u32>(0u), is_zero); return;\n\
             \x20 }}\n\
             \x20 Y[i] = vec4<u32>(f16tof32_bits(h.x), f16tof32_bits(h.y), f16tof32_bits(h.z), f16tof32_bits(h.w));\n}}\n"
        )
    }
}

/// 16-byte `vec4<u32>` fill: `Y[t] = vec4<u32>(p0, p1, p0, p1)`.
const FILL_VEC4_SRC: &str = "\
@group(0) @binding(1) var<storage, read_write> Y: array<vec4<u32>>;\n\
@compute @workgroup_size(256)\n\
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
        @builtin(local_invocation_index) lid: u32) {\n\
  let t = linear_id(wid, nwg, lid, 256u); if (t >= pu(0u)) { return; }\n\
  let p0 = pu(1u); let p1 = pu(2u); Y[t] = vec4<u32>(p0, p1, p0, p1);\n}\n";

/// 16-byte `vec4<u32>` gather (MODE 0 strided, MODE 1 `index_select`). Spec: MODE, RANK, IDX64.
fn gen_move_vec4(spec: &Spec) -> String {
    let (mode, rank) = (spec.get_u32("MODE", 0), spec.get_u32("RANK", 0));
    let idx_fn = if mode == 1 { index_at_fn(spec.get_bool("IDX64")) } else { "" };
    let body = if mode == 0 {
        format!("  var src = pu(1u);\n{}  Y[t] = X[src];\n", coords(rank, 4, &[12], &["src"], "t"))
    } else {
        "  let size = pu(1u); let inner = pu(2u); let l = pu(3u);\n\
         \x20 let j = t % inner; let q = t / inner; let i = q % l; let o = q / l;\n\
         \x20 let v = index_at(i, size);\n\
         \x20 if (v == BAD) { Y[t] = vec4<u32>(0u); } else { Y[t] = X[(o * size + v) * inner + j]; }\n"
            .into()
    };
    format!(
        "@group(0) @binding(1) var<storage, read> X: array<vec4<u32>>;\n\
         @group(0) @binding(2) var<storage, read> IDX: array<u32>;\n\
         @group(0) @binding(3) var<storage, read_write> Y: array<vec4<u32>>;\n\
         const BAD: u32 = 0xffffffffu;\n{idx_fn}{WGSL_MAIN_1D}\
         \x20 let t = linear_id(wid, nwg, lid, 256u); if (t >= pu(0u)) {{ return; }}\n{body}}}\n"
    )
}

/// 16-byte `vec4<u32>` strided scatter `Y[dst(e)] = X[src(e)]`. Spec: RANK.
fn gen_scatter_vec4(spec: &Spec) -> String {
    format!(
        "@group(0) @binding(1) var<storage, read> X: array<vec4<u32>>;\n\
         @group(0) @binding(2) var<storage, read_write> Y: array<vec4<u32>>;\n\
         {WGSL_MAIN_1D}\
         \x20 let e = linear_id(wid, nwg, lid, 256u); if (e >= pu(0u)) {{ return; }}\n\
         \x20 var src = pu(1u); var dst = pu(2u);\n{}  Y[dst] = X[src];\n}}\n",
        coords(spec.get_u32("RANK", 0), 4, &[12, 20], &["src", "dst"], "e"),
    )
}

/// Shared-memory 32×32 padded batched 2-D strided transpose: `[B, R, C]` -> dense `[B, C, R]`.
fn gen_strided_transpose(spec: &Spec) -> String {
    let ty = match spec.get_u32("EB", 4) {
        2 => "T",
        8 => "vec2<u32>",
        _ => "u32",
    };
    format!(
        "@group(0) @binding(1) var<storage, read> X: array<{ty}>;\n\
         @group(0) @binding(2) var<storage, read_write> Y: array<{ty}>;\n\
         var<workgroup> tile: array<{ty}, 1056>;\n\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let r = pu(0u); let c = pu(1u); let base_in = pu(2u) + wid.z * pu(3u); let row_st = pu(4u);\n\
         \x20 let base_out = wid.z * c * r; let c0 = wid.x * 32u; let r0 = wid.y * 32u;\n\
         \x20 for (var k = 0u; k < 4u; k += 1u) {{\n\
         \x20   let j = lid.y + k * 8u; let row = r0 + j; let col = c0 + lid.x;\n\
         \x20   if (row < r && col < c) {{ tile[j * 33u + lid.x] = X[base_in + row * row_st + col]; }}\n\
         \x20 }}\n\
         \x20 workgroupBarrier();\n\
         \x20 for (var k = 0u; k < 4u; k += 1u) {{\n\
         \x20   let j = lid.y + k * 8u; let col = c0 + j; let row = r0 + lid.x;\n\
         \x20   if (row < r && col < c) {{ Y[base_out + col * r + row] = tile[lid.x * 33u + j]; }}\n\
         \x20 }}\n}}\n"
    )
}

/// Packed-`u32` `vec4` `u8 -> f32` or `u8 -> f16` cast.
fn gen_cast_u8_vec4(spec: &Spec) -> String {
    let (out_ty, store) = if spec.get_bool("TO_F16") {
        ("vec2<u32>", "vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw))")
    } else {
        ("vec4<f32>", "v")
    };
    format!(
        "@group(0) @binding(1) var<storage, read> X: array<u32>;\n\
         @group(0) @binding(2) var<storage, read_write> Y: array<{out_ty}>;\n\
         {WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let w = X[pu(1u) + i];\n\
         \x20 let v = vec4<f32>(f32(w & 0xffu), f32((w >> 8u) & 0xffu), f32((w >> 16u) & 0xffu), f32(w >> 24u));\n\
         \x20 Y[i] = {store};\n}}\n"
    )
}

fn load_idx_vec4(idx64: bool) -> &'static str {
    if idx64 {
        "  let a = IDX[2u * t]; let b = IDX[2u * t + 1u];\n\
         \x20 let i0 = select(BAD, a.x, a.y == 0u && a.x < size);\n\
         \x20 let i1 = select(BAD, a.z, a.w == 0u && a.z < size);\n\
         \x20 let i2 = select(BAD, b.x, b.y == 0u && b.x < size);\n\
         \x20 let i3 = select(BAD, b.z, b.w == 0u && b.z < size);\n"
    } else {
        "  let iv = IDX[t];\n\
         \x20 let i0 = select(BAD, iv.x, iv.x < size); let i1 = select(BAD, iv.y, iv.y < size);\n\
         \x20 let i2 = select(BAD, iv.z, iv.z < size); let i3 = select(BAD, iv.w, iv.w < size);\n"
    }
}

/// 16-byte `vec4<u32>` `gather` (`F32`/`U32`) and `vec4<f32>` `scatter_add` (`F32`) for `inner % 4 == 0`.
fn gen_indexed4_vec4(spec: &Spec, scatter_add: bool) -> String {
    let load_idx = load_idx_vec4(spec.get_bool("IDX64"));
    let (binds, helper, body) = if scatter_add {
        (
            "@group(0) @binding(1) var<storage, read> SRC: array<vec4<f32>>;\n\
             @group(0) @binding(2) var<storage, read> IDX: array<vec4<u32>>;\n\
             @group(0) @binding(3) var<storage, read_write> Y: array<atomic<u32>>;\n",
            FN_ATOMIC_ADD,
            "  let s4 = SRC[t];\n\
             \x20 if (i0 != BAD) { add(base + i0 * inner, s4.x); }\n\
             \x20 if (i1 != BAD) { add(base + i1 * inner + 1u, s4.y); }\n\
             \x20 if (i2 != BAD) { add(base + i2 * inner + 2u, s4.z); }\n\
             \x20 if (i3 != BAD) { add(base + i3 * inner + 3u, s4.w); }\n",
        )
    } else {
        (
            "@group(0) @binding(1) var<storage, read> X: array<u32>;\n\
             @group(0) @binding(2) var<storage, read> IDX: array<vec4<u32>>;\n\
             @group(0) @binding(3) var<storage, read_write> Y: array<vec4<u32>>;\n",
            "",
            "  var v0 = 0u; if (i0 != BAD) { v0 = X[base + i0 * inner]; }\n\
             \x20 var v1 = 0u; if (i1 != BAD) { v1 = X[base + i1 * inner + 1u]; }\n\
             \x20 var v2 = 0u; if (i2 != BAD) { v2 = X[base + i2 * inner + 2u]; }\n\
             \x20 var v3 = 0u; if (i3 != BAD) { v3 = X[base + i3 * inner + 3u]; }\n\
             \x20 Y[t] = vec4<u32>(v0, v1, v2, v3);\n",
        )
    };
    format!(
        "{binds}const BAD: u32 = 0xffffffffu;\n{helper}{WGSL_MAIN_1D}\
         \x20 let t = linear_id(wid, nwg, lid, 256u); if (t >= pu(0u)) {{ return; }}\n\
         \x20 let size = pu(1u); let inner4 = pu(2u); let di = pu(3u);\n\
         \x20 let j4 = t % inner4; let o = (t / inner4) / di; let inner = inner4 * 4u;\n\
         \x20 let base = o * size * inner + j4 * 4u;\n{load_idx}{body}}}\n"
    )
}

/// Vectorized `index_add` for `F32` with `inner % 4 == 0`.
fn gen_index_add_vec4(spec: &Spec) -> String {
    format!(
        "@group(0) @binding(1) var<storage, read> SRC: array<vec4<f32>>;\n\
         @group(0) @binding(2) var<storage, read> IDX: array<u32>;\n\
         @group(0) @binding(3) var<storage, read_write> Y: array<atomic<u32>>;\n\
         const BAD: u32 = 0xffffffffu;\n{}{FN_ATOMIC_ADD}{WGSL_MAIN_1D}\
         \x20 let t = linear_id(wid, nwg, lid, 256u); if (t >= pu(0u)) {{ return; }}\n\
         \x20 let size = pu(1u); let inner4 = pu(2u); let l = pu(3u);\n\
         \x20 let j4 = t % inner4; let q = t / inner4; let i = q % l; let o = q / l;\n\
         \x20 let v = index_at(i, size); if (v == BAD) {{ return; }}\n\
         \x20 let s4 = SRC[t]; let dst = ((o * size + v) * inner4 + j4) * 4u;\n\
         \x20 add(dst, s4.x); add(dst + 1u, s4.y); add(dst + 2u, s4.z); add(dst + 3u, s4.w);\n}}\n",
        index_at_fn(spec.get_bool("IDX64")),
    )
}

static CAST_F16_VEC4: KernelDef =
    KernelDef { name: "cast_f16_vec4", storage: RW, source: Source::Generated(gen_cast_f16_vec4) };
static CAST_U8_VEC4: KernelDef =
    KernelDef { name: "cast_u8_vec4", storage: RW, source: Source::Generated(gen_cast_u8_vec4) };
static FILL_VEC4: KernelDef =
    KernelDef { name: "fill_vec4", storage: &[Access::ReadWrite], source: Source::Static(FILL_VEC4_SRC) };
static MOVE_VEC4: KernelDef =
    KernelDef { name: "move_vec4", storage: RRW, source: Source::Generated(gen_move_vec4) };
static SCATTER_VEC4: KernelDef =
    KernelDef { name: "scatter_vec4", storage: RW, source: Source::Generated(gen_scatter_vec4) };
static STRIDED_TRANSPOSE: KernelDef =
    KernelDef { name: "strided_transpose", storage: RW, source: Source::Generated(gen_strided_transpose) };
static GATHER_VEC4: KernelDef = KernelDef {
    name: "gather_vec4",
    storage: RRW,
    source: Source::Generated(|s| gen_indexed4_vec4(s, false)),
};
static INDEX_ADD_VEC4: KernelDef =
    KernelDef { name: "index_add_vec4", storage: RRW, source: Source::Generated(gen_index_add_vec4) };
static SCATTER_ADD_VEC4: KernelDef = KernelDef {
    name: "scatter_add_vec4",
    storage: RRW,
    source: Source::Generated(|s| gen_indexed4_vec4(s, true)),
};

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

/// Elements per 16-byte `vec4<u32>`.
const fn elems_per_vec4(elem: Elem) -> usize {
    16 / elem.bytes()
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
    let units = n / 4;
    let k = ctx.kernel(def, Spec::new().bool("TO_F16", to_f16))?;
    let p = Params::new().uz(units)?.uz(offset / 4)?;
    ctx.dispatch(&k, &[src, dst], &p, ctx.grid_1d(units as u64, 256)?)?;
    Ok(true)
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
    let units = words / 4;
    let k = ctx.kernel(&FILL_VEC4, Spec::new())?;
    let p = Params::new().uz(units)?.u(p0).u(p1);
    ctx.dispatch(&k, &[dst], &p, ctx.grid_1d(units as u64, 256)?)?;
    Ok(true)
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
    let k =
        ctx.kernel(&MOVE_VEC4, Spec::new().u32("MODE", 0).u32("RANK", cd.len() as u32).bool("IDX64", false))?;
    let p = push_dims(push_dims(Params::new().uz(units)?.uz(offs[0])?, 4, &cd, 1)?, 12, &cs[0], 0)?;
    ctx.dispatch(&k, &[src, ctx.dummy(), dst], &p, ctx.grid_1d(units as u64, 256)?)?;
    Ok(true)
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
    let k = ctx.kernel(&MOVE_VEC4, Spec::new().u32("MODE", 1).u32("RANK", 0).bool("IDX64", idx.i64))?;
    let p = Params::new().uz(units)?.uz(d)?.uz(inner / per)?.uz(idx.len)?;
    ctx.dispatch(&k, &[x, idx.buf, out], &p, ctx.grid_1d(units as u64, 256)?)?;
    Ok(true)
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
    let units = n / 4;
    let k = ctx.kernel(def, Spec::new().bool("IDX64", idx.i64))?;
    let p = Params::new().uz(units)?.uz(d)?.uz(inner / 4)?.uz(l)?;
    ctx.dispatch(&k, bufs, &p, ctx.grid_1d(units as u64, 256)?)?;
    Ok(true)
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
        return Ok(false);
    }
    dispatch_idx_vec4(ctx, &GATHER_VEC4, dims, idx, di, n, &[x, idx.buf, out])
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
    let def = if mode == 0 { &INDEX_ADD_VEC4 } else { &SCATTER_ADD_VEC4 };
    dispatch_idx_vec4(ctx, def, dims, idx, l, n, &[src, idx.buf, out])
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
    let k = ctx.kernel(&SCATTER_VEC4, Spec::new().u32("RANK", cd.len() as u32))?;
    let p = Params::new().uz(units)?.uz(offs[0])?.uz(offs[1])?;
    let p = push_dims(push_dims(push_dims(p, 4, &cd, 1)?, 12, &cs[0], 0)?, 20, &cs[1], 0)?;
    ctx.dispatch(&k, &[src, dst], &p, ctx.grid_1d(units as u64, 256)?)?;
    Ok(true)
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
    match elem {
        Elem::F32 | Elem::U32 | Elem::I64 => {}
        Elem::F16 if ctx.caps().shader_f16 => {}
        _ => return Ok(false),
    }
    let (b, c, r, b_stride, row_stride) = match dims.len() {
        2 if st[0] == 1 => (1, dims[0], dims[1], 0, st[1]),
        3 if st[1] == 1 => (dims[0], dims[1], dims[2], st[0], st[2]),
        _ => return Ok(false),
    };
    let max_wg = ctx.caps().max_workgroups_per_dim as usize;
    if c.div_ceil(32) > max_wg || r.div_ceil(32) > max_wg || b > max_wg {
        return Ok(false);
    }
    if n > u32::MAX as usize || view.extent()? > u32::MAX as usize {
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
