//! Data movement: permute / transpose (copy), concat, nearest upsampling, `space_to_depth_2x2`, and f32 ↔ f16 casts.

use super::{check_buf, prod, shape_numel, vec_prelude};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::elementwise::MAX_RANK;
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

const RW: &[Access] = &[Access::Read, Access::ReadWrite];

macro_rules! rw_kernel {
    ($id:ident, $name:literal, $src:expr) => {
        static $id: KernelDef = KernelDef { name: $name, storage: RW, source: Source::Static($src) };
    };
}

rw_kernel!(PERMUTE, "permute", include_str!("../shaders/permute.wgsl"));
rw_kernel!(TRANSPOSE, "transpose", include_str!("../shaders/transpose.wgsl"));
rw_kernel!(UPSAMPLE, "upsample", include_str!("../shaders/upsample.wgsl"));
rw_kernel!(CAST, "cast", include_str!("../shaders/cast.wgsl"));
rw_kernel!(
    UPSAMPLE_2X_VEC4,
    "upsample_2x_vec4",
    "@group(0) @binding(1) var<storage, read> X: array<vec2<T>>;\n@group(0) @binding(2) var<storage, read_write> Y: array<vec4<T>>;\n\
     @compute @workgroup_size(256) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {\n\
     \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) { return; }\n\
     \x20 let w2 = pu(1u); let v = X[i]; let v4 = vec4<T>(v.x, v.x, v.y, v.y); let out0 = (i / w2) * (2u * w2) + (i % w2); Y[out0] = v4; Y[out0 + w2] = v4;\n}\n"
);
rw_kernel!(
    SPD2X2_F32_VEC2,
    "spd2x2_f32_vec2",
    "@group(0) @binding(1) var<storage, read> X: array<vec4<u32>>;\n@group(0) @binding(2) var<storage, read_write> Y: array<vec2<u32>>;\n\
     @compute @workgroup_size(256) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {\n\
     \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) { return; }\n\
     \x20 let c = pu(1u); let oh = pu(2u); let ow2 = pu(3u);\n\
     \x20 let qx = i % ow2; let t1 = i / ow2; let oy = t1 % oh; let plane = t1 / oh;\n\
     \x20 let ch = plane % c; let b = plane / c;\n\
     \x20 let in_row = (plane * (2u * oh) + (2u * oy)) * ow2 + qx;\n\
     \x20 let top = X[in_row]; let bot = X[in_row + ow2];\n\
     \x20 let ohw2 = oh * ow2; let c_ohw2 = c * ohw2;\n\
     \x20 let dst = (b * 4u * c + ch) * ohw2 + oy * ow2 + qx;\n\
     \x20 Y[dst] = vec2<u32>(top.x, top.z);\n\
     \x20 Y[dst + c_ohw2] = vec2<u32>(top.y, top.w);\n\
     \x20 Y[dst + 2u * c_ohw2] = vec2<u32>(bot.x, bot.z);\n\
     \x20 Y[dst + 3u * c_ohw2] = vec2<u32>(bot.y, bot.w);\n}\n"
);
rw_kernel!(
    SPD2X2_F32,
    "spd2x2_f32",
    "@group(0) @binding(1) var<storage, read> X: array<vec2<u32>>;\n@group(0) @binding(2) var<storage, read_write> Y: array<u32>;\n\
     @compute @workgroup_size(256) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {\n\
     \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) { return; }\n\
     \x20 let c = pu(1u); let oh = pu(2u); let ow = pu(3u);\n\
     \x20 let ox = i % ow; let t1 = i / ow; let oy = t1 % oh; let plane = t1 / oh;\n\
     \x20 let ch = plane % c; let b = plane / c;\n\
     \x20 let in_row = (plane * (2u * oh) + (2u * oy)) * ow + ox;\n\
     \x20 let top = X[in_row]; let bot = X[in_row + ow];\n\
     \x20 let ohw = oh * ow; let c_ohw = c * ohw;\n\
     \x20 let dst = (b * 4u * c + ch) * ohw + oy * ow + ox;\n\
     \x20 Y[dst] = top.x;\n\
     \x20 Y[dst + c_ohw] = top.y;\n\
     \x20 Y[dst + 2u * c_ohw] = bot.x;\n\
     \x20 Y[dst + 3u * c_ohw] = bot.y;\n}\n"
);
rw_kernel!(
    SPD2X2_F16_EVEN,
    "spd2x2_f16_even",
    "@group(0) @binding(1) var<storage, read> X: array<vec2<u32>>;\n@group(0) @binding(2) var<storage, read_write> Y: array<u32>;\n\
     @compute @workgroup_size(256) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {\n\
     \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) { return; }\n\
     \x20 let c = pu(1u); let oh = pu(2u); let ow2 = pu(3u);\n\
     \x20 let qx = i % ow2; let t1 = i / ow2; let oy = t1 % oh; let plane = t1 / oh;\n\
     \x20 let ch = plane % c; let b = plane / c;\n\
     \x20 let in_row = (plane * (2u * oh) + (2u * oy)) * ow2 + qx;\n\
     \x20 let top = X[in_row]; let bot = X[in_row + ow2];\n\
     \x20 let ohw2 = oh * ow2; let c_ohw2 = c * ohw2;\n\
     \x20 let dst = (b * 4u * c + ch) * ohw2 + oy * ow2 + qx;\n\
     \x20 Y[dst] = (top.x & 0xFFFFu) | ((top.y & 0xFFFFu) << 16u);\n\
     \x20 Y[dst + c_ohw2] = (top.x >> 16u) | (top.y & 0xFFFF0000u);\n\
     \x20 Y[dst + 2u * c_ohw2] = (bot.x & 0xFFFFu) | ((bot.y & 0xFFFFu) << 16u);\n\
     \x20 Y[dst + 3u * c_ohw2] = (bot.x >> 16u) | (bot.y & 0xFFFF0000u);\n}\n"
);
rw_kernel!(
    SPD2X2_F16_ODD,
    "spd2x2_f16_odd",
    "@group(0) @binding(1) var<storage, read> X: array<u32>;\n@group(0) @binding(2) var<storage, read_write> Y: array<u32>;\n\
     fn load_f16(e: u32, c: u32, oh: u32, ow: u32) -> u32 {\n\
     \x20 let ox = e % ow; let t1 = e / ow; let oy = t1 % oh; let t2 = t1 / oh;\n\
     \x20 let oc = t2 % (4u * c); let b = t2 / (4u * c);\n\
     \x20 let phase = oc / c; let ch = oc % c;\n\
     \x20 let dy = phase >> 1u; let dx = phase & 1u;\n\
     \x20 let src_word = ((b * c + ch) * (2u * oh) + (2u * oy + dy)) * ow + ox;\n\
     \x20 return (X[src_word] >> (dx * 16u)) & 0xFFFFu;\n}\n\
     @compute @workgroup_size(256) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {\n\
     \x20 let wi = linear_id(wid, nwg, lid, 256u); if (wi >= pu(0u)) { return; }\n\
     \x20 let c = pu(1u); let oh = pu(2u); let ow = pu(3u);\n\
     \x20 let v0 = load_f16(2u * wi, c, oh, ow); let v1 = load_f16(2u * wi + 1u, c, oh, ow);\n\
     \x20 Y[wi] = v0 | (v1 << 16u);\n}\n"
);

static COPY_ROWS: KernelDef = KernelDef {
    name: "copy_rows",
    storage: RW,
    source: Source::Generated(|spec| {
        format!("{}{}", vec_prelude(spec.get_bool("VEC4")), include_str!("../shaders/copy_rows.wgsl"))
    }),
};

/// Coalesces a permutation: returns `(out dims, input stride per out dim)` with size-1 dims dropped and
/// neighbouring contiguous dims merged.
pub fn coalesce_permute(shape: &[usize], perm: &[usize]) -> Result<(Vec<usize>, Vec<usize>)> {
    let r = shape.len();
    let mut seen = vec![false; r];
    if perm.len() != r || perm.iter().any(|&p| p >= r || std::mem::replace(&mut seen[p], true)) {
        return Err(shape_err(format!("{perm:?} is not a permutation of {r} dims")));
    }
    let mut strides = vec![1usize; r];
    for i in (0..r.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    let (mut dims, mut st) = (Vec::new(), Vec::new());
    for &p in perm {
        let (d, s) = (shape[p], strides[p]);
        if d == 1 {
            continue;
        }
        if let (Some(ld), Some(ls)) = (dims.last_mut(), st.last_mut())
            && *ls == s * d
        {
            *ld *= d;
            *ls = s;
            continue;
        }
        dims.push(d);
        st.push(s);
    }
    Ok((dims, st))
}

/// `y = x.permute(perm)` materialised densely, for a dense `x` of `shape`.
pub fn permute(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    shape: &[usize],
    perm: &[usize],
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "permute")?;
    let n = shape_numel(shape)?;
    check_buf(x, n, dtype, "permute input")?;
    check_buf(y, n, dtype, "permute output")?;
    if n == 0 {
        return Ok(());
    }
    let (dims, st) = coalesce_permute(shape, perm)?;
    let f16 = dtype == DType::F16;
    if dims.len() <= 1 {
        ctx.copy(x, 0, y, 0, dtype.bytes(n));
        return Ok(());
    }
    let batched_2d = match dims.len() {
        2 => st[0] == 1 && st[1] == dims[0],
        3 => st[0] == dims[1] * dims[2] && st[1] == 1 && st[2] == dims[1],
        _ => false,
    };
    if batched_2d {
        let (b, c, r) = if dims.len() == 2 { (1, dims[0], dims[1]) } else { (dims[0], dims[1], dims[2]) };
        let k = ctx.kernel(&TRANSPOSE, Spec::new().f16(f16))?;
        let groups = [c.div_ceil(32) as u32, r.div_ceil(32) as u32, u32::try_from(b).unwrap_or(u32::MAX)];
        return ctx.dispatch(&k, &[x, y], &Params::new().uz(r)?.uz(c)?, groups);
    }
    if dims.len() > MAX_RANK {
        return Err(shape_err(format!("permute: rank {} after coalescing exceeds {MAX_RANK}", dims.len())));
    }
    let k = ctx.kernel(&PERMUTE, Spec::new().u32("RANK", dims.len() as u32).f16(f16))?;
    let p =
        super::strided::push_dims(super::strided::push_dims(Params::new().uz(n)?, 4, &dims, 1)?, 12, &st, 0)?;
    ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(n as u64, 256)?)
}

/// Copies `outer` rows of `row` elements from dense `x` into `y` at `y[o * dst_row + dst_off ..]` (concat).
#[allow(clippy::too_many_arguments)]
pub fn copy_rows(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    outer: usize,
    row: usize,
    dst_row: usize,
    dst_off: usize,
    dtype: DType,
) -> Result<()> {
    if dst_off.checked_add(row).is_none_or(|end| end > dst_row) {
        return Err(shape_err("copy_rows: row overruns the destination row"));
    }
    check_buf(x, prod(&[outer, row])?, dtype, "concat input")?;
    check_buf(y, prod(&[outer, dst_row])?, dtype, "concat output")?;
    if outer * row == 0 {
        return Ok(());
    }
    let (row, dst_row, dst_off) = match dtype {
        DType::F32 => (row, dst_row, dst_off),
        DType::F16 if row.is_multiple_of(2) && dst_row.is_multiple_of(2) && dst_off.is_multiple_of(2) => {
            (row / 2, dst_row / 2, dst_off / 2)
        }
        DType::F16 => return Err(GpuError::Unsupported("concat of f16 blocks with an odd length or offset")),
    };
    if outer == 1 {
        ctx.copy(x, 0, y, (dst_off * 4) as u64, (row * 4) as u64);
        return Ok(());
    }
    let vec = row % 4 == 0 && dst_row % 4 == 0 && dst_off % 4 == 0;
    let q = if vec { 4 } else { 1 };
    let k = ctx.kernel(&COPY_ROWS, Spec::new().bool("VEC4", vec))?;
    let units = outer * row / q;
    let p = Params::new().uz(units)?.uz(row / q)?.uz(dst_row / q)?.uz(dst_off / q)?;
    ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(units as u64, 256)?)
}

/// Nearest-neighbour upsampling of `planes` NCHW planes from `h × w` to `oh × ow`.
#[allow(clippy::too_many_arguments)]
pub fn upsample_nearest2d(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    planes: usize,
    h: usize,
    w: usize,
    oh: usize,
    ow: usize,
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "upsample_nearest2d")?;
    check_buf(x, prod(&[planes, h, w])?, dtype, "upsample input")?;
    check_buf(y, prod(&[planes, oh, ow])?, dtype, "upsample output")?;
    let n = planes * oh * ow;
    if n == 0 {
        return Ok(());
    }
    if h == 0 || w == 0 {
        return Err(shape_err("upsample: empty input plane"));
    }
    let f16 = dtype == DType::F16;
    if h.checked_mul(2) == Some(oh)
        && w.checked_mul(2) == Some(ow)
        && w.is_multiple_of(2)
        && n <= u32::MAX as usize
    {
        let (w2, units) = (w / 2, planes * h * (w / 2));
        let k = ctx.kernel(&UPSAMPLE_2X_VEC4, Spec::new().f16(f16))?;
        return ctx.dispatch(&k, &[x, y], &Params::new().uz(units)?.uz(w2)?, ctx.grid_1d(units as u64, 256)?);
    }
    if (oh as u64) * (h as u64) > u32::MAX as u64 || (ow as u64) * (w as u64) > u32::MAX as u64 {
        return Err(shape_err(format!("upsample {h}x{w} -> {oh}x{ow} is too large")));
    }
    let k = ctx.kernel(&UPSAMPLE, Spec::new().f16(f16))?;
    ctx.dispatch(
        &k,
        &[x, y],
        &Params::new().uz(n)?.uz(h)?.uz(w)?.uz(oh)?.uz(ow)?,
        ctx.grid_1d(n as u64, 256)?,
    )
}

/// Converts `n` elements between f32 and f16 (`to_f16` picks the direction). Needs no `shader-f16`.
pub fn cast(ctx: &GpuContext, x: &wgpu::Buffer, y: &wgpu::Buffer, n: usize, to_f16: bool) -> Result<()> {
    let (src, dst) = if to_f16 { (DType::F32, DType::F16) } else { (DType::F16, DType::F32) };
    check_buf(x, n, src, "cast input")?;
    check_buf(y, n, dst, "cast output")?;
    if n == 0 {
        return Ok(());
    }
    let k = ctx.kernel(&CAST, Spec::new().bool("TO_F16", to_f16))?;
    ctx.dispatch(&k, &[x, y], &Params::new().uz(n)?, ctx.grid_1d(n.div_ceil(2) as u64, 256)?)
}

/// Lossless `2×2` space-to-depth on dense NCHW `[b, c, h, w] -> [b, 4*c, h/2, w/2]` in block-major
/// `[4, c]` order (`(0,0), (0,1), (1,0), (1,1)`). Single-dispatch, zero-atomic, needs no `shader-f16`.
#[allow(clippy::too_many_arguments)]
pub fn space_to_depth_2x2(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    y: &wgpu::Buffer,
    b: usize,
    c: usize,
    h: usize,
    w: usize,
    dtype: DType,
) -> Result<()> {
    if !h.is_multiple_of(2) || !w.is_multiple_of(2) {
        return Err(shape_err(format!("space_to_depth_2x2: spatial dims ({h}, {w}) must be even")));
    }
    let n = prod(&[b, c, h, w])?;
    check_buf(x, n, dtype, "space_to_depth_2x2 input")?;
    check_buf(y, n, dtype, "space_to_depth_2x2 output")?;
    if n == 0 {
        return Ok(());
    }
    if u32::try_from(n).is_err() {
        return Err(shape_err(format!("space_to_depth_2x2: {n} elements exceeds u32 index range")));
    }
    let (oh, ow) = (h / 2, w / 2);
    let (def, units, p3) = match (dtype, ow.is_multiple_of(2)) {
        (DType::F32, true) => (&SPD2X2_F32_VEC2, b * c * oh * (ow / 2), ow / 2),
        (DType::F32, false) => (&SPD2X2_F32, b * c * oh * ow, ow),
        (DType::F16, true) => (&SPD2X2_F16_EVEN, b * c * oh * (ow / 2), ow / 2),
        (DType::F16, false) => (&SPD2X2_F16_ODD, n / 2, ow),
    };
    let k = ctx.kernel(def, Spec::new())?;
    let p = Params::new().uz(units)?.uz(c)?.uz(oh)?.uz(p3)?;
    ctx.dispatch(&k, &[x, y], &p, ctx.grid_1d(units as u64, 256)?)
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[
    &PERMUTE,
    &TRANSPOSE,
    &UPSAMPLE,
    &UPSAMPLE_2X_VEC4,
    &SPD2X2_F32_VEC2,
    &SPD2X2_F32,
    &SPD2X2_F16_EVEN,
    &SPD2X2_F16_ODD,
    &CAST,
    &COPY_ROWS,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_permutes() {
        assert_eq!(
            coalesce_permute(&[2, 3, 4, 5], &[0, 2, 3, 1]).unwrap(),
            (vec![2, 20, 3], vec![60, 1, 20])
        );
        assert_eq!(coalesce_permute(&[2, 3, 4], &[0, 1, 2]).unwrap(), (vec![24], vec![1]));
        assert!(coalesce_permute(&[2, 3], &[0, 0]).is_err());
    }
}
