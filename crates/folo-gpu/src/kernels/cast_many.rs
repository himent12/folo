//! Batched multi-tensor `F32 -> F16` cast kernel (`cast_many_f32_to_f16`).
//!
//! Converts up to `MAX_PAIRS` contiguous `(src_f32, dst_f16)` pairs in a single compute dispatch,
//! clamped to `ctx.caps().max_storage_buffers / 2` (so 8-buffer WebGPU adapters batch up to 4 pairs
//! per dispatch while desktop Vulkan adapters batch up to 16 pairs per dispatch). Partitions 4-aligned
//! and unaligned tensors so 4-aligned weights stay on the 16-byte `vec4<u32> -> vec2<u32>` fast path,
//! matching [`crate::kernels::strided::cast`] and `half::f16::from_f32` bit for bit.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};

use crate::context::binds::FxMap;
use crate::context::{GpuContext, buffer_id};
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::strided::{self, Elem};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

/// Maximum `(src_f32, dst_f16)` pairs fused into one `cast_many_f32_to_f16` dispatch (uniform budget).
pub const MAX_PAIRS: usize = 16;

const WG: u64 = 256;
const CAST_MANY_HELPERS: &str = include_str!("../shaders/cast_many.wgsl");

/// One `(src_f32, dst_f16, n)` entry for [`cast_many_f32_to_f16`].
#[derive(Clone, Copy, Debug)]
pub struct CastPair<'a> {
    /// Source `F32` storage buffer (dense from byte 0).
    pub src: &'a wgpu::Buffer,
    /// Destination `F16` storage buffer (dense from byte 0, must not alias any source or other destination).
    pub dst: &'a wgpu::Buffer,
    /// Number of elements.
    pub n: usize,
}

fn many_def(j: usize) -> &'static KernelDef {
    static DEFS: OnceLock<Mutex<HashMap<usize, &'static KernelDef>>> = OnceLock::new();
    let mut defs = DEFS.get_or_init(Default::default).lock().expect("cast_many defs lock");
    defs.entry(j).or_insert_with(|| {
        let storage: Vec<Access> = (0..j).flat_map(|_| [Access::Read, Access::ReadWrite]).collect();
        Box::leak(Box::new(KernelDef {
            name: "cast_many_f32_to_f16",
            storage: Box::leak(storage.into_boxed_slice()),
            source: Source::Generated(gen_cast_many),
        }))
    })
}

/// Looks up a multi-tensor cast kernel for the precompile registry (`kernels::find_def`).
pub(crate) fn many_def_for(name: &str, spec: &Spec) -> Option<&'static KernelDef> {
    if name != "cast_many_f32_to_f16" {
        return None;
    }
    let j = spec.get_u32("J", 0) as usize;
    (1..=MAX_PAIRS).contains(&j).then(|| many_def(j))
}

/// Generates WGSL for `J` `(src_f32, dst_f16)` pairs.
/// Uniform layout: `0..J` = starting workgroup index, `16..16+J` = vec4 units (`VEC4=true`) or element
/// counts (`VEC4=false`), `32` = total active workgroups.
fn gen_cast_many(spec: &Spec) -> String {
    let (j, vec4) = (spec.get_u32("J", 1) as usize, spec.get_bool("VEC4"));
    let (src_ty, dst_ty) = if vec4 { ("vec4<u32>", "vec2<u32>") } else { ("u32", "u32") };
    let mut s = String::with_capacity(CAST_MANY_HELPERS.len() + j * 220 + 400);
    s.push_str(CAST_MANY_HELPERS);
    for t in 0..j {
        let _ = writeln!(
            s,
            "@group(0) @binding({}) var<storage, read> X{t}: array<{src_ty}>;\n\
             @group(0) @binding({}) var<storage, read_write> Y{t}: array<{dst_ty}>;",
            2 * t + 1,
            2 * t + 2,
        );
    }
    let _ = write!(
        s,
        "@compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let w = wid.y * nwg.x + wid.x;\n\
         \x20 if (w >= pu(32u)) {{ return; }}\n\
         \x20 var j = 0u;\n"
    );
    for t in 1..j {
        let _ = writeln!(s, "  if (w >= pu({t}u)) {{ j = {t}u; }}");
    }
    s.push_str("  let i = (w - pu(j)) * 256u + lid;\n  switch j {\n");
    for t in 0..j {
        if vec4 {
            let _ = writeln!(
                s,
                "  case {t}u: {{ if (i < pu({}u)) {{ Y{t}[i] = cast_f32x4_to_f16x4(X{t}[i]); }} }}",
                16 + t
            );
        } else {
            let _ = writeln!(
                s,
                "  case {t}u: {{\n\
                 \x20   let n = pu({}u);\n\
                 \x20   let e0 = 2u * i;\n\
                 \x20   if (e0 < n) {{\n\
                 \x20     let lo = f16bits_u32(X{t}[e0]);\n\
                 \x20     var hi = 0u;\n\
                 \x20     if (e0 + 1u < n) {{ hi = f16bits_u32(X{t}[e0 + 1u]); }}\n\
                 \x20     Y{t}[i] = lo | (hi << 16u);\n\
                 \x20   }}\n\
                 \x20 }}",
                16 + t
            );
        }
    }
    s.push_str("  default: {}\n  }\n}\n");
    s
}

fn check_pair_bufs(it: &CastPair<'_>) -> Result<()> {
    let src_need = Elem::F32.buffer_bytes(it.n)?;
    if it.src.size() < src_need {
        return Err(shape_err(format!(
            "cast_many_f32_to_f16 input: buffer of {} bytes is smaller than {src_need} bytes",
            it.src.size()
        )));
    }
    let dst_need = Elem::F16.buffer_bytes(it.n)?;
    if it.dst.size() < dst_need {
        return Err(shape_err(format!(
            "cast_many_f32_to_f16 output: buffer of {} bytes is smaller than {dst_need} bytes",
            it.dst.size()
        )));
    }
    Ok(())
}

fn check_no_dst_alias(items: &[CastPair<'_>]) -> Result<()> {
    let mut dsts: FxMap<&wgpu::Buffer> = FxMap::with_capacity_and_hasher(items.len(), Default::default());
    let mut extra: Vec<&wgpu::Buffer> = Vec::new();
    for it in items.iter().filter(|it| it.n > 0) {
        match dsts.entry(buffer_id(it.dst)) {
            Entry::Vacant(v) => {
                v.insert(it.dst);
            }
            Entry::Occupied(o) => {
                if *o.get() == it.dst || extra.contains(&it.dst) {
                    return Err(shape_err(
                        "cast_many_f32_to_f16: destination buffer aliases another destination in the same batch",
                    ));
                }
                extra.push(it.dst);
            }
        }
    }
    for it in items.iter().filter(|it| it.n > 0) {
        if dsts.get(&buffer_id(it.src)).is_some_and(|&d| d == it.src)
            || (!extra.is_empty() && extra.contains(&it.src))
        {
            return Err(shape_err(
                "cast_many_f32_to_f16: destination buffer aliases a source buffer in the same batch",
            ));
        }
    }
    Ok(())
}

fn item_wgs(n: usize, vec4: bool) -> u64 {
    let units = if vec4 { n / 4 } else { n.div_ceil(2) };
    (units as u64).div_ceil(WG)
}

fn dispatch_chunk(ctx: &GpuContext, chunk: &[CastPair<'_>], vec4: bool) -> Result<()> {
    let mut starts = Vec::with_capacity(chunk.len());
    let mut counts = Vec::with_capacity(chunk.len());
    let mut total_wgs = 0u64;
    for it in chunk {
        starts.push(
            u32::try_from(total_wgs).map_err(|_| GpuError::Limit("cast_many: too many workgroups".into()))?,
        );
        let count = if vec4 { it.n / 4 } else { it.n };
        counts.push(u32::try_from(count).map_err(|_| GpuError::Limit("cast_many: tensor too large".into()))?);
        total_wgs = total_wgs
            .checked_add(item_wgs(it.n, vec4))
            .ok_or_else(|| GpuError::Limit("cast_many: workgroup count overflow".into()))?;
    }
    let total_wgs_u32 =
        u32::try_from(total_wgs).map_err(|_| GpuError::Limit("cast_many: too many workgroups".into()))?;
    let threads = total_wgs
        .checked_mul(WG)
        .ok_or_else(|| GpuError::Limit("cast_many: thread count overflow".into()))?;
    let grid = ctx.grid_1d(threads, WG as u32)?;

    let mut p = Params::new();
    for s in starts {
        p = p.u(s);
    }
    p = p.at(16);
    for c in counts {
        p = p.u(c);
    }
    p = p.at(32).u(total_wgs_u32);

    let k = ctx.kernel(many_def(chunk.len()), Spec::new().u32("J", chunk.len() as u32).bool("VEC4", vec4))?;
    let mut bufs = Vec::with_capacity(chunk.len() * 2);
    for it in chunk {
        bufs.push(it.src);
        bufs.push(it.dst);
    }
    ctx.dispatch(&k, &bufs, &p, grid)
}

/// Converts every `(src_f32, dst_f16, n)` pair in `items`, batching up to
/// `MAX_PAIRS.min(ctx.caps().max_storage_buffers / 2)` pairs per dispatch.
pub fn cast_many_f32_to_f16(ctx: &GpuContext, items: &[CastPair<'_>]) -> Result<()> {
    cast_many_f32_to_f16_capped(ctx, items, MAX_PAIRS)
}

/// Like [`cast_many_f32_to_f16`] with an explicit upper bound `max_pairs` on pairs per dispatch
/// (still clamped to `MAX_PAIRS.min(ctx.caps().max_storage_buffers / 2)`).
pub fn cast_many_f32_to_f16_capped(ctx: &GpuContext, items: &[CastPair<'_>], max_pairs: usize) -> Result<()> {
    for it in items {
        check_pair_bufs(it)?;
    }
    check_no_dst_alias(items)?;
    let j_max = max_pairs.min(MAX_PAIRS).min(ctx.caps().max_storage_buffers as usize / 2);
    if j_max < 2 {
        for it in items {
            if it.n > 0 {
                strided::cast(ctx, it.src, Elem::F32, 0, it.dst, Elem::F16, it.n)?;
            }
        }
        return Ok(());
    }
    let max_wg = ctx.caps().max_workgroups_per_dim as u64;
    let max_total_wgs = if max_wg > 65535 && max_wg < u32::MAX as u64 {
        (u32::MAX as u64 / max_wg) * max_wg
    } else {
        max_wg.saturating_mul(max_wg).min(u32::MAX as u64)
    };

    let (mut aligned, mut unaligned) = (Vec::new(), Vec::new());
    for &it in items {
        if it.n == 0 {
            continue;
        }
        if it.n.is_multiple_of(4) && it.n / 4 <= u32::MAX as usize && item_wgs(it.n, true) <= max_total_wgs {
            aligned.push(it);
        } else if !it.n.is_multiple_of(4)
            && it.n <= (u32::MAX as usize - 512)
            && item_wgs(it.n, false) <= max_total_wgs
        {
            unaligned.push(it);
        } else {
            strided::cast(ctx, it.src, Elem::F32, 0, it.dst, Elem::F16, it.n)?;
        }
    }

    for (vec4, group) in [(true, aligned), (false, unaligned)] {
        let mut start = 0;
        while start < group.len() {
            let mut end = start;
            let mut acc_wgs = 0u64;
            while end < group.len() && (end - start) < j_max {
                let wgs = item_wgs(group[end].n, vec4);
                if end > start && acc_wgs.saturating_add(wgs) > max_total_wgs {
                    break;
                }
                acc_wgs += wgs;
                end += 1;
            }
            dispatch_chunk(ctx, &group[start..end], vec4)?;
            start = end;
        }
    }
    Ok(())
}
