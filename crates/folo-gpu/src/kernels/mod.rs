//! The kernel layer: one Rust entry point per WGSL kernel, operating on raw `wgpu::Buffer`s plus explicit
//! sizes. Nothing here knows about [`crate::GpuTensor`]; the tensor wrapper and the folo-core `Backend`
//! implementation ([`crate::backend`]) validate shapes, allocate outputs and call into this layer.
//!
//! Buffer layout convention: every operand is a dense row-major array starting at byte 0 of its buffer
//! (NCHW for images, `[out, in/groups, kh, kw]` for conv weights). Buffers may be larger than the operand
//! (pool size classes); kernels never touch the slack.
//!
//! Each module declares its kernels as `KernelDef`s (the fixed ones collected in its `DEFS` and in `all_defs`)
//! and gets their WGSL one of two ways: `include_str!` of a file in `src/shaders/`, often prefixed by shared
//! snippets (`unary_fn.wgsl`, `bn_common.wgsl`, `bn_welford.wgsl`, `detect_common.wgsl`, the `E` / `V4` / `OUT`
//! aliases of `vec_prelude`), or a generator in Rust that writes the source from the spec with no `.wgsl` file
//! (the GEMM and implicit-GEMM convs, tensor cores, `ew.rs`, `strided/`, `pool_grad/`, Muon, the
//! multi-tensor optimizer kernels). At compile time `pipeline::render` puts the specialisation constants and the
//! shared prelude in front of either.
//!
//! Modules used by the folo-core backend:
//! - `ew.rs`: strided elementwise ops (unary and their gradients, binary, comparisons, `where`).
//! - `strided/`: strided gathers and scatters, fills, casts, tiled transpose and index ops for every dtype.
//! - `reduce/`: reductions, arg-reductions, softmax and top-k (also the tensor wrapper's reduce and softmax).
//! - `gemm/`: the tiled GEMM descriptors/config (`config.rs`), WGSL generator (`shader.rs`) and dispatch (`mod.rs`);
//!   `gemm_cat.rs`: GEMMs whose `B` is a concatenation read in place.
//! - `conv/`: conv2d forward, gradients, split-K, depthwise and per-site convs.
//! - `coop/`: tensor-core (cooperative-matrix) f16 GEMM and conv.
//! - `pool_grad/`: pooling with folo-core's semantics and the pooling and upsampling gradients.
//! - `layout.rs`: permute, concat, nearest upsampling and f32 / f16 casts (upsampling for the backend too).
//! - `norm/`: train-mode BatchNorm + activation; `layer_norm.rs`: fused F32/F16 LayerNorm & RMSNorm;
//!   `group_norm.rs`: fused F32/F16 GroupNorm; `optim.rs`: fused optimizer updates, clipping and
//!   unscaling; `muon.rs`: MuSGD's Muon step.
//! - `vision.rs`: letterboxing and detection-head candidates; `detect.rs`: the assigner and detection loss;
//!   `detect_sites.rs`: candidate-first detection.
//!
//! Modules only the tensor wrapper (and the benches) call: `elementwise.rs` (unary, broadcasting binary and bias +
//! activation; its [`elementwise::UnaryOp`] is also the fused activation of the GEMM and conv epilogues) and
//! `pooling.rs` (max pooling; its [`pooling::Window2d`] also describes conv windows). `bounds.rs` limits what a
//! kernel list may ask a generator for.

pub(crate) mod bounds;
pub mod conv;
pub mod coop;
pub mod detect;
pub mod detect_sites;
pub mod distill;
pub mod elementwise;
pub mod ew;
pub mod gemm;
pub mod gemm_cat;
pub mod group_norm;
pub mod layer_norm;
pub mod layout;
pub mod muon;
pub mod norm;
pub mod optim;
pub mod pool_grad;
pub mod pooling;
pub mod reduce;
pub mod rng;
pub mod softmax_bwd;
pub mod strided;
pub mod vision;

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::DType;
use crate::error::{GpuError, Result};
use crate::pipeline::{KernelDef, Spec};

/// The kernel named `name` as compiled with `spec`, for [`crate::precompile`], which records kernels by name and
/// compiles them again in a later process: every fixed definition (each module's `DEFS`), and the multi-tensor
/// optimizer and Muon kernels built per layout. `None` for a name this build does not have (a list from another
/// build). What a list may ask a found kernel for is [`bounds::precompilable`].
pub(crate) fn find_def(name: &str, spec: &Spec) -> Option<&'static KernelDef> {
    static TABLE: OnceLock<HashMap<&'static str, &'static KernelDef>> = OnceLock::new();
    let table = TABLE.get_or_init(|| all_defs().map(|d| (d.name, d)).collect());
    table
        .get(name)
        .copied()
        .or_else(|| optim::many_def_for(name, spec))
        .or_else(|| muon::many_def_for(name, spec))
}

/// Every fixed kernel definition.
pub(crate) fn all_defs() -> impl Iterator<Item = &'static KernelDef> {
    [
        conv::DEFS,
        coop::DEFS,
        detect::DEFS,
        detect_sites::DEFS,
        distill::DEFS,
        elementwise::DEFS,
        ew::DEFS,
        gemm::DEFS,
        group_norm::DEFS,
        layer_norm::DEFS,
        layout::DEFS,
        muon::DEFS,
        norm::DEFS,
        optim::DEFS,
        pool_grad::DEFS,
        pooling::DEFS,
        reduce::DEFS,
        rng::DEFS,
        softmax_bwd::DEFS,
        strided::DEFS,
        vision::DEFS,
    ]
    .into_iter()
    .flatten()
    .copied()
}

// Tests set this thread-locally to exercise the portable shared-memory fallback even on hardware with 32-wide
// subgroups, without racing concurrent test threads or leaking across panics.
#[cfg(test)]
thread_local! {
    pub(crate) static FORCE_NO_SUBGROUPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether `ctx` should dispatch 32-wide subgroup reduction variants (always `false` on wasm32/browser WebGPU,
/// and overridable via [`FORCE_NO_SUBGROUPS`] in tests).
pub(crate) fn use_subgroups(ctx: &crate::context::GpuContext) -> bool {
    // Keep browser WebGPU explicitly on the portable path until wgpu exposes both `SUBGROUP` and WGSL `subgroup_id`.
    #[cfg(target_arch = "wasm32")]
    {
        let _ = ctx;
        false
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        #[cfg(test)]
        if FORCE_NO_SUBGROUPS.with(std::cell::Cell::get) {
            return false;
        }
        let caps = ctx.caps();
        caps.subgroups && caps.subgroup_size == (32, 32)
    }
}

/// `E` / `V4` / `OUT` aliases: element type of a storage array and conversions to and from `vec4<f32>`.
pub(crate) fn vec_prelude(vec: bool) -> &'static str {
    if vec {
        "alias E = vec4<f32>;\nconst VEC: bool = true;\n\
         fn V4(x: E) -> vec4<f32> { return x; }\nfn OUT(v: vec4<f32>) -> E { return v; }\n"
    } else {
        "alias E = f32;\nconst VEC: bool = false;\n\
         fn V4(x: E) -> vec4<f32> { return vec4<f32>(x); }\nfn OUT(v: vec4<f32>) -> E { return v.x; }\n"
    }
}

/// Exact integer IEEE-754 RNE f32-bits -> binary16 bits (`half` crate NaN encoding), shared by `cast_any`,
/// `cast_f16_vec4`, and [`vec_prelude_f16`].
macro_rules! f16_encode_wgsl {
    () => {
        "
fn f16bits_u32(b: u32) -> u32 {
  let sgn = (b >> 16u) & 0x8000u;
  let a = b & 0x7fffffffu;
  if (a > 0x7f800000u) { return sgn | 0x7e00u | ((a >> 13u) & 0x3ffu); }
  if (a >= 0x477ff000u) { return sgn | 0x7c00u; }
  let e = i32(a >> 23u) - 127;
  if (e >= -14) {
    var out = (u32(e + 15) << 10u) | ((a >> 13u) & 0x3ffu);
    let rem = a & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u) == 1u)) { out += 1u; }
    return sgn | out;
  }
  if (e < -25) { return sgn; }
  let m = (a & 0x7fffffu) | 0x800000u;
  let s = u32(-e - 1);
  var out = m >> s;
  let rem = m & ((1u << s) - 1u);
  let half = 1u << (s - 1u);
  if (rem > half || (rem == half && (out & 1u) == 1u)) { out += 1u; }
  return sgn | out;
}
"
    };
}

/// Exact integer binary16 bits -> f32 bits (`half::f16::to_f32`), shared by `strided` and [`vec_prelude_f16`].
macro_rules! f16_decode_wgsl {
    () => {
        "
fn f16tof32_bits(h: u32) -> u32 {
  let sgn = (h & 0x8000u) << 16u;
  let a = h & 0x7fffu;
  if (a == 0u) { return sgn; }
  if (a >= 0x7c00u) {
    if (a == 0x7c00u) { return sgn | 0x7f800000u; }
    return sgn | 0x7fc00000u | ((a & 0x3ffu) << 13u);
  }
  if (a < 0x0400u) {
    let sh = countLeadingZeros(a) - 21u;
    return sgn | ((113u - sh) << 23u) | (((a << sh) & 0x3ffu) << 13u);
  }
  return sgn | ((a << 13u) + 0x38000000u);
}
"
    };
}

/// Exact integer IEEE-754 RNE f32-bits -> binary16 bits (`half` crate NaN encoding).
pub(crate) const FN_F16_ENCODE: &str = f16_encode_wgsl!();

/// Exact integer binary16 bits -> f32 bits (matches `half::f16::to_f32`).
pub(crate) const FN_F16_DECODE: &str = f16_decode_wgsl!();

/// [`vec_prelude`] for elements stored as f16 (`E` is `f16` for scalar or packed `vec2<u32>` for `VEC4`;
/// `V4` widens to f32, `OUT` encodes with exact IEEE-754 RNE bits so `|x| >= 65520.0` always stores `±Inf`
/// on every backend including DX12 without `unpack2x16float` or finite-math clamping).
pub(crate) fn vec_prelude_f16(vec: bool) -> &'static str {
    if vec {
        concat!(
            f16_encode_wgsl!(),
            f16_decode_wgsl!(),
            "alias E = vec2<u32>;\nconst VEC: bool = true;\n\
             fn V4(x: E) -> vec4<f32> {\n\
               return vec4<f32>(\n\
                 bitcast<f32>(f16tof32_bits(x.x & 0xffffu)),\n\
                 bitcast<f32>(f16tof32_bits(x.x >> 16u)),\n\
                 bitcast<f32>(f16tof32_bits(x.y & 0xffffu)),\n\
                 bitcast<f32>(f16tof32_bits(x.y >> 16u))\n\
               );\n\
             }\n\
             fn OUT(v: vec4<f32>) -> E {\n\
               let bx = bitcast<vec4<u32>>(v);\n\
               return vec2<u32>(\n\
                 f16bits_u32(bx.x) | (f16bits_u32(bx.y) << 16u),\n\
                 f16bits_u32(bx.z) | (f16bits_u32(bx.w) << 16u)\n\
               );\n\
             }\n"
        )
    } else {
        concat!(
            f16_encode_wgsl!(),
            f16_decode_wgsl!(),
            "alias E = f16;\nconst VEC: bool = false;\n\
             fn V4(x: E) -> vec4<f32> { return vec4<f32>(f32(x)); }\n\
             fn OUT(v: vec4<f32>) -> E { return f16(bitcast<f32>(f16tof32_bits(f16bits_u32(bitcast<u32>(v.x))))); }\n"
        )
    }
}

/// [`vec_prelude`] for `F32` or [`vec_prelude_f16`] for `F16`, selected from `spec`'s `VEC4` and `f16` switches.
pub(crate) fn vec_prelude_for(spec: &Spec) -> &'static str {
    let vec = spec.get_bool("VEC4");
    if spec.is_f16() { vec_prelude_f16(vec) } else { vec_prelude(vec) }
}

/// WGSL `@compute @workgroup_size(256)` entry forwarding to `fn_name(wid, nwg, lid, sgid, lane)` (or `0u, 0u`
/// when `!sg`, emitting no `subgroup` tokens).
pub(crate) fn wg256_entry(fn_name: &str, sg: bool) -> String {
    if sg {
        format!(
            "\n@compute @workgroup_size(256)\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
             \x20       @builtin(local_invocation_index) lid: u32,\n\
             \x20       @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32) {{\n\
             \x20   {fn_name}(wid, nwg, lid, sgid, lane);\n}}\n"
        )
    } else {
        format!(
            "\n@compute @workgroup_size(256)\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
             \x20       @builtin(local_invocation_index) lid: u32) {{\n\
             \x20   {fn_name}(wid, nwg, lid, 0u, 0u);\n}}\n"
        )
    }
}

/// WGSL 256-thread workgroup sum-reduction helper `fn {fn_name}(lid, sgid, lane, s) -> f32` using existing
/// `var<workgroup> {sh}` (length 8 when `sg`, 256 otherwise). Set `post_barrier` when the caller reuses `{sh}`.
pub(crate) fn wg256_reduce_sum_fn(fn_name: &str, sh: &str, sg: bool, post_barrier: bool) -> String {
    let tail = if post_barrier { "    workgroupBarrier();\n" } else { "" };
    if sg {
        format!(
            "fn {fn_name}(lid: u32, sgid: u32, lane: u32, s: f32) -> f32 {{\n\
             \x20   let rs = subgroupAdd(s);\n\
             \x20   let sg = min(sgid, 7u);\n\
             \x20   if (lane == 0u) {{ {sh}[sg] = rs; }}\n\
             \x20   workgroupBarrier();\n\
             \x20   var v = {sh}[lane & 7u];\n\
             \x20   v += subgroupShuffleXor(v, 4u);\n\
             \x20   v += subgroupShuffleXor(v, 2u);\n\
             \x20   v += subgroupShuffleXor(v, 1u);\n\
             {tail}\
             \x20   return v;\n}}\n"
        )
    } else {
        format!(
            "fn {fn_name}(lid: u32, sgid: u32, lane: u32, s: f32) -> f32 {{\n\
             \x20   {sh}[lid] = s;\n\
             \x20   workgroupBarrier();\n\
             \x20   for (var step = 128u; step > 0u; step >>= 1u) {{\n\
             \x20       if (lid < step) {{ {sh}[lid] += {sh}[lid + step]; }}\n\
             \x20       workgroupBarrier();\n\
             \x20   }}\n\
             \x20   let res = {sh}[0];\n\
             {tail}\
             \x20   return res;\n}}\n"
        )
    }
}

/// Standard 1-D `@compute @workgroup_size(256)` entry signature (`wid`, `nwg`, `lid`).
pub(crate) const WGSL_MAIN_1D: &str = "\
@compute @workgroup_size(256)\n\
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
        @builtin(local_invocation_index) lid: u32) {\n";

/// WGSL scalar and `vec4` NaN predicates (`isnan1`, `isnan4`).
pub(crate) const WGSL_ISNAN1: &str =
    "fn isnan1(v: f32) -> bool { return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u; }\n";
pub(crate) const WGSL_ISNAN4: &str = "fn isnan4(v: vec4<f32>) -> vec4<bool> { return (bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu)) > vec4<u32>(0x7f800000u); }\n";

/// WGSL `lane_sum(v: vec4<f32>) -> f32` for `VEC`-specialized kernels.
pub(crate) const WGSL_LANE_SUM: &str =
    "fn lane_sum(v: vec4<f32>) -> f32 { if (VEC) { return (v.x + v.y) + (v.z + v.w); } return v.x; }\n";

/// WGSL exact pairwise Chan/Welford merge `chan_merge(na, ma, qa, nb, mb, qb) -> vec3<f32>`.
pub(crate) const WGSL_CHAN_MERGE: &str = "\
fn chan_merge(na: f32, ma: f32, qa: f32, nb: f32, mb: f32, qb: f32) -> vec3<f32> {\n\
  if (na == 0.0) { return vec3<f32>(nb, mb, qb); }\n\
  if (nb <= 0.0) { return vec3<f32>(na, ma, qa); }\n\
  let n = na + nb; let d = mb - ma; let delta = d * (nb / n);\n\
  return vec3<f32>(n, ma + delta, qa + qb + d * (delta * na));\n\
}\n";

/// WGSL workgroup Chan/Welford reduction (`wg` = 256 or 512) from `in_expr: vec3<f32>` into `acc: vec3<f32>`
/// on `lid == 0u`, then executes `on_zero`. Expects `wn`/`wm`/`wq` of size `wg/32` (`sg`) or `wg` (`!sg`).
pub(crate) fn wg_chan_reduce(wg: u32, sg: bool, in_expr: &str, on_zero: &str) -> String {
    if sg {
        let n_sg = wg / 32;
        let last = n_sg - 1;
        format!(
            "  var st = {in_expr};\n\
             \x20 for (var off = 16u; off > 0u; off >>= 1u) {{\n\
             \x20   let nb = subgroupShuffleDown(st.x, off); let mb = subgroupShuffleDown(st.y, off); let qb = subgroupShuffleDown(st.z, off);\n\
             \x20   if (lane < off) {{ st = chan_merge(st.x, st.y, st.z, nb, mb, qb); }}\n\
             \x20 }}\n\
             \x20 let sg = min(sgid, {last}u);\n\
             \x20 if (lane == 0u) {{ wn[sg] = st.x; wm[sg] = st.y; wq[sg] = st.z; }}\n\
             \x20 workgroupBarrier();\n\
             \x20 if (lid == 0u) {{\n\
             \x20   var acc = vec3<f32>(wn[0], wm[0], wq[0]);\n\
             \x20   for (var i = 1u; i < {n_sg}u; i += 1u) {{ acc = chan_merge(acc.x, acc.y, acc.z, wn[i], wm[i], wq[i]); }}\n\
             \x20   {on_zero}\n  }}\n"
        )
    } else {
        format!(
            "  let st_in = {in_expr};\n\
             \x20 wn[lid] = st_in.x; wm[lid] = st_in.y; wq[lid] = st_in.z;\n\
             \x20 workgroupBarrier();\n\
             \x20 for (var step = {}u; step > 0u; step >>= 1u) {{\n\
             \x20   if (lid < step) {{\n\
             \x20     let m = chan_merge(wn[lid], wm[lid], wq[lid], wn[lid + step], wm[lid + step], wq[lid + step]);\n\
             \x20     wn[lid] = m.x; wm[lid] = m.y; wq[lid] = m.z;\n\
             \x20   }}\n    workgroupBarrier();\n  }}\n\
             \x20 if (lid == 0u) {{ let acc = vec3<f32>(wn[0], wm[0], wq[0]); {on_zero} }}\n",
            wg / 2
        )
    }
}

/// WGSL for the unary function table shared by unary, bias+activation, GEMM and conv epilogues.
pub(crate) const UNARY_FN: &str = include_str!("../shaders/unary_fn.wgsl");

/// Checked product of `dims`; fails with [`GpuError::Limit`] instead of wrapping.
pub(crate) fn prod(dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or_else(|| overflow(dims))
}

/// Validates a tensor shape: the product of its dims (zeros counted as 1) must fit in `usize`, so every
/// sub-product of the shape is safe to compute unchecked afterwards. Returns the element count.
pub(crate) fn shape_numel(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d.max(1))).ok_or_else(|| overflow(shape))?;
    Ok(shape.iter().product())
}

fn overflow(dims: &[usize]) -> GpuError {
    GpuError::Limit(format!("size {dims:?} overflows"))
}

/// Fails unless `buf` holds at least `elems` elements of `dtype`.
pub(crate) fn check_buf(buf: &wgpu::Buffer, elems: usize, dtype: DType, what: &str) -> Result<()> {
    let need = elems.checked_mul(dtype.size()).ok_or_else(|| overflow(&[elems, dtype.size()]))? as u64;
    if buf.size() < need {
        return Err(GpuError::Shape(format!(
            "{what}: buffer of {} bytes is smaller than {need} bytes",
            buf.size()
        )));
    }
    Ok(())
}
