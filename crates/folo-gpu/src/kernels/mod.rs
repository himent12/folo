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
//! - `strided/`: strided gathers and scatters, fills, casts, tiled transpose and index ops for every dtype;
//!   `cast_many.rs`: batched multi-tensor `F32 -> F16` parameter-shadow cast (`cast_many_f32_to_f16`).
//! - `reduce/`: reductions, arg-reductions, softmax and top-k (also the tensor wrapper's reduce and softmax).
//! - `gemm/`: the tiled GEMM descriptors/config (`config.rs`), WGSL generator (`shader.rs`), thin-`M`
//!   warp-per-column kernel (`thin.rs`), plain-GEMM Split-K (`split.rs`), and dispatch (`mod.rs`);
//!   `gemm_cat.rs`: GEMMs whose `B` is a concatenation read in place.
//! - `conv/`: conv2d forward, gradients, split-K, depthwise and per-site convs.
//! - `coop/`: tensor-core (cooperative-matrix) f16 GEMM and conv.
//! - `pool_grad/`: pooling with folo-core's semantics and the pooling and upsampling gradients.
//! - `layout.rs`: permute, concat, nearest upsampling and f32 / f16 casts (upsampling for the backend too).
//! - `norm/`: train-mode BatchNorm + activation; `layer_norm/`: fused F32/F16 LayerNorm (+ AdaLN) & RMSNorm;
//!   `group_norm/`: fused F32/F16 GroupNorm (+ optional FiLM + GELU/SiLU); `swiglu.rs`: fused F32/F16 SwiGLU;
//!   `rope/`: fused F32/F16 2-D spatial RoPE (`rope2d`) and fused QKV+QK-RMSNorm+RoPE2d (`qkv.rs`);
//!   `flash_attn/`: fused online-softmax FlashAttention forward + backward (Tensor-Core `coop_f16` + portable);
//!   `vit/`: fused differentiable ViT QKV head split/pack and divisible window partition/unpartition;
//!   `bias_act.rs`: fused differentiable `bias + GELU/SiLU + output cast` forward & split-K backward;
//!   `rng.rs`: deterministic Philox-4x32-10 PRNG;
//!   `optim/`: fused uniform & heterogeneous-LLRD multi-tensor optimizer updates (`step.rs`), high-packing EMA (`ema_update_many`), single-pass fused unscale+norm and scaled-norm clipping (`norm.rs`), and shared dispatch/bounds helpers (`mod.rs`); `muon.rs`: MuSGD's Muon step.
//! - `vision.rs`: letterboxing, detection-head candidates, WebGPU-portable single-dispatch inference
//!   kernels (`vision/adagn.rs`: fused `GroupNorm + AdaGN/FiLM + GELU/SiLU`; `vision/rope_norm.rs`: fused
//!   `QK-RMSNorm + 2-D spatial RoPE`; `vision/fdr_mhc.rs`: FOLO v2 FDR/mHC fusions; `vision/fdr_train.rs`:
//!   differentiable `fdr_summary_bwd` and `fdr_film_silu` training kernels; `vision/fdr_edge.rs`:
//!   differentiable 4-edge bilinear sampling; `vision/fdr_refine.rs` and `vision/fdr_dwfilm.rs`: fused
//!   summary + edge sampling and depthwise + FiLM kernels of one FDR refinement step; `vision/bilinear_pts/`: fused differentiable 2-D bilinear
//!   point sampling for `SparseQueryRefiner`; `vision/sparse_geo_bias/`: fused differentiable pairwise
//!   geometric relation bias for `SparseQueryRefiner`), and `vision/ws_repconv.rs`:
//!   fused `WsQARepConv3x3` weight-space folding forward & backward; `peak_suppress.rs`: fused `3×3`
//!   peak-preserving lateral suppression forward and atomic-free backward; `detect.rs`: the assigner and
//!   detection loss; `detect_aux.rs`: fused IoU-quality and GO-LSD losses on device `Assignment`;
//!   `detect_sites.rs`: candidate-first detection; `distill.rs`: fused class + DFL KL
//!   distillation; `distill_feat.rs`: fused CWD neck feature KL and masked VFM cosine distillation.
//!
//! Modules only the tensor wrapper (and the benches) call: `elementwise.rs` (unary, broadcasting binary and bias +
//! activation; its [`elementwise::UnaryOp`] is also the fused activation of the GEMM and conv epilogues) and
//! `pooling.rs` (max pooling; its [`pooling::Window2d`] also describes conv windows). `bounds.rs` limits what a
//! kernel list may ask a generator for.

pub mod bias_act;
pub(crate) mod bounds;
pub mod cast_many;
pub mod conv;
pub mod coop;
pub mod detect;
pub mod detect_aux;
pub mod detect_sites;
pub mod distill;
pub mod distill_feat;
pub mod elementwise;
pub mod ew;
pub mod flash_attn;
pub mod gemm;
pub mod gemm_cat;
pub mod group_norm;
pub mod layer_norm;
pub mod layout;
pub mod muon;
pub mod norm;
pub mod optim;
pub mod peak_suppress;
pub mod pool_grad;
pub mod pooling;
pub mod reduce;
pub mod rng;
pub mod rope;
pub mod softmax_bwd;
pub(crate) mod split_sum;
pub mod strided;
pub mod swiglu;
pub mod vision;
pub mod vit;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};

use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::pipeline::{Access, KernelDef, Params, Spec};

type LayoutCache<K> = OnceLock<Mutex<HashMap<K, &'static KernelDef>>>;
type Generator = fn(&Spec) -> String;

/// A cached layout must outlive the pipelines that use it. Each caller keeps its
/// own bounded key space and builds storage descriptors only on the first use.
fn cached_layout<K: Eq + std::hash::Hash>(
    cache: &LayoutCache<K>,
    key: K,
    lock_error: &'static str,
    make: impl FnOnce() -> (&'static str, Vec<Access>, Generator),
) -> &'static KernelDef {
    let mut defs = cache.get_or_init(Default::default).lock().expect(lock_error);
    defs.entry(key).or_insert_with(|| {
        let (name, storage, generate) = make();
        let bindings = Box::leak(storage.into_boxed_slice());
        Box::leak(Box::new(KernelDef::generated(name, bindings, generate)))
    })
}

/// The kernel named `name` as compiled with `spec`, for [`crate::precompile`], which records kernels by name and
/// compiles them again in a later process: each module's fixed definition slices, and the multi-tensor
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
        .or_else(|| cast_many::many_def_for(name, spec))
}

/// A complete set of related definitions, kept in dispatch order.
type KernelGroup = &'static [&'static KernelDef];

/// Declares `static` [`KernelDef`] items (generated or `fixed`) and optionally a `DEFS` slice of references.
macro_rules! kernel_defs {
    (@one $(#[$m:meta])* $vis:vis $ident:ident : fixed $name:literal, [$($acc:expr),* $(,)?], $wgsl:expr) => {
        $(#[$m])*
        $vis static $ident: crate::pipeline::KernelDef =
            crate::pipeline::KernelDef::fixed($name, &[$($acc),*], $wgsl);
    };
    (@one $(#[$m:meta])* $vis:vis $ident:ident : $name:literal, [$($acc:expr),* $(,)?], $gen:expr) => {
        $(#[$m])*
        $vis static $ident: crate::pipeline::KernelDef =
            crate::pipeline::KernelDef::generated($name, &[$($acc),*], $gen);
    };
    ($($(#[$m:meta])* $vis:vis $ident:ident : $($kind:ident)? $name:literal, [$($acc:expr),* $(,)?], $src:expr);* $(;)?) => {
        $(crate::kernels::kernel_defs!(@one $(#[$m])* $vis $ident : $($kind)? $name, [$($acc),*], $src);)*
    };
    ($($(#[$m:meta])* $vis:vis $ident:ident = $name:literal, &[$($acc:expr),* $(,)?], $src:expr);* $(;)?) => {
        $(crate::kernels::kernel_defs!(@one $(#[$m])* $vis $ident : $name, [$($acc),*], $src);)*
    };
    ($dvis:vis $defs:ident = { $($(#[$m:meta])* $vis:vis $ident:ident : $($kind:ident)? $name:literal, [$($acc:expr),* $(,)?], $src:expr);* $(;)? } $(+ [$($extra:expr),* $(,)?])?) => {
        $(crate::kernels::kernel_defs!(@one $(#[$m])* $vis $ident : $($kind)? $name, [$($acc),*], $src);)*
        /// This module's kernels, for the precompile registry (`kernels::find_def`).
        $dvis static $defs: &[&crate::pipeline::KernelDef] = &[$(&$ident),* $(, $($extra),*)?];
    };
}
pub(crate) use kernel_defs;

/// Every fixed kernel definition. Modules with several shader files register their
/// groups as a unit so that adding a shader never requires updating a list of indices.
pub(crate) fn all_defs() -> impl Iterator<Item = &'static KernelDef> {
    static MODULES: &[&[KernelGroup]] = &[
        &[bias_act::DEFS],
        &[conv::DEFS],
        &[coop::DEFS],
        &[detect::DEFS],
        &[detect_aux::DEFS],
        &[detect_sites::DEFS],
        &[distill::DEFS],
        &[distill_feat::DEFS],
        &[elementwise::DEFS],
        &[ew::DEFS],
        flash_attn::DEFS,
        &[gemm::DEFS],
        group_norm::DEFS,
        layer_norm::DEFS,
        &[layout::DEFS],
        &[muon::DEFS],
        &[norm::DEFS],
        &[optim::DEFS],
        &[peak_suppress::DEFS],
        &[pool_grad::DEFS],
        &[pooling::DEFS],
        &[reduce::DEFS],
        &[rng::DEFS],
        rope::DEFS,
        &[softmax_bwd::DEFS],
        &[split_sum::DEFS],
        strided::DEFS,
        &[swiglu::DEFS],
        &[vision::DEFS],
        &[vit::DEFS, vit::BIAS_DEFS],
    ];
    MODULES.iter().flat_map(|&groups| groups).flat_map(|&defs| defs).copied()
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

/// [`vec_prelude`] for elements stored as f16 (`E` is `f16` or `vec4<f16>`; `V4` widens to f32 via native
/// hardware conversion, and `OUT` uses bitcast integer comparisons (fast-math safe on Metal/DX12/Vulkan) to
/// clamp in-range `[65504, 65520)` to `±65504`, map `|v| >= 65520` (`>= 0x477ff000u`) explicitly to `±Inf`,
/// and preserve `NaN` (`> 0x7f800000u`) before the native `f16` store.
pub(crate) fn vec_prelude_f16(vec: bool) -> &'static str {
    if vec {
        "alias E = vec4<f16>;\nconst VEC: bool = true;\n\
         fn V4(x: E) -> vec4<f32> { return vec4<f32>(x); }\n\
         fn OUT(v: vec4<f32>) -> E {\n\
           let b = bitcast<vec4<u32>>(v);\n\
           let a = b & vec4<u32>(0x7fffffffu);\n\
           let inf = bitcast<vec4<f32>>((b & vec4<u32>(0x80000000u)) | vec4<u32>(0x7f800000u));\n\
           let fin = clamp(v, vec4<f32>(-65504.0), vec4<f32>(65504.0));\n\
           return vec4<f16>(select(select(fin, inf, a >= vec4<u32>(0x477ff000u)), v, a > vec4<u32>(0x7f800000u)));\n\
         }\n"
    } else {
        "alias E = f16;\nconst VEC: bool = false;\n\
         fn V4(x: E) -> vec4<f32> { return vec4<f32>(f32(x)); }\n\
         fn OUT(v: vec4<f32>) -> E {\n\
           let x = v.x;\n\
           let b = bitcast<u32>(x);\n\
           let a = b & 0x7fffffffu;\n\
           let inf = bitcast<f32>((b & 0x80000000u) | 0x7f800000u);\n\
           let fin = clamp(x, -65504.0, 65504.0);\n\
           return f16(select(select(fin, inf, a >= 0x477ff000u), x, a > 0x7f800000u));\n\
         }\n"
    }
}

/// [`vec_prelude`] for `F32` or [`vec_prelude_f16`] for `F16`, selected from `spec`'s `VEC4` and `f16` switches.
pub(crate) fn vec_prelude_for(spec: &Spec) -> &'static str {
    let vec = spec.get_bool("VEC4");
    if spec.is_f16() { vec_prelude_f16(vec) } else { vec_prelude(vec) }
}

/// WGSL `@compute @workgroup_size(wg)` entry forwarding to `fn_name(wid, nwg, lid, sgid, lane)` (or `0u, 0u`
/// when `!sg`, emitting no `subgroup` tokens).
pub(crate) fn wg_entry(wg: u32, fn_name: &str, sg: bool) -> String {
    if sg {
        format!(
            "\n@compute @workgroup_size({wg})\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
             \x20       @builtin(local_invocation_index) lid: u32,\n\
             \x20       @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32) {{\n\
             \x20   {fn_name}(wid, nwg, lid, sgid, lane);\n}}\n"
        )
    } else {
        format!(
            "\n@compute @workgroup_size({wg})\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
             \x20       @builtin(local_invocation_index) lid: u32) {{\n\
             \x20   {fn_name}(wid, nwg, lid, 0u, 0u);\n}}\n"
        )
    }
}

/// WGSL `@compute @workgroup_size(256)` entry forwarding to `fn_name(wid, nwg, lid, sgid, lane)` (or `0u, 0u`
/// when `!sg`, emitting no `subgroup` tokens).
pub(crate) fn wg256_entry(fn_name: &str, sg: bool) -> String {
    wg_entry(256, fn_name, sg)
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

/// Standard 1-D `@compute @workgroup_size(64)` entry signature (`wid`, `nwg`, `lid`).
pub(crate) const WGSL_MAIN_64: &str = "\
@compute @workgroup_size(64)\n\
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
        @builtin(local_invocation_index) lid: u32) {\n";

/// Balanced 8-element sum tree expression `((sh[0] + sh[1]) + ...) + (...)`.
pub(crate) fn wgsl_sum8(sh: &str) -> String {
    format!("(({sh}[0] + {sh}[1]) + ({sh}[2] + {sh}[3])) + (({sh}[4] + {sh}[5]) + ({sh}[6] + {sh}[7]))")
}

/// Balanced 8-row column sum tree expression over stride-32 workgroup memory (`lid.x + 32u * 0..7`).
pub(crate) fn wgsl_sum8_col(sh: &str) -> String {
    format!(
        "(({sh}[lid.x] + {sh}[32u + lid.x]) + ({sh}[64u + lid.x] + {sh}[96u + lid.x])) \
         + (({sh}[128u + lid.x] + {sh}[160u + lid.x]) + ({sh}[192u + lid.x] + {sh}[224u + lid.x]))"
    )
}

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

/// Emits `@group(0) @binding(1..)` storage buffer declarations for read-only and read-write bindings.
pub(crate) fn emit_binds(reads: &[(&str, &str)], rws: &[(&str, &str)]) -> String {
    let mut s = String::new();
    let mut b = 1u32;
    for &(name, ty) in reads {
        let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read> {name}: array<{ty}>;");
        b += 1;
    }
    for &(name, ty) in rws {
        let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read_write> {name}: array<{ty}>;");
        b += 1;
    }
    s
}

/// Emits scalar or `vec4` `f32`/`f16` type alias, load-to-`f32`/`vec4<f32>` helper, and optional IEEE-754 RNE
/// bitcast-safe store helper.
pub(crate) fn typed_io(alias: &str, load: &str, store: Option<&str>, f16: bool, vec4: bool) -> String {
    let (elem, f32_ty) = match (f16, vec4) {
        (false, false) => ("f32", "f32"),
        (true, false) => ("f16", "f32"),
        (false, true) => ("vec4<f32>", "vec4<f32>"),
        (true, true) => ("vec4<f16>", "vec4<f32>"),
    };
    let mut s = if f16 {
        format!("alias {alias} = {elem};\nfn {load}(x: {alias}) -> {f32_ty} {{ return {f32_ty}(x); }}\n")
    } else {
        format!("alias {alias} = {elem};\nfn {load}(x: {alias}) -> {f32_ty} {{ return x; }}\n")
    };
    if let Some(st) = store {
        if !f16 {
            let _ = writeln!(s, "fn {st}(x: {f32_ty}) -> {alias} {{ return x; }}");
        } else if vec4 {
            let _ = write!(
                s,
                "fn {st}(v: vec4<f32>) -> {alias} {{\n\
                 \x20 let b = bitcast<vec4<u32>>(v); let a = b & vec4<u32>(0x7fffffffu);\n\
                 \x20 let inf = bitcast<vec4<f32>>((b & vec4<u32>(0x80000000u)) | vec4<u32>(0x7f800000u));\n\
                 \x20 let fin = clamp(v, vec4<f32>(-65504.0), vec4<f32>(65504.0));\n\
                 \x20 return vec4<f16>(select(select(fin, inf, a >= vec4<u32>(0x477ff000u)), v, a > vec4<u32>(0x7f800000u)));\n\
                 }}\n"
            );
        } else {
            let _ = write!(
                s,
                "fn {st}(x: f32) -> {alias} {{\n\
                 \x20 let b = bitcast<u32>(x); let a = b & 0x7fffffffu;\n\
                 \x20 let inf = bitcast<f32>((b & 0x80000000u) | 0x7f800000u);\n\
                 \x20 let fin = clamp(x, -65504.0, 65504.0);\n\
                 \x20 return f16(select(select(fin, inf, a >= 0x477ff000u), x, a > 0x7f800000u));\n\
                 }}\n"
            );
        }
    }
    s
}

/// Emits scalar `f32`/`f16` type alias, load-to-`f32` helper, and optional IEEE-754 RNE bitcast-safe store helper.
pub(crate) fn scalar_io(alias: &str, load: &str, store: Option<&str>, f16: bool) -> String {
    typed_io(alias, load, store, f16, false)
}

/// Emits a 256-thread workgroup sum reduction over one or more `(acc_var, sh_var)` pairs using 32-wide
/// subgroups when `sg` is true or a portable shared-memory tree otherwise, then runs `on_zero(vals)` on
/// `lid == 0u` (plus optional `guard`, e.g. `"valid"`).
pub(crate) fn wg256_reduce_sums(
    sg: bool,
    items: &[(&str, &str)],
    guard: Option<&str>,
    on_zero: impl FnOnce(&[String]) -> String,
) -> String {
    let mut r = String::new();
    let cond = match guard {
        Some(g) => format!("lid == 0u && {g}"),
        None => "lid == 0u".into(),
    };
    let vals: Vec<String> = if sg {
        for (i, &(acc, _)) in items.iter().enumerate() {
            let _ = writeln!(r, "    let _r{i} = subgroupAdd({acc});");
        }
        r.push_str("    let _sg = min(sgid, 7u);\n    if (lane == 0u) {\n");
        for (i, &(_, sh)) in items.iter().enumerate() {
            let _ = writeln!(r, "        {sh}[_sg] = _r{i};");
        }
        r.push_str("    }\n    workgroupBarrier();\n");
        items.iter().map(|&(_, sh)| wgsl_sum8(sh)).collect()
    } else {
        for &(acc, sh) in items {
            let _ = writeln!(r, "    {sh}[lid] = {acc};");
        }
        r.push_str(
            "    workgroupBarrier();\n    for (var step = 128u; step > 0u; step >>= 1u) {\n        if (lid < step) {\n",
        );
        for &(_, sh) in items {
            let _ = writeln!(r, "            {sh}[lid] += {sh}[lid + step];");
        }
        r.push_str("        }\n        workgroupBarrier();\n    }\n");
        items.iter().map(|&(_, sh)| format!("{sh}[0]")).collect()
    };
    let _ = write!(r, "    if ({cond}) {{\n{}    }}\n", on_zero(&vals));
    r
}

/// Fails unless `ctx` supports at least `need` storage buffer bindings per compute stage.
pub(crate) fn check_storage_slots(ctx: &GpuContext, need: u32, op: &'static str) -> Result<()> {
    let slots = crate::backend::ctx_storage_slots(ctx);
    limit_error_if!(slots < need, format!("{op}: requires {need} storage buffers, adapter supports {slots}"));
    Ok(())
}

/// Fails unless `buf` holds at least `elems` elements of `dtype`.
pub(crate) fn check_buf(
    buf: &wgpu::Buffer,
    elems: usize,
    dtype: DType,
    what: impl std::fmt::Display,
) -> Result<()> {
    let need = elems.checked_mul(dtype.size()).ok_or_else(|| overflow(&[elems, dtype.size()]))? as u64;
    if buf.size() < need {
        return Err(GpuError::Shape(format!(
            "{what}: buffer of {} bytes is smaller than {need} bytes",
            buf.size()
        )));
    }
    Ok(())
}

/// Fails when a writable output buffer aliases another output or any read input buffer.
pub(crate) fn check_no_rw_alias(
    reads: &[&wgpu::Buffer],
    writes: &[&wgpu::Buffer],
    op: &'static str,
) -> Result<()> {
    for (i, w) in writes.iter().enumerate() {
        if writes[i + 1..].contains(w) {
            return Err(GpuError::Shape(format!("{op}: writable output buffers must not alias each other")));
        }
        if reads.contains(w) {
            return Err(GpuError::Shape(format!("{op}: output buffer must not alias an input buffer")));
        }
    }
    Ok(())
}

/// Optional-buffer variant of [`check_no_rw_alias`].
pub(crate) fn check_no_rw_alias_opt(
    reads: &[Option<&wgpu::Buffer>],
    writes: &[Option<&wgpu::Buffer>],
    op: &'static str,
) -> Result<()> {
    for (i, w) in writes.iter().enumerate().filter(|(_, w)| w.is_some()) {
        if reads.contains(w) || writes[i + 1..].contains(w) {
            return Err(GpuError::Shape(format!("{op}: an output buffer must not alias another operand")));
        }
    }
    Ok(())
}

/// Fails unless `elems` fits in `u32` (required for 32-bit WGSL indexing).
pub(crate) fn check_u32_span(elems: usize, op: &str) -> Result<()> {
    limit_error_if!(elems > u32::MAX as usize, format!("{op}: {elems} units exceed u32 indexing"));
    Ok(())
}

/// Fails unless `buf`'s byte length is a multiple of 4 (WebGPU storage-binding rule) and holds at least `elems`
/// elements of `dtype`.
pub(crate) fn check_storage_buf(buf: &wgpu::Buffer, elems: usize, dtype: DType, what: &str) -> Result<()> {
    check_buf(buf, elems, dtype, what)?;
    if !buf.size().is_multiple_of(4) {
        return Err(GpuError::Shape(format!(
            "{what}: storage buffer size {} must be a multiple of 4 bytes",
            buf.size()
        )));
    }
    Ok(())
}

/// Validates a 2-D row-strided storage buffer view `[rows, cols]` with element `(offset, row_stride)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_strided_view(
    buf: &wgpu::Buffer,
    offset: usize,
    row_stride: usize,
    rows: usize,
    cols: usize,
    dtype: DType,
    op: &'static str,
) -> Result<()> {
    if !buf.size().is_multiple_of(4) {
        return Err(GpuError::Shape(format!(
            "{op}: storage buffer size {} must be a multiple of 4 bytes",
            buf.size()
        )));
    }
    if rows > 0 && cols > 0 {
        let span = (rows - 1)
            .checked_mul(row_stride)
            .and_then(|s| s.checked_add(cols))
            .and_then(|s| s.checked_add(offset))
            .ok_or_else(|| GpuError::Limit(format!("{op}: strided view span overflows")))?;
        check_u32_span(span, op)?;
        check_buf(buf, span, dtype, op)?;
    }
    Ok(())
}

/// Validates an optional per-row strided parameter buffer (`FiLM` / `AdaLN`) compatible with `x_dtype`.
/// Pass the vectorization choice for AdaLN and None for FiLM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_strided_param_buf(
    ctx: &GpuContext,
    param: Option<(&wgpu::Buffer, DType, usize, usize)>,
    rows: usize,
    cols: usize,
    x_dtype: DType,
    adaln_vec4: Option<bool>,
    op: &'static str,
) -> Result<()> {
    let Some((buf, dtype, offset, row_stride)) = param else { return Ok(()) };
    let (kind, param_kind) = if adaln_vec4.is_some() { ("AdaLN", "param") } else { ("FiLM", "parameter") };
    match dtype {
        DType::F32 => {}
        DType::F16 if x_dtype == DType::F16 && ctx.caps().shader_f16 => {}
        DType::F16 if x_dtype == DType::F16 => return Err(GpuError::Unsupported("f16")),
        other => {
            return Err(GpuError::Shape(format!(
                "{op}: {kind} {param_kind} dtype {other:?} incompatible with activation dtype {x_dtype:?}"
            )));
        }
    }
    if !buf.size().is_multiple_of(4) {
        return Err(GpuError::Shape(format!(
            "{op}: {kind} storage buffer size {} must be a multiple of 4 bytes",
            buf.size()
        )));
    }
    if adaln_vec4 == Some(true) && (!offset.is_multiple_of(4) || !row_stride.is_multiple_of(4)) {
        return Err(GpuError::Shape(format!(
            "{op}: AdaLN offset ({offset}) and row_stride ({row_stride}) must be multiples of 4 when d ({cols}) % 4 == 0"
        )));
    }
    if rows > 0 {
        let end = (rows - 1)
            .checked_mul(row_stride)
            .and_then(|n| n.checked_add(cols))
            .and_then(|n| n.checked_add(offset))
            .ok_or_else(|| GpuError::Limit(format!("{op}: {kind} buffer span overflows")))?;
        check_u32_span(end, op)?;
        check_buf(buf, end, dtype, op)?;
    }
    Ok(())
}

/// Split-K plan `(splits, chunk)` targeting 512 total workgroups across `groups_base` base groups.
pub(crate) fn split_k_plan(
    groups_base: usize,
    units: usize,
    min_units: usize,
    min_chunk: usize,
    max_splits: usize,
) -> (usize, usize) {
    if units < min_units || groups_base >= 256 {
        return (1, units);
    }
    let s0 = 512usize.div_ceil(groups_base.max(1)).min((units / min_chunk).max(1)).min(max_splits);
    if s0 <= 1 {
        return (1, units);
    }
    let chunk = units.div_ceil(s0);
    (units.div_ceil(chunk), chunk)
}

/// Sets `.bool(k, true)` on `spec` for each `(k, on)` pair with `on == true`.
pub(crate) fn spec_opt_flags(mut spec: Spec, flags: &[(&'static str, bool)]) -> Spec {
    for &(k, on) in flags {
        if on {
            spec = spec.bool(k, true);
        }
    }
    spec
}

/// Sets `.bool(k, on)` for every `(k, on)` pair and `.f16(any_on)` on `spec`.
pub(crate) fn spec_f16_flags(mut spec: Spec, flags: &[(&'static str, bool)]) -> Spec {
    let mut any = false;
    for &(k, on) in flags {
        spec = spec.bool(k, on);
        any |= on;
    }
    spec.f16(any)
}

/// Fails unless every `(buf, elems, dtype)` satisfies [`check_storage_buf`].
pub(crate) fn check_storage_bufs(bufs: &[(&wgpu::Buffer, usize, DType)], op: &str) -> Result<()> {
    for &(b, n, dt) in bufs {
        check_storage_buf(b, n, dt, op)?;
    }
    Ok(())
}

/// Fails unless every dtype in `dtypes` is supported by `ctx` (via [`gemm::check_dtype`]).
pub(crate) fn check_dtypes(ctx: &GpuContext, dtypes: &[DType], op: &'static str) -> Result<()> {
    for &dt in dtypes {
        gemm::check_dtype(ctx, dt, op)?;
    }
    Ok(())
}

/// Emits `var<workgroup> {name}: array<{ty}, {len}>;\n` for each name in `names`.
pub(crate) fn wgsl_sh_decls(names: &[&str], ty: &str, len: usize) -> String {
    names.iter().map(|n| format!("var<workgroup> {n}: array<{ty}, {len}>;\n")).collect()
}

/// Emits bindings, optional prelude, standard 1-D `@workgroup_size(256)` entry with `i < lim` guard, and `body`.
pub(crate) fn wgsl_1d(
    reads: &[(&str, &str)],
    rws: &[(&str, &str)],
    pre: &str,
    lim: &str,
    body: &str,
) -> String {
    format!(
        "{}{pre}{WGSL_MAIN_1D}  let i = linear_id(wid, nwg, lid, 256u); if (i >= {lim}) {{ return; }}\n{body}}}\n",
        emit_binds(reads, rws),
    )
}

/// Emits a 256-thread workgroup tree sum over `arr` (`workgroupBarrier(); for (var h = 128u; ...)`).
pub(crate) fn wgsl_tree256_sum(arr: &str) -> String {
    format!(
        "  workgroupBarrier(); for (var h = 128u; h > 0u; h >>= 1u) {{ if (lid < h) {{ {arr}[lid] += {arr}[lid + h]; }} workgroupBarrier(); }}\n"
    )
}

/// Emits a WGSL helper `fn {fn_name}(idx: u32) -> f32` decoding packed `u32` IEEE-754 `f16` pairs from `{buf}`
/// (requires `f16tof32_bits` in scope).
pub(crate) fn wgsl_packed_f16_load(fn_name: &str, buf: &str) -> String {
    format!(
        "fn {fn_name}(idx: u32) -> f32 {{\n\
         \x20   return bitcast<f32>(f16tof32_bits(({buf}[idx >> 1u] >> ((idx & 1u) * 16u)) & 65535u));\n}}\n"
    )
}

/// Emits a 1-D `@compute @workgroup_size({wg})` entry writing packed `u32` pairs of `f16` halves from
/// `{eval_fn}(j) -> u32` into `Y[i]` for `2 * i < total`.
pub(crate) fn wgsl_packed_f16_word_main(wg: u32, total_expr: &str, eval_fn: &str) -> String {
    format!(
        "@compute @workgroup_size({wg})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {{\n\
         \x20   let total = {total_expr}; let i = linear_id(wid, nwg, lid, {wg}u);\n\
         \x20   if (i >= ((total >> 1u) + (total & 1u))) {{ return; }}\n\
         \x20   let j = 2u * i; var word = {eval_fn}(j);\n\
         \x20   if (j + 1u < total) {{ word |= {eval_fn}(j + 1u) << 16u; }}\n\
         \x20   Y[i] = word;\n}}\n"
    )
}

/// Appends `usize` values to `Params` as checked `u32` uniform fields.
pub(crate) fn push_uz(mut p: Params, vs: &[usize]) -> Result<Params> {
    for &v in vs {
        p = p.uz(v)?;
    }
    Ok(p)
}

/// Appends `f32` values to `Params` as uniform fields.
pub(crate) fn push_f(mut p: Params, vs: &[f32]) -> Params {
    for &v in vs {
        p = p.f(v);
    }
    p
}

/// Reject compile-time non-finite bitcasts in generated portable shaders.
#[cfg(test)]
#[track_caller]
pub(crate) fn assert_no_const_nonfinite(wgsl: &str, tag: &str) {
    for pat in ["bitcast<f32>(0xff800000u)", "bitcast<f32>(0x7f800000u)", "bitcast<f32>(0x7fc00000u)"] {
        assert!(!wgsl.contains(pat), "{tag} contains const-evaluated non-finite {pat}");
    }
}

/// Assert a kernel's portable WGSL is atomic-free, subgroup-free, matches `expect_f16`, avoids
/// const-eval non-finite bitcasts, and contains none of `extra_banned`.
#[cfg(test)]
#[track_caller]
pub(crate) fn assert_clean_portable_wgsl(
    def: &KernelDef,
    spec: Spec,
    expect_f16: bool,
    extra_banned: &[&str],
) {
    let wgsl = crate::pipeline::portable_wgsl(def, spec);
    assert!(!wgsl.contains("atomic"), "{}: unexpected atomic:\n{wgsl}", def.name);
    assert!(!wgsl.contains("subgroup"), "{}: unexpected subgroup:\n{wgsl}", def.name);
    assert_eq!(wgsl.contains("enable f16"), expect_f16, "{}: f16 mismatch:\n{wgsl}", def.name);
    for pat in extra_banned {
        assert!(!wgsl.contains(pat), "{}: unexpected `{pat}`:\n{wgsl}", def.name);
    }
    assert_no_const_nonfinite(&wgsl, def.name);
}

/// Check absolute differences using the caller's strict or inclusive tolerance.
#[cfg(test)]
#[track_caller]
pub(crate) fn assert_close_slice(
    got: &[f32],
    want: &[f32],
    tol: impl std::ops::RangeBounds<f32> + std::fmt::Debug,
    tag: &str,
) {
    assert_eq!(got.len(), want.len(), "{tag}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let diff = (g - w).abs();
        assert!(tol.contains(&diff), "{tag}[{i}]: got={g} want={w} diff={diff} outside {tol:?}");
    }
}
