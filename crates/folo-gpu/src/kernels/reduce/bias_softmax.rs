//! Fused WebGPU-portable `softmax(scores + bias + optional mask, dim = -1)` forward kernel in `F32`
//! (`softmax_bias_mask_fwd`).
//!
//! Designed for geometry-biased self-attention (`SparseRefineLayer`, including CDN block masking):
//! - Collapses `scores.add(geo_bias)` + optional `scores.add(attn_mask)` + `softmax(3)` into 1 single
//!   dispatch (4 storage buffers, WebGPU baseline compatible, zero `[B, H, M, N]` intermediate writes).
//! - Uses `vec4<f32>` loads/stores when `N % 4 == 0`, 2-row 64-thread zero-barrier warp-per-row
//!   execution when 32-wide subgroups are active and `units <= 128` (`N <= 512` with `vec4`),
//!   falling back to 256-thread register-cached (`units <= 1024`), streaming, and portable
//!   shared-memory online-softmax trees.

use super::{SOFTMAX_ROW_CACHE_MAX, gen_softmax_reduce};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::layer_norm::NORM_WARP_CACHE_MAX;
use crate::kernels::{
    check_storage_buf, check_storage_slots, check_u32_span, emit_binds, prod, push_uz, spec_opt_flags,
    use_subgroups, wg_entry, wg256_entry,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

pub(super) static SOFTMAX_BIAS_MASK_FWD: KernelDef =
    KernelDef::generated("softmax_bias_mask_fwd", &[R, R, R, RW], gen_softmax_bias_mask_fwd);

/// Shape configuration for [`softmax_bias_mask_forward`].
#[derive(Clone, Copy, Debug)]
pub struct BiasMaskSoftmaxConfig {
    /// Batch size `B`.
    pub b: usize,
    /// Attention heads `H`.
    pub h: usize,
    /// Query rows `M`.
    pub m: usize,
    /// Key columns `N` (softmax axis).
    pub n: usize,
}

/// Optional broadcastable `F32` mask buffer with per-axis element strides `(sb, sh, sm)` for `(B, H, M)`
/// (contiguous along the last axis `N`).
#[derive(Clone, Copy, Debug)]
pub struct MaskBuf<'a> {
    /// Dense `F32` mask buffer.
    pub buf: &'a wgpu::Buffer,
    /// Element stride along batch `B` (`0` if broadcast).
    pub b_stride: usize,
    /// Element stride along head `H` (`0` if broadcast).
    pub h_stride: usize,
    /// Element stride along query row `M` (`0` if broadcast).
    pub m_stride: usize,
}

const ONLINE_HELPERS: &str = "\
fn online_step(st: vec2<f32>, x: f32, neg_inf: f32) -> vec2<f32> {\n\
  let m = st.x; var d = st.y;\n\
  if (x > m) { if (d == 0.0) { return vec2<f32>(x, 1.0); } return vec2<f32>(x, d * exp(m - x) + 1.0); }\n\
  if (x == m) { if (x != neg_inf) { d += 1.0; } return vec2<f32>(m, d); }\n\
  return vec2<f32>(m, d + exp(x - m));\n\
}\n\
fn online_merge(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {\n\
  if (a.y == 0.0) { return b; }\n\
  if (b.y == 0.0) { return a; }\n\
  if (a.x > b.x) { return vec2<f32>(a.x, a.y + b.y * exp(b.x - a.x)); }\n\
  if (b.x > a.x) { return vec2<f32>(b.x, b.y + a.y * exp(a.x - b.x)); }\n\
  return vec2<f32>(a.x, a.y + b.y);\n\
}\n\
fn softmax_norm_ms(st: vec2<f32>) -> vec2<f32> {\n\
  var m = st.x; var s = st.y;\n\
  if ((bitcast<u32>(m) & 0x7fffffffu) >= 0x7f800000u) { if (m > 0.0) { s = s + m; } m = 0.0; }\n\
  return vec2<f32>(m, s);\n\
}\n\
fn qnan_f() -> f32 { let bits = 0x7fc00000u; return bitcast<f32>(bits); }\n";

fn gen_softmax_bias_mask_fwd(s: &Spec) -> String {
    let vec = s.get_bool("VEC4");
    let warp = s.get_bool("WARP_ROW");
    let sg = s.is_subgroups();
    let v_ty = if vec { "vec4<f32>" } else { "f32" };
    let step_v = if vec {
        "fn online_step_v(st: vec2<f32>, v: vec4<f32>, neg_inf: f32) -> vec2<f32> {\n\
           var s = online_step(st, v.x, neg_inf);\n\
           s = online_step(s, v.y, neg_inf);\n\
           s = online_step(s, v.z, neg_inf);\n\
           return online_step(s, v.w, neg_inf);\n\
         }\n"
    } else {
        "fn online_step_v(st: vec2<f32>, v: f32, neg_inf: f32) -> vec2<f32> { return online_step(st, v, neg_inf); }\n"
    };
    let binds = emit_binds(&[("SCORES", "V"), ("BIAS", "V"), ("MASK", "V")], &[("Y", "V")]);
    let common = format!(
        "alias V = {v_ty};\n{binds}{ONLINE_HELPERS}{step_v}\
         fn mask_row_base(row: u32) -> u32 {{\n\
           if (!HAS_MASK) {{ return 0u; }}\n\
           let h = pu(3u); let m = pu(4u);\n\
           let mi = row % m; let rem = row / m; let hi = rem % h; let bi = rem / h;\n\
           return bi * pu(5u) + hi * pu(6u) + mi * pu(7u);\n\
         }}\n\
         fn load_logit(base: u32, mbase: u32, u: u32) -> V {{\n\
           var v = SCORES[base + u] + BIAS[base + u];\n\
           if (HAS_MASK) {{ v += MASK[mbase + u]; }}\n\
           return v;\n\
         }}\n\
         fn softmax_out(v: V, m: f32, inv_s: f32, zero_den: bool, qnan: V) -> V {{\n\
           return select(exp(v - V(m)) * inv_s, qnan, zero_den);\n\
         }}\n"
    );
    if warp {
        format!(
            "{common}\
             fn reduce_online_warp(lane: u32, v: vec2<f32>) -> vec2<f32> {{\n\
               var st = v;\n\
               for (var off = 16u; off > 0u; off >>= 1u) {{\n\
                 let om = subgroupShuffleDown(st.x, off);\n\
                 let od = subgroupShuffleDown(st.y, off);\n\
                 if (lane < off) {{ st = online_merge(st, vec2<f32>(om, od)); }}\n\
               }}\n\
               return vec2<f32>(subgroupBroadcastFirst(st.x), subgroupBroadcastFirst(st.y));\n\
             }}\n\
             fn sbm_warp_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
               let sg = min(sgid, 1u);\n\
               let row = (wid.y * nwg.x + wid.x) * 2u + sg;\n\
               let rows = pu(0u); let units = pu(1u); let neg_inf = pf(2u);\n\
               let valid = row < rows; let base = row * units;\n\
               let mbase = select(0u, mask_row_base(row), valid);\n\
               let u0 = lane; let u1 = lane + 32u; let u2 = lane + 64u; let u3 = lane + 96u;\n\
               var v0 = V(0.0); var v1 = V(0.0); var v2 = V(0.0); var v3 = V(0.0);\n\
               var st = vec2<f32>(neg_inf, 0.0);\n\
               if (valid) {{\n\
                 if (u0 < units) {{ v0 = load_logit(base, mbase, u0); st = online_step_v(st, v0, neg_inf); }}\n\
                 if (u1 < units) {{ v1 = load_logit(base, mbase, u1); st = online_step_v(st, v1, neg_inf); }}\n\
                 if (u2 < units) {{ v2 = load_logit(base, mbase, u2); st = online_step_v(st, v2, neg_inf); }}\n\
                 if (u3 < units) {{ v3 = load_logit(base, mbase, u3); st = online_step_v(st, v3, neg_inf); }}\n\
               }}\n\
               st = reduce_online_warp(lane, st);\n\
               if (!valid) {{ return; }}\n\
               let ms = softmax_norm_ms(st); let m = ms.x;\n\
               let zero_den = ms.y == 0.0;\n\
               let k = select(1.0 / ms.y, 0.0, zero_den);\n\
               let qnan = V(qnan_f());\n\
               if (u0 < units) {{ Y[base + u0] = softmax_out(v0, m, k, zero_den, qnan); }}\n\
               if (u1 < units) {{ Y[base + u1] = softmax_out(v1, m, k, zero_den, qnan); }}\n\
               if (u2 < units) {{ Y[base + u2] = softmax_out(v2, m, k, zero_den, qnan); }}\n\
               if (u3 < units) {{ Y[base + u3] = softmax_out(v3, m, k, zero_den, qnan); }}\n\
             }}\n{}",
            wg_entry(64, "sbm_warp_run", true),
        )
    } else {
        format!(
            "const CACHE_ROW: bool = {};\n{common}{}\
             fn sbm_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
               let row = wid.y * nwg.x + wid.x;\n\
               let rows = pu(0u); let units = pu(1u); let neg_inf = pf(2u);\n\
               let valid = row < rows; let base = row * units;\n\
               let mbase = select(0u, mask_row_base(row), valid);\n\
               var st = vec2<f32>(neg_inf, 0.0);\n\
               if (CACHE_ROW) {{\n\
                 let u0 = lid; let u1 = lid + 256u; let u2 = lid + 512u; let u3 = lid + 768u;\n\
                 var v0 = V(0.0); var v1 = V(0.0); var v2 = V(0.0); var v3 = V(0.0);\n\
                 if (valid) {{\n\
                   if (u0 < units) {{ v0 = load_logit(base, mbase, u0); st = online_step_v(st, v0, neg_inf); }}\n\
                   if (u1 < units) {{ v1 = load_logit(base, mbase, u1); st = online_step_v(st, v1, neg_inf); }}\n\
                   if (u2 < units) {{ v2 = load_logit(base, mbase, u2); st = online_step_v(st, v2, neg_inf); }}\n\
                   if (u3 < units) {{ v3 = load_logit(base, mbase, u3); st = online_step_v(st, v3, neg_inf); }}\n\
                 }}\n\
                 st = reduce_online(lid, sgid, lane, st);\n\
                 if (!valid) {{ return; }}\n\
                 let ms = softmax_norm_ms(st); let m = ms.x;\n\
                 let zero_den = ms.y == 0.0;\n\
                 let k = select(1.0 / ms.y, 0.0, zero_den);\n\
                 let qnan = V(qnan_f());\n\
                 if (u0 < units) {{ Y[base + u0] = softmax_out(v0, m, k, zero_den, qnan); }}\n\
                 if (u1 < units) {{ Y[base + u1] = softmax_out(v1, m, k, zero_den, qnan); }}\n\
                 if (u2 < units) {{ Y[base + u2] = softmax_out(v2, m, k, zero_den, qnan); }}\n\
                 if (u3 < units) {{ Y[base + u3] = softmax_out(v3, m, k, zero_den, qnan); }}\n\
                 return;\n\
               }}\n\
               if (valid) {{\n\
                 for (var i = lid; i < units; i += 256u) {{\n\
                   st = online_step_v(st, load_logit(base, mbase, i), neg_inf);\n\
                 }}\n\
               }}\n\
               st = reduce_online(lid, sgid, lane, st);\n\
               if (!valid) {{ return; }}\n\
               let ms = softmax_norm_ms(st); let m = ms.x;\n\
               let zero_den = ms.y == 0.0;\n\
               let k = select(1.0 / ms.y, 0.0, zero_den);\n\
               let qnan = V(qnan_f());\n\
               for (var i = lid; i < units; i += 256u) {{\n\
                 Y[base + i] = softmax_out(load_logit(base, mbase, i), m, k, zero_den, qnan);\n\
               }}\n\
             }}\n{}",
            s.get_bool("CACHE"),
            gen_softmax_reduce(sg),
            wg256_entry("sbm_run", sg),
        )
    }
}

/// Fused forward `Y = softmax(SCORES + BIAS + optional MASK, dim = -1)` in `F32` over `[B, H, M, N]`.
pub fn softmax_bias_mask_forward(
    ctx: &GpuContext,
    scores: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    mask: Option<MaskBuf<'_>>,
    y: &wgpu::Buffer,
    cfg: BiasMaskSoftmaxConfig,
) -> Result<()> {
    const OP: &str = "softmax_bias_mask_fwd";
    check_storage_slots(ctx, 4, OP)?;
    let rows = prod(&[cfg.b, cfg.h, cfg.m])?;
    let total = prod(&[rows, cfg.n])?;
    check_storage_buf(scores, total, DType::F32, OP)?;
    check_storage_buf(bias, total, DType::F32, OP)?;
    check_storage_buf(y, total, DType::F32, OP)?;
    let vec4 = cfg.n.is_multiple_of(4);
    let div = if vec4 { 4 } else { 1 };
    let (mask_buf, sb_u, sh_u, sm_u) = if let Some(mk) = mask {
        if vec4
            && (!mk.b_stride.is_multiple_of(4)
                || !mk.h_stride.is_multiple_of(4)
                || !mk.m_stride.is_multiple_of(4))
        {
            return Err(GpuError::Shape(format!(
                "{OP}: mask strides ({}, {}, {}) must be multiples of 4 when n ({}) % 4 == 0",
                mk.b_stride, mk.h_stride, mk.m_stride, cfg.n
            )));
        }
        let need_elems = if total == 0 {
            0
        } else {
            (cfg.b - 1)
                .checked_mul(mk.b_stride)
                .and_then(|s| (cfg.h - 1).checked_mul(mk.h_stride).and_then(|t| s.checked_add(t)))
                .and_then(|s| (cfg.m - 1).checked_mul(mk.m_stride).and_then(|t| s.checked_add(t)))
                .and_then(|s| s.checked_add(cfg.n))
                .ok_or_else(|| GpuError::Limit(format!("{OP}: mask span overflows")))?
        };
        check_u32_span(need_elems / div, OP)?;
        check_storage_buf(mk.buf, need_elems, DType::F32, OP)?;
        (mk.buf, mk.b_stride / div, mk.h_stride / div, mk.m_stride / div)
    } else {
        (ctx.dummy(), 0, 0, 0)
    };
    if scores == y || bias == y || (mask.is_some() && mask_buf == y) {
        return Err(GpuError::Shape(format!("{OP}: output buffer must not alias an input buffer")));
    }
    if total == 0 {
        return Ok(());
    }
    let units = cfg.n / div;
    check_u32_span(prod(&[rows, units])?, OP)?;
    let sg = use_subgroups(ctx);
    let warp_row = sg && units <= NORM_WARP_CACHE_MAX;
    let grid = if warp_row {
        let g = ctx.grid_1d(rows.div_ceil(2) as u64 * 64, 64)?;
        if (g[0] as u64).saturating_mul(g[1] as u64).saturating_mul(2) > u32::MAX as u64 {
            return Err(GpuError::Limit(format!("{OP}: warp row grid exceeds u32 row index")));
        }
        g
    } else {
        ctx.grid_1d(rows as u64 * 256, 256)?
    };
    let spec = spec_opt_flags(
        Spec::new()
            .bool("HAS_MASK", mask.is_some())
            .bool("VEC4", vec4)
            .bool("CACHE", units <= SOFTMAX_ROW_CACHE_MAX)
            .subgroups(sg),
        &[("WARP_ROW", warp_row)],
    );
    let k = ctx.kernel(&SOFTMAX_BIAS_MASK_FWD, spec)?;
    let p =
        push_uz(Params::new().uz(rows)?.uz(units)?.f(f32::NEG_INFINITY), &[cfg.h, cfg.m, sb_u, sh_u, sm_u])?;
    ctx.dispatch(&k, &[scores, bias, mask_buf, y], &p, grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_bias_mask_portable_emits_no_subgroup_tokens() {
        for has_mask in [false, true] {
            for vec4 in [false, true] {
                for cache in [false, true] {
                    let _ = crate::pipeline::portable_wgsl(
                        &SOFTMAX_BIAS_MASK_FWD,
                        Spec::new().bool("HAS_MASK", has_mask).bool("VEC4", vec4).bool("CACHE", cache),
                    );
                }
            }
        }
    }

    #[test]
    fn softmax_bias_mask_raw_validation_rejects_aliased_and_undersized() {
        let Some(ctx) = crate::tests::ctx() else { return };
        let tiny = ctx.alloc(4).unwrap();
        let n = (tiny.raw().size() as usize / 4) + 16;
        let big = ctx.alloc((2 * 2 * 4 * n * 4) as u64).unwrap();
        let out = ctx.alloc((2 * 2 * 4 * n * 4) as u64).unwrap();
        let cfg = BiasMaskSoftmaxConfig { b: 2, h: 2, m: 4, n };
        assert!(softmax_bias_mask_forward(&ctx, big.raw(), big.raw(), None, big.raw(), cfg).is_err());
        assert!(
            softmax_bias_mask_forward(
                &ctx,
                big.raw(),
                big.raw(),
                Some(MaskBuf { buf: tiny.raw(), b_stride: 0, h_stride: 0, m_stride: n }),
                out.raw(),
                cfg,
            )
            .is_err()
        );
    }
}
