//! Compact last-dimension shared-index gather (`[B, D, HW]` × `U32 [B, E] -> [B, D, E]`) and its
//! deterministic two-pass bucketed bitmap backward (`[B, D, E]` × `U32 [B, E] -> [B, D, HW]`).
//!
//! Unlike generic `gather` / `scatter_add`, `IDX` is never replicated across the `D` channel axis
//! and backward accumulation never uses floating-point CAS atomics:
//! 1. Zero a compact `vec4<u32>`-packed occupancy bitmap `[B, ceil(ceil(E / 32) / 4), R, 4]` (`R = min(HW, max_buckets)`).
//! 2. Launch one thread per tap `(b, e)` (`B · E`, zero channel replication) issuing one integer
//!    `atomicOr` setting bit `e & 31` in word `(b, e >> 5, bucket)`.
//! 3. Launch one invocation per `(b, c_group, bucket)` (1 or 4 channels per thread via `C4`) scanning
//!    128-bit `vec4<u32>` bitmap groups (2× unrolled) and set bits in strictly ascending `e` order
//!    to accumulate `DG[b, c, e]` into `DP[b, c, pos]` (every destination has a single writer;
//!    uses register accumulators and skips `clear(DP)` + `IDX` reads when `R == HW`).

use super::{Elem, check_buf_elems};
use crate::backend::{ctx_storage_limit, storage_fits_limit};
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::{WGSL_MAIN_64, emit_binds, prod, wgsl_1d};
use crate::pipeline::{Access, KernelDef, Params, Spec};

/// Default upper bound on spatial hash buckets `R` per batch item (`R = min(HW, 128)` when fitting).
pub const GATHER_SHARED_DEFAULT_BUCKETS: usize = 128;

/// Maximum spatial size `HW` eligible for the zero-clear, register-accumulated `DIRECT` backward
/// path (`R == HW`) under the default policy when its bitmap fits within [`DIRECT_EXTRA_MAX_BYTES`].
/// Covers `SparseQueryRefiner` 640p `P5` (`20×20 = 400`).
const GATHER_SHARED_DIRECT_MAX_HW: usize = 512;
const DIRECT_EXTRA_MAX_BYTES: u64 = 16 << 20;

const R: Access = Access::Read;
const RW: Access = Access::ReadWrite;

fn gen_gather_last_shared(spec: &Spec) -> String {
    if spec.get_bool("VEC4") {
        wgsl_1d(
            &[("X", "u32"), ("IDX", "vec4<u32>")],
            &[("Y", "vec4<u32>")],
            "",
            "pu(0u)",
            "  let d_ch = pu(1u); let hw = pu(2u); let e4 = pu(3u);\n\
             \x20 let e_idx = i % e4; let bc = i / e4; let b = bc / d_ch;\n\
             \x20 let iv = IDX[b * e4 + e_idx]; let base = bc * hw;\n\
             \x20 var v0 = 0u; if (iv.x < hw) { v0 = X[base + iv.x]; }\n\
             \x20 var v1 = 0u; if (iv.y < hw) { v1 = X[base + iv.y]; }\n\
             \x20 var v2 = 0u; if (iv.z < hw) { v2 = X[base + iv.z]; }\n\
             \x20 var v3 = 0u; if (iv.w < hw) { v3 = X[base + iv.w]; }\n\
             \x20 Y[i] = vec4<u32>(v0, v1, v2, v3);\n",
        )
    } else {
        wgsl_1d(
            &[("X", "u32"), ("IDX", "u32")],
            &[("Y", "u32")],
            "",
            "pu(0u)",
            "  let d_ch = pu(1u); let hw = pu(2u); let e_len = pu(3u);\n\
             \x20 let e = i % e_len; let bc = i / e_len; let b = bc / d_ch;\n\
             \x20 let pos = IDX[b * e_len + e];\n\
             \x20 var v = 0u; if (pos < hw) { v = X[bc * hw + pos]; }\n\
             \x20 Y[i] = v;\n",
        )
    }
}

fn gen_bwd_mark(spec: &Spec) -> String {
    let bucket_expr = if spec.get_bool("DIRECT") { "pos" } else { "pos & pu(5u)" };
    wgsl_1d(
        &[("IDX", "u32")],
        &[("BM", "atomic<u32>")],
        "",
        "pu(0u)",
        &format!(
            "  let e_len = pu(1u); let hw = pu(2u); let words4 = pu(3u); let r_buckets = pu(4u);\n\
             \x20 let b = i / e_len; let e = i % e_len; let pos = IDX[i];\n\
             \x20 if (pos < hw) {{\n\
             \x20   let bucket = {bucket_expr};\n\
             \x20   let w = e >> 5u;\n\
             \x20   let idx_u32 = ((b * words4 + (w >> 2u)) * r_buckets + bucket) * 4u + (w & 3u);\n\
             \x20   atomicOr(&BM[idx_u32], 1u << (e & 31u));\n\
             \x20 }}\n"
        ),
    )
}

fn emit_bwd_word_step(mask_expr: &str, e_base_expr: &str, direct: bool, c4: bool) -> String {
    let hit = match (direct, c4) {
        (true, false) => "        acc += DG[dg0 + e];\n",
        (true, true) => {
            "        acc0 += DG[dg0 + e]; acc1 += DG[dg1 + e];\n\
             \x20       acc2 += DG[dg2 + e]; acc3 += DG[dg3 + e];\n"
        }
        (false, _) => {
            "        let pos = IDX[idx_base + e];\n\
             \x20       DP[dp0 + pos] += DG[dg0 + e];\n"
        }
    };
    format!(
        "    {{\n\
         \x20     var m = {mask_expr};\n\
         \x20     if (m != 0u) {{\n\
         \x20       let e_base = {e_base_expr};\n\
         \x20       loop {{\n\
         \x20         let e = e_base + countTrailingZeros(m);\n\
         {hit}\
         \x20         m &= m - 1u;\n\
         \x20         if (m == 0u) {{ break; }}\n\
         \x20       }}\n\
         \x20     }}\n\
         \x20   }}\n"
    )
}

fn emit_bwd_vec4_step(mv: &str, wg_expr: &str, direct: bool, c4: bool) -> String {
    let mut s =
        format!("  if (({mv}.x | {mv}.y | {mv}.z | {mv}.w) != 0u) {{\n    let eb = ({wg_expr}) << 7u;\n");
    s.push_str(&emit_bwd_word_step(&format!("{mv}.x"), "eb", direct, c4));
    s.push_str(&emit_bwd_word_step(&format!("{mv}.y"), "eb + 32u", direct, c4));
    s.push_str(&emit_bwd_word_step(&format!("{mv}.z"), "eb + 64u", direct, c4));
    s.push_str(&emit_bwd_word_step(&format!("{mv}.w"), "eb + 96u", direct, c4));
    s.push_str("  }\n");
    s
}

fn gen_bwd_accum(spec: &Spec) -> String {
    let direct = spec.get_bool("DIRECT");
    let c4 = direct && spec.get_bool("C4");
    let binds = emit_binds(&[("DG", "f32"), ("IDX", "u32"), ("BM", "vec4<u32>")], &[("DP", "f32")]);
    let mut body = String::from(
        "  let i = linear_id(wid, nwg, lid, 64u); if (i >= pu(0u)) { return; }\n\
         \x20 let d_groups = pu(1u); let hw = pu(2u); let e_len = pu(3u); let words4 = pu(4u);\n\
         \x20 let r_buckets = pu(5u); let r_mask = pu(6u); let r_shift = pu(7u);\n",
    );
    if direct {
        body.push_str("  let bucket = i % hw; let bc_g = i / hw; let b = bc_g / d_groups;\n");
    } else {
        body.push_str("  let bucket = i & r_mask; let bc_g = i >> r_shift; let b = bc_g / d_groups;\n");
    }
    body.push_str("  let bm_base = b * words4 * r_buckets + bucket;\n");
    if c4 {
        body.push_str("  let bc0 = bc_g * 4u;\n");
        body.push_str(
            "  let dg0 = bc0 * e_len; let dg1 = dg0 + e_len; let dg2 = dg1 + e_len; let dg3 = dg2 + e_len;\n",
        );
        body.push_str("  let dp0 = bc0 * hw; let dp1 = dp0 + hw; let dp2 = dp1 + hw; let dp3 = dp2 + hw;\n");
    } else {
        body.push_str("  let dg0 = bc_g * e_len; let dp0 = bc_g * hw;\n");
    }
    if !direct {
        body.push_str("  let idx_base = b * e_len;\n");
    }
    if direct {
        if c4 {
            body.push_str("  var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;\n");
        } else {
            body.push_str("  var acc = 0.0;\n");
        }
    }
    body.push_str("  var wg = 0u;\n  while (wg + 1u < words4) {\n");
    body.push_str("    let mv0 = BM[bm_base + wg * r_buckets];\n");
    body.push_str("    let mv1 = BM[bm_base + (wg + 1u) * r_buckets];\n");
    body.push_str(&emit_bwd_vec4_step("mv0", "wg", direct, c4));
    body.push_str(&emit_bwd_vec4_step("mv1", "wg + 1u", direct, c4));
    body.push_str("    wg += 2u;\n  }\n  if (wg < words4) {\n");
    body.push_str("    let mv0 = BM[bm_base + wg * r_buckets];\n");
    body.push_str(&emit_bwd_vec4_step("mv0", "wg", direct, c4));
    body.push_str("  }\n");
    if direct {
        if c4 {
            body.push_str(
                "  DP[dp0 + bucket] = acc0; DP[dp1 + bucket] = acc1;\n\
                 \x20 DP[dp2 + bucket] = acc2; DP[dp3 + bucket] = acc3;\n",
            );
        } else {
            body.push_str("  DP[dp0 + bucket] = acc;\n");
        }
    }
    format!("{binds}{WGSL_MAIN_64}{body}}}\n")
}

static GATHER_LAST_SHARED: KernelDef =
    KernelDef::generated("gather_last_shared", &[R, R, RW], gen_gather_last_shared);
static GATHER_LAST_SHARED_BWD_MARK: KernelDef =
    KernelDef::generated("gather_last_shared_bwd_mark", &[R, RW], gen_bwd_mark);
static GATHER_LAST_SHARED_BWD_ACCUM: KernelDef =
    KernelDef::generated("gather_last_shared_bwd_accum", &[R, R, R, RW], gen_bwd_accum);

pub(super) static SHARED_GATHER_DEFS: &[&KernelDef] =
    &[&GATHER_LAST_SHARED, &GATHER_LAST_SHARED_BWD_MARK, &GATHER_LAST_SHARED_BWD_ACCUM];

/// Selects `(r_buckets, direct, bm_words, bm_bytes)` for the packed `vec4<u32>` backward occupancy
/// bitmap `[B, ceil(ceil(E / 32) / 4), R, 4]` under `ctx`'s effective storage binding limit, or
/// `None` if even `R = 1` does not fit.
///
/// Invariants when `Some((r, direct, ..))` is returned:
/// - `direct == true` iff `r == hw` (one invocation per destination, register accumulator, no `IDX` read in pass 2).
/// - `direct == false` iff `r < hw && r.is_power_of_two()` (power-of-two bitmask bucketing `pos & (r - 1)`).
pub fn gather_last_shared_buckets(
    ctx: &GpuContext,
    b: usize,
    hw: usize,
    e: usize,
    max_buckets: usize,
) -> Option<(usize, bool, usize, u64)> {
    if b == 0 || hw == 0 || e == 0 {
        return None;
    }
    let cap_max = if max_buckets == 0 { GATHER_SHARED_DEFAULT_BUCKETS } else { max_buckets };
    let words4 = e.div_ceil(32).div_ceil(4);
    let limit = ctx_storage_limit(ctx);
    let try_fit = |r: usize| -> Option<(usize, usize, u64)> {
        let bm_words = b.checked_mul(words4)?.checked_mul(r)?.checked_mul(4)?;
        if bm_words > u32::MAX as usize {
            return None;
        }
        let bm_bytes = Elem::U32.buffer_bytes(bm_words).ok()?;
        storage_fits_limit(limit, bm_bytes).then_some((r, bm_words, bm_bytes))
    };
    if hw <= cap_max
        && let Some((r, bm_words, bm_bytes)) = try_fit(hw)
    {
        return Some((r, true, bm_words, bm_bytes));
    }
    if hw <= 1 {
        return None;
    }
    let cap = (hw - 1).min(cap_max);
    let mut r = 1usize << (usize::BITS - 1 - cap.leading_zeros());
    while r >= 1 {
        if let Some((r, bm_words, bm_bytes)) = try_fit(r) {
            return Some((r, false, bm_words, bm_bytes));
        }
        r >>= 1;
    }
    None
}

/// Default bucket policy used by [`gather_last_shared_backward`] and [`crate::try_gather_last_shared`]:
/// promotes `HW <= 512` (such as 640p `P5` `20×20`) to the register-accumulated `DIRECT` path when
/// its bitmap is at most 16 MiB and fits device limits, otherwise falls back to
/// [`gather_last_shared_buckets`] with [`GATHER_SHARED_DEFAULT_BUCKETS`].
pub fn gather_last_shared_default_buckets(
    ctx: &GpuContext,
    b: usize,
    hw: usize,
    e: usize,
) -> Option<(usize, bool, usize, u64)> {
    if hw > GATHER_SHARED_DEFAULT_BUCKETS
        && hw <= GATHER_SHARED_DIRECT_MAX_HW
        && let Some((r, true, bm_words, bm_bytes)) =
            gather_last_shared_buckets(ctx, b, hw, e, GATHER_SHARED_DIRECT_MAX_HW)
        && bm_bytes <= DIRECT_EXTRA_MAX_BYTES
    {
        return Some((r, true, bm_words, bm_bytes));
    }
    gather_last_shared_buckets(ctx, b, hw, e, GATHER_SHARED_DEFAULT_BUCKETS)
}

/// Forward compact shared-index gather along the last axis:
/// `out[b, c, e] = idx[b, e] < hw ? x[b, c, idx[b, e]] : 0.0` for dense `F32` `x [B, D, HW]` and
/// dense `U32` `idx [B, E]`, writing dense `F32` `out [B, D, E]`.
pub fn gather_last_shared(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    idx: &wgpu::Buffer,
    (b, d, hw, e): (usize, usize, usize, usize),
    out: &wgpu::Buffer,
) -> Result<()> {
    let x_elems = prod(&[b, d, hw])?;
    let y_elems = prod(&[b, d, e])?;
    let idx_elems = prod(&[b, e])?;
    check_buf_elems(x, x_elems, Elem::F32, "gather_last_shared input")?;
    check_buf_elems(idx, idx_elems, Elem::U32, "gather_last_shared indices")?;
    check_buf_elems(out, y_elems, Elem::F32, "gather_last_shared output")?;
    if y_elems == 0 {
        return Ok(());
    }
    if hw == 0 {
        ctx.clear(out, Elem::F32.buffer_bytes(y_elems)?);
        return Ok(());
    }
    limit_error_if!(
        x_elems.max(y_elems).max(idx_elems) > u32::MAX as usize,
        format!("gather_last_shared: shapes ({b}, {d}, {hw}, {e}) exceed u32 indexing")
    );
    let vec4 = e.is_multiple_of(4);
    let (units, e_param) = if vec4 { (y_elems / 4, e / 4) } else { (y_elems, e) };
    let k = ctx.kernel(&GATHER_LAST_SHARED, Spec::new().bool("VEC4", vec4))?;
    let p = Params::new().uz(units)?.uz(d)?.uz(hw)?.uz(e_param)?;
    ctx.dispatch(&k, &[x, idx, out], &p, ctx.grid_1d(units as u64, 256)?)
}

/// Deterministic two-pass bucketed bitmap backward for [`gather_last_shared`] using
/// [`gather_last_shared_default_buckets`].
pub fn gather_last_shared_backward(
    ctx: &GpuContext,
    grad: &wgpu::Buffer,
    idx: &wgpu::Buffer,
    dims: (usize, usize, usize, usize),
    out: &wgpu::Buffer,
) -> Result<()> {
    let Some((r_buckets, direct, _bm_words, bm_bytes)) =
        gather_last_shared_default_buckets(ctx, dims.0, dims.2, dims.3)
    else {
        return gather_last_shared_backward_with_buckets(
            ctx,
            grad,
            idx,
            dims,
            out,
            GATHER_SHARED_DEFAULT_BUCKETS,
        );
    };
    gather_last_shared_backward_plan(ctx, grad, idx, dims, out, r_buckets, direct, bm_bytes)
}

/// Deterministic two-pass bucketed bitmap backward for [`gather_last_shared`] with explicit bucket cap
/// `max_buckets`: accumulates `out[b, c, idx[b, e]] += grad[b, c, e]` in strictly ascending `e` order
/// (bit-identical across runs and to serial CPU accumulation). Out-of-range `idx[b, e] >= hw` are skipped.
pub fn gather_last_shared_backward_with_buckets(
    ctx: &GpuContext,
    grad: &wgpu::Buffer,
    idx: &wgpu::Buffer,
    (b, d, hw, e): (usize, usize, usize, usize),
    out: &wgpu::Buffer,
    max_buckets: usize,
) -> Result<()> {
    let x_elems = prod(&[b, d, hw])?;
    let y_elems = prod(&[b, d, e])?;
    let idx_elems = prod(&[b, e])?;
    check_buf_elems(grad, y_elems, Elem::F32, "gather_last_shared_bwd grad")?;
    check_buf_elems(idx, idx_elems, Elem::U32, "gather_last_shared_bwd indices")?;
    check_buf_elems(out, x_elems, Elem::F32, "gather_last_shared_bwd output")?;
    if x_elems == 0 {
        return Ok(());
    }
    if e == 0 {
        ctx.clear(out, Elem::F32.buffer_bytes(x_elems)?);
        return Ok(());
    }
    let Some((r_buckets, direct, _bm_words, bm_bytes)) =
        gather_last_shared_buckets(ctx, b, hw, e, max_buckets)
    else {
        return Err(GpuError::Limit(format!(
            "gather_last_shared_bwd: bitmap for ({b}, {hw}, {e}) exceeds storage buffer limits"
        )));
    };
    gather_last_shared_backward_plan(ctx, grad, idx, (b, d, hw, e), out, r_buckets, direct, bm_bytes)
}

#[allow(clippy::too_many_arguments)]
fn gather_last_shared_backward_plan(
    ctx: &GpuContext,
    grad: &wgpu::Buffer,
    idx: &wgpu::Buffer,
    (b, d, hw, e): (usize, usize, usize, usize),
    out: &wgpu::Buffer,
    r_buckets: usize,
    direct: bool,
    bm_bytes: u64,
) -> Result<()> {
    let x_elems = prod(&[b, d, hw])?;
    let y_elems = prod(&[b, d, e])?;
    let idx_elems = prod(&[b, e])?;
    check_buf_elems(grad, y_elems, Elem::F32, "gather_last_shared_bwd grad")?;
    check_buf_elems(idx, idx_elems, Elem::U32, "gather_last_shared_bwd indices")?;
    check_buf_elems(out, x_elems, Elem::F32, "gather_last_shared_bwd output")?;
    if x_elems == 0 {
        return Ok(());
    }
    if e == 0 {
        ctx.clear(out, Elem::F32.buffer_bytes(x_elems)?);
        return Ok(());
    }
    limit_error_if!(
        x_elems.max(y_elems).max(idx_elems) > u32::MAX as usize,
        format!("gather_last_shared_bwd: shapes ({b}, {d}, {hw}, {e}) exceed u32 indexing")
    );
    let words4 = e.div_ceil(32).div_ceil(4);
    // Tile 4 channels per thread only in DIRECT (register-accumulated) mode where it eliminates
    // 4x bitmap reads without increasing DP cache pressure or slashing warp occupancy on hashed RMWs.
    let c4 = direct && d.is_multiple_of(4) && b.saturating_mul(d / 4).saturating_mul(r_buckets) >= 4096;
    let d_groups = if c4 { d / 4 } else { d };
    let invoc = prod(&[b, d_groups, r_buckets])?;
    limit_error_if!(
        invoc > u32::MAX as usize,
        format!("gather_last_shared_bwd: {invoc} invocations exceed u32 indexing")
    );

    let bm = ctx.alloc(bm_bytes.max(16))?;
    ctx.clear(bm.raw(), bm_bytes);
    if !direct {
        ctx.clear(out, Elem::F32.buffer_bytes(x_elems)?);
    }

    let r_mask = r_buckets - 1;
    let r_shift = r_buckets.trailing_zeros() as usize;

    let mark_k = ctx.kernel(&GATHER_LAST_SHARED_BWD_MARK, Spec::new().bool("DIRECT", direct))?;
    let mark_p = Params::new().uz(idx_elems)?.uz(e)?.uz(hw)?.uz(words4)?.uz(r_buckets)?.uz(r_mask)?;
    ctx.dispatch(&mark_k, &[idx, bm.raw()], &mark_p, ctx.grid_1d(idx_elems as u64, 256)?)?;

    let accum_k =
        ctx.kernel(&GATHER_LAST_SHARED_BWD_ACCUM, Spec::new().bool("DIRECT", direct).bool("C4", c4))?;
    let accum_p = Params::new()
        .uz(invoc)?
        .uz(d_groups)?
        .uz(hw)?
        .uz(e)?
        .uz(words4)?
        .uz(r_buckets)?
        .uz(r_mask)?
        .uz(r_shift)?;
    let idx_bind = if direct { ctx.dummy() } else { idx };
    ctx.dispatch(&accum_k, &[grad, idx_bind, bm.raw(), out], &accum_p, ctx.grid_1d(invoc as u64, 64)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::assert_no_const_nonfinite;
    use crate::pipeline::portable_wgsl;

    #[test]
    fn shared_gather_wgsl_is_portable_and_clean() {
        for vec4 in [false, true] {
            let s = portable_wgsl(&GATHER_LAST_SHARED, Spec::new().bool("VEC4", vec4));
            assert_no_const_nonfinite(&s, "gather_last_shared");
        }
        for direct in [false, true] {
            let sm = portable_wgsl(&GATHER_LAST_SHARED_BWD_MARK, Spec::new().bool("DIRECT", direct));
            assert_no_const_nonfinite(&sm, "gather_last_shared_bwd_mark");
            assert!(sm.contains("atomicOr"));
            assert!(!sm.contains("atomicCompareExchangeWeak"));
            for c4 in [false, true] {
                if c4 && !direct {
                    continue;
                }
                let sa = portable_wgsl(
                    &GATHER_LAST_SHARED_BWD_ACCUM,
                    Spec::new().bool("DIRECT", direct).bool("C4", c4),
                );
                assert_no_const_nonfinite(&sa, "gather_last_shared_bwd_accum");
                assert!(sa.contains("countTrailingZeros"));
                assert!(!sa.contains("atomic"));
            }
        }
    }
}
