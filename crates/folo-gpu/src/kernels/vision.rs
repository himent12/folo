//! Detector pre- and post-processing: letterboxing `u8` RGB images, fused packed-`u32` `u8 -> f32/f16` scaling
//! and RGB HWC -> CHW normalization, and decoding the detection head into compact above-threshold candidates.

pub mod adagn;
pub mod bilinear_pts;
pub mod cdn_loss;
pub mod fdr_dwfilm;
pub mod fdr_edge;
pub mod fdr_mhc;
pub mod fdr_refine;
pub mod fdr_train;
mod project;
mod readout;
pub mod rope_norm;
pub mod sparse_geo_bias;
mod weights;
pub mod ws_repconv;

pub use adagn::{AdagnAct, AdagnActConfig, AdagnFilmBuf, group_norm_film_act};
pub use bilinear_pts::{
    BILINEAR_PTS_DEFAULT_BUCKETS, bilinear_pts_bwd_buckets, bilinear_pts_bwd_coords,
    bilinear_pts_bwd_default_buckets, bilinear_pts_bwd_feat, bilinear_pts_bwd_feat_with_buckets,
    bilinear_pts_fwd,
};
pub use cdn_loss::{
    BufSlice, CdnBoxParams, CdnClsParams, sparse_cdn_box_bwd, sparse_cdn_box_fwd, sparse_cdn_cls_bwd,
    sparse_cdn_cls_fwd, sparse_cdn_decode_bwd, sparse_cdn_decode_fwd,
};
pub use fdr_dwfilm::{
    DWFILM_PACK_STRIDE, fdr_dwfilm_bwd, fdr_dwfilm_fwd, fdr_dwfilm_pack, fdr_dwfilm_part_elems,
};
pub use fdr_edge::{fdr_edge_sample_bwd, fdr_edge_sample_bwd_as, fdr_edge_sample_fwd};
pub use fdr_mhc::{
    SitesBaseMode, channel_scale_f32_gate, channel_scale_f32_gate_bwd, conv1x1_sites_add, fdr_summary,
};
pub use fdr_refine::{
    EdgeReach, FDR_MAX_EDGE_CHANNELS, fdr_edge_feat_bwd, fdr_edge_summary_bwd, fdr_edge_summary_fwd,
    fdr_half_sum,
};
pub(crate) use fdr_train::film_bwd_tiles;
pub use fdr_train::{fdr_film_silu_bwd, fdr_film_silu_fwd, fdr_summary_bwd};
pub(crate) use project::Projection;
pub use readout::motion_gains;
pub use rope_norm::{QkRmsNormRope2dConfig, qk_rmsnorm_rope2d};
pub use sparse_geo_bias::{
    SPARSE_GEO_BIAS_MAX_HEADS, SPARSE_GEO_BIAS_MAX_HIDDEN, sparse_geo_bias_bwd_boxes,
    sparse_geo_bias_bwd_param_splits, sparse_geo_bias_bwd_params, sparse_geo_bias_fwd,
};
pub use ws_repconv::{ws_repconv_fold_bwd, ws_repconv_fold_fwd};

use super::detect::{MAX_REG_MAX, common_prelude};
use super::{
    check_buf, check_storage_slots, emit_binds, prod, push_uz, wgsl_1d, wgsl_packed_f16_load,
    wgsl_packed_f16_word_main,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::gemm::check_dtype;
use crate::memory_budget::{AllocationKind, MemoryBudget, MemoryUsage};
use crate::pipeline::{Access, KernelDef, Params, Spec};
use crate::pool::GpuBuffer;

use Access::{Read as R, ReadWrite as RW};

/// Fails when a written buffer is also read, or written twice, by the same dispatch.
fn check_no_rw_alias(
    reads: &[Option<&wgpu::Buffer>],
    writes: &[Option<&wgpu::Buffer>],
    op: &'static str,
) -> Result<()> {
    for (i, w) in writes.iter().enumerate().filter(|(_, w)| w.is_some()) {
        shape_error_if!(
            reads.contains(w) || writes[i + 1..].contains(w),
            format!("{op}: an output buffer must not alias another operand")
        );
    }
    Ok(())
}

static LETTERBOX_PREFILTER: KernelDef =
    KernelDef::fixed("letterbox_prefilter", &[R, RW], include_str!("../shaders/letterbox_prefilter.wgsl"));
static COLOR_FEEDBACK: KernelDef =
    KernelDef::fixed("color_feedback", &[R, R, RW], include_str!("../shaders/color_feedback.wgsl"));
static FORECAST_MIDPOINT: KernelDef = KernelDef::generated("forecast_midpoint", &[R, R, RW], |spec| {
    if spec.get_bool("PACKED_HALF") {
        // Assign one complete output word to each thread. Independently addressed inputs can start on either
        // half of a word; reuse the cast helpers so denormals survive and ties round to nearest even.
        use super::strided::{FN_F16_DECODE, FN_F16_ENCODE};
        return format!(
            "{}{FN_F16_DECODE}{FN_F16_ENCODE}{}{}\
             fn average_at(j: u32) -> u32 {{ return f16bits_u32(bitcast<u32>((ld_a(pu(1u) + j) + ld_b(pu(2u) + j)) * 0.5)); }}\n{}",
            emit_binds(&[("A", "u32"), ("B", "u32")], &[("Y", "u32")]),
            wgsl_packed_f16_load("ld_a", "A"),
            wgsl_packed_f16_load("ld_b", "B"),
            wgsl_packed_f16_word_main(256, "pu(0u)", "average_at"),
        );
    }
    // Scale first only if adding might overflow. Equal minima survive on hardware with gradual F32 underflow.
    wgsl_1d(
        &[("A", "T"), ("B", "T")],
        &[("Y", "T")],
        "",
        "pu(0u)",
        "  let a = f32(A[pu(1u) + i]); let b = f32(B[pu(2u) + i]);\n\
         \x20 let large = max(abs(a), abs(b)) > bitcast<f32>(0x7effffffu);\n\
         \x20 let sum = select(a, a * 0.5, large) + select(b, b * 0.5, large);\n\
         \x20 Y[i] = select(sum * 0.5, sum, large);\n",
    )
});
static MOTION_FEEDBACK: KernelDef =
    KernelDef::generated("motion_feedback", &[R, R, RW], |_| readout::shader());
static LETTERBOX: KernelDef = KernelDef::generated("letterbox", &[R, R, RW], gen_letterbox);
static DETECT: KernelDef = KernelDef::generated("detect", &[R, R, R, RW, R], |spec| {
    format!(
        "{}{}{}{}",
        common_prelude(&detect_stats_prelude(spec)),
        super::detect::CLASS_CHOICE,
        include_str!("../shaders/detect.wgsl"),
        detect_dfl_emit_wgsl(spec, "BOX"),
    )
});
static U8_SCALE: KernelDef = KernelDef::generated("u8_to_float_scale", &[R, RW], gen_u8_scale);
static RGB8_CHW_NORM: KernelDef = KernelDef::generated("rgb8_hwc_to_chw_norm", &[R, RW], gen_rgb8_chw_norm);

fn gen_letterbox(spec: &Spec) -> String {
    let (y_ty, helper, limit, coords, pad_cond, pad_val, sample) = if spec.get_bool("VEC4") {
        (
            "vec4<T>",
            "fn sample_lane(x: u32, px: u32, rw: u32, tx: u32, ya: u32, yb: u32, wy: u32, iwy: u32, pad_v: f32, scale: f32) -> vec3<f32> {\n  if (x < px || x >= px + rw) { return vec3<f32>(pad_v); } return vec3<f32>(sample_bilinear(x - px, rw, tx, ya, yb, wy, iwy)) * scale;\n}\n",
            "(pu(0u) >> 2u) * pu(1u)",
            "let ow = pu(0u) >> 2u; let x = (i % ow) << 2u;",
            "x + 4u <= px || x >= px + rw",
            "vec4<T>(T(pad_v))",
            "  let c0 = sample_lane(x, px, rw, tx, ya, yb, wy, iwy, pad_v, scale); let c1 = sample_lane(x + 1u, px, rw, tx, ya, yb, wy, iwy, pad_v, scale);\n\
             \x20 let c2 = sample_lane(x + 2u, px, rw, tx, ya, yb, wy, iwy, pad_v, scale); let c3 = sample_lane(x + 3u, px, rw, tx, ya, yb, wy, iwy, pad_v, scale);\n\
             \x20 Y[base] = vec4<T>(vec4<f32>(c0.x, c1.x, c2.x, c3.x)); Y[base + plane] = vec4<T>(vec4<f32>(c0.y, c1.y, c2.y, c3.y)); Y[base + 2u * plane] = vec4<T>(vec4<f32>(c0.z, c1.z, c2.z, c3.z));\n",
        )
    } else {
        (
            "T",
            "",
            "pu(0u) * pu(1u)",
            "let ow = pu(0u); let x = i % ow;",
            "x < px || x >= px + rw",
            "T(pad_v)",
            "  let v = sample_bilinear(x - px, rw, tx, ya, yb, wy, iwy);\n  Y[base] = T(f32(v.x) * scale); Y[base + plane] = T(f32(v.y) * scale); Y[base + 2u * plane] = T(f32(v.z) * scale);\n",
        )
    };
    let body = format!(
        "  {coords} let oh = pu(1u); let plane = ow * oh; let y = i / ow; let base = pu(12u) + i; let scale = pf(11u); let pad_v = f32(pu(10u)) * scale;\n\
         \x20 let px = pu(4u); let py = pu(5u); let rw = pu(6u); let rh = pu(7u);\n\
         \x20 if (y < py || y >= py + rh || {pad_cond}) {{ let pv = {pad_val}; Y[base] = pv; Y[base + plane] = pv; Y[base + 2u * plane] = pv; return; }}\n\
         \x20 let dy = y - py; let tx = pu(13u); let ty = tx + 3u * rw; let ya = TAPS[ty + dy]; let yb = TAPS[ty + rh + dy]; let wy = TAPS[ty + 2u * rh + dy]; let iwy = 2048u - wy;\n{sample}"
    );
    format!(
        "{}{}",
        wgsl_1d(&[("SRC", "u32"), ("TAPS", "u32")], &[("Y", y_ty)], helper, limit, &body),
        include_str!("../shaders/letterbox.wgsl")
    )
}

fn gen_u8_scale(spec: &Spec) -> String {
    let (y_ty, lim, body) = if spec.get_bool("VEC4") {
        (
            "vec4<T>",
            "pu(0u)",
            "  let w = SRC[pu(2u) + i]; Y[pu(3u) + i] = vec4<T>(vec4<f32>(f32(w & 0xffu), f32((w >> 8u) & 0xffu), f32((w >> 16u) & 0xffu), f32(w >> 24u)) * pf(1u));\n",
        )
    } else if spec.get_bool("ALIGNED_SRC") {
        (
            "T",
            "pu(4u)",
            "  let base = i * 4u; let rem = pu(0u) - base; let w = SRC[pu(2u) + i]; let scale = pf(1u); let o = pu(3u) + base;\n\
            \x20 Y[o] = T(f32(w & 0xffu) * scale); if (rem > 1u) { Y[o + 1u] = T(f32((w >> 8u) & 0xffu) * scale); }\n\
            \x20 if (rem > 2u) { Y[o + 2u] = T(f32((w >> 16u) & 0xffu) * scale); } if (rem > 3u) { Y[o + 3u] = T(f32(w >> 24u) * scale); }\n",
        )
    } else {
        (
            "T",
            "pu(0u)",
            "  let byte_off = pu(2u) + i; Y[pu(3u) + i] = T(f32((SRC[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xffu) * pf(1u));\n",
        )
    };
    wgsl_1d(&[("SRC", "u32")], &[("Y", y_ty)], "", lim, body)
}

fn gen_rgb8_chw_norm(spec: &Spec) -> String {
    let (bias_decl, bias_add) =
        if spec.get_bool("BIAS") { (" let bias = pf(5u);", " + bias") } else { ("", "") };
    let (y_ty, helper, body) = if spec.get_bool("VEC4") {
        (
            "vec4<T>",
            "",
            format!(
                "  let plane4 = pu(1u); let img = i / plane4; let sw = pu(3u) + i * 3u; let w0 = SRC[sw]; let w1 = SRC[sw + 1u]; let w2 = SRC[sw + 2u]; let scale = pf(2u);{bias_decl}\n\
                 \x20 let ob = pu(4u) + img * 3u * plane4 + (i - img * plane4);\n\
                 \x20 Y[ob] = vec4<T>(vec4<f32>(f32(w0 & 0xffu), f32(w0 >> 24u), f32((w1 >> 16u) & 0xffu), f32((w2 >> 8u) & 0xffu)) * scale{bias_add});\n\
                 \x20 Y[ob + plane4] = vec4<T>(vec4<f32>(f32((w0 >> 8u) & 0xffu), f32(w1 & 0xffu), f32(w1 >> 24u), f32((w2 >> 16u) & 0xffu)) * scale{bias_add});\n\
                 \x20 Y[ob + 2u * plane4] = vec4<T>(vec4<f32>(f32((w0 >> 16u) & 0xffu), f32((w1 >> 8u) & 0xffu), f32(w2 & 0xffu), f32(w2 >> 24u)) * scale{bias_add});\n"
            ),
        )
    } else {
        (
            "T",
            "fn rgb_at(i: u32) -> vec3<u32> {\n  let wi = i >> 2u; let w0 = SRC[wi]; let s = (i & 3u) * 8u;\n\
             \x20 if (s == 0u) { return vec3<u32>(w0 & 0xffu, (w0 >> 8u) & 0xffu, (w0 >> 16u) & 0xffu); }\n\
             \x20 if (s == 8u) { return vec3<u32>((w0 >> 8u) & 0xffu, (w0 >> 16u) & 0xffu, w0 >> 24u); }\n\
             \x20 let w1 = SRC[wi + 1u]; if (s == 16u) { return vec3<u32>((w0 >> 16u) & 0xffu, w0 >> 24u, w1 & 0xffu); }\n\
             \x20 return vec3<u32>(w0 >> 24u, w1 & 0xffu, (w1 >> 8u) & 0xffu);\n}\n",
            format!(
                "  let hw = pu(1u); let img = i / hw; let rgb = rgb_at(pu(3u) + i * 3u); let scale = pf(2u);{bias_decl} let ob = pu(4u) + img * 3u * hw + (i - img * hw);\n\
                 \x20 Y[ob] = T(f32(rgb.x) * scale{bias_add}); Y[ob + hw] = T(f32(rgb.y) * scale{bias_add}); Y[ob + 2u * hw] = T(f32(rgb.z) * scale{bias_add});\n"
            ),
        )
    };
    wgsl_1d(&[("SRC", "u32")], &[("Y", y_ty)], helper, "pu(0u)", &body)
}

fn check_u32_end(off: usize, len: usize, msg: &str) -> Result<usize> {
    off.checked_add(len)
        .filter(|&e| e <= u32::MAX as usize)
        .ok_or_else(|| GpuError::Limit(format!("{msg} exceeds u32")))
}

/// Average contiguous views without materializing either lane.
pub(crate) fn forecast_midpoint(
    ctx: &GpuContext,
    inputs: [&wgpu::Buffer; 2],
    out: &wgpu::Buffer,
    n: usize,
    offsets: [usize; 2],
    dtype: DType,
) -> Result<()> {
    // Both variants use only u32 and f32. Binary16 storage is word-padded.
    let packed = dtype == DType::F16;
    let threads = if packed { n.div_ceil(2) } else { n };
    for (buf, offset) in inputs.into_iter().zip(offsets) {
        let end = check_u32_end(offset, n, "forecast midpoint input")?;
        check_buf(buf, end, dtype, "forecast midpoint input")?;
    }
    check_buf(out, n, dtype, "forecast midpoint output")?;
    let k = ctx.kernel(&FORECAST_MIDPOINT, Spec::new().bool("PACKED_HALF", packed))?;
    let p = push_uz(Params::new(), &[n, offsets[0], offsets[1], threads])?;
    ctx.dispatch(&k, &[inputs[0], inputs[1], out], &p, ctx.grid_1d(threads as u64, 256)?)
}

/// Correct one RGB forecast using the most recent NCHW context frames.
pub(crate) fn rgb_feedback<const MOTION: bool>(
    ctx: &GpuContext,
    raw: &wgpu::Buffer,
    history: &wgpu::Buffer,
    out: &wgpu::Buffer,
    [b, cc, h, w]: [usize; 4],
    [x_off, hist_off]: [usize; 2],
    dtype: DType,
) -> Result<()> {
    let def = if MOTION { &MOTION_FEEDBACK } else { &COLOR_FEEDBACK };
    check_dtype(ctx, dtype, def.name)?;
    shape_error_if!(
        b == 0 || h == 0 || w == 0 || cc < 3 || !cc.is_multiple_of(3),
        "RGB feedback: expected nonempty RGB history"
    );
    let hw = prod(&[h, w])?;
    let pixels = prod(&[b, hw])?;
    let n = prod(&[pixels, 3])?;
    let xe = check_u32_end(x_off, n, "RGB feedback: prediction range")?;
    let he = check_u32_end(hist_off, prod(&[pixels, cc])?, "RGB feedback: history range")?;
    check_buf(raw, xe, dtype, "RGB feedback prediction")?;
    check_buf(history, he, dtype, "RGB feedback history")?;
    check_buf(out, n, dtype, "RGB feedback output")?;
    let k = ctx.kernel(def, Spec::new().f16(dtype == DType::F16))?;
    let p = push_uz(Params::new(), &[pixels, hw, w, cc, x_off, hist_off])?;
    ctx.dispatch(&k, &[raw, history, out], &p, ctx.grid_1d(pixels as u64, if MOTION { 64 } else { 256 })?)
}

/// One image of [`letterbox_rgb8`]: canvas placement, resize taps, and prefilter factors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LetterboxDesc {
    /// Canvas `[width, height]`.
    pub out: [usize; 2],
    /// Source `[width, height]`, row-major RGB from `src_offset`.
    pub src: [usize; 2],
    /// Byte offset of the source image in its buffer.
    pub src_offset: usize,
    /// Top-left corner `[x, y]` of the resized image on the canvas.
    pub pad: [usize; 2],
    /// Resized `[width, height]`.
    pub resized: [usize; 2],
    /// Box-prefilter factors `[fx, fy]`.
    pub prefilter: [usize; 2],
    /// Grey level of the padding.
    pub pad_value: u8,
    /// Factor applied to every output value (`1 / 255` for network input).
    pub scale: f32,
    /// Element offset of this image's `[3, OH, OW]` block in the output.
    pub out_offset: usize,
    /// Word offset of this image's taps.
    pub taps: usize,
}

fn letterbox_two_pass_cells(
    budget: &MemoryBudget,
    fx: usize,
    fy: usize,
    pw: usize,
    ph: usize,
    rw: usize,
    rh: usize,
) -> Option<usize> {
    if (fx == 1 && fy == 1) || fx.saturating_mul(fy) < 4 {
        return None;
    }
    let cells = pw.checked_mul(ph)?;
    if cells > u32::MAX as usize || rw.saturating_mul(rh).saturating_mul(4) <= cells {
        return None;
    }
    let est = budget.estimate_headroom((cells as u64).checked_mul(4)?, AllocationKind::Storage);
    (est.fits && !est.needs_reclaim).then_some(cells)
}

/// Letterbox one image ([`LetterboxDesc`]) into `y` of `dtype`.
pub fn letterbox_rgb8(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    taps: &wgpu::Buffer,
    y: &wgpu::Buffer,
    d: &LetterboxDesc,
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "letterbox")?;
    let ([ow, oh], [sw, sh], [rw, rh], [fx, fy]) = (d.out, d.src, d.resized, d.prefilter);
    if [ow, oh, sw, sh, rw, rh, fx, fy].contains(&0)
        || d.pad[0].checked_add(rw).is_none_or(|e| e > ow)
        || d.pad[1].checked_add(rh).is_none_or(|e| e > oh)
    {
        return Err(shape_err(format!("letterbox: invalid geometry {d:?}")));
    }
    limit_error_if!(!prefilter_fits(fx, fy), format!("letterbox: a {fx}x{fy} prefilter block is too large"));
    let src_end = check_u32_end(d.src_offset, prod(&[sw, sh, 3])?, "letterbox: source range")?;
    let taps_len = rw
        .checked_add(rh)
        .and_then(|s| s.checked_mul(3))
        .ok_or_else(|| GpuError::Limit("letterbox: taps range exceeds u32".into()))?;
    let taps_words = check_u32_end(d.taps, taps_len, "letterbox: taps range")?;
    let n = prod(&[ow, oh])?;
    let out_end = check_u32_end(d.out_offset, prod(&[n, 3])?, "letterbox: output range")?;
    check_buf(src, src_end.div_ceil(4), DType::F32, "letterbox source")?;
    check_buf(taps, taps_words, DType::F32, "letterbox taps")?;
    check_buf(y, out_end, dtype, "letterbox output")?;
    let (prefilter, pw, ph) = (fx > 1 || fy > 1, sw.div_ceil(fx), sh.div_ceil(fy));
    let pre_cells = (prefilter && fx.saturating_mul(fy) >= 4)
        .then(|| {
            let budget = MemoryBudget::new(ctx.memory_limits(), MemoryUsage::from_pool(ctx.pool_stats()));
            letterbox_two_pass_cells(&budget, fx, fy, pw, ph, rw, rh)
        })
        .flatten();
    let pre_buf = if let Some(cells) = pre_cells
        && let Ok(buf) = ctx.alloc((cells as u64) * 4)
    {
        let kp = ctx.kernel(&LETTERBOX_PREFILTER, Spec::new())?;
        let pp = push_uz(Params::new(), &[cells, pw, sw, sh, fx, fy, d.src_offset])?;
        ctx.dispatch(&kp, &[src, buf.raw()], &pp, ctx.grid_1d(cells as u64, 256)?)?;
        Some(buf)
    } else {
        None
    };
    let use_two_pass = pre_buf.is_some();
    let vec4 = ow.is_multiple_of(4)
        && d.out_offset.is_multiple_of(4)
        && (use_two_pass || (!prefilter && rw == sw && rh == sh));
    let (sample_src, sample_w, sample_h, sample_src_off) = match &pre_buf {
        Some(buf) => (buf.raw(), pw, ph, 0usize),
        None => (src, sw, sh, d.src_offset),
    };
    let k = ctx.kernel(
        &LETTERBOX,
        Spec::new()
            .bool("PREFILTER", prefilter && !use_two_pass)
            .bool("PACKED_SRC", use_two_pass)
            .bool("VEC4", vec4)
            .f16(dtype == DType::F16),
    )?;
    let (out_off_param, threads) = if vec4 { (d.out_offset / 4, n / 4) } else { (d.out_offset, n) };
    let p = push_uz(Params::new(), &[ow, oh, sample_w, sample_h, d.pad[0], d.pad[1], rw, rh, fx, fy])?
        .u(d.pad_value as u32)
        .f(d.scale);
    let p = push_uz(p, &[out_off_param, d.taps, sample_src_off])?;
    ctx.dispatch(&k, &[sample_src, taps, y], &p, ctx.grid_1d(threads as u64, 256)?)
}

/// Whether the shader can sum and round an `fx x fy` prefilter block in u32: `255 · n + n / 2` for `n = fx · fy`.
pub fn prefilter_fits(fx: usize, fy: usize) -> bool {
    (fx as u64)
        .checked_mul(fy as u64)
        .and_then(|n| n.checked_mul(255)?.checked_add(n / 2))
        .is_some_and(|v| v <= u32::MAX as u64)
}

/// Words per candidate record of [`detect_candidates`] when `stats_mask == 0`.
pub const RECORD_WORDS: usize = 7;

/// Inline DFL side moments (`mean[4]`, `E[k^2][4]` = 8 words) bit for `STATS_MASK`.
pub const DETECT_STATS_MOMENTS: u32 = 1;
/// Inline DFL mean 4-side Shannon entropy (1 word) bit for `STATS_MASK`.
pub const DETECT_STATS_ENTROPY: u32 = 2;

/// Words per candidate record for `stats_mask` (`0` → `7`, moments → `+8`, entropy → `+1`).
#[inline]
pub const fn detect_record_words(stats_mask: u32) -> usize {
    RECORD_WORDS
        + if (stats_mask & DETECT_STATS_MOMENTS) != 0 { 8 } else { 0 }
        + if (stats_mask & DETECT_STATS_ENTROPY) != 0 { 1 } else { 0 }
}

pub(crate) fn detect_stats_prelude(spec: &Spec) -> String {
    let mask = spec.get_u32("STATS_MASK", 0);
    format!(
        "const HAS_MOMENTS: bool = {};\nconst HAS_ENT: bool = {};\nconst RECORD_WORDS: u32 = {}u;\n",
        (mask & DETECT_STATS_MOMENTS) != 0,
        (mask & DETECT_STATS_ENTROPY) != 0,
        detect_record_words(mask),
    )
}

/// Shared DFL box-decode + optional inline moments/entropy + atomic record emitter for `detect` and `sites_decode`.
pub(crate) fn detect_dfl_emit_wgsl(spec: &Spec, box_buf: &str) -> String {
    let r = spec.get_u32("R", 0);
    let dyn_u = format!("f32({box_buf}[base + k * stride]) - m");
    let (n_expr, v_decl, v0, vk, u_expr) = if r > 0 {
        ("R", "    var v: array<f32, R>;\n", "        v[0] = m;\n", "            v[k] = x;\n", "v[k] - m")
    } else {
        ("rm", "", "", "", dyn_u.as_str())
    };
    format!(
        "\nfn detect_dfl_emit(b: u32, col: u32, stride: u32, rm: u32, ax: f32, ay: f32, st: f32, anc: u32, best: u32, score_bits: u32, r: u32) {{\n\
         \x20   var d = array<f32, 4>(0.0, 0.0, 0.0, 0.0);\n\
         \x20   var m1 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);\n\
         \x20   var m2 = array<f32, 4>(0.0, 0.0, 0.0, 0.0);\n\
         \x20   var bad = array<bool, 4>(false, false, false, false);\n\
         \x20   var ent_sum = 0.0; var ent_bad = false;\n{v_decl}\
         \x20   for (var side = 0u; side < 4u; side++) {{\n\
         \x20       let base = (b * 4u + side) * {n_expr} * stride + col;\n\
         \x20       var m = f32({box_buf}[base]); var has_nan = is_nan_f(m);\n{v0}\
         \x20       for (var k = 1u; k < {n_expr}; k++) {{\n\
         \x20           let x = f32({box_buf}[base + k * stride]); has_nan = has_nan || is_nan_f(x);\n{vk}\
         \x20           m = max(m, x);\n\
         \x20       }}\n\
         \x20       if (has_nan || !is_finite_f(m)) {{ bad[side] = true; if (HAS_ENT) {{ ent_bad = true; }} continue; }}\n\
         \x20       var z = 0.0; var e = 0.0; var e2 = 0.0; var su = 0.0;\n\
         \x20       for (var k = 0u; k < {n_expr}; k++) {{\n\
         \x20           let u = {u_expr}; let p = fexp(u); z += p; let kf = f32(k);\n\
         \x20           e = fma(p, kf, e);\n\
         \x20           if (HAS_MOMENTS) {{ e2 = fma(p, kf * kf, e2); }}\n\
         \x20           if (HAS_ENT && p > 0.0) {{ su = fma(p, u, su); }}\n\
         \x20       }}\n\
         \x20       d[side] = e / z;\n\
         \x20       if (HAS_MOMENTS || HAS_ENT) {{\n\
         \x20           let inv_z = 1.0 / z;\n\
         \x20           if (HAS_MOMENTS) {{ m1[side] = e * inv_z; m2[side] = e2 * inv_z; }}\n\
         \x20           if (HAS_ENT) {{ let se = log_ge1(z) - su * inv_z; if (is_finite_f(se)) {{ ent_sum += max(se, 0.0); }} else {{ ent_bad = true; }} }}\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   atomicStore(&OUT[r], anc); atomicStore(&OUT[r + 1u], best); atomicStore(&OUT[r + 2u], score_bits);\n\
         \x20   atomicStore(&OUT[r + 3u], select(bitcast<u32>((ax - d[0]) * st), 0x7fc00000u, bad[0]));\n\
         \x20   atomicStore(&OUT[r + 4u], select(bitcast<u32>((ay - d[1]) * st), 0x7fc00000u, bad[1]));\n\
         \x20   atomicStore(&OUT[r + 5u], select(bitcast<u32>((ax + d[2]) * st), 0x7fc00000u, bad[2]));\n\
         \x20   atomicStore(&OUT[r + 6u], select(bitcast<u32>((ay + d[3]) * st), 0x7fc00000u, bad[3]));\n\
         \x20   if (HAS_MOMENTS) {{\n\
         \x20       for (var s = 0u; s < 4u; s++) {{\n\
         \x20           atomicStore(&OUT[r + 7u + s], select(bitcast<u32>(m1[s]), 0x7fc00000u, bad[s]));\n\
         \x20           atomicStore(&OUT[r + 11u + s], select(bitcast<u32>(m2[s]), 0x7fc00000u, bad[s]));\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   if (HAS_ENT) {{ atomicStore(&OUT[r + select(7u, 15u, HAS_MOMENTS)], select(bitcast<u32>(0.25 * ent_sum), 0x7fc00000u, ent_bad)); }}\n\
         }}\n"
    )
}

pub(crate) fn detect_stats_spec(rm: usize, stats_mask: u32, dtype: DType) -> Spec {
    let r_spec = if rm <= MAX_REG_MAX { rm as u32 } else { 0 };
    let s = Spec::new().f16(dtype == DType::F16).u32("R", r_spec);
    if stats_mask != 0 { s.u32("STATS_MASK", stats_mask) } else { s }
}

/// Decode `box_raw [B, 4·rm, A]`, `cls_raw [B, nc, A]`, and `anchors [3, A]` into `out [B, 1 + 7·A]`.
/// Clears `out` first.
#[allow(clippy::too_many_arguments)]
pub fn detect_candidates(
    ctx: &GpuContext,
    box_raw: &wgpu::Buffer,
    cls_raw: &wgpu::Buffer,
    anchors: &wgpu::Buffer,
    out: &wgpu::Buffer,
    batch: usize,
    anchors_n: usize,
    nc: usize,
    rm: usize,
    conf: f32,
    dtype: DType,
) -> Result<()> {
    detect_candidates_with_iou_stats(
        ctx, box_raw, cls_raw, None, anchors, out, batch, anchors_n, nc, rm, conf, 0.0, 0, dtype,
    )
}

/// Decode `box_raw [B, 4·rm, A]`, `cls_raw [B, nc, A]`, optional `iou_raw [B, 1, A]`, and `anchors [3, A]`
/// into `out [B, 1 + 7·A]`, fusing `iou_raw` with exponent `iou_alpha` in `0..=1` when `iou_raw.is_some()
/// && iou_alpha > 0.0`. Clears `out` first.
#[allow(clippy::too_many_arguments)]
pub fn detect_candidates_with_iou(
    ctx: &GpuContext,
    box_raw: &wgpu::Buffer,
    cls_raw: &wgpu::Buffer,
    iou_raw: Option<&wgpu::Buffer>,
    anchors: &wgpu::Buffer,
    out: &wgpu::Buffer,
    batch: usize,
    anchors_n: usize,
    nc: usize,
    rm: usize,
    conf: f32,
    iou_alpha: f32,
    dtype: DType,
) -> Result<()> {
    detect_candidates_with_iou_stats(
        ctx, box_raw, cls_raw, iou_raw, anchors, out, batch, anchors_n, nc, rm, conf, iou_alpha, 0, dtype,
    )
}

/// Like [`detect_candidates_with_iou`], packing optional inline DFL side moments (`DETECT_STATS_MOMENTS`)
/// and/or mean 4-side Shannon entropy (`DETECT_STATS_ENTROPY`) into each `detect_record_words(stats_mask)`-word
/// candidate record (`out [B, 1 + W·A]`) in the same pass with zero extra global reads. Clears `out` first.
#[allow(clippy::too_many_arguments)]
pub fn detect_candidates_with_iou_stats(
    ctx: &GpuContext,
    box_raw: &wgpu::Buffer,
    cls_raw: &wgpu::Buffer,
    iou_raw: Option<&wgpu::Buffer>,
    anchors: &wgpu::Buffer,
    out: &wgpu::Buffer,
    batch: usize,
    anchors_n: usize,
    nc: usize,
    rm: usize,
    conf: f32,
    iou_alpha: f32,
    stats_mask: u32,
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "detect_candidates")?;
    check_storage_slots(ctx, 5, "detect_candidates")?;
    shape_error_if!(anchors_n == 0 || nc == 0 || rm == 0, "detect_candidates: empty head");
    shape_error_if!(
        !iou_alpha.is_finite() || !(0.0..=1.0).contains(&iou_alpha),
        format!("detect_candidates: iou_alpha must be in 0..=1, got {iou_alpha}")
    );
    shape_error_if!(
        stats_mask > (DETECT_STATS_MOMENTS | DETECT_STATS_ENTROPY),
        format!("detect_candidates: invalid stats_mask {stats_mask}")
    );
    let rec_words = detect_record_words(stats_mask);
    let too_many = || shape_err("detect_candidates: too many anchors");
    let ba = batch.checked_mul(anchors_n).ok_or_else(too_many)?;
    let per_img = rec_words.checked_mul(anchors_n).and_then(|v| v.checked_add(1)).ok_or_else(too_many)?;
    let words = batch.checked_mul(per_img).ok_or_else(too_many)?;
    let box_ch = prod(&[4, rm])?;
    check_buf(box_raw, prod(&[ba, box_ch])?, dtype, "detect box_raw")?;
    check_buf(cls_raw, prod(&[ba, nc])?, dtype, "detect cls_raw")?;
    if let Some(iou) = iou_raw {
        check_buf(iou, ba, dtype, "detect iou_raw")?;
    }
    check_buf(anchors, prod(&[3, anchors_n])?, DType::F32, "detect anchors")?;
    check_buf(out, words, DType::F32, "detect output")?;
    limit_error_if!(
        (words as u64).max(prod(&[ba, nc.max(box_ch)])? as u64) > u32::MAX as u64,
        "detect_candidates: head too large".into()
    );
    if batch == 0 {
        return Ok(());
    }
    ctx.clear(out, 4 * words as u64);
    let has_iou = iou_raw.is_some() && iou_alpha > 0.0;
    let k = ctx.kernel(&DETECT, detect_stats_spec(rm, stats_mask, dtype))?;
    let p = push_uz(Params::new(), &[ba, anchors_n, nc, rm])?
        .f(conf)
        .f(if has_iou { iou_alpha } else { 0.0 })
        .u(u32::from(has_iou));
    ctx.dispatch(
        &k,
        &[box_raw, cls_raw, anchors, out, iou_raw.unwrap_or(cls_raw)],
        &p,
        ctx.grid_1d(ba as u64, 256)?,
    )
}

fn check_u8_io(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    y: &wgpu::Buffer,
    (src_off, out_off, len): (usize, usize, usize),
    dtype: DType,
    (op, src_lbl, out_lbl): (&'static str, &'static str, &'static str),
) -> Result<()> {
    check_dtype(ctx, dtype, op)?;
    let src_end = check_u32_end(src_off, len, src_lbl)?;
    let out_end = check_u32_end(out_off, len, out_lbl)?;
    check_buf(src, src_end.div_ceil(4), DType::F32, src_lbl)?;
    check_buf(y, out_end, dtype, out_lbl)
}

/// Converts `n` packed `u8` bytes from `src` (byte `src_offset`) into `y` (element `out_offset`) as `dtype`
/// multiplied by `scale`.
#[allow(clippy::too_many_arguments)]
pub fn u8_to_float_scale(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    y: &wgpu::Buffer,
    n: usize,
    src_offset: usize,
    out_offset: usize,
    scale: f32,
    dtype: DType,
) -> Result<()> {
    check_u8_io(
        ctx,
        src,
        y,
        (src_offset, out_offset, n),
        dtype,
        ("u8_to_float_scale", "u8_to_float_scale source", "u8_to_float_scale output"),
    )?;
    if n == 0 {
        return Ok(());
    }
    let half = dtype == DType::F16;
    let (spec, p, threads) =
        if src_offset.is_multiple_of(4) && out_offset.is_multiple_of(4) && n.is_multiple_of(4) {
            (
                Spec::new().bool("VEC4", true).f16(half),
                Params::new().uz(n / 4)?.f(scale).uz(src_offset / 4)?.uz(out_offset / 4)?,
                n / 4,
            )
        } else if src_offset.is_multiple_of(4) {
            let w = n.div_ceil(4);
            (
                Spec::new().bool("VEC4", false).bool("ALIGNED_SRC", true).f16(half),
                Params::new().uz(n)?.f(scale).uz(src_offset / 4)?.uz(out_offset)?.uz(w)?,
                w,
            )
        } else {
            (
                Spec::new().bool("VEC4", false).bool("ALIGNED_SRC", false).f16(half),
                Params::new().uz(n)?.f(scale).uz(src_offset)?.uz(out_offset)?,
                n,
            )
        };
    let k = ctx.kernel(&U8_SCALE, spec)?;
    ctx.dispatch(&k, &[src, y], &p, ctx.grid_1d(threads as u64, 256)?)
}

/// Converts `batch` interleaved RGB `u8` images `[batch, height, width, 3]` into planar `[batch, 3, height, width]`
/// of `dtype` multiplied by `scale`.
#[allow(clippy::too_many_arguments)]
pub fn rgb8_hwc_to_chw_norm(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    y: &wgpu::Buffer,
    batch: usize,
    height: usize,
    width: usize,
    src_offset: usize,
    out_offset: usize,
    scale: f32,
    dtype: DType,
) -> Result<()> {
    rgb8_hwc_to_chw_affine(ctx, src, y, batch, height, width, src_offset, out_offset, scale, 0.0, dtype)
}

/// Converts `batch` interleaved RGB `u8` images `[batch, height, width, 3]` into planar `[batch, 3, height, width]`
/// of `dtype` applying `f32(u8) * scale + bias` (specializing out the addition when `bias == 0.0`).
#[allow(clippy::too_many_arguments)]
pub fn rgb8_hwc_to_chw_affine(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    y: &wgpu::Buffer,
    batch: usize,
    height: usize,
    width: usize,
    src_offset: usize,
    out_offset: usize,
    scale: f32,
    bias: f32,
    dtype: DType,
) -> Result<()> {
    let (hw, pixels) = (prod(&[height, width])?, prod(&[batch, height, width])?);
    check_u8_io(
        ctx,
        src,
        y,
        (src_offset, out_offset, prod(&[pixels, 3])?),
        dtype,
        ("rgb8_hwc_to_chw_norm", "rgb8_hwc_to_chw_norm source", "rgb8_hwc_to_chw_norm output"),
    )?;
    if pixels == 0 {
        return Ok(());
    }
    let vec4 = hw.is_multiple_of(4) && src_offset.is_multiple_of(4) && out_offset.is_multiple_of(4);
    let has_bias = bias != 0.0;
    let q = if vec4 { 4 } else { 1 };
    let (threads, plane) = (pixels / q, hw / q);
    let mut spec = Spec::new().bool("VEC4", vec4);
    if has_bias {
        spec = spec.bool("BIAS", true);
    }
    let k = ctx.kernel(&RGB8_CHW_NORM, spec.f16(dtype == DType::F16))?;
    let mut p = Params::new().uz(threads)?.uz(plane)?.f(scale).uz(src_offset / q)?.uz(out_offset / q)?;
    if has_bias {
        p = p.f(bias);
    }
    ctx.dispatch(&k, &[src, y], &p, ctx.grid_1d(threads as u64, 256)?)
}

fn upload_and_convert(
    ctx: &GpuContext,
    bytes: &[u8],
    dtype: DType,
    convert: impl FnOnce(&wgpu::Buffer, &wgpu::Buffer) -> Result<()>,
) -> Result<GpuBuffer> {
    let out = ctx.alloc(dtype.bytes(bytes.len()).max(4))?;
    if !bytes.is_empty() {
        let (raw_u8, ()) = ctx.upload_with(bytes.len() as u64, |mut dst| dst.copy_from_slice(bytes))?;
        convert(raw_u8.raw(), out.raw())?;
    }
    Ok(out)
}

/// Uploads `bytes` via staging and converts them on the GPU with [`u8_to_float_scale`] into a pooled `dtype` buffer.
pub fn upload_u8_scaled(ctx: &GpuContext, bytes: &[u8], scale: f32, dtype: DType) -> Result<GpuBuffer> {
    check_dtype(ctx, dtype, "upload_u8_scaled")?;
    upload_and_convert(ctx, bytes, dtype, |raw, out| {
        u8_to_float_scale(ctx, raw, out, bytes.len(), 0, 0, scale, dtype)
    })
}

/// Uploads `batch` interleaved RGB `u8` images via staging and converts them on the GPU with [`rgb8_hwc_to_chw_norm`].
pub fn upload_rgb8_hwc_to_chw_norm(
    ctx: &GpuContext,
    rgb: &[u8],
    batch: usize,
    height: usize,
    width: usize,
    scale: f32,
    dtype: DType,
) -> Result<GpuBuffer> {
    check_dtype(ctx, dtype, "upload_rgb8_hwc_to_chw_norm")?;
    let expected = prod(&[batch, height, width, 3])?;
    shape_error_if!(
        rgb.len() != expected,
        format!(
            "upload_rgb8_hwc_to_chw_norm: got {} bytes for [{batch}, {height}, {width}, 3] (expected {expected})",
            rgb.len()
        )
    );
    upload_and_convert(ctx, rgb, dtype, |raw, out| {
        rgb8_hwc_to_chw_norm(ctx, raw, out, batch, height, width, 0, 0, scale, dtype)
    })
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[
    &LETTERBOX_PREFILTER,
    &LETTERBOX,
    &DETECT,
    &U8_SCALE,
    &RGB8_CHW_NORM,
    &COLOR_FEEDBACK,
    &MOTION_FEEDBACK,
    &FORECAST_MIDPOINT,
    &project::PROJECT,
    &adagn::ADAGN_ACT,
    &rope_norm::QK_RMSNORM_ROPE2D,
    &fdr_mhc::CHANNEL_SCALE_F32_GATE,
    &fdr_mhc::CHANNEL_SCALE_F32_GATE_BWD,
    &fdr_mhc::FDR_SUMMARY,
    &fdr_mhc::CONV1X1_SITES_ADD,
    &fdr_edge::FDR_EDGE_SAMPLE_FWD,
    &fdr_edge::FDR_EDGE_SAMPLE_BWD,
    &fdr_refine::FDR_EDGE_SUMMARY_FWD,
    &fdr_refine::FDR_EDGE_SUMMARY_BWD,
    &fdr_refine::FDR_EDGE_FEAT_BWD,
    &fdr_refine::FDR_HALF_SUM,
    &fdr_dwfilm::FDR_DWFILM_PACK,
    &fdr_dwfilm::FDR_DWFILM_FWD,
    &fdr_dwfilm::FDR_DWFILM_BWD,
    &fdr_dwfilm::FDR_DWFILM_REDUCE,
    &bilinear_pts::BILINEAR_PTS_FWD,
    &bilinear_pts::BILINEAR_PTS_BWD_COORDS,
    &bilinear_pts::BILINEAR_PTS_BWD_MARK,
    &bilinear_pts::BILINEAR_PTS_BWD_ACCUM,
    &sparse_geo_bias::SPARSE_GEO_BIAS_FWD,
    &sparse_geo_bias::SPARSE_GEO_BIAS_BWD_BOXES,
    &sparse_geo_bias::SPARSE_GEO_BIAS_BWD_PARAMS_PART,
    &sparse_geo_bias::SPARSE_GEO_BIAS_BWD_PARAMS_REDUCE,
    &cdn_loss::SPARSE_CDN_DECODE_FWD,
    &cdn_loss::SPARSE_CDN_DECODE_BWD,
    &cdn_loss::SPARSE_CDN_BOX_FWD,
    &cdn_loss::SPARSE_CDN_BOX_BWD,
    &cdn_loss::SPARSE_CDN_CLS_FWD,
    &cdn_loss::SPARSE_CDN_CLS_BWD,
    &cdn_loss::SPARSE_CDN_REDUCE_SUM,
    &fdr_train::FDR_SUMMARY_BWD,
    &fdr_train::FDR_FILM_SILU_FWD,
    &fdr_train::FDR_FILM_SILU_BWD_DX_PART,
    &fdr_train::FDR_FILM_SILU_BWD_REDUCE,
    &ws_repconv::WS_REPCONV_FOLD_FWD,
    &ws_repconv::WS_REPCONV_FOLD_BWD,
];

#[cfg(test)]
mod tests {
    use super::{letterbox_two_pass_cells, prefilter_fits};
    use crate::memory_budget::{MemoryBudget, MemoryLimits, MemoryUsage};
    use crate::pool::PoolStats;

    #[test]
    fn prefilter_guard_counts_the_rounding_term() {
        assert!(prefilter_fits(1, 1));
        assert!(prefilter_fits(4100, 4100));
        assert!((4101u64 * 4101 * 255) <= u32::MAX as u64);
        assert!(!prefilter_fits(4101, 4101));
        assert!(!prefilter_fits(usize::MAX, 2));
    }

    #[test]
    fn two_pass_letterbox_falls_back_under_memory_pressure_and_limits() {
        const MB: u64 = 1024 * 1024;
        let check = |max_buf, max_bind, ded, live, cached| {
            let b = MemoryBudget::new(
                MemoryLimits {
                    max_buffer_size: max_buf,
                    max_storage_buffer_binding_size: max_bind,
                    dedicated_bytes: ded,
                },
                MemoryUsage::from_pool(PoolStats {
                    live_bytes: live,
                    cached_bytes: cached,
                    allocated_bytes: live + cached,
                    ..Default::default()
                }),
            );
            letterbox_two_pass_cells(&b, 2, 2, 2048, 2048, 2048, 2048)
        };
        assert_eq!(check(64 * MB, 32 * MB, Some(100 * MB), 0, 0), Some(2048 * 2048));
        assert_eq!(check(64 * MB, 32 * MB, Some(100 * MB), 92 * MB, 0), None);
        assert_eq!(check(64 * MB, 32 * MB, Some(100 * MB), 50 * MB, 40 * MB), None);
        assert_eq!(check(64 * MB, 8 * MB, None, 0, 0), None);
        assert_eq!(check(8 * MB, 32 * MB, None, 0, 0), None);
    }

    #[test]
    fn detect_candidates_rejects_reg_max_overflow_when_batch_zero() {
        let Some(ctx) = crate::tests::ctx() else { return };
        if ctx.caps().max_storage_buffers < 5 {
            return;
        }
        let (d, dt) = (ctx.alloc(16).unwrap(), super::DType::F32);
        let r = d.raw();
        let res =
            super::detect_candidates_with_iou(&ctx, r, r, None, r, r, 0, 1, 1, usize::MAX, 0.25, 0.0, dt);
        assert!(matches!(res, Err(super::GpuError::Limit(_))), "expected Limit error, got {res:?}");
    }

    #[test]
    fn rgb8_chw_norm_bias_specialization_leaves_unbiased_wgsl_untouched() {
        for vec4 in [false, true] {
            let plain = super::gen_rgb8_chw_norm(&super::Spec::new().bool("VEC4", vec4));
            let bias_off =
                super::gen_rgb8_chw_norm(&super::Spec::new().bool("VEC4", vec4).bool("BIAS", false));
            let bias_on = super::gen_rgb8_chw_norm(&super::Spec::new().bool("VEC4", vec4).bool("BIAS", true));
            assert_eq!(plain, bias_off);
            assert!(!plain.contains("pf(5u)") && !plain.contains("bias"));
            assert!(bias_on.contains("let bias = pf(5u);") && bias_on.contains("* scale + bias"));
        }
    }
}
