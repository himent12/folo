//! Detector pre- and post-processing: letterboxing `u8` RGB images, fused packed-`u32` `u8 -> f32/f16` scaling
//! and RGB HWC -> CHW normalization, and decoding the detection head into compact above-threshold candidates.

use super::detect::{MAX_REG_MAX, common_prelude};
use super::{check_buf, prod};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::gemm::check_dtype;
use crate::memory_budget::{AllocationKind, MemoryBudget, MemoryUsage};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};
use crate::pool::GpuBuffer;

static LETTERBOX_PREFILTER: KernelDef = KernelDef {
    name: "letterbox_prefilter",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Static(include_str!("../shaders/letterbox_prefilter.wgsl")),
};
static LETTERBOX: KernelDef = KernelDef {
    name: "letterbox",
    storage: &[Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_letterbox),
};
static DETECT: KernelDef = KernelDef {
    name: "detect",
    storage: &[Access::Read, Access::Read, Access::Read, Access::ReadWrite, Access::Read],
    source: Source::Generated(|spec| {
        let extra = format!("const R_CAP: u32 = {}u;\n", spec.get_u32("R", 0).max(1));
        format!(
            "{}{}{}",
            common_prelude(&extra),
            super::detect::CLASS_CHOICE,
            include_str!("../shaders/detect.wgsl")
        )
    }),
};
static U8_SCALE: KernelDef = KernelDef {
    name: "u8_to_float_scale",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_u8_scale),
};
static RGB8_CHW_NORM: KernelDef = KernelDef {
    name: "rgb8_hwc_to_chw_norm",
    storage: &[Access::Read, Access::ReadWrite],
    source: Source::Generated(gen_rgb8_chw_norm),
};

fn wgsl_256_head(extra_bindings: &str, y_ty: &str, helper: &str, limit: &str, body: &str) -> String {
    format!(
        "@group(0) @binding(1) var<storage, read> SRC: array<u32>;\n{extra_bindings}\
         @group(0) @binding({}) var<storage, read_write> Y: array<{y_ty}>;\n{helper}\
         @compute @workgroup_size(256)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_index) lid: u32) {{\n\
         \x20 let i = linear_id(wid, nwg, lid, 256u);\n\
         \x20 if (i >= {limit}) {{ return; }}\n{body}}}\n",
        if extra_bindings.is_empty() { 2 } else { 3 }
    )
}

fn gen_letterbox(spec: &Spec) -> String {
    let vec4 = spec.get_bool("VEC4");
    let (y_ty, helper, limit, coords, pad_cond, pad_val, sample) = if vec4 {
        (
            "vec4<T>",
            "fn sample_lane(x: u32, px: u32, rw: u32, tx: u32, ya: u32, yb: u32, wy: u32, iwy: u32, pad_v: f32, scale: f32) -> vec3<f32> {\n\
             \x20 if (x < px || x >= px + rw) { return vec3<f32>(pad_v); }\n\
             \x20 return vec3<f32>(sample_bilinear(x - px, rw, tx, ya, yb, wy, iwy)) * scale;\n}\n",
            "(pu(0u) >> 2u) * pu(1u)",
            "let ow = pu(0u) >> 2u; let x = (i % ow) << 2u;",
            "x + 4u <= px || x >= px + rw",
            "vec4<T>(T(pad_v))",
            "  let c0 = sample_lane(x, px, rw, tx, ya, yb, wy, iwy, pad_v, scale);\n\
             \x20 let c1 = sample_lane(x + 1u, px, rw, tx, ya, yb, wy, iwy, pad_v, scale);\n\
             \x20 let c2 = sample_lane(x + 2u, px, rw, tx, ya, yb, wy, iwy, pad_v, scale);\n\
             \x20 let c3 = sample_lane(x + 3u, px, rw, tx, ya, yb, wy, iwy, pad_v, scale);\n\
             \x20 Y[base] = vec4<T>(vec4<f32>(c0.x, c1.x, c2.x, c3.x));\n\
             \x20 Y[base + plane] = vec4<T>(vec4<f32>(c0.y, c1.y, c2.y, c3.y));\n\
             \x20 Y[base + 2u * plane] = vec4<T>(vec4<f32>(c0.z, c1.z, c2.z, c3.z));\n",
        )
    } else {
        (
            "T",
            "",
            "pu(0u) * pu(1u)",
            "let ow = pu(0u); let x = i % ow;",
            "x < px || x >= px + rw",
            "T(pad_v)",
            "  let v = sample_bilinear(x - px, rw, tx, ya, yb, wy, iwy);\n\
             \x20 Y[base] = T(f32(v.x) * scale); Y[base + plane] = T(f32(v.y) * scale); Y[base + 2u * plane] = T(f32(v.z) * scale);\n",
        )
    };
    let body = format!(
        "  {coords} let oh = pu(1u); let plane = ow * oh; let y = i / ow; let base = pu(12u) + i;\n\
         \x20 let scale = pf(11u); let pad_v = f32(pu(10u)) * scale;\n\
         \x20 let px = pu(4u); let py = pu(5u); let rw = pu(6u); let rh = pu(7u);\n\
         \x20 if (y < py || y >= py + rh || {pad_cond}) {{\n\
         \x20   let pv = {pad_val}; Y[base] = pv; Y[base + plane] = pv; Y[base + 2u * plane] = pv; return;\n  }}\n\
         \x20 let dy = y - py; let tx = pu(13u); let ty = tx + 3u * rw;\n\
         \x20 let ya = TAPS[ty + dy]; let yb = TAPS[ty + rh + dy]; let wy = TAPS[ty + 2u * rh + dy]; let iwy = 2048u - wy;\n{sample}"
    );
    let head = wgsl_256_head(
        "@group(0) @binding(2) var<storage, read> TAPS: array<u32>;\n",
        y_ty,
        helper,
        limit,
        &body,
    );
    format!("{head}{}", include_str!("../shaders/letterbox.wgsl"))
}

fn gen_u8_scale(spec: &Spec) -> String {
    if spec.get_bool("VEC4") {
        wgsl_256_head(
            "",
            "vec4<T>",
            "",
            "pu(0u)",
            "  let w = SRC[pu(2u) + i];\n\
             \x20 Y[pu(3u) + i] = vec4<T>(vec4<f32>(f32(w & 0xffu), f32((w >> 8u) & 0xffu), f32((w >> 16u) & 0xffu), f32(w >> 24u)) * pf(1u));\n",
        )
    } else if spec.get_bool("ALIGNED_SRC") {
        wgsl_256_head(
            "",
            "T",
            "",
            "pu(4u)",
            "  let base = i * 4u; let rem = pu(0u) - base; let w = SRC[pu(2u) + i]; let scale = pf(1u); let o = pu(3u) + base;\n\
             \x20 Y[o] = T(f32(w & 0xffu) * scale);\n\
             \x20 if (rem > 1u) { Y[o + 1u] = T(f32((w >> 8u) & 0xffu) * scale); }\n\
             \x20 if (rem > 2u) { Y[o + 2u] = T(f32((w >> 16u) & 0xffu) * scale); }\n\
             \x20 if (rem > 3u) { Y[o + 3u] = T(f32(w >> 24u) * scale); }\n",
        )
    } else {
        wgsl_256_head(
            "",
            "T",
            "",
            "pu(0u)",
            "  let byte_off = pu(2u) + i;\n\
             \x20 let b = (SRC[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xffu;\n\
             \x20 Y[pu(3u) + i] = T(f32(b) * pf(1u));\n",
        )
    }
}

fn gen_rgb8_chw_norm(spec: &Spec) -> String {
    if spec.get_bool("VEC4") {
        wgsl_256_head(
            "",
            "vec4<T>",
            "",
            "pu(0u)",
            "  let plane4 = pu(1u); let img = i / plane4; let p4 = i - img * plane4;\n\
             \x20 let sw = pu(3u) + i * 3u; let w0 = SRC[sw]; let w1 = SRC[sw + 1u]; let w2 = SRC[sw + 2u]; let scale = pf(2u);\n\
             \x20 let r = vec4<f32>(f32(w0 & 0xffu), f32(w0 >> 24u), f32((w1 >> 16u) & 0xffu), f32((w2 >> 8u) & 0xffu)) * scale;\n\
             \x20 let g = vec4<f32>(f32((w0 >> 8u) & 0xffu), f32(w1 & 0xffu), f32(w1 >> 24u), f32((w2 >> 16u) & 0xffu)) * scale;\n\
             \x20 let b = vec4<f32>(f32((w0 >> 16u) & 0xffu), f32((w1 >> 8u) & 0xffu), f32(w2 & 0xffu), f32(w2 >> 24u)) * scale;\n\
             \x20 let ob = pu(4u) + img * 3u * plane4 + p4;\n\
             \x20 Y[ob] = vec4<T>(r); Y[ob + plane4] = vec4<T>(g); Y[ob + 2u * plane4] = vec4<T>(b);\n",
        )
    } else {
        wgsl_256_head(
            "",
            "T",
            "fn rgb_at(i: u32) -> vec3<u32> {\n\
             \x20 let wi = i >> 2u; let w0 = SRC[wi]; let s = (i & 3u) * 8u;\n\
             \x20 if (s == 0u) { return vec3<u32>(w0 & 0xffu, (w0 >> 8u) & 0xffu, (w0 >> 16u) & 0xffu); }\n\
             \x20 if (s == 8u) { return vec3<u32>((w0 >> 8u) & 0xffu, (w0 >> 16u) & 0xffu, w0 >> 24u); }\n\
             \x20 let w1 = SRC[wi + 1u];\n\
             \x20 if (s == 16u) { return vec3<u32>((w0 >> 16u) & 0xffu, w0 >> 24u, w1 & 0xffu); }\n\
             \x20 return vec3<u32>(w0 >> 24u, w1 & 0xffu, (w1 >> 8u) & 0xffu);\n}\n",
            "pu(0u)",
            "  let hw = pu(1u); let img = i / hw; let p = i - img * hw;\n\
             \x20 let rgb = rgb_at(pu(3u) + i * 3u); let scale = pf(2u); let ob = pu(4u) + img * 3u * hw + p;\n\
             \x20 Y[ob] = T(f32(rgb.x) * scale); Y[ob + hw] = T(f32(rgb.y) * scale); Y[ob + 2u * hw] = T(f32(rgb.z) * scale);\n",
        )
    }
}

fn check_u32_end(off: usize, len: usize, msg: &str) -> Result<usize> {
    off.checked_add(len)
        .filter(|&e| e <= u32::MAX as usize)
        .ok_or_else(|| GpuError::Limit(format!("{msg} exceeds u32")))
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
    if !prefilter_fits(fx, fy) {
        return Err(GpuError::Limit(format!("letterbox: a {fx}x{fy} prefilter block is too large")));
    }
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
        let pp = Params::new().uz(cells)?.uz(pw)?.uz(sw)?.uz(sh)?.uz(fx)?.uz(fy)?.uz(d.src_offset)?;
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
    let mut p = Params::new();
    for v in [ow, oh, sample_w, sample_h, d.pad[0], d.pad[1], rw, rh, fx, fy] {
        p = p.uz(v)?;
    }
    p = p.u(d.pad_value as u32).f(d.scale).uz(out_off_param)?.uz(d.taps)?.uz(sample_src_off)?;
    ctx.dispatch(&k, &[sample_src, taps, y], &p, ctx.grid_1d(threads as u64, 256)?)
}

/// Whether the shader can sum and round an `fx x fy` prefilter block in u32: `255 · n + n / 2` for `n = fx · fy`.
pub fn prefilter_fits(fx: usize, fy: usize) -> bool {
    (fx as u64)
        .checked_mul(fy as u64)
        .and_then(|n| n.checked_mul(255)?.checked_add(n / 2))
        .is_some_and(|v| v <= u32::MAX as u64)
}

/// Words per candidate record of [`detect_candidates`].
pub const RECORD_WORDS: usize = 7;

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
    detect_candidates_with_iou(
        ctx, box_raw, cls_raw, None, anchors, out, batch, anchors_n, nc, rm, conf, 0.0, dtype,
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
    check_dtype(ctx, dtype, "detect_candidates")?;
    if ctx.caps().max_storage_buffers < 5 {
        return Err(GpuError::Limit("detect_candidates requires at least 5 storage buffers".into()));
    }
    if anchors_n == 0 || nc == 0 || rm == 0 {
        return Err(shape_err("detect_candidates: empty head"));
    }
    if !iou_alpha.is_finite() || !(0.0..=1.0).contains(&iou_alpha) {
        return Err(shape_err(format!("detect_candidates: iou_alpha must be in 0..=1, got {iou_alpha}")));
    }
    let ba = batch.checked_mul(anchors_n).ok_or_else(|| shape_err("detect_candidates: too many anchors"))?;
    let words = batch
        .checked_mul(
            1usize
                .checked_add(
                    RECORD_WORDS
                        .checked_mul(anchors_n)
                        .ok_or_else(|| shape_err("detect_candidates: too many anchors"))?,
                )
                .ok_or_else(|| shape_err("detect_candidates: too many anchors"))?,
        )
        .ok_or_else(|| shape_err("detect_candidates: too many anchors"))?;
    let box_ch = prod(&[4, rm])?;
    check_buf(box_raw, prod(&[ba, box_ch])?, dtype, "detect box_raw")?;
    check_buf(cls_raw, prod(&[ba, nc])?, dtype, "detect cls_raw")?;
    if let Some(iou) = iou_raw {
        check_buf(iou, ba, dtype, "detect iou_raw")?;
    }
    check_buf(anchors, prod(&[3, anchors_n])?, DType::F32, "detect anchors")?;
    check_buf(out, words, DType::F32, "detect output")?;
    let max_in = prod(&[ba, nc.max(box_ch)])?;
    if (words as u64).max(max_in as u64) > u32::MAX as u64 {
        return Err(GpuError::Limit("detect_candidates: head too large".into()));
    }
    if batch == 0 {
        return Ok(());
    }
    ctx.clear(out, 4 * words as u64);
    let has_iou = iou_raw.is_some() && iou_alpha > 0.0;
    let iou_buf = iou_raw.unwrap_or(cls_raw);
    let r_spec = if rm <= MAX_REG_MAX { rm as u32 } else { 0 };
    let k = ctx.kernel(&DETECT, Spec::new().f16(dtype == DType::F16).u32("R", r_spec))?;
    let p = Params::new()
        .uz(ba)?
        .uz(anchors_n)?
        .uz(nc)?
        .uz(rm)?
        .f(conf)
        .f(if has_iou { iou_alpha } else { 0.0 })
        .u(u32::from(has_iou));
    ctx.dispatch(&k, &[box_raw, cls_raw, anchors, out, iou_buf], &p, ctx.grid_1d(ba as u64, 256)?)
}

fn check_u8_io(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    y: &wgpu::Buffer,
    (src_off, out_off, len): (usize, usize, usize),
    dtype: DType,
    op: &'static str,
) -> Result<()> {
    check_dtype(ctx, dtype, op)?;
    let src_end = check_u32_end(src_off, len, &format!("{op}: source range"))?;
    let out_end = check_u32_end(out_off, len, &format!("{op}: output range"))?;
    check_buf(src, src_end.div_ceil(4), DType::F32, &format!("{op} source"))?;
    check_buf(y, out_end, dtype, &format!("{op} output"))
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
    check_u8_io(ctx, src, y, (src_offset, out_offset, n), dtype, "u8_to_float_scale")?;
    if n == 0 {
        return Ok(());
    }
    let half = dtype == DType::F16;
    let (spec, p, threads) =
        if src_offset.is_multiple_of(4) && out_offset.is_multiple_of(4) && n.is_multiple_of(4) {
            let u = n / 4;
            (
                Spec::new().bool("VEC4", true).f16(half),
                Params::new().uz(u)?.f(scale).uz(src_offset / 4)?.uz(out_offset / 4)?,
                u,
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
    let hw = prod(&[height, width])?;
    let pixels = prod(&[batch, hw])?;
    check_u8_io(ctx, src, y, (src_offset, out_offset, prod(&[pixels, 3])?), dtype, "rgb8_hwc_to_chw_norm")?;
    if pixels == 0 {
        return Ok(());
    }
    let vec4 = hw.is_multiple_of(4) && src_offset.is_multiple_of(4) && out_offset.is_multiple_of(4);
    let q = if vec4 { 4 } else { 1 };
    let (threads, plane) = (pixels / q, hw / q);
    let k = ctx.kernel(&RGB8_CHW_NORM, Spec::new().bool("VEC4", vec4).f16(dtype == DType::F16))?;
    let p = Params::new().uz(threads)?.uz(plane)?.f(scale).uz(src_offset / q)?.uz(out_offset / q)?;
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
    if rgb.len() != expected {
        return Err(shape_err(format!(
            "upload_rgb8_hwc_to_chw_norm: got {} bytes for [{batch}, {height}, {width}, 3] (expected {expected})",
            rgb.len()
        )));
    }
    upload_and_convert(ctx, rgb, dtype, |raw, out| {
        rgb8_hwc_to_chw_norm(ctx, raw, out, batch, height, width, 0, 0, scale, dtype)
    })
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] =
    &[&LETTERBOX_PREFILTER, &LETTERBOX, &DETECT, &U8_SCALE, &RGB8_CHW_NORM];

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
        let dummy = ctx.alloc(16).unwrap();
        let res = super::detect_candidates_with_iou(
            &ctx,
            dummy.raw(),
            dummy.raw(),
            None,
            dummy.raw(),
            dummy.raw(),
            0,
            1,
            1,
            usize::MAX,
            0.25,
            0.0,
            super::DType::F32,
        );
        assert!(matches!(res, Err(super::GpuError::Limit(_))), "expected Limit error, got {res:?}");
    }
}
