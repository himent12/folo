//! Differentiable 4-edge 1-D linear (axis-aligned bilinear) feature sampling GPU kernels for FOLO v2
//! `LoopedFdrHead` (`fdr_edge_sample`):
//! - `fdr_edge_sample_fwd`: samples compressed box features `FEAT [B, C_e, H, W]` at the four predicted
//!   boundary midpoints `(clamp(x - d_l, 0, W-1), y)`, `(x, clamp(y - d_t, 0, H-1))`,
//!   `(clamp(x + d_r, 0, W-1), y)`, `(x, clamp(y + d_b, 0, H-1))` using `OFF [B, C_off, H, W]`
//!   (`C_off ∈ {4, 8}`, reading channels `0..4` scaled by `offset_scale`), writing
//!   `OUT [B, 4·C_e, H, W]` in `FEAT`'s dtype with `F32` interpolation arithmetic
//!   (3 storage buffers, zero subgroups, zero barriers, WebGPU-portable).
//! - `fdr_edge_sample_bwd`: `D_OFF` (`[B, C_off, H, W]` in `OFF`'s dtype, zeroing channels `4..8` when
//!   `C_off == 8`) from each sample's own two taps (4 storage buffers), then `D_FEAT` in `F32` or `F16` by
//!   gathering (`fdr_edge_feat_bwd` in [`super::fdr_refine`], 3 storage buffers). Both passes are free of
//!   atomics, barriers and subgroups.

use super::fdr_mhc::{check_aligned_storage_fit, check_u32_len};
use super::fdr_refine::{EdgeReach, fdr_edge_feat_bwd};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{
    WGSL_MAIN_1D, check_dtypes, check_storage_slots, emit_binds, prod, push_uz, scalar_io, spec_f16_flags,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

/// Kernel definition for `fdr_edge_sample_fwd`.
pub(super) static FDR_EDGE_SAMPLE_FWD: KernelDef =
    KernelDef::generated("fdr_edge_sample_fwd", &[R, R, RW], gen_fdr_edge_sample_fwd);

/// Kernel definition for `fdr_edge_sample_bwd`.
pub(super) static FDR_EDGE_SAMPLE_BWD: KernelDef =
    KernelDef::generated("fdr_edge_sample_bwd", &[R, R, R, RW], gen_fdr_edge_sample_bwd);

pub(super) const NAN_HELPERS: &str = "\
fn is_nan_f(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }\n\
fn qnan_f() -> f32 { let bits = 0x7fc00000u; return bitcast<f32>(bits); }\n";

const EDGE_COORD_DECODE: &str = "\
  let c_e = pu(1u); let h = pu(2u); let w = pu(3u); let c_off = pu(4u); let off_scale = pf(5u);\n\
  let hw = h * w; let p = i % hw; let bs = i / hw; let side = bs & 3u; let b = bs >> 2u;\n\
  let y = p / w; let x = p - y * w;\n\
  let off_idx = (b * c_off + side) * hw + p;\n\
  let d_in = ld_off(OFF[off_idx]); let d = d_in * off_scale;\n";

/// The two taps `(p0, w0)`, `(p1, w1)` of the sample at distance `d` from pixel `(x, y)` toward `side`.
pub(super) const EDGE_TAPS: &str = "\
  let horiz = (side == 0u || side == 2u);\n\
  let sign = select(1.0, -1.0, side < 2u);\n\
  let base_coord = select(f32(y), f32(x), horiz);\n\
  let lim_u = select(h - 1u, w - 1u, horiz);\n\
  let max_c = f32(lim_u);\n\
  let coord_raw = base_coord + sign * d;\n\
  let u = clamp(coord_raw, 0.0, max_c);\n\
  let c0 = min(u32(floor(u)), lim_u);\n\
  let c1 = min(c0 + 1u, lim_u);\n\
  let w1 = u - f32(c0); let w0 = 1.0 - w1;\n\
  let p0 = select(c0 * w + x, y * w + c0, horiz);\n\
  let p1 = select(c1 * w + x, y * w + c1, horiz);\n";

const EDGE_BASES: &str = "\
  let f_base = b * c_e * hw;\n\
  let o_base = (b * 4u + side) * c_e * hw + p;\n";

fn gen_fdr_edge_sample_fwd(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let feat_f16 = f16 && spec.get_bool("FEAT_F16");
    let off_f16 = f16 && spec.get_bool("OFF_F16");
    let io = format!(
        "{}{}",
        scalar_io("FE", "ld_feat", Some("st_feat"), feat_f16),
        scalar_io("OE", "ld_off", None, off_f16),
    );
    let binds = emit_binds(&[("FEAT", "FE"), ("OFF", "OE")], &[("OUT", "FE")]);
    format!(
        "{io}{NAN_HELPERS}{binds}{WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         {EDGE_COORD_DECODE}\
         \x20 if (is_nan_f(d)) {{\n\
         \x20   let o_base = (b * 4u + side) * c_e * hw + p; let qn = st_feat(qnan_f());\n\
         \x20   for (var c = 0u; c < c_e; c++) {{ OUT[o_base + c * hw] = qn; }}\n\
         \x20   return;\n\
         \x20 }}\n\
         {EDGE_TAPS}{EDGE_BASES}\
         \x20 for (var c = 0u; c < c_e; c++) {{\n\
         \x20   let fc = f_base + c * hw;\n\
         \x20   let v0 = ld_feat(FEAT[fc + p0]);\n\
         \x20   let val = select(fma(w1, ld_feat(FEAT[fc + p1]), w0 * v0), v0, w1 == 0.0);\n\
         \x20   OUT[o_base + c * hw] = st_feat(val);\n\
         \x20 }}\n\
         }}\n"
    )
}

fn gen_fdr_edge_sample_bwd(spec: &Spec) -> String {
    let f16 = spec.is_f16();
    let io = format!(
        "{}{}{}",
        scalar_io("FE", "ld_feat", None, f16 && spec.get_bool("FEAT_F16")),
        scalar_io("OE", "ld_off", Some("st_off"), f16 && spec.get_bool("OFF_F16")),
        scalar_io("GE", "ld_grad", None, f16 && spec.get_bool("GRAD_F16")),
    );
    let binds = emit_binds(&[("FEAT", "FE"), ("OFF", "OE"), ("GRAD_OUT", "GE")], &[("D_OFF", "OE")]);
    format!(
        "{io}{NAN_HELPERS}{binds}{WGSL_MAIN_1D}\
         \x20 let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         {EDGE_COORD_DECODE}\
         \x20 if (c_off == 8u) {{ D_OFF[(b * 8u + 4u + side) * hw + p] = st_off(0.0); }}\n\
         \x20 if (is_nan_f(d)) {{ D_OFF[off_idx] = st_off(qnan_f()); return; }}\n\
         {EDGE_TAPS}{EDGE_BASES}\
         \x20 if (!(coord_raw > 0.0 && coord_raw < max_c)) {{ D_OFF[off_idx] = st_off(0.0); return; }}\n\
         \x20 var acc = 0.0;\n\
         \x20 for (var c = 0u; c < c_e; c++) {{\n\
         \x20   let fc = f_base + c * hw;\n\
         \x20   acc = fma(ld_grad(GRAD_OUT[o_base + c * hw]), ld_feat(FEAT[fc + p1]) - ld_feat(FEAT[fc + p0]), acc);\n\
         \x20 }}\n\
         \x20 D_OFF[off_idx] = st_off(acc * sign * off_scale);\n\
         }}\n"
    )
}

pub(super) fn check_edge_dims(
    [b, c_e, h, w]: [usize; 4],
    c_off: usize,
    offset_scale: f32,
    op: &'static str,
) -> Result<(usize, usize, usize, usize, usize)> {
    shape_error_if!(c_off != 4 && c_off != 8, format!("{op}: c_off must be 4 or 8, got {c_off}"));
    shape_error_if!(
        !offset_scale.is_finite(),
        format!("{op}: offset_scale must be finite, got {offset_scale}")
    );
    let hw = prod(&[h, w])?;
    let pixels4 = prod(&[b, 4, hw])?;
    let feat_elems = prod(&[b, c_e, hw])?;
    let off_elems = prod(&[b, c_off, hw])?;
    let out_elems = prod(&[b, 4, c_e, hw])?;
    Ok((hw, pixels4, feat_elems, off_elems, out_elems))
}

/// Single-dispatch 4-edge 1-D linear feature sampling forward:
/// `FEAT [B, C_e, H, W]` + `OFF [B, C_off, H, W]` (`C_off ∈ {4, 8}`) -> `OUT [B, 4·C_e, H, W]`
/// in `feat_dtype` with `F32` interpolation arithmetic.
#[allow(clippy::too_many_arguments)]
pub fn fdr_edge_sample_fwd(
    ctx: &GpuContext,
    feat: &wgpu::Buffer,
    offsets: &wgpu::Buffer,
    out: &wgpu::Buffer,
    [b, c_e, h, w]: [usize; 4],
    c_off: usize,
    offset_scale: f32,
    feat_dtype: DType,
    off_dtype: DType,
) -> Result<()> {
    const OP: &str = "fdr_edge_sample_fwd";
    check_storage_slots(ctx, 3, OP)?;
    check_dtypes(ctx, &[feat_dtype, off_dtype], OP)?;
    let (_, pixels4, feat_elems, off_elems, out_elems) =
        check_edge_dims([b, c_e, h, w], c_off, offset_scale, OP)?;
    check_aligned_storage_fit(ctx, feat, feat_elems, feat_dtype, "fdr_edge_sample_fwd feat")?;
    check_aligned_storage_fit(ctx, offsets, off_elems, off_dtype, "fdr_edge_sample_fwd offsets")?;
    check_aligned_storage_fit(ctx, out, out_elems, feat_dtype, "fdr_edge_sample_fwd out")?;
    if out_elems == 0 {
        return Ok(());
    }
    check_u32_len(pixels4.max(feat_elems).max(off_elems).max(out_elems), OP)?;

    let spec = spec_f16_flags(
        Spec::new(),
        &[("FEAT_F16", feat_dtype == DType::F16), ("OFF_F16", off_dtype == DType::F16)],
    );
    let k = ctx.kernel(&FDR_EDGE_SAMPLE_FWD, spec)?;
    let p = push_uz(Params::new(), &[pixels4, c_e, h, w, c_off])?.f(offset_scale);
    ctx.dispatch(&k, &[feat, offsets, out], &p, ctx.grid_1d(pixels4 as u64, 256)?)
}

/// Backward for `fdr_edge_sample`: `d_off` (`[B, C_off, H, W]` in `off_dtype`, zeroing channels `4..8` when
/// `C_off == 8`) and `d_feat_f32` (`[B, C_e, H, W]` in `F32`), one dispatch each. [`fdr_edge_sample_bwd_as`]
/// writes the feature gradient in another dtype.
#[allow(clippy::too_many_arguments)]
pub fn fdr_edge_sample_bwd(
    ctx: &GpuContext,
    feat: &wgpu::Buffer,
    offsets: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_feat_f32: Option<&wgpu::Buffer>,
    d_off: Option<&wgpu::Buffer>,
    dims: [usize; 4],
    c_off: usize,
    offset_scale: f32,
    dtypes: [DType; 3],
) -> Result<()> {
    let d_feat = d_feat_f32.map(|buf| (buf, DType::F32));
    fdr_edge_sample_bwd_as(ctx, feat, offsets, grad_out, d_feat, d_off, dims, c_off, offset_scale, dtypes)
}

/// [`fdr_edge_sample_bwd`] writing the feature gradient straight in the dtype paired with its buffer.
#[allow(clippy::too_many_arguments)]
pub fn fdr_edge_sample_bwd_as(
    ctx: &GpuContext,
    feat: &wgpu::Buffer,
    offsets: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_feat: Option<(&wgpu::Buffer, DType)>,
    d_off: Option<&wgpu::Buffer>,
    [b, c_e, h, w]: [usize; 4],
    c_off: usize,
    offset_scale: f32,
    [feat_dtype, off_dtype, grad_dtype]: [DType; 3],
) -> Result<()> {
    const OP: &str = "fdr_edge_sample_bwd";
    check_storage_slots(ctx, 4, OP)?;
    check_dtypes(ctx, &[feat_dtype, off_dtype, grad_dtype], OP)?;
    let (_, pixels4, feat_elems, off_elems, out_elems) =
        check_edge_dims([b, c_e, h, w], c_off, offset_scale, OP)?;
    check_aligned_storage_fit(ctx, feat, feat_elems, feat_dtype, "fdr_edge_sample_bwd feat")?;
    check_aligned_storage_fit(ctx, offsets, off_elems, off_dtype, "fdr_edge_sample_bwd offsets")?;
    check_aligned_storage_fit(ctx, grad_out, out_elems, grad_dtype, "fdr_edge_sample_bwd grad_out")?;
    if let Some((df, dt)) = d_feat {
        check_dtypes(ctx, &[dt], OP)?;
        check_aligned_storage_fit(ctx, df, feat_elems, dt, "fdr_edge_sample_bwd d_feat")?;
    }
    if let Some(do_buf) = d_off {
        check_aligned_storage_fit(ctx, do_buf, off_elems, off_dtype, "fdr_edge_sample_bwd d_off")?;
    }
    super::check_no_rw_alias(
        &[Some(feat), Some(offsets), Some(grad_out)],
        &[d_feat.map(|d| d.0), d_off],
        OP,
    )?;
    if pixels4 == 0 {
        return Ok(());
    }
    if c_e == 0 {
        if let Some(do_buf) = d_off
            && off_elems > 0
        {
            ctx.clear(do_buf, off_dtype.bytes(off_elems));
        }
        return Ok(());
    }
    check_u32_len(pixels4.max(feat_elems).max(off_elems).max(out_elems), OP)?;

    if let Some(do_buf) = d_off {
        let spec = spec_f16_flags(
            Spec::new(),
            &[
                ("FEAT_F16", feat_dtype == DType::F16),
                ("OFF_F16", off_dtype == DType::F16),
                ("GRAD_F16", grad_dtype == DType::F16),
            ],
        );
        let k = ctx.kernel(&FDR_EDGE_SAMPLE_BWD, spec)?;
        let p = push_uz(Params::new(), &[pixels4, c_e, h, w, c_off])?.f(offset_scale);
        ctx.dispatch(&k, &[feat, offsets, grad_out, do_buf], &p, ctx.grid_1d(pixels4 as u64, 256)?)?;
    }
    if let Some((df, dt)) = d_feat {
        fdr_edge_feat_bwd(
            ctx,
            offsets,
            grad_out,
            (0, 4 * c_e),
            df,
            [b, c_e, h, w],
            c_off,
            offset_scale,
            EdgeReach::Any,
            [dt, off_dtype, grad_dtype],
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{assert_close_slice, assert_no_const_nonfinite};
    use crate::pipeline::portable_wgsl;
    use crate::tests::{ctx, f16_round, read_dtype, read_pod, upload_dtype, upload_pod};
    use folo_core::rng::Rng;

    #[test]
    fn fdr_edge_sample_wgsl_is_portable_and_clean() {
        for (ff, of) in [(false, false), (true, false), (false, true), (true, true)] {
            let s = spec_f16_flags(Spec::new(), &[("FEAT_F16", ff), ("OFF_F16", of)]);
            let wgsl = portable_wgsl(&FDR_EDGE_SAMPLE_FWD, s);
            assert!(!wgsl.contains("workgroupBarrier"), "unexpected barrier:\n{wgsl}");
            assert_eq!(wgsl.contains("enable f16"), ff || of);
            assert_no_const_nonfinite(&wgsl, "fdr_edge_sample_fwd");
        }
        for (ff, of, gf) in [(false, false, false), (true, false, true), (true, true, true)] {
            let s = spec_f16_flags(Spec::new(), &[("FEAT_F16", ff), ("OFF_F16", of), ("GRAD_F16", gf)]);
            let wgsl = portable_wgsl(&FDR_EDGE_SAMPLE_BWD, s);
            assert!(!wgsl.contains("workgroupBarrier"), "unexpected barrier:\n{wgsl}");
            assert_eq!(wgsl.contains("enable f16"), ff || of || gf);
            assert!(!wgsl.contains("atomic"), "unexpected atomics:\n{wgsl}");
            assert_no_const_nonfinite(&wgsl, "fdr_edge_sample_bwd");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_ref(
        feat: &[f32],
        off: &[f32],
        grad_out: &[f32],
        [b, c_e, h, w]: [usize; 4],
        c_off: usize,
        scale: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let hw = h * w;
        let mut out = vec![0.0f32; b * 4 * c_e * hw];
        let mut df = vec![0.0f64; b * c_e * hw];
        let mut doff = vec![0.0f32; b * c_off * hw];
        for bi in 0..b {
            for side in 0..4 {
                let horiz = side == 0 || side == 2;
                let sign = if side < 2 { -1.0f32 } else { 1.0f32 };
                let lim = if horiz { w - 1 } else { h - 1 };
                let max_c = lim as f32;
                for y in 0..h {
                    for x in 0..w {
                        let p = y * w + x;
                        let off_idx = (bi * c_off + side) * hw + p;
                        let d = off[off_idx] * scale;
                        let base_c = if horiz { x as f32 } else { y as f32 };
                        let raw = base_c + sign * d;
                        let u = raw.clamp(0.0, max_c);
                        let c0 = (u.floor() as usize).min(lim);
                        let c1 = (c0 + 1).min(lim);
                        let w1 = u - c0 as f32;
                        let w0 = 1.0 - w1;
                        let (p0, p1) =
                            if horiz { (y * w + c0, y * w + c1) } else { (c0 * w + x, c1 * w + x) };
                        let in_b = raw > 0.0 && raw < max_c;
                        let mut acc = 0.0f64;
                        for c in 0..c_e {
                            let fc = (bi * c_e + c) * hw;
                            let oi = ((bi * 4 + side) * c_e + c) * hw + p;
                            let v0 = feat[fc + p0];
                            let v1 = feat[fc + p1];
                            out[oi] = if w1 == 0.0 { v0 } else { w0 * v0 + w1 * v1 };
                            let g = grad_out[oi];
                            df[fc + p0] += f64::from(g * w0);
                            if w1 != 0.0 {
                                df[fc + p1] += f64::from(g * w1);
                            }
                            if in_b {
                                acc += f64::from(g) * f64::from(v1 - v0);
                            }
                        }
                        doff[off_idx] = if in_b { (acc * f64::from(sign * scale)) as f32 } else { 0.0 };
                    }
                }
            }
        }
        (out, df.into_iter().map(|v| v as f32).collect(), doff)
    }

    #[test]
    fn fdr_edge_sample_raw_kernels_match_cpu_f32_and_f16() {
        let Some(ctx) = ctx() else { return };
        if ctx.caps().max_storage_buffers < 4 {
            return;
        }
        let mut rng = Rng::seed(4401);
        for &(b, c_e, h, w, c_off, scale) in &[
            (2usize, 8usize, 6usize, 7usize, 4usize, 1.0f32),
            (2, 16, 5, 4, 8, 15.0),
            (1, 8, 1, 1, 4, 1.0),
            (1, 8, 1, 5, 4, 2.5),
        ] {
            let hw = h * w;
            let feat: Vec<f32> = (0..b * c_e * hw).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let off: Vec<f32> = (0..b * c_off * hw).map(|_| rng.uniform(-0.3, 1.4)).collect();
            let grad: Vec<f32> = (0..b * 4 * c_e * hw).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let (want_out, want_df, want_do) = cpu_ref(&feat, &off, &grad, [b, c_e, h, w], c_off, scale);

            let (fb, ob, gb) = (upload_pod(&ctx, &feat), upload_pod(&ctx, &off), upload_pod(&ctx, &grad));
            let out_b = ctx.alloc(DType::F32.bytes(want_out.len())).unwrap();
            let df_b = ctx.alloc(DType::F32.bytes(feat.len())).unwrap();
            let do_b = ctx.alloc(DType::F32.bytes(off.len())).unwrap();
            fdr_edge_sample_fwd(
                &ctx,
                fb.raw(),
                ob.raw(),
                out_b.raw(),
                [b, c_e, h, w],
                c_off,
                scale,
                DType::F32,
                DType::F32,
            )
            .unwrap();
            fdr_edge_sample_bwd(
                &ctx,
                fb.raw(),
                ob.raw(),
                gb.raw(),
                Some(df_b.raw()),
                Some(do_b.raw()),
                [b, c_e, h, w],
                c_off,
                scale,
                [DType::F32; 3],
            )
            .unwrap();
            assert_close_slice(&read_pod(&ctx, out_b.raw(), want_out.len()), &want_out, ..=1e-5, "edge fwd");
            assert_close_slice(&read_pod(&ctx, df_b.raw(), feat.len()), &want_df, ..=2e-5, "edge d_feat");
            assert_close_slice(&read_pod(&ctx, do_b.raw(), off.len()), &want_do, ..=2e-5, "edge d_off");

            if ctx.caps().shader_f16 && h > 1 {
                let (f16, o16, g16) = (f16_round(&feat), f16_round(&off), f16_round(&grad));
                let (w16_out, w16_df, w16_do) = cpu_ref(&f16, &o16, &g16, [b, c_e, h, w], c_off, scale);
                let (fb16, ob16, gb16) = (
                    upload_dtype(&ctx, &feat, DType::F16),
                    upload_dtype(&ctx, &off, DType::F16),
                    upload_dtype(&ctx, &grad, DType::F16),
                );
                let out16 = ctx.alloc(DType::F16.bytes(want_out.len())).unwrap();
                let do16 = ctx.alloc(DType::F16.bytes(off.len())).unwrap();
                let df16 = ctx.alloc(DType::F16.bytes(feat.len())).unwrap();
                fdr_edge_sample_fwd(
                    &ctx,
                    fb16.raw(),
                    ob16.raw(),
                    out16.raw(),
                    [b, c_e, h, w],
                    c_off,
                    scale,
                    DType::F16,
                    DType::F16,
                )
                .unwrap();
                let (reads, dims) = ([fb16.raw(), ob16.raw(), gb16.raw()], [b, c_e, h, w]);
                let ([f, o, g], dts) = (reads, [DType::F16; 3]);
                let native = Some((df16.raw(), DType::F16));
                fdr_edge_sample_bwd_as(&ctx, f, o, g, native, Some(do16.raw()), dims, c_off, scale, dts)
                    .unwrap();
                // `F16` operands with the `F32` feature gradient `fdr_edge_sample_bwd` promises.
                fdr_edge_sample_bwd(&ctx, f, o, g, Some(df_b.raw()), None, dims, c_off, scale, dts).unwrap();
                assert_close_slice(
                    &read_pod(&ctx, df_b.raw(), feat.len()),
                    &w16_df,
                    ..=2e-5,
                    "edge f16 operands, F32 d_feat",
                );
                let short =
                    fdr_edge_sample_bwd(&ctx, f, o, g, native.map(|d| d.0), None, dims, c_off, scale, dts);
                assert!(short.is_err(), "an F16-sized buffer cannot hold the F32 gradient");
                assert_close_slice(
                    &read_dtype(&ctx, out16.raw(), want_out.len(), DType::F16),
                    &w16_out,
                    ..=2e-3,
                    "edge f16 fwd",
                );
                assert_close_slice(
                    &read_dtype(&ctx, df16.raw(), feat.len(), DType::F16),
                    &w16_df,
                    ..=5e-3,
                    "edge f16 df",
                );
                assert_close_slice(
                    &read_dtype(&ctx, do16.raw(), off.len(), DType::F16),
                    &w16_do,
                    ..=5e-2,
                    "edge f16 do",
                );
            }
        }
    }
}
