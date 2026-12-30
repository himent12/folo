//! Split-K for implicit-GEMM convs: splits long-`K` layers with few output tiles into chunks writing f32 partial
//! slabs, then [`SPLIT_FINISH`] / [`SPLIT_FINISH_RES`] / [`UP2X_SPLIT_FINISH`] sums the slabs and applies bias,
//! optional residual, and activation.

use std::fmt::Write as _;

use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm_cat::CAT_WORD;
use crate::kernels::{UNARY_FN, WGSL_MAIN_1D, emit_binds, prod};
use crate::pipeline::{Access, Kernel, KernelDef, Params, Spec};
use crate::{DType, UnaryOp};

const TARGET_GROUPS: usize = 480;
const MIN_GROUPS: usize = 320;
const MIN_CHUNK_TILES: usize = 9;
const MAX_SPLITS: usize = 8;
const MAX_PARTIAL_ELEMS: usize = 16 << 20;
/// Minimum output volume worth paying a second `conv_split_finish` reduction pass for on tensor-core (`bk = 32`)
/// or moderately occupied layers; regular (`bk <= 16`) non-tensor-core convs still enable split-K on smaller
/// outputs when severely under-occupied with a long reduction loop (`groups <= SMALL_OUT_MAX_GROUPS &&
/// k_tiles >= SMALL_OUT_MIN_K_TILES`, e.g. 64×64 P4/P5 `3×3` convs).
const MIN_SPLIT_OUT_ELEMS: usize = 8_000;
const SMALL_OUT_MIN_ELEMS: usize = 128;
const SMALL_OUT_MAX_GROUPS: usize = 32;
const SMALL_OUT_MIN_K_TILES: usize = 36;

/// Optional extra inputs / output mode carried through [`run_conv_split`].
#[derive(Clone, Copy)]
pub(crate) enum ConvExtra<'a> {
    None,
    Sites(&'a wgpu::Buffer),
    Residual(&'a wgpu::Buffer),
    Cat { rest: [&'a wgpu::Buffer; 3], parts: u32, table: [u32; 12] },
    Up2x { h: usize, w: usize },
}

impl ConvExtra<'_> {
    /// Applies the extra mode's spec switch and selects the matching kernel def from `[base, sites, res, cat]`.
    pub(crate) fn apply(
        self,
        spec: Spec,
        split: bool,
        [base, sites, res, cat]: [&'static KernelDef; 4],
    ) -> (Spec, &'static KernelDef) {
        match self {
            ConvExtra::Sites(_) => (spec.bool("SITES", true), sites),
            ConvExtra::Residual(_) if !split => (spec.bool("HAS_RESIDUAL", true), res),
            ConvExtra::Cat { parts, .. } => (spec.u32("CAT", parts), cat),
            ConvExtra::Up2x { .. } => (spec.bool("UP2X", true), base),
            ConvExtra::None | ConvExtra::Residual(_) => (spec, base),
        }
    }
}

/// `(splits, chunk)` for an implicit-GEMM conv using [`MIN_CHUNK_TILES`].
pub(crate) fn plan(
    bk: usize,
    k: usize,
    tiles: usize,
    batch: usize,
    out_elems: usize,
    want: Option<usize>,
) -> (usize, usize) {
    let k_tiles = k.div_ceil(bk);
    let groups = tiles.saturating_mul(batch);
    let cap = MAX_SPLITS.min(k_tiles).min(MAX_PARTIAL_ELEMS / out_elems.max(1)).min(65535 / batch.max(1));
    let small_out_skip = out_elems < MIN_SPLIT_OUT_ELEMS
        && !(bk <= 16
            && out_elems >= SMALL_OUT_MIN_ELEMS
            && groups <= SMALL_OUT_MAX_GROUPS
            && k_tiles >= SMALL_OUT_MIN_K_TILES);
    let splits = match want {
        Some(s) => s.min(cap),
        None if groups >= MIN_GROUPS || small_out_skip => 1,
        None => TARGET_GROUPS.div_ceil(groups.max(1)).min(k_tiles / MIN_CHUNK_TILES).min(cap),
    }
    .max(1);
    if splits == 1 {
        return (1, k);
    }
    let chunk = k_tiles.div_ceil(splits) * bk;
    (k.div_ceil(chunk), chunk)
}

fn gen_split_finish(spec: &Spec) -> String {
    let (splits, vec, has_res) = (spec.get_u32("S", 2), spec.get_bool("VEC"), spec.get_bool("HAS_RESIDUAL"));
    let (pt, yt, wide, out) = if vec {
        ("vec4<f32>", "vec4<T>", 4, "Y[i] = vec4<T>(unary4(ACT, v, pf(4u)));")
    } else {
        ("f32", "T", 1, "Y[i] = T(unary1(ACT, v, pf(4u)));")
    };
    let res_bind = if has_res {
        format!("@group(0) @binding(4) var<storage, read> RES: array<{yt}>;\n")
    } else {
        String::new()
    };
    let res_add = if has_res { format!("  v += {pt}(RES[i]);\n") } else { String::new() };
    let mut s = format!(
        "{UNARY_FN}{}{res_bind}{WGSL_MAIN_1D}  let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n  let slab = pu(1u); var v = PART[i];\n",
        emit_binds(&[("PART", pt), ("BIAS", "T")], &[("Y", yt)]),
    );
    for k in 1..splits {
        let _ = writeln!(s, "  v += PART[i + {k}u * slab];");
    }
    let _ = writeln!(
        s,
        "  if (HAS_BIAS) {{ v += {pt}(f32(BIAS[((i * {wide}u) / pu(2u)) % pu(3u)])); }}\n{res_add}  {out}\n}}"
    );
    s
}

fn gen_up2x_split_finish(spec: &Spec) -> String {
    let splits = spec.get_u32("S", 2);
    let mut s = format!(
        "{}{WGSL_MAIN_1D}  let i = linear_id(wid, nwg, lid, 256u); if (i >= pu(0u)) {{ return; }}\n\
         \x20 let slab = pu(0u); let h = pu(1u); let w = pu(2u); let cout = pu(3u);\n\
         \x20 let w2 = w * 2u; let h2 = h * 2u; let hw = h * w;\n\
         \x20 let ox = i % w2; var t = i / w2; let oy = t % h2; t = t / h2;\n\
         \x20 let co = t % cout; let b = t / cout;\n\
         \x20 let q = ((oy & 1u) << 1u) | (ox & 1u);\n\
         \x20 let base = ((b * 4u + q) * cout + co) * hw + (oy >> 1u) * w + (ox >> 1u);\n\
         \x20 var v = PART[base];\n",
        emit_binds(&[("PART", "f32"), ("BIAS", "T")], &[("Y", "T")]),
    );
    for k in 1..splits {
        let _ = writeln!(s, "  v += PART[base + {k}u * slab];");
    }
    s.push_str("  if (HAS_BIAS) { v += f32(BIAS[co]); }\n  Y[i] = T(v);\n}\n");
    s
}

pub(super) fn finish_fits(spec: &Spec) -> bool {
    (1..=MAX_SPLITS).contains(&(spec.get_u32("S", 2) as usize))
}

pub(super) static SPLIT_FINISH: KernelDef = KernelDef::generated(
    "conv_split_finish",
    &[Access::Read, Access::Read, Access::ReadWrite],
    gen_split_finish,
);

pub(super) static SPLIT_FINISH_RES: KernelDef = KernelDef::generated(
    "conv_split_finish_res",
    &[Access::Read, Access::Read, Access::ReadWrite, Access::Read],
    gen_split_finish,
);

pub(super) static UP2X_SPLIT_FINISH: KernelDef = KernelDef::generated(
    "conv_up2x_split_finish",
    &[Access::Read, Access::Read, Access::ReadWrite],
    gen_up2x_split_finish,
);

#[allow(clippy::too_many_arguments)]
fn finish_split(
    ctx: &GpuContext,
    splits: usize,
    out_elems: usize,
    plane: usize,
    channels: usize,
    act: UnaryOp,
    out: DType,
    part: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    extra: ConvExtra<'_>,
    y: &wgpu::Buffer,
) -> Result<()> {
    let bias_buf = bias.unwrap_or(ctx.dummy());
    if let ConvExtra::Up2x { h, w } = extra {
        let spec =
            Spec::new().u32("S", splits as u32).bool("HAS_BIAS", bias.is_some()).f16(out == DType::F16);
        let kernel = ctx.kernel(&UP2X_SPLIT_FINISH, spec)?;
        let p = Params::new().uz(out_elems)?.uz(h)?.uz(w)?.uz(channels)?;
        return ctx.dispatch(&kernel, &[part, bias_buf, y], &p, ctx.grid_1d(out_elems as u64, 256)?);
    }
    let vec = plane.is_multiple_of(4);
    let units = if vec { out_elems / 4 } else { out_elems };
    let mut spec = Spec::new()
        .u32("S", splits as u32)
        .bool("VEC", vec)
        .bool("HAS_BIAS", bias.is_some())
        .u32("ACT", act.code())
        .f16(out == DType::F16);
    let p = Params::new().uz(units)?.uz(units)?.uz(plane)?.uz(channels)?.f(act.alpha());
    let grid = ctx.grid_1d(units as u64, 256)?;
    if let ConvExtra::Residual(res_buf) = extra {
        spec = spec.bool("HAS_RESIDUAL", true);
        let kernel = ctx.kernel(&SPLIT_FINISH_RES, spec)?;
        ctx.dispatch(&kernel, &[part, bias_buf, y, res_buf], &p, grid)
    } else {
        let kernel = ctx.kernel(&SPLIT_FINISH, spec)?;
        ctx.dispatch(&kernel, &[part, bias_buf, y], &p, grid)
    }
}

/// How a conv launch divides its work ([`plan_conv`]).
pub(crate) struct ConvLaunch {
    pub(crate) splits: usize,
    chunk: usize,
    pub(crate) batch: usize,
}

/// `(conv_mode, want_splits, allow_split)` of a conv launch.
pub(crate) type SplitMode = (u32, Option<usize>, bool);

/// Plans a conv launch on `bm × bn × bk` tiles; the tiles come from `plan_g`, the depth from `g`.
pub(crate) fn plan_conv(
    d: &super::Conv2dDesc,
    (plan_g, g): (&crate::kernels::gemm::GemmDesc, &crate::kernels::gemm::GemmDesc),
    (bm, bn, bk): (u32, u32, u32),
    (conv_mode, want_splits, allow_split): SplitMode,
    is_up2x: bool,
) -> Result<ConvLaunch> {
    let batch = if is_up2x {
        d.n.checked_mul(4).ok_or_else(|| GpuError::Limit("conv_up2x batch overflows".into()))?
    } else {
        d.n * d.groups
    };
    let channels = if conv_mode == 1 { d.c_out } else { d.c_in };
    let out_elems =
        if is_up2x { prod(&[d.n, 4, channels, plan_g.n])? } else { prod(&[d.n, channels, plan_g.n])? };
    let tiles = plan_g.n.div_ceil(bn as usize) * plan_g.m.div_ceil(bm as usize);
    let (splits, chunk) =
        if allow_split { plan(bk as usize, g.k, tiles, batch, out_elems, want_splits) } else { (1, g.k) };
    Ok(ConvLaunch { splits, chunk, batch })
}

/// Shared split-K implicit-GEMM conv driver (`CONV_MODE` 1 forward/sites/residual/cat/up2x or 2 input-grad)
/// for both regular GEMM and tensor-core dispatchers. Returns `Ok(false)` only if `build` declines.
/// `y` may be one of the inputs: wgpu cannot bind a buffer for reading and writing in one dispatch, so the
/// result then goes through a temporary.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_conv_split(
    ctx: &GpuContext,
    d: &super::Conv2dDesc,
    (plan_g, g): (&crate::kernels::gemm::GemmDesc, &crate::kernels::gemm::GemmDesc),
    (oh, ow): (usize, usize),
    (a, b, bias, y, extra): (
        &wgpu::Buffer,
        &wgpu::Buffer,
        Option<&wgpu::Buffer>,
        &wgpu::Buffer,
        ConvExtra<'_>,
    ),
    (bm, bn, bk): (u32, u32, u32),
    (mode, max_z, out): (SplitMode, usize, DType),
    build: impl FnOnce(
        &crate::kernels::gemm::GemmDesc,
        bool,
        ConvExtra<'_>,
    ) -> Result<Option<std::sync::Arc<Kernel>>>,
) -> Result<bool> {
    use crate::kernels::gemm::{BatchStrides, GemmBias, gemm_params, grid_mn};
    let is_up2x = matches!(extra, ConvExtra::Up2x { .. });
    let (conv_mode, channels) = (mode.0, if mode.0 == 1 { d.c_out } else { d.c_in });
    let ConvLaunch { splits, chunk, batch } = plan_conv(d, (plan_g, g), (bm, bn, bk), mode, is_up2x)?;
    if splits == 1 && matches!(extra, ConvExtra::Residual(_)) && ctx.caps().max_storage_buffers < 5 {
        return Err(GpuError::Unsupported("conv2d_add: 5 storage buffers per shader stage"));
    }
    let mut g = g.clone();
    if splits > 1 {
        (g.bias, g.act) = (GemmBias::None, UnaryOp::Identity);
        if let ConvExtra::Up2x { h, w } = extra {
            let hw = h * w;
            g.ldc = hw;
            g.c = BatchStrides { offset: 0, outer: 4 * d.c_out * hw, inner: d.c_out * hw };
        }
    }
    let Some(kernel) = build(&g, splits > 1, extra)? else { return Ok(false) };
    let mut p = gemm_params(&g)?.at(24).uz(d.h)?.uz(d.w)?.uz(oh)?.uz(ow)?;
    let groups = grid_mn(g.m, g.n, bm, bn, batch * splits, max_z)?;
    let final_elems = if is_up2x { prod(&[d.n, 4, channels, g.n])? } else { d.n * channels * g.n };
    let part = if splits > 1 {
        p = p.uz(splits)?.uz(chunk)?.uz(final_elems)?;
        Some(ctx.alloc(DType::F32.bytes(prod(&[splits, final_elems])?))?)
    } else {
        None
    };
    let read = |b: &wgpu::Buffer| b == y;
    let aliased = bias.is_some_and(read)
        || (part.is_none() && (read(a) || read(b)))
        || match extra {
            ConvExtra::Sites(b) => part.is_none() && read(b),
            ConvExtra::Residual(b) => read(b),
            ConvExtra::Cat { rest, .. } => part.is_none() && rest.into_iter().any(read),
            ConvExtra::None | ConvExtra::Up2x { .. } => false,
        };
    let tmp = if aliased { Some(ctx.alloc(out.bytes(final_elems))?) } else { None };
    let (dst, y) = (y, tmp.as_ref().map_or(y, |t| t.raw()));
    if let ConvExtra::Cat { table, .. } = extra {
        p = p.at(CAT_WORD);
        for v in table {
            p = p.u(v);
        }
    }
    let (bias_buf, out_buf) = match &part {
        Some(buf) => (ctx.dummy(), buf.raw()),
        None => (bias.unwrap_or(ctx.dummy()), y),
    };
    match extra {
        ConvExtra::Sites(ex) => ctx.dispatch(&kernel, &[a, b, bias_buf, out_buf, ex], &p, groups)?,
        ConvExtra::Residual(res) if part.is_none() => {
            ctx.dispatch(&kernel, &[a, b, bias_buf, out_buf, res], &p, groups)?
        }
        ConvExtra::Cat { rest, .. } => {
            ctx.dispatch(&kernel, &[a, b, bias_buf, out_buf, rest[0], rest[1], rest[2]], &p, groups)?
        }
        _ => ctx.dispatch(&kernel, &[a, b, bias_buf, out_buf], &p, groups)?,
    }
    if let Some(buf) = &part {
        let act = if conv_mode == 1 { d.act } else { UnaryOp::Identity };
        finish_split(ctx, splits, final_elems, g.n, channels, act, out, buf.raw(), bias, extra, y)?;
    }
    if tmp.is_some() {
        ctx.copy(y, 0, dst, 0, out.bytes(final_elems) as u64);
    }
    Ok(true)
}

/// Dispatches a regular-GEMM implicit conv (`CONV_MODE` 1 forward/sites/residual/cat/up2x or 2 input-grad)
/// with optional split-K.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_gemm_conv(
    ctx: &GpuContext,
    d: &super::Conv2dDesc,
    descs: (&crate::kernels::gemm::GemmDesc, &crate::kernels::gemm::GemmDesc),
    ohow: (usize, usize),
    bufs: (&wgpu::Buffer, &wgpu::Buffer, Option<&wgpu::Buffer>, &wgpu::Buffer, ConvExtra<'_>),
    (conv_mode, cfg, want_splits, allow_split): (
        u32,
        Option<crate::kernels::gemm::TileConfig>,
        Option<usize>,
        bool,
    ),
) -> Result<()> {
    use crate::kernels::gemm::{self, GEMM, GEMM_CAT, GEMM_RES, GEMM_SITES, base_spec, matmul_spec};
    let cfg = cfg.unwrap_or_else(|| gemm::pick_config_conv(ctx, descs.0));
    gemm::check_config(ctx, cfg)?;
    let tile = (cfg.bm, cfg.bn, cfg.bk);
    run_conv_split(
        ctx,
        d,
        descs,
        ohow,
        bufs,
        tile,
        ((conv_mode, want_splits, allow_split), u32::MAX as usize, d.dtype),
        |g, split, extra| {
            let vc = !(matches!(extra, ConvExtra::Up2x { .. }) && !split) && g.n.is_multiple_of(4);
            let spec = matmul_spec(base_spec(g, cfg), g, tile, (g.k.is_multiple_of(4), false, vc), conv_mode)
                .bool("SPLIT", split)
                .bool("OUT_F32", split && d.dtype == DType::F16);
            let (spec, def) = extra.apply(spec, split, [&GEMM, &GEMM_SITES, &GEMM_RES, &GEMM_CAT]);
            Ok(Some(ctx.kernel(def, super::conv_spec(spec, d))?))
        },
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::gemm::TileConfig;

    #[test]
    fn plan_covers_k_with_non_empty_chunks() {
        for cfg in [TileConfig::LARGE, TileConfig::MEDIUM, TileConfig::ROWS16] {
            for k in [1, 7, 27, 45, 288, 576, 1152, 4608] {
                for want in [None, Some(1), Some(2), Some(3), Some(8), Some(100)] {
                    let (s, chunk) = plan(cfg.bk as usize, k, 4, 16, 16 * 64 * 400, want);
                    assert!((1..=MAX_SPLITS).contains(&s), "{cfg:?} k {k} {want:?}: {s} chunks");
                    if s == 1 {
                        assert_eq!(chunk, k);
                    } else {
                        assert!(chunk.is_multiple_of(cfg.bk as usize));
                        assert!(
                            (s - 1) * chunk < k && s * chunk >= k,
                            "{cfg:?} k {k} {want:?}: {s} x {chunk}"
                        );
                    }
                }
            }
        }
        assert_eq!(plan(16, 576, 4, 16, 16 * 64 * 400, None).0, 4);
        assert_eq!(plan(8, 2304, 16, 16, 16 * 512 * 400, None).0, 2);
        assert_eq!(plan(16, 576, 50, 16, 16 * 64 * 6400, None).0, 1);
        assert_eq!(plan(16, 4608, 1, 30000, 30000 * 64, Some(8)).0, 2);
        // Tiny outputs (e.g. 64x64 P4/P5) skip automatic split-K on tensor-core `bk = 32`, while severely
        // under-occupied long-K regular (`bk = 16`) convs still split K, and explicit `want` always overrides.
        assert_eq!(plan(32, 2304, 8, 1, 256 * 16, None).0, 1);
        assert_eq!(plan(32, 2304, 8, 1, 256 * 16, Some(4)).0, 4);
        assert_eq!(plan(16, 288, 8, 1, 256 * 16, None).0, 1);
        assert_eq!(plan(16, 1152, 8, 1, 128 * 16, None).0, 8);
        assert_eq!(plan(32, 576, 2, 2, 8_000, None).0, 2);
    }
}
