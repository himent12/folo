//! The forward conv ([`conv2d`]): direct depthwise, tensor cores for f16, GEMM for 1×1 convs, and implicit GEMM
//! (`CONV_MODE` 1) with optional split-K ([`super::split`]).

use super::depthwise::{DEPTHWISE, DW_TILE_H, DW_TILE_W, DW_TILED_MAX_K, DW_TILED_MIN_K, DW_VX};
use super::{Conv2dDesc, split};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{Result, shape_err};
use crate::kernels::gemm::{self, TileConfig, check_dtype};
use crate::kernels::gemm_cat::{CatPart, MAX_CAT_PARTS, gemm_cat};
use crate::kernels::{coop, prod};
use crate::pipeline::Params;

/// Where a forward conv reads its input in its buffer (`offset` for image 0, `n_stride` elements between images).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvInput {
    /// Element offset of image 0.
    pub offset: usize,
    /// Elements between images.
    pub n_stride: usize,
}

/// One part of the channel concatenation a 1×1 conv reads in place ([`conv2d_cat`]).
#[derive(Clone, Copy, Debug)]
pub struct ConvPart<'a> {
    /// Buffer holding the channels.
    pub buf: &'a wgpu::Buffer,
    /// Number of channels.
    pub channels: usize,
    /// Image placement inside `buf`.
    pub at: ConvInput,
}

/// How [`conv2d_with_plan`] runs a conv's GEMM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConvPlan {
    /// Regular-kernel tile config (`Some` also keeps f16 convs off tensor cores).
    pub tiles: Option<TileConfig>,
    /// `K` chunks of implicit GEMM (clamped to `1..=8` and what `K` allows; `Some(1)` disables split-K).
    pub splits: Option<usize>,
}

/// `y = act(conv2d(x, weight) + bias)`. Returns `(OH, OW)`.
pub fn conv2d(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    x: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
) -> Result<(usize, usize)> {
    conv2d_with_config(ctx, d, x, weight, bias, y, None)
}

/// [`conv2d`] with an explicit GEMM tile configuration (benchmarks and tests).
pub fn conv2d_with_config(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    x: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    cfg: Option<TileConfig>,
) -> Result<(usize, usize)> {
    conv2d_with_plan(ctx, d, x, weight, bias, y, ConvPlan { tiles: cfg, splits: None })
}

/// [`conv2d`] with an explicit [`ConvPlan`] (benchmarks and tests).
pub fn conv2d_with_plan(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    x: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    plan: ConvPlan,
) -> Result<(usize, usize)> {
    conv2d_at(ctx, d, (x, ConvInput { offset: 0, n_stride: d.c_in * d.h * d.w }), weight, bias, y, plan)
}

/// [`conv2d_with_config`] on a strided channel-slice input `at` in `x` (dense inputs only for depthwise).
pub fn conv2d_input(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    (x, at): (&wgpu::Buffer, ConvInput),
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    cfg: Option<TileConfig>,
) -> Result<(usize, usize)> {
    conv2d_at(ctx, d, (x, at), weight, bias, y, ConvPlan { tiles: cfg, splits: None })
}

fn conv2d_at(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    (x, at): (&wgpu::Buffer, ConvInput),
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    plan: ConvPlan,
) -> Result<(usize, usize)> {
    check_dtype(ctx, d.dtype, "conv2d")?;
    let (oh, ow) = d.check_input_buffers((x, at.offset, at.n_stride), weight, bias, y)?;
    if d.n * d.c_out * oh * ow == 0 {
        return Ok((oh, ow));
    }
    let dense = at.offset == 0 && (d.n <= 1 || at.n_stride == d.c_in * d.h * d.w);

    if d.is_depthwise() {
        if !dense {
            return Err(shape_err("conv2d: a depthwise conv reads only dense inputs"));
        }
        let (kh, kw) = d.win.kernel;
        let k_ok = |k| (DW_TILED_MIN_K as usize..=DW_TILED_MAX_K as usize).contains(&k);
        let tiled =
            d.win.stride == (1, 1) && d.win.dilation == (1, 1) && k_ok(kh) && k_ok(kw) && oh >= 4 && ow >= 4;
        let spec = d
            .win
            .spec()
            .u32("MULT", (d.c_out / d.c_in) as u32)
            .bool("HAS_BIAS", bias.is_some())
            .u32("ACT", d.act.code())
            .bool("TILED", tiled)
            .bool("VEC4_OUT", ow.is_multiple_of(4))
            .f16(d.dtype == DType::F16);
        let k = ctx.kernel(&DEPTHWISE, spec)?;
        let mk_p = |total| -> Result<Params> {
            Ok(Params::new().uz(total)?.uz(d.h)?.uz(d.w)?.uz(oh)?.uz(ow)?.uz(d.c_out)?.f(d.act.alpha()))
        };
        let (p, grid) = if tiled {
            let (tx, ty) = (ow.div_ceil(DW_TILE_W as usize), oh.div_ceil(DW_TILE_H as usize));
            let total = prod(&[d.n, d.c_out, ty, tx])?;
            (mk_p(total)?.uz(tx)?.uz(ty)?, ctx.grid_1d(total as u64 * 64, 64)?)
        } else {
            let qw = ow.div_ceil(DW_VX as usize);
            let total = prod(&[d.n, d.c_out, oh, qw])?;
            (mk_p(total)?.uz(qw)?, ctx.grid_1d(total as u64, 256)?)
        };
        ctx.dispatch(&k, &[x, weight, bias.unwrap_or(ctx.dummy()), y], &p, grid)?;
        return Ok((oh, ow));
    }

    let mut g = d.gemm_view(oh, ow, bias.is_some());
    g.b.offset = at.offset;
    g.b.outer = at.n_stride;

    if plan.tiles.is_none() && d.dtype == DType::F16 && ctx.tensor_cores() {
        let bias_buf = bias.unwrap_or(ctx.dummy());
        let done = if d.is_pointwise() {
            coop::encode_gemm(
                ctx,
                &g,
                DType::F16,
                weight,
                x,
                bias_buf,
                y,
                coop::conv_config_batched(ctx, g.m, g.n, g.batch.0 * g.batch.1),
            )?
        } else {
            coop::encode_conv(ctx, d, &g, DType::F16, x, weight, bias_buf, y, None, plan.splits)?
        };
        if done {
            return Ok((oh, ow));
        }
    }

    if d.is_pointwise() {
        let cfg = plan.tiles.unwrap_or_else(|| gemm::pick_config_conv(ctx, &g));
        gemm::gemm_with_config(ctx, &g, weight, x, bias, y, cfg)?;
        return Ok((oh, ow));
    }

    split::dispatch_gemm_conv(
        ctx,
        d,
        (&g, &g),
        (oh, ow),
        (weight, x, bias, y, None),
        (1, plan.tiles, plan.splits, true),
    )?;
    Ok((oh, ow))
}

/// `y = act(conv2d(cat(parts, 1), weight) + bias)` for a 1×1, stride-1, unpadded, ungrouped conv reading `parts`
/// in place. Returns `(OH, OW)`.
pub fn conv2d_cat(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    parts: &[ConvPart<'_>],
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
) -> Result<(usize, usize)> {
    check_dtype(ctx, d.dtype, "conv2d_cat")?;
    if !d.is_pointwise() || d.groups != 1 {
        return Err(shape_err("conv2d_cat: only 1x1, stride-1, unpadded, ungrouped convs"));
    }
    if !(2..=MAX_CAT_PARTS).contains(&parts.len()) {
        return Err(shape_err(format!("conv2d_cat: {} parts (2 to {MAX_CAT_PARTS})", parts.len())));
    }
    if parts.iter().map(|p| p.channels).sum::<usize>() != d.c_in {
        return Err(shape_err(format!("conv2d_cat: the parts do not add up to {} channels", d.c_in)));
    }
    d.validate()?;
    let (oh, ow) = d.output()?;
    let cat: Vec<CatPart<'_>> = parts
        .iter()
        .map(|p| CatPart { buf: p.buf, rows: p.channels, offset: p.at.offset, outer: p.at.n_stride })
        .collect();
    gemm_cat(ctx, &d.gemm_view(oh, ow, bias.is_some()), weight, &cat, bias, y, None)?;
    Ok((oh, ow))
}
