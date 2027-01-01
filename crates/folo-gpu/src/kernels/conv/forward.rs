//! The forward conv ([`conv2d`]): direct depthwise, tensor cores for f16, GEMM for 1×1 convs, and implicit GEMM
//! (`CONV_MODE` 1) with optional split-K ([`super::split`]).

use super::depthwise::{DEPTHWISE, DW_VX};
use super::{Conv2dDesc, dw_rows, split};
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::gemm::{self, TileConfig, check_dtype};
use crate::kernels::gemm_cat::{
    CAT_STORAGE_BUFFERS, CatPart, MAX_CAT_PARTS, conv_part_table, gemm_cat_for_conv,
};
use crate::kernels::{check_buf, coop, prod, push_uz};
use crate::pipeline::Params;
use crate::{DType, UnaryOp};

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

// Keep the 64 columns and the 16-deep reduction of the ordinary tile.
// Halving its height costs no extra input traffic for <=32 output rows.
// For wider layers, trade that traffic for more parallel work only when
// the original split grid is still small.
fn spatial_tile(d: &Conv2dDesc, g: &gemm::GemmDesc, base: TileConfig) -> TileConfig {
    if base != TileConfig::SMALL
        || d.n != 1
        || d.groups != 1
        || d.win != crate::kernels::pooling::Window2d::square(3, 1, 1)
        || !matches!(d.act, crate::UnaryOp::Silu | crate::UnaryOp::Identity)
        || !(64..=8192).contains(&g.n)
        || !g.n.is_multiple_of(4)
        || ![d.c_in, d.c_out].into_iter().all(|v| (16..=256).contains(&v) && v.is_multiple_of(16))
    {
        return base;
    }
    let half = TileConfig::COMPACT_32X64;
    let partition = |tile: TileConfig| {
        let groups = g.m.div_ceil(tile.bm as usize) * g.n.div_ceil(tile.bn as usize);
        let k = split::plan(tile.bk as usize, g.k, groups, 1, g.m * g.n, None);
        (groups, k)
    };
    let (groups, k) = partition(base);
    // A different number of groups can change the split-K heuristic.
    // Match both the count and the exact boundary of every partial sum.
    // At 128 groups the camera decoder already has enough parallel work.
    if (g.m <= 32 || groups * k.0 < 128) && partition(half).1 == k { half } else { base }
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
    conv2d_at(
        ctx,
        d,
        (x, ConvInput { offset: 0, n_stride: d.c_in * d.h * d.w }),
        weight,
        bias,
        None,
        y,
        plan,
        true,
    )
}

/// Internal forward-kernel entry for gradient paths (such as `conv2d_up2x_backward_input`) that run under
/// `no_grad()` during autograd backward and must never take inference-only tile shortcuts.
pub(super) fn conv2d_for_grad(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    x: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
) -> Result<(usize, usize)> {
    conv2d_at(
        ctx,
        d,
        (x, ConvInput { offset: 0, n_stride: d.c_in * d.h * d.w }),
        weight,
        bias,
        None,
        y,
        ConvPlan::default(),
        false,
    )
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
    conv2d_at(ctx, d, (x, at), weight, bias, None, y, ConvPlan { tiles: cfg, splits: None }, true)
}

/// Fused `y = act(conv2d(x, weight) + bias + res)` on a dense or channel-slice input `at` in `x`
/// (adds dense `res` in F32 registers before final store; requires `max_storage_buffers >= 5`, non-depthwise).
#[allow(clippy::too_many_arguments)]
pub fn conv2d_input_add(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    (x, at): (&wgpu::Buffer, ConvInput),
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    res: &wgpu::Buffer,
    y: &wgpu::Buffer,
) -> Result<(usize, usize)> {
    conv2d_at(ctx, d, (x, at), weight, bias, Some(res), y, ConvPlan::default(), true)
}

#[allow(clippy::too_many_arguments)]
fn conv2d_at(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    (x, at): (&wgpu::Buffer, ConvInput),
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    res: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    plan: ConvPlan,
    allow_infer_shortcuts: bool,
) -> Result<(usize, usize)> {
    check_dtype(ctx, d.dtype, "conv2d")?;
    if res.is_some() && ctx.caps().max_storage_buffers < 5 {
        return Err(GpuError::Unsupported("conv2d_add: 5 storage buffers per shader stage"));
    }
    let (oh, ow) = d.check_input_buffers((x, at.offset, at.n_stride), weight, bias, y)?;
    if let Some(r) = res {
        check_buf(r, prod(&[d.n, d.c_out, oh, ow])?, d.dtype, "conv2d residual")?;
    }
    if d.n * d.c_out * oh * ow == 0 {
        return Ok((oh, ow));
    }
    let dense = at.offset == 0 && (d.n <= 1 || at.n_stride == d.c_in * d.h * d.w);

    if d.is_depthwise() {
        if res.is_some() {
            return Err(GpuError::Unsupported("conv2d_add: depthwise conv"));
        }
        shape_error_if!(!dense, "conv2d: a depthwise conv reads only dense inputs");
        let (spec, (p, grid)) = if dw_rows::eligible(&d.win) && d.h * d.w > 0 {
            (
                dw_rows::conv_spec(d, d.w, ow),
                dw_rows::conv_params(ctx, d, d.c_out, (d.h, d.w), (oh, ow), d.act.alpha())?,
            )
        } else {
            let qw = ow.div_ceil(DW_VX as usize);
            let total = prod(&[d.n, d.c_out, oh, qw])?;
            let p = push_uz(Params::new(), &[total, d.h, d.w, oh, ow, d.c_out])?.f(d.act.alpha()).uz(qw)?;
            let spec =
                d.win.spec().u32("MULT", (d.c_out / d.c_in) as u32).bool("VEC4_OUT", ow.is_multiple_of(4));
            let spec = if d.h * d.w == 0 { spec.bool("EMPTY", true) } else { spec };
            (spec, (p, ctx.grid_1d(total as u64, 256)?))
        };
        let spec = spec.bool("HAS_BIAS", bias.is_some()).u32("ACT", d.act.code()).f16(d.dtype == DType::F16);
        let k = ctx.kernel(&DEPTHWISE, spec)?;
        ctx.dispatch(&k, &[x, weight, bias.unwrap_or(ctx.dummy()), y], &p, grid)?;
        return Ok((oh, ow));
    }

    let mut g = d.gemm_view(oh, ow, bias.is_some());
    g.b.offset = at.offset;
    g.b.outer = at.n_stride;

    let nvidia_vk = ctx.summary().vendor == 0x10de && ctx.summary().backend == "Vulkan";
    let infer = allow_infer_shortcuts && plan == ConvPlan::default() && !folo_core::is_grad_enabled();
    // Thin stride-1 F16 3×3 inference layers underfill 16×16 tensor-core MMA rows:
    // - SiLU layers (`M <= 8`, or `C_in <= 8 && M <= 16`, e.g. `folo-n` `stage2` `16->8`/`8->16`) -> `HALO_SILU`
    // - 3-channel RGB heads (`M == 3`, Identity/Tanh, e.g. `WorldVae::dec_out`, `FlowWorldModel::out_conv`) -> `HALO_OUT3*`
    let thin_tc_halo = (d.act == UnaryOp::Silu && (d.c_out <= 8 || (d.c_in <= 8 && d.c_out <= 16)))
        || (d.c_out == 3 && res.is_none() && matches!(d.act, UnaryOp::Identity | UnaryOp::Tanh));
    if infer
        && d.dtype == DType::F16
        && ctx.tensor_cores()
        && !d.is_pointwise()
        && d.win.stride == (1, 1)
        && thin_tc_halo
        && let Some(bias_buf) = bias
    {
        let base = gemm::pick_config_conv(ctx, &g);
        let tile = if nvidia_vk { spatial_tile(d, &g, base) } else { base };
        if super::halo::try_dispatch(ctx, d, &g, tile, x, weight, bias_buf, res, y)? {
            return Ok((oh, ow));
        }
    }

    if plan.tiles.is_none() && d.dtype == DType::F16 && ctx.tensor_cores() && g.k > 0 {
        let bias_buf = bias.unwrap_or(ctx.dummy());
        let exp_short = infer && coop::experimental_short_conv_eligible(ctx, d);
        let done = if d.is_pointwise() {
            let cfg = coop::conv_config_batched(ctx, g.m, g.n, g.k, g.batch.0 * g.batch.1, exp_short);
            coop::encode_gemm_res(ctx, &g, DType::F16, weight, x, bias_buf, res, y, cfg)?
        } else {
            let extra = res.map_or(split::ConvExtra::None, split::ConvExtra::Residual);
            coop::encode_conv_split(
                ctx,
                d,
                (&g, &g),
                (oh, ow),
                (weight, x, bias, y, extra),
                (1, d.n * d.groups, DType::F16, None, plan.splits),
                exp_short,
            )?
        };
        if done {
            return Ok((oh, ow));
        }
    }

    if d.is_pointwise() {
        let cfg = plan.tiles.unwrap_or_else(|| gemm::pointwise_config(ctx, &g));
        if let Some(res_buf) = res {
            gemm::gemm_with_config_res(ctx, &g, weight, x, bias, res_buf, y, cfg)?;
        } else {
            gemm::gemm_with_config(ctx, &g, weight, x, bias, y, cfg)?;
        }
        return Ok((oh, ow));
    }

    let tiles = if infer {
        let base = gemm::pick_config_conv(ctx, &g);
        let tile = if nvidia_vk { spatial_tile(d, &g, base) } else { base };
        if let Some(bias) = bias
            && super::halo::try_dispatch(ctx, d, &g, tile, x, weight, bias, res, y)?
        {
            return Ok((oh, ow));
        }
        nvidia_vk.then_some(tile)
    } else {
        plan.tiles
    };
    let extra = res.map_or(split::ConvExtra::None, split::ConvExtra::Residual);
    split::dispatch_gemm_conv(
        ctx,
        d,
        (&g, &g),
        (oh, ow),
        (weight, x, bias, y, extra),
        (1, tiles, plan.splits, true),
    )?;
    Ok((oh, ow))
}

/// `y = act(conv2d(cat(parts, 1), weight) + bias)` for an ungrouped conv (pointwise 1×1 or general k×k,
/// e.g. 3×3) reading `parts` in place without materialising the channel concatenation. Returns `(OH, OW)`.
pub fn conv2d_cat(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    parts: &[ConvPart<'_>],
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
) -> Result<(usize, usize)> {
    check_dtype(ctx, d.dtype, "conv2d_cat")?;
    if ctx.caps().max_storage_buffers < CAT_STORAGE_BUFFERS {
        return Err(GpuError::Unsupported("conv2d_cat: 7 storage buffers per shader stage"));
    }
    shape_error_if!(d.groups != 1, "conv2d_cat: only ungrouped convs are supported");
    shape_error_if!(
        !(2..=MAX_CAT_PARTS).contains(&parts.len()),
        format!("conv2d_cat: {} parts (2 to {MAX_CAT_PARTS})", parts.len())
    );
    if parts.iter().map(|p| p.channels).sum::<usize>() != d.c_in {
        return Err(shape_err(format!("conv2d_cat: the parts do not add up to {} channels", d.c_in)));
    }
    d.validate()?;
    let (oh, ow) = d.output()?;
    if d.is_pointwise() {
        let cat: Vec<CatPart<'_>> = parts
            .iter()
            .map(|p| CatPart { buf: p.buf, rows: p.channels, offset: p.at.offset, outer: p.at.n_stride })
            .collect();
        let exp_short = coop::experimental_short_conv_eligible(ctx, d);
        gemm_cat_for_conv(ctx, &d.gemm_view(oh, ow, bias.is_some()), weight, &cat, bias, y, exp_short)?;
        return Ok((oh, ow));
    }
    let out_elems = prod(&[d.n, d.c_out, oh, ow])?;
    if out_elems == 0 {
        return Ok((oh, ow));
    }
    let table = conv_part_table(d, parts)?;
    if parts.iter().map(|p| p.buf).chain([weight]).chain(bias).any(|b| b == y) {
        return Err(shape_err("conv2d_cat: output must not share a buffer with weight, bias or a part"));
    }
    let (kh, kw) = d.win.kernel;
    check_buf(weight, prod(&[d.c_out, d.c_in, kh, kw])?, d.dtype, "conv2d_cat weight")?;
    if let Some(b) = bias {
        check_buf(b, d.c_out, d.dtype, "conv2d_cat bias")?;
    }
    check_buf(y, out_elems, d.dtype, "conv2d_cat output")?;
    let g = d.gemm_view(oh, ow, bias.is_some());
    let rest: [&wgpu::Buffer; MAX_CAT_PARTS - 1] =
        std::array::from_fn(|i| parts.get(i + 1).map_or(ctx.dummy(), |p| p.buf));
    let extra = split::ConvExtra::Cat { rest, parts: parts.len() as u32, table };
    if d.dtype == DType::F16
        && ctx.tensor_cores()
        && g.k > 0
        && coop::encode_conv_split(
            ctx,
            d,
            (&g, &g),
            (oh, ow),
            (weight, parts[0].buf, bias, y, extra),
            (1, d.n, DType::F16, None, None),
            coop::experimental_short_conv_eligible(ctx, d),
        )?
    {
        return Ok((oh, ow));
    }
    split::dispatch_gemm_conv(
        ctx,
        d,
        (&g, &g),
        (oh, ow),
        (weight, parts[0].buf, bias, y, extra),
        (1, None, None, true),
    )?;
    Ok((oh, ow))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::UnaryOp;
    use crate::kernels::pooling::Window2d;

    #[test]
    fn spatial_tiles_keep_split_boundaries_and_skip_busy_grids() {
        let base = TileConfig::SMALL;
        let half = TileConfig::COMPACT_32X64;
        assert!(half.valid() && half.workgroup_bytes() < base.workgroup_bytes());
        let default = Conv2dDesc {
            n: 1,
            c_in: 64,
            h: 20,
            w: 20,
            c_out: 64,
            groups: 1,
            win: Window2d::square(3, 1, 1),
            act: UnaryOp::Silu,
            dtype: DType::F32,
        };
        let tile = |d: &Conv2dDesc| {
            let (h, w) = d.output().unwrap();
            spatial_tile(d, &d.gemm_view(h, w, true), base)
        };
        assert_eq!(tile(&default), half);
        assert_eq!(tile(&Conv2dDesc { h: 80, w: 80, ..default.clone() }), base);
        assert_eq!(tile(&Conv2dDesc { c_in: 32, c_out: 32, h: 80, w: 80, ..default.clone() }), half);
        let camera = Conv2dDesc { c_in: 128, c_out: 128, act: UnaryOp::Identity, ..default.clone() };
        assert_eq!(tile(&camera), half); // 112 groups including partial products
        assert_eq!(tile(&Conv2dDesc { h: 12, w: 40, ..camera }), base); // 128 groups
        assert_eq!(tile(&Conv2dDesc { h: 21, w: 21, ..default.clone() }), base);
        assert_eq!(tile(&Conv2dDesc { n: 2, ..default.clone() }), base);
        assert_eq!(tile(&Conv2dDesc { groups: 2, ..default.clone() }), base);
        assert_eq!(tile(&Conv2dDesc { win: Window2d::square(3, 2, 1), ..default.clone() }), base);
        assert_eq!(tile(&Conv2dDesc { c_in: 7, ..default.clone() }), base);
        assert_eq!(
            spatial_tile(&default, &default.gemm_view(20, 20, true), TileConfig::MEDIUM),
            TileConfig::MEDIUM
        );
        for c in [16, 32, 48, 64, 96, 128, 192, 256] {
            for m in [16, 32, 48, 64, 96, 128, 192, 256] {
                for n in (64..=8192).step_by(4) {
                    let d = Conv2dDesc { c_in: c, c_out: m, h: 1, w: n, ..default.clone() };
                    let k = |rows: usize| {
                        split::plan(16, c * 9, m.div_ceil(rows) * n.div_ceil(64), 1, m * n, None)
                    };
                    assert_eq!(k(64), k(tile(&d).bm as usize));
                }
            }
        }
    }
}
