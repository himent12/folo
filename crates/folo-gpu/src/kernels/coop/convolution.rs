//! Tensor-core conv2d: forward pass (pointwise GEMM, implicit-GEMM conv, sites) and input/weight gradients.

use super::matmul::{base_spec, build, build_def, check_io, encode_gemm};
use super::shader::{COOP, COOP_CAT, COOP_RES, COOP_SITES};
use super::{
    CoopConfig, col_major_tiles, conv_config_batched, pick_config_conv, pick_config_conv_batched,
    resolve_for, tune_bk,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::conv::{self, Conv2dDesc, Phase, conv_spec, split, wgrad_dispatch_and_finish};
use crate::kernels::gemm::{GemmBias, GemmDesc, gemm_params, grid_mn, matmul_spec};

const MAX_WG: usize = 65_535;

/// Tensor-core conv2d (`x`, `weight` f16; `y`, bias `out`). Returns `(OH, OW)`.
#[allow(clippy::too_many_arguments)]
pub fn conv2d(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    out: DType,
    x: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    cfg: Option<CoopConfig>,
) -> Result<(usize, usize)> {
    check_io(ctx, d.dtype)?;
    let (oh, ow) = d.check_buffers(x, weight, bias, y, out)?;
    if d.is_depthwise() {
        return Err(GpuError::Unsupported("tensor-core depthwise conv (use conv::conv2d)"));
    }
    if d.n * d.c_out * oh * ow == 0 {
        return Ok((oh, ow));
    }
    let (g, bias) = (d.gemm_view(oh, ow, bias.is_some()), bias.unwrap_or(ctx.dummy()));
    let built = if d.is_pointwise() {
        encode_gemm(
            ctx,
            &g,
            out,
            weight,
            x,
            bias,
            y,
            cfg.or_else(|| conv_config_batched(ctx, g.m, g.n, g.k, d.n * d.groups)),
        )?
    } else {
        encode_conv(ctx, d, &g, out, x, weight, bias, y, cfg, None)?
    };
    if !built {
        return Err(GpuError::Unsupported("tensor cores (a tensor-core kernel failed to build)"));
    }
    Ok((oh, ow))
}

#[allow(clippy::too_many_arguments)]
fn encode_conv_split(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    descs: (&GemmDesc, &GemmDesc),
    ohow: (usize, usize),
    out: DType,
    bufs: (&wgpu::Buffer, &wgpu::Buffer, Option<&wgpu::Buffer>, &wgpu::Buffer, split::ConvExtra<'_>),
    cfg: Option<CoopConfig>,
    batch: usize,
    conv_mode: u32,
    want_splits: Option<usize>,
) -> Result<bool> {
    let Some(cfg) = resolve_for(ctx, cfg, descs.0.k, || {
        // Long-K non-pointwise convs (e.g. K = 2304 at P4/P5) already split K into 4-8 workgroup
        // slices, so halving BM from 64 to 32 only doubles input-B traffic without adding occupancy.
        let (m, n, k) = (descs.0.m, descs.0.n, descs.0.k);
        let base = if k > 1152 && ((m > 256 && n <= 400) || (m >= 128 && (401..=1600).contains(&n))) {
            pick_config_conv(m, n)
        } else {
            pick_config_conv_batched(m, n, batch)
        };
        tune_bk(base, k)
    })?
    else {
        return Ok(false);
    };
    let tile = (cfg.bm, cfg.bn, cfg.bk);
    let allow_split = conv_mode == 1 || d.win.stride == (1, 1);
    split::run_conv_split(
        ctx,
        d,
        descs,
        ohow,
        bufs,
        tile,
        (conv_mode, want_splits, allow_split, MAX_WG, out),
        |g, split, extra| {
            let dx_direct_w = conv_mode == 2;
            let vc = !(matches!(extra, split::ConvExtra::Up2x { .. }) && !split) && g.n.is_multiple_of(4);
            let fast_div9 =
                conv_mode == 1 && d.win.kernel == (3, 3) && g.k.saturating_add(cfg.bk as usize) <= 32_768;
            let mut spec = matmul_spec(
                base_spec(g, if split { DType::F32 } else { out }, cfg),
                g,
                tile,
                (!dx_direct_w && g.k.is_multiple_of(4), false, vc),
                conv_mode,
            )
            .bool("SPLIT", split);
            if fast_div9 {
                spec = spec.bool("FAST_DIV9", true);
            }
            if dx_direct_w {
                spec = spec.bool("DX_DIRECT_W", true);
            }
            let def = match extra {
                split::ConvExtra::Sites(_) => {
                    spec = spec.bool("SITES", true);
                    &COOP_SITES
                }
                split::ConvExtra::Residual(_) if !split => {
                    spec = spec.bool("HAS_RESIDUAL", true);
                    &COOP_RES
                }
                split::ConvExtra::Cat { parts, .. } => {
                    spec = spec.u32("CAT", parts);
                    &COOP_CAT
                }
                split::ConvExtra::Up2x { .. } => {
                    spec = spec.bool("UP2X", true);
                    &COOP
                }
                split::ConvExtra::None | split::ConvExtra::Residual(_) => &COOP,
            };
            Ok(build_def(ctx, def, conv_spec(spec, d)))
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    g: &GemmDesc,
    out: DType,
    x: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    y: &wgpu::Buffer,
    cfg: Option<CoopConfig>,
    want_splits: Option<usize>,
) -> Result<bool> {
    let bias_opt = (g.bias != GemmBias::None).then_some(bias);
    encode_conv_split(
        ctx,
        d,
        (g, g),
        d.output()?,
        out,
        (weight, x, bias_opt, y, split::ConvExtra::None),
        cfg,
        d.n * d.groups,
        1,
        want_splits,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv_res(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    g: &GemmDesc,
    out: DType,
    x: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    res: &wgpu::Buffer,
    y: &wgpu::Buffer,
    cfg: Option<CoopConfig>,
    want_splits: Option<usize>,
) -> Result<bool> {
    if ctx.caps().max_storage_buffers < 5 {
        return Ok(false);
    }
    let bias_opt = (g.bias != GemmBias::None).then_some(bias);
    encode_conv_split(
        ctx,
        d,
        (g, g),
        d.output()?,
        out,
        (weight, x, bias_opt, y, split::ConvExtra::Residual(res)),
        cfg,
        d.n * d.groups,
        1,
        want_splits,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv_cat(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    g: &GemmDesc,
    x0: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    y: &wgpu::Buffer,
    extra: split::ConvExtra<'_>,
) -> Result<bool> {
    let bias_opt = (g.bias != GemmBias::None).then_some(bias);
    encode_conv_split(
        ctx,
        d,
        (g, g),
        d.output()?,
        DType::F16,
        (weight, x0, bias_opt, y, extra),
        None,
        d.n,
        1,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv_up2x(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    g: &GemmDesc,
    (h, w): (usize, usize),
    x: &wgpu::Buffer,
    wq: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    y: &wgpu::Buffer,
) -> Result<bool> {
    let bias_opt = (g.bias != GemmBias::None).then_some(bias);
    encode_conv_split(
        ctx,
        d,
        (g, g),
        (h, w),
        DType::F16,
        (wq, x, bias_opt, y, split::ConvExtra::Up2x { h, w }),
        None,
        d.n.saturating_mul(4),
        1,
        None,
    )
}

pub(crate) fn encode_conv_sites(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    (dense, g): (&GemmDesc, &GemmDesc),
    x: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    (sites, y): (&wgpu::Buffer, &wgpu::Buffer),
) -> Result<bool> {
    let bias_opt = (g.bias != GemmBias::None).then_some(bias);
    encode_conv_split(
        ctx,
        d,
        (dense, g),
        d.output()?,
        DType::F16,
        (weight, x, bias_opt, y, split::ConvExtra::Sites(sites)),
        None,
        d.n * d.groups,
        1,
        None,
    )
}

pub(crate) fn encode_conv_backward_input(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    g: &GemmDesc,
    weight: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    gx: &wgpu::Buffer,
) -> Result<bool> {
    encode_conv_split(
        ctx,
        d,
        (g, g),
        d.output()?,
        DType::F16,
        (weight, grad, None, gx, split::ConvExtra::None),
        None,
        d.n * d.groups,
        2,
        None,
    )
}

fn pick_config_stride2_dx(m: usize, n: usize) -> CoopConfig {
    if (m >= 128 && n >= 1600) || (m >= 64 && n >= 6400) {
        CoopConfig::C64X128
    } else {
        pick_config_conv(m, n)
    }
}

pub(crate) fn stride2_dx_tile(m: usize, n: usize) -> (usize, usize) {
    let cfg = pick_config_stride2_dx(m, n);
    (cfg.bm as usize, cfg.bn as usize)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv_backward_input_phase(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    g: &GemmDesc,
    phase: &Phase,
    vec_a: bool,
    packed: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    gx: &wgpu::Buffer,
) -> Result<bool> {
    let (oh, ow) = d.output()?;
    let Some(cfg) = resolve_for(ctx, None, g.k, || tune_bk(pick_config_stride2_dx(g.m, g.n), g.k))? else {
        return Ok(false);
    };
    let spec =
        matmul_spec(base_spec(g, DType::F16, cfg), g, (cfg.bm, cfg.bn, cfg.bk), (vec_a, false, false), 2);
    let Some(kernel) = build(ctx, phase.spec(conv_spec(spec, d))) else { return Ok(false) };
    let p = phase.params(gemm_params(g)?.at(24).uz(d.h)?.uz(d.w)?.uz(oh)?.uz(ow)?)?;
    ctx.dispatch(
        &kernel,
        &[packed, grad, ctx.dummy(), gx],
        &p,
        grid_mn(g.m, g.n, cfg.bm, cfg.bn, d.n * d.groups, MAX_WG)?,
    )?;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv_backward_input_subpixel(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    g: &GemmDesc,
    dims: (usize, usize, usize, usize, i32, i32),
    packed: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    gx: &wgpu::Buffer,
) -> Result<bool> {
    let Some(cfg) = resolve_for(ctx, None, g.k, || tune_bk(pick_config_stride2_dx(g.m, g.n), g.k))? else {
        return Ok(false);
    };
    let base = matmul_spec(
        base_spec(g, DType::F16, cfg),
        g,
        (cfg.bm, cfg.bn, cfg.bk),
        (true, false, d.w.is_multiple_of(4)),
        1,
    );
    let (spec, p) = conv::subpixel_spec_params(base, d, g, dims)?;
    let Some(kernel) = build(ctx, spec) else { return Ok(false) };
    ctx.dispatch(
        &kernel,
        &[packed, grad, ctx.dummy(), gx],
        &p,
        grid_mn(g.m, g.n, cfg.bm, cfg.bn, d.n * d.groups, MAX_WG)?,
    )?;
    Ok(true)
}

fn pick_config_weight_grad(m: usize, n: usize) -> CoopConfig {
    if m.div_ceil(64) > MAX_WG {
        CoopConfig::C128X128
    } else if m <= 16 && n <= 32 {
        CoopConfig::C16X32
    } else if m <= 16 && n.div_ceil(64) <= MAX_WG {
        CoopConfig::C16X64
    } else if m <= 16 {
        CoopConfig::C16X256
    } else if (n <= 32 || (m <= 32 && n <= 64)) && m.div_ceil(32) <= MAX_WG && n.div_ceil(32) <= MAX_WG {
        CoopConfig::C32X32
    } else if m <= 32 && n <= 192 && n.div_ceil(64) <= MAX_WG {
        CoopConfig::C32X64
    } else if m <= 32 {
        CoopConfig::C32X128
    } else if n >= 128 || n.div_ceil(64) > MAX_WG {
        CoopConfig::C64X128
    } else {
        CoopConfig::C64X64
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv_backward_weight(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    g: &GemmDesc,
    out: DType,
    grad: &wgpu::Buffer,
    x: &wgpu::Buffer,
    gw: &wgpu::Buffer,
) -> Result<bool> {
    let (oh, ow) = d.output()?;
    let Some(cfg) = resolve_for(ctx, None, g.k, || pick_config_weight_grad(g.m, g.n))? else {
        return Ok(false);
    };
    let pw = conv::can_pointwise_wgrad(d, cfg.bk as usize, g.m * g.n * d.groups);
    let launch =
        conv::plan_wgrad_launch(d, g, (oh, ow), (cfg.bm, cfg.bn, cfg.bk, cfg.threads()), MAX_WG, pw)?;
    let (_, b_col) = col_major_tiles(ctx, cfg, false, true, launch.gp.k > cfg.bk as usize);
    let out_dt = if launch.total_slabs > 1 { DType::F32 } else { out };
    let mut spec = launch
        .spec(base_spec(&launch.gp, out_dt, cfg), d, (cfg.bm, cfg.bn, cfg.bk), (oh, ow))
        .bool("B_COL", b_col);
    if !pw {
        let wg_run = if b_col && matches!(cfg, CoopConfig::C16X32 | CoopConfig::C32X64) { 16 } else { 8 };
        spec = spec.u32("WG_RUN", wg_run);
    }
    let Some(kernel) = build(ctx, spec) else { return Ok(false) };
    wgrad_dispatch_and_finish(ctx, &kernel, (grad, x, gw), &launch, out, (true, (cfg.bm, cfg.bn)))?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_grad_tile_pick_respects_grid_limit() {
        for ((m, n), want) in [
            ((16, 27), CoopConfig::C16X32),
            ((16, 72), CoopConfig::C16X64),
            ((32, 27), CoopConfig::C32X32),
            ((32, 144), CoopConfig::C32X64),
            ((32, 288), CoopConfig::C32X128),
            ((16, 32), CoopConfig::C16X32),
            ((32, 32), CoopConfig::C32X32),
            ((2_097_121, 9), CoopConfig::C64X64),
            ((2_097_121, 16), CoopConfig::C64X64),
            ((4_194_241, 9), CoopConfig::C128X128),
            ((4_194_241, 16), CoopConfig::C128X128),
            ((64, 4_194_241), CoopConfig::C64X128),
        ] {
            assert_eq!(pick_config_weight_grad(m, n), want, "({m}, {n})");
        }
    }
}
