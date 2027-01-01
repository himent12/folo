//! Tensor-core conv2d: forward pass (pointwise GEMM, implicit-GEMM conv, sites) and input/weight gradients.

use super::matmul::{base_spec, build, build_def, check_io, encode_gemm};
use super::shader::{COOP, COOP_CAT, COOP_RES, COOP_SITES};
use super::{
    CoopConfig, MAX_WG, col_major_tiles, conv_config_batched, conv_double_buffered, conv_tile, crowded,
    double_buffered, fit, pick_config_conv, resolve_for, tune_bk, windowed_config, windowed_config_for,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::conv::{self, Conv2dDesc, Phase, conv_spec, split, wgrad_dispatch_and_finish};
use crate::kernels::gemm::{GemmDesc, gemm_params, grid_mn, matmul_spec};
use crate::kernels::pooling::Window2d;

fn experimental_short_conv_desc_eligible(d: &Conv2dDesc) -> bool {
    d.n == 1 && d.groups == 1 && (d.is_pointwise() || d.win == Window2d::square(3, 1, 1))
}

/// Whether `d` is an eligible batch-1, ungrouped, `1×1` or stride-1 `3×3` (`pad = 1`) no-grad inference
/// candidate for experimental shorter tensor-core tiles (`GpuContext::experimental_short_conv_tiles`).
pub(crate) fn experimental_short_conv_eligible(ctx: &GpuContext, d: &Conv2dDesc) -> bool {
    ctx.experimental_short_conv_tiles()
        && !folo_core::is_grad_enabled()
        && experimental_short_conv_desc_eligible(d)
}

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
    let g = d.gemm_view(oh, ow, bias.is_some());
    let exp_short = cfg.is_none() && experimental_short_conv_eligible(ctx, d);
    let built = if d.is_pointwise() {
        encode_gemm(
            ctx,
            &g,
            out,
            weight,
            x,
            bias.unwrap_or(ctx.dummy()),
            y,
            cfg.or_else(|| conv_config_batched(ctx, g.m, g.n, g.k, d.n * d.groups, exp_short)),
        )?
    } else {
        encode_conv_split(
            ctx,
            d,
            (&g, &g),
            (oh, ow),
            (weight, x, bias, y, split::ConvExtra::None),
            (1, d.n * d.groups, out, cfg, None),
            exp_short,
        )?
    };
    if !built {
        return Err(GpuError::Unsupported("tensor cores (a tensor-core kernel failed to build)"));
    }
    Ok((oh, ow))
}

/// Encode the partial convolutions and their reduction into the same command stream.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv_split(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    descs: (&GemmDesc, &GemmDesc),
    ohow: (usize, usize),
    bufs: (&wgpu::Buffer, &wgpu::Buffer, Option<&wgpu::Buffer>, &wgpu::Buffer, split::ConvExtra<'_>),
    (conv_mode, batch, out, cfg, want_splits): (u32, usize, DType, Option<CoopConfig>, Option<usize>),
    experimental_short: bool,
) -> Result<bool> {
    if matches!(bufs.4, split::ConvExtra::Residual(_)) && ctx.caps().max_storage_buffers < 5 {
        return Ok(false);
    }
    let dims = (descs.0.m, descs.0.n, descs.0.k);
    let split_mode = (conv_mode, want_splits, conv_mode == 1 || d.win.stride == (1, 1));
    let up2x = matches!(bufs.4, split::ConvExtra::Up2x { .. });
    let short_ok = experimental_short
        && conv_mode == 1
        && want_splits.is_none()
        && d.n == 1
        && d.groups == 1
        && batch == 1
        && !up2x
        && !matches!(bufs.4, split::ConvExtra::Sites(_));
    let plan = |c: CoopConfig| {
        let p = split::plan_conv(d, descs, (c.bm, c.bn, c.bk), split_mode, up2x)?;
        let groups = c.groups(dims.0, dims.1, p.batch.saturating_mul(p.splits));
        Ok((conv_double_buffered(c, descs.1.k, conv_mode, groups, p.splits), ()))
    };
    let resolved = if cfg.is_none() && short_ok {
        let default = windowed_config(dims, batch, true);
        let short = windowed_config_for(dims, batch, true, true);
        if short != default {
            match fit(short, ctx.caps().max_workgroup_storage, plan)? {
                Some(hit) => Some(hit),
                None => fit(default, ctx.caps().max_workgroup_storage, plan)?,
            }
        } else {
            fit(default, ctx.caps().max_workgroup_storage, plan)?
        }
    } else {
        let pick = || windowed_config(dims, batch, conv_mode == 1);
        resolve_for(ctx, cfg, pick, plan)?
    };
    let Some((cfg, double_buf, ())) = resolved else { return Ok(false) };
    let tile = (cfg.bm, cfg.bn, cfg.bk);
    split::run_conv_split(ctx, d, descs, ohow, bufs, tile, (split_mode, MAX_WG, out), |g, split, extra| {
        let dx_direct_w = conv_mode == 2;
        let vc = !(matches!(extra, split::ConvExtra::Up2x { .. }) && !split) && g.n.is_multiple_of(4);
        let fast_div9 =
            conv_mode == 1 && d.win.kernel == (3, 3) && g.k.saturating_add(cfg.bk as usize) <= 32_768;
        let mut spec = matmul_spec(
            base_spec(g, if split { DType::F32 } else { out }, cfg, double_buf),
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
        let (spec, def) = extra.apply(spec, split, [&COOP, &COOP_SITES, &COOP_RES, &COOP_CAT]);
        Ok(build_def(ctx, def, conv_spec(spec, d)))
    })
}

fn pick_config_stride2_dx(m: usize, n: usize, batch: usize) -> CoopConfig {
    conv_tile(pick_config_conv(m, n), (m, n), false, crowded(m, n, batch).then_some(10))
}

pub(crate) fn stride2_dx_tile(m: usize, n: usize, batch: usize) -> (usize, usize) {
    let cfg = pick_config_stride2_dx(m, n, batch);
    (cfg.bm as usize, cfg.bn as usize)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_stride2_dx(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    g: &GemmDesc,
    vec_flags: (bool, bool, bool),
    conv_mode: u32,
    (packed, grad, gx): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
    finish: impl FnOnce(crate::pipeline::Spec) -> Result<(crate::pipeline::Spec, crate::pipeline::Params)>,
) -> Result<bool> {
    let batch = d.n * d.groups;
    let pick = || tune_bk(pick_config_stride2_dx(g.m, g.n, batch), g.k);
    let plan = |c: CoopConfig| Ok((conv_double_buffered(c, g.k, 2, c.groups(g.m, g.n, batch), 1), ()));
    let Some((cfg, double_buf, ())) = resolve_for(ctx, None, pick, plan)? else { return Ok(false) };
    let base = matmul_spec(
        base_spec(g, DType::F16, cfg, double_buf),
        g,
        (cfg.bm, cfg.bn, cfg.bk),
        vec_flags,
        conv_mode,
    );
    let (spec, p) = finish(base)?;
    let Some(kernel) = build(ctx, spec) else { return Ok(false) };
    ctx.dispatch(
        &kernel,
        &[packed, grad, ctx.dummy(), gx],
        &p,
        grid_mn(g.m, g.n, cfg.bm, cfg.bn, batch, MAX_WG)?,
    )?;
    Ok(true)
}

/// Encode one phase of the stride-two convolution input gradient.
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
    dispatch_stride2_dx(ctx, d, g, (vec_a, false, false), 2, (packed, grad, gx), |base| {
        Ok((
            phase.spec(conv_spec(base, d)),
            phase.params(gemm_params(g)?.at(24).uz(d.h)?.uz(d.w)?.uz(oh)?.uz(ow)?)?,
        ))
    })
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
    dispatch_stride2_dx(ctx, d, g, (true, false, d.w.is_multiple_of(4)), 1, (packed, grad, gx), |base| {
        conv::subpixel_spec_params(base, d, g, dims)
    })
}

#[cfg(test)]
mod wide_wgrad;

// These FOLO2-X projections exceed the per-image partial cap. Keep the generic
// split-K plan and only change how it stages the contiguous NCHW input.
fn wide_pointwise(d: &Conv2dDesc) -> bool {
    d.n == 32
        && d.groups == 1
        && d.is_pointwise()
        && matches!((d.h, d.w, d.c_in, d.c_out), (20, 20, 960 | 1600 | 1920, 960) | (40, 40, 1280, 640))
}

/// Base tile of a weight gradient. `K` runs along the image planes of both operands, so the depth sets how many
/// neighbouring pixels a tile reads before it jumps to the next channel: small tiles are 64 deep.
fn pick_config_weight_grad(m: usize, n: usize) -> CoopConfig {
    let fits = |bm: usize, bn: usize| m.div_ceil(bm) <= MAX_WG && n.div_ceil(bn) <= MAX_WG;
    match (m, n) {
        _ if m.div_ceil(64) > MAX_WG => CoopConfig::C128X128,
        (0..=16, 0..=32) => CoopConfig::C16X32.with_bk(64),
        (0..=16, _) if fits(16, 64) => CoopConfig::C16X64.with_bk(64),
        (0..=16, _) => CoopConfig::C16X256,
        (_, 0..=32) if fits(32, 32) => CoopConfig::C32X32.with_bk(64),
        (0..=32, _) if fits(32, 64) => CoopConfig::C32X64.with_bk(64),
        (0..=32, _) => CoopConfig::C32X128,
        _ if n >= 128 || !fits(64, 64) => CoopConfig::C64X128,
        _ => CoopConfig::C64X64,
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
    let pick = || {
        let deep = CoopConfig::C64X64.with_bk(64);
        if g.m > 32 && g.n > 32 && conv::can_pointwise_wgrad(d, deep.bk as usize, g.m * g.n * d.groups) {
            return deep;
        }
        let large = !d.is_pointwise() || crowded(g.m, g.n, d.n * d.groups);
        conv_tile(pick_config_weight_grad(g.m, g.n), (g.m, g.n), true, large.then_some(10))
    };
    let plan = |c: CoopConfig| {
        let pw = conv::can_pointwise_wgrad(d, c.bk as usize, g.m * g.n * d.groups);
        let launch = conv::plan_wgrad_launch(d, g, (oh, ow), (c.bm, c.bn, c.bk, c.weight()), MAX_WG, pw)?;
        let groups = launch.groups.iter().fold(1, |n: usize, &g| n.saturating_mul(g as usize));
        Ok((double_buffered(c, launch.gp.k, groups), (launch, pw)))
    };
    let Some((cfg, double_buf, (mut launch, pw))) = resolve_for(ctx, None, pick, plan)? else {
        return Ok(false);
    };
    let (_, b_col) = col_major_tiles(ctx, cfg, false, true, double_buf);
    let wide = wide_pointwise(d);
    #[cfg(test)]
    let wide = wide_wgrad::override_route(wide);
    if !pw && !launch.per_img && wide && cfg.bm * cfg.bn >= 64 * 64 && launch.vec_abc.0 {
        launch.vec_abc.1 = true;
    }
    let out_dt = if launch.total_slabs > 1 { DType::F32 } else { out };
    let spec = launch
        .spec(base_spec(&launch.gp, out_dt, cfg, double_buf), d, (cfg.bm, cfg.bn, cfg.bk), (oh, ow))
        .bool("B_COL", b_col);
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
            ((16, 27), CoopConfig::C16X32.with_bk(64)),
            ((16, 72), CoopConfig::C16X64.with_bk(64)),
            ((16, 4_194_241), CoopConfig::C16X256),
            ((32, 27), CoopConfig::C32X32.with_bk(64)),
            ((128, 27), CoopConfig::C32X32.with_bk(64)),
            ((32, 144), CoopConfig::C32X64.with_bk(64)),
            ((32, 1152), CoopConfig::C32X64.with_bk(64)),
            ((32, 4_194_241), CoopConfig::C32X128),
            ((64, 64), CoopConfig::C64X64),
            ((64, 576), CoopConfig::C64X128),
            ((2_097_121, 9), CoopConfig::C64X64),
            ((2_097_121, 16), CoopConfig::C64X64),
            ((4_194_241, 9), CoopConfig::C128X128),
            ((4_194_241, 16), CoopConfig::C128X128),
            ((64, 4_194_241), CoopConfig::C64X128),
        ] {
            assert_eq!(pick_config_weight_grad(m, n), want, "({m}, {n})");
        }
    }

    #[test]
    fn experimental_short_conv_desc_filters_non_candidate_shapes() {
        let base = Conv2dDesc {
            n: 1,
            c_in: 32,
            h: 40,
            w: 40,
            c_out: 32,
            groups: 1,
            win: Window2d::square(3, 1, 1),
            act: crate::UnaryOp::Silu,
            dtype: DType::F16,
        };
        assert!(experimental_short_conv_desc_eligible(&base));
        assert!(experimental_short_conv_desc_eligible(&Conv2dDesc {
            win: Window2d::square(1, 1, 0),
            ..base.clone()
        }));
        // Multi-image, grouped, strided/4x4 (such as conv2d_up2x_backward_input), non-same padding, dilation,
        // and larger kernels are excluded.
        for rejected in [
            Conv2dDesc { n: 2, ..base.clone() },
            Conv2dDesc { n: 4, ..base.clone() },
            Conv2dDesc { groups: 2, ..base.clone() },
            Conv2dDesc { win: Window2d::square(4, 2, 1), ..base.clone() },
            Conv2dDesc { win: Window2d::square(3, 2, 1), ..base.clone() },
            Conv2dDesc { win: Window2d::square(3, 1, 0), ..base.clone() },
            Conv2dDesc { win: Window2d::square(5, 1, 2), ..base.clone() },
            Conv2dDesc {
                win: Window2d { kernel: (3, 3), stride: (1, 1), padding: (2, 2), dilation: (2, 2) },
                ..base
            },
        ] {
            assert!(!experimental_short_conv_desc_eligible(&rejected), "{rejected:?}");
        }
    }
}
