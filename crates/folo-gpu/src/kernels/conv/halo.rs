//! Direct 3×3 inference. A workgroup shares a patch including its halo, then
//! combines the implicit GEMM's exact K chunks in registers.

#[cfg(test)]
mod detector_tests;
mod shader;

use super::{Conv2dDesc, split};
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::gemm::{GemmDesc, TileConfig};
use crate::kernels::pooling::Window2d;
use crate::kernels::push_uz;
use crate::pipeline::{Access, KernelDef, Params, Spec};
use crate::{DType, UnaryOp};

use shader::HaloAct;

#[derive(Clone, Copy)]
struct Strip {
    // Geometry in output space. Each invocation writes one four-pixel
    // vector for each of its 'lanes' output channels.
    rows: usize,
    cols: usize,
    channels: usize,
    lanes: usize,
    stride: usize,
    rgb: bool,
}

const FLOW: Strip = Strip { rows: 2, cols: 32, channels: 32, lanes: 4, stride: 1, rgb: false };
const OUT3: Strip = Strip { rows: 8, cols: 32, channels: 3, lanes: 3, stride: 1, rgb: false };

// Fixed shapes keep the generator bounded, including for on-disk kernel lists.
// 3×3 filters on RGB have 27 scalar taps. All other strips use 9 vectors
// for each packet of four input channels.
const RGB: u32 = 0;
const DOWN: u32 = 1;
const THIN: u32 = 2;
const SMALL: u32 = 3;
const COMPACT20: u32 = 4;
const WIDE: u32 = 5;

pub(crate) const MAX_SILU_MODE: u32 = WIDE;

fn silu_strip(mode: u32) -> Strip {
    match mode {
        RGB => Strip { channels: 16, stride: 2, rgb: true, ..FLOW },
        DOWN => Strip { rows: 4, cols: 8, stride: 2, ..FLOW },
        THIN => Strip { rows: 4, cols: 16, channels: 8, ..FLOW },
        COMPACT20 => Strip { rows: 4, cols: 20, channels: 32, lanes: 4, stride: 1, rgb: false },
        WIDE => Strip { rows: 2, cols: 16, channels: 32, lanes: 4, stride: 1, rgb: false },
        _ => Strip { cols: 8, channels: 16, lanes: 2, ..FLOW },
    }
}

const HALO_ST: &[Access] = &[Access::Read, Access::Read, Access::Read, Access::ReadWrite];
const HALO_RES_ST: &[Access] = &[Access::Read, Access::Read, Access::Read, Access::ReadWrite, Access::Read];

pub(super) static HALO: KernelDef =
    KernelDef::generated("conv_halo", HALO_ST, |_| shader::strip_shader(FLOW, false, HaloAct::Identity));
pub(super) static HALO_RES: KernelDef = KernelDef::generated("conv_halo_res", HALO_RES_ST, |_| {
    shader::strip_shader(FLOW, true, HaloAct::Identity)
});
pub(super) static HALO_OUT3: KernelDef =
    KernelDef::generated("conv_halo_out3", HALO_ST, |_| shader::strip_shader(OUT3, false, HaloAct::Identity));
pub(super) static HALO_OUT3_TANH: KernelDef = KernelDef::generated("conv_halo_out3_tanh", HALO_ST, |_| {
    shader::strip_shader(OUT3, false, HaloAct::Tanh)
});
pub(super) static HALO_SILU: KernelDef = KernelDef::generated("conv_halo_silu", HALO_ST, |spec| {
    shader::strip_shader(silu_strip(spec.get_u32("MODE", SMALL)), false, HaloAct::Silu)
});
pub(super) static HALO_SILU_RES: KernelDef =
    KernelDef::generated("conv_halo_silu_res", HALO_RES_ST, |spec| {
        shader::strip_shader(silu_strip(spec.get_u32("MODE", SMALL)), true, HaloAct::Silu)
    });

fn partition(g: &GemmDesc, tile: TileConfig) -> (usize, usize) {
    let batch = g.batch.0.saturating_mul(g.batch.1);
    let groups = g.m.div_ceil(tile.bm as usize) * g.n.div_ceil(tile.bn as usize);
    split::plan(tile.bk as usize, g.k, groups, batch, batch.saturating_mul(g.m).saturating_mul(g.n), None)
}

// A packet must never straddle an ordinary K boundary, including
// the last chunk. Reject uneven splits as well.
fn packets(g: &GemmDesc, tile: TileConfig) -> Option<usize> {
    let (parts, chunk) = partition(g, tile);
    (chunk.is_multiple_of(36) && parts * chunk == g.k).then_some(chunk / 36)
}

fn packet_count(d: &Conv2dDesc, g: &GemmDesc, tile: TileConfig) -> Option<usize> {
    if d.n == 0
        || d.groups != 1
        || d.win != Window2d::square(3, 1, 1)
        || d.act != UnaryOp::Identity
        || !(3840..=262144).contains(&g.n)
        || !matches!(d.c_in, 32 | 64 | 96 | 128 | 192 | 256)
        || !matches!(d.c_out, 32 | 64 | 96 | 128)
        || !(24..=1024).contains(&d.h)
        || !(64..=1024).contains(&d.w)
        || !d.h.is_multiple_of(2)
        || !d.w.is_multiple_of(32)
        || !g.b.offset.is_multiple_of(4)
        || (d.n > 1 && !g.b.outer.is_multiple_of(4))
        || d.n.saturating_mul(d.c_out / FLOW.channels) > 65_535
    {
        return None;
    }
    packets(g, tile)
}

fn out3_packets(d: &Conv2dDesc, g: &GemmDesc, tile: TileConfig) -> Option<usize> {
    if d.n == 0
        || d.groups != 1
        || d.win != Window2d::square(3, 1, 1)
        || !matches!(d.act, UnaryOp::Identity | UnaryOp::Tanh)
        || d.c_out != 3
        || !matches!(d.c_in, 16 | 32 | 64 | 96 | 128)
        || !(4096..=262144).contains(&g.n)
        || !(OUT3.rows..=1024).contains(&d.h)
        || !(OUT3.cols..=1024).contains(&d.w)
        || !d.h.is_multiple_of(OUT3.rows)
        || !d.w.is_multiple_of(OUT3.cols)
        || !g.b.offset.is_multiple_of(4)
        || (d.n > 1 && !g.b.outer.is_multiple_of(4))
        || d.n > 65_535
    {
        return None;
    }
    packets(g, tile)
}

fn detector(d: &Conv2dDesc, g: &GemmDesc, tile: TileConfig) -> Option<(u32, usize)> {
    let s = d.win.stride.0;
    if d.n == 0
        || d.groups != 1
        || d.act != UnaryOp::Silu
        || !matches!(s, 1 | 2)
        || d.win != Window2d::square(3, s, 1)
        || !g.b.offset.is_multiple_of(4)
        || (d.n > 1 && !g.b.outer.is_multiple_of(4))
    {
        return None;
    }
    let (oh, ow) = (d.h / s, d.w / s);
    let mode = if s == 2 && d.c_in == 3 && d.c_out == 16 && (16384..=393216).contains(&g.n) {
        RGB
    } else if s == 2 && d.c_in.is_multiple_of(4) && d.c_out.is_multiple_of(32) {
        // `16->32` wins across all batch sizes; wider stride-2 downsamplers win at `B=1` while
        // batched `8x8` register-tiled implicit GEMM stays faster at `B>1`.
        let down_ok = matches!((d.c_in, d.c_out, g.n), (16, 32, 4096..=98304))
            || (d.n == 1
                && matches!(
                    (d.c_in, d.c_out, g.n),
                    (32, 64, 4096..=98304) | (64, 64, 5184..=16384) | (64, 128, 1600..=25600)
                ));
        if down_ok { DOWN } else { return None }
    } else if s == 1 && matches!((d.c_in, d.c_out, g.n), (8, 16, 4096..=98304) | (16, 8, 4096..=98304)) {
        THIN
    } else if s == 1 && d.c_in.is_multiple_of(4) && d.c_out.is_multiple_of(16) {
        // 20-wide P5 strip (`4x20x32`, 7,296 B SMEM): `32->32` wins at all batches;
        // wider `64->64` / `192->192` fill the GPU at `B>1` (`1.5-2.0x` vs implicit GEMM).
        if oh == 20
            && ow == 20
            && (matches!((d.c_in, d.c_out), (32, 32))
                || (d.n > 1 && matches!((d.c_in, d.c_out), (64, 64) | (192, 192))))
        {
            COMPACT20
        } else if d.c_out.is_multiple_of(32)
            && ow.is_multiple_of(16)
            && matches!(
                (d.c_in, d.c_out, g.n),
                (32, 32, 6400..=98304) | (64, 64, 6400..=25600) | (128, 32 | 64, 6400..=25600)
            )
            // One image of `128->32` runs faster on `ROWS32`.
            && (d.n > 1 || (d.c_in, d.c_out) != (128, 32))
        {
            WIDE
        } else if matches!(
            (d.c_in, d.c_out, g.n),
            (16, 32, 960..=24576) | (32, 16 | 32 | 64, 960..=24576) | (64, 32 | 64, 1536..=12288)
        ) {
            SMALL
        } else {
            return None;
        }
    } else {
        return None;
    };
    let shape = silu_strip(mode);
    let min_h = if mode == COMPACT20 { 20 } else { 24 };
    let min_w = if mode == COMPACT20 { 20 } else { 32 };
    // Require the complete footprint, including an even input at stride two.
    // The axis limits also bound the dispatch grid on extreme aspect ratios.
    if !d.h.is_multiple_of(shape.rows * s)
        || !d.w.is_multiple_of(shape.cols * s)
        || !(min_h..=1024).contains(&oh)
        || !(min_w..=1024).contains(&ow)
        || d.n.saturating_mul(d.c_out / shape.channels) > 65_535
    {
        return None;
    }
    let chunk = if shape.rgb {
        if partition(g, tile) != (1, 27) {
            return None;
        }
        1
    } else {
        packets(g, tile)?
    };
    Some((mode, chunk))
}

// The caller validates buffers and selects the ordinary tile first.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_dispatch(
    ctx: &GpuContext,
    d: &Conv2dDesc,
    g: &GemmDesc,
    tile: TileConfig,
    x: &wgpu::Buffer,
    weight: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    res: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
) -> Result<bool> {
    if res.is_some() && ctx.caps().max_storage_buffers < 5 {
        return Ok(false);
    }
    let spec = Spec::new().f16(d.dtype == DType::F16);
    let (def, spec, shape, chunk) = if let Some(chunk) = packet_count(d, g, tile) {
        (if res.is_some() { &HALO_RES } else { &HALO }, spec, FLOW, chunk)
    } else if res.is_none()
        && let Some(chunk) = out3_packets(d, g, tile)
    {
        (if d.act == UnaryOp::Tanh { &HALO_OUT3_TANH } else { &HALO_OUT3 }, spec, OUT3, chunk)
    } else if let Some((mode, chunk)) = detector(d, g, tile) {
        let def = if res.is_some() { &HALO_SILU_RES } else { &HALO_SILU };
        (def, spec.u32("MODE", mode), silu_strip(mode), chunk)
    } else {
        return Ok(false);
    };
    if shape.smem_bytes() > ctx.caps().max_workgroup_storage {
        return Ok(false);
    }
    // A split GEMM may write back to an input only after all partials have
    // been computed. Do not turn that case into overlapping shader bindings.
    if y == x || y == weight || y == bias || res.is_some_and(|r| r == y) {
        return Ok(false);
    }
    let (h, w) = (d.h / shape.stride, d.w / shape.stride);
    let w4 = w / 4;
    let m_tiles = d.c_out / shape.channels;
    let z = d.n * m_tiles;
    let packets = if shape.rgb { 1 } else { d.c_in / 4 };
    let x_stride4 = if d.n > 1 { g.b.outer / 4 } else { 0 };
    let y_stride4 = d.c_out * h * w4;
    let x_end4 = (d.n - 1)
        .checked_mul(x_stride4)
        .and_then(|s| s.checked_add(g.b.offset / 4))
        .and_then(|s| s.checked_add(d.c_in * d.h * (d.w / 4)));
    let y_end4 = d.n.checked_mul(y_stride4);
    if x_end4.is_none_or(|v| v > u32::MAX as usize) || y_end4.is_none_or(|v| v > u32::MAX as usize) {
        return Ok(false);
    }
    let params =
        push_uz(Params::new(), &[h, w4, g.b.offset / 4, packets, chunk, m_tiles, x_stride4, y_stride4])?;
    let groups = [(w / shape.cols) as u32, (h / shape.rows) as u32, z as u32];
    let kernel = ctx.kernel(def, spec)?;
    let bufs_res = [x, weight, bias, y, res.unwrap_or(ctx.dummy())];
    ctx.dispatch(&kernel, &bufs_res[..4 + usize::from(res.is_some())], &params, groups)?;
    Ok(true)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::kernels::conv::{ConvInput, conv2d_input, conv2d_input_add};
    use crate::kernels::gemm::pick_config_conv;
    use crate::tests::{Rng, conv_desc, draw, f16_dtypes, private_gpu, sq, trace_names, upload_tensor};

    /// Compare a seeded halo convolution case against the detector reference.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_halo_case(
        ctx: &GpuContext,
        rng: &mut Rng,
        d: &Conv2dDesc,
        (oh, ow, stride): (usize, usize, usize),
        (residual, act, scale, want_name, want_split_base): (bool, HaloAct, f32, &str, bool),
        (channels, points, tol): (&[usize], &[(usize, usize)], f64),
    ) -> (
        Vec<f32>,
        Vec<f32>,
        crate::GpuTensor,
        crate::GpuTensor,
        crate::GpuTensor,
        ConvInput,
        GemmDesc,
        TileConfig,
    ) {
        let per_img = d.c_in * d.h * d.w;
        let n_stride = per_img + 8;
        let at = ConvInput { offset: 4, n_stride };
        let mut g = d.gemm_view(oh, ow, true);
        g.b.offset = at.offset;
        g.b.outer = at.n_stride;
        let tile = pick_config_conv(ctx, &g);
        let mut x = vec![f32::NAN; 4 + d.n * n_stride + 4];
        for bi in 0..d.n {
            let s = draw(rng, per_img, scale, d.dtype);
            x[4 + bi * n_stride..4 + bi * n_stride + per_img].copy_from_slice(&s);
        }
        let w = draw(rng, d.c_out * d.c_in * 9, scale, d.dtype);
        let b = draw(rng, d.c_out, scale, d.dtype);
        let r = draw(rng, d.n * d.c_out * oh * ow, scale, d.dtype);
        let upload = |v: &[f32]| upload_tensor(ctx, v, d.dtype);
        let (gx, gw, gb, gr) = (upload(&x), upload(&w), upload(&b), upload(&r));
        let poison = vec![f32::NAN; d.n * d.c_out * oh * ow];
        let run = || {
            let y = upload(&poison);
            let res = residual.then(|| gr.raw());
            let names = trace_names(ctx, || {
                let (x, w, b, y) = (gx.raw(), gw.raw(), gb.raw(), y.raw());
                if let Some(rb) = res {
                    conv2d_input_add(ctx, d, (x, at), w, Some(b), rb, y).unwrap();
                } else {
                    conv2d_input(ctx, d, (x, at), w, Some(b), y, None).unwrap();
                }
            });
            let values = y.to_vec().unwrap();
            assert!(values.iter().all(|v| v.is_finite()));
            (names, values)
        };
        let (names, baseline) = run();
        if want_split_base {
            assert!(names.iter().any(|n| n.starts_with("conv_split_finish")));
        } else {
            assert!(!names.iter().any(|n| n.starts_with("conv_halo")));
        }
        let _ng = folo_core::no_grad();
        let (names, actual) = run();
        assert_eq!(names, [want_name]);
        assert!(actual.iter().zip(&baseline).all(|(a, b)| a.to_bits() == b.to_bits()), "{d:?}");
        let mut batches = vec![0usize];
        if d.n > 1 {
            batches.push(d.n - 1);
        }
        for bi in batches {
            for &m in channels {
                for &(row, col) in points {
                    let out_idx = ((bi * d.c_out + m) * oh + row) * ow + col;
                    let mut sum = f64::from(b[m]) + if residual { f64::from(r[out_idx]) } else { 0.0 };
                    for k in 0..d.c_in * 9 {
                        let u = row * stride + k % 9 / 3;
                        let v = col * stride + k % 3;
                        if (1..=d.h).contains(&u) && (1..=d.w).contains(&v) {
                            sum += f64::from(x[4 + bi * n_stride + (k / 9 * d.h + u - 1) * d.w + v - 1])
                                * f64::from(w[m * d.c_in * 9 + k]);
                        }
                    }
                    let expected = match act {
                        HaloAct::Identity => sum,
                        HaloAct::Silu => sum / (1.0 + (-sum).exp()),
                        HaloAct::Tanh => sum.tanh(),
                    };
                    let value = f64::from(actual[out_idx]);
                    assert!(
                        (value - expected).abs() < tol,
                        "b={bi} m={m} ({row},{col}) {d:?}: got {value} vs {expected}"
                    );
                }
            }
        }
        (x, baseline, gx, gw, gb, at, g, tile)
    }

    #[test]
    fn only_complete_strips_and_complete_split_packets() {
        let d = conv_desc((1, 64, 96, 320, 64, 1, sq(3, 1, 1)), UnaryOp::Identity, DType::F32);
        let plan = |d: &Conv2dDesc, offset| {
            let mut g = d.gemm_view(d.h, d.w, true);
            g.b.offset = offset;
            packet_count(d, &g, TileConfig::MEDIUM)
        };
        for (desc, off, want) in [
            (d.clone(), 4, Some(8)),
            (Conv2dDesc { h: 192, w: 640, ..d.clone() }, 0, Some(16)),
            (Conv2dDesc { h: 64, w: 64, ..d.clone() }, 0, Some(4)),
            (d.clone(), 1, None),
            (Conv2dDesc { h: 24, w: 160, c_in: 128, c_out: 128, ..d.clone() }, 0, Some(4)),
            (Conv2dDesc { h: 64, c_out: 96, ..d.clone() }, 0, Some(16)),
            (Conv2dDesc { n: 2, ..d.clone() }, 0, Some(16)),
            (Conv2dDesc { c_in: 32, c_out: 32, h: 256, w: 256, ..d.clone() }, 0, Some(8)),
            (Conv2dDesc { c_in: 64, c_out: 32, h: 256, w: 256, ..d.clone() }, 0, Some(16)),
            (Conv2dDesc { c_in: 32, c_out: 32, h: 384, w: 640, ..d.clone() }, 0, Some(8)),
        ] {
            assert_eq!(plan(&desc, off), want, "{desc:?} off={off}");
        }
        let low = Conv2dDesc { h: 64, w: 64, ..d.clone() };
        assert_eq!(packet_count(&low, &low.gemm_view(low.h, low.w, true), TileConfig::SMALL_16K), Some(2));
        assert!(FLOW.smem_bytes() <= 16_384);
        assert!(OUT3.smem_bytes() <= 16_384);
        for mode in 0..=MAX_SILU_MODE {
            assert!(silu_strip(mode).smem_bytes() <= 16_384, "mode={mode}");
        }
        let out3_plan = |desc: &Conv2dDesc, offset| {
            let mut g = desc.gemm_view(desc.h, desc.w, true);
            g.b.offset = offset;
            out3_packets(desc, &g, TileConfig::ROWS16)
        };
        let out3_base = conv_desc((1, 32, 256, 256, 3, 1, sq(3, 1, 1)), UnaryOp::Tanh, DType::F32);
        for (desc, off, want) in [
            (out3_base.clone(), 0, Some(8)),
            (Conv2dDesc { act: UnaryOp::Identity, ..out3_base.clone() }, 4, Some(8)),
            (Conv2dDesc { c_in: 64, h: 64, w: 64, ..out3_base.clone() }, 0, Some(8)),
            (Conv2dDesc { n: 16, c_in: 32, h: 256, w: 256, ..out3_base.clone() }, 0, Some(8)),
            (Conv2dDesc { c_in: 16, h: 384, w: 640, ..out3_base.clone() }, 0, Some(4)),
            (out3_base.clone(), 1, None),
            (Conv2dDesc { c_out: 4, ..out3_base.clone() }, 0, None),
            (Conv2dDesc { c_in: 8, ..out3_base.clone() }, 0, None),
            (Conv2dDesc { h: 252, ..out3_base.clone() }, 0, None),
            (Conv2dDesc { w: 240, ..out3_base.clone() }, 0, None),
            (Conv2dDesc { h: 32, w: 64, ..out3_base.clone() }, 0, None),
            (Conv2dDesc { act: UnaryOp::Silu, ..out3_base }, 0, None),
        ] {
            assert_eq!(out3_plan(&desc, off), want, "out3 {desc:?} off={off}");
        }
        for other in [
            Conv2dDesc { h: 64, ..d.clone() },
            Conv2dDesc { h: 32, w: 64, ..d.clone() },
            Conv2dDesc { h: 22, ..d.clone() },
            Conv2dDesc { h: 95, ..d.clone() },
            Conv2dDesc { w: 316, ..d.clone() },
            Conv2dDesc { h: 32, w: 32, ..d.clone() },
            Conv2dDesc { n: 0, ..d.clone() },
            Conv2dDesc { n: 65_536, ..d.clone() },
            Conv2dDesc { groups: 2, ..d.clone() },
            Conv2dDesc { c_in: 80, ..d.clone() },
            Conv2dDesc { c_out: 48, ..d.clone() },
            Conv2dDesc { win: sq(3, 2, 1), ..d.clone() },
            Conv2dDesc { act: UnaryOp::Silu, ..d },
        ] {
            assert_eq!(plan(&other, 0), None, "{other:?}");
        }
    }

    #[test]
    fn shifted_input_and_residual_match_the_original_splits() {
        let ctx = private_gpu!();
        ctx.set_tensor_cores(false);
        let mut rng = Rng::new(91477);
        const SIDE: usize = 64;
        const N: usize = SIDE * SIDE;
        for &dtype in f16_dtypes(&ctx) {
            let tol = if dtype == DType::F16 { 5e-4 } else { 2e-6 };
            for batch in [1usize, 4] {
                let d = conv_desc((batch, 64, SIDE, SIDE, 64, 1, sq(3, 1, 1)), UnaryOp::Identity, dtype);
                for residual in [false, true] {
                    if (residual && ctx.caps().max_storage_buffers < 5)
                        || FLOW.smem_bytes() > ctx.caps().max_workgroup_storage
                    {
                        continue;
                    }
                    let want = if residual { HALO_RES.name } else { HALO.name };
                    let (x, baseline, gx, gw, gb, at, g, tile) = check_halo_case(
                        &ctx,
                        &mut rng,
                        &d,
                        (SIDE, SIDE, 1),
                        (residual, HaloAct::Identity, 0.1, want, batch == 1),
                        (
                            &[0, 7, 8, 31, 32, 63],
                            &[(0, 0), (0, 63), (1, 3), (2, 31), (3, 32), (62, 60), (63, 0), (63, 63)],
                            tol,
                        ),
                    );
                    assert!(packet_count(&d, &g, tile).is_some());
                    if !residual && batch == 1 {
                        let _ng = folo_core::no_grad();
                        let aliased = upload_tensor(&ctx, &x, dtype);
                        let (io, src, filter, bias) = (aliased.raw(), gx.raw(), gw.raw(), gb.raw());
                        for (input, w, b, res) in [
                            (io, filter, bias, None),
                            (src, io, bias, None),
                            (src, filter, io, None),
                            (src, filter, bias, Some(io)),
                        ] {
                            assert!(!try_dispatch(&ctx, &d, &g, tile, input, w, b, res, io).unwrap());
                        }
                        let names = trace_names(&ctx, || {
                            conv2d_input(&ctx, &d, (io, at), gw.raw(), Some(gb.raw()), io, None).unwrap();
                        });
                        assert!(names.iter().any(|n| n.starts_with("conv_split_finish")));
                        let result = aliased.to_vec().unwrap();
                        assert!(
                            result[..64 * N].iter().zip(&baseline).all(|(a, b)| a.to_bits() == b.to_bits())
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn vae_32ch_and_out3_strips_match_implicit_gemm() {
        let ctx = private_gpu!();
        ctx.set_tensor_cores(false);
        let mut rng = Rng::new(71309);
        const SIDE: usize = 64;
        for &dtype in f16_dtypes(&ctx) {
            let tol = if dtype == DType::F16 { 5e-4 } else { 2e-6 };
            for (c_in, c_out, batch, residual) in
                [(32, 32, 1, false), (32, 32, 4, true), (64, 32, 1, false), (64, 32, 2, true)]
            {
                if (residual && ctx.caps().max_storage_buffers < 5)
                    || FLOW.smem_bytes() > ctx.caps().max_workgroup_storage
                {
                    continue;
                }
                let d = conv_desc((batch, c_in, SIDE, SIDE, c_out, 1, sq(3, 1, 1)), UnaryOp::Identity, dtype);
                let want = if residual { HALO_RES.name } else { HALO.name };
                let (_, _, _, _, _, _, g, tile) = check_halo_case(
                    &ctx,
                    &mut rng,
                    &d,
                    (SIDE, SIDE, 1),
                    (residual, HaloAct::Identity, 0.1, want, false),
                    (&[0, 15, 31], &[(0, 0), (0, SIDE - 1), (1, 3), (SIDE - 1, SIDE - 1)], tol),
                );
                assert!(packet_count(&d, &g, tile).is_some());
            }
            if OUT3.smem_bytes() > ctx.caps().max_workgroup_storage {
                continue;
            }
            for (c_in, batch, act, halo_act, want) in [
                (32, 1, UnaryOp::Identity, HaloAct::Identity, HALO_OUT3.name),
                (32, 1, UnaryOp::Tanh, HaloAct::Tanh, HALO_OUT3_TANH.name),
                (32, 2, UnaryOp::Tanh, HaloAct::Tanh, HALO_OUT3_TANH.name),
                (64, 1, UnaryOp::Tanh, HaloAct::Tanh, HALO_OUT3_TANH.name),
            ] {
                let d = conv_desc((batch, c_in, SIDE, SIDE, 3, 1, sq(3, 1, 1)), act, dtype);
                let (x, _, _gx, gw, gb, _, g, tile) = check_halo_case(
                    &ctx,
                    &mut rng,
                    &d,
                    (SIDE, SIDE, 1),
                    (false, halo_act, 0.15, want, false),
                    (&[0, 1, 2], &[(0, 0), (0, SIDE - 1), (3, 17), (SIDE - 1, SIDE - 1)], tol),
                );
                assert!(out3_packets(&d, &g, tile).is_some());
                let _ng = folo_core::no_grad();
                let aliased = upload_tensor(&ctx, &x, dtype);
                assert!(
                    !try_dispatch(&ctx, &d, &g, tile, aliased.raw(), gw.raw(), gb.raw(), None, aliased.raw())
                        .unwrap()
                );
                if act == UnaryOp::Tanh && batch == 1 && c_in == 32 {
                    let mut x_edge = vec![0.0f32; c_in * SIDE * SIDE];
                    x_edge[0] = f32::NAN;
                    x_edge[4] = f32::INFINITY;
                    x_edge[8] = f32::NEG_INFINITY;
                    let mut w_edge = vec![0.0f32; 3 * c_in * 9];
                    for m in 0..3 {
                        w_edge[m * c_in * 9 + 4] = 1.0; // identity center tap on channel 0
                    }
                    let gx_edge = upload_tensor(&ctx, &x_edge, dtype);
                    let gw_edge = upload_tensor(&ctx, &w_edge, dtype);
                    let gb_zero = upload_tensor(&ctx, &[0.0f32; 3], dtype);
                    let gy_edge = upload_tensor(&ctx, &vec![0.0f32; 3 * SIDE * SIDE], dtype);
                    let names = trace_names(&ctx, || {
                        conv2d_input(
                            &ctx,
                            &d,
                            (gx_edge.raw(), ConvInput { offset: 0, n_stride: 0 }),
                            gw_edge.raw(),
                            Some(gb_zero.raw()),
                            gy_edge.raw(),
                            None,
                        )
                        .unwrap();
                    });
                    assert_eq!(names, [HALO_OUT3_TANH.name]);
                    let out = gy_edge.to_vec().unwrap();
                    for m in 0..3 {
                        let base = m * SIDE * SIDE;
                        assert!(out[base].is_nan(), "conv_halo_out3_tanh must preserve NaN ({dtype:?})");
                        assert_eq!(out[base + 4], 1.0, "conv_halo_out3_tanh(+Inf) ({dtype:?})");
                        assert_eq!(out[base + 8], -1.0, "conv_halo_out3_tanh(-Inf) ({dtype:?})");
                    }
                }
            }
        }
        if ctx.caps().shader_f16
            && ctx.caps().coop_f16
            && OUT3.smem_bytes() <= ctx.caps().max_workgroup_storage
        {
            let d = conv_desc((1, 32, SIDE, SIDE, 3, 1, sq(3, 1, 1)), UnaryOp::Tanh, DType::F16);
            let gx = upload_tensor(&ctx, &draw(&mut rng, 32 * SIDE * SIDE, 0.1, DType::F16), DType::F16);
            let gw = upload_tensor(&ctx, &draw(&mut rng, 3 * 32 * 9, 0.1, DType::F16), DType::F16);
            let gb = upload_tensor(&ctx, &draw(&mut rng, 3, 0.1, DType::F16), DType::F16);
            let gy_ref = upload_tensor(&ctx, &vec![0.0f32; 3 * SIDE * SIDE], DType::F16);
            let gy_tc = upload_tensor(&ctx, &vec![0.0f32; 3 * SIDE * SIDE], DType::F16);
            let _ng = folo_core::no_grad();
            conv2d_input(
                &ctx,
                &d,
                (gx.raw(), ConvInput { offset: 0, n_stride: 0 }),
                gw.raw(),
                Some(gb.raw()),
                gy_ref.raw(),
                None,
            )
            .unwrap();
            ctx.set_tensor_cores(true);
            let names = trace_names(&ctx, || {
                conv2d_input(
                    &ctx,
                    &d,
                    (gx.raw(), ConvInput { offset: 0, n_stride: 0 }),
                    gw.raw(),
                    Some(gb.raw()),
                    gy_tc.raw(),
                    None,
                )
                .unwrap();
            });
            ctx.set_tensor_cores(false);
            assert_eq!(names, [HALO_OUT3_TANH.name]);
            let (got, want) = (gy_tc.to_vec().unwrap(), gy_ref.to_vec().unwrap());
            assert!(got.iter().all(|v| v.is_finite()));
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}
