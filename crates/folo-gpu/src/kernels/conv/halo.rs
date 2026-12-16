//! Direct 3×3 inference. A workgroup shares a patch including its halo, then
//! combines the implicit GEMM's exact K chunks in registers.

#[cfg(test)]
mod detector_tests;
mod shader;

use std::fmt::Write as _;

use super::{Conv2dDesc, split};
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::gemm::{GemmDesc, TileConfig};
use crate::kernels::pooling::Window2d;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};
use crate::{DType, UnaryOp};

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

// Fixed shapes keep the generator bounded, including for on-disk kernel lists.
// 3×3 filters on RGB have 27 scalar taps. All other strips use 9 vectors
// for each packet of four input channels.
const RGB: u32 = 0;
const DOWN: u32 = 1;
const THIN: u32 = 2;
const SMALL: u32 = 3;

fn silu_strip(mode: u32) -> Strip {
    match mode {
        RGB => Strip { channels: 16, stride: 2, rgb: true, ..FLOW },
        DOWN => Strip { rows: 4, cols: 8, stride: 2, ..FLOW },
        THIN => Strip { rows: 4, cols: 16, channels: 8, ..FLOW },
        _ => Strip { cols: 8, channels: 16, lanes: 2, ..FLOW },
    }
}

pub(super) static HALO: KernelDef = KernelDef {
    name: "conv_halo",
    storage: &[Access::Read, Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Generated(|_| shader(false)),
};

pub(super) static HALO_RES: KernelDef = KernelDef {
    name: "conv_halo_res",
    storage: &[Access::Read, Access::Read, Access::Read, Access::ReadWrite, Access::Read],
    source: Source::Generated(|_| shader(true)),
};

pub(super) static HALO_SILU: KernelDef = KernelDef {
    name: "conv_halo_silu",
    storage: &[Access::Read, Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Generated(|spec| shader::detector(silu_strip(spec.get_u32("MODE", SMALL)))),
};

fn partition(g: &GemmDesc, tile: TileConfig) -> (usize, usize) {
    let groups = g.m.div_ceil(tile.bm as usize) * g.n.div_ceil(tile.bn as usize);
    split::plan(tile.bk as usize, g.k, groups, 1, g.m * g.n, None)
}

// A packet must never straddle an ordinary K boundary, including
// the last chunk. Reject uneven splits as well.
fn packets(g: &GemmDesc, tile: TileConfig) -> Option<usize> {
    let (parts, chunk) = partition(g, tile);
    (chunk.is_multiple_of(36) && parts * chunk == g.k).then_some(chunk / 36)
}

fn packet_count(d: &Conv2dDesc, g: &GemmDesc, tile: TileConfig) -> Option<usize> {
    if d.n != 1
        || d.groups != 1
        || d.win != Window2d::square(3, 1, 1)
        || d.act != UnaryOp::Identity
        || !(3840..=131072).contains(&g.n)
        || !matches!(d.c_in, 64 | 96 | 128 | 192 | 256)
        || !matches!(d.c_out, 64 | 96 | 128)
        || d.h < 24
        || d.w < 64
        || !d.h.is_multiple_of(2)
        || !d.w.is_multiple_of(32)
        || !g.b.offset.is_multiple_of(4)
    {
        return None;
    }
    packets(g, tile)
}

fn detector(d: &Conv2dDesc, g: &GemmDesc, tile: TileConfig) -> Option<(u32, usize)> {
    let s = d.win.stride.0;
    if d.n != 1
        || d.groups != 1
        || d.act != UnaryOp::Silu
        || !matches!(s, 1 | 2)
        || d.win != Window2d::square(3, s, 1)
        || !g.b.offset.is_multiple_of(4)
    {
        return None;
    }
    let mode = match (s, d.c_in, d.c_out, g.n) {
        (2, 3, 16, 16384..=393216) => RGB,
        (2, 16, 32, 4096..=98304) | (2, 64, 64, 5184..=16384) => DOWN,
        (1, 8, 16, 4096..=98304) | (1, 16, 8, 4096..=98304) => THIN,
        (1, 16, 32, 960..=24576) | (1, 32, 16 | 32 | 64, 960..=24576) | (1, 64, 32 | 64, 1536..=12288) => {
            SMALL
        }
        _ => return None,
    };
    let shape = silu_strip(mode);
    // Require the complete footprint, including an even input at stride two.
    // The axis limits also bound the dispatch grid on extreme aspect ratios.
    if !d.h.is_multiple_of(shape.rows * s)
        || !d.w.is_multiple_of(shape.cols * s)
        || !(24..=1024).contains(&(d.h / s))
        || !(32..=1024).contains(&(d.w / s))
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
    let spec = Spec::new().f16(d.dtype == DType::F16);
    let (def, spec, shape, chunk) = if let Some(chunk) = packet_count(d, g, tile) {
        (if res.is_some() { &HALO_RES } else { &HALO }, spec, FLOW, chunk)
    } else if res.is_none()
        && let Some((mode, chunk)) = detector(d, g, tile)
    {
        (&HALO_SILU, spec.u32("MODE", mode), silu_strip(mode), chunk)
    } else {
        return Ok(false);
    };
    // A split GEMM may write back to an input only after all partials have
    // been computed. Do not turn that case into overlapping shader bindings.
    if y == x || y == weight || y == bias || res.is_some_and(|r| r == y) {
        return Ok(false);
    }
    let (h, w) = (d.h / shape.stride, d.w / shape.stride);
    let packets = if shape.rgb { 1 } else { d.c_in / 4 };
    let params = Params::new().uz(h)?.uz(w / 4)?.uz(g.b.offset / 4)?.uz(packets)?.uz(chunk)?;
    let groups = [(w / shape.cols) as u32, (h / shape.rows) as u32, (d.c_out / shape.channels) as u32];
    let kernel = ctx.kernel(def, spec)?;
    if let Some(r) = res {
        ctx.dispatch(&kernel, &[x, weight, bias, y, r], &params, groups)?;
    } else {
        ctx.dispatch(&kernel, &[x, weight, bias, y], &params, groups)?;
    }
    Ok(true)
}

fn shader(res: bool) -> String {
    let mut src = String::from(
        r#"@group(0) @binding(1) var<storage, read> X: array<vec4<T>>;
@group(0) @binding(2) var<storage, read> W: array<vec4<T>>;
@group(0) @binding(3) var<storage, read> B: array<T>;
@group(0) @binding(4) var<storage, read_write> Y: array<vec4<T>>;
"#,
    );
    if res {
        src.push_str("@group(0) @binding(5) var<storage, read> R: array<vec4<T>>;\n");
    }
    src.push_str(
        r#"
// Filter packet [32 outputs, 4 inputs, 3, 3] = 288 vec4s.
// Image packet [4 inputs, 4 rows, 10 vectors] includes both halo rows
// and one vector on each side. A boundary vector contributes one lane.
var<workgroup> filter_tile: array<vec4<f32>, 288>;
var<workgroup> strip: array<vec4<f32>, 160>;

fn load_filter(i: u32, m0: u32, packets: u32, p: u32) {
    filter_tile[i] = vec4<f32>(W[((m0 + i / 9u) * packets + p) * 9u + i % 9u]);
}

fn load_strip(i: u32, x0: u32, y0: u32, p: u32, h: u32, w4: u32, offset: u32) {
    let y = y0 + (i / 10u) % 4u - 1u;
    let x = x0 + i % 10u - 1u;
    var v = vec4<f32>(0.);
    if (x < w4 && y < h) {
        v = vec4<f32>(X[offset + ((4u * p + i / 40u) * h + y) * w4 + x]);
    }
    strip[i] = v;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let h = pu(0u); let w4 = pu(1u); let offset = pu(2u);
    let packets = pu(3u); let chunk = pu(4u);
    let x0 = group.x * 8u; let y0 = group.y * 2u; let m0 = group.z * 32u;
    let oc = lid / 16u; let row = (lid / 8u) % 2u; let col = lid % 8u;
    let first = row * 10u + col;
    var total0 = vec4<f32>(0.); var total1 = total0;
    var total2 = total0; var total3 = total0;
    for (var start = 0u; start < packets; start += chunk) {
        var a0 = vec4<f32>(0.); var a1 = a0; var a2 = a0; var a3 = a0;
        for (var p = start; p < start + chunk; p++) {
            // The 128 threads load 288 weight vectors and 160 image
            // vectors. Spell out both rounds and handle both tails together.
            load_filter(lid, m0, packets, p);
            load_filter(lid + 128u, m0, packets, p);
            load_strip(lid, x0, y0, p, h, w4, offset);
            if (lid < 32u) {
                load_filter(lid + 256u, m0, packets, p);
                load_strip(lid + 128u, x0, y0, p, h, w4, offset);
            }
            workgroupBarrier();
"#,
    );
    shader::products(&mut src, FLOW);
    src.push_str("workgroupBarrier();\n}\n");
    // Preserve the ordinary assign-then-add reduction, including signed zeros.
    for i in 0..4 {
        let _ = writeln!(src, "total{i} = select(total{i} + a{i}, a{i}, start == 0u);");
    }
    src.push_str("}\n");
    let extra = if res { " + vec4<f32>(R[j])" } else { "" };
    for i in 0..4 {
        let channel = 8 * i;
        let _ = writeln!(
            src,
            "{{
            let m = m0 + oc + {channel}u;
            let j = (m * h + y0 + row) * w4 + x0 + col;
            Y[j] = vec4<T>(total{i} + vec4<f32>(f32(B[m])){extra});
        }}"
        );
    }
    src.push_str("}\n");
    src
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::conv::{ConvInput, conv2d_input, conv2d_input_add};
    use crate::kernels::gemm::pick_config_conv;
    use crate::tests::{Rng, conv_desc, draw, f16_dtypes, private_gpu, sq, trace_names, upload_tensor};

    #[test]
    fn only_complete_strips_and_complete_split_packets() {
        let d = conv_desc((1, 64, 96, 320, 64, 1, sq(3, 1, 1)), UnaryOp::Identity, DType::F32);
        let plan = |d: &Conv2dDesc, offset| {
            let mut g = d.gemm_view(d.h, d.w, true);
            g.b.offset = offset;
            packet_count(d, &g, TileConfig::MEDIUM)
        };
        assert_eq!(plan(&d, 4), Some(8));
        assert_eq!(plan(&Conv2dDesc { h: 192, w: 640, ..d.clone() }, 0), Some(16));
        assert_eq!(plan(&Conv2dDesc { h: 64, w: 64, ..d.clone() }, 0), Some(4));
        let low = Conv2dDesc { h: 64, w: 64, ..d.clone() };
        let g = low.gemm_view(low.h, low.w, true);
        assert_eq!(packet_count(&low, &g, TileConfig::SMALL_16K), Some(2));
        assert_eq!(plan(&d, 1), None);
        // The smallest full image strip used at the coarse camera scale.
        let camera = Conv2dDesc { h: 24, w: 160, c_in: 128, c_out: 128, ..d.clone() };
        assert_eq!(plan(&camera, 0), Some(4));
        // Three output-channel groups and one full reduction.
        assert_eq!(plan(&Conv2dDesc { h: 64, c_out: 96, ..d.clone() }, 0), Some(16));
        // 160 groups request 3 slices of 192 taps. A packet is 36 taps.
        for other in [
            Conv2dDesc { h: 64, ..d.clone() },
            Conv2dDesc { h: 32, w: 64, ..d.clone() },
            Conv2dDesc { h: 22, ..d.clone() },
            Conv2dDesc { h: 95, ..d.clone() },
            Conv2dDesc { w: 316, ..d.clone() },
            Conv2dDesc { h: 32, w: 32, ..d.clone() },
            Conv2dDesc { n: 2, ..d.clone() },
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
            let d = conv_desc((1, 64, SIDE, SIDE, 64, 1, sq(3, 1, 1)), UnaryOp::Identity, dtype);
            let mut g = d.gemm_view(SIDE, SIDE, true);
            let at = ConvInput { offset: 4, n_stride: 64 * N };
            g.b.offset = at.offset;
            let tile = pick_config_conv(&ctx, &g);
            // A 16 KiB adapter can choose BK=8 and eight shorter chunks.
            assert!(packet_count(&d, &g, tile).is_some());
            let mut x = draw(&mut rng, 64 * N + 8, 0.1, dtype);
            x[..4].fill(f32::NAN);
            x[4 + 64 * N..].fill(f32::NAN);
            let w = draw(&mut rng, 64 * 64 * 9, 0.1, dtype);
            let b = draw(&mut rng, 64, 0.1, dtype);
            let r = draw(&mut rng, 64 * N, 0.1, dtype);
            let upload = |v: &[f32]| upload_tensor(&ctx, v, dtype);
            let (gx, gw, gb, gr) = (upload(&x), upload(&w), upload(&b), upload(&r));
            let poison = vec![f32::NAN; 64 * N];
            for residual in [false, true] {
                if residual && ctx.caps().max_storage_buffers < 5 {
                    continue;
                }
                let run = |direct: bool| {
                    let y = upload(&poison);
                    let res = residual.then(|| gr.raw());
                    let names = trace_names(&ctx, || {
                        let (x, w, b, y) = (gx.raw(), gw.raw(), gb.raw(), y.raw());
                        if direct {
                            assert!(try_dispatch(&ctx, &d, &g, tile, x, w, b, res, y).unwrap());
                        } else if let Some(res) = res {
                            conv2d_input_add(&ctx, &d, (x, at), w, Some(b), res, y).unwrap();
                        } else {
                            conv2d_input(&ctx, &d, (x, at), w, Some(b), y, None).unwrap();
                        }
                    });
                    let values = y.to_vec().unwrap();
                    assert!(values.iter().all(|x| x.is_finite()));
                    (names, values)
                };
                let (names, baseline) = run(false);
                assert!(names.iter().any(|n| n.starts_with("conv_split_finish")));
                let _ng = folo_core::no_grad();
                let automatic = ctx.summary().vendor == 0x10de && ctx.summary().backend == "Vulkan";
                let (names, actual) = run(!automatic);
                assert_eq!(names, [if residual { HALO_RES.name } else { HALO.name }]);
                if automatic {
                    assert!(actual.iter().zip(&baseline).all(|(x, y)| x.to_bits() == y.to_bits()));
                }
                if !residual {
                    // Split-K finishes after every input read. The direct kernel
                    // cannot bind one buffer as both input and destination.
                    let aliased = upload(&x);
                    let io = aliased.raw();
                    let (src, filter, bias) = (gx.raw(), gw.raw(), gb.raw());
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
                    assert!(result[..64 * N].iter().zip(&baseline).all(|(x, y)| x.to_bits() == y.to_bits()));
                }
                // Independent scalar reference for corners, interior tile seams,
                // both lane groups, both output-channel tiles and both epilogues.
                let tol = if dtype == DType::F16 { 5e-4 } else { 2e-6 };
                for m in [0, 7, 8, 31, 32, 63] {
                    for (i, j) in [(0, 0), (0, 63), (1, 3), (2, 31), (3, 32), (62, 60), (63, 0), (63, 63)] {
                        let index = m * N + i * SIDE + j;
                        let mut expected = f64::from(b[m]);
                        if residual {
                            expected += f64::from(r[index]);
                        }
                        for c in 0..64 {
                            for tap in 0..9 {
                                let (u, v) = (i + tap / 3, j + tap % 3);
                                if (1..=SIDE).contains(&u) && (1..=SIDE).contains(&v) {
                                    let pixel = x[4 + c * N + (u - 1) * SIDE + v - 1];
                                    expected += f64::from(pixel) * f64::from(w[(m * 64 + c) * 9 + tap]);
                                }
                            }
                        }
                        assert!((f64::from(actual[index]) - expected).abs() < tol, "{m} {i} {j}");
                    }
                }
            }
        }
    }
}
