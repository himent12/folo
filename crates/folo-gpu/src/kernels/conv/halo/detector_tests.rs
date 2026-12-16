//! Dispatch boundaries and bitwise comparisons for the detector strips.

use super::*;
use crate::kernels::conv::{ConvInput, conv2d_input};
use crate::kernels::gemm::pick_config_conv;
use crate::tests::{Rng, conv_desc, draw, f16_dtypes, private_gpu, sq, trace_names, upload_tensor};

#[test]
fn detector_strips_require_complete_inputs_and_exact_chunks() {
    let plan = |d: &Conv2dDesc, offset| {
        let (h, w) = d.output().unwrap();
        let mut g = d.gemm_view(h, w, true);
        g.b.offset = offset;
        detector(d, &g, TileConfig::SMALL)
    };
    let make =
        |ci, co, h, w, s| conv_desc((1, ci, h * s, w * s, co, 1, sq(3, s, 1)), UnaryOp::Silu, DType::F32);
    let stem = make(3, 16, 192, 320, 2);
    assert_eq!(plan(&stem, 4), Some((RGB, 1)));
    assert_eq!(plan(&make(16, 32, 96, 160, 2), 0), Some((DOWN, 4)));
    assert_eq!(plan(&make(64, 64, 80, 80, 2), 0), Some((DOWN, 4)));
    assert_eq!(plan(&make(16, 8, 160, 160, 1), 0), Some((THIN, 4)));
    assert_eq!(plan(&make(8, 16, 160, 160, 1), 0), Some((THIN, 2)));
    assert_eq!(plan(&make(32, 32, 40, 40, 1), 0), Some((SMALL, 4)));
    assert_eq!(plan(&stem, 1), None);
    // The same shape can take either path. SMALL splits a four-channel
    // packet, while MEDIUM keeps the four 144-tap chunks intact.
    let d = make(64, 64, 64, 160, 2);
    let g = d.gemm_view(64, 160, true);
    assert_eq!(partition(&g, TileConfig::SMALL), (3, 192));
    assert_eq!(detector(&d, &g, TileConfig::SMALL), None);
    assert_eq!(partition(&g, TileConfig::MEDIUM), (4, 144));
    assert_eq!(detector(&d, &g, TileConfig::MEDIUM), Some((DOWN, 4)));
    for bad in [
        // An odd input can still round up to a complete output tile.
        Conv2dDesc { h: stem.h - 1, ..stem.clone() },
        Conv2dDesc { w: stem.w - 1, ..stem.clone() },
        Conv2dDesc { n: 2, ..stem.clone() },
        Conv2dDesc { act: UnaryOp::Identity, ..stem },
        make(3, 16, 192, 304, 2),
        make(16, 8, 160, 152, 1),
        make(16, 32, 94, 160, 2),
        make(32, 64, 52, 52, 1),
        make(64, 64, 48, 80, 2),
        make(128, 128, 40, 40, 2),
    ] {
        assert_eq!(plan(&bad, 0), None, "{bad:?}");
    }
}

// Rows include a horizontal halo, two vertical borders, multiple channel
// groups and shifted slices. NaNs surround the valid input and poison
// both output buffers so a missing store cannot copy the reference.
#[test]
fn detector_strips_match_implicit_gemm_and_partial_order() {
    let ctx = private_gpu!();
    ctx.set_tensor_cores(false);
    let mut rng = Rng::new(37601);
    for &dtype in f16_dtypes(&ctx) {
        for (ci, co, h, w, stride, mode) in [
            (3, 16, 96, 192, 2, RGB),
            (16, 32, 64, 80, 2, DOWN),
            (64, 64, 80, 96, 2, DOWN),
            (16, 8, 64, 80, 1, THIN),
            (8, 16, 64, 80, 1, THIN),
            (32, 16, 40, 40, 1, SMALL),
            (64, 64, 40, 40, 1, SMALL),
        ] {
            let (ih, iw) = (stride * h, stride * w);
            let d = conv_desc((1, ci, ih, iw, co, 1, sq(3, stride, 1)), UnaryOp::Silu, dtype);
            let n = ih * iw * ci;
            let at = ConvInput { offset: 4, n_stride: n };
            let mut g = d.gemm_view(h, w, true);
            g.b.offset = at.offset;
            let tile = pick_config_conv(&ctx, &g);
            assert_eq!(detector(&d, &g, tile).map(|p| p.0), Some(mode));
            let mut x = draw(&mut rng, n + 8, 0.15, dtype);
            x[..4].fill(f32::NAN);
            x[n + 4..].fill(f32::NAN);
            let wt = draw(&mut rng, co * ci * 9, 0.15, dtype);
            let bias = draw(&mut rng, co, 0.15, dtype);
            let upload = |v: &[f32]| upload_tensor(&ctx, v, dtype);
            let (gx, gw, gb) = (upload(&x), upload(&wt), upload(&bias));
            let (input, weight, b) = (gx.raw(), gw.raw(), gb.raw());
            let run = |direct: bool| {
                let y = upload(&vec![f32::NAN; co * h * w]);
                let names = trace_names(&ctx, || {
                    if direct {
                        assert!(try_dispatch(&ctx, &d, &g, tile, input, weight, b, None, y.raw()).unwrap());
                    } else {
                        conv2d_input(&ctx, &d, (input, at), weight, Some(b), y.raw(), None).unwrap();
                    }
                });
                let values = y.to_vec().unwrap();
                assert!(values.iter().all(|x| x.is_finite()));
                (names, values)
            };
            let (names, expected) = run(false);
            assert!(!names.contains(&HALO_SILU.name));
            let _ng = folo_core::no_grad();
            let automatic = ctx.summary().vendor == 0x10de && ctx.summary().backend == "Vulkan";
            let (names, got) = run(!automatic);
            assert_eq!(names, [HALO_SILU.name]);
            if automatic {
                assert!(got.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()), "{d:?}");
            }
            assert!(!try_dispatch(&ctx, &d, &g, tile, input, weight, b, None, input).unwrap());
            let y = upload(&vec![0.; co * h * w]);
            assert!(!try_dispatch(&ctx, &d, &g, tile, input, weight, b, Some(input), y.raw()).unwrap());

            // Independent scalar convolution at image corners and strip seams.
            let tol = if dtype == DType::F16 { 0.001 } else { 3e-6 };
            for m in [0, co / 2 - 1, co - 1] {
                for (r, c) in [(0, 0), (0, w - 1), (1, 3), (2, 8), (4, 31), (h - 1, 0), (h - 1, w - 1)] {
                    let mut sum = f64::from(bias[m]);
                    for k in 0..ci * 9 {
                        let row = r * stride + k % 9 / 3;
                        let col = c * stride + k % 3;
                        if (1..=ih).contains(&row) && (1..=iw).contains(&col) {
                            sum += f64::from(x[4 + (k / 9 * ih + row - 1) * iw + col - 1])
                                * f64::from(wt[m * ci * 9 + k]);
                        }
                    }
                    let value = f64::from(got[(m * h + r) * w + c]);
                    assert!((value - sum / (1. + (-sum).exp())).abs() < tol, "{m} {r} {c}");
                }
            }
        }
    }
}
