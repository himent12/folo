//! Dispatch boundaries and bitwise comparisons for the detector strips.

use super::*;
use crate::kernels::conv::{ConvInput, conv2d_input, conv2d_input_add};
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
        |n, ci, co, h, w, s| conv_desc((n, ci, h * s, w * s, co, 1, sq(3, s, 1)), UnaryOp::Silu, DType::F32);
    let stem = make(1, 3, 16, 192, 320, 2);
    assert_eq!(plan(&stem, 4), Some((RGB, 1)));
    assert_eq!(plan(&make(16, 3, 16, 192, 320, 2), 4), Some((RGB, 1)));
    assert_eq!(plan(&make(1, 16, 32, 96, 160, 2), 0), Some((DOWN, 4)));
    assert_eq!(plan(&make(16, 16, 32, 96, 160, 2), 0), Some((DOWN, 4)));
    assert_eq!(plan(&make(1, 32, 64, 160, 160, 2), 0), Some((DOWN, 8)));
    assert_eq!(plan(&make(1, 64, 64, 80, 80, 2), 0), Some((DOWN, 4)));
    let down3 = make(1, 64, 128, 80, 80, 2);
    assert_eq!(detector(&down3, &down3.gemm_view(80, 80, true), TileConfig::LARGE_BK16), Some((DOWN, 4)));
    assert_eq!(plan(&make(1, 16, 8, 160, 160, 1), 0), Some((THIN, 4)));
    assert_eq!(plan(&make(16, 16, 8, 160, 160, 1), 0), Some((THIN, 4)));
    assert_eq!(plan(&make(1, 8, 16, 160, 160, 1), 0), Some((THIN, 2)));
    assert_eq!(plan(&make(1, 32, 32, 160, 160, 1), 0), Some((WIDE, 8)));
    assert_eq!(plan(&make(16, 32, 32, 160, 160, 1), 0), Some((WIDE, 8)));
    assert_eq!(plan(&make(1, 64, 64, 80, 80, 1), 0), Some((WIDE, 4)));
    assert_eq!(plan(&make(16, 128, 32, 80, 80, 1), 0), Some((WIDE, 32)));
    assert_eq!(plan(&make(16, 128, 64, 80, 80, 1), 0), Some((WIDE, 32)));
    assert_eq!(plan(&make(1, 32, 32, 20, 20, 1), 0), Some((COMPACT20, 4)));
    assert_eq!(plan(&make(16, 32, 32, 20, 20, 1), 0), Some((COMPACT20, 4)));
    assert_eq!(plan(&make(16, 64, 64, 20, 20, 1), 0), Some((COMPACT20, 4)));
    assert_eq!(plan(&make(16, 192, 192, 20, 20, 1), 0), Some((COMPACT20, 48)));
    assert_eq!(plan(&make(1, 32, 32, 40, 40, 1), 0), Some((SMALL, 4)));
    assert_eq!(plan(&stem, 1), None);
    // The same shape can take either path. SMALL splits a four-channel
    // packet, while MEDIUM keeps the four 144-tap chunks intact.
    let d = make(1, 64, 64, 64, 160, 2);
    let g = d.gemm_view(64, 160, true);
    assert_eq!(partition(&g, TileConfig::SMALL), (3, 192));
    assert_eq!(detector(&d, &g, TileConfig::SMALL), None);
    assert_eq!(partition(&g, TileConfig::MEDIUM), (4, 144));
    assert_eq!(detector(&d, &g, TileConfig::MEDIUM), Some((DOWN, 4)));
    // Batch-2 64->64 80x80 WIDE splits into three 192-tap slices on 16 KiB tiles
    // (`192 % 36 != 0`) and cleanly falls back; batch 8 fills the grid cleanly on all tiles.
    let wide_b2 = make(2, 64, 64, 80, 80, 1);
    let wide_b2_g = wide_b2.gemm_view(80, 80, true);
    assert_eq!(partition(&wide_b2_g, TileConfig::SMALL_16K), (3, 192));
    assert_eq!(detector(&wide_b2, &wide_b2_g, TileConfig::SMALL_16K), None);
    let wide_b8 = make(8, 64, 64, 80, 80, 1);
    let wide_b8_g = wide_b8.gemm_view(80, 80, true);
    assert_eq!(detector(&wide_b8, &wide_b8_g, TileConfig::SMALL_16K), Some((WIDE, 16)));
    assert_eq!(detector(&wide_b8, &wide_b8_g, TileConfig::MEDIUM), Some((WIDE, 16)));
    for bad in [
        // An odd input can still round up to a complete output tile.
        Conv2dDesc { h: stem.h - 1, ..stem.clone() },
        Conv2dDesc { w: stem.w - 1, ..stem.clone() },
        Conv2dDesc { n: 0, ..stem.clone() },
        Conv2dDesc { n: 65_536, ..stem.clone() },
        Conv2dDesc { act: UnaryOp::Identity, ..stem },
        make(1, 3, 16, 192, 304, 2),
        make(1, 16, 8, 160, 152, 1),
        make(1, 16, 32, 94, 160, 2),
        make(1, 32, 64, 52, 52, 1),
        make(1, 64, 64, 48, 80, 2),
        make(1, 128, 128, 40, 40, 2),
        make(16, 32, 64, 160, 160, 2),
        make(16, 64, 128, 80, 80, 2),
        make(1, 64, 64, 20, 20, 1),
        make(1, 192, 192, 20, 20, 1),
    ] {
        assert_eq!(plan(&bad, 0), None, "{bad:?}");
    }
}

// Rows include a horizontal halo, two vertical borders, multiple channel
// groups, batches, residual add, and shifted slices. NaNs surround the valid
// input and poison both output buffers so a missing store cannot copy the reference.
#[test]
fn detector_strips_match_implicit_gemm_and_partial_order() {
    let ctx = private_gpu!();
    ctx.set_tensor_cores(false);
    let mut rng = Rng::new(37601);
    for &dtype in f16_dtypes(&ctx) {
        for (batch, ci, co, h, w, stride, mode, residual) in [
            (1, 3, 16, 96, 192, 2, RGB, false),
            (2, 3, 16, 96, 192, 2, RGB, true),
            (1, 16, 32, 64, 80, 2, DOWN, false),
            (4, 16, 32, 64, 80, 2, DOWN, true),
            (1, 32, 64, 80, 80, 2, DOWN, false),
            (1, 64, 64, 80, 96, 2, DOWN, false),
            (1, 64, 128, 40, 40, 2, DOWN, false),
            (1, 16, 8, 64, 80, 1, THIN, false),
            (4, 16, 8, 64, 80, 1, THIN, true),
            (1, 8, 16, 64, 80, 1, THIN, false),
            (1, 32, 16, 40, 40, 1, SMALL, false),
            (1, 64, 64, 40, 40, 1, SMALL, true),
            (1, 32, 32, 80, 80, 1, WIDE, false),
            (4, 32, 32, 80, 80, 1, WIDE, true),
            (8, 64, 64, 80, 80, 1, WIDE, false),
            (16, 128, 32, 80, 80, 1, WIDE, false),
            (1, 32, 32, 20, 20, 1, COMPACT20, false),
            (4, 32, 32, 20, 20, 1, COMPACT20, true),
            (4, 64, 64, 20, 20, 1, COMPACT20, false),
            (16, 192, 192, 20, 20, 1, COMPACT20, false),
        ] {
            if (residual && ctx.caps().max_storage_buffers < 5)
                || silu_strip(mode).smem_bytes() > ctx.caps().max_workgroup_storage
            {
                continue;
            }
            let (ih, iw) = (stride * h, stride * w);
            let d = conv_desc((batch, ci, ih, iw, co, 1, sq(3, stride, 1)), UnaryOp::Silu, dtype);
            let per_img = ih * iw * ci;
            let n_stride = per_img + 8;
            let at = ConvInput { offset: 4, n_stride };
            let mut g = d.gemm_view(h, w, true);
            g.b.offset = at.offset;
            g.b.outer = at.n_stride;
            let tile = pick_config_conv(&ctx, &g);
            assert_eq!(detector(&d, &g, tile).map(|p| p.0), Some(mode), "{d:?}");
            let mut x = vec![f32::NAN; 4 + batch * n_stride + 4];
            for bi in 0..batch {
                let slice = draw(&mut rng, per_img, 0.15, dtype);
                let start = 4 + bi * n_stride;
                x[start..start + per_img].copy_from_slice(&slice);
            }
            let wt = draw(&mut rng, co * ci * 9, 0.15, dtype);
            let bias = draw(&mut rng, co, 0.15, dtype);
            let res_v = draw(&mut rng, batch * co * h * w, 0.15, dtype);
            let upload = |v: &[f32]| upload_tensor(&ctx, v, dtype);
            let (gx, gw, gb, gr) = (upload(&x), upload(&wt), upload(&bias), upload(&res_v));
            let (input, weight, b) = (gx.raw(), gw.raw(), gb.raw());
            let want_name = if residual { HALO_SILU_RES.name } else { HALO_SILU.name };
            let run = || {
                let y = upload(&vec![f32::NAN; batch * co * h * w]);
                let res_buf = residual.then(|| gr.raw());
                let names = trace_names(&ctx, || {
                    if let Some(rb) = res_buf {
                        conv2d_input_add(&ctx, &d, (input, at), weight, Some(b), rb, y.raw()).unwrap();
                    } else {
                        conv2d_input(&ctx, &d, (input, at), weight, Some(b), y.raw(), None).unwrap();
                    }
                });
                let values = y.to_vec().unwrap();
                assert!(values.iter().all(|x| x.is_finite()));
                (names, values)
            };
            let (names, expected) = run();
            assert!(!names.iter().any(|n| n.starts_with("conv_halo")));
            let _ng = folo_core::no_grad();
            let (names, got) = run();
            assert_eq!(names, [want_name]);
            assert!(got.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()), "{d:?}");
            assert!(!try_dispatch(&ctx, &d, &g, tile, input, weight, b, None, input).unwrap());
            if residual {
                let y = upload(&vec![0.; batch * co * h * w]);
                assert!(!try_dispatch(&ctx, &d, &g, tile, input, weight, b, Some(y.raw()), y.raw()).unwrap());
            }

            // Independent scalar convolution at image corners and strip seams across first and last batch.
            let tol = if dtype == DType::F16 { 0.002 } else { 3e-6 };
            let mut batch_checks = vec![0usize];
            if batch > 1 {
                batch_checks.push(batch - 1);
            }
            for bi in batch_checks {
                for m in [0, co / 2 - 1, co - 1] {
                    for (r, c) in [(0, 0), (0, w - 1), (1, 3), (2, 8), (h - 1, 0), (h - 1, w - 1)] {
                        let out_idx = ((bi * co + m) * h + r) * w + c;
                        let mut sum = f64::from(bias[m]);
                        if residual {
                            sum += f64::from(res_v[out_idx]);
                        }
                        for k in 0..ci * 9 {
                            let row = r * stride + k % 9 / 3;
                            let col = c * stride + k % 3;
                            if (1..=ih).contains(&row) && (1..=iw).contains(&col) {
                                sum +=
                                    f64::from(x[4 + bi * n_stride + (k / 9 * ih + row - 1) * iw + col - 1])
                                        * f64::from(wt[m * ci * 9 + k]);
                            }
                        }
                        let value = f64::from(got[out_idx]);
                        assert!(
                            (value - sum / (1. + (-sum).exp())).abs() < tol,
                            "b={bi} m={m} ({r},{c}) {d:?}: got {value} vs {}",
                            sum / (1. + (-sum).exp())
                        );
                    }
                }
            }
        }
    }
}
