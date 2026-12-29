//! Dispatch boundaries and bitwise comparisons for the detector strips.

use super::tests::check_halo_case;
use super::*;
use crate::tests::{Rng, conv_desc, f16_dtypes, private_gpu, sq, upload_tensor};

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
    for (n, ci, co, h, w, s, off, want) in [
        (1, 3, 16, 192, 320, 2, 4, Some((RGB, 1))),
        (16, 3, 16, 192, 320, 2, 4, Some((RGB, 1))),
        (1, 16, 32, 96, 160, 2, 0, Some((DOWN, 4))),
        (16, 16, 32, 96, 160, 2, 0, Some((DOWN, 4))),
        (1, 32, 64, 160, 160, 2, 0, Some((DOWN, 8))),
        (1, 64, 64, 80, 80, 2, 0, Some((DOWN, 4))),
        (1, 16, 8, 160, 160, 1, 0, Some((THIN, 4))),
        (16, 16, 8, 160, 160, 1, 0, Some((THIN, 4))),
        (1, 8, 16, 160, 160, 1, 0, Some((THIN, 2))),
        (1, 32, 32, 160, 160, 1, 0, Some((WIDE, 8))),
        (16, 32, 32, 160, 160, 1, 0, Some((WIDE, 8))),
        (1, 64, 64, 80, 80, 1, 0, Some((WIDE, 4))),
        (16, 128, 32, 80, 80, 1, 0, Some((WIDE, 32))),
        (16, 128, 64, 80, 80, 1, 0, Some((WIDE, 32))),
        (1, 32, 32, 20, 20, 1, 0, Some((COMPACT20, 4))),
        (16, 32, 32, 20, 20, 1, 0, Some((COMPACT20, 4))),
        (16, 64, 64, 20, 20, 1, 0, Some((COMPACT20, 4))),
        (16, 192, 192, 20, 20, 1, 0, Some((COMPACT20, 48))),
        (1, 32, 32, 40, 40, 1, 0, Some((SMALL, 4))),
        (1, 3, 16, 192, 320, 2, 1, None),
    ] {
        assert_eq!(plan(&make(n, ci, co, h, w, s), off), want);
    }
    let down3 = make(1, 64, 128, 80, 80, 2);
    assert_eq!(detector(&down3, &down3.gemm_view(80, 80, true), TileConfig::LARGE_BK16), Some((DOWN, 4)));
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
            let d =
                conv_desc((batch, ci, stride * h, stride * w, co, 1, sq(3, stride, 1)), UnaryOp::Silu, dtype);
            let want = if residual { HALO_SILU_RES.name } else { HALO_SILU.name };
            let tol = if dtype == DType::F16 { 0.002 } else { 3e-6 };
            let (_, _, gx, gw, gb, _, g, tile) = check_halo_case(
                &ctx,
                &mut rng,
                &d,
                (h, w, stride),
                (residual, HaloAct::Silu, 0.15, want, false),
                (
                    &[0, co / 2 - 1, co - 1],
                    &[(0, 0), (0, w - 1), (1, 3), (2, 8), (h - 1, 0), (h - 1, w - 1)],
                    tol,
                ),
            );
            assert_eq!(detector(&d, &g, tile).map(|p| p.0), Some(mode), "{d:?}");
            let (input, weight, b) = (gx.raw(), gw.raw(), gb.raw());
            assert!(!try_dispatch(&ctx, &d, &g, tile, input, weight, b, None, input).unwrap());
            if residual {
                let y = upload_tensor(&ctx, &vec![0.; batch * co * h * w], dtype);
                assert!(!try_dispatch(&ctx, &d, &g, tile, input, weight, b, Some(y.raw()), y.raw()).unwrap());
            }
        }
    }
}
