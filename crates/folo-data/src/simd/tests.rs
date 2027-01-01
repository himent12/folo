//! Exhaustive bit-for-bit AVX2 vs scalar parity tests across odd/ragged/large/edge sizes and transforms.

use super::bilinear::{
    Columns, Curve, Scale, WONE, Window, blend_scalar, blend_to_planar_f32, blend_to_planar_u8, blend_to_rgb,
    blend_to_rgb0_u32, sample_curve,
};
use super::box_filter::{box_hreduce_u32_to_u8, box_hreduce_u32_to_u8_scalar, sum_rows_u8_to_u32};
use super::hsv::{HsvTables, hsv_row_inplace, hsv_row_inplace_scalar, rgb_row_to_planar_fused};
use super::planar::{
    copy_flip_lr_row, copy_flip_lr_row_scalar, flip_lr_row, flip_lr_row_scalar, luma_to_rgb,
    luma_to_rgb_scalar, mixup_blend_u8, mixup_blend_u8_scalar, planar_to_rgb, rgb_to_planar_f32_div255,
    rgb_to_planar_f32_div255_scalar, rgb_to_planar_f32_scale, rgb_to_planar_f32_scale_scalar,
    rgb_to_planar_u8, rgb_to_planar_u8_scalar, rgb_to_rgb0_u32, rgb_to_rgb0_u32_scalar, rgba_to_rgb,
    rgba_to_rgb_scalar, u8_to_f32_div255, u8_to_f32_div255_scalar,
};
use super::{PlanarDst, PlanarRow};
use crate::augment::{flip_lr, flip_ud, random_hsv};
use crate::image::{Image, Sample};
use crate::letterbox::{Letterbox, LetterboxOptions, PAD_VALUE};
use crate::resize::resize;
use crate::rng::Rng;
use crate::test_util::{
    assert_f32_bits_eq, assert_panics, assert_planes_f32, noisy_bytes, noisy_image, planar_from_rgb, planes,
};
use crate::warp::{Affine, Plane, PlaneTiles, Tile, warp_plane, warp_plane_fused};

#[test]
fn a_row_too_close_to_the_horizon_is_left_to_the_scalar_path() {
    // Every column shows the source point (10, 10). With a subnormal W its position is still finite, but not seen.
    let img = noisy_image(3, 32, 32);
    let window = Window { img: &img, at: [0, 0], lo: [0, 0], hi: [31, 29] };
    let mut planes = [[0u8; 8]; 3];
    // How many of the 8 pixels the vector path takes when all are seen. There is one for AVX2 only.
    #[cfg(target_arch = "x86_64")]
    let taken = if super::has_avx2() { 8 } else { 0 };
    #[cfg(not(target_arch = "x86_64"))]
    let taken = 0;
    for (w, seen) in [(1.0, true), (f64::MIN_POSITIVE, true), (0.5 * f64::MIN_POSITIVE, false), (0.0, false)]
    {
        let curve = Curve { start: [10.0 * w, 10.0 * w, w], step: [0.0; 3] };
        assert_eq!(curve.at(0.0).is_some(), seen, "{w:e}");
        let done = sample_curve(&window, &curve, 0.0, 1.0, planes.each_mut().map(|p| &mut p[..]));
        assert_eq!(done, if seen { taken } else { 0 }, "{w:e}");
    }
}

#[test]
fn planar_conversions_and_flip_match_scalar_bit_exact() {
    for &w in &[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 127, 640, 641] {
        let src = noisy_bytes(100 + w as u64, w * 3);
        for flip in [false, true] {
            assert_eq!(
                planes(w, 0u8, |r, g, b| rgb_to_planar_u8(&src, r, g, b, flip)),
                planes(w, 0u8, |r, g, b| rgb_to_planar_u8_scalar(&src, r, g, b, flip)),
                "planar_u8 w={w} flip={flip}"
            );
            assert_planes_f32(
                &planes(w, 0f32, |r, g, b| rgb_to_planar_f32_div255(&src, r, g, b, flip)),
                &planes(w, 0f32, |r, g, b| rgb_to_planar_f32_div255_scalar(&src, r, g, b, flip)),
                &format!("planar_f32_div255 w={w} flip={flip}"),
            );
        }
        for &sc in &[1.0 / 255.0_f32, 0.5, 1.0, 0.003921569] {
            assert_planes_f32(
                &planes(w, 0f32, |r, g, b| rgb_to_planar_f32_scale(&src, r, g, b, sc)),
                &planes(w, 0f32, |r, g, b| rgb_to_planar_f32_scale_scalar(&src, r, g, b, sc)),
                &format!("planar_f32_scale w={w} sc={sc}"),
            );
        }
        let (mut u0, mut u1) = (vec![0u32; w], vec![0u32; w]);
        rgb_to_rgb0_u32_scalar(&src, &mut u0);
        rgb_to_rgb0_u32(&src, &mut u1);
        assert_eq!(u1, u0, "rgb0_u32 w={w}");
        let (mut f0, mut f1) = (src.clone(), src);
        flip_lr_row_scalar(&mut f0, w);
        flip_lr_row(&mut f1);
        assert_eq!(f1, f0, "flip_lr_row w={w}");
    }
}

/// Resampling and blending two rows against the plain formula, for every pixels-per-load variant, both directions, all
/// tails, and sources that end right after the last tap.
#[test]
fn separable_rows_match_the_formula_bit_exact() {
    let mut rng = Rng::new(31);
    for case in 0..600 {
        let w = if case < 140 { 1 + case / 2 } else { 1 + rng.below(140) };
        // Source columns per output pixel, in 1/2048.
        let step = [rng.below(2048), rng.below(7000), rng.below(90_000)][case % 3];
        let start = rng.below(5000);
        let tap = |i: usize| {
            let at = start + step * if case % 2 == 0 { i } else { w - 1 - i };
            // Weight 2048 is another way to say the next column with weight 0.
            let whole = usize::from(at.is_multiple_of(2048) && at > 0);
            ((at / 2048 - whole) as u32, (at % 2048 + whole * 2048) as u32)
        };
        let columns = Columns::new(w, tap);
        let last = (0..w).map(|i| tap(i).0).max().unwrap() as usize;
        // Row slices as long as needed, or longer; and starting before the first column, as a tile's do.
        let first = tap(0).0.min(tap(w - 1).0) as i64 - rng.below(3) as i64;
        let len = (last as i64 + 2 - first) as usize * 3 + [0, 1, 40][rng.below(3)];
        let src = [noisy_bytes(case as u64, len), noisy_bytes(case as u64 + 9000, len)];
        let mut rows = [vec![7u32; columns.row_len()], vec![7u32; columns.row_len()]];
        for (row, src) in rows.iter_mut().zip(&src) {
            let mid = rng.below(columns.blocks() + 1);
            columns.resample(0..mid, src, first, 64, row);
            columns.resample(mid..columns.blocks(), src, first, isize::MIN, row);
        }
        let wy = [0, WONE, rng.below(2049) as u32][rng.below(3)];
        let want: Vec<u8> = (0..w)
            .flat_map(|i| {
                let ((col, wx), at) =
                    (tap(i), |src: &[u8], col: i64, c: usize| src[(col - first) as usize * 3 + c] as u64);
                std::array::from_fn::<u8, 3, _>(|c| {
                    let across = |src: &[u8]| {
                        at(src, col as i64, c) * (2048 - wx as u64) + at(src, col as i64 + 1, c) * wx as u64
                    };
                    ((across(&src[0]) * (2048 - wy as u64) + across(&src[1]) * wy as u64 + (1 << 21)) >> 22)
                        as u8
                })
            })
            .collect();
        let (top, bot, ctx) = (&rows[0], &rows[1], format!("case {case}: {w} pixels, step {step}, wy {wy}"));
        let mut rgb = vec![0u8; w * 3];
        blend_to_rgb(top, bot, wy, &mut rgb);
        assert_eq!(rgb, want, "{ctx}");
        // What CPUs without AVX2 run.
        for (row, src) in rows.iter().zip(&src) {
            let mut scalar = vec![7u32; columns.row_len()];
            columns.resample_with(0..columns.blocks(), &mut scalar, |col| {
                let at = (col - first) as usize * 3;
                [src[at], src[at + 1], src[at + 2]]
            });
            assert!(*row == scalar, "scalar row, {ctx}");
        }
        rgb.fill(0xEE);
        blend_scalar(top, bot, wy, w, |x, px| rgb[x * 3..x * 3 + 3].copy_from_slice(&px));
        assert_eq!(rgb, want, "scalar blend, {ctx}");
        let mut packed = vec![u32::MAX; w];
        blend_to_rgb0_u32(top, bot, wy, &mut packed);
        let want_packed: Vec<u32> =
            want.as_chunks::<3>().0.iter().map(|p| u32::from_le_bytes([p[0], p[1], p[2], 0])).collect();
        assert_eq!(packed, want_packed, "{ctx}");
        assert_eq!(
            planes(w, 0u8, |r, g, b| blend_to_planar_u8(top, bot, wy, r, g, b)),
            planes(w, 0u8, |r, g, b| rgb_to_planar_u8_scalar(&want, r, g, b, false)),
            "{ctx}"
        );
        assert_planes_f32(
            &planes(w, 0f32, |r, g, b| blend_to_planar_f32(top, bot, wy, Scale::Div255, r, g, b)),
            &planes(w, 0f32, |r, g, b| rgb_to_planar_f32_div255_scalar(&want, r, g, b, false)),
            &ctx,
        );
        assert_planes_f32(
            &planes(w, 0f32, |r, g, b| blend_to_planar_f32(top, bot, wy, Scale::Mul(0.7), r, g, b)),
            &planes(w, 0f32, |r, g, b| rgb_to_planar_f32_scale_scalar(&want, r, g, b, 0.7)),
            &ctx,
        );
    }
    // Every blend of flat rows is exact, the brightest included.
    let columns = Columns::new(8, |i| (i as u32, 1000));
    let mut row = vec![0; columns.row_len()];
    for v in [0u8, 1, 127, 254, 255] {
        columns.resample(0..1, &[v; 27], 0, 0, &mut row);
        for wy in [0, 1, 1024, 2047, 2048] {
            let mut out = [9u8; 24];
            blend_to_rgb(&row, &row, wy, &mut out);
            assert_eq!(out, [v; 24]);
        }
    }
}

#[test]
fn separable_rows_reject_bad_input() {
    let columns = Columns::new(9, |i| (i as u32 * 2, 5));
    let blend = |w: usize, wy: u32| {
        let row = vec![0u32; 24];
        blend_to_rgb(&row, &row, wy, &mut vec![0; w * 3]);
    };
    assert_eq!(Columns::new(0, |_| unreachable!()).row_len(), 0);
    let checks: [&dyn Fn(); 6] = [
        &|| _ = Columns::new(3, |i| ([4, 5, 4][i], 0)),
        &|| _ = Columns::new(3, |_| (0, WONE + 1)),
        &|| columns.resample(0..2, &[0; 300], 1, 0, &mut [0; 48]),
        &|| columns.resample(0..3, &[0; 300], 0, 0, &mut [0; 48]),
        &|| blend(9, 0),
        &|| blend(8, WONE + 1),
    ];
    for (i, f) in checks.into_iter().enumerate() {
        assert_panics(f, &format!("separable check {i}"));
    }
}

#[test]
fn warp_plane_fused_matches_unfused_pipeline_bit_exact() {
    let mut rng = Rng::new(42);
    let imgs: Vec<Image> = [(97, 61), (64, 113), (33, 29), (128, 96)]
        .into_iter()
        .enumerate()
        .map(|(k, (w, h))| noisy_image(k as u64 + 1, w, h))
        .collect();

    for case in 0..48 {
        let (pw, ph) = (120 + rng.below(50) as u32, 120 + rng.below(50) as u32);
        let (xc, yc) = (30 + rng.below(60) as i64, 30 + rng.below(60) as i64);
        let mut tiles = PlaneTiles::new();
        for (k, img) in imgs.iter().enumerate() {
            let (iw, ih) = (img.width as i64, img.height as i64);
            let (x0, x1) = if k % 2 == 0 { ((xc - iw).max(0), xc) } else { (xc, (xc + iw).min(pw as i64)) };
            let (y0, y1) = if k < 2 { ((yc - ih).max(0), yc) } else { (yc, (yc + ih).min(ph as i64)) };
            if x1 > x0 && y1 > y0 {
                let src =
                    [if k % 2 == 0 { iw - (x1 - x0) } else { 0 }, if k < 2 { ih - (y1 - y0) } else { 0 }];
                tiles.push(Tile { img, dst: [x0, y0, x1, y1], src });
            }
        }
        let plane = Plane { width: pw, height: ph, fill: [PAD_VALUE; 3], tiles };
        let (ow, oh) = (1 + rng.below(97) as u32, 1 + rng.below(83) as u32);
        let center = Affine::translate(-(pw as f64) / 2.0, -(ph as f64) / 2.0);
        let m = match case % 4 {
            0 => Affine::IDENTITY,
            1 => center
                .then(&Affine::scale(rng.uniform(0.4, 1.8) as f64, rng.uniform(0.4, 1.8) as f64))
                .then(&Affine::translate(rng.uniform(-20.0, 90.0) as f64, rng.uniform(-20.0, 90.0) as f64)),
            2 => center
                .then(&Affine::scale(-rng.uniform(0.5, 1.5) as f64, rng.uniform(0.5, 1.5) as f64))
                .then(&Affine::translate(50.0, 40.0)),
            _ => center
                .then(&Affine::rotate(rng.uniform(-25.0, 25.0) as f64))
                .then(&Affine::shear(rng.uniform(-5.0, 5.0) as f64, rng.uniform(-5.0, 5.0) as f64))
                .then(&Affine::scale(rng.uniform(0.6, 1.4) as f64, rng.uniform(0.6, 1.4) as f64))
                .then(&Affine::translate(ow as f64 * 0.5, oh as f64 * 0.5)),
        };
        let (ow, oh) = if case % 4 == 0 { (pw, ph) } else { (ow, oh) };
        let hsv = (case % 3 != 0)
            .then(|| {
                HsvTables::new(
                    rng.uniform(-0.02, 0.02),
                    1.0 + rng.uniform(-0.7, 0.7),
                    1.0 + rng.uniform(-0.4, 0.4),
                )
            })
            .flatten();
        let (do_ud, do_lr) = (case % 2 == 1, (case / 2) % 2 == 1);

        let mut ref_sample =
            Sample { image: warp_plane(&plane, &m.into(), ow, oh), boxes: Vec::new(), weights: None };
        if let Some(t) = &hsv {
            hsv_row_inplace_scalar(&mut ref_sample.image.data, t);
        }
        if do_ud {
            flip_ud(&mut ref_sample);
        }
        if do_lr {
            flip_lr(&mut ref_sample);
        }
        let area = ow as usize * oh as usize;
        let (want_u8, want_f32) = planar_from_rgb(&ref_sample.image.data);

        let (mut got_u8, mut got_f32, mut got_serial) =
            (vec![0xAAu8; 3 * area], vec![f32::NAN; 3 * area], vec![0x55u8; 3 * area]);
        let run = |dst: &mut PlanarDst<'_>| {
            warp_plane_fused(&plane, &m.into(), ow, oh, hsv.as_ref(), do_ud, do_lr, dst);
        };
        run(&mut PlanarDst::from_u8(&mut got_u8, area));
        run(&mut PlanarDst::from_f32_div255(&mut got_f32, area));
        crate::par::serial(|| run(&mut PlanarDst::from_u8(&mut got_serial, area)));
        assert_eq!((got_u8, got_serial), (want_u8.clone(), want_u8), "fused u8 case={case}");
        assert_f32_bits_eq(&got_f32, &want_f32, &format!("fused f32 case={case}"));
    }
}

#[test]
fn letterbox_planar_dst_matches_apply_and_resize() {
    for &(w, h, s) in
        &[(640u32, 480u32, 640u32), (1280, 720, 640), (1921, 1081, 640), (37, 23, 64), (64, 64, 64)]
    {
        let img = noisy_image(w as u64 * 17 + h as u64, w, h);
        let lb = Letterbox::compute(w, h, s, s, &LetterboxOptions::default());
        let (want_u8, want_f32) = planar_from_rgb(&lb.apply(&img, PAD_VALUE).data);
        let area = (s * s) as usize;

        let (mut got_u8, mut got_f32) = (vec![0u8; 3 * area], vec![0f32; 3 * area]);
        lb.apply_planar_dst(&img, PAD_VALUE, &mut PlanarDst::from_u8(&mut got_u8, area));
        lb.apply_planar_dst(&img, PAD_VALUE, &mut PlanarDst::from_f32_div255(&mut got_f32, area));
        assert_eq!(got_u8, want_u8, "letterbox planar u8 {w}x{h}");
        assert_f32_bits_eq(&got_f32, &want_f32, &format!("letterbox planar f32 {w}x{h}"));

        let mut r = resize(&img, lb.resized[0], lb.resized[1]);
        random_hsv(&mut r, [0.015, 0.7, 0.4], &mut Rng::new(7));
        assert_eq!((r.width, r.height), (lb.resized[0], lb.resized[1]));
    }
}

#[test]
fn warp_general_huge_step_with_rotation_does_not_overflow() {
    let (f0, df) = (i64::MIN + (1i64 << 54), 1i64 << 55);
    assert!((256i64).checked_mul(df).is_none() && (-df).checked_mul(257).is_none());
    assert_eq!(crate::warp::step_fp(f0, 256, df), 1i64 << 54);
    assert_eq!(crate::warp::step_fp(i64::MAX - (1i64 << 54), 257, -df), -(3i64 << 54) - 1);

    let (src, border) = (noisy_image(99, 64, 64), [114, 7, 23]);
    let m_huge =
        Affine::rotate(1.0).then(&Affine::scale(2f64.powi(-39), 1.0)).then(&Affine::translate(128.5, 10.5));
    let m_rot = Affine::translate(-32.0, -32.0)
        .then(&Affine::rotate(17.0))
        .then(&Affine::shear(4.0, -3.0))
        .then(&Affine::scale(0.8, 1.3))
        .then(&Affine::translate(40.0, 20.0));
    for (m, ow, oh) in [(m_huge, 257u32, 4u32), (m_rot, 97, 63)] {
        let out = crate::warp::warp_affine(&src, &m, ow, oh, border);
        let [a, b, c, d, e, f] = m.inverse().unwrap().0;
        let (fone, sw, sh, sstride) =
            ((1i64 << 16) as f64, src.width as i64, src.height as i64, src.stride());
        let (du, dv) = ((a * fone).round() as i64, (d * fone).round() as i64);
        let mut want = vec![0u8; ow as usize * oh as usize * 3];
        for y in 0..oh as usize {
            let yc = y as f64 + 0.5;
            let (mut fu, mut fv) = (
                ((a * 0.5 + b * yc + c - 0.5) * fone).round() as i64,
                ((d * 0.5 + e * yc + f - 0.5) * fone).round() as i64,
            );
            for x in 0..ow as usize {
                let (ix, iy) = (fu >> 16, fv >> 16);
                let (wx, wy) = (((fu >> 5) & 2047) as u32, ((fv >> 5) & 2047) as u32);
                (fu, fv) = (fu.wrapping_add(du), fv.wrapping_add(dv));
                let dst = &mut want[(y * ow as usize + x) * 3..][..3];
                if ix < -1 || iy < -1 || ix >= sw || iy >= sh {
                    dst.copy_from_slice(&border);
                } else {
                    let fetch = |px: i64, py: i64, ch: usize| -> u32 {
                        if px >= 0 && py >= 0 && px < sw && py < sh {
                            src.data[py as usize * sstride + px as usize * 3 + ch] as u32
                        } else {
                            border[ch] as u32
                        }
                    };
                    let (iwx, iwy) = (2048 - wx, 2048 - wy);
                    for (ch, slot) in dst.iter_mut().enumerate() {
                        let t = fetch(ix, iy, ch) * iwx + fetch(ix + 1, iy, ch) * wx;
                        let u = fetch(ix, iy + 1, ch) * iwx + fetch(ix + 1, iy + 1, ch) * wx;
                        *slot = ((t * iwy + u * wy + (1 << 21)) >> 22) as u8;
                    }
                }
            }
        }
        assert_eq!(out.data, want, "warp_general mismatch for {m:?}");
    }
}

#[test]
fn malformed_short_image_panics_safely_in_public_apis() {
    let (bad, ok) = (Image { width: 64, height: 64, data: Vec::new() }, noisy_image(1, 16, 16));
    let lb = Letterbox::compute(64, 64, 64, 64, &LetterboxOptions::default());
    let bad_lb =
        Letterbox { orig: [16, 16], resized: [16, 16], out: [16, 16], ratio: [1.0, 1.0], pad: [-2.0, 0.0] };
    let checks: [&dyn Fn(); 7] = [
        &|| _ = crate::warp::warp_affine(&bad, &Affine::rotate(15.0), 64, 64, [0; 3]),
        &|| _ = crate::warp::warp_affine(&bad, &Affine::scale(1.1, 1.1), 64, 64, [0; 3]),
        &|| _ = resize(&bad, 32, 32),
        &|| _ = resize(&bad, 48, 48),
        &|| lb.apply_planar_f32(&bad, PAD_VALUE, 1.0 / 255.0, &mut vec![0f32; 3 * 64 * 64]),
        &|| lb.apply_rgb0_u8(&bad, PAD_VALUE, &mut vec![0u32; 64 * 64]),
        &|| bad_lb.apply_planar_f32(&ok, PAD_VALUE, 1.0 / 255.0, &mut vec![0f32; 3 * 16 * 16]),
    ];
    for (i, f) in checks.into_iter().enumerate() {
        assert_panics(f, &format!("panic check {i}"));
    }
}

#[test]
fn fma_div255_is_bit_exact_for_all_u8_values() {
    let src: Vec<u8> = (0..=255u8).flat_map(|v| [v, 255 - v, v.wrapping_mul(37)]).collect();
    for flip in [false, true] {
        assert_planes_f32(
            &planes(256, 0f32, |r, g, b| rgb_to_planar_f32_div255(&src, r, g, b, flip)),
            &planes(256, 0f32, |r, g, b| rgb_to_planar_f32_div255_scalar(&src, r, g, b, flip)),
            &format!("fma_div255 flip={flip}"),
        );
    }
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2() {
        let f0 = planes(256, 0f32, |r, g, b| rgb_to_planar_f32_div255_scalar(&src, r, g, b, false));
        let f1 = planes(256, 0f32, |r, g, b| unsafe {
            super::planar::rgb_to_planar_f32_div255_avx2(&src, r, g, b, false)
        });
        assert_planes_f32(&f1, &f0, "avx2_div255");
    }
    let bytes: Vec<u8> = (0..=255).chain(0..=9).collect();
    let mut floats = vec![0f32; bytes.len()];
    u8_to_f32_div255(&bytes, &mut floats);
    let want: Vec<f32> = bytes.iter().map(|&v| v as f32 / 255.0).collect();
    assert_f32_bits_eq(&floats, &want, "u8_to_f32_div255");
    floats.fill(f32::NAN);
    u8_to_f32_div255_scalar(&bytes, &mut floats);
    assert_f32_bits_eq(&floats, &want, "u8_to_f32_div255_scalar");
}

#[test]
fn box_filter_simd_matches_scalar_bit_exact() {
    for &stride in &[3usize, 15, 16, 17, 48, 63, 99] {
        for &ny in &[0usize, 1, 2, 3, 5] {
            let band = noisy_bytes(500 + stride as u64 * 13 + ny as u64, ny * stride);
            let (mut got, mut want) = (vec![0xDEADBEEFu32; stride], vec![0u32; stride]);
            sum_rows_u8_to_u32(&mut got, &band, stride);
            for row in band.chunks_exact(stride) {
                assert_eq!(want.len(), row.len());
                for (a, &b) in want.iter_mut().zip(row) {
                    *a += b as u32;
                }
            }
            assert_eq!(got, want, "sum_rows stride={stride} ny={ny}");
        }
    }
    let mut rng = Rng::new(1337);
    for &fx in &[1usize, 2, 3, 4, 5, 7] {
        for &ny in &[1usize, 2, 3, 4, 7] {
            let full_n = (fx * ny) as u32;
            for &n_out in &[1usize, 5, 6, 7, 8, 9, 15, 16, 17, 33, 64] {
                let body: Vec<u32> = (0..n_out * fx * 3).map(|_| rng.below(255 * ny + 1) as u32).collect();
                let (mut want, mut got) = (vec![0u8; n_out * 3], vec![0xAAu8; n_out * 3]);
                box_hreduce_u32_to_u8_scalar(&body, &mut want, fx, full_n);
                if box_hreduce_u32_to_u8(&body, &mut got, fx, full_n) {
                    assert_eq!(got, want, "box_hreduce fx={fx} ny={ny} n_out={n_out}");
                }
            }
        }
    }
    let (mut body, mut got, mut want) = (vec![0u32; 72], vec![0u8; 72], vec![0u8; 72]);
    for n in 1..=4096u32 {
        for (i, slot) in body.iter_mut().enumerate() {
            let k = ((i * 11) % 256) as u32;
            *slot = match i % 3 {
                0 => k * n,
                1 => (k * n + n / 2).min(255 * n),
                _ => (k * n + n - 1).min(255 * n),
            };
        }
        box_hreduce_u32_to_u8_scalar(&body, &mut want, 1, n);
        if box_hreduce_u32_to_u8(&body, &mut got, 1, n) {
            assert_eq!(got, want, "exact round div failed at n={n}");
        }
    }
}

#[test]
fn mixup_copy_flip_rgba_and_luma_match_scalar_bit_exact() {
    for &n in &[0usize, 1, 2, 3, 5, 6, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 193] {
        let (a, b) = (noisy_bytes(700 + n as u64, n), noisy_bytes(900 + n as u64, n));
        for &wa in &[0u32, 1, 2, 63, 127, 128, 129, 192, 254, 255, 256] {
            let (mut d0, mut d1) = (a.clone(), a.clone());
            mixup_blend_u8_scalar(&mut d0, &b, wa);
            mixup_blend_u8(&mut d1, &b, wa);
            assert_eq!(d1, d0, "mixup n={n} wa={wa}");
        }
        let (rgb, rgba, luma) = (
            noisy_bytes(1100 + n as u64, n * 3),
            noisy_bytes(1300 + n as u64, n * 4),
            noisy_bytes(1500 + n as u64, n),
        );
        let (mut f0, mut f1) = (vec![0xAAu8; n * 3], vec![0xAAu8; n * 3]);
        copy_flip_lr_row_scalar(&rgb, &mut f0, n);
        copy_flip_lr_row(&rgb, &mut f1);
        assert_eq!(f1, f0, "copy_flip w={n}");
        let (mut r0, mut r1) = (vec![0x55u8; n * 3], vec![0x55u8; n * 3]);
        rgba_to_rgb_scalar(&rgba, &mut r0);
        rgba_to_rgb(&rgba, &mut r1);
        assert_eq!(r1, r0, "rgba n={n}");
        let (mut l0, mut l1) = (vec![0x77u8; n * 3], vec![0x77u8; n * 3]);
        luma_to_rgb_scalar(&luma, &mut l0);
        luma_to_rgb(&luma, &mut l1);
        assert_eq!(l1, l0, "luma n={n}");
        let [r, g, b] = planes(n, 0u8, |r, g, b| rgb_to_planar_u8_scalar(&rgb, r, g, b, false));
        planar_to_rgb(&r, &g, &b, &mut l1);
        assert_eq!(l1, rgb, "planar_to_rgb n={n}");
    }
    let a: Vec<u8> = [0u8, 1, 127, 128, 254, 255].into_iter().cycle().take(64).collect();
    let b: Vec<u8> = [255u8, 254, 128, 127, 1, 0, 255, 0].into_iter().cycle().take(64).collect();
    for wa in 0..=256u32 {
        let (mut d0, mut d1) = (a.clone(), a.clone());
        mixup_blend_u8_scalar(&mut d0, &b, wa);
        mixup_blend_u8(&mut d1, &b, wa);
        assert_eq!(d1, d0, "mixup exhaustive wa={wa}");
    }
}

#[test]
fn hsv_rows_match_scalar_at_every_length() {
    let hsv_cases = [
        HsvTables::new(0.015, 1.7, 0.6).unwrap(),
        HsvTables::new(-0.014, 0.35, 1.38).unwrap(),
        HsvTables::new(0.25, 0.499_999_97, 1.499_999_9).unwrap(),
        HsvTables::new(0.0, 0.0, 1.25).unwrap(),
        HsvTables::new(0.5, 2.3, 0.85).unwrap(),
    ];
    for (ci, hsv) in hsv_cases.iter().enumerate() {
        for w in (0..=66).chain([511, 512, 513, 1055]) {
            let src = noisy_bytes(2000 + ci as u64 * 100 + w as u64, w * 3);
            let (mut s0, mut s1) = (src.clone(), src.clone());
            hsv_row_inplace_scalar(&mut s0, hsv);
            hsv_row_inplace(&mut s1, hsv);
            assert_eq!(s1, s0, "hsv_inplace c={ci} w={w}");
            for flip in [false, true] {
                assert_eq!(
                    planes(w, 0u8, |r, g, b| rgb_row_to_planar_fused(
                        &src,
                        Some(hsv),
                        flip,
                        &mut PlanarRow::U8 { r, g, b }
                    )),
                    planes(w, 0u8, |r, g, b| rgb_to_planar_u8_scalar(&s0, r, g, b, flip)),
                    "rgb_row_fused_u8 c={ci} w={w} flip={flip}"
                );
                assert_planes_f32(
                    &planes(w, 0f32, |r, g, b| {
                        rgb_row_to_planar_fused(&src, Some(hsv), flip, &mut PlanarRow::F32Div255 { r, g, b })
                    }),
                    &planes(w, 0f32, |r, g, b| rgb_to_planar_f32_div255_scalar(&s0, r, g, b, flip)),
                    &format!("rgb_row_fused_f32 c={ci} w={w} flip={flip}"),
                );
            }
        }
    }
}
