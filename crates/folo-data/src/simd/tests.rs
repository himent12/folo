//! Exhaustive bit-for-bit AVX2 vs scalar parity tests across odd/ragged/large/edge sizes and transforms.

use super::bilinear::{
    WONE, hinterp_taps_to_planar_f32_div255, hinterp_taps_to_planar_f32_scale, hinterp_taps_to_planar_u8,
    hinterp_taps_to_rgb, hinterp_taps_to_rgb_scalar, hinterp_taps_to_rgb0_u32, to_rgb0_u32_scalar,
    vblend_rgb_to_rgba32, vblend_rgb_to_rgba32_scalar, warp_hinterp_interior_to_rgb,
    warp_hinterp_interior_to_rgb_scalar,
};
use super::box_filter::{box_hreduce_u32_to_u8, box_hreduce_u32_to_u8_scalar, sum_rows_u8_to_u32};
use super::hsv::{
    HsvTables, hsv_row_inplace, hsv_row_inplace_scalar, rgb_row_hsv_to_planar_scalar,
    rgb_row_to_planar_fused, warp_interior_to_planar_fused, warp_interior_to_planar_fused_scalar,
};
use super::planar::{
    copy_flip_lr_row, copy_flip_lr_row_scalar, flip_lr_row, flip_lr_row_scalar, luma_to_rgb,
    luma_to_rgb_scalar, mixup_blend_u8, mixup_blend_u8_scalar, rgb_to_planar_f32_div255,
    rgb_to_planar_f32_div255_scalar, rgb_to_planar_f32_scale, rgb_to_planar_f32_scale_scalar,
    rgb_to_planar_u8, rgb_to_planar_u8_scalar, rgb_to_rgb0_u32, rgb_to_rgb0_u32_scalar, rgba_to_rgb,
    rgba_to_rgb_scalar,
};
use super::{PlanarDst, PlanarRow};
use crate::augment::{flip_lr, flip_ud, random_hsv};
use crate::image::{Image, Sample};
use crate::letterbox::{Letterbox, LetterboxOptions, PAD_VALUE};
use crate::resize::{resize, resize_plan};
use crate::rng::Rng;
use crate::warp::{Affine, Plane, PlaneTiles, Tile, warp_plane, warp_plane_fused};

fn noisy_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.below(256) as u8).collect()
}

fn noisy_image(seed: u64, w: u32, h: u32) -> Image {
    Image { width: w, height: h, data: noisy_bytes(seed, w as usize * h as usize * 3) }
}

fn assert_f32_bits_eq(got: &[f32], want: &[f32], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{ctx}[{i}]");
    }
}

fn planes<T: Copy>(w: usize, fill: T, f: impl FnOnce(&mut [T], &mut [T], &mut [T])) -> [Vec<T>; 3] {
    let mut p: [Vec<T>; 3] = std::array::from_fn(|_| vec![fill; w]);
    let [r, g, b] = &mut p;
    f(r, g, b);
    p
}

fn assert_planes_f32(got: &[Vec<f32>; 3], want: &[Vec<f32>; 3], ctx: &str) {
    for c in 0..3 {
        assert_f32_bits_eq(&got[c], &want[c], &format!("{ctx}[{c}]"));
    }
}

fn planar_from_rgb(rgb: &[u8]) -> (Vec<u8>, Vec<f32>) {
    let area = rgb.len() / 3;
    let (mut u8s, mut f32s) = (vec![0u8; 3 * area], vec![0f32; 3 * area]);
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            (u8s[c * area + i], f32s[c * area + i]) = (px[c], px[c] as f32 / 255.0);
        }
    }
    (u8s, f32s)
}

#[allow(clippy::too_many_arguments)]
fn check_warp_fused(
    v: &[u32],
    rel_fu0: i64,
    du: i64,
    width: usize,
    x0: usize,
    x1: usize,
    hsv: Option<&HsvTables>,
    flip: bool,
    fill: u8,
    check_f32: bool,
    ctx: &str,
) {
    type WarpFusedFn =
        fn(&[u32], i64, i64, usize, usize, usize, Option<&HsvTables>, bool, &mut PlanarRow<'_>);
    let run_u8 = |f: WarpFusedFn| {
        planes(width, fill, |r, g, b| {
            f(v, rel_fu0, du, width, x0, x1, hsv, flip, &mut PlanarRow::U8 { r, g, b })
        })
    };
    assert_eq!(
        run_u8(warp_interior_to_planar_fused),
        run_u8(warp_interior_to_planar_fused_scalar),
        "{ctx} u8"
    );
    if check_f32 {
        let run_f32 = |f: WarpFusedFn| {
            planes(width, -1.0f32, |r, g, b| {
                f(v, rel_fu0, du, width, x0, x1, hsv, flip, &mut PlanarRow::F32Div255 { r, g, b })
            })
        };
        assert_planes_f32(
            &run_f32(warp_interior_to_planar_fused),
            &run_f32(warp_interior_to_planar_fused_scalar),
            &format!("{ctx} f32"),
        );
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

#[test]
fn vblend_and_hinterp_match_scalar_bit_exact() {
    for &cols in &[1usize, 2, 3, 5, 6, 7, 13, 16, 17, 63, 64, 65, 321] {
        let (top, bot) = (noisy_bytes(10 + cols as u64, cols * 3), noisy_bytes(20 + cols as u64, cols * 3));
        for &wy in &[0u32, 1, 17, 1024, 2047, WONE] {
            let (mut v0, mut v1) = (vec![0u32; (cols + 1) * 4], vec![0u32; (cols + 1) * 4]);
            vblend_rgb_to_rgba32_scalar(&top, &bot, wy, &mut v0, cols);
            vblend_rgb_to_rgba32(&top, &bot, wy, &mut v1);
            assert_eq!(&v1[..cols * 4], &v0[..cols * 4], "vblend cols={cols} wy={wy}");
            let last = (cols - 1) * 4;
            v0.copy_within(last..last + 4, cols * 4);
            v1.copy_within(last..last + 4, cols * 4);

            for &dst_w in &[1u32, 3, 5, 6, 7, 8, 9, 15, 16, 17, 63, 64, 131] {
                let plan = resize_plan(cols as u32, 1, dst_w, 1);
                if plan.prefilter != [1, 1] {
                    continue;
                }
                let (w, ctx) = (dst_w as usize, format!("cols={cols} dst={dst_w}"));
                let (mut o0, mut o1) = (vec![0u8; w * 3], vec![0u8; w * 3]);
                hinterp_taps_to_rgb_scalar(&v0, &plan.x0, &plan.wx, &mut o0);
                // SAFETY: `v1` holds `(cols + 1) * 4` elements and every `plan.x0[x] < cols`.
                unsafe { hinterp_taps_to_rgb(&v1, &plan.x0, &plan.wx, &mut o1) };
                assert_eq!(o1, o0, "hinterp_rgb {ctx}");
                assert_eq!(
                    planes(w, 0u8, |r, g, b| unsafe {
                        hinterp_taps_to_planar_u8(&v1, &plan.x0, &plan.wx, r, g, b)
                    }),
                    planes(w, 0u8, |r, g, b| rgb_to_planar_u8_scalar(&o0, r, g, b, false)),
                    "hinterp_planar_u8 {ctx}"
                );
                assert_planes_f32(
                    &planes(w, 0f32, |r, g, b| unsafe {
                        hinterp_taps_to_planar_f32_scale(&v1, &plan.x0, &plan.wx, 1.0 / 255.0, r, g, b)
                    }),
                    &planes(w, 0f32, |r, g, b| rgb_to_planar_f32_scale_scalar(&o0, r, g, b, 1.0 / 255.0)),
                    &format!("hinterp_f32_scale {ctx}"),
                );
                assert_planes_f32(
                    &planes(w, 0f32, |r, g, b| unsafe {
                        hinterp_taps_to_planar_f32_div255(&v1, &plan.x0, &plan.wx, r, g, b)
                    }),
                    &planes(w, 0f32, |r, g, b| rgb_to_planar_f32_div255_scalar(&o0, r, g, b, false)),
                    &format!("hinterp_f32_div255 {ctx}"),
                );
                let (mut w0, mut w1, mut ws) = (vec![0u32; w], vec![0u32; w], vec![0u32; w]);
                rgb_to_rgb0_u32_scalar(&o0, &mut w0);
                to_rgb0_u32_scalar(&v0, &plan.x0, &plan.wx, &mut ws);
                unsafe { hinterp_taps_to_rgb0_u32(&v1, &plan.x0, &plan.wx, &mut w1) };
                assert_eq!(w1, w0, "hinterp_rgb0 {ctx}");
                assert_eq!(w1, ws, "hinterp_rgb0 scalar {ctx}");
            }
        }
    }
    // Exercise 8-wide AVX2 + 4-wide tail + scalar tail across every remainder 0..=33 and 640.
    let cols = 640usize;
    let (top, bot) = (noisy_bytes(901, cols * 3), noisy_bytes(902, cols * 3));
    let mut v = vec![0u32; (cols + 1) * 4];
    vblend_rgb_to_rgba32(&top, &bot, 1337, &mut v);
    let last = (cols - 1) * 4;
    v.copy_within(last..last + 4, cols * 4);
    for dst_w in (1u32..=35).chain([63, 64, 65, 127, 128, 319, 320, 639, 640]) {
        let plan = resize_plan(cols as u32, 1, dst_w, 1);
        if plan.prefilter != [1, 1] {
            continue;
        }
        let (mut got, mut want) = (vec![u32::MAX; dst_w as usize], vec![0u32; dst_w as usize]);
        to_rgb0_u32_scalar(&v, &plan.x0, &plan.wx, &mut want);
        // SAFETY: `v` holds `(cols + 1) * 4` elements and `plan.x0[x] < cols`.
        unsafe { hinterp_taps_to_rgb0_u32(&v, &plan.x0, &plan.wx, &mut got) };
        assert_eq!(got, want, "to_rgb0_u32_8wide dst_w={dst_w}");
    }
}

#[test]
fn warp_hinterp_and_fused_match_scalar_across_steps() {
    let cols = 128usize;
    let mut v = vec![0u32; cols * 4];
    vblend_rgb_to_rgba32(&noisy_bytes(77, cols * 3), &noisy_bytes(78, cols * 3), 777, &mut v);
    let hsv = HsvTables::new(0.012, 1.45, 0.72).unwrap();

    for &(count, rel_fu0, du) in &[
        (1usize, 0i64, 65536i64),
        (5, 32768, 98304),
        (6, 12345, 65536),
        (7, 12345, 131072),
        (8, 0, 50000),
        (17, 200_000, 110_000),
        (33, 6_000_000, -140_000),
        (63, 7_000_000, -90_000),
        (64, 100_000, 99_999),
    ] {
        let (mut o0, mut o1) = (vec![0u8; count * 3], vec![0u8; count * 3]);
        warp_hinterp_interior_to_rgb_scalar(&v, rel_fu0, du, &mut o0);
        warp_hinterp_interior_to_rgb(&v, rel_fu0, du, &mut o1);
        assert_eq!(o1, o0, "warp_hinterp count={count} du={du}");

        for hsv_opt in [None, Some(&hsv)] {
            for flip_lr in [false, true] {
                check_warp_fused(
                    &v,
                    rel_fu0,
                    du,
                    count + 7,
                    3,
                    3 + count,
                    hsv_opt,
                    flip_lr,
                    9,
                    true,
                    &format!("fused warp count={count} flip={flip_lr}"),
                );
            }
        }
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
            Sample { image: warp_plane(&plane, &m, ow, oh), boxes: Vec::new(), weights: None };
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
            warp_plane_fused(&plane, &m, ow, oh, hsv.as_ref(), do_ud, do_lr, dst);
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
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err(), "panic check {i}");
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
    let f0 = planes(256, 0f32, |r, g, b| rgb_to_planar_f32_div255_scalar(&src, r, g, b, false));
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2() {
        let f1 = planes(256, 0f32, |r, g, b| unsafe {
            super::planar::rgb_to_planar_f32_div255_avx2(&src, r, g, b, false)
        });
        assert_planes_f32(&f1, &f0, "avx2_div255");
    }
    let mut v = vec![0u32; 257 * 4];
    vblend_rgb_to_rgba32(&src, &src, 0, &mut v);
    v.copy_within(255 * 4..256 * 4, 256 * 4);
    let (x0, wx): (Vec<u32>, Vec<u32>) = ((0..256).collect(), vec![0u32; 256]);
    assert_planes_f32(
        &planes(256, 0f32, |r, g, b| unsafe { hinterp_taps_to_planar_f32_div255(&v, &x0, &wx, r, g, b) }),
        &f0,
        "hinterp_div255",
    );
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
fn hsv_avx2_fma_and_warp_u8_16px_match_scalar_bit_exact() {
    #[cfg(target_arch = "x86_64")]
    if super::has_avx2_fma() {
        use std::arch::x86_64::*;
        // SAFETY: `has_avx2_fma()` checked above.
        unsafe {
            let (v1, v65536) = (_mm256_set1_ps(1.0), _mm256_set1_ps(65536.0));
            for chunk in (1u32..=255).collect::<Vec<_>>().chunks(8) {
                let mut lanes = [1i32; 8];
                for (i, &d) in chunk.iter().enumerate() {
                    lanes[i] = d as i32;
                }
                let got = super::hsv::rcp65536_8_avx2_fma(
                    _mm256_cvtepi32_ps(_mm256_loadu_si256(lanes.as_ptr() as *const __m256i)),
                    v1,
                    v65536,
                );
                let mut out = [0i32; 8];
                _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, got);
                for (i, &d) in chunk.iter().enumerate() {
                    assert_eq!(out[i] as u32, super::hsv::RECIP[d as usize], "rcp65536 mismatch at d={d}");
                }
            }
        }
    }

    let hsv_cases = [
        HsvTables::new(0.015, 1.7, 0.6).unwrap(),
        HsvTables::new(-0.014, 0.35, 1.38).unwrap(),
        HsvTables::new(0.25, 0.499_999_97, 1.499_999_9).unwrap(),
        HsvTables::new(0.0, 0.0, 1.25).unwrap(),
        HsvTables::new(0.5, 2.3, 0.85).unwrap(),
    ];
    for (ci, hsv) in hsv_cases.iter().enumerate() {
        for &w in &[0usize, 1, 7, 8, 15, 16, 17, 23, 24, 25, 31, 32, 33, 48, 63, 64, 65] {
            let src = noisy_bytes(2000 + ci as u64 * 100 + w as u64, w * 3);
            let (mut s0, mut s1) = (src.clone(), src.clone());
            hsv_row_inplace_scalar(&mut s0, hsv);
            hsv_row_inplace(&mut s1, hsv);
            assert_eq!(s1, s0, "hsv_inplace c={ci} w={w}");
            #[cfg(target_arch = "x86_64")]
            if super::has_avx2() {
                let mut sa = src.clone();
                unsafe { super::hsv::hsv_row_inplace_avx2(&mut sa, hsv) };
                assert_eq!(sa, s0, "hsv_inplace_avx2 c={ci} w={w}");
            }
            for flip in [false, true] {
                assert_eq!(
                    planes(w, 0u8, |r, g, b| rgb_row_to_planar_fused(
                        &src,
                        Some(hsv),
                        flip,
                        &mut PlanarRow::U8 { r, g, b }
                    )),
                    planes(w, 0u8, |r, g, b| rgb_row_hsv_to_planar_scalar(
                        &src,
                        hsv,
                        flip,
                        &mut PlanarRow::U8 { r, g, b }
                    )),
                    "rgb_row_fused_u8 c={ci} w={w} flip={flip}"
                );
                assert_planes_f32(
                    &planes(w, 0f32, |r, g, b| {
                        rgb_row_to_planar_fused(&src, Some(hsv), flip, &mut PlanarRow::F32Div255 { r, g, b })
                    }),
                    &planes(w, 0f32, |r, g, b| {
                        rgb_row_hsv_to_planar_scalar(&src, hsv, flip, &mut PlanarRow::F32Div255 { r, g, b })
                    }),
                    &format!("rgb_row_fused_f32 c={ci} w={w} flip={flip}"),
                );
            }
        }
    }

    let cols = 160usize;
    let mut v = vec![0u32; cols * 4];
    vblend_rgb_to_rgba32(&noisy_bytes(310, cols * 3), &noisy_bytes(311, cols * 3), 1234, &mut v);
    for &count in &[0usize, 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65] {
        for &(rel_fu0, du) in &[(100_000i64, 90_000i64), (8_000_000, -100_000)] {
            for hsv_opt in [None, Some(&hsv_cases[0]), Some(&hsv_cases[3])] {
                for flip_lr in [false, true] {
                    check_warp_fused(
                        &v,
                        rel_fu0,
                        du,
                        count + 9,
                        4,
                        4 + count,
                        hsv_opt,
                        flip_lr,
                        0x5A,
                        false,
                        &format!(
                            "warp_16px_u8 count={count} du={du} hsv={} flip={flip_lr}",
                            hsv_opt.is_some()
                        ),
                    );
                }
            }
        }
    }
}
