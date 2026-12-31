use super::*;
use crate::rng::Rng;
use crate::test_util::{pattern_img, planar_from_rgb};

fn pattern(w: u32, h: u32) -> Image {
    pattern_img(w, h, |i| (i * 13 % 251) as u8)
}

/// Scale (mirrored sometimes, each axis its own) and translate, no rotation or shear: no vertical step.
fn random_upright(rng: &mut Rng, sw: u32, sh: u32) -> Affine {
    let mut scale = || {
        let s = rng.uniform(0.2, 3.0) as f64;
        if rng.chance(0.2) { -s } else { s }
    };
    let (sx, sy) = (scale(), scale());
    let (tx, ty) = (rng.uniform(-40.0, 90.0) as f64, rng.uniform(-40.0, 90.0) as f64);
    Affine::translate(-(sw as f64) / 2.0, -(sh as f64) / 2.0)
        .then(&Affine::scale(sx, sy))
        .then(&Affine::translate(tx, ty))
}

/// The colour at a 16.16 position from its definition: four taps looked up on their own.
fn blend(plane: &Plane, u: i64, v: i64) -> [u8; 3] {
    let px = |x: i64, y: i64| {
        let covers = |t: &&Tile| x >= t.dst[0] && x < t.dst[2] && y >= t.dst[1] && y < t.dst[3];
        plane.tiles.iter().filter(covers).last().map_or(plane.fill, |t| {
            t.img.pixel((x - t.dst[0] + t.src[0]) as u32, (y - t.dst[1] + t.src[1]) as u32)
        })
    };
    let (ix, iy, wx, wy) = (u >> 16, v >> 16, (u >> 5 & 2047) as u64, (v >> 5 & 2047) as u64);
    let taps = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(i, j)| px(ix + i, iy + j));
    let weights = [(2048 - wx) * (2048 - wy), wx * (2048 - wy), (2048 - wx) * wy, wx * wy];
    std::array::from_fn(|ch| {
        let sum: u64 = taps.iter().zip(weights).map(|(t, w)| t[ch] as u64 * w).sum();
        ((sum + (1 << 21)) >> 22) as u8
    })
}

/// The warp from its definition: each pixel on its own, its position in `i128`.
fn reference(plane: &Plane, m: &Affine, w: u32, h: u32) -> Image {
    let [a, b, c, d, e, f] = m.inverse().unwrap().0;
    let fixed = |v: f64| (v * 65536.0).round() as i64;
    crate::test_util::xy_img(w, h, |x, y| {
        let at = |s: f64, t: f64, o: f64, step: f64| {
            let first = fixed(s * 0.5 + t * (y as f64 + 0.5) + o - 0.5) as i128;
            (first + x as i128 * fixed(step) as i128) as i64
        };
        blend(plane, at(a, b, c, a), at(d, e, f, d))
    })
}

/// Up to four tiles around a point, cropped and spaced at random, so that gaps, borders and lone pixels all occur.
fn random_plane<'a>(rng: &mut Rng, images: &'a [Image]) -> Plane<'a> {
    let (pw, ph) = (1 + rng.below(150) as i64, 1 + rng.below(150) as i64);
    let (xc, yc) = (rng.below(pw as usize + 1) as i64, rng.below(ph as usize + 1) as i64);
    let mut tiles = PlaneTiles::new();
    for k in 0..4 {
        let img = &images[rng.below(images.len())];
        let gap = if rng.chance(0.3) { rng.below(9) as i64 } else { 0 };
        let side = |low: bool, centre: i64, len: u32, end: i64| {
            let (from, to) = if low { (0, centre - gap) } else { (centre + gap, end) };
            let n = (to - from).min(len as i64);
            if low { (to - n, to, len as i64 - n) } else { (from, from + n, 0) }
        };
        let (x0, x1, sx) = side(k % 2 == 0, xc, img.width, pw);
        let (y0, y1, sy) = side(k < 2, yc, img.height, ph);
        if x1 > x0 && y1 > y0 && !rng.chance(0.1) {
            tiles.push(Tile { img, dst: [x0, y0, x1, y1], src: [sx, sy] });
        }
    }
    Plane { width: pw as u32, height: ph as u32, fill: [114, rng.below(256) as u8, 3], tiles }
}

/// [`reference`] with perspective: each position takes its own division.
fn projective_reference(plane: &Plane, m: &Projective, w: u32, h: u32) -> Image {
    let inv = m.inverse().unwrap();
    crate::test_util::xy_img(w, h, |x, y| {
        let [u, v, d] = inv.homogeneous(0.5, y as f64 + 0.5);
        let (x, step) = (x as f64, [inv.0[0], inv.0[3], inv.0[6]]);
        let (u, v, d) = (x * step[0] + u, x * step[1] + v, x * step[2] + d);
        if d <= 0.0 {
            return plane.fill;
        }
        let fixed = |p: f64| ((p * (1.0 / d) - 0.5) * 65536.0).round_ties_even() as i64;
        blend(plane, fixed(u), fixed(v))
    })
}

/// The general path for any affine transform, given its inverse.
fn general(plane: &Plane, inv: &Affine, w: usize, out: &mut [u8]) {
    warp_general(&LineWarp::new(plane, inv, w), plane.fill, w, out);
}

/// Every output of a warp against [`reference`]: interleaved, planar bytes and floats, flipped, with and without HSV.
fn check_warp(plane: &Plane, m: &Affine, w: u32, h: u32, hsv: Option<&HsvTables>, ctx: &str) {
    check_outputs(plane, &m.into(), &reference(plane, m, w, h), hsv, ctx);
}

fn check_outputs(plane: &Plane, m: &Projective, want: &Image, hsv: Option<&HsvTables>, ctx: &str) {
    let (w, h) = (want.width, want.height);
    assert!(warp_plane(plane, m, w, h) == *want, "{ctx}: {m:?} into {w}x{h}");
    let area = (w * h) as usize;
    for flips in 0..4 {
        let (ud, lr) = (flips & 1 != 0, flips & 2 != 0);
        let flipped = crate::test_util::xy_img(w, h, |x, y| {
            let px = want.pixel(if lr { w - 1 - x } else { x }, if ud { h - 1 - y } else { y });
            hsv.map_or(px, |t| t.apply_pixel(px))
        });
        let (want_u8, want_f32) = planar_from_rgb(&flipped.data);
        let (mut u8s, mut f32s) = (vec![0xEE; 3 * area], vec![f32::NAN; 3 * area]);
        warp_plane_fused(plane, m, w, h, hsv, ud, lr, &mut PlanarDst::from_u8(&mut u8s, area));
        warp_plane_fused(plane, m, w, h, hsv, ud, lr, &mut PlanarDst::from_f32_div255(&mut f32s, area));
        assert!(u8s == want_u8, "{ctx} flips {flips}: {m:?} into {w}x{h}");
        crate::test_util::assert_f32_bits_eq(&f32s, &want_f32, ctx);
    }
}

/// Every sampling path against the definition: each number of pixels per load, both directions, blocks and tails of
/// every length, tile seams, gaps and image ends, for scales from 1/32 up and any angle.
#[test]
fn warps_of_random_planes_match_the_definition() {
    let mut rng = Rng::new(2024);
    let images: Vec<Image> = [(1, 1), (2, 9), (5, 3), (7, 70), (64, 48), (90, 90), (150, 31)]
        .into_iter()
        .map(|(w, h)| crate::test_util::noisy_image(w as u64, w, h))
        .collect();
    for case in 0..500 {
        let plane = random_plane(&mut rng, &images);
        let (w, h) = (1 + rng.below(75) as u32, 1 + rng.below(12) as u32);
        let mut scale = || {
            let s = 2f64.powf(rng.uniform(-4.9, 2.5) as f64);
            if rng.chance(0.3) { -s } else { s }
        };
        let (sx, sy) = (scale(), scale());
        let turn = match case % 4 {
            0 => Affine::rotate(rng.uniform(-180.0, 180.0) as f64),
            1 => Affine::rotate(rng.uniform(-0.5, 0.5) as f64).then(&Affine::shear(3.0, 0.0)),
            _ => Affine::IDENTITY,
        };
        let (cx, cy) = (rng.below(plane.width as usize + 1), rng.below(plane.height as usize + 1));
        let m = Affine::translate(-(cx as f64), -(cy as f64))
            .then(&Affine::scale(sx, sy))
            .then(&turn)
            .then(&Affine::translate(rng.below(w as usize + 1) as f64, rng.uniform(0.0, h as f32) as f64));
        let hsv = HsvTables::new(rng.uniform(-0.1, 0.1), rng.uniform(0.0, 2.2), rng.uniform(0.3, 2.2));
        check_warp(&plane, &m, w, h, hsv.as_ref().filter(|_| case % 3 != 0), &format!("case {case}"));
    }
}

/// The same with perspective: mild and steep tilts, the horizon inside the picture, any angle.
#[test]
fn warps_with_perspective_match_the_definition() {
    let mut rng = Rng::new(77);
    let images: Vec<Image> = [(1, 1), (2, 9), (5, 3), (7, 70), (64, 48), (90, 90), (150, 31)]
        .into_iter()
        .map(|(w, h)| crate::test_util::noisy_image(w as u64, w, h))
        .collect();
    let (mut hidden, mut blended) = (0, 0);
    for case in 0..600 {
        let plane = random_plane(&mut rng, &images);
        let (w, h) = (1 + rng.below(75) as u32, 1 + rng.below(12) as u32);
        let side = plane.width.max(plane.height).max(1) as f32;
        let p = [0.1, 1.0, 5.0][case % 3] / side;
        let tilt = match case % 5 {
            0 => Projective::tilt(rng.uniform(-p, p) as f64, 0.0),
            1 => Projective::tilt(0.0, rng.uniform(-p, p) as f64),
            _ => Projective::tilt(rng.uniform(-p, p) as f64, rng.uniform(-p, p) as f64),
        };
        let scale = 2f64.powf(rng.uniform(-3.0, 2.0) as f64);
        let turn = if case % 4 == 0 { 0.0 } else { rng.uniform(-180.0, 180.0) as f64 };
        let (cx, cy) = (rng.below(plane.width as usize + 1), rng.below(plane.height as usize + 1));
        let place = Affine::rotate(turn)
            .then(&Affine::scale(scale, scale))
            .then(&Affine::translate(rng.below(w as usize + 1) as f64, rng.uniform(0.0, h as f32) as f64));
        let m =
            Projective::from(Affine::translate(-(cx as f64), -(cy as f64))).then(&tilt).then(&place.into());
        let want = projective_reference(&plane, &m, w, h);
        let hsv = HsvTables::new(rng.uniform(-0.1, 0.1), rng.uniform(0.0, 2.2), rng.uniform(0.3, 2.2));
        check_outputs(&plane, &m, &want, hsv.as_ref().filter(|_| case % 3 != 0), &format!("case {case}"));
        let inv = m.inverse().unwrap();
        hidden +=
            (0..w * h).filter(|i| inv.apply((i % w) as f64 + 0.5, (i / w) as f64 + 0.5).is_none()).count();
        blended += want.data.as_chunks::<3>().0.iter().filter(|&&px| px != plane.fill).count();
    }
    assert!(hidden > 1000 && blended > 10_000, "{hidden} pixels behind the viewer, {blended} of the images");
}

/// Images and planes at the limits of the vector kernel's 16-bit coordinates and strides.
#[test]
fn wide_images_match_the_definition() {
    for (w, h) in [(10_922, 4), (10_923, 4), (32_767, 4), (32_769, 4), (40_000, 5), (4, 33_000)] {
        let img = crate::test_util::noisy_image(3, w, h);
        for (x, dst_x) in [(0i64, 0i64), (w as i64 - 40, 0), (w as i64 - 40, w as i64 - 40)] {
            let (x, dst_x) = (x.max(0), dst_x.max(0));
            let y = (h as i64 - 40).max(0);
            let dst = [dst_x, y, dst_x + w as i64 - x, h as i64];
            let tiles = PlaneTiles::single(Tile { img: &img, dst, src: [x, y] });
            let plane = Plane { width: w, height: h, fill: [114; 3], tiles };
            for near in [0.0, (dst[2] - 45) as f64] {
                let turn = Affine::translate(-near, -y as f64).then(&Affine::rotate(3.0));
                check_warp(&plane, &turn, 40, 6, None, &format!("{w}x{h}"));
                let m = Projective::from(turn).then(&Projective::tilt(1e-3, -2e-3));
                check_outputs(
                    &plane,
                    &m,
                    &projective_reference(&plane, &m, 40, 6),
                    None,
                    &format!("{w}x{h}"),
                );
            }
        }
    }
}

#[test]
fn projective_transforms_compose_and_invert() {
    let a = Affine::translate(-30.0, 12.0).then(&Affine::rotate(20.0)).then(&Affine::shear(3.0, -8.0));
    assert_eq!(Projective::from(a).as_affine(), Some(a));
    assert_eq!(Projective::from(a).inverse(), a.inverse().map(Into::into));
    assert!(Projective::from(Affine::IDENTITY).is_identity() && !Projective::tilt(1e-3, 0.0).is_identity());
    let m = Projective::from(a).then(&Projective::tilt(1e-3, -2e-3)).then(&Affine::scale(2.0, 0.5).into());
    assert_eq!(m.as_affine(), None);
    let inv = m.inverse().unwrap();
    let mut behind = 0;
    for (x, y) in [(0.0, 0.0), (100.0, 50.0), (-300.0, 200.0), (2500.0, 40.0), (0.0, 900.0), (-1500.0, 0.0)] {
        let (p, q) = a.apply(x, y);
        let w = 1e-3 * p - 2e-3 * q + 1.0;
        match m.apply(x, y) {
            Some((u, v)) => {
                assert!(w > 0.0 && (u - 2.0 * p / w).abs() < 1e-9 && (v - 0.5 * q / w).abs() < 1e-9);
                let (x2, y2) = inv.apply(u, v).unwrap();
                assert!(
                    (x2 - x).abs() < 1e-7 && (y2 - y).abs() < 1e-7,
                    "({x}, {y}) came back as ({x2}, {y2})"
                );
            }
            None => {
                assert!(w <= 0.0);
                behind += 1;
            }
        }
    }
    assert!((1..5).contains(&behind));
    assert_eq!(Projective([1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 0.0, 1.0]).inverse(), None);
    assert_eq!(Projective([f64::NAN; 9]).inverse(), None);
}

/// A step of -2^63, the least there is, stays the same when a mirrored row negates it.
#[test]
fn mirrored_rows_with_the_least_step_keep_their_pixels() {
    let far = 2f64.powi(47);
    for (w, h) in [(2, 1), (1, 2), (2, 2)] {
        let img = crate::test_util::noisy_image(7, w, h);
        let plane = Plane::image(&img, [114; 3]);
        // Destination to source: down, or to the left, by 2^47 pixels per column.
        for inv in [
            Affine([1.0, 0.0, 0.0, -far, 1.0, far / 2.0]),
            Affine([-far, 0.0, far / 2.0 + 0.5, 0.0, 1.0 / far, 0.5]),
        ] {
            let m = inv.inverse().unwrap();
            assert_eq!(m.inverse(), Some(inv));
            for (dw, dh) in [(1, 1), (2, 1), (2, 2), (9, 2)] {
                check_warp(&plane, &m, dw, dh, None, "least step");
            }
        }
    }
}

#[test]
fn overlapping_tiles_shear_and_extreme_transforms_match_the_definition() {
    let images = [(40, 30), (33, 41), (28, 28)].map(|(w, h)| crate::test_util::noisy_image(w as u64, w, h));
    let mut tiles = PlaneTiles::new();
    tiles.push(Tile { img: &images[0], dst: [0, 0, 40, 30], src: [0, 0] });
    tiles.push(Tile { img: &images[1], dst: [20, 10, 50, 50], src: [2, 1] });
    tiles.push(Tile { img: &images[2], dst: [52, 5, 60, 25], src: [9, 3] });
    let plane = Plane { width: 60, height: 50, fill: [9, 114, 200], tiles };
    for m in [
        Affine::scale(1.3, 0.8),
        Affine::scale(-0.4, 1.0).then(&Affine::translate(30.0, 0.0)),
        Affine::rotate(33.0).then(&Affine::translate(3.0, 20.0)),
        // Shear along x only: rows stay level, but each starts at its own column.
        Affine([1.0, 0.4, -3.0, 0.0, 1.0, 0.0]),
        Affine([1.0, 0.0, 0.0, 0.4, 1.0, -3.0]),
        // One destination pixel spans thousands of source pixels, or the reverse.
        Affine::scale(1e-4, 1e-4).then(&Affine::translate(3.0, 3.0)),
        Affine::scale(4000.0, 4000.0).then(&Affine::translate(-80_000.0, -60_000.0)),
        Affine::rotate(20.0).then(&Affine::scale(1e-4, 1.0)),
        Affine::translate(1e9, 0.0),
    ] {
        for (w, h) in [(1, 1), (8, 3), (41, 37)] {
            check_warp(&plane, &m, w, h, None, "overlap");
        }
    }
    // Transforms that no source position survives must not panic or read out of bounds.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300, 1e-300] {
        for k in 0..6 {
            let mut m = Affine::rotate(10.0);
            m.0[k] = bad;
            assert_eq!(warp_plane(&plane, &m.into(), 19, 5).data.len(), 19 * 5 * 3);
            let mut m = Affine::IDENTITY;
            m.0[k] = bad;
            let mut out = vec![0f32; 3 * 19 * 5];
            let mut dst = PlanarDst::from_f32_div255(&mut out, 19 * 5);
            warp_plane_fused(&plane, &m.into(), 19, 5, None, true, true, &mut dst);
        }
    }
}

#[test]
fn matrix_algebra_identity_translation_and_mirror() {
    let m = Affine::rotate(30.0).then(&Affine::scale(2.0, 1.5)).then(&Affine::translate(3.0, -4.0));
    let inv = m.inverse().unwrap();
    let (x, y) = m.apply(5.0, 7.0);
    let (bx, by) = inv.apply(x, y);
    assert!((bx - 5.0).abs() < 1e-9 && (by - 7.0).abs() < 1e-9 && m.then(&inv).is_identity());
    assert!((m.det() - 3.0).abs() < 1e-9);
    // OpenCV convention: +90 degrees takes the x axis to -y (up on screen).
    let (rx, ry) = Affine::rotate(90.0).apply(1.0, 0.0);
    assert!(rx.abs() < 1e-12 && (ry + 1.0).abs() < 1e-12);

    let img = pattern(31, 17);
    assert_eq!(warp_affine(&img, &Affine::IDENTITY, 31, 17, [1, 2, 3]), img);
    let t = warp_affine(&img, &Affine::translate(3.0, 2.0), 31, 17, [1, 2, 3]);
    assert_eq!((t.pixel(3, 2), t.pixel(30, 16)), (img.pixel(0, 0), img.pixel(27, 14)));
    assert_eq!((t.pixel(0, 0), t.pixel(2, 5)), ([1, 2, 3], [1, 2, 3]));

    let m_img = pattern(20, 10);
    let out = warp_affine(&m_img, &Affine([-1.0, 0.0, 20.0, 0.0, 1.0, 0.0]), 20, 10, [0; 3]);
    for x in 0..20 {
        assert_eq!(out.pixel(x, 4), m_img.pixel(19 - x, 4));
    }
}

#[test]
fn row_path_matches_the_general_path() {
    let mut rng = Rng::new(5);
    let images = [(40, 30), (17, 53), (64, 64), (5, 3), (1, 1)].map(|(w, h)| pattern(w, h));
    for case in 0..400 {
        let img = &images[case % images.len()];
        let m = random_upright(&mut rng, img.width, img.height);
        let inv = m.inverse().unwrap();
        assert_eq!((inv.0[3] * (1 << FRAC) as f64).round(), 0.0);
        let (w, h) = (1 + rng.below(70), 1 + rng.below(50));
        let border = [rng.below(256) as u8, 114, 7];
        let (mut rows, mut lines) = (vec![0u8; w * h * 3], vec![0u8; w * h * 3]);
        warp_rows(&Plane::image(img, border), &inv, w, &mut rows);
        general(&Plane::image(img, border), &inv, w, &mut lines);
        assert_eq!(rows, lines, "case {case}: {m:?} into {w}x{h}");
    }
}

#[test]
fn plane_warps_as_its_rendered_image() {
    let mut rng = Rng::new(8);
    let images = [(30, 20), (25, 41), (12, 12), (50, 9)].map(|(w, h)| pattern(w, h));
    for case in 0..200 {
        let (pw, ph) = (40 + rng.below(30) as i64, 40 + rng.below(30) as i64);
        let (xc, yc) = (rng.below(pw as usize) as i64, rng.below(ph as usize) as i64);
        let mut tiles = PlaneTiles::new();
        for (k, img) in images.iter().enumerate() {
            let (w, h) = (img.width as i64, img.height as i64);
            let (x0, x1) = if k % 2 == 0 { ((xc - w).max(0), xc) } else { (xc, (xc + w).min(pw)) };
            let (y0, y1) = if k < 2 { ((yc - h).max(0), yc) } else { (yc, (yc + h).min(ph)) };
            if x1 > x0 && y1 > y0 {
                let src = [if k % 2 == 0 { w - (x1 - x0) } else { 0 }, if k < 2 { h - (y1 - y0) } else { 0 }];
                tiles.push(Tile { img, dst: [x0, y0, x1, y1], src });
            }
        }
        let plane = Plane { width: pw as u32, height: ph as u32, fill: [114; 3], tiles };
        let rendered = plane.render();
        let (w, h) = (1 + rng.below(60) as u32, 1 + rng.below(60) as u32);
        let m = if case % 4 == 3 {
            Affine::rotate(rng.uniform(-30.0, 30.0) as f64).then(&Affine::translate(10.0, 5.0))
        } else {
            random_upright(&mut rng, plane.width, plane.height)
        };
        let warped = warp_plane(&plane, &m.into(), w, h);
        assert_eq!(warped, warp_affine(&rendered, &m, w, h, [114; 3]), "case {case}");
        let mut lines = vec![0u8; (w * h * 3) as usize];
        general(&plane, &m.inverse().unwrap(), w as usize, &mut lines);
        assert_eq!(warped.data, lines, "case {case}");
    }
}

#[test]
fn plane_row_gap_fill_and_cropped_tiles_match_reference() {
    let (a, b, c) = (pattern(16, 14), pattern(13, 11), pattern(11, 9));
    for fill in [[114, 114, 114], [17, 99, 211]] {
        let (mut disjoint, mut overlapping) = (PlaneTiles::new(), PlaneTiles::new());
        for t in [
            Tile { img: &b, dst: [20, 2, 30, 10], src: [3, 2] },
            Tile { img: &a, dst: [3, 0, 15, 10], src: [2, 3] },
            Tile { img: &c, dst: [34, 4, 42, 10], src: [1, 2] },
        ] {
            disjoint.push(t);
        }
        overlapping.push(Tile { img: &a, dst: [2, 1, 14, 11], src: [3, 2] });
        overlapping.push(Tile { img: &b, dst: [8, 2, 18, 10], src: [2, 1] });

        for tiles in [disjoint, overlapping] {
            let plane = Plane { width: 48, height: 14, fill, tiles };
            for y in -1..15i64 {
                for &(x0, cols) in &[(-4i64, 56usize), (0, 48), (6, 20), (15, 5)] {
                    let mut got = vec![0xFFu8; cols * 3];
                    plane.row(y, x0, &mut got);
                    let mut want = Vec::with_capacity(cols * 3);
                    for col in 0..cols {
                        let x = x0 + col as i64;
                        let mut px = fill;
                        for t in plane.tiles.iter() {
                            let [tx0, ty0, tx1, ty1] = t.dst;
                            if x >= tx0 && x < tx1 && y >= ty0 && y < ty1 {
                                let sx = (x - tx0 + t.src[0]) as u32;
                                let sy = (y - ty0 + t.src[1]) as u32;
                                px = t.img.pixel(sx, sy);
                            }
                        }
                        want.extend_from_slice(&px);
                    }
                    assert_eq!(got, want, "fill={fill:?} y={y} x0={x0} cols={cols}");
                }
            }
            assert_eq!(plane.render(), crate::par::serial(|| plane.render()));
        }
    }

    // Cropped single tile with shear reads only the shown part.
    let img = pattern(4, 4);
    for (dst, src) in [([0, 0, 2, 2], [0, 0]), ([0, 0, 2, 2], [2, 2]), ([0, 0, 3, 2], [1, 0])] {
        let plane = Plane {
            width: dst[2] as u32,
            height: dst[3] as u32,
            fill: [114; 3],
            tiles: PlaneTiles::single(Tile { img: &img, dst, src }),
        };
        for m in [
            Affine([1.0, 0.0, -2.0, 1.0, 1.0, -4.0]),
            Affine([1.0, 0.3, 0.0, 0.2, 1.0, 0.0]),
            Affine::rotate(20.0).then(&Affine::scale(2.0, 2.0)),
        ] {
            for (w, h) in [(1, 1), (5, 4)] {
                assert_eq!(
                    warp_plane(&plane, &m.into(), w, h),
                    warp_affine(&plane.render(), &m, w, h, [114; 3])
                );
            }
        }
    }
}

#[test]
fn empty_overflow_huge_step_and_parallel_edge_cases() {
    let src = pattern(1, 1);
    for (w, h) in [(0, u32::MAX), (u32::MAX, 0), (0, 0)] {
        let out = warp_affine(&src, &Affine::IDENTITY, w, h, [1; 3]);
        assert_eq!((out.width, out.height, out.data.len()), (w, h, 0));
    }
    let wide = Image { width: 1 << 30, height: 0, data: Vec::new() };
    assert!(warp_affine(&wide, &Affine::IDENTITY, 1, 0, [1; 3]).data.is_empty());

    for (pw, ph) in [(0, 0), (0, 5), (5, 0)] {
        let plane = Plane { width: pw, height: ph, fill: [9, 8, 7], tiles: PlaneTiles::new() };
        let r = plane.render();
        assert_eq!((r.width, r.height, r.data.len()), (pw, ph, 0));
        for m in [Affine::translate(1.0, 2.0), Affine::rotate(10.0)] {
            assert_eq!(warp_plane(&plane, &m.into(), 3, 2), Image::new(3, 2, [9, 8, 7]));
        }
    }

    // Huge step where `du * (width - 1)` overflows `i64` while every running position fits.
    let m_huge = Affine::scale(2f64.powi(-39), 1.0).then(&Affine::translate(128.5, 0.0));
    let mut lines = vec![0u8; 257 * 3];
    general(&Plane::image(&src, [114; 3]), &m_huge.inverse().unwrap(), 257, &mut lines);
    assert_eq!(warp_affine(&src, &m_huge, 257, 1, [114; 3]).data, lines);

    // Positions leaving `i64` or step > 32 src px/dst px take the general path; LSJ scales down to 0.05 fit.
    let m_wrap = Affine::scale(2f64.powi(-39), 1.0).then(&Affine::translate(-0.5, 0.0));
    let inv_wrap = m_wrap.inverse().unwrap();
    assert!(!rows_fit(&inv_wrap, 512) && !rows_fit(&inv_wrap, 1));
    assert!(!rows_fit(&Affine::scale(0.02, 1.0).inverse().unwrap(), 10));
    assert!(rows_fit(&Affine::scale(0.05, 1.0).inverse().unwrap(), 10));
    assert!(rows_fit(&Affine::scale(0.1, 1.0).inverse().unwrap(), 10));
    assert!(rows_fit(&Affine::scale(0.25, 1.0).inverse().unwrap(), 10));
    {
        let zero = Image::new(1, 1, [0; 3]);
        let mut g = vec![0u8; 512 * 3];
        general(&Plane::image(&zero, [114; 3]), &inv_wrap, 512, &mut g);
        assert_eq!(&g[511 * 3..], &[57; 3]);
        assert_eq!(warp_affine(&zero, &m_wrap, 512, 1, [114; 3]).data, g);
    }

    // Parallel matches serial.
    let big = pattern(400, 300);
    let m = Affine::translate(-200.0, -150.0)
        .then(&Affine::rotate(17.0))
        .then(&Affine::scale(1.3, 1.3))
        .then(&Affine::translate(320.0, 320.0));
    assert_eq!(
        warp_affine(&big, &m, 640, 640, [114; 3]),
        crate::par::serial(|| warp_affine(&big, &m, 640, 640, [114; 3]))
    );
}

#[test]
fn warp_rows_fused_reverse_row_cache_and_paired_general_match_reference() {
    let (a, b, c, d) = (pattern(33, 29), pattern(27, 31), pattern(19, 23), pattern(1, 1));
    let mut tiles = PlaneTiles::new();
    for t in [
        Tile { img: &a, dst: [0, 0, 33, 29], src: [0, 0] },
        Tile { img: &b, dst: [33, 0, 60, 29], src: [0, 2] },
        Tile { img: &c, dst: [14, 29, 33, 52], src: [0, 0] },
        Tile { img: &d, dst: [33, 29, 34, 30], src: [0, 0] },
    ] {
        tiles.push(t);
    }
    let plane = Plane { width: 64, height: 64, fill: [114; 3], tiles };
    let m_upright =
        Affine::translate(-32.0, -32.0).then(&Affine::scale(0.85, 0.9)).then(&Affine::translate(30.0, 28.0));
    let m_rot = Affine::translate(-32.0, -32.0)
        .then(&Affine::rotate(19.0))
        .then(&Affine::shear(3.0, -2.0))
        .then(&Affine::translate(31.0, 29.0));
    for m in [m_upright, m_rot] {
        for &(ow, oh) in &[(1u32, 1u32), (5, 7), (17, 19), (63, 49)] {
            let mut ref_img = warp_plane(&plane, &m.into(), ow, oh);
            let (stride, h) = (ref_img.stride(), oh as usize);
            for y in 0..h / 2 {
                let (top, bot) = ref_img.data.split_at_mut((h - 1 - y) * stride);
                top[y * stride..(y + 1) * stride].swap_with_slice(&mut bot[..stride]);
            }
            let (area, want) = (ow as usize * oh as usize, planar_from_rgb(&ref_img.data).0);
            let mut got = vec![0xEEu8; 3 * area];
            warp_plane_fused(
                &plane,
                &m.into(),
                ow,
                oh,
                None,
                true,
                false,
                &mut PlanarDst::from_u8(&mut got, area),
            );
            assert_eq!(got, want, "{ow}x{oh} {m:?}");
        }
    }
}
