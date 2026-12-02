use super::*;
use crate::rng::Rng;

fn pattern(w: u32, h: u32) -> Image {
    let data = (0..(w * h * 3) as usize).map(|i| (i * 13 % 251) as u8).collect();
    Image { width: w, height: h, data }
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
        let (mut rows, mut general) = (vec![0u8; w * h * 3], vec![0u8; w * h * 3]);
        warp_rows(&Plane::image(img, border), &inv, w, &mut rows);
        warp_general(img, &inv, w, border, &mut general);
        assert_eq!(rows, general, "case {case}: {m:?} into {w}x{h}");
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
        let warped = warp_plane(&plane, &m, w, h);
        assert_eq!(warped, warp_affine(&rendered, &m, w, h, [114; 3]), "case {case}");
        let mut general = vec![0u8; (w * h * 3) as usize];
        warp_general(&rendered, &m.inverse().unwrap(), w as usize, [114; 3], &mut general);
        assert_eq!(warped.data, general, "case {case}");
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
                assert_eq!(warp_plane(&plane, &m, w, h), warp_affine(&plane.render(), &m, w, h, [114; 3]));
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
            assert_eq!(warp_plane(&plane, &m, 3, 2), Image::new(3, 2, [9, 8, 7]));
        }
    }

    // Huge step where `du * (width - 1)` overflows `i64` while every running position fits.
    let m_huge = Affine::scale(2f64.powi(-39), 1.0).then(&Affine::translate(128.5, 0.0));
    let mut general = vec![0u8; 257 * 3];
    warp_general(&src, &m_huge.inverse().unwrap(), 257, [114; 3], &mut general);
    assert_eq!(warp_affine(&src, &m_huge, 257, 1, [114; 3]).data, general);

    // Positions leaving `i64` or step > 4 src px/dst px take the general path.
    let m_wrap = Affine::scale(2f64.powi(-39), 1.0).then(&Affine::translate(-0.5, 0.0));
    let inv_wrap = m_wrap.inverse().unwrap();
    assert!(!rows_fit(&inv_wrap, 512, 1) && !rows_fit(&inv_wrap, 1, 1));
    assert!(!rows_fit(&Affine::scale(0.2, 1.0).inverse().unwrap(), 10, 1));
    assert!(rows_fit(&Affine::scale(0.25, 1.0).inverse().unwrap(), 10, 1));
    #[cfg(not(debug_assertions))]
    {
        let zero = Image::new(1, 1, [0; 3]);
        let mut g = vec![0u8; 512 * 3];
        warp_general(&zero, &inv_wrap, 512, [114; 3], &mut g);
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
            let mut ref_img = warp_plane(&plane, &m, ow, oh);
            let (stride, h) = (ref_img.stride(), oh as usize);
            for y in 0..h / 2 {
                let (top, bot) = ref_img.data.split_at_mut((h - 1 - y) * stride);
                top[y * stride..(y + 1) * stride].swap_with_slice(&mut bot[..stride]);
            }
            let area = ow as usize * oh as usize;
            let mut want = vec![0u8; 3 * area];
            for (i, px) in ref_img.data.as_chunks::<3>().0.iter().enumerate() {
                (want[i], want[area + i], want[2 * area + i]) = (px[0], px[1], px[2]);
            }
            let mut got = vec![0xEEu8; 3 * area];
            warp_plane_fused(&plane, &m, ow, oh, None, true, false, &mut PlanarDst::from_u8(&mut got, area));
            assert_eq!(got, want, "{ow}x{oh} {m:?}");
        }
    }
}
