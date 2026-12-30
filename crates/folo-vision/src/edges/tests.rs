use super::*;

fn pattern_img(w: u32, h: u32, pixel: impl Fn(usize, usize, usize) -> usize) -> Image {
    let mut img = Image::new(w, h, [0; 3]);
    let w = w as usize;
    for (n, byte) in img.data.iter_mut().enumerate() {
        *byte = pixel((n / 3) % w, n / (w * 3), n % 3) as u8;
    }
    img
}

fn pattern() -> Image {
    pattern_img(96, 63, |x, y, k| {
        x * 3 + y * 5 + k * 37 + usize::from(x >= 15) * 90 + usize::from(y >= 49) * 72
    })
}

fn candidate() -> Detection {
    Detection { score: 0.75, class: 9, bbox: Xyxy::new(13., 5.125, 81., 50.5) }
}

fn map_det(lb: &Letterbox, score: f32, class: u32, xyxy: [f32; 4]) -> Detection {
    Detection { score, class, bbox: Xyxy::from_array(lb.map_xyxy(xyxy)) }
}

fn make_planar_f32(img: &Image, lb: &Letterbox) -> Vec<f32> {
    let mut out = vec![0f32; 3 * lb.out[0] as usize * lb.out[1] as usize];
    lb.apply_planar_f32(img, 114, 1.0 / 255.0, &mut out);
    out
}
fn make_rgb0(img: &Image, lb: &Letterbox) -> Vec<u32> {
    let mut out = vec![0u32; lb.out[0] as usize * lb.out[1] as usize];
    lb.apply_rgb0_u8(img, 114, &mut out);
    out
}

#[test]
fn batch_rows_read_their_own_pixels_and_padding() {
    let imgs = [pattern(), Image::new(89, 79, [20, 120, 52])];
    let lbs = imgs.each_ref().map(|im| Letterbox::compute(im.width, im.height, 96, 96, &Default::default()));
    let mut rows = [vec![candidate()], vec![candidate()]];
    refine_batch(&imgs.each_ref(), &lbs, &mut rows, None, None);
    assert_ne!(rows[0], rows[1]);
    for ((img, lb), result) in imgs.iter().zip(&lbs).zip(rows) {
        let mut one = [candidate()];
        refine_image(img, lb, &mut one);
        assert_eq!(result, one);
    }
}

#[test]
fn two_pixel_cutoff_precedes_unmapping() {
    let img = Image::new(128, 128, [20, 120, 52]);
    let lb = Letterbox::compute(128, 128, 96, 96, &Default::default());
    let x = 52. + 3. / 262144.;
    let d = Detection { bbox: Xyxy::new(x, 18., x + 2., 52.), ..candidate() };
    assert!(good(d.bbox) && !good(Xyxy::from_array(lb.map_xyxy(lb.unmap_xyxy(d.bbox.to_array())))));
    let mut host = [vec![d]];
    refine_batch(&[&img], &[lb], &mut host, None, None);
    let meta = ImageMeta { index: 0, orig_size: lb.orig, ratio: lb.ratio, pad: lb.pad };
    let pixels: Vec<u8> = [20, 120, 52].into_iter().flat_map(|v| std::iter::repeat_n(v, 96 * 96)).collect();
    let mut net = [d];
    refine_planar(&pixels, 96, &meta, &mut net, None, None);
    assert!(net[0] != d && host[0] == net);
}

#[test]
fn cached_taps_match_bilinear_rgb_with_asymmetric_padding() {
    let img = pattern();
    let canvas = Canvas::rgb(&img, [9., 16.]);
    // The canvas stores the original image without the padding. Include
    // off-image samples and the last pixel on both axes.
    let at = |x: usize, y: usize, c: usize| f32::from(img.data[3 * (y.min(62) * 96 + x.min(95)) + c]);
    for y in [-2., 16.5, 16.625, 33.75, 77.75, 78.5, 96.] {
        let ty = canvas.tap(y, 1);
        let b = (y - 16.5).clamp(0., 62.);
        for x in [-3., 9.5, 10., 40.625, 66.125, 104.25, 104.5, 112.] {
            let tx = canvas.tap(x, 0);
            let a = (x - 9.5).clamp(0., 95.);
            let (i, j) = (a as usize, b as usize);
            let (u, v) = (a.fract(), b.fract());
            let want = std::array::from_fn(|c| {
                let row = |r| (1. - u) * at(i, r, c) + u * at(i + 1, r, c);
                (1. - v) * row(j) + v * row(j + 1)
            });
            assert_eq!(canvas.sample(tx, ty), want);
        }
    }
}

#[test]
fn interleaved_scan_matches_planar_at_the_end_of_dense_and_sparse_buffers() {
    // Include subpixel taps in the final pair, an integral tap on the
    // last pixel, and a right-edge tap with another row immediately after it.
    let img = pattern_img(7, 6, |x, y, k| x * 29 + y * 83 + k * 47);
    let lb = Letterbox { pad: [3., 1.], out: [13, 9], ..Letterbox::identity(7, 6) };
    let (meta, planar) = planar_u8(&img, &lb, 114);
    let reference = Canvas::planar(&planar, 13, &meta);
    let compact = lb.apply_selected_rows(&img, &[0, 4, 5]);
    let map = [0, u32::MAX, u32::MAX, u32::MAX, 1, 2];
    for canvas in [Canvas::rgb(&img, lb.pad), Canvas::sparse_rgb(&compact, &map, &lb)] {
        for axis in [0, 1] {
            let scan = |c: &Canvas<'_>| {
                let coords = [[3.5, 4.123, 8.5, 9.375, 9.5, 20.], [1.5, 5.5, 5.913, 6.125, 6.5, 12.]];
                let taps = std::array::from_fn(|j| c.tap(coords[axis][j % coords[axis].len()], axis));
                coords[1 - axis]
                    .map(|at| c.sample_row(&taps, c.tap(at, 1 - axis), axis).map(|p| p.map(f32::to_bits)))
            };
            assert_eq!(scan(&canvas), scan(&reference));
        }
    }
}

// The kernel behind `features` and the portable path must agree bit for bit.
#[track_caller]
fn check_kernel(label: &str, canvas: &Canvas<'_>, bbox: [f32; 4]) {
    let bits = |s: &StripStats| {
        let totals = [s.raw, s.front, s.den, s.den2].map(f32::to_bits);
        (s.steps.map(|row| row.map(f32::to_bits)), totals)
    };
    let strips = Strips::new(canvas, bbox);
    for (side, got) in strip_stats(canvas, &strips).iter().enumerate() {
        let want = strip_stats_scalar(canvas, &strips, side);
        assert_eq!(bits(got), bits(&want), "{label} {bbox:?} side {side}");
    }
}

#[test]
fn strip_kernel_matches_the_scalar_reference_on_every_layout() {
    let mut rng = folo_test_support::FixtureRng::new(0xED6E);
    for (w, h, out) in [(2u32, 2u32, 9u32), (7, 5, 32), (61, 90, 96), (400, 90, 256)] {
        let img = pattern_img(w, h, |x, y, k| (x * 131 + y * 89 + k * 57) ^ (x * y + k * 3));
        let lb = Letterbox::compute(w, h, out, out, &Default::default());
        let resized = Letterbox { out: lb.resized, pad: [0.; 2], ..lb }.apply(&img, 114);
        let (mut planar, rgb0) = (make_planar_f32(&img, &lb), make_rgb0(&img, &lb));
        let (meta, planar_u8) = planar_u8(&img, &lb, 114);
        let rows: Vec<usize> = (0..lb.resized[1] as usize).collect();
        let map: Vec<u32> = rows.iter().map(|&r| r as u32).collect();
        let compact = lb.apply_selected_rows(&img, &rows);
        let bounds = lb_bounds(&lb);
        let [bw, bh] = [bounds[2] - bounds[0], bounds[3] - bounds[1]];
        // The whole image and its last pixels put taps on the end of the buffer.
        let mut boxes = vec![bounds, [bounds[2] - 2., bounds[3] - 2., bounds[2], bounds[3]]];
        boxes.extend((0..12).map(|_| {
            let (x, y) = (bounds[0] + rng.range(0., bw - 2.), bounds[1] + rng.range(0., bh - 2.));
            [x, y, x + rng.range(2., bounds[2] - x), y + rng.range(2., bounds[3] - y)]
        }));
        let n = out as usize;
        for &b in &boxes {
            check_kernel("rgb", &Canvas::rgb(&resized, lb.pad), b);
            check_kernel("sparse rgb", &Canvas::sparse_rgb(&compact, &map, &lb), b);
            check_kernel("rgb0", &Canvas::rgb0(&rgb0, n, &lb), b);
            check_kernel("planar u8", &Canvas::planar(&planar_u8, n, &meta), b);
            check_kernel("planar f32", &Canvas::planar_f32(&planar, n, n, &lb), b);
        }
        // Values outside 0..=1 saturate and NaN reads as zero, as in the scalar cast.
        for (i, v) in planar.iter_mut().enumerate() {
            match i % 11 {
                0 => *v = f32::NAN,
                3 => *v = f32::INFINITY,
                5 => *v = -3.5,
                8 => *v = 1e12,
                _ => {}
            }
        }
        for &b in &boxes {
            check_kernel("extreme f32", &Canvas::planar_f32(&planar, n, n, &lb), b);
        }
    }
}

// Dense RGB holds no padding, so the origin of its indices lies before the buffer: by whole rows below a top
// pad and by whole pixels right of a left pad. A tap of one axis alone is then before the buffer too, and only
// its sum with the other axis is inside. The debug assertion on each read checks that sum.
#[test]
fn strip_kernel_reads_padded_rgb_from_inside_the_buffer() {
    let (w, h) = (48., 40.);
    let img = pattern_img(48, 40, |x, y, k| (x * 131 + y * 89 + k * 57) ^ (x * y + k * 3));
    for pad in [
        [28., 0.],
        [0., 28.],
        [9., 16.],
        [28.75, 0.5],
        [0.5, 28.25],
        [6.5, 3.25],
        [-3., 0.],
        [0., -3.],
        [-2.5, -7.25],
        [11.5, -4.],
        [-4., 11.5],
    ] {
        let canvas = Canvas::rgb(&img, pad);
        let [x, y] = pad;
        let corner = [x, y, x + 9.5, y + 7.25];
        // Away from the last row and column, where a fractional pad has no second pixel to blend.
        for bbox in
            [corner, [x + 1., y + 1., x + w - 10., y + h - 10.], [x + 17.25, y + 11.5, x + 30.125, y + 29.]]
        {
            #[cfg(target_arch = "x86_64")]
            {
                let (strips, src) = (Strips::new(&canvas, bbox), simd::Source::of(&canvas.pixels));
                for side in 0..4 {
                    let inside = src.covers(&strips.taps[side], &strips.along[side % 2]);
                    assert!(inside, "pad {pad:?} {bbox:?} side {side} skips the kernel");
                }
            }
            check_kernel(&format!("pad {pad:?}"), &canvas, bbox);
        }
        // The left side meets the case above under a top pad, and the top side beside a left pad.
        let Pixels::RgbU8 { origin, .. } = canvas.pixels else { unreachable!() };
        let taps = Strips::new(&canvas, corner).taps;
        let before = [0, 1].map(|side: usize| taps[side].iter().any(|t| t.index < origin));
        assert_eq!(before, [y >= 1., x >= 1.], "pad {pad:?}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn kernel_bounds_accept_only_reads_inside_the_buffer() {
    let covers = |pixels: Pixels<'_>, tap: usize, along: usize| {
        let at = |index| Tap { index, next: index, fraction: 0. };
        simd::Source::of(&pixels).covers(&[at(tap); STEPS + 1], &[at(along); ALONG])
    };
    // Eight bytes fit at offsets 0 to 82.
    let rgb = |origin| Pixels::RgbU8 { data: &[0; 90], origin };
    assert!(covers(rgb(0), 60, 22) && !covers(rgb(0), 60, 23));
    assert!(covers(rgb(100), 60, 122) && !covers(rgb(100), 60, 123));
    assert!(covers(rgb(100), 60, 40) && !covers(rgb(100), 60, 39) && !covers(rgb(100), 0, 0));
    assert!(!covers(rgb(0), usize::MAX, 1));
    // The last color plane decides: elements 0 to 8 of 10 have a neighbor in it.
    let planar = || Pixels::PlanarF32 { data: &[0.; 30], plane: 10 };
    assert!(covers(planar(), 5, 3) && !covers(planar(), 5, 4));
    assert!(!covers(planar(), usize::MAX / 2, 0));
}

#[test]
fn all_four_sides_keep_the_scalar_projection_order() {
    let x: [[f32; COLS]; 4] =
        std::array::from_fn(|side| std::array::from_fn(|i| ((i * 17 + side * 41) % 79) as f32 / 11. - 4.));
    let scalar = project_scalar(&x, &SIDE, &SIDE_SCALE, &SIDE_BIAS);
    let actual = project(&x, &SIDE, &SIDE_SCALE, &SIDE_BIAS);
    for ((input, s_out), a_out) in x.iter().zip(scalar).zip(actual) {
        for (j, (sv, av)) in s_out.into_iter().zip(a_out).enumerate() {
            let mut sum = 0.;
            for (a, weights) in input.iter().zip(&SIDE) {
                sum += *a * f32::from(weights[j]);
            }
            let z = sum * SIDE_SCALE[j] + SIDE_BIAS[j];
            let exact = z / (1. + (-z).exp());
            assert_eq!(sv.to_bits(), exact.to_bits());
            assert!((av - exact).abs() < 1e-5, "SIDE col {j}: {av} vs {exact}");
        }
    }
    let linked: [[f32; 144]; 4] =
        std::array::from_fn(|side| std::array::from_fn(|i| ((i * 29 + side * 13) % 97) as f32 / 12. - 4.));
    let b_scalar = project_scalar(&linked, &BOX, &BOX_SCALE, &BOX_BIAS);
    let b_actual = project(&linked, &BOX, &BOX_SCALE, &BOX_BIAS);
    for (s_row, a_row) in b_scalar.iter().zip(&b_actual) {
        for (j, (&sv, &av)) in s_row.iter().zip(a_row).enumerate() {
            assert!((av - sv).abs() < 1e-5, "BOX col {j}: {av} vs {sv}");
        }
    }
}

#[test]
fn rgb_matches_independent_reference_and_odd_padding_on_both_layouts() {
    let img = pattern();
    let mut rgb = [candidate()];
    refine_image(&img, &Letterbox::identity(96, 63), &mut rgb);
    // NumPy, f64 arithmetic with independently dequantized matrices.
    let expected = [13.894873, 5.202474, 80.40036, 49.542694];
    for (a, b) in rgb[0].bbox.to_array().into_iter().zip(expected) {
        assert!((a - b).abs() < 5e-5, "{a} != {b}");
    }
    assert_eq!(rgb[0].score, candidate().score);
    assert_eq!(rgb[0].class, candidate().class);
    for (w, h) in [(96, 96), (160, 160), (96, 64), (64, 96)] {
        let lb = Letterbox::compute(img.width, img.height, w, h, &Default::default());
        let mut net = [
            map_det(&lb, candidate().score, candidate().class, candidate().bbox.to_array()),
            map_det(&lb, candidate().score, candidate().class, [0., 0., 96., 63.]),
        ];
        let mut host = net;
        refine_image(&img, &lb, &mut host);
        let (meta, bytes) = planar_u8(&img, &lb, 255);
        refine_planar(&bytes, w as usize, &meta, &mut net, None, None);
        assert_eq!(host, net);
    }
}

#[test]
fn bounded_cost_and_movement_even_on_tiny_boxes_and_at_image_edges() {
    let mut boxes = [candidate(); LIMIT + 1];
    boxes[1].score = 0.019;
    boxes[2].bbox.x2 = 14.;
    boxes[3].bbox = Xyxy::new(95., 0., 100., 5.);
    boxes[4].bbox = Xyxy::new(94., 61., 96., 63.);
    boxes[5].bbox = Xyxy::new(0., 0., 2., 2.);
    let old = boxes;
    refine_image(&pattern(), &Letterbox::identity(96, 63), &mut boxes);
    assert_eq!(boxes[LIMIT], old[LIMIT]);
    assert_eq!(&boxes[1..4], &old[1..4]);
    for i in [4, 5] {
        let b = boxes[i].bbox;
        assert!(b.x1 >= 0. && b.x2 <= 96. && b.y1 >= 0. && b.y2 <= 63.);
        assert!(b.area() > 0.);
        for (a, b) in b.to_array().into_iter().zip(old[i].bbox.to_array()) {
            assert!((a - b).abs() <= 0.30001);
        }
    }
    for invalid in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let img = pattern();
        let c = Canvas::rgb(&img, [0.; 2]);
        let p = EdgeParams::from_option(None);
        assert!(c.adjust(&Detection { score: invalid, ..candidate() }, 0, None, p).is_none());
        assert!(
            c.adjust(&Detection { bbox: Xyxy::new(invalid, 1., 2., 3.), ..candidate() }, 0, None, p)
                .is_none()
        );
    }
}

#[test]
fn planar_f32_rgb0_sparse_rows_and_parallel_b1_match_reference_bit_for_bit() {
    for b in 0u8..=255u8 {
        let mul = b as f32 * (1.0 / 255.0);
        let div = b as f32 / 255.0;
        assert_eq!(f32_norm_to_u8_f32(mul).to_bits(), f32::from(b).to_bits());
        assert_eq!(f32_norm_to_u8_f32(div).to_bits(), f32::from(b).to_bits());
    }

    let img = pattern();
    // Test multiple aspect ratios including downscale, upscale, and odd padding,
    // with a small box (triggers sparse dirty-row resize < 70%) and >= 8 boxes (triggers parallel B == 1).
    for (w, h) in [(160u32, 160u32), (128, 128), (96, 64), (64, 96)] {
        let lb = Letterbox::compute(img.width, img.height, w, h, &Default::default());
        let [rw, rh] = lb.resized;
        let full = Letterbox { out: lb.resized, pad: [0.; 2], ..lb }.apply(&img, 114);
        let ref_canvas = Canvas::rgb(&full, lb.pad);

        let (planar_f32, rgb0) = (make_planar_f32(&img, &lb), make_rgb0(&img, &lb));
        let f32_canvas = Canvas::planar_f32(&planar_f32, h as usize, w as usize, &lb);
        let rgb0_canvas = Canvas::rgb0(&rgb0, w as usize, &lb);

        for y in
            [-2., lb.pad[1], lb.pad[1] + 0.5, lb.pad[1] + 7.25, lb.pad[1] + rh as f32 - 0.5, h as f32 + 4.]
        {
            let (ty_ref, ty_f32, ty_u32) =
                (ref_canvas.tap(y, 1), f32_canvas.tap(y, 1), rgb0_canvas.tap(y, 1));
            for x in [
                -3.,
                lb.pad[0],
                lb.pad[0] + 0.5,
                lb.pad[0] + 11.75,
                lb.pad[0] + rw as f32 - 0.5,
                w as f32 + 4.,
            ] {
                let want = ref_canvas.sample(ref_canvas.tap(x, 0), ty_ref);
                assert_eq!(f32_canvas.sample(f32_canvas.tap(x, 0), ty_f32), want);
                assert_eq!(rgb0_canvas.sample(rgb0_canvas.tap(x, 0), ty_u32), want);
            }
        }

        let small = map_det(&lb, 0.8, 1, [10., 8., 28., 20.]);
        let (selected, _) = collect_required_rows(&lb, &[small], None);
        assert!(
            !selected.is_empty() && selected.len() * 10 < rh as usize * 7,
            "w={w} h={h} sel={}",
            selected.len()
        );

        let p = EdgeParams::from_option(None);
        let (mut want_small, mut got_sparse) = ([small], [small]);
        refine(&ref_canvas, &mut want_small, false, None, p);
        refine_image_inner(&img, &lb, &mut got_sparse, false, None, p);
        assert_eq!(got_sparse, want_small);
        let check_batch = |dets: &[Detection], want: &[Detection]| {
            let (mut f32_out, mut u32_out) = ([dets.to_vec()], [dets.to_vec()]);
            refine_batch_planar_f32(&planar_f32, h as usize, w as usize, &[lb], &mut f32_out, None, None);
            refine_batch_rgb0(&rgb0, h as usize, w as usize, &[lb], &mut u32_out, None, None);
            assert_eq!(f32_out[0].as_slice(), want);
            assert_eq!(u32_out[0].as_slice(), want);
        };
        check_batch(&[small], &want_small);

        let many: Vec<Detection> = (0..16)
            .map(|i| {
                let (x, y) = ((i % 4) as f32 * 18. + 4., (i / 4) as f32 * 12. + 3.);
                map_det(&lb, 0.9 - i as f32 * 0.03, (i % 5) as u32, [x, y, x + 22., y + 15.])
            })
            .collect();
        let (mut want_many, mut par_many, mut batch_many) = (many.clone(), many.clone(), [many.clone()]);
        refine(&ref_canvas, &mut want_many, false, None, p);
        refine(&ref_canvas, &mut par_many, true, None, p);
        refine_batch(&[&img], &[lb], &mut batch_many, None, None);
        assert_eq!((par_many, batch_many[0].clone()), (want_many.clone(), want_many.clone()));
        check_batch(&many, &want_many);
    }
}

#[test]
fn multi_image_planar_f32_and_rgb0_batches_match_reference_with_distinct_paddings_and_bottom_clip() {
    let img0 = pattern(); // 96x63 landscape (top/bottom padding)
    let img1 = pattern_img(63, 96, |x, y, k| {
        x * 7 + y * 11 + k * 53 + usize::from(x >= 20) * 80 + usize::from(y >= 40) * 60
    });
    let img2 = pattern_img(111, 77, |x, y, k| x * 5 + y * 13 + k * 29 + usize::from(y >= 60) * 110);

    let imgs = [&img0, &img1, &img2];
    let (w, h) = (96usize, 96usize);
    let lbs: Vec<Letterbox> = imgs
        .iter()
        .map(|im| Letterbox::compute(im.width, im.height, w as u32, h as u32, &Default::default()))
        .collect();

    // Include a box extending past the last active row to exercise bottom-row clamping across the batch.
    let init_dets: Vec<Vec<Detection>> = lbs
        .iter()
        .enumerate()
        .map(|(idx, lb)| {
            let [px, py] = lb.pad;
            let [rw, rh] = lb.resized.map(|v| v as f32);
            vec![
                Detection {
                    score: 0.88 - idx as f32 * 0.07,
                    class: idx as u32,
                    bbox: Xyxy::new(px + 6.25, py + 4.5, px + rw - 8.5, py + rh - 5.25),
                },
                // Clips strictly against the last active row (`py + rh`) and slightly beyond it.
                Detection {
                    score: 0.61,
                    class: (idx + 3) as u32,
                    bbox: Xyxy::new(px + 10.0, py + rh - 14.25, px + rw - 6.0, py + rh + 4.5),
                },
            ]
        })
        .collect();

    let mut want = init_dets.clone();
    refine_batch(&imgs, &lbs, &mut want, None, None);
    let plane = w * h;
    let (mut batch_f32, mut batch_rgb0) =
        (vec![0f32; imgs.len() * 3 * plane], vec![0u32; imgs.len() * plane]);
    for (i, (im, lb)) in imgs.iter().zip(&lbs).enumerate() {
        lb.apply_planar_f32(im, 114, 1.0 / 255.0, &mut batch_f32[i * 3 * plane..(i + 1) * 3 * plane]);
        lb.apply_rgb0_u8(im, 114, &mut batch_rgb0[i * plane..(i + 1) * plane]);
    }
    let (mut got_f32, mut got_rgb0) = (init_dets.clone(), init_dets);
    refine_batch_planar_f32(&batch_f32, h, w, &lbs, &mut got_f32, None, None);
    refine_batch_rgb0(&batch_rgb0, h, w, &lbs, &mut got_rgb0, None, None);
    assert!(
        got_f32 == want
            && got_rgb0 == want
            && got_f32[0][0].bbox != got_f32[1][0].bbox
            && got_f32[1][0].bbox != got_f32[2][0].bbox
    );
}

fn planar_u8(img: &Image, lb: &Letterbox, pad: u8) -> (ImageMeta, Vec<u8>) {
    let canvas = lb.apply(img, pad);
    let bytes = (0..3).flat_map(|k| canvas.data.iter().skip(k).step_by(3).copied()).collect();
    (ImageMeta { index: 0, orig_size: lb.orig, ratio: lb.ratio, pad: lb.pad }, bytes)
}

// Compare every pixel layout against the RGB result for the same gate and edge table.
#[track_caller]
fn check_layouts(
    img: &Image,
    lb: Letterbox,
    init: [Detection; 2],
    expected: [Detection; 2],
    opts: EdgeRefineOptions<'_>,
) {
    let [w, h] = lb.out.map(|n| n as usize);
    let planar = make_planar_f32(img, &lb);
    let mut out = init;
    if opts.table.is_some() {
        refine_planar_f32_boxes_with_options(&planar, h, w, &lb, &mut out, opts).unwrap();
    } else {
        refine_planar_f32_boxes_with_max_area(&planar, h, w, &lb, &mut out, opts.max_area_frac).unwrap();
    }
    assert_eq!(out, expected, "planar f32 {w}x{h}");
    let rgb0 = make_rgb0(img, &lb);
    let mut batch = [init.to_vec()];
    refine_batch_rgb0(&rgb0, h, w, &[lb], &mut batch, opts.max_area_frac, opts.table);
    assert_eq!(batch[0], expected, "RGB0 {w}x{h}");
    let (meta, bytes) = planar_u8(img, &lb, 114);
    let mut out = init;
    refine_planar(&bytes, w, &meta, &mut out, opts.max_area_frac, opts.table);
    assert_eq!(out, expected, "planar u8 {w}x{h}");
}

fn custom_table() -> LoadedEdgeTable {
    let mut custom = LoadedEdgeTable::builtin();
    for w in &mut custom.out {
        *w = -(*w) * 1.5;
    }
    custom.offset += 1.25;
    custom
}
#[test]
fn edge_max_area_frac_preserves_large_boxes_refines_small_and_rejects_invalid() {
    let img = pattern(); // 96 x 63 = 6048 px²
    let large_orig = Detection { score: 0.85, class: 0, bbox: Xyxy::new(13., 5.125, 81., 50.5) }; // ~51% of image
    let small_orig = Detection { score: 0.80, class: 1, bbox: Xyxy::new(10., 8., 28., 22.) }; // ~4.2% of image

    for (w, h) in [(96u32, 63u32), (160, 160), (96, 64)] {
        let lb = Letterbox::compute(img.width, img.height, w, h, &Default::default());
        let init = [
            map_det(&lb, large_orig.score, large_orig.class, large_orig.bbox.to_array()),
            map_det(&lb, small_orig.score, small_orig.class, small_orig.bbox.to_array()),
        ];

        let mut full = init;
        refine_image_boxes(&img, &lb, &mut full);
        assert_ne!(full[0].bbox, init[0].bbox, "large box should refine without gate");
        assert_ne!(full[1].bbox, init[1].bbox, "small box should refine without gate");

        let mut gated = init;
        refine_image_boxes_with_max_area(&img, &lb, &mut gated, Some(0.20)).unwrap();
        assert_eq!(gated[0].bbox.to_array().map(f32::to_bits), init[0].bbox.to_array().map(f32::to_bits));
        assert_eq!(gated[1].bbox.to_array().map(f32::to_bits), full[1].bbox.to_array().map(f32::to_bits));

        check_layouts(&img, lb, init, gated, EdgeRefineOptions { max_area_frac: Some(0.20), table: None });
        // `Some(1.0)` refines every box bit-identically to `None`.
        let mut at_one = init;
        refine_image_boxes_with_max_area(&img, &lb, &mut at_one, Some(1.0)).unwrap();
        assert_eq!(at_one, full);
    }

    // Invalid fractions are rejected across edges, PredictConfig, and preset resolution.
    let lb = Letterbox::identity(img.width, img.height);
    let mut dets = [large_orig];
    for bad in [0.0f32, -0.05, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(validate_edge_max_area_frac(Some(bad)).is_err(), "bad={bad}");
        assert!(refine_image_boxes_with_max_area(&img, &lb, &mut dets, Some(bad)).is_err());
        let pcfg = crate::PredictConfig { edge_max_area_frac: Some(bad), ..Default::default() };
        assert!(pcfg.validate().is_err());
    }
}

#[test]
fn loaded_edge_table_builtin_roundtrip_fingerprint_and_bit_exact_parity() {
    let builtin = LoadedEdgeTable::builtin();
    builtin.validate().unwrap();
    let json = builtin.to_json_string().unwrap();
    let parsed = LoadedEdgeTable::from_json_str(&json).unwrap();
    assert_eq!(parsed, builtin);

    let dir = folo_test_support::TestDir::new("edge-table-roundtrip");
    let path = dir.join("edges.json");
    std::fs::write(&path, &json).unwrap();
    assert_eq!(LoadedEdgeTable::from_json_file(&path).unwrap(), builtin);

    let fp = builtin.fingerprint();
    assert_eq!(fp, "box-edges-v1:597e7e8fea2a233b394cfbad1c88cbe6");
    let (mut neg_zero, mut changed) = (builtin.clone(), builtin);
    (neg_zero.center[3], changed.offset) = (-0.0, changed.offset + 0.25);
    assert!(neg_zero.fingerprint() == fp && changed.fingerprint() != fp);

    let (p_def, p_tbl) = (EdgeParams::from_option(None), EdgeParams::from_option(Some(&parsed)));
    let x: [[f32; COLS]; 4] =
        std::array::from_fn(|s| std::array::from_fn(|i| ((i * 19 + s * 37) % 73) as f32 / 10. - 3.5));
    let linked: [[f32; 144]; 4] =
        std::array::from_fn(|s| std::array::from_fn(|i| ((i * 23 + s * 17) % 89) as f32 / 11. - 4.));
    for f in [project_scalar::<COLS, EDGE_SIDE_HIDDEN>, project::<COLS, EDGE_SIDE_HIDDEN>] {
        assert_eq!(
            f(&x, p_def.side, p_def.side_scale, p_def.side_bias),
            f(&x, p_tbl.side, p_tbl.side_scale, p_tbl.side_bias)
        );
    }
    for f in [project_scalar::<EDGE_BOX_INPUT, EDGE_BOX_HIDDEN>, project::<EDGE_BOX_INPUT, EDGE_BOX_HIDDEN>] {
        assert_eq!(
            f(&linked, p_def.box_w, p_def.box_scale, p_def.box_bias),
            f(&linked, p_tbl.box_w, p_tbl.box_scale, p_tbl.box_bias)
        );
    }

    let img = pattern();
    let lb = Letterbox::compute(img.width, img.height, 128, 128, &Default::default());
    let init = [map_det(&lb, 0.85, 0, [13., 5.125, 81., 50.5]), map_det(&lb, 0.72, 3, [10., 8., 28., 22.])];
    let (mut ref_rgb, mut tbl_rgb) = (init, init);
    let opts = EdgeRefineOptions { max_area_frac: None, table: Some(&parsed) };
    refine_image_boxes(&img, &lb, &mut ref_rgb);
    refine_image_boxes_with_options(&img, &lb, &mut tbl_rgb, opts).unwrap();
    for (a, b) in ref_rgb.iter().zip(&tbl_rgb) {
        assert_eq!(
            (a.bbox.to_array().map(f32::to_bits), a.score, a.class),
            (b.bbox.to_array().map(f32::to_bits), b.score, b.class)
        );
    }
    check_layouts(&img, lb, init, ref_rgb, opts);
}

#[test]
fn custom_edge_table_changes_boxes_cleanly_across_all_layouts() {
    let img = pattern();
    let lb = Letterbox::compute(img.width, img.height, 128, 128, &Default::default());
    let init = [map_det(&lb, 0.88, 2, [13., 5.125, 81., 50.5]), map_det(&lb, 0.64, 7, [14., 10., 36., 28.])];
    let custom = custom_table();
    let (mut default_out, mut custom_rgb) = (init, init);
    let opts = EdgeRefineOptions { max_area_frac: None, table: Some(&custom) };
    refine_image_boxes(&img, &lb, &mut default_out);
    refine_image_boxes_with_options(&img, &lb, &mut custom_rgb, opts).unwrap();
    for ((orig, def), got) in init.iter().zip(&default_out).zip(&custom_rgb) {
        assert!(
            (got.class, got.score) == (orig.class, orig.score)
                && got.bbox != def.bbox
                && got.bbox.area() > 0.
                && got.bbox.to_array().iter().all(|v| v.is_finite())
        );
    }
    check_layouts(&img, lb, init, custom_rgb, opts);

    let mut extreme = LoadedEdgeTable::builtin();
    extreme.box_bias = [1e38; EDGE_BOX_HIDDEN];
    extreme.out = std::array::from_fn(|i| if i % 2 == 0 { 1e38 } else { -1e38 });
    let mut extreme_out = init;
    refine_image_boxes_with_options(
        &img,
        &lb,
        &mut extreme_out,
        EdgeRefineOptions { max_area_frac: None, table: Some(&extreme) },
    )
    .unwrap();
    assert!(
        extreme_out.iter().all(|d| d.bbox.to_array().iter().all(|v| v.is_finite()) && d.bbox.area() > 0.)
    );
}

#[test]
fn loaded_edge_table_rejects_invalid_json_and_values() {
    let base_json = LoadedEdgeTable::builtin().to_json_string().unwrap();
    let base: serde_json::Value = serde_json::from_str(&base_json).unwrap();
    use serde_json::json;
    let reject = |label: &str, bad: &str| {
        assert!(
            matches!(LoadedEdgeTable::from_json_str(bad), Err(crate::Error::Config(_))),
            "expected Error::Config for {label}"
        );
    };
    for path in [
        "/center",
        "/side",
        "/side/0",
        "/side_scale",
        "/side_bias",
        "/box",
        "/box/0",
        "/box_scale",
        "/box_bias",
        "/out",
    ] {
        let mut short = base.clone();
        short.pointer_mut(path).unwrap().as_array_mut().unwrap().pop();
        reject(path, &short.to_string());
    }
    let mut long = base.clone();
    long["gain"].as_array_mut().unwrap().push(json!(1.0));
    reject("extra gain", &long.to_string());
    for (path, values) in [
        ("/version", json!([0, 2, 1.0, true])),
        ("/gain/0", json!([0.0])),
        ("/side_scale/0", json!([0.0, -0.01])),
        ("/box_scale/0", json!([0.0, -0.01])),
        ("/side/0/0", json!([-128, 128, 1.0, true])),
        ("/box/0/0", json!([-128, 128, 1.5, false])),
        ("/offset", json!([1e300])),
        ("/center/0", json!([1e300])),
    ] {
        for value in values.as_array().unwrap() {
            let mut bad = base.clone();
            *bad.pointer_mut(path).unwrap() = value.clone();
            reject(&format!("{path}={value}"), &bad.to_string());
        }
    }
    let mut extra = base;
    extra["extra_field"] = json!(1);
    reject("extra field", &extra.to_string());
    for value in ["NaN", "Infinity"] {
        reject(value, &base_json.replace("\"offset\":", &format!("\"offset\":{value},//")));
    }

    // Programmatic validation catches invalid in-memory edits as well.
    for mutate in [
        (|t: &mut LoadedEdgeTable| t.side[0][0] = -128) as fn(&mut LoadedEdgeTable),
        |t| t.box_scale[0] = 0.0,
        |t| t.gain[0] = 0.0,
        |t| t.offset = f32::NAN,
    ] {
        let mut bad = LoadedEdgeTable::builtin();
        mutate(&mut bad);
        assert!(matches!(bad.validate(), Err(crate::Error::Config(_))));
    }
}

#[test]
fn edge_table_config_validation_and_end_to_end_predictor_and_val() {
    use std::sync::Arc;

    use crate::model::{Detector, FoloModel, ModelConfig};
    use crate::predict::{PredictConfig, Predictor};
    use crate::preset::{PresetOverrides, resolve_inference};
    use crate::test_util::tiny_synth_dataset;
    use crate::val::{ValConfig, validate_detector, validate_rect_detector, validate_refined_edges_detector};

    let custom_arc = Arc::new(custom_table());
    let builtin_arc = Arc::new(LoadedEdgeTable::builtin());

    let base_model = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap().fused_eval_clone().unwrap();
    {
        // Raise class head bias above the Box-Edges 0.02 score floor so untrained boxes are eligible.
        let _g = folo_core::no_grad();
        for lv in &base_model.head.levels {
            if let Some(bias) = &lv.cls_branch.out.bias {
                bias.copy_from(&folo_core::Tensor::from_slice(&[0.5f32, 0.25], [2]).unwrap()).unwrap();
            }
        }
    }
    let make_det = || Detector::from(base_model.fused_eval_clone().unwrap());
    let det = make_det();
    let profile = det.checkpoint_profile();

    // 1. Preset resolution: edge_table without refine_edges fails; with refine_edges succeeds & tracks override.
    let resolve_ov =
        |preset, ov| resolve_inference(&profile, Some(preset), folo_api::InferenceTask::Predict, &ov);
    assert!(matches!(
        resolve_ov(
            folo_api::InferencePreset::Balanced,
            PresetOverrides { edge_table: Some(Arc::clone(&custom_arc)), ..Default::default() }
        ),
        Err(crate::Error::Config(_))
    ));
    let resolve = |table| {
        resolve_ov(
            folo_api::InferencePreset::Fast,
            PresetOverrides {
                imgsz: Some(64),
                conf: Some(0.0),
                refine_edges: Some(true),
                edge_table: Some(table),
                ..Default::default()
            },
        )
        .unwrap()
    };
    let res_custom = resolve(custom_arc.clone());
    assert!(res_custom.overrides.iter().any(|o| o == "edge_table"));
    assert_eq!(
        [
            res_custom.edge_table.as_deref(),
            res_custom.predict_config().edge_table.as_deref(),
            res_custom.val_config(1).edge_table.as_deref()
        ],
        [Some(custom_arc.as_ref()); 3]
    );

    // Value-equality check across distinct Arc allocations.
    let (res_same, res_builtin) = (resolve(Arc::new((*custom_arc).clone())), resolve(builtin_arc.clone()));
    assert!(res_custom == res_same && res_custom.same_execution_as(&res_same));
    assert!(res_custom != res_builtin && !res_custom.same_execution_as(&res_builtin));

    // 2. PredictConfig & Predictor: edge_table without refine_edges fails; with refine_edges applies custom table.
    let mut bad_tbl = LoadedEdgeTable::builtin();
    bad_tbl.gain[0] = 0.0;
    assert!(matches!(
        PredictConfig::default().with_edge_table(Arc::new(bad_tbl)).validate(),
        Err(crate::Error::Config(_))
    ));

    #[track_caller]
    fn check_cfg_err<T>(r: crate::Result<T>) {
        assert!(matches!(r, Err(crate::Error::Config(_))));
    }
    let img = pattern();
    let pcfg = PredictConfig { imgsz: 64, conf: 0.0, max_det: 16, ..Default::default() };
    let predictor = |cfg| Predictor::from_detector(make_det(), cfg).unwrap();
    let mut pred_custom = predictor(pcfg.clone().with_edge_table(custom_arc.clone()));
    check_cfg_err(pred_custom.predict(&img));
    check_cfg_err(pred_custom.predict_with_edges(&img, false));
    check_cfg_err(pred_custom.predict_paired(&img, 64));

    let out_custom_explicit = pred_custom.predict_refined_edges(&img).unwrap();
    pred_custom.set_refine_edges(true).unwrap();
    let out_custom = pred_custom.predict(&img).unwrap();
    assert_eq!(out_custom.detections, out_custom_explicit.detections);

    let out_default = predictor(pcfg.clone()).predict_refined_edges(&img).unwrap();
    let out_builtin =
        predictor(pcfg.with_edge_table(builtin_arc.clone())).predict_refined_edges(&img).unwrap();
    assert!(!out_default.detections.is_empty() && out_builtin.detections == out_default.detections);
    assert_eq!(out_custom.detections.len(), out_default.detections.len());
    let assert_shifted = |custom: &[Detection], default: &[Detection]| {
        assert!(
            custom
                .iter()
                .zip(default)
                .any(|(a, b)| a.bbox != b.bbox && a.score == b.score && a.class == b.class),
            "custom edge table must change boxes while preserving scores/classes"
        );
    };
    assert_shifted(&out_custom.detections, &out_default.detections);

    let ds = tiny_synth_dataset(2, &["circle", "square"], 64, 13);
    let mut vcfg = ValConfig { samples: 0, keep_detections: true, workers: 0, ..ValConfig::new(64, 2) };
    (vcfg.nms.conf, vcfg.nms.max_det) = (0.0, 16);
    let vcfg_custom = vcfg.clone().with_edge_table(Arc::clone(&custom_arc));
    let vcfg_builtin = vcfg.clone().with_edge_table(Arc::clone(&builtin_arc));
    check_cfg_err(validate_detector(&det, ds.clone(), &vcfg_custom));
    check_cfg_err(validate_rect_detector(&det, ds.clone(), &vcfg_custom, false));

    let v_default = validate_refined_edges_detector(&det, ds.clone(), &vcfg).unwrap();
    let v_builtin = validate_refined_edges_detector(&det, ds.clone(), &vcfg_builtin).unwrap();
    let v_custom = validate_refined_edges_detector(&det, ds.clone(), &vcfg_custom).unwrap();
    assert_eq!(v_builtin.detections, v_default.detections);
    assert_shifted(&v_custom.detections[0].1, &v_default.detections[0].1);
    assert!(validate_rect_detector(&det, ds, &vcfg_custom, true).is_ok());
}
