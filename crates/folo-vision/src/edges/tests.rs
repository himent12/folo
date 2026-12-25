use super::*;

fn pattern() -> Image {
    let mut img = Image::new(96, 63, [0; 3]);
    for (n, byte) in img.data.iter_mut().enumerate() {
        let (x, y, k) = ((n / 3) % 96, n / 288, n % 3);
        *byte = (x * 3 + y * 5 + k * 37 + usize::from(x >= 15) * 90 + usize::from(y >= 49) * 72) as u8;
    }
    img
}

fn candidate() -> Detection {
    Detection { score: 0.75, class: 9, bbox: Xyxy::new(13., 5.125, 81., 50.5) }
}

#[test]
fn batch_rows_read_their_own_pixels_and_padding() {
    let imgs = [pattern(), Image::new(89, 79, [20, 120, 52])];
    let lbs =
        imgs.each_ref().map(|img| Letterbox::compute(img.width, img.height, 96, 96, &Default::default()));
    let mut rows = [vec![candidate()], vec![candidate()]];
    refine_batch(&imgs.each_ref(), &lbs, &mut rows, None);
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
    let rounded = lb.map_xyxy(lb.unmap_xyxy(d.bbox.to_array()));
    assert!(good(d.bbox) && !good(Xyxy::from_array(rounded)));
    let mut host = [vec![d]];
    refine_batch(&[&img], &[lb], &mut host, None);
    let meta = ImageMeta { index: 0, orig_size: lb.orig, ratio: lb.ratio, pad: lb.pad };
    let pixels = [20, 120, 52].into_iter().flat_map(|v| std::iter::repeat_n(v, 96 * 96)).collect::<Vec<_>>();
    let mut net = [d];
    refine_planar(&pixels, 96, &meta, &mut net, None);
    assert_ne!(net[0], d);
    assert_eq!(host[0], net);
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
        let mut net = [candidate(), Detection { bbox: Xyxy::new(0., 0., 96., 63.), ..candidate() }];
        for d in &mut net {
            d.bbox = Xyxy::from_array(lb.map_xyxy(d.bbox.to_array()));
        }
        let mut host = net;
        refine_image(&img, &lb, &mut host);
        let meta = ImageMeta { index: 0, orig_size: lb.orig, ratio: lb.ratio, pad: lb.pad };
        let canvas = lb.apply(&img, 255);
        let bytes = (0..3).flat_map(|k| canvas.data.iter().skip(k).step_by(3).copied()).collect::<Vec<_>>();
        refine_planar(&bytes, w as usize, &meta, &mut net, None);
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
        assert!(c.adjust(&Detection { score: invalid, ..candidate() }, 0, None).is_none());
        assert!(
            c.adjust(&Detection { bbox: Xyxy::new(invalid, 1., 2., 3.), ..candidate() }, 0, None).is_none()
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

        let mut planar_f32 = vec![0f32; 3 * w as usize * h as usize];
        lb.apply_planar_f32(&img, 114, 1.0 / 255.0, &mut planar_f32);
        let f32_canvas = Canvas::planar_f32(&planar_f32, h as usize, w as usize, &lb);

        let mut rgb0 = vec![0u32; w as usize * h as usize];
        lb.apply_rgb0_u8(&img, 114, &mut rgb0);
        let rgb0_canvas = Canvas::rgb0(&rgb0, w as usize, &lb);

        // Verify bit-exact pixel sampling across the entire canvas including boundaries.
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
                let (tx_ref, tx_f32, tx_u32) =
                    (ref_canvas.tap(x, 0), f32_canvas.tap(x, 0), rgb0_canvas.tap(x, 0));
                let want = ref_canvas.sample(tx_ref, ty_ref);
                assert_eq!(f32_canvas.sample(tx_f32, ty_f32), want);
                assert_eq!(rgb0_canvas.sample(tx_u32, ty_u32), want);
            }
        }

        // Single small box triggers dirty-row sparse resize (< 70% of rows).
        let small =
            Detection { score: 0.8, class: 1, bbox: Xyxy::from_array(lb.map_xyxy([10., 8., 28., 20.])) };
        let (selected, _) = collect_required_rows(&lb, &[small], None);
        assert!(
            !selected.is_empty() && selected.len() * 10 < rh as usize * 7,
            "w={w} h={h} sel={}",
            selected.len()
        );

        let mut want_small = [small];
        refine(&ref_canvas, &mut want_small, false, None);
        let mut got_sparse = [small];
        refine_image_inner(&img, &lb, &mut got_sparse, false, None);
        let mut got_f32 = [vec![small]];
        refine_batch_planar_f32(&planar_f32, h as usize, w as usize, &[lb], &mut got_f32, None);
        let mut got_u32 = [vec![small]];
        refine_batch_rgb0(&rgb0, h as usize, w as usize, &[lb], &mut got_u32, None);
        assert_eq!(got_sparse, want_small);
        assert_eq!(got_f32[0].as_slice(), want_small.as_slice());
        assert_eq!(got_u32[0].as_slice(), want_small.as_slice());

        // 16 detections trigger parallel B == 1 path (>= 8 eligible).
        let many: Vec<Detection> = (0..16)
            .map(|i| {
                let x = (i % 4) as f32 * 18. + 4.;
                let y = (i / 4) as f32 * 12. + 3.;
                Detection {
                    score: 0.9 - i as f32 * 0.03,
                    class: (i % 5) as u32,
                    bbox: Xyxy::from_array(lb.map_xyxy([x, y, x + 22., y + 15.])),
                }
            })
            .collect();
        let mut want_many = many.clone();
        refine(&ref_canvas, &mut want_many, false, None);
        let mut par_many = many.clone();
        refine(&ref_canvas, &mut par_many, true, None);
        let mut f32_many = [many.clone()];
        refine_batch_planar_f32(&planar_f32, h as usize, w as usize, &[lb], &mut f32_many, None);
        let mut u32_many = [many.clone()];
        refine_batch_rgb0(&rgb0, h as usize, w as usize, &[lb], &mut u32_many, None);
        let mut batch_many = [many];
        refine_batch(&[&img], &[lb], &mut batch_many, None);
        assert_eq!(par_many, want_many);
        assert_eq!(f32_many[0], want_many);
        assert_eq!(u32_many[0], want_many);
        assert_eq!(batch_many[0], want_many);
    }
}

#[test]
fn multi_image_planar_f32_and_rgb0_batches_match_reference_with_distinct_paddings_and_bottom_clip() {
    let img0 = pattern(); // 96x63 landscape (top/bottom padding)
    let mut img1 = Image::new(63, 96, [0; 3]); // 63x96 portrait (left/right padding)
    for (n, byte) in img1.data.iter_mut().enumerate() {
        let (x, y, k) = ((n / 3) % 63, n / (63 * 3), n % 3);
        *byte = (x * 7 + y * 11 + k * 53 + usize::from(x >= 20) * 80 + usize::from(y >= 40) * 60) as u8;
    }
    let mut img2 = Image::new(111, 77, [0; 3]); // odd aspect ratio (both downscale + odd padding)
    for (n, byte) in img2.data.iter_mut().enumerate() {
        let (x, y, k) = ((n / 3) % 111, n / (111 * 3), n % 3);
        *byte = (x * 5 + y * 13 + k * 29 + usize::from(y >= 60) * 110) as u8;
    }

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
    refine_batch(&imgs, &lbs, &mut want, None);

    let plane = w * h;
    let mut batch_f32 = vec![0f32; imgs.len() * 3 * plane];
    let mut batch_rgb0 = vec![0u32; imgs.len() * plane];
    for ((im, lb), i) in imgs.iter().zip(&lbs).zip(0..imgs.len()) {
        lb.apply_planar_f32(im, 114, 1.0 / 255.0, &mut batch_f32[i * 3 * plane..(i + 1) * 3 * plane]);
        lb.apply_rgb0_u8(im, 114, &mut batch_rgb0[i * plane..(i + 1) * plane]);
    }

    let mut got_f32 = init_dets.clone();
    refine_batch_planar_f32(&batch_f32, h, w, &lbs, &mut got_f32, None);
    let mut got_rgb0 = init_dets;
    refine_batch_rgb0(&batch_rgb0, h, w, &lbs, &mut got_rgb0, None);

    assert_eq!(got_f32, want);
    assert_eq!(got_rgb0, want);
    // Ensure distinct images produced distinct refinements (no cross-image buffer aliasing).
    assert_ne!(got_f32[0][0].bbox, got_f32[1][0].bbox);
    assert_ne!(got_f32[1][0].bbox, got_f32[2][0].bbox);
}

#[test]
fn edge_max_area_frac_preserves_large_boxes_refines_small_and_rejects_invalid() {
    let img = pattern(); // 96 x 63 = 6048 px²
    let large_orig = Detection { score: 0.85, class: 0, bbox: Xyxy::new(13., 5.125, 81., 50.5) }; // ~51% of image
    let small_orig = Detection { score: 0.80, class: 1, bbox: Xyxy::new(10., 8., 28., 22.) }; // ~4.2% of image

    for (w, h) in [(96u32, 63u32), (160, 160), (96, 64)] {
        let lb = Letterbox::compute(img.width, img.height, w, h, &Default::default());
        let large =
            Detection { bbox: Xyxy::from_array(lb.map_xyxy(large_orig.bbox.to_array())), ..large_orig };
        let small =
            Detection { bbox: Xyxy::from_array(lb.map_xyxy(small_orig.bbox.to_array())), ..small_orig };
        let init = [large, small];

        let mut full = init;
        refine_image_boxes(&img, &lb, &mut full);
        assert_ne!(full[0].bbox, init[0].bbox, "large box should refine without gate");
        assert_ne!(full[1].bbox, init[1].bbox, "small box should refine without gate");

        let mut gated = init;
        refine_image_boxes_with_max_area(&img, &lb, &mut gated, Some(0.20)).unwrap();
        assert_eq!(gated[0].bbox.to_array().map(f32::to_bits), init[0].bbox.to_array().map(f32::to_bits));
        assert_eq!(gated[1].bbox.to_array().map(f32::to_bits), full[1].bbox.to_array().map(f32::to_bits));

        // Planar f32, rgb0, and planar u8 paths must match bit-for-bit under the same gate.
        let mut planar_f32 = vec![0f32; 3 * w as usize * h as usize];
        lb.apply_planar_f32(&img, 114, 1.0 / 255.0, &mut planar_f32);
        let mut gated_f32 = init;
        refine_planar_f32_boxes_with_max_area(
            &planar_f32,
            h as usize,
            w as usize,
            &lb,
            &mut gated_f32,
            Some(0.20),
        )
        .unwrap();
        assert_eq!(gated_f32, gated);

        let mut rgb0 = vec![0u32; w as usize * h as usize];
        lb.apply_rgb0_u8(&img, 114, &mut rgb0);
        let mut gated_rgb0 = [init.to_vec()];
        refine_batch_rgb0(&rgb0, h as usize, w as usize, &[lb], &mut gated_rgb0, Some(0.20));
        assert_eq!(gated_rgb0[0].as_slice(), gated.as_slice());

        let meta = ImageMeta { index: 0, orig_size: lb.orig, ratio: lb.ratio, pad: lb.pad };
        let canvas = lb.apply(&img, 114);
        let planar_u8: Vec<u8> =
            (0..3).flat_map(|k| canvas.data.iter().skip(k).step_by(3).copied()).collect();
        let mut gated_u8 = init;
        refine_planar(&planar_u8, w as usize, &meta, &mut gated_u8, Some(0.20));
        assert_eq!(gated_u8, gated);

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
