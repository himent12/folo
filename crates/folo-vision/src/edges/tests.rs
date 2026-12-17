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
    refine_batch(&imgs.each_ref(), &lbs, &mut rows);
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
    refine_batch(&[&img], &[lb], &mut host);
    let meta = ImageMeta { index: 0, orig_size: lb.orig, ratio: lb.ratio, pad: lb.pad };
    let pixels = [20, 120, 52].into_iter().flat_map(|v| std::iter::repeat_n(v, 96 * 96)).collect::<Vec<_>>();
    let mut net = [d];
    refine_planar(&pixels, 96, &meta, &mut net);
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
    let actual = project(&x, &SIDE, &SIDE_SCALE, &SIDE_BIAS);
    for (input, output) in x.iter().zip(actual) {
        for (j, v) in output.into_iter().enumerate() {
            let mut sum = 0.;
            for (a, weights) in input.iter().zip(&SIDE) {
                sum += *a * f32::from(weights[j]);
            }
            let z = sum * SIDE_SCALE[j] + SIDE_BIAS[j];
            assert_eq!(v.to_bits(), (z / (1. + (-z).exp())).to_bits());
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
        refine_planar(&bytes, w as usize, &meta, &mut net);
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
        assert!(c.adjust(&Detection { score: invalid, ..candidate() }, 0).is_none());
        assert!(c.adjust(&Detection { bbox: Xyxy::new(invalid, 1., 2., 3.), ..candidate() }, 0).is_none());
    }
}
