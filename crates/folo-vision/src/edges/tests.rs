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
    for size in [96, 160] {
        let lb = Letterbox::compute(img.width, img.height, size, size, &Default::default());
        let mut net = [candidate(), Detection { bbox: Xyxy::new(0., 0., 96., 63.), ..candidate() }];
        for d in &mut net {
            d.bbox = Xyxy::from_array(lb.map_xyxy(d.bbox.to_array()));
        }
        let mut host = net;
        refine_image(&img, &lb, &mut host);
        let meta = ImageMeta { index: 0, orig_size: lb.orig, ratio: lb.ratio, pad: lb.pad };
        let canvas = lb.apply(&img, 255);
        let bytes = (0..3).flat_map(|k| canvas.data.iter().skip(k).step_by(3).copied()).collect::<Vec<_>>();
        refine_planar(&bytes, size as usize, &meta, &mut net);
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
