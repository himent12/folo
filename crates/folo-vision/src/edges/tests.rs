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
fn batch_rows_read_their_own_pixels_and_share_elapsed_time() {
    let imgs = [pattern(), Image::new(89, 79, [20, 120, 52])];
    let mut predictions = imgs.each_ref().map(|img| Prediction {
        width: img.width,
        height: img.height,
        detections: vec![candidate()],
        timing: Timing::new(1., 2., 3.),
    });
    refine_batch(&imgs, 96, &mut predictions);
    assert_ne!(predictions[0].detections, predictions[1].detections);
    assert_eq!(predictions[0].timing, predictions[1].timing);
    for (img, result) in imgs.iter().zip(predictions) {
        let mut one = [candidate()];
        refine_image(img, 96, &mut one);
        assert_eq!(result.detections, one);
        assert_eq!(result.timing.total_ms, 3. + result.timing.postprocess_ms);
    }
}

#[test]
fn rgb_matches_independent_reference_and_odd_padding_on_both_layouts() {
    let img = pattern();
    let mut rgb = [candidate()];
    refine_image(&img, 96, &mut rgb);
    // NumPy, f64 arithmetic with independently dequantized matrices.
    let expected = [13.894873, 5.202474, 80.40036, 49.542694];
    for (a, b) in rgb[0].bbox.to_array().into_iter().zip(expected) {
        assert!((a - b).abs() < 5e-5, "{a} != {b}");
    }
    assert_eq!(rgb[0].score, candidate().score);
    assert_eq!(rgb[0].class, candidate().class);
    for size in [96, 160] {
        let lb = Letterbox::compute(img.width, img.height, size, size, &Default::default());
        let mut host = [candidate(), Detection { bbox: Xyxy::new(0., 0., 96., 63.), ..candidate() }];
        let mut net = host;
        for d in &mut net {
            d.bbox = Xyxy::from_array(lb.map_xyxy(d.bbox.to_array()));
        }
        refine_image(&img, size, &mut host);
        let meta = ImageMeta { index: 0, orig_size: lb.orig, ratio: lb.ratio, pad: lb.pad };
        let canvas = lb.apply(&img, 255);
        let bytes = (0..3).flat_map(|k| canvas.data.iter().skip(k).step_by(3).copied()).collect::<Vec<_>>();
        refine_planar(&bytes, size as usize, &meta, &mut net);
        for (rgb, chw) in host.iter().zip(net) {
            for (x, y) in rgb.bbox.to_array().into_iter().zip(lb.unmap_xyxy(chw.bbox.to_array())) {
                assert!((x - y).abs() < 1e-4, "{x} != {y}");
            }
        }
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
    refine_image(&pattern(), 96, &mut boxes);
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
        let c = Canvas::rgb(&img);
        assert!(c.adjust(&Detection { score: invalid, ..candidate() }, 0).is_none());
        assert!(c.adjust(&Detection { bbox: Xyxy::new(invalid, 1., 2., 3.), ..candidate() }, 0).is_none());
    }
}
