//! `folo_data::augment::randaugment`: every operation against Pillow's bytes, boxes, drawing, and settings.

use super::common::{assert_err_contains, fnv1a, sample, xy_img};
use folo_data::augment::BoxFilter;
use folo_data::augment::randaugment::RandAugmentOp::{self, *};
use folo_data::augment::randaugment::{
    MAX_MAGNITUDE, MAX_NUM_OPS, RandAugment, RandAugmentConfig, RandAugmentStep,
};
use folo_data::{BBox, Image, Rng, Sample};

const FILL: [u8; 3] = [10, 200, 30];

fn picture(w: u32, h: u32) -> Image {
    let at = |i: u32| {
        let (x, y, c) = (i / 3 % w, i / 3 / w, i % 3);
        (20 + (3 * x * x + 7 * y + 41 * c + x * y * (c + 1)) % 190) as u8
    };
    Image { width: w, height: h, data: (0..w * h * 3).map(at).collect() }
}

fn step(op: RandAugmentOp, magnitude: u32, negative: bool) -> RandAugmentStep {
    RandAugmentStep { op, magnitude, negative, center: [0.5, 0.5] }
}

fn applied(image: &Image, op: RandAugmentOp, magnitude: u32, negative: bool) -> Image {
    let mut out = image.clone();
    step(op, magnitude, negative).apply(&mut out, FILL);
    out
}

/// FNV-1a digests of Pillow 13.0.0 on `picture(48, 36)` with torchvision's `RandAugment` strengths.
#[test]
fn pillow_digests_strength_bounds_sizes_and_parallel_parity() {
    let image = picture(48, 36);
    assert_eq!(fnv1a(&image.data), 0xa140_916b_a09d_2a13);
    let cases: &[(RandAugmentOp, u32, bool, u64)] = &[
        (AutoContrast, 9, false, 0xb506a07e093edffe),
        (Equalize, 9, false, 0x305a814019231507),
        (Solarize, 9, false, 0x8ee55ecd17d44d17),
        (Solarize, 30, false, 0xa00c2497b61172b7),
        (Posterize, 4, false, 0x6936d926f8197127),
        (Posterize, 30, false, 0x68dfbdaab8c9f385),
        (Color, 9, false, 0xa4da48ba63219b63),
        (Color, 30, true, 0x6110ec6e5086ae8e),
        (Contrast, 9, false, 0xee29b9530c177a4d),
        (Contrast, 30, true, 0xff4f921aa1ac43b7),
        (Brightness, 9, false, 0xc38c08ee625bd568),
        (Brightness, 30, true, 0x18040306915544ed),
        (Sharpness, 9, false, 0xe73585db0dbef833),
        (Sharpness, 30, true, 0x330c15dc90241934),
        (TranslateX, 9, false, 0xbd4e7726d7e469eb),
        (TranslateX, 30, true, 0x75808322dd8a1af3),
        (TranslateY, 9, false, 0x50c2123c92c3c197),
        (TranslateY, 30, true, 0x625039bcada056c9),
    ];
    let wrong: Vec<_> = cases
        .iter()
        .filter(|&&(op, m, neg, want)| fnv1a(&applied(&image, op, m, neg).data) != want)
        .collect();
    assert!(wrong.is_empty(), "{wrong:x?}");

    // Strength zero/max/clamp & directionality.
    let img50 = picture(50, 40);
    for op in RandAugmentOp::ALL {
        for neg in [false, true] {
            assert!(applied(&img50, op, 0, neg) == img50 || matches!(op, AutoContrast | Equalize));
            let full = applied(&img50, op, MAX_MAGNITUDE, neg);
            let changed = full.data.iter().zip(&img50.data).filter(|(a, b)| a != b).count();
            assert!(
                (changed > img50.data.len() / 50) == (op != Identity)
                    && applied(&img50, op, u32::MAX, neg) == full
            );
        }
        let has_dir = !matches!(op, Identity | AutoContrast | Equalize | Solarize | Posterize | Cutout);
        assert_eq!(applied(&img50, op, 30, false) != applied(&img50, op, 30, true), has_dir);
    }

    // Degenerate/odd sizes + non-finite centers + parallel vs serial parity.
    for (w, h) in [(0, 0), (0, 5), (1, 1), (1, 9), (3, 2), (33, 7)] {
        let im = if w * h == 0 { Image { width: w, height: h, data: Vec::new() } } else { picture(w, h) };
        for op in RandAugmentOp::ALL {
            for center in [[0.0, 0.0], [f32::NAN, f32::INFINITY], [-1e30, 1e30]] {
                let mut out = im.clone();
                RandAugmentStep { op, magnitude: 17, negative: false, center }.apply(&mut out, FILL);
                assert_eq!((out.width, out.height, out.data.len()), (w, h, im.data.len()));
            }
        }
    }
    let big = picture(301, 211);
    for op in RandAugmentOp::ALL {
        assert_eq!(folo_data::par::serial(|| applied(&big, op, 21, true)), applied(&big, op, 21, true));
    }
}

#[test]
fn value_ops_geometric_invertibility_boxes_drawing_and_settings() {
    let image = picture(64, 48);
    let ch = |im: &Image, c: usize| im.data.iter().skip(c).step_by(3).copied().collect::<Vec<_>>();
    let (stretched, even) =
        (applied(&image, AutoContrast, 9, false), applied(&picture(200, 160), Equalize, 9, false));
    for c in 0..3 {
        let vs = ch(&stretched, c);
        assert!(*vs.iter().min().unwrap() == 0 && *vs.iter().max().unwrap() >= 254);
        let ev = ch(&even, c);
        for q in 0..4 {
            assert!(
                (ev.iter().filter(|&&v| v / 64 == q).count() as f32 / ev.len() as f32 - 0.25).abs() < 0.03
            );
        }
    }
    let flat = Image::new(20, 20, [9, 200, 77]);
    assert!(
        applied(&flat, AutoContrast, 9, false) == flat
            && applied(&flat, Equalize, 9, false) == flat
            && applied(&flat, Sharpness, 30, false) == flat
    );
    let inv = applied(&image, Solarize, 30, false);
    assert!(
        inv.data.iter().zip(&image.data).all(|(a, b)| *a == 255 - b)
            && applied(&inv, Solarize, 30, false) == image
    );
    assert!(applied(&image, Posterize, 30, false).data.iter().zip(&image.data).all(|(a, b)| *a == b & 0xf0));
    let mean = |im: &Image| im.data.iter().map(|&v| f64::from(v)).sum::<f64>() / im.data.len() as f64;
    assert!(
        mean(&applied(&image, Brightness, 15, true)) < 0.6 * mean(&image)
            && mean(&applied(&image, Brightness, 15, false)) > 1.3 * mean(&image)
    );

    // Geometric ops invert near center and keep boxes aligned; Cutout hides small boxes.
    let grad = xy_img(60, 48, |x, y| [(40 + 2 * x) as u8, (50 + 3 * y) as u8, (60 + x + y) as u8]);
    for op in [Rotate, ShearX, ShearY, TranslateX, TranslateY] {
        let back = applied(&applied(&grad, op, 8, false), op, 8, true);
        for (y, x) in (20..28).flat_map(|y| (24..36).map(move |x| (y, x))) {
            assert!(back.pixel(x, y).into_iter().zip(grad.pixel(x, y)).all(|(a, b)| a.abs_diff(b) <= 3));
        }
    }
    let (w, h) = (120u32, 90u32);
    let object = |rect: [i64; 4]| {
        let mut im = Image::new(w, h, [0; 3]);
        im.fill_rect(rect[0], rect[1], rect[2], rect[3], [255; 3]);
        let outside = BBox { class: 1, cx: 1.5, cy: 1.5, w: 0.1, h: 0.1 };
        Sample {
            image: im,
            boxes: vec![outside, BBox::from_pixel_xyxy(3, rect.map(|v| v as f32), w, h)],
            weights: Some(vec![0.25, 0.75]),
        }
    };
    for op in [Rotate, ShearX, ShearY, TranslateX, TranslateY] {
        let mut s = object([50, 36, 74, 52]);
        step(op, 9, false).apply_sample(&mut s, [0; 3], &BoxFilter::default());
        assert_eq!((s.boxes.len(), s.weights.as_deref(), s.boxes[0].class), (1, Some(&[0.75][..]), 3));
        let mut seen = [f32::MAX, f32::MAX, 0.0f32, 0.0];
        for (x, y) in (0..w * h).map(|i| (i % w, i / w)).filter(|&(x, y)| s.image.pixel(x, y)[0] > 100) {
            seen = [
                seen[0].min(x as f32),
                seen[1].min(y as f32),
                seen[2].max(x as f32 + 1.0),
                seen[3].max(y as f32 + 1.0),
            ];
        }
        assert!(s.boxes[0].pixel_xyxy(w, h).iter().zip(seen).all(|(a, b)| (a - b).abs() <= 2.0));
    }
    for (rect, left) in [([52, 38, 68, 52], 0), ([20, 20, 100, 70], 1)] {
        let mut s = object(rect);
        s.boxes.remove(0);
        s.weights.as_mut().unwrap().remove(0);
        step(Cutout, 30, false).apply_sample(&mut s, FILL, &BoxFilter::default());
        assert_eq!(
            (s.boxes.len(), s.image.data.as_chunks::<3>().0.iter().filter(|&&px| px == FILL).count()),
            (left, 18 * 18)
        );
    }

    // Uniform drawing, RNG-consumption invariance, serde & config validation.
    let aug = RandAugment::new(RandAugmentConfig { fill: FILL, ..Default::default() }).unwrap();
    let p40 = picture(40, 32);
    let run = |seed| {
        let (mut out, mut rng) = (p40.clone(), Rng::new(seed));
        aug.apply(&mut out, &mut rng);
        (out, rng.next_u64())
    };
    assert!((0..10).all(|s| run(s) == run(s)) && (0..10).filter(|&s| run(s).0 != run(s + 1).0).count() >= 8);
    let mut s_box = sample(p40.clone(), vec![]);
    aug.apply_sample(&mut s_box, &BoxFilter::default(), &mut Rng::new(3));
    assert_eq!(s_box.image, run(3).0);
    let after = |op| {
        let mut r = Rng::new(3);
        RandAugment::new(RandAugmentConfig { ops: vec![op], ..Default::default() }).unwrap().draw(&mut r);
        r.next_u64()
    };
    assert!(RandAugmentOp::ALL.iter().all(|&op| after(op) == after(Identity)));
    let (mut rng, mut counts, mut neg) = (Rng::new(11), [0; 15], 0);
    for _ in 0..7_500 {
        let st = aug.draw(&mut rng);
        counts[RandAugmentOp::ALL.iter().position(|&op| op == st.op).unwrap()] += 1;
        neg += u32::from(st.negative);
    }
    assert!(counts.iter().all(|n| (400..600).contains(n)) && (3500..4000).contains(&neg));

    let cfg: RandAugmentConfig =
        serde_json::from_str(r#"{"magnitude": 14, "ops": ["shear_x", "auto_contrast"]}"#).unwrap();
    assert_eq!((cfg.num_ops, cfg.magnitude, cfg.ops.as_slice()), (2, 14, [ShearX, AutoContrast].as_slice()));
    for (name, bad) in [
        ("num_ops", RandAugmentConfig { num_ops: MAX_NUM_OPS + 1, ..cfg.clone() }),
        ("magnitude", RandAugmentConfig { magnitude: MAX_MAGNITUDE + 1, ..cfg.clone() }),
        ("ops", RandAugmentConfig { ops: vec![], ..cfg }),
    ] {
        assert_err_contains(RandAugment::new(bad), name);
    }
}
