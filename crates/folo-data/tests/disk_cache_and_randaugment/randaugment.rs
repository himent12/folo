//! `folo_data::augment::randaugment`: every operation against its definition, and the drawing of operations.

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

/// Colours that change slowly, so that interpolating twice hardly blurs them.
fn smooth(w: u32, h: u32) -> Image {
    let data =
        (0..h).flat_map(|y| (0..w).flat_map(move |x| [40 + 2 * x, 50 + 3 * y, 60 + x + y])).map(|v| v as u8);
    Image { width: w, height: h, data: data.collect() }
}

fn step(op: RandAugmentOp, magnitude: u32, negative: bool) -> RandAugmentStep {
    RandAugmentStep { op, magnitude, negative, center: [0.5, 0.5] }
}

fn applied(image: &Image, op: RandAugmentOp, magnitude: u32, negative: bool) -> Image {
    let mut out = image.clone();
    step(op, magnitude, negative).apply(&mut out, FILL);
    out
}

fn has_direction(op: RandAugmentOp) -> bool {
    !matches!(op, Identity | AutoContrast | Equalize | Solarize | Posterize | Cutout)
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// FNV-1a digests of what Pillow 13.0.0 makes of `picture(48, 36)` with `ImageOps`, `ImageEnhance` and, for the
/// translations, `Image.transform`, called with the strengths of torchvision's `RandAugment`.
#[test]
fn the_bytes_are_those_of_pillow() {
    let image = picture(48, 36);
    assert_eq!(fnv(&image.data), 0xa140_916b_a09d_2a13);
    let cases: &[(RandAugmentOp, u32, bool, u64)] = &[
        (AutoContrast, 9, false, 0xb506a07e093edffe),
        (Equalize, 9, false, 0x305a814019231507),
        (Solarize, 9, false, 0x8ee55ecd17d44d17),
        (Solarize, 30, false, 0xa00c2497b61172b7),
        (Posterize, 4, false, 0x6936d926f8197127),
        (Posterize, 9, false, 0x6936d926f8197127),
        (Posterize, 30, false, 0x68dfbdaab8c9f385),
        (Color, 9, false, 0xa4da48ba63219b63),
        (Color, 9, true, 0x1150cd4d9c129148),
        (Color, 30, false, 0x07f7ff1f2f95abff),
        (Color, 30, true, 0x6110ec6e5086ae8e),
        (Contrast, 9, false, 0xee29b9530c177a4d),
        (Contrast, 9, true, 0x2c1338ab85c21c19),
        (Contrast, 30, false, 0x2c4c0e7caec9fc9c),
        (Contrast, 30, true, 0xff4f921aa1ac43b7),
        (Brightness, 9, false, 0xc38c08ee625bd568),
        (Brightness, 9, true, 0x612c5dd0ef3e2ded),
        (Brightness, 30, false, 0x0f2c16ec654937b1),
        (Brightness, 30, true, 0x18040306915544ed),
        (Sharpness, 9, false, 0xe73585db0dbef833),
        (Sharpness, 9, true, 0x68110b9febe49a5f),
        (Sharpness, 30, false, 0xf7a0c97918e5d2d8),
        (Sharpness, 30, true, 0x330c15dc90241934),
        (TranslateX, 9, false, 0xbd4e7726d7e469eb),
        (TranslateX, 9, true, 0xf30fa71ae696feab),
        (TranslateX, 30, false, 0x379f2df61457a02d),
        (TranslateX, 30, true, 0x75808322dd8a1af3),
        (TranslateY, 9, false, 0x50c2123c92c3c197),
        (TranslateY, 9, true, 0xdb7ba211267dc255),
        (TranslateY, 30, false, 0xe7ffcf9424cabbb5),
        (TranslateY, 30, true, 0x625039bcada056c9),
    ];
    let wrong: Vec<_> = cases
        .iter()
        .filter(|&&(op, m, negative, want)| fnv(&applied(&image, op, m, negative).data) != want)
        .collect();
    assert!(wrong.is_empty(), "{wrong:x?}");
}

#[test]
fn strength_zero_is_the_identity_and_full_strength_is_not() {
    let image = picture(50, 40);
    for op in RandAugmentOp::ALL {
        let without_strength = matches!(op, AutoContrast | Equalize);
        for negative in [false, true] {
            assert!(applied(&image, op, 0, negative) == image || without_strength, "{op:?}");
            let full = applied(&image, op, MAX_MAGNITUDE, negative);
            let changed = full.data.iter().zip(&image.data).filter(|(a, b)| a != b).count();
            assert!((changed > image.data.len() / 50) == (op != Identity), "{op:?} changed {changed} bytes");
            // Anything above the maximum counts as the maximum.
            assert!(applied(&image, op, u32::MAX, negative) == full);
        }
        let differ = applied(&image, op, 30, false) != applied(&image, op, 30, true);
        assert_eq!(differ, has_direction(op), "{op:?}");
    }
}

#[test]
fn images_of_any_size_keep_it() {
    for (w, h) in
        [(0, 0), (0, 5), (5, 0), (1, 1), (1, 9), (9, 1), (2, 2), (3, 2), (2, 3), (3, 3), (5, 3), (33, 7)]
    {
        let image = if w * h == 0 { Image { width: w, height: h, data: Vec::new() } } else { picture(w, h) };
        for op in RandAugmentOp::ALL {
            for m in [0, 1, 9, 17, MAX_MAGNITUDE] {
                for negative in [false, true] {
                    for center in
                        [[0.0, 0.0], [0.5, 0.999], [1.0, 1.0], [f32::NAN, f32::INFINITY], [-1e30, 1e30]]
                    {
                        let mut out = image.clone();
                        RandAugmentStep { op, magnitude: m, negative, center }.apply(&mut out, FILL);
                        assert_eq!(
                            (out.width, out.height, out.data.len()),
                            (w, h, image.data.len()),
                            "{op:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn rows_in_parallel_give_the_same_bytes() {
    // Large enough for the kernels to split.
    let image = picture(301, 211);
    for op in RandAugmentOp::ALL {
        let serial = folo_data::par::serial(|| applied(&image, op, 21, true));
        assert!(serial == applied(&image, op, 21, true), "{op:?}");
    }
}

#[test]
fn value_operations_keep_their_promises() {
    let image = picture(64, 48);
    let channel = |image: &Image, c: usize| image.data.iter().skip(c).step_by(3).copied().collect::<Vec<_>>();
    let stretched = applied(&image, AutoContrast, 9, false);
    // Enough pixels for the whole-number steps of the operation not to show.
    let even = applied(&picture(200, 160), Equalize, 9, false);
    for c in 0..3 {
        let values = channel(&stretched, c);
        assert_eq!(*values.iter().min().unwrap(), 0);
        assert!(*values.iter().max().unwrap() >= 254);
        // A quarter of the pixels in each quarter of the range, about.
        let values = channel(&even, c);
        for quarter in 0..4 {
            let share = values.iter().filter(|&&v| v / 64 == quarter).count() as f32 / values.len() as f32;
            assert!((share - 0.25).abs() < 0.03, "quarter {quarter} has {share}");
        }
    }
    // One colour has nothing to stretch or spread.
    let flat = Image::new(20, 20, [9, 200, 77]);
    assert!(applied(&flat, AutoContrast, 9, false) == flat && applied(&flat, Equalize, 9, false) == flat);

    let inverted = applied(&image, Solarize, 30, false);
    assert!(inverted.data.iter().zip(&image.data).all(|(a, b)| *a == 255 - b));
    assert!(applied(&inverted, Solarize, 30, false) == image);
    let coarse = applied(&image, Posterize, 30, false);
    assert!(coarse.data.iter().zip(&image.data).all(|(a, b)| *a == b & 0xf0));

    // Grey has no saturation to change, and one colour no contrast to its surroundings.
    let mut grey = image.clone();
    folo_data::augment::to_grayscale(&mut grey);
    assert!(applied(&grey, Color, 30, false) == grey && applied(&grey, Color, 30, true) == grey);
    assert!(applied(&flat, Sharpness, 30, true) == flat && applied(&flat, Sharpness, 30, false) == flat);
    let mean =
        |image: &Image| image.data.iter().map(|&v| f64::from(v)).sum::<f64>() / image.data.len() as f64;
    let [darker, brighter] = [true, false].map(|negative| mean(&applied(&image, Brightness, 15, negative)));
    assert!(darker < 0.6 * mean(&image) && brighter > 1.3 * mean(&image));
}

#[test]
fn moving_back_restores_the_middle() {
    let image = smooth(60, 48);
    for op in [Rotate, ShearX, ShearY, TranslateX, TranslateY] {
        // Small enough for the middle to stay in the picture.
        let back = applied(&applied(&image, op, 8, false), op, 8, true);
        for (y, x) in (20..28).flat_map(|y| (24..36).map(move |x| (y, x))) {
            for (a, b) in back.pixel(x, y).into_iter().zip(image.pixel(x, y)) {
                assert!(a.abs_diff(b) <= 3, "{op:?} at {x}, {y}: {a} and {b}");
            }
        }
        assert!(applied(&image, op, 8, false).data.as_chunks::<3>().0.contains(&FILL), "{op:?}");
    }
}

#[test]
fn boxes_stay_on_their_objects() {
    let (w, h) = (120, 90);
    let object = |rect: [i64; 4]| {
        let mut image = Image::new(w, h, [0; 3]);
        image.fill_rect(rect[0], rect[1], rect[2], rect[3], [255; 3]);
        let thing = BBox::from_pixel_xyxy(3, rect.map(|v| v as f32), w, h);
        // One that is always out of the picture goes, with its weight.
        let outside = BBox { class: 1, cx: 1.5, cy: 1.5, w: 0.1, h: 0.1 };
        Sample { image, boxes: vec![outside, thing], weights: Some(vec![0.25, 0.75]) }
    };
    for op in [Rotate, ShearX, ShearY, TranslateX, TranslateY] {
        for negative in [false, true] {
            let mut s = object([50, 36, 74, 52]);
            step(op, 9, negative).apply_sample(&mut s, [0; 3], &BoxFilter::default());
            assert_eq!((s.boxes.len(), s.weights.as_deref()), (1, Some(&[0.75][..])), "{op:?}");
            let bright = (0..w * h).map(|i| (i % w, i / w)).filter(|&(x, y)| s.image.pixel(x, y)[0] > 100);
            let mut seen = [f32::MAX, f32::MAX, 0.0f32, 0.0];
            for (x, y) in bright {
                let (x, y) = (x as f32, y as f32);
                seen = [seen[0].min(x), seen[1].min(y), seen[2].max(x + 1.0), seen[3].max(y + 1.0)];
            }
            let found = s.boxes[0].pixel_xyxy(w, h);
            assert_eq!(s.boxes[0].class, 3);
            assert!(found.iter().zip(seen).all(|(a, b)| (a - b).abs() <= 2.0), "{op:?}: {found:?}, {seen:?}");
        }
    }
    // The hole of 18 x 18 pixels around the centre hides a small box there, but not a large one.
    for (rect, left) in [([52, 38, 68, 52], 0), ([20, 20, 100, 70], 1)] {
        let mut s = object(rect);
        s.boxes.remove(0);
        s.weights.as_mut().unwrap().remove(0);
        step(Cutout, 30, false).apply_sample(&mut s, FILL, &BoxFilter::default());
        assert_eq!((s.boxes.len(), s.weights.unwrap().len()), (left, left));
        let covered = s.image.data.as_chunks::<3>().0.iter().filter(|&&px| px == FILL).count();
        assert_eq!(covered, 18 * 18);
        assert_eq!((s.image.pixel(51, 36), s.image.pixel(68, 53)), (FILL, FILL));
    }
    // A box without area is not kept because nothing of it is hidden.
    let mut s = object([20, 20, 100, 70]);
    s.boxes[0].w = 0.0;
    step(Cutout, 30, false).apply_sample(&mut s, FILL, &BoxFilter::default());
    assert_eq!((s.boxes.len(), s.weights.unwrap().len()), (1, 1));
    // There is nothing to do in an image without pixels, whatever the operation.
    for op in RandAugmentOp::ALL {
        let mut s = object([50, 36, 74, 52]);
        s.image = Image { width: 0, height: 0, data: Vec::new() };
        step(op, 30, false).apply_sample(&mut s, FILL, &BoxFilter::default());
        assert_eq!(s.boxes.len(), 2, "{op:?}");
    }
    // Other operations leave the boxes alone.
    let (mut s, before) = (object([50, 36, 74, 52]), object([50, 36, 74, 52]));
    step(Solarize, 30, false).apply_sample(&mut s, FILL, &BoxFilter::default());
    assert_eq!((s.boxes, s.weights), (before.boxes, before.weights));
}

#[test]
fn operations_are_drawn_evenly_and_only_from_the_seed() {
    let augment = RandAugment::new(RandAugmentConfig { fill: FILL, ..Default::default() }).unwrap();
    let image = picture(40, 32);
    let run = |seed| {
        let (mut out, mut rng) = (image.clone(), Rng::new(seed));
        augment.apply(&mut out, &mut rng);
        (out, rng.next_u64())
    };
    assert!((0..20).all(|seed| run(seed) == run(seed)));
    assert!((0..20).filter(|&seed| run(seed).0 != run(seed + 1).0).count() >= 17);

    // `apply` is `draw` and `RandAugmentStep::apply`, `num_ops` times; boxes do not change the pixels.
    for seed in 0..20 {
        let (mut by_hand, mut rng) = (image.clone(), Rng::new(seed));
        (0..2).for_each(|_| augment.draw(&mut rng).apply(&mut by_hand, FILL));
        let mut s = Sample { image: image.clone(), boxes: Vec::new(), weights: None };
        augment.apply_sample(&mut s, &BoxFilter::default(), &mut Rng::new(seed));
        assert!(run(seed) == (by_hand, rng.next_u64()) && s.image == run(seed).0);
    }

    // What follows does not depend on the operation.
    let only = |op| RandAugment::new(RandAugmentConfig { ops: vec![op], ..Default::default() }).unwrap();
    let after = |op| {
        let mut rng = Rng::new(3);
        assert_eq!(only(op).draw(&mut rng).op, op);
        rng.next_u64()
    };
    assert!(RandAugmentOp::ALL.iter().all(|&op| after(op) == after(Identity)));

    let (mut rng, mut counts, mut negative) = (Rng::new(11), [0; 15], 0);
    for _ in 0..15_000 {
        let step = augment.draw(&mut rng);
        assert!(step.magnitude == 9 && step.center.iter().all(|c| (0.0..1.0).contains(c)));
        counts[RandAugmentOp::ALL.iter().position(|&op| op == step.op).unwrap()] += 1;
        negative += u32::from(step.negative);
    }
    assert!(counts.iter().all(|n| (850..1150).contains(n)) && (7200..7800).contains(&negative), "{counts:?}");
}

#[test]
fn settings_are_checked_and_have_defaults() {
    let config: RandAugmentConfig =
        serde_json::from_str(r#"{"magnitude": 14, "ops": ["shear_x", "auto_contrast"]}"#).unwrap();
    assert_eq!((config.num_ops, config.magnitude, config.fill), (2, 14, [114; 3]));
    assert_eq!(config.ops, [ShearX, AutoContrast]);
    let back: RandAugmentConfig = serde_json::from_value(serde_json::to_value(&config).unwrap()).unwrap();
    assert!(back == config && RandAugment::new(config.clone()).unwrap().config() == &config);
    assert_eq!(RandAugmentConfig::default().ops, RandAugmentOp::ALL);
    let edge = RandAugmentConfig { num_ops: MAX_NUM_OPS, magnitude: MAX_MAGNITUDE, ..Default::default() };
    edge.validate().unwrap();
    for (name, bad) in [
        ("num_ops", RandAugmentConfig { num_ops: MAX_NUM_OPS + 1, ..config.clone() }),
        ("magnitude", RandAugmentConfig { magnitude: MAX_MAGNITUDE + 1, ..config.clone() }),
        ("ops", RandAugmentConfig { ops: Vec::new(), ..config.clone() }),
    ] {
        assert!(RandAugment::new(bad).unwrap_err().to_string().contains(name));
    }
    // No operations, no change.
    let mut image = picture(9, 9);
    let none = RandAugment::new(RandAugmentConfig { num_ops: 0, ..config }).unwrap();
    none.apply(&mut image, &mut Rng::new(1));
    assert!(image == picture(9, 9));
}
