//! Every augmentation keeps boxes and pixels consistent: draw coloured boxes, augment, check the pixels under the
//! transformed boxes.

mod common;

use common::loader::{assert_workers_parity, in_mem_ds, load_batches, loader_cfg, permissive};
use common::*;
use folo_data::augment::{
    BoxFilter, MAX_IOA, affine_sample, box_blur_3x3, box_ioa, copy_paste, flip_lr, flip_ud, mixup, mosaic4,
    random_affine, random_erasing, random_hsv, resize_long_side, to_grayscale, transform_boxes,
};
use folo_data::warp::Affine;
use folo_data::{
    AugmentConfig, BBox, CacheMode, DataLoader, Image, InMemoryDataset, LetterboxOptions, LoaderConfig,
    PAD_VALUE, Rng, Sample, Split, TrainTransform, decode, letterbox_sample,
};

fn geometric() -> AugmentConfig {
    permissive(AugmentConfig {
        degrees: 15.0,
        shear: 5.0,
        scale: 0.5,
        translate: 0.2,
        ..AugmentConfig::none()
    })
}

#[test]
fn letterbox_keeps_boxes_on_pixels() {
    for seed in 0..6 {
        let s = random_rect_sample(seed, 200 + 37 * seed as u32, 150, 5);
        for opts in [LetterboxOptions::default(), LetterboxOptions { stride: Some(32), ..Default::default() }]
        {
            let (out, lb) = letterbox_sample(&s, 256, 256, &opts);
            assert_eq!([out.image.width, out.image.height], lb.out);
            assert_consistent(&out, 1.5, 0.9, "letterbox");
        }
    }
}

#[test]
fn affine_without_rotation_is_tight() {
    let cfg = permissive(AugmentConfig { scale: 0.5, translate: 0.2, ..AugmentConfig::none() });
    for seed in 0..10 {
        let out = random_affine(&random_rect_sample(seed, 240, 180, 6), 200, 200, &cfg, &mut Rng::new(seed));
        assert_consistent(&out, 1.5, 0.85, &format!("affine seed {seed}"));
    }
}

#[test]
fn affine_with_rotation_and_shear() {
    for seed in 0..10 {
        let out = random_affine(
            &random_rect_sample(100 + seed, 240, 180, 6),
            220,
            200,
            &geometric(),
            &mut Rng::new(seed),
        );
        assert_consistent(&out, 1.5, 0.35, &format!("rotated affine seed {seed}"));
    }
}

#[test]
fn explicit_rotation_by_90_degrees() {
    let s = rect_sample(100, 60, &[(0, [10, 10, 30, 50]), (2, [60, 5, 95, 20])]);
    let m = Affine::translate(-50.0, -30.0).then(&Affine::rotate(90.0)).then(&Affine::translate(30.0, 50.0));
    let out = affine_sample(&s, &m, 60, 100, &BoxFilter::default());
    assert_eq!(out.boxes.len(), 2);
    assert_consistent(&out, 1.0, 0.95, "rot90");
    let [x1, y1, x2, y2] = out.boxes[0].pixel_xyxy(60, 100);
    assert!(((x2 - x1) - 40.0).abs() < 1e-3 && ((y2 - y1) - 20.0).abs() < 1e-3);
}

#[test]
fn box_filter_drops_tiny_thin_and_clipped_boxes() {
    let boxes = [
        BBox::from_pixel_xyxy(0, [10.0, 10.0, 50.0, 50.0], 100, 100),
        BBox::from_pixel_xyxy(1, [10.0, 60.0, 11.5, 90.0], 100, 100),
        BBox::from_pixel_xyxy(2, [96.0, 10.0, 140.0, 50.0], 200, 100),
    ];
    let out =
        transform_boxes(&boxes[..2], 100, 100, &Affine::translate(4.0, 0.0), 100, 100, &BoxFilter::default());
    assert_eq!((out.len(), out[0].class), (1, 0));
    assert!(
        transform_boxes(&boxes[2..], 200, 100, &Affine::IDENTITY, 100, 100, &BoxFilter::default()).is_empty()
    );
    let small = [BBox::from_pixel_xyxy(0, [0.0, 0.0, 15.0, 15.0], 100, 100)];
    assert!(
        transform_boxes(&small, 100, 100, &Affine::scale(0.1, 0.1), 100, 100, &BoxFilter::default())
            .is_empty()
    );
    let thin = [BBox::from_pixel_xyxy(0, [0.0, 0.0, 99.0, 3.0], 100, 100)];
    assert!(
        transform_boxes(
            &thin,
            100,
            100,
            &Affine::IDENTITY,
            100,
            100,
            &BoxFilter { max_aspect: 20.0, ..Default::default() }
        )
        .is_empty()
    );
}

#[test]
fn flips_mirror_boxes() {
    let s = random_rect_sample(7, 160, 120, 6);
    let (mut a, mut b) = (s.clone(), s.clone());
    flip_lr(&mut a);
    assert_consistent(&a, 0.5, 0.99, "fliplr");
    flip_ud(&mut b);
    assert_consistent(&b, 0.5, 0.99, "flipud");
    flip_lr(&mut a);
    assert_eq!(a.image, s.image);
}

#[test]
fn mosaic_then_affine() {
    for seed in 0..12 {
        let parts: Vec<_> =
            (0..4).map(|k| resize_long_side(random_rect_sample(seed * 4 + k, 200, 150, 5), 128)).collect();
        let mut rng = Rng::new(seed);
        let canvas = mosaic4([&parts[0], &parts[1], &parts[2], &parts[3]], 128, &mut rng);
        assert_eq!((canvas.image.width, canvas.image.height), (256, 256));
        assert_consistent(&canvas, 1.5, 0.9, &format!("mosaic canvas {seed}"));
        assert_consistent(
            &random_affine(&canvas, 128, 128, &geometric(), &mut rng),
            1.5,
            0.3,
            &format!("mosaic affine {seed}"),
        );
    }
}

#[test]
fn mixup_blends_pixels_and_concatenates_boxes() {
    let (a, b) = (random_rect_sample(1, 64, 64, 3), random_rect_sample(2, 64, 64, 3));
    let mut m = a.clone();
    mixup(&mut m, &b, &mut Rng::new(5));
    assert_eq!((m.boxes.len(), &m.boxes[..a.boxes.len()]), (a.boxes.len() + b.boxes.len(), &a.boxes[..]));
    let i = (0..a.image.data.len())
        .find(|&i| (a.image.data[i] as i32 - b.image.data[i] as i32).abs() > 200)
        .unwrap();
    let r =
        (m.image.data[i] as f32 - b.image.data[i] as f32) / (a.image.data[i] as f32 - b.image.data[i] as f32);
    assert!((0.2..0.8).contains(&r), "blend weight {r}");
    for k in 0..a.image.data.len() {
        let want = r * a.image.data[k] as f32 + (1.0 - r) * b.image.data[k] as f32;
        assert!((m.image.data[k] as f32 - want).abs() <= 2.0);
    }
}

#[test]
fn hsv_leaves_boxes_alone_and_is_deterministic() {
    let s = random_rect_sample(3, 64, 48, 4);
    let (mut a, mut b) = (s.clone(), s.clone());
    random_hsv(&mut a.image, [0.015, 0.7, 0.4], &mut Rng::new(11));
    random_hsv(&mut b.image, [0.015, 0.7, 0.4], &mut Rng::new(11));
    assert!(a == b && a.boxes == s.boxes && a.image != s.image);
}

#[test]
fn train_transform_end_to_end() {
    let ds = in_mem_ds(
        (0..8).map(|k| random_rect_sample(50 + k, 180 + 20 * k as u32, 140, 5)).collect(),
        &["a", "b", "c", "d"],
        Split::Train,
    );
    let aug = permissive(AugmentConfig { hsv: [0.0; 3], degrees: 10.0, flipud: 0.5, ..Default::default() });
    let t = TrainTransform::train(160, aug, 0, 0);
    let mut mosaics = 0;
    for seed in 0..12 {
        let out = t.apply_dataset(ds.as_ref(), seed as usize % 8, &mut Rng::new(seed)).unwrap();
        assert_eq!((out.sample.image.width, out.sample.image.height), (160, 160));
        assert_consistent(&out.sample, 1.5, 0.3, &format!("pipeline seed {seed}"));
        mosaics += usize::from(out.letterbox.ratio == [1.0, 1.0]);
    }
    assert!(mosaics >= 10);
    let t = TrainTransform::train(160, aug, 95, 100);
    assert!(!t.mosaic);
    assert_consistent(
        &t.apply_dataset(ds.as_ref(), 3, &mut Rng::new(1)).unwrap().sample,
        1.5,
        0.3,
        "closed mosaic",
    );
    let v = TrainTransform::val(160).apply_dataset(ds.as_ref(), 2, &mut Rng::new(0)).unwrap();
    assert_eq!((v.orig_size, v.letterbox.out), ([220, 140], [160, 160]));
    assert_consistent(&v.sample, 1.5, 0.85, "val");
}

#[test]
fn same_seed_same_result() {
    let ds = in_mem_ds(
        (0..4).map(|k| random_rect_sample(k, 100, 80, 3)).collect(),
        &["a", "a", "a", "a"],
        Split::Train,
    );
    let t = TrainTransform::train(
        96,
        AugmentConfig { degrees: 5.0, shear: 2.0, mixup: 0.5, ..Default::default() },
        0,
        0,
    );
    let a = t.apply_dataset(ds.as_ref(), 1, &mut Rng::new(42)).unwrap();
    assert_eq!(a.sample, t.apply_dataset(ds.as_ref(), 1, &mut Rng::new(42)).unwrap().sample);
    assert_ne!(a.sample, t.apply_dataset(ds.as_ref(), 1, &mut Rng::new(43)).unwrap().sample);
}

#[test]
fn no_augmentation_matches_validation() {
    let mut s = rect_sample(120, 80, &[(0, [10, 10, 60, 50])]);
    s.boxes.push(BBox::from_pixel_xyxy(1, [80.0, 30.0, 81.0, 31.0], 120, 80));
    let ds = InMemoryDataset { samples: vec![s], classes: vec!["a".into(), "b".into()], split: Split::Train };
    let val = TrainTransform::val(96).apply_dataset(&ds, 0, &mut Rng::new(0)).unwrap();
    let none = TrainTransform::train(96, AugmentConfig::none(), 0, 0)
        .apply_dataset(&ds, 0, &mut Rng::new(0))
        .unwrap();
    assert_eq!((&none.sample, none.sample.boxes.len()), (&val.sample, 2));
}

#[test]
fn an_empty_mosaic_is_empty() {
    let parts: Vec<_> = (0..4).map(|k| random_rect_sample(k, 40, 30, 2)).collect();
    let parts = [&parts[0], &parts[1], &parts[2], &parts[3]];
    for m in [
        mosaic4(parts, 0, &mut Rng::new(1)),
        folo_data::augment::mosaic_affine(parts, 0, &AugmentConfig::default(), &mut Rng::new(1)),
    ] {
        assert_eq!((m.image.width, m.image.height, m.image.data.len()), (0, 0, 0));
    }
}

#[test]
fn edge_sizes_empty_labels_oob_mosaic_and_formats_end_to_end() {
    let mut parts: Vec<Sample> =
        (0..4).map(|k| sample(Image::new(32, 32, [(k * 50) as u8, 20, 40]), vec![])).collect();
    parts[0].boxes.push(BBox::new(0, 0.9, 0.9, 0.6, 0.6));
    let mut rng_peek = Rng::new(17);
    let (xc, yc) = (rng_peek.uniform(32.0, 96.0) as i64, rng_peek.uniform(32.0, 96.0) as i64);
    let m = mosaic4([&parts[0], &parts[1], &parts[2], &parts[3]], 64, &mut Rng::new(17));
    assert_eq!(m.boxes.len(), 1);
    let [_, _, x2, y2] = m.boxes[0].pixel_xyxy(128, 128);
    assert!(x2 <= xc as f32 + 1e-4 && y2 <= yc as f32 + 1e-4);

    let mut odd_samples: Vec<Sample> = [(1u32, 1u32), (1, 3), (3, 1), (17, 19), (33, 65)]
        .into_iter()
        .enumerate()
        .map(|(k, (w, h))| {
            sample(
                Image::new(w, h, [(k * 40 + 10) as u8, 80, 160]),
                if k % 2 == 0 { vec![] } else { vec![BBox::new(0, 0.5, 0.5, 0.5, 0.5)] },
            )
        })
        .collect();

    let encode_png = |buf: &[u8], w: u32, h: u32, ct: image::ExtendedColorType| {
        use image::ImageEncoder;
        let mut out = Vec::new();
        image::codecs::png::PngEncoder::new(&mut out).write_image(buf, w, h, ct).unwrap();
        out
    };
    let luma_img =
        decode(&encode_png(&[10, 50, 90, 130, 170, 210], 3, 2, image::ExtendedColorType::L8)).unwrap();
    assert_eq!(luma_img.pixel(2, 1), [210, 210, 210]);
    let rgba_img = decode(&encode_png(
        &[11, 22, 33, 255, 44, 55, 66, 0, 77, 88, 99, 128],
        3,
        1,
        image::ExtendedColorType::Rgba8,
    ))
    .unwrap();
    assert_eq!(rgba_img.pixel(1, 0), [44, 55, 66]);
    odd_samples.push(sample(luma_img, vec![]));
    odd_samples.push(sample(rgba_img, vec![BBox::new(0, 0.5, 0.5, 0.6, 0.8)]));
    for s in &odd_samples {
        let (lb, _) = letterbox_sample(s, 32, 32, &LetterboxOptions::default());
        assert_eq!((lb.image.width, lb.image.height), (32, 32));
    }

    let ds = in_mem_ds(odd_samples, &["x"], Split::Train);
    let aug = Some(AugmentConfig { degrees: 8.0, shear: 2.0, mixup: 0.5, flipud: 0.5, ..Default::default() });
    for u8_images in [true, false] {
        assert_workers_parity(&ds, &LoaderConfig { u8_images, ..loader_cfg(4, 32, 0, 99, aug) }, &[2], 0);
    }
}

#[test]
fn fused_planar_loader_matches_apply_bit_exact() {
    let ds1 = in_mem_ds(
        (0..6).map(|k| random_rect_sample(200 + k, 150 + 17 * k as u32, 110, 4)).collect(),
        &["a", "a", "a", "a"],
        Split::Train,
    );
    let ds2 = in_mem_ds(
        (0..6).map(|k| random_rect_sample(400 + k, 130 + 19 * k as u32, 96, 4)).collect(),
        &["a", "a", "a", "a"],
        Split::Train,
    );
    let configs1 = [
        AugmentConfig { mosaic: 1.0, mixup: 1.0, flipud: 0.5, fliplr: 0.5, ..Default::default() },
        AugmentConfig { mosaic: 0.0, mixup: 1.0, flipud: 0.5, fliplr: 0.5, ..Default::default() },
        AugmentConfig {
            mosaic: 1.0,
            mixup: 1.0,
            degrees: 12.0,
            shear: 3.0,
            flipud: 0.5,
            fliplr: 0.5,
            ..Default::default()
        },
        AugmentConfig {
            mosaic: 0.0,
            mixup: 1.0,
            degrees: 12.0,
            shear: 3.0,
            flipud: 0.5,
            fliplr: 0.5,
            ..Default::default()
        },
    ];
    let configs2 = [
        AugmentConfig { copy_paste: 1.0, fliplr: 0.5, flipud: 0.5, ..Default::default() },
        AugmentConfig { copy_paste: 1.0, mixup: 1.0, degrees: 7.0, ..Default::default() },
        AugmentConfig { blur_prob: 1.0, fliplr: 0.5, ..Default::default() },
        AugmentConfig { gray_prob: 1.0, fliplr: 0.5, flipud: 0.5, ..Default::default() },
        AugmentConfig { erasing_prob: 1.0, fliplr: 0.5, flipud: 0.5, ..Default::default() },
        AugmentConfig { mixup: 1.0, erasing_prob: 1.0, ..Default::default() },
        AugmentConfig { mixup: 1.0, blur_prob: 1.0, gray_prob: 1.0, erasing_prob: 1.0, ..Default::default() },
        AugmentConfig {
            copy_paste: 1.0,
            mixup: 0.5,
            blur_prob: 0.5,
            gray_prob: 0.5,
            erasing_prob: 0.5,
            degrees: 8.0,
            shear: 2.0,
            fliplr: 0.5,
            flipud: 0.5,
            ..Default::default()
        },
        AugmentConfig {
            mosaic: 0.0,
            blur_prob: 1.0,
            gray_prob: 1.0,
            erasing_prob: 1.0,
            ..Default::default()
        },
    ];
    for (ds, seed, configs) in [(ds1, 77u64, &configs1[..]), (ds2, 101u64, &configs2[..])] {
        for &aug in configs {
            let t = TrainTransform::train(96, aug, 0, 0);
            for u8_images in [true, false] {
                let loader = DataLoader::new(
                    ds.clone(),
                    LoaderConfig { u8_images, ..loader_cfg(3, 96, 2, seed, Some(aug)) },
                )
                .unwrap();
                let order = loader.order(0);
                let (plane, mut pos) = (96 * 96, 0usize);
                for batch in loader.epoch(0) {
                    let batch = batch.unwrap();
                    for k in 0..batch.len() {
                        let want = t
                            .apply_dataset(ds.as_ref(), order[pos], &mut Rng::derive(&[seed, 0, pos as u64]))
                            .unwrap();
                        let got_boxes: Vec<f32> = batch
                            .targets
                            .iter()
                            .filter(|r| r[0] as usize == k)
                            .flat_map(|r| r[1..6].iter().copied())
                            .collect();
                        let want_boxes: Vec<f32> = want
                            .sample
                            .boxes
                            .iter()
                            .flat_map(|b| [b.class as f32, b.cx, b.cy, b.w, b.h])
                            .collect();
                        assert_f32_bits_eq(&got_boxes, &want_boxes, &format!("box bits {aug:?}"));
                        let (off, pxs) = (k * 3 * plane, want.sample.image.data.as_chunks::<3>().0);
                        if u8_images {
                            let mut ref_u8 = vec![0u8; 3 * plane];
                            for (i, px) in pxs.iter().enumerate() {
                                (ref_u8[i], ref_u8[plane + i], ref_u8[2 * plane + i]) = (px[0], px[1], px[2]);
                            }
                            assert_eq!(&batch.images_u8[off..off + 3 * plane], &ref_u8[..], "u8 {aug:?}");
                        } else {
                            let mut ref_f32 = vec![0f32; 3 * plane];
                            for (i, px) in pxs.iter().enumerate() {
                                (ref_f32[i], ref_f32[plane + i], ref_f32[2 * plane + i]) =
                                    (px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
                            }
                            assert_f32_bits_eq(
                                &batch.images[off..off + 3 * plane],
                                &ref_f32,
                                &format!("f32 {aug:?}"),
                            );
                        }
                        pos += 1;
                    }
                }
            }
        }
    }
}

#[test]
fn copy_paste_ioa_guard_clipping_determinism_and_close_mosaic() {
    let donor = rect_sample(
        120,
        120,
        &[
            (0, [5, 5, 25, 25]),
            (1, [40, 5, 60, 25]),
            (2, [75, 5, 95, 25]),
            (3, [5, 50, 25, 70]),
            (0, [50, 50, 51, 51]),
        ],
    );
    let base = rect_sample(120, 120, &[(1, [45, 45, 75, 75])]);
    let (mut a, mut b) = (base.clone(), base);
    copy_paste(&mut a, &donor, &BoxFilter::default(), &mut Rng::new(77));
    copy_paste(&mut b, &donor, &BoxFilter::default(), &mut Rng::new(77));
    assert_eq!(a, b, "copy_paste must be RNG-deterministic");
    assert!((2..=4).contains(&a.boxes.len()), "got {} boxes", a.boxes.len());
    for (i, pb) in a.boxes.iter().enumerate() {
        let [x1, y1, x2, y2] = pb.xyxy();
        assert!(x1 >= -1e-6 && y1 >= -1e-6 && x2 <= 1.0 + 1e-6 && y2 <= 1.0 + 1e-6, "oob {pb:?}");
        assert!(a.boxes[..i].iter().all(|prev| box_ioa(pb, prev) <= MAX_IOA + 1e-5));
    }
    assert_consistent(&a, 1.5, 0.85, "copy_paste boxes stay on their pixels");

    let ds = in_mem_ds(
        (0..6).map(|k| random_rect_sample(300 + k, 140 + 13 * k as u32, 100, 4)).collect(),
        &["a", "a", "a", "a"],
        Split::Train,
    );
    let t_closed_cp = TrainTransform::train(
        96,
        AugmentConfig { copy_paste: 1.0, close_mosaic: 2, ..Default::default() },
        8,
        10,
    );
    let t_closed_none = TrainTransform::train(
        96,
        AugmentConfig { copy_paste: 0.0, close_mosaic: 2, ..Default::default() },
        8,
        10,
    );
    assert!(!t_closed_cp.mosaic);
    let (mut r1, mut r2) = (Rng::new(9), Rng::new(9));
    assert_eq!(
        t_closed_cp.apply_dataset(ds.as_ref(), 0, &mut r1).unwrap().sample,
        t_closed_none.apply_dataset(ds.as_ref(), 0, &mut r2).unwrap().sample
    );
    assert_eq!(r1.next_u64(), r2.next_u64());

    let base_loader = LoaderConfig {
        u8_images: true,
        ..loader_cfg(3, 96, 2, 51, Some(AugmentConfig { copy_paste: 1.0, ..Default::default() }))
    };
    assert_eq!(
        load_batches(&ds, base_loader.clone(), 0),
        load_batches(&ds, LoaderConfig { cache: CacheMode::Ram, ..base_loader }, 0)
    );

    // Guided copy_paste_min_weight filters low-confidence pseudo boxes through TrainTransform / DataLoader.
    let mut weighted_donor = Sample { image: Image::new(96, 96, [0, 0, 0]), boxes: vec![], weights: None };
    weighted_donor.image.fill_rect(8, 8, 36, 36, [220, 20, 20]);
    weighted_donor.image.fill_rect(52, 52, 84, 84, [20, 220, 20]);
    weighted_donor.boxes.push(BBox::from_pixel_xyxy(0, [8.0, 8.0, 36.0, 36.0], 96, 96));
    weighted_donor.boxes.push(BBox::from_pixel_xyxy(1, [52.0, 52.0, 84.0, 84.0], 96, 96));
    weighted_donor.weights = Some(vec![0.20, 0.85]);
    let w_ds = in_mem_ds(vec![weighted_donor], &["low", "high"], Split::Train);
    let tf = TrainTransform::train(
        96,
        AugmentConfig {
            mosaic: 0.0,
            copy_paste: 1.0,
            copy_paste_min_weight: 0.7,
            fliplr: 0.0,
            scale: 0.0,
            translate: 0.0,
            hsv: [0.0; 3],
            ..Default::default()
        },
        0,
        10,
    );
    let mut pasted = false;
    for seed in 0..16u64 {
        let tr = tf.apply_dataset(w_ds.as_ref(), 0, &mut Rng::new(seed)).unwrap();
        let ws = tr.sample.weights.as_ref().unwrap();
        // Original image has 1 class-0 (0.20) and 1 class-1 (0.85); pasted boxes must never be class-0 (< 0.7).
        assert_eq!(tr.sample.boxes.iter().filter(|b| b.class == 0).count(), 1, "seed {seed}");
        assert_eq!(ws.len(), tr.sample.boxes.len());
        assert!(ws.iter().skip(2).all(|&w| w == 0.85), "seed {seed} weights {ws:?}");
        pasted |= ws.len() > 2;
    }
    assert!(pasted, "at least one eligible donor should pass the overlap check");
}

#[test]
fn photometric_ops_properties_and_zero_prob_noop() {
    let mut s = random_rect_sample(5, 80, 60, 4);
    let orig = s.clone();
    to_grayscale(&mut s.image);
    assert_eq!(s.boxes, orig.boxes);
    for y in 0..60 {
        for x in 0..80 {
            let [r, g, b] = orig.image.pixel(x, y);
            let luma = ((77 * r as u32 + 150 * g as u32 + 29 * b as u32 + 128) >> 8) as u8;
            assert_eq!(s.image.pixel(x, y), [luma; 3]);
        }
    }

    let mut uniform = Image::new(32, 32, [42, 128, 210]);
    box_blur_3x3(&mut uniform);
    assert!(uniform.data.as_chunks::<3>().0.iter().all(|&p| p == [42, 128, 210]));
    let mut impulse = Image::new(9, 9, [0; 3]);
    impulse.set_pixel(4, 4, [255, 180, 90]);
    box_blur_3x3(&mut impulse);
    assert_eq!((impulse.pixel(4, 4), impulse.pixel(3, 4)), ([28, 20, 10], [28, 20, 10]));

    for seed in 0..10u64 {
        let mut erased = sample(Image::new(100, 100, [10, 20, 30]), vec![BBox::new(0, 0.5, 0.5, 0.8, 0.8)]);
        random_erasing(&mut erased, &mut Rng::new(seed));
        let frac = erased.image.data.as_chunks::<3>().0.iter().filter(|&&p| p == [PAD_VALUE; 3]).count()
            as f32
            / 10_000.0;
        assert!(frac > 0.005 && frac <= 0.12, "seed {seed} painted fraction {frac}");
        assert_eq!(erased.boxes.len(), 1);
    }

    let ds = in_mem_ds(vec![random_rect_sample(1, 64, 64, 3)], &["a", "a", "a", "a"], Split::Train);
    let (mut r_none, mut r_zero) = (Rng::new(12345), Rng::new(12345));
    let out_none = TrainTransform::train(64, AugmentConfig::none(), 0, 0)
        .apply_dataset(ds.as_ref(), 0, &mut r_none)
        .unwrap();
    let explicit_zero = AugmentConfig {
        copy_paste: 0.0,
        blur_prob: 0.0,
        gray_prob: 0.0,
        erasing_prob: 0.0,
        ..AugmentConfig::none()
    };
    let out_zero =
        TrainTransform::train(64, explicit_zero, 0, 0).apply_dataset(ds.as_ref(), 0, &mut r_zero).unwrap();
    assert_eq!((out_none.sample, r_none.next_u64()), (out_zero.sample, r_zero.next_u64()));
}
