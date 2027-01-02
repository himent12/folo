//! Every augmentation keeps boxes and pixels consistent: draw coloured boxes, augment, check pixels under boxes.

mod common;

use common::loader::{assert_ram_parity, assert_workers_parity, in_mem_ds, loader_cfg, permissive, rect_ds};
use common::*;
use folo_data::augment::{
    BoxFilter, affine_sample, cutmix, flip_lr, flip_ud, mixup, mosaic_affine, mosaic4, projective_sample,
    random_affine, random_affine_matrix, random_hsv, random_projective_matrix, resize_long_side,
    swap_red_blue,
};
use folo_data::warp::{Affine, Projective};
use folo_data::{
    AugmentConfig, BBox, Image, InMemoryDataset, LetterboxOptions, LoaderConfig, Rng, Sample, Split,
    TrainTransform, decode, letterbox_sample,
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
fn geometric_ops_and_mosaic_keep_boxes_on_pixels() {
    for seed in 0..3 {
        let s = random_rect_sample(seed, 200 + 37 * seed as u32, 150, 5);
        for opts in [LetterboxOptions::default(), LetterboxOptions { stride: Some(32), ..Default::default() }]
        {
            let (out, lb) = letterbox_sample(&s, 256, 256, &opts);
            assert_eq!([out.image.width, out.image.height], lb.out);
            assert_consistent(&out, 1.5, 0.9, "letterbox");
        }
    }
    for (tag, cfg, min_fill) in [
        ("affine", permissive(AugmentConfig { scale: 0.5, translate: 0.2, ..AugmentConfig::none() }), 0.85),
        ("rot_shear", geometric(), 0.35),
        ("persp", AugmentConfig { perspective: 0.002, ..geometric() }, 0.25),
    ] {
        for seed in 0..5u64 {
            let out =
                random_affine(&random_rect_sample(seed, 240, 180, 6), 220, 200, &cfg, &mut Rng::new(seed));
            assert_consistent(&out, 1.5, min_fill, tag);
        }
    }

    // Explicit 90-degree rotation + BoxFilter drops + flips.
    let s90 = rect_sample(100, 60, &[(0, [10, 10, 30, 50]), (2, [60, 5, 95, 20])]);
    let m90 =
        Affine::translate(-50.0, -30.0).then(&Affine::rotate(90.0)).then(&Affine::translate(30.0, 50.0));
    let o90 = affine_sample(&s90, &m90, 60, 100, &BoxFilter::default());
    assert_eq!(o90.boxes.len(), 2);
    assert_consistent(&o90, 1.0, 0.95, "rot90");
    let [x1, y1, x2, y2] = o90.boxes[0].pixel_xyxy(60, 100);
    assert!(((x2 - x1) - 40.0).abs() < 1e-3 && ((y2 - y1) - 20.0).abs() < 1e-3);

    let sf = random_rect_sample(7, 160, 120, 6);
    let (mut fl, mut fu) = (sf.clone(), sf.clone());
    flip_lr(&mut fl);
    assert_consistent(&fl, 0.5, 0.99, "fliplr");
    flip_ud(&mut fu);
    assert_consistent(&fu, 0.5, 0.99, "flipud");
    flip_lr(&mut fl);
    assert_eq!(fl.image, sf.image);

    for seed in 0..4u64 {
        let parts: Vec<_> =
            (0..4).map(|k| resize_long_side(random_rect_sample(seed * 4 + k, 200, 150, 5), 128)).collect();
        let mut rng = Rng::new(seed);
        let canvas = mosaic4([&parts[0], &parts[1], &parts[2], &parts[3]], 128, &mut rng);
        assert_eq!((canvas.image.width, canvas.image.height), (256, 256));
        assert_consistent(&canvas, 1.5, 0.9, "mosaic");
        assert_consistent(&random_affine(&canvas, 128, 128, &geometric(), &mut rng), 1.5, 0.3, "mosaic aff");
    }
    let ep: Vec<_> = (0..4).map(|k| random_rect_sample(k, 40, 30, 2)).collect();
    let refs = [&ep[0], &ep[1], &ep[2], &ep[3]];
    for m in [
        mosaic4(refs, 0, &mut Rng::new(1)),
        mosaic_affine(refs, 0, &AugmentConfig::default(), &mut Rng::new(1)),
    ] {
        assert_eq!((m.image.width, m.image.height, m.image.data.len()), (0, 0, 0));
    }
}

#[test]
fn perspective_corners_off_contract_and_cutmix() {
    // Exact 4-corner projective bounding box + visible-area ratio filter + behind-viewer clipping.
    let s = rect_sample(200, 100, &[(0, [120, 60, 180, 90])]);
    let m = Projective::from(Affine::translate(-100.0, -50.0))
        .then(&Projective::tilt(0.002, -0.001))
        .then(&Affine::translate(100.0, 50.0).into());
    let f1 = BoxFilter { min_px: 0.0, min_area_ratio: 1.0, max_aspect: 1e9 };
    let corner = |x: f32, y: f32| {
        let w = 1.0 + 0.002 * (x - 100.0) - 0.001 * (y - 50.0);
        (100.0 + (x - 100.0) / w, 50.0 + (y - 50.0) / w)
    };
    let cs = [corner(120.0, 60.0), corner(180.0, 60.0), corner(180.0, 90.0), corner(120.0, 90.0)];
    let want = [
        cs.iter().map(|c| c.0).reduce(f32::min).unwrap(),
        cs.iter().map(|c| c.1).reduce(f32::min).unwrap(),
        cs.iter().map(|c| c.0).reduce(f32::max).unwrap(),
        cs.iter().map(|c| c.1).reduce(f32::max).unwrap(),
    ];
    let got = projective_sample(&s, &m, 200, 100, &f1).boxes[0].pixel_xyxy(200, 100);
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-3));
    let moved = m.then(&Affine::translate(0.0, -20.0).into());
    let at_top = rect_sample(200, 100, &[(0, [120, 60, 180, 90]), (1, [90, 0, 110, 60])]);
    assert_eq!(
        projective_sample(&at_top, &moved, 200, 100, &BoxFilter { min_area_ratio: 0.3, ..f1 }).boxes.len(),
        2
    );
    assert_eq!(
        projective_sample(&at_top, &moved, 200, 100, &BoxFilter { min_area_ratio: 0.9, ..f1 }).boxes.len(),
        1
    );
    let steep = Projective::from(Affine::translate(-100.0, -50.0))
        .then(&Projective::tilt(0.03, 0.0))
        .then(&Affine::translate(100.0, 50.0).into());
    assert_consistent(
        &projective_sample(
            &s,
            &steep,
            200,
            100,
            &BoxFilter { min_px: 0.0, min_area_ratio: 0.0, max_aspect: 1e9 },
        ),
        1.5,
        0.1,
        "behind-viewer",
    );

    let off = geometric();
    let (mut a, mut b) = (Rng::new(2), Rng::new(2));
    let aff = random_affine_matrix(300, 200, 160, 120, &off, &mut a);
    let same = random_projective_matrix(300, 200, 160, 120, &off, &mut b);
    assert_eq!((same.as_affine(), b.next_u64()), (Some(aff), a.next_u64()));
    assert!(AugmentConfig { perspective: 0.02, ..off }.validate().is_err());

    // CutMix pixel origin, weight alignment, and empty-other RNG invariance.
    let filter = BoxFilter { min_px: 2.0, min_area_ratio: 0.1, max_aspect: 100.0 };
    let mut cuts = 0;
    for seed in 0..20 {
        let halve = |mut s: Sample, first: u32| {
            let rects: Vec<_> = s
                .boxes
                .iter()
                .map(|b| (first + b.class % 2, b.pixel_xyxy(160, 120).map(|v| v.round() as i64)))
                .collect();
            s = rect_sample(160, 120, &rects);
            s.weights = Some((0..rects.len()).map(|i| (first as f32 * 10.0 + i as f32) / 100.0).collect());
            s
        };
        let (base, other) = (
            halve(random_rect_sample(500 + seed, 160, 120, 7), 0),
            halve(random_rect_sample(900 + seed, 160, 120, 5), 2),
        );
        let mut out = base.clone();
        cutmix(&mut out, &other, &filter, &mut Rng::new(seed));
        if out == base {
            continue;
        }
        cuts += 1;
        assert!(
            out.image
                .data
                .as_chunks::<3>()
                .0
                .iter()
                .zip(base.image.data.as_chunks::<3>().0)
                .zip(other.image.data.as_chunks::<3>().0)
                .all(|((p, a), b)| p == a || p == b)
        );
        assert_eq!(out.weights.as_ref().unwrap().len(), out.boxes.len());
        assert!(out.boxes.iter().any(|b| b.class >= 2));
    }
    assert!(cuts > 10);
    let base = random_rect_sample(1, 64, 48, 3);
    let empty = sample(Image::new(64, 48, [9; 3]), vec![]);
    let (mut out, mut r1, mut r2) = (base.clone(), Rng::new(4), Rng::new(4));
    cutmix(&mut out, &empty, &BoxFilter::default(), &mut r1);
    assert_eq!(out, base);
    cutmix(&mut out, &random_rect_sample(2, 64, 48, 5), &BoxFilter::default(), &mut r2);
    assert_eq!(r1.next_u64(), r2.next_u64());
}

#[test]
fn mixup_hsv_channel_swap_train_transform_and_edge_sizes() {
    let (a, b) = (random_rect_sample(1, 64, 64, 3), random_rect_sample(2, 64, 64, 3));
    let mut m = a.clone();
    mixup(&mut m, &b, &mut Rng::new(5));
    assert_eq!(m.boxes.len(), a.boxes.len() + b.boxes.len());
    let i = (0..a.image.data.len())
        .find(|&i| (a.image.data[i] as i32 - b.image.data[i] as i32).abs() > 200)
        .unwrap();
    let r =
        (m.image.data[i] as f32 - b.image.data[i] as f32) / (a.image.data[i] as f32 - b.image.data[i] as f32);
    assert!((0.2..0.8).contains(&r));

    let s = random_rect_sample(3, 64, 48, 4);
    let (mut h1, mut h2) = (s.clone(), s.clone());
    random_hsv(&mut h1.image, [0.015, 0.7, 0.4], &mut Rng::new(11));
    random_hsv(&mut h2.image, [0.015, 0.7, 0.4], &mut Rng::new(11));
    assert!(h1 == h2 && h1.boxes == s.boxes && h1.image != s.image);

    let ds = rect_ds(8, 50, 180, 20, 140, 5);
    let aug = permissive(AugmentConfig { hsv: [0.0; 3], degrees: 10.0, flipud: 0.5, ..Default::default() });
    let t = TrainTransform::train(160, aug, 0, 0);
    for seed in 0..4 {
        let out = t.apply_dataset(ds.as_ref(), seed as usize % 8, &mut Rng::new(seed)).unwrap();
        assert_consistent(&out.sample, 1.5, 0.3, "pipeline");
    }
    assert!(!TrainTransform::train(160, aug, 95, 100).mosaic);
    let v = TrainTransform::val(160).apply_dataset(ds.as_ref(), 2, &mut Rng::new(0)).unwrap();
    assert_consistent(&v.sample, 1.5, 0.85, "val");

    let plain = AugmentConfig { mixup: 0.5, blur_prob: 0.5, flipud: 0.5, ..Default::default() };
    let mut want = TrainTransform::train(96, plain, 0, 0)
        .apply_dataset(ds.as_ref(), 1, &mut Rng::new(3))
        .unwrap()
        .sample;
    let got = TrainTransform::train(96, AugmentConfig { bgr_prob: 1.0, ..plain }, 0, 0)
        .apply_dataset(ds.as_ref(), 1, &mut Rng::new(3))
        .unwrap()
        .sample;
    swap_red_blue(&mut want.image);
    assert_eq!(got, want);

    let mut s_tiny = rect_sample(120, 80, &[(0, [10, 10, 60, 50])]);
    s_tiny.boxes.push(BBox::from_pixel_xyxy(1, [80.0, 30.0, 81.0, 31.0], 120, 80));
    let ds1 =
        InMemoryDataset { samples: vec![s_tiny], classes: vec!["a".into(), "b".into()], split: Split::Train };
    let none = TrainTransform::train(96, AugmentConfig::none(), 0, 0)
        .apply_dataset(&ds1, 0, &mut Rng::new(0))
        .unwrap();
    assert_eq!(none.sample, TrainTransform::val(96).apply_dataset(&ds1, 0, &mut Rng::new(0)).unwrap().sample);

    // Odd dimensions + L8/RGBA8 PNG decoding through DataLoader workers.
    let mut odd: Vec<Sample> = [(1u32, 1u32), (1, 3), (17, 19), (33, 65)]
        .into_iter()
        .enumerate()
        .map(|(k, (w, h))| {
            sample(
                Image::new(w, h, [(k * 40 + 10) as u8, 80, 160]),
                if k % 2 == 0 { vec![] } else { vec![BBox::new(0, 0.5, 0.5, 0.5, 0.5)] },
            )
        })
        .collect();
    let luma =
        decode(&encode_png_raw(&[10, 50, 90, 130, 170, 210], 3, 2, image::ExtendedColorType::L8)).unwrap();
    let rgba = decode(&encode_png_raw(
        &[11, 22, 33, 255, 44, 55, 66, 0, 77, 88, 99, 128],
        3,
        1,
        image::ExtendedColorType::Rgba8,
    ))
    .unwrap();
    assert_eq!((luma.pixel(2, 1), rgba.pixel(1, 0)), ([210, 210, 210], [44, 55, 66]));
    odd.push(sample(luma, vec![]));
    odd.push(sample(rgba, vec![BBox::new(0, 0.5, 0.5, 0.6, 0.8)]));
    let odd_ds = in_mem_ds(odd, &["x"], Split::Train);
    let oaug = Some(AugmentConfig { degrees: 8.0, mixup: 0.5, flipud: 0.5, ..Default::default() });
    assert_workers_parity(
        &odd_ds,
        &LoaderConfig { u8_images: true, ..loader_cfg(4, 32, 0, 99, oaug) },
        &[2],
        0,
    );
}

#[test]
fn copy_paste_close_mosaic_and_ram_cache_parity() {
    let ds = rect_ds(6, 400, 130, 19, 96, 4);
    let closed = |cp| {
        TrainTransform::train(
            96,
            AugmentConfig { copy_paste: cp, close_mosaic: 2, ..Default::default() },
            8,
            10,
        )
    };
    let (mut r1, mut r2) = (Rng::new(9), Rng::new(9));
    assert_eq!(
        (closed(1.0).apply_dataset(ds.as_ref(), 0, &mut r1).unwrap().sample, r1.next_u64()),
        (closed(0.0).apply_dataset(ds.as_ref(), 0, &mut r2).unwrap().sample, r2.next_u64())
    );
    assert_ram_parity(
        &ds,
        &LoaderConfig {
            u8_images: true,
            ..loader_cfg(3, 96, 2, 51, Some(AugmentConfig { copy_paste: 1.0, ..Default::default() }))
        },
        0,
    );
}
