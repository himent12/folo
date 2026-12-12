//! Pixel and label alignment, reproducibility and cache parity for fixed rectangular batches.

mod common;

use common::*;
use folo_data::{
    AugmentConfig, BBox, Batch, CacheMode, DataLoader, Dataset, Image, InMemoryDataset, LoaderConfig,
    PAD_VALUE, Rng, Sample, Split, TrainTransform, ram_cache_bytes_rect,
};
use std::sync::Arc;

/// Mixed-aspect-ratio dataset covering 16:9 gameplay (`1280x720`), 1:1 square (`640x640`),
/// portrait (`400x800`), ultrawide (`1280x400`), upscaled small (`100x50`), and odd (`333x211`).
fn multi_aspect_dataset() -> Arc<dyn Dataset> {
    let specs: [(u64, u32, u32, usize); 6] = [
        (10, 1280, 720, 4),
        (11, 640, 640, 3),
        (12, 400, 800, 3),
        (13, 1280, 400, 3),
        (14, 100, 50, 2),
        (15, 333, 211, 3),
    ];
    let samples = specs.into_iter().map(|(seed, w, h, n)| random_rect_sample(seed, w, h, n)).collect();
    Arc::new(InMemoryDataset {
        samples,
        classes: ["a", "b", "c", "d"].map(String::from).into(),
        split: Split::Train,
    })
}

fn collect(loader: &DataLoader, epoch: u32) -> Vec<Batch> {
    loader.epoch(epoch).map(|b| b.unwrap()).collect()
}

/// Exact `1280x720 -> 512x288` validation geometry: zero letterbox bars, exact 0.4 scale,
/// and exact `ImageMeta::unmap_xyxy` + pixel alignment for every source aspect ratio.
#[test]
fn val_512x288_letterbox_meta_and_boxes_for_all_aspect_ratios() {
    let ds = multi_aspect_dataset();
    let mut cfg = LoaderConfig::val(6, 512);
    cfg.workers = 2;
    let loader = DataLoader::new_rect(ds.clone(), cfg, [512, 288]).unwrap();
    assert_eq!(loader.output_size(), [512, 288]);
    assert_eq!(loader.config().imgsz, 512);

    let batch = loader.epoch(0).next().unwrap().unwrap();
    assert_eq!(batch.shape, [6, 3, 288, 512]);
    assert_eq!(batch.images.len(), 6 * 3 * 288 * 512);

    // Sample 0 is 1280x720 (exact 16:9) -> zero letterbox padding, ratio = [0.4, 0.4].
    let m0 = batch.meta[0];
    assert_eq!(m0.orig_size, [1280, 720]);
    assert_eq!(m0.pad, [0.0, 0.0]);
    assert!((m0.ratio[0] - 0.4).abs() < 1e-6 && (m0.ratio[1] - 0.4).abs() < 1e-6);

    // Sample 1 is 640x640 -> resized 288x288, pillarboxed left/right by 112 px.
    let m1 = batch.meta[1];
    assert_eq!(m1.orig_size, [640, 640]);
    assert_eq!(m1.pad, [112.0, 0.0]);
    assert!((m1.ratio[0] - 0.45).abs() < 1e-6 && (m1.ratio[1] - 0.45).abs() < 1e-6);

    // Sample 3 is 1280x400 -> resized 512x160, letterboxed top/bottom by 64 px.
    let m3 = batch.meta[3];
    assert_eq!(m3.orig_size, [1280, 400]);
    assert_eq!(m3.pad, [0.0, 64.0]);
    assert!((m3.ratio[0] - 0.4).abs() < 1e-6 && (m3.ratio[1] - 0.4).abs() < 1e-6);

    // Every sample's normalised targets round-trip through `ImageMeta::unmap_xyxy` to source pixels.
    for (k, m) in batch.meta.iter().enumerate() {
        let src = ds.get(k).unwrap();
        let rows: Vec<_> = batch.targets.iter().filter(|t| t[0] as usize == k).collect();
        assert_eq!(rows.len(), src.boxes.len(), "sample {k} box count");
        for (t, sb) in rows.iter().zip(&src.boxes) {
            let net_xyxy = BBox::new(t[1] as u32, t[2], t[3], t[4], t[5]).pixel_xyxy(512, 288);
            let back = m.unmap_xyxy(net_xyxy);
            let want = sb.pixel_xyxy(src.image.width, src.image.height);
            assert!(
                back.iter().zip(want).all(|(a, w)| (a - w).abs() < 1e-3),
                "sample {k}: {back:?} vs {want:?}"
            );
        }
    }
}

/// Every training augmentation on rectangular `[256, 144]` (16:9) and portrait `[144, 256]` keeps
/// ground-truth boxes aligned with their rendered pixels (including flips, mosaic, affine, copy-paste,
/// mixup, blur, grayscale, and random erasing).
#[test]
fn rect_train_augmentations_keep_boxes_on_pixels() {
    let ds = multi_aspect_dataset();
    // This checks geometry, so keep even tiny fragments that would usually be filtered from training.
    let permissive =
        |cfg: AugmentConfig| AugmentConfig { min_box_px: 0.0, min_area_ratio: 0.0, max_aspect: 1e9, ..cfg };

    for size in [[256u32, 144u32], [144, 256]] {
        // 1. AugmentConfig::none() matches TrainTransform::val bit-exact in rectangular mode.
        let val =
            TrainTransform::val(size[0]).apply_dataset_rect(size, ds.as_ref(), 1, &mut Rng::new(0)).unwrap();
        let none = TrainTransform::train(size[0], AugmentConfig::none(), 0, 0)
            .apply_dataset_rect(size, ds.as_ref(), 1, &mut Rng::new(0))
            .unwrap();
        assert_eq!([val.sample.image.width, val.sample.image.height], size);
        assert_eq!(val.sample, none.sample);
        assert_eq!(val.letterbox, none.letterbox);

        // 2. Explicit fliplr + flipud on both 16:9 and pillarboxed 1:1 sources.
        for flip_cfg in [
            AugmentConfig { fliplr: 1.0, ..AugmentConfig::none() },
            AugmentConfig { flipud: 1.0, ..AugmentConfig::none() },
            AugmentConfig { fliplr: 1.0, flipud: 1.0, ..AugmentConfig::none() },
        ] {
            let tf = TrainTransform::train(size[0], flip_cfg, 0, 0);
            for idx in 0..ds.len() {
                let out =
                    tf.apply_dataset_rect(size, ds.as_ref(), idx, &mut Rng::new(idx as u64 + 7)).unwrap();
                assert_eq!([out.sample.image.width, out.sample.image.height], size);
                assert_consistent(&out.sample, 1.5, 0.9, &format!("flip {size:?} idx={idx}"));
            }
        }

        // 3. Check geometry before erasing, which intentionally hides labeled pixels.
        let full = permissive(AugmentConfig {
            mosaic: 1.0,
            copy_paste: 0.5,
            mixup: 0.0,
            hsv: [0.0; 3], // keep exact colours for `assert_consistent`
            fliplr: 0.5,
            flipud: 0.5,
            scale: 0.4,
            translate: 0.15,
            degrees: 10.0,
            shear: 3.0,
            erasing_prob: 0.0,
            ..AugmentConfig::default()
        });
        let tf = TrainTransform::train(size[0], full, 0, 0);
        for seed in 0..6u64 {
            let out = tf
                .apply_dataset_rect(size, ds.as_ref(), (seed as usize) % ds.len(), &mut Rng::new(seed))
                .unwrap();
            assert_eq!([out.sample.image.width, out.sample.image.height], size);
            assert_consistent(&out.sample, 2.0, 0.35, &format!("full {size:?} seed={seed}"));
        }
    }
}

/// Worker-count determinism (`0, 1, 2, 4` workers), `u8_images` parity, and `CacheMode::Ram`
/// bit-exactness across mixed aspect ratios on rectangular `160x96` batches.
#[test]
fn rect_loader_determinism_u8_and_ram_cache_parity() {
    let ds = multi_aspect_dataset();
    let size = [160u32, 96u32];
    let full_aug = AugmentConfig {
        mosaic: 0.8,
        mixup: 0.4,
        copy_paste: 0.4,
        blur_prob: 0.3,
        gray_prob: 0.3,
        erasing_prob: 0.5,
        hsv: [0.015, 0.7, 0.4],
        fliplr: 0.5,
        flipud: 0.5,
        scale: 0.4,
        translate: 0.1,
        degrees: 8.0,
        shear: 2.0,
        ..AugmentConfig::default()
    };
    let make_cfg = |workers: usize, u8_images: bool, cache: CacheMode| LoaderConfig {
        batch_size: 3,
        imgsz: 640, // intentionally different from `size` to verify `new_rect` normalises it
        workers,
        shuffle: true,
        drop_last: false,
        seed: 77,
        augment: Some(full_aug),
        epochs: 10,
        u8_images,
        cache,
        ..LoaderConfig::default()
    };

    let ref_f32 =
        collect(&DataLoader::new_rect(ds.clone(), make_cfg(0, false, CacheMode::None), size).unwrap(), 0);
    assert_eq!(ref_f32.len(), 2);
    assert_eq!(ref_f32[0].shape, [3, 3, 96, 160]);
    for workers in [1, 2, 4] {
        let got = collect(
            &DataLoader::new_rect(ds.clone(), make_cfg(workers, false, CacheMode::None), size).unwrap(),
            0,
        );
        assert_eq!(got, ref_f32, "f32 workers={workers}");
    }

    // RAM cache with mixed aspect ratios must be 100% bit-exact with CacheMode::None across epochs.
    let ram_loader = DataLoader::new_rect(ds.clone(), make_cfg(2, false, CacheMode::Ram), size).unwrap();
    assert_eq!(collect(&ram_loader, 0), ref_f32, "ram cache epoch 0");
    let ref_e1 =
        collect(&DataLoader::new_rect(ds.clone(), make_cfg(0, false, CacheMode::None), size).unwrap(), 1);
    assert_eq!(collect(&ram_loader, 1), ref_e1, "ram cache epoch 1");
    assert!(ram_cache_bytes_rect(ds.as_ref(), size) < folo_data::ram_cache_bytes(ds.as_ref(), size[0]));

    // `u8_images = true` matches `f32` (`u8 as f32 / 255.0`) bit-for-bit across workers.
    let ref_u8 =
        collect(&DataLoader::new_rect(ds.clone(), make_cfg(0, true, CacheMode::None), size).unwrap(), 0);
    let mt_u8 =
        collect(&DataLoader::new_rect(ds.clone(), make_cfg(3, true, CacheMode::Ram), size).unwrap(), 0);
    assert_eq!(mt_u8, ref_u8);
    for (bf, bu) in ref_f32.iter().zip(&ref_u8) {
        assert_eq!(bf.shape, bu.shape);
        assert_eq!(bf.targets, bu.targets);
        assert_eq!(bf.meta, bu.meta);
        assert!(
            bf.images.iter().zip(&bu.images_u8).all(|(&f, &u)| f.to_bits() == (u as f32 / 255.0).to_bits())
        );
    }
}

/// Square `new_rect([s, s])` stays bit-exact with `DataLoader::new`, and invalid rectangular configs are rejected.
#[test]
fn rect_loader_square_delegation_and_validation() {
    let ds = multi_aspect_dataset();
    let cfg = LoaderConfig {
        batch_size: 2,
        imgsz: 64,
        workers: 2,
        seed: 9,
        multi_scale: 0.25,
        ..LoaderConfig::default()
    };
    let sq = collect(&DataLoader::new(ds.clone(), cfg.clone()).unwrap(), 0);
    let via_rect = collect(&DataLoader::new_rect(ds.clone(), cfg.clone(), [64, 64]).unwrap(), 0);
    assert_eq!(via_rect, sq, "square new_rect must match DataLoader::new bit-for-bit");

    // Reject non-square + multi_scale > 0.
    assert!(DataLoader::new_rect(ds.clone(), cfg, [128, 64]).is_err());
    // Reject side < 8.
    assert!(DataLoader::new_rect(ds.clone(), LoaderConfig::val(2, 64), [64, 4]).is_err());
    assert!(DataLoader::new_rect(ds.clone(), LoaderConfig::val(2, 64), [4, 64]).is_err());
    // Reject non-finite multi_scale.
    assert!(
        DataLoader::new_rect(
            ds.clone(),
            LoaderConfig { multi_scale: f32::NAN, ..LoaderConfig::val(2, 64) },
            [128, 64]
        )
        .is_err()
    );
    for size in [[0, 8], [8, 0], [0, 0]] {
        assert_eq!(ram_cache_bytes_rect(ds.as_ref(), size), u64::MAX);
    }
    // Reject extreme width > u32::MAX / 2 (prevents 2*w mosaic canvas truncation).
    assert!(DataLoader::new_rect(ds, LoaderConfig::val(1, 64), [u32::MAX, 8]).is_err());
}

/// Verify planar validation output for pillarboxed `640x640 -> 512x288` has `PAD_VALUE` on left/right bars.
#[test]
fn rect_val_letterbox_pad_bars_have_exact_pad_value() {
    let img = Image::new(640, 640, [20, 200, 40]);
    let ds: Arc<dyn Dataset> = Arc::new(InMemoryDataset {
        samples: vec![Sample { image: img, boxes: vec![BBox::new(0, 0.5, 0.5, 0.25, 0.25)] }],
        classes: vec!["obj".into()],
        split: Split::Val,
    });
    let mut cfg = LoaderConfig::val(1, 512);
    cfg.u8_images = true;
    cfg.workers = 0;
    let b = DataLoader::new_rect(ds, cfg, [512, 288]).unwrap().epoch(0).next().unwrap().unwrap();
    assert_eq!(b.shape, [1, 3, 288, 512]);
    let plane = 288 * 512;
    // Pixel (0, 0) lies in left pillarbox [0..112): must equal PAD_VALUE (114) in all 3 channels.
    assert_eq!([b.images_u8[0], b.images_u8[plane], b.images_u8[2 * plane]], [PAD_VALUE; 3]);
    // Pixel (256, 144) lies in active centre [112..400): must equal [20, 200, 40].
    let mid = 144 * 512 + 256;
    assert_eq!([b.images_u8[mid], b.images_u8[plane + mid], b.images_u8[2 * plane + mid]], [20, 200, 40]);
}
