//! DataLoader: determinism across thread counts, shuffling, drop_last, shutdown, failure substitution.

mod common;

use common::*;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{
    AugmentConfig, BBox, Batch, CacheMode, DataError, DataLoader, Dataset, Image, InMemoryDataset,
    LoaderConfig, PAD_VALUE, Result, Rng, Sample, Split, TrainTransform, multi_scale_bounds,
    multi_scale_imgsz, multi_scale_imgsz_at, ram_cache_bytes_rect,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

fn rect_dataset(n: usize) -> Arc<dyn Dataset> {
    let samples = (0..n).map(|k| random_rect_sample(k as u64, 90 + (k as u32 % 5) * 13, 70, 4)).collect();
    Arc::new(InMemoryDataset {
        samples,
        classes: ["a", "b", "c", "d"].map(String::from).into(),
        split: Split::Train,
    })
}

fn cfg(workers: usize) -> LoaderConfig {
    LoaderConfig {
        batch_size: 4,
        imgsz: 64,
        workers,
        seed: 3,
        augment: Some(AugmentConfig { degrees: 5.0, mixup: 0.3, ..AugmentConfig::default() }),
        ..LoaderConfig::default()
    }
}

fn collect(loader: &DataLoader, epoch: u32) -> Vec<Batch> {
    loader.epoch(epoch).map(|b| b.unwrap()).collect()
}

#[test]
fn validation_canvases_obey_pixel_limit_and_follow_shard_indices() {
    let ds = rect_dataset(5);
    let (wide, tall) = ([96, 32], [32, 96]);
    let sizes = vec![wide, wide, tall, wide, wide];
    for bytes in [false, true] {
        let make = |workers| {
            let cfg = LoaderConfig { workers, u8_images: bytes, ..LoaderConfig::val(2, 64) };
            DataLoader::new_val_canvases(ds.clone(), cfg, sizes.clone()).unwrap()
        };
        let batches = collect(&make(0), 0);
        assert_eq!(batches, collect(&make(2), 0));
        assert_eq!(batches[0].shape, [2, 3, 32, 96]);
        assert_eq!(batches[1].shape, [2, 3, 64, 64]);
        assert_eq!(batches[2].shape, [1, 3, 32, 96]);
        let shard = |workers, rank| {
            make(workers).epoch_shard(0, rank, 2).unwrap().collect::<Result<Vec<_>>>().unwrap()
        };
        assert_eq!(shard(0, 0), shard(2, 0));
        assert_eq!(shard(0, 1), shard(2, 1));
        assert_eq!(shard(2, 0)[1].shape, [1, 3, 96, 32]);
        assert_eq!(shard(2, 1)[0].shape, [2, 3, 32, 96]);
    }
    let cfg = LoaderConfig::val(2, 64);
    for bad in [vec![wide; 4], vec![[65, 64]; 5], vec![[64, 0]; 5]] {
        assert!(DataLoader::new_val_canvases(ds.clone(), cfg.clone(), bad).is_err());
    }
    let shuffled = LoaderConfig { shuffle: true, ..cfg };
    assert!(DataLoader::new_val_canvases(ds, shuffled, sizes).is_err());
}

struct WrapDs<F: Fn(usize) -> Result<Sample> + Send + Sync> {
    inner: Arc<dyn Dataset>,
    on_get: F,
}

impl<F: Fn(usize) -> Result<Sample> + Send + Sync> Dataset for WrapDs<F> {
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn get(&self, index: usize) -> Result<Sample> {
        (self.on_get)(index)
    }
    fn boxes(&self, index: usize) -> &[BBox] {
        self.inner.boxes(index)
    }
    fn class_names(&self) -> &[String] {
        self.inner.class_names()
    }
    fn split(&self) -> Split {
        Split::Train
    }
}

fn flaky(inner: Arc<dyn Dataset>, bad: Vec<usize>) -> Arc<dyn Dataset> {
    let ds = inner.clone();
    Arc::new(WrapDs {
        inner,
        on_get: move |i| {
            if bad.contains(&i) { Err(DataError::Format(format!("sample {i} is broken"))) } else { ds.get(i) }
        },
    })
}

#[test]
fn image_selected_canvases_decode_once_and_preserve_targets_and_order() {
    let inner = rect_dataset(7);
    let choose = |im: &Image| if im.width > 115 { [96, 32] } else { [32, 64] };
    for workers in [0, 3] {
        for bytes in [true, false] {
            let cfg = LoaderConfig { workers, u8_images: bytes, ..LoaderConfig::val(1, 64) };
            let gets = Arc::new(AtomicUsize::new(0));
            let (ds, calls) = (inner.clone(), gets.clone());
            let wrapped = Arc::new(WrapDs {
                inner: inner.clone(),
                on_get: move |i| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    ds.get(i)
                },
            });
            let loader = DataLoader::new_val_by_image(wrapped, cfg.clone(), choose).unwrap();
            let sizes = (0..inner.len()).map(|i| choose(&inner.get(i).unwrap().image)).collect();
            let reference = DataLoader::new_val_canvases(inner.clone(), cfg.clone(), sizes).unwrap();
            assert_eq!(collect(&loader, 0), collect(&reference, 0));
            assert_eq!(gets.load(Ordering::Relaxed), 7);
            let failing = DataLoader::new_val_by_image(inner.clone(), cfg.clone(), |im| {
                if im.width == 103 { [64, 65] } else { [32, 32] }
            })
            .unwrap();
            let ok: Vec<_> = failing.epoch(0).map(|b| b.is_ok()).collect();
            assert_eq!(ok, [true, false, true, true, true, true, false]);
            let sub = DataLoader::new_val_by_image(flaky(inner.clone(), vec![1]), cfg, choose).unwrap();
            let batches = collect(&sub, 0);
            assert_eq!(batches[1].meta[0].index, 2);
            assert_eq!(batches[1].shape, [1, 3, 32, 96]);
        }
    }
    assert!(DataLoader::new_val_by_image(inner, LoaderConfig::val(2, 64), choose).is_err());
}

#[test]
fn disjoint_epoch_shards_keep_the_global_shuffle_and_augmentation_streams() {
    let ds = rect_dataset(17);
    let loader = DataLoader::new(ds.clone(), cfg(0)).unwrap();
    let flat = |batches: Vec<Batch>| {
        let mut pixels = Vec::new();
        let mut indices = Vec::new();
        for b in batches {
            pixels.extend(b.images);
            indices.extend(b.meta.iter().map(|m| m.index));
        }
        (pixels, indices)
    };
    for workers in [0, 2] {
        let sharded = DataLoader::new(ds.clone(), cfg(workers)).unwrap();
        for e in [0, 1] {
            let batches = (0..3)
                .flat_map(|rank| sharded.epoch_shard(e, rank, 3).unwrap())
                .collect::<Result<Vec<_>>>()
                .unwrap();
            assert_eq!(batches.iter().map(Batch::len).collect::<Vec<_>>(), [4, 2, 4, 2, 4, 1]);
            assert_eq!(flat(batches), flat(collect(&loader, e)));
        }
    }
    for (rank, size) in [(0, 0), (3, 3), (0, 18)] {
        assert!(loader.epoch_shard(0, rank, size).is_err());
    }
}

#[test]
fn deterministic_for_any_worker_count() {
    let ds = rect_dataset(23);
    let reference = collect(&DataLoader::new(ds.clone(), cfg(0)).unwrap(), 0);
    assert_eq!((reference.len(), reference.last().unwrap().len()), (6, 3));
    for workers in [1, 2, 5] {
        assert_eq!(collect(&DataLoader::new(ds.clone(), cfg(workers)).unwrap(), 0), reference, "{workers}w");
    }
    let loader = DataLoader::new(ds, cfg(3)).unwrap();
    let e1 = collect(&loader, 1);
    assert_ne!(e1, reference);
    assert_eq!(collect(&loader, 1), e1);
    let mut seen: Vec<usize> = e1.iter().flat_map(|b| b.meta.iter().map(|m| m.index)).collect();
    seen.sort();
    assert_eq!(seen, (0..23).collect::<Vec<_>>());
}

#[test]
fn batch_layout() {
    let loader =
        DataLoader::new(rect_dataset(8), LoaderConfig { augment: None, shuffle: false, ..cfg(2) }).unwrap();
    let b = loader.epoch(0).next().unwrap().unwrap();
    assert_eq!((b.shape, b.images.len()), ([4, 3, 64, 64], 4 * 3 * 64 * 64));
    assert!(b.images.iter().all(|v| (0.0..=1.0).contains(v)));
    assert!(
        b.targets
            .iter()
            .all(|t| (0.0..4.0).contains(&t[0]) && t[2..].iter().all(|v| (0.0..=1.0).contains(v)))
    );
    for (k, m) in b.meta.iter().enumerate() {
        let src = random_rect_sample(k as u64, 90 + (k as u32 % 5) * 13, 70, 4);
        assert_eq!((m.index, m.orig_size), (k, [src.image.width, src.image.height]));
        let rows: Vec<_> = b.targets.iter().filter(|t| t[0] as usize == k).collect();
        assert_eq!(rows.len(), src.boxes.len());
        for (t, sb) in rows.iter().zip(&src.boxes) {
            let back = m.unmap_xyxy(BBox::new(t[1] as u32, t[2], t[3], t[4], t[5]).pixel_xyxy(64, 64));
            let want = sb.pixel_xyxy(src.image.width, src.image.height);
            assert!(back.iter().zip(want).all(|(a, w)| (a - w).abs() < 1e-3), "{back:?} vs {want:?}");
        }
    }
    let corner = [b.images[0], b.images[64 * 64], b.images[2 * 64 * 64]];
    assert!(corner.iter().all(|v| (v - 114.0 / 255.0).abs() < 1e-6));
}

#[test]
fn drop_last_and_no_shuffle() {
    let ds = rect_dataset(10);
    let loader =
        DataLoader::new(ds.clone(), LoaderConfig { drop_last: true, shuffle: false, ..cfg(2) }).unwrap();
    assert_eq!(loader.batches_per_epoch(), 2);
    let batches = collect(&loader, 0);
    assert_eq!(batches.len(), 2);
    let order: Vec<usize> = batches.iter().flat_map(|b| b.meta.iter().map(|m| m.index)).collect();
    assert_eq!(order, (0..8).collect::<Vec<_>>());
    assert_eq!(
        DataLoader::new(ds, LoaderConfig { drop_last: false, ..cfg(2) }).unwrap().batches_per_epoch(),
        3
    );
}

#[test]
fn early_drop_shuts_down() {
    let ds = Arc::new(
        SyntheticDataset::new(SyntheticConfig { images: 200, imgsz: 64, ..Default::default() }, Split::Train)
            .unwrap(),
    );
    let loader = DataLoader::new(ds, LoaderConfig { batch_size: 2, ..cfg(4) }).unwrap();
    for _ in 0..3 {
        let mut it = loader.epoch(0);
        assert!(it.next().unwrap().is_ok());
        let t = it.throughput();
        assert!(t.batches == 1 && t.images_per_s > 0.0);
        drop(it);
    }
}

#[test]
fn unreadable_samples_are_substituted_deterministically() {
    let ds = flaky(rect_dataset(12), vec![3, 4, 9]);
    let a = DataLoader::new(ds.clone(), cfg(0)).unwrap();
    let ba = collect(&a, 0);
    assert_eq!(ba.iter().map(Batch::len).sum::<usize>(), 12);
    assert_eq!(collect(&DataLoader::new(ds.clone(), cfg(4)).unwrap(), 0), ba);
    assert_eq!(
        a.failures().iter().map(|i| i.path.display().to_string()).collect::<Vec<_>>(),
        ["#3", "#4", "#9"]
    );

    let v = DataLoader::new(ds, LoaderConfig { augment: None, shuffle: false, ..cfg(3) }).unwrap();
    let batches = collect(&v, 0);
    let used: Vec<usize> = batches.iter().flat_map(|b| b.meta.iter().map(|m| m.index)).collect();
    assert_eq!(used, [0, 1, 2, 5, 5, 5, 6, 7, 8, 10, 10, 11]);
    assert_eq!(batches[0].meta[3].orig_size, [90, 70]);

    let all_bad = flaky(rect_dataset(3), vec![0, 1, 2]);
    assert!(
        DataLoader::new(all_bad, LoaderConfig { augment: None, ..cfg(2) })
            .unwrap()
            .epoch(0)
            .next()
            .unwrap()
            .is_err()
    );

    let long_bad = flaky(rect_dataset(68), (0..67).collect());
    let sync_l =
        DataLoader::new(long_bad.clone(), LoaderConfig { augment: None, shuffle: false, ..cfg(0) }).unwrap();
    let par_l = DataLoader::new(long_bad, LoaderConfig { augment: None, shuffle: false, ..cfg(2) }).unwrap();
    assert!(sync_l.epoch(0).next().unwrap().is_err() && par_l.epoch(0).next().unwrap().is_err());
    assert_eq!((sync_l.failures().len(), sync_l.failures()), (67, par_l.failures()));
}

#[test]
fn close_mosaic_turns_mosaic_off() {
    let loader = DataLoader::new(
        rect_dataset(8),
        LoaderConfig {
            epochs: 10,
            augment: Some(AugmentConfig { close_mosaic: 2, ..Default::default() }),
            ..cfg(2)
        },
    )
    .unwrap();
    let is_mosaic = |b: &Batch| b.meta.iter().all(|m| m.ratio == [1.0, 1.0]);
    assert!(collect(&loader, 7).iter().all(is_mosaic));
    assert!(collect(&loader, 8).iter().all(|b| !is_mosaic(b)));
}

#[test]
fn invalid_configs_are_rejected() {
    let ds = rect_dataset(2);
    for c in [
        LoaderConfig { batch_size: 0, ..cfg(1) },
        LoaderConfig { imgsz: 0, ..cfg(1) },
        LoaderConfig { batch_size: usize::MAX, ..cfg(1) },
        LoaderConfig { imgsz: u32::MAX, batch_size: 4, ..cfg(1) },
        LoaderConfig { augment: Some(AugmentConfig { fliplr: 1.5, ..Default::default() }), ..cfg(1) },
        LoaderConfig { augment: Some(AugmentConfig { copy_paste: 1.2, ..Default::default() }), ..cfg(1) },
        LoaderConfig { augment: Some(AugmentConfig { blur_prob: -0.1, ..Default::default() }), ..cfg(1) },
        LoaderConfig { augment: Some(AugmentConfig { gray_prob: f32::NAN, ..Default::default() }), ..cfg(1) },
        LoaderConfig { augment: Some(AugmentConfig { erasing_prob: 1.01, ..Default::default() }), ..cfg(1) },
        LoaderConfig { multi_scale: -0.05, ..cfg(1) },
        LoaderConfig { multi_scale: 0.51, ..cfg(1) },
        LoaderConfig { multi_scale: f32::NAN, ..cfg(1) },
        LoaderConfig { multi_scale: f32::INFINITY, ..cfg(1) },
        LoaderConfig { multi_scale_interval: 0, ..cfg(1) },
    ] {
        assert!(DataLoader::new(ds.clone(), c).is_err());
    }
    let empty: Arc<dyn Dataset> =
        Arc::new(InMemoryDataset { samples: vec![], classes: vec![], split: Split::Val });
    assert!(DataLoader::new(empty, cfg(1)).is_err());
}

#[test]
fn ram_cache_gives_the_uncached_batches() {
    let sizes = [(200, 120), (50, 90), (64, 64), (130, 31), (33, 200)];
    let samples = (0..11).map(|k| random_rect_sample(k as u64, sizes[k % 5].0, sizes[k % 5].1, 4)).collect();
    let ds: Arc<dyn Dataset> = Arc::new(InMemoryDataset {
        samples,
        classes: (0..4).map(|c| c.to_string()).collect(),
        split: Split::Train,
    });
    for c in [
        cfg(3),
        LoaderConfig { imgsz: 192, u8_images: true, ..cfg(3) },
        LoaderConfig { augment: Some(AugmentConfig { mosaic: 0.0, ..Default::default() }), ..cfg(2) },
        LoaderConfig {
            epochs: 0,
            augment: Some(AugmentConfig { mosaic: 0.0, mixup: 1.0, ..Default::default() }),
            ..cfg(2)
        },
        LoaderConfig { augment: None, shuffle: false, ..cfg(2) },
    ] {
        let plain = DataLoader::new(ds.clone(), c.clone()).unwrap();
        let cached =
            DataLoader::new(ds.clone(), LoaderConfig { cache: CacheMode::Ram, ..c.clone() }).unwrap();
        for epoch in [0, 1, 1] {
            assert_eq!(collect(&plain, epoch), collect(&cached, epoch));
        }
        if c.augment.is_none() {
            let meta = &collect(&cached, 0)[0].meta[0];
            assert_eq!((meta.orig_size, meta.ratio), ([200, 120], [64.0 / 200.0, 38.0 / 120.0]));
        }
    }
}

#[test]
fn ram_cache_loads_each_image_once() {
    for cache in [CacheMode::Ram, CacheMode::None] {
        let gets = Arc::new(AtomicUsize::new(0));
        let inner = rect_dataset(10);
        let (inner_c, gets_c) = (inner.clone(), gets.clone());
        let ds: Arc<dyn Dataset> = Arc::new(WrapDs {
            inner,
            on_get: move |i| {
                gets_c.fetch_add(1, Ordering::SeqCst);
                inner_c.get(i)
            },
        });
        let loader = DataLoader::new(ds, LoaderConfig { cache, ..cfg(3) }).unwrap();
        collect(&loader, 0);
        assert!(gets.swap(0, Ordering::SeqCst) >= 10);
        collect(&loader, 1);
        let again = gets.load(Ordering::SeqCst);
        match cache {
            CacheMode::Ram => assert_eq!(again, 0),
            CacheMode::None => assert!(again >= 10),
        }
    }
}

#[test]
fn ram_cache_refuses_what_does_not_fit() {
    let ds: Arc<dyn Dataset> = Arc::new(InMemoryDataset {
        samples: (0..3).map(|k| random_rect_sample(k, 64, 64, 1)).collect(),
        classes: vec!["a".into()],
        split: Split::Train,
    });
    let e = DataLoader::new(ds, LoaderConfig { imgsz: 1 << 20, cache: CacheMode::Ram, ..cfg(1) })
        .err()
        .expect("refused");
    assert!(e.to_string().contains("--cache ram needs"), "{e}");
}

#[test]
fn multi_epoch_reseeding_is_deterministic_across_workers_and_formats() {
    let ds = rect_dataset(19);
    for (u8_images, drop_last, prefetch_batches) in
        [(false, false, 1), (true, false, 0), (true, true, 3), (false, true, 2)]
    {
        let base = LoaderConfig { u8_images, drop_last, prefetch_batches, batch_size: 4, ..cfg(0) };
        let sync_loader = DataLoader::new(ds.clone(), base.clone()).unwrap();
        let ref_epochs: Vec<Vec<Batch>> = (0..4).map(|e| collect(&sync_loader, e)).collect();
        for e in 1..4 {
            assert_ne!(ref_epochs[e], ref_epochs[0]);
        }
        for workers in [1, 2, 4, 8] {
            let loader = DataLoader::new(ds.clone(), LoaderConfig { workers, ..base.clone() }).unwrap();
            for e in [3u32, 1, 0, 2, 1] {
                assert_eq!(collect(&loader, e), ref_epochs[e as usize]);
            }
        }
    }
    let tiny = rect_dataset(2);
    for (workers, batch_size) in [(0, 4), (1, 4), (4, 4), (1, 10_000_000)] {
        let loader = DataLoader::new(
            tiny.clone(),
            LoaderConfig { batch_size, imgsz: 8, u8_images: true, drop_last: true, workers, ..cfg(workers) },
        )
        .unwrap();
        assert!(loader.batches_per_epoch() == 0 && collect(&loader, 0).is_empty());
    }
}

#[test]
fn batch_buffer_pooling_reuses_allocations_and_preserves_outputs() {
    let ds = rect_dataset(16);
    for (workers, u8_images) in [(0, true), (0, false), (2, true), (2, false)] {
        let loader = DataLoader::new(
            ds.clone(),
            LoaderConfig {
                batch_size: 4,
                imgsz: 32,
                workers,
                u8_images,
                shuffle: false,
                augment: None,
                prefetch_batches: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut seen = std::collections::HashSet::new();
        let mut reuses = 0usize;
        let ptr_of =
            |b: &Batch| if u8_images { b.images_u8.as_ptr() as usize } else { b.images.as_ptr() as usize };
        let epoch0 = loader.epoch(0);
        let recycler = epoch0.recycler();
        let mut first_epoch = Vec::new();
        for batch in epoch0 {
            let mut b = batch.unwrap();
            reuses += usize::from(!seen.insert(ptr_of(&b)));
            first_epoch.push(b.clone());
            recycler.recycle_batch(&mut b);
            assert!(b.images_u8.is_empty() && b.images.is_empty());
        }
        let mut second_epoch = Vec::new();
        for batch in loader.epoch(1) {
            let b = batch.unwrap();
            reuses += usize::from(!seen.insert(ptr_of(&b)));
            second_epoch.push(b.clone());
            recycler.recycle_u8(b.images_u8);
            recycler.recycle_f32(b.images);
            let _literal = Batch {
                images: Vec::new(),
                images_u8: Vec::new(),
                shape: b.shape,
                targets: b.targets,
                target_weights: b.target_weights,
                meta: b.meta,
                vfm_target: None,
                vfm_mask: None,
                vfm_shape: None,
                vfm_p4_target: None,
                vfm_p4_mask: None,
                vfm_p4_shape: None,
            };
        }
        assert_eq!(first_epoch, second_epoch, "workers={workers} u8={u8_images}");
        assert!(reuses >= 4, "reuses={reuses}");
    }
}

#[test]
fn multi_scale_bounds_and_determinism() {
    assert_eq!(multi_scale_bounds(640, 0.0), (640, 640));
    assert_eq!(multi_scale_bounds(640, 0.5), (320, 960));
    assert_eq!(multi_scale_bounds(640, 0.25), (480, 800));
    assert_eq!(multi_scale_bounds(64, 0.5), (64, 96));
    assert_eq!(multi_scale_bounds(32, 0.5), (64, 64));
    assert_eq!(multi_scale_bounds(48, 0.0), (48, 48));

    // Zero multi_scale always returns imgsz untouched (even non-multiple of 32).
    for b in 0..10 {
        assert_eq!(multi_scale_imgsz(50, 0.0, 9, 2, b), 50);
    }

    // Positive multi_scale returns deterministic multiples of 32 within [lo, hi], >= 64, varying across batches/epochs.
    let mut seen_e0 = std::collections::BTreeSet::new();
    let mut seq_e0 = Vec::new();
    let mut seq_e1 = Vec::new();
    for b in 0..32 {
        let s0 = multi_scale_imgsz(640, 0.5, 42, 0, b);
        let s0_again = multi_scale_imgsz(640, 0.5, 42, 0, b);
        let s1 = multi_scale_imgsz(640, 0.5, 42, 1, b);
        assert_eq!(s0, s0_again);
        for s in [s0, s1] {
            assert!(s >= 64 && s.is_multiple_of(32) && (320..=960).contains(&s), "bad scale {s}");
        }
        seen_e0.insert(s0);
        seq_e0.push(s0);
        seq_e1.push(s1);
    }
    assert!(seen_e0.len() >= 6, "expected diverse scales, got {seen_e0:?}");
    assert_ne!(seq_e0, seq_e1);
}

#[test]
fn multi_scale_loader_determinism_boxes_pooling_and_ram_cache() {
    let ds = rect_dataset(28);
    for u8_images in [true, false] {
        let base = LoaderConfig {
            batch_size: 4,
            imgsz: 128,
            workers: 0,
            seed: 17,
            multi_scale: 0.5,
            u8_images,
            augment: Some(AugmentConfig {
                copy_paste: 0.3,
                blur_prob: 0.2,
                gray_prob: 0.2,
                erasing_prob: 0.2,
                ..Default::default()
            }),
            ..Default::default()
        };
        let sync_loader = DataLoader::new(ds.clone(), base.clone()).unwrap();
        let ref_e0 = collect(&sync_loader, 0);
        assert_eq!(ref_e0.len(), 7);

        // Verify per-batch scales match multi_scale_imgsz, buffer lengths match, boxes are valid normalised [0, 1],
        // and multiple distinct scales are produced.
        let mut distinct_scales = std::collections::BTreeSet::new();
        for (b_idx, batch) in ref_e0.iter().enumerate() {
            let want_s = multi_scale_imgsz(128, 0.5, 17, 0, b_idx) as usize;
            assert!(want_s >= 64 && want_s.is_multiple_of(32) && (64..=192).contains(&want_s));
            assert_eq!(batch.shape, [4, 3, want_s, want_s]);
            let expected_elems = 4 * 3 * want_s * want_s;
            if u8_images {
                assert_eq!((batch.images_u8.len(), batch.images.len()), (expected_elems, 0));
            } else {
                assert_eq!((batch.images.len(), batch.images_u8.len()), (expected_elems, 0));
            }
            for t in &batch.targets {
                assert!((0.0..4.0).contains(&t[0]));
                assert!(t[2..].iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)), "bad box {t:?}");
            }
            distinct_scales.insert(want_s);
        }
        assert!(distinct_scales.len() >= 2, "expected varying batch scales, got {distinct_scales:?}");

        // Bit-exact across worker counts (0, 1, 2, 4).
        for workers in [1, 2, 4] {
            let l = DataLoader::new(ds.clone(), LoaderConfig { workers, ..base.clone() }).unwrap();
            assert_eq!(collect(&l, 0), ref_e0, "workers={workers} u8={u8_images}");
        }

        // BatchRecycler reuses buffers across varying multi-scale resolutions cleanly without reallocation.
        let pooled_loader =
            DataLoader::new(ds.clone(), LoaderConfig { workers: 2, prefetch_batches: 1, ..base.clone() })
                .unwrap();
        let recycler = pooled_loader.recycler();
        let mut seen_ptrs = std::collections::HashSet::new();
        let mut reuses = 0usize;
        for epoch in 0..2u32 {
            for batch in pooled_loader.epoch(epoch) {
                let mut b = batch.unwrap();
                let ptr = if u8_images { b.images_u8.as_ptr() as usize } else { b.images.as_ptr() as usize };
                reuses += usize::from(!seen_ptrs.insert(ptr));
                recycler.recycle_batch(&mut b);
            }
        }
        assert!(reuses >= 6, "expected multi-scale buffer reuse, got {reuses}");
    }

    // Multi-scale with validation / letterbox-only keeps unmap_xyxy accurate AND works cleanly with CacheMode::Ram.
    for cache in [CacheMode::None, CacheMode::Ram] {
        let loader = DataLoader::new(
            ds.clone(),
            LoaderConfig {
                batch_size: 4,
                imgsz: 128,
                workers: 2,
                shuffle: false,
                seed: 23,
                augment: None,
                multi_scale: 0.5,
                cache,
                ..Default::default()
            },
        )
        .unwrap();
        for (b_idx, batch) in loader.epoch(0).enumerate() {
            let b = batch.unwrap();
            let s = multi_scale_imgsz(128, 0.5, 23, 0, b_idx);
            assert_eq!(b.shape[2..], [s as usize, s as usize]);
            for (k, m) in b.meta.iter().enumerate() {
                let src = ds.get(m.index).unwrap();
                let rows: Vec<_> = b.targets.iter().filter(|t| t[0] as usize == k).collect();
                assert_eq!(rows.len(), src.boxes.len());
                for (t, sb) in rows.iter().zip(&src.boxes) {
                    let back = m.unmap_xyxy(BBox::new(t[1] as u32, t[2], t[3], t[4], t[5]).pixel_xyxy(s, s));
                    let want = sb.pixel_xyxy(src.image.width, src.image.height);
                    assert!(
                        back.iter().zip(want).all(|(a, w)| (a - w).abs() < 1.5),
                        "cache={cache:?} s={s} {back:?} vs {want:?}"
                    );
                }
            }
        }
    }

    // CacheMode::Ram with multi_scale > 0 matches CacheMode::None bit-for-bit even on tiny odd-aspect images (13x6).
    let tiny_ds: Arc<dyn Dataset> = Arc::new(InMemoryDataset {
        samples: (0..4)
            .map(|k| Sample {
                image: folo_data::Image {
                    width: 13,
                    height: 6,
                    data: (0..13 * 6 * 3).map(|i| ((i * 31 + k * 17) & 0xff) as u8).collect(),
                },
                boxes: vec![BBox::new((k % 2) as u32, 0.5, 0.5, 0.4, 0.4)],
                weights: None,
            })
            .collect(),
        classes: ["a", "b"].map(String::from).into(),
        split: Split::Train,
    });
    let ms_none = DataLoader::new(
        tiny_ds.clone(),
        LoaderConfig {
            batch_size: 2,
            imgsz: 128,
            workers: 0,
            shuffle: false,
            seed: 5,
            augment: None,
            multi_scale: 0.5,
            cache: CacheMode::None,
            ..Default::default()
        },
    )
    .unwrap();
    let ms_ram = DataLoader::new(
        tiny_ds,
        LoaderConfig {
            batch_size: 2,
            imgsz: 128,
            workers: 0,
            shuffle: false,
            seed: 5,
            augment: None,
            multi_scale: 0.5,
            cache: CacheMode::Ram,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(collect(&ms_none, 0), collect(&ms_ram, 0));

    // multi_scale == 0.0 matches default fixed-size loader bit-for-bit.
    let fixed_a = DataLoader::new(ds.clone(), cfg(2)).unwrap();
    let fixed_b = DataLoader::new(ds, LoaderConfig { multi_scale: 0.0, ..cfg(2) }).unwrap();
    assert_eq!(collect(&fixed_a, 0), collect(&fixed_b, 0));
}

#[test]
fn rect_loader_geometry_augments_determinism_cache_and_validation() {
    let specs: [(u64, u32, u32, usize); 6] = [
        (10, 1280, 720, 4),
        (11, 640, 640, 3),
        (12, 400, 800, 3),
        (13, 1280, 400, 3),
        (14, 100, 50, 2),
        (15, 333, 211, 3),
    ];
    let ds: Arc<dyn Dataset> = Arc::new(InMemoryDataset {
        samples: specs.into_iter().map(|(s, w, h, n)| random_rect_sample(s, w, h, n)).collect(),
        classes: ["a", "b", "c", "d"].map(String::from).into(),
        split: Split::Train,
    });

    // 1. Exact 512x288 validation geometry + unmap_xyxy across aspect ratios + PAD_VALUE bars.
    let mut vcfg = LoaderConfig::val(6, 512);
    vcfg.workers = 2;
    let vloader = DataLoader::new_rect(ds.clone(), vcfg, [512, 288]).unwrap();
    assert_eq!((vloader.output_size(), vloader.config().imgsz), ([512, 288], 512));
    let vb = vloader.epoch(0).next().unwrap().unwrap();
    assert_eq!(
        (vb.shape, vb.meta[0].pad, vb.meta[1].pad, vb.meta[3].pad),
        ([6, 3, 288, 512], [0.0, 0.0], [112.0, 0.0], [0.0, 64.0])
    );
    assert!((vb.meta[0].ratio[0] - 0.4).abs() < 1e-6 && (vb.meta[1].ratio[0] - 0.45).abs() < 1e-6);
    for (k, m) in vb.meta.iter().enumerate() {
        let src = ds.get(k).unwrap();
        let rows: Vec<_> = vb.targets.iter().filter(|t| t[0] as usize == k).collect();
        assert_eq!(rows.len(), src.boxes.len());
        for (t, sb) in rows.iter().zip(&src.boxes) {
            let back = m.unmap_xyxy(BBox::new(t[1] as u32, t[2], t[3], t[4], t[5]).pixel_xyxy(512, 288));
            assert!(
                back.iter()
                    .zip(sb.pixel_xyxy(src.image.width, src.image.height))
                    .all(|(a, w)| (a - w).abs() < 1e-3)
            );
        }
    }
    let bar_ds: Arc<dyn Dataset> = Arc::new(InMemoryDataset {
        samples: vec![Sample {
            image: Image::new(640, 640, [20, 200, 40]),
            boxes: vec![BBox::new(0, 0.5, 0.5, 0.25, 0.25)],
            weights: None,
        }],
        classes: vec!["obj".into()],
        split: Split::Val,
    });
    let mut bcfg = LoaderConfig::val(1, 512);
    bcfg.u8_images = true;
    bcfg.workers = 0;
    let bb = DataLoader::new_rect(bar_ds, bcfg, [512, 288]).unwrap().epoch(0).next().unwrap().unwrap();
    let plane = 288 * 512;
    assert_eq!([bb.images_u8[0], bb.images_u8[plane], bb.images_u8[2 * plane]], [PAD_VALUE; 3]);
    let mid = 144 * 512 + 256;
    assert_eq!([bb.images_u8[mid], bb.images_u8[plane + mid], bb.images_u8[2 * plane + mid]], [20, 200, 40]);

    // 2. Rectangular training augmentations (landscape + portrait) keep boxes on pixels.
    let perm =
        |c: AugmentConfig| AugmentConfig { min_box_px: 0.0, min_area_ratio: 0.0, max_aspect: 1e9, ..c };
    for size in [[256u32, 144u32], [144, 256]] {
        let val =
            TrainTransform::val(size[0]).apply_dataset_rect(size, ds.as_ref(), 1, &mut Rng::new(0)).unwrap();
        let none = TrainTransform::train(size[0], AugmentConfig::none(), 0, 0)
            .apply_dataset_rect(size, ds.as_ref(), 1, &mut Rng::new(0))
            .unwrap();
        assert_eq!(
            ([val.sample.image.width, val.sample.image.height], &val.sample, val.letterbox),
            (size, &none.sample, none.letterbox)
        );
        for flip in [
            AugmentConfig { fliplr: 1.0, ..AugmentConfig::none() },
            AugmentConfig { flipud: 1.0, ..AugmentConfig::none() },
            AugmentConfig { fliplr: 1.0, flipud: 1.0, ..AugmentConfig::none() },
        ] {
            let tf = TrainTransform::train(size[0], flip, 0, 0);
            for i in 0..ds.len() {
                assert_consistent(
                    &tf.apply_dataset_rect(size, ds.as_ref(), i, &mut Rng::new(i as u64 + 7)).unwrap().sample,
                    1.5,
                    0.9,
                    "flip",
                );
            }
        }
        let tf = TrainTransform::train(
            size[0],
            perm(AugmentConfig {
                mosaic: 1.0,
                copy_paste: 0.5,
                mixup: 0.0,
                hsv: [0.0; 3],
                fliplr: 0.5,
                flipud: 0.5,
                scale: 0.4,
                translate: 0.15,
                degrees: 10.0,
                shear: 3.0,
                erasing_prob: 0.0,
                ..AugmentConfig::default()
            }),
            0,
            0,
        );
        for seed in 0..6u64 {
            assert_consistent(
                &tf.apply_dataset_rect(size, ds.as_ref(), (seed as usize) % ds.len(), &mut Rng::new(seed))
                    .unwrap()
                    .sample,
                2.0,
                0.35,
                "full",
            );
        }
    }

    // 3. Worker determinism, RAM cache parity, u8 parity, square delegation & config validation.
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
    let mk = |workers, u8_images, cache| LoaderConfig {
        batch_size: 3,
        imgsz: 640,
        workers,
        shuffle: true,
        seed: 77,
        augment: Some(full_aug),
        epochs: 10,
        u8_images,
        cache,
        ..LoaderConfig::default()
    };
    let ref_f32 = collect(&DataLoader::new_rect(ds.clone(), mk(0, false, CacheMode::None), size).unwrap(), 0);
    assert_eq!(ref_f32[0].shape, [3, 3, 96, 160]);
    for w in [1, 2, 4] {
        assert_eq!(
            collect(&DataLoader::new_rect(ds.clone(), mk(w, false, CacheMode::None), size).unwrap(), 0),
            ref_f32
        );
    }
    let ram = DataLoader::new_rect(ds.clone(), mk(2, false, CacheMode::Ram), size).unwrap();
    assert_eq!(collect(&ram, 0), ref_f32);
    assert_eq!(
        collect(&ram, 1),
        collect(&DataLoader::new_rect(ds.clone(), mk(0, false, CacheMode::None), size).unwrap(), 1)
    );
    assert!(ram_cache_bytes_rect(ds.as_ref(), size) < folo_data::ram_cache_bytes(ds.as_ref(), size[0]));
    let ref_u8 = collect(&DataLoader::new_rect(ds.clone(), mk(0, true, CacheMode::None), size).unwrap(), 0);
    assert_eq!(
        collect(&DataLoader::new_rect(ds.clone(), mk(3, true, CacheMode::Ram), size).unwrap(), 0),
        ref_u8
    );
    assert_eq!(ref_f32.len(), ref_u8.len());
    for (bf, bu) in ref_f32.iter().zip(&ref_u8) {
        assert_eq!((bf.images.len(), &bf.targets, &bf.meta), (bu.images_u8.len(), &bu.targets, &bu.meta));
        assert!(
            bf.images.iter().zip(&bu.images_u8).all(|(&f, &u)| f.to_bits() == (u as f32 / 255.0).to_bits())
        );
    }

    let sq_cfg = LoaderConfig {
        batch_size: 2,
        imgsz: 64,
        workers: 2,
        seed: 9,
        multi_scale: 0.25,
        ..LoaderConfig::default()
    };
    assert_eq!(
        collect(&DataLoader::new_rect(ds.clone(), sq_cfg.clone(), [64, 64]).unwrap(), 0),
        collect(&DataLoader::new(ds.clone(), sq_cfg.clone()).unwrap(), 0)
    );
    assert!(DataLoader::new_rect(ds.clone(), sq_cfg, [128, 64]).is_err());
    assert!(DataLoader::new_rect(ds.clone(), LoaderConfig::val(2, 64), [64, 4]).is_err());
    assert!(DataLoader::new_rect(ds.clone(), LoaderConfig::val(2, 64), [4, 64]).is_err());
    assert!(
        DataLoader::new_rect(
            ds.clone(),
            LoaderConfig { multi_scale: f32::NAN, ..LoaderConfig::val(2, 64) },
            [128, 64]
        )
        .is_err()
    );
    for s in [[0, 8], [8, 0], [0, 0]] {
        assert_eq!(ram_cache_bytes_rect(ds.as_ref(), s), u64::MAX);
    }
    assert!(DataLoader::new_rect(ds, LoaderConfig::val(1, 64), [u32::MAX, 8]).is_err());
}

#[test]
fn multi_scale_interval_batches_hold_resolution_across_workers() {
    let ds = rect_dataset(36);
    let base = LoaderConfig {
        batch_size: 3,
        imgsz: 128,
        workers: 0,
        seed: 42,
        multi_scale: 0.5,
        multi_scale_interval: 4,
        ..Default::default()
    };
    let ref_e0 = collect(&DataLoader::new(ds.clone(), base.clone()).unwrap(), 0);
    assert_eq!(ref_e0.len(), 12);
    for (b_idx, batch) in ref_e0.iter().enumerate() {
        let want = multi_scale_imgsz_at(128, 0.5, 4, 42, 0, b_idx) as usize;
        assert_eq!(batch.shape, [3, 3, want, want]);
    }
    for block in ref_e0.as_chunks::<4>().0 {
        assert!(block.iter().all(|b| b.shape[2..] == block[0].shape[2..]));
    }
    let distinct: std::collections::BTreeSet<_> = ref_e0.iter().map(|b| b.shape[2]).collect();
    assert!(distinct.len() >= 2, "expected multiple scale buckets, got {distinct:?}");
    for workers in [1, 2, 4] {
        let l = DataLoader::new(ds.clone(), LoaderConfig { workers, ..base.clone() }).unwrap();
        assert_eq!(collect(&l, 0), ref_e0, "workers={workers}");
    }
}
