//! DataLoader: determinism across thread counts, shuffling, drop_last, shutdown, failure substitution.

mod common;

use common::loader::{
    assert_unmap_batch_boxes, assert_workers_parity, collect_batches as collect, counting_ds, flaky,
    flat_batches as flat, in_mem_ds, load_batches, loader_cfg, permissive, rect_dataset,
};
use common::*;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{
    AugmentConfig, BBox, Batch, CacheMode, DataError, DataLoader, Dataset, FileDataset, Image, ImageEntry,
    ImageFormat, LoaderConfig, PAD_VALUE, Result, Rng, Sample, Split, TrainTransform, encode,
    multi_scale_bounds, multi_scale_imgsz, multi_scale_imgsz_at, ram_cache_bytes_rect,
};
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn cfg(workers: usize) -> LoaderConfig {
    loader_cfg(
        4,
        64,
        workers,
        3,
        Some(AugmentConfig { degrees: 5.0, mixup: 0.3, ..AugmentConfig::default() }),
    )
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
        assert_eq!(
            [batches[0].shape, batches[1].shape, batches[2].shape],
            [[2, 3, 32, 96], [2, 3, 64, 64], [1, 3, 32, 96]]
        );
        let shard = |workers, rank| {
            make(workers).epoch_shard(0, rank, 2).unwrap().collect::<Result<Vec<_>>>().unwrap()
        };
        assert_eq!((shard(0, 0), shard(0, 1)), (shard(2, 0), shard(2, 1)));
        assert_eq!((shard(2, 0)[1].shape, shard(2, 1)[0].shape), ([1, 3, 96, 32], [2, 3, 32, 96]));
    }
    let cfg = LoaderConfig::val(2, 64);
    for bad in [vec![wide; 4], vec![[65, 64]; 5], vec![[64, 0]; 5]] {
        assert!(DataLoader::new_val_canvases(ds.clone(), cfg.clone(), bad).is_err());
    }
    assert!(DataLoader::new_val_canvases(ds, LoaderConfig { shuffle: true, ..cfg }, sizes).is_err());
}

#[test]
fn image_selected_canvases_decode_once_and_preserve_targets_and_order() {
    let inner = rect_dataset(7);
    let choose = |im: &Image| if im.width > 115 { [96, 32] } else { [32, 64] };
    for workers in [0, 3] {
        for bytes in [true, false] {
            let cfg = LoaderConfig { workers, u8_images: bytes, ..LoaderConfig::val(1, 64) };
            let (wrapped, gets) = counting_ds(inner.clone());
            let loader = DataLoader::new_val_by_image(wrapped, cfg.clone(), choose).unwrap();
            let sizes = (0..inner.len()).map(|i| choose(&inner.get(i).unwrap().image)).collect();
            let reference = DataLoader::new_val_canvases(inner.clone(), cfg.clone(), sizes).unwrap();
            assert_eq!(collect(&loader, 0), collect(&reference, 0));
            assert_eq!(gets.load(Ordering::Relaxed), 7);
            let failing = DataLoader::new_val_by_image(inner.clone(), cfg.clone(), |im| {
                if im.width == 103 { [64, 65] } else { [32, 32] }
            })
            .unwrap();
            assert_eq!(
                failing.epoch(0).map(|b| b.is_ok()).collect::<Vec<_>>(),
                [true, false, true, true, true, true, false]
            );
            let batches = collect(
                &DataLoader::new_val_by_image(flaky(inner.clone(), vec![1]), cfg, choose).unwrap(),
                0,
            );
            assert_eq!((batches[1].meta[0].index, batches[1].shape), (2, [1, 3, 32, 96]));
        }
    }
    assert!(DataLoader::new_val_by_image(inner, LoaderConfig::val(2, 64), choose).is_err());
}

#[test]
fn disjoint_epoch_shards_keep_the_global_shuffle_and_augmentation_streams() {
    let ds = rect_dataset(17);
    let loader = DataLoader::new(ds.clone(), cfg(0)).unwrap();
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
    let reference = assert_workers_parity(&ds, &cfg(0), &[1, 2, 5], 0);
    assert_eq!((reference.len(), reference.last().unwrap().len()), (6, 3));
    let loader = DataLoader::new(ds, cfg(3)).unwrap();
    let e1 = collect(&loader, 1);
    assert!(e1 != reference && collect(&loader, 1) == e1);
    let mut seen: Vec<usize> = e1.iter().flat_map(|b| b.meta.iter().map(|m| m.index)).collect();
    seen.sort();
    assert_eq!(seen, (0..23).collect::<Vec<_>>());
}

#[test]
fn batch_layout() {
    let ds = rect_dataset(8);
    let loader =
        DataLoader::new(ds.clone(), LoaderConfig { augment: None, shuffle: false, ..cfg(2) }).unwrap();
    let b = loader.epoch(0).next().unwrap().unwrap();
    assert_eq!((b.shape, b.images.len()), ([4, 3, 64, 64], 4 * 3 * 64 * 64));
    assert!(b.images.iter().all(|v| (0.0..=1.0).contains(v)));
    assert!(
        b.targets
            .iter()
            .all(|t| (0.0..4.0).contains(&t[0]) && t[2..].iter().all(|v| (0.0..=1.0).contains(v)))
    );
    for (k, m) in b.meta.iter().enumerate() {
        let src = ds.get(k).unwrap();
        assert_eq!((m.index, m.orig_size), (k, [src.image.width, src.image.height]));
    }
    assert_unmap_batch_boxes(&b, ds.as_ref(), 64, 64, 1e-3);
    assert!(
        [b.images[0], b.images[64 * 64], b.images[2 * 64 * 64]]
            .iter()
            .all(|v| (v - 114.0 / 255.0).abs() < 1e-6)
    );
}

#[test]
fn drop_last_and_no_shuffle() {
    let ds = rect_dataset(10);
    let loader =
        DataLoader::new(ds.clone(), LoaderConfig { drop_last: true, shuffle: false, ..cfg(2) }).unwrap();
    assert_eq!(loader.batches_per_epoch(), 2);
    let batches = collect(&loader, 0);
    assert_eq!(batches.len(), 2);
    assert_eq!(
        batches.iter().flat_map(|b| b.meta.iter().map(|m| m.index)).collect::<Vec<_>>(),
        (0..8).collect::<Vec<_>>()
    );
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
    assert_eq!(load_batches(&ds, cfg(4), 0), ba);
    assert_eq!(
        a.failures().iter().map(|i| i.path.display().to_string()).collect::<Vec<_>>(),
        ["#3", "#4", "#9"]
    );

    let batches = load_batches(&ds, LoaderConfig { augment: None, shuffle: false, ..cfg(3) }, 0);
    let used: Vec<usize> = batches.iter().flat_map(|b| b.meta.iter().map(|m| m.index)).collect();
    assert_eq!((used, batches[0].meta[3].orig_size), (vec![0, 1, 2, 5, 5, 5, 6, 7, 8, 10, 10, 11], [90, 70]));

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
    assert!(collect(&loader, 7).iter().all(is_mosaic) && collect(&loader, 8).iter().all(|b| !is_mosaic(b)));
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
    assert!(DataLoader::new(in_mem_ds(vec![], &[], Split::Val), cfg(1)).is_err());
}

#[test]
fn ram_cache_gives_the_uncached_batches() {
    let sizes = [(200, 120), (50, 90), (64, 64), (130, 31), (33, 200)];
    let ds = in_mem_ds(
        (0..11).map(|k| random_rect_sample(k as u64, sizes[k % 5].0, sizes[k % 5].1, 4)).collect(),
        &["0", "1", "2", "3"],
        Split::Train,
    );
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
        let (ds, gets) = counting_ds(rect_dataset(10));
        let loader = DataLoader::new(ds, LoaderConfig { cache, ..cfg(3) }).unwrap();
        collect(&loader, 0);
        assert!(gets.swap(0, Ordering::SeqCst) >= 10);
        collect(&loader, 1);
        let again = gets.load(Ordering::SeqCst);
        assert!(if cache == CacheMode::Ram { again == 0 } else { again >= 10 }, "{cache:?}: {again}");
    }
}

#[test]
fn ram_cache_refuses_what_does_not_fit() {
    let ds = in_mem_ds((0..3).map(|k| random_rect_sample(k, 64, 64, 1)).collect(), &["a"], Split::Train);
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
                u8_images,
                shuffle: false,
                prefetch_batches: 1,
                ..loader_cfg(4, 32, workers, 0, None)
            },
        )
        .unwrap();
        let (mut seen, mut reuses) = (std::collections::HashSet::new(), 0usize);
        let ptr_of =
            |b: &Batch| if u8_images { b.images_u8.as_ptr() as usize } else { b.images.as_ptr() as usize };
        let epoch0 = loader.epoch(0);
        let recycler = epoch0.recycler();
        let mut run = |it: folo_data::EpochIter, recycle_batch: bool| -> Vec<Batch> {
            it.map(|batch| {
                let mut b = batch.unwrap();
                reuses += usize::from(!seen.insert(ptr_of(&b)));
                let snap = b.clone();
                if recycle_batch {
                    recycler.recycle_batch(&mut b);
                    assert!(b.images_u8.is_empty() && b.images.is_empty());
                } else {
                    recycler.recycle_u8(b.images_u8);
                    recycler.recycle_f32(b.images);
                    let _ = Batch {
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
                        vfm_p3_target: None,
                        vfm_p3_mask: None,
                        vfm_p3_shape: None,
                    };
                }
                snap
            })
            .collect()
        };
        let (first_epoch, second_epoch) = (run(epoch0, true), run(loader.epoch(1), false));
        assert_eq!(first_epoch, second_epoch, "workers={workers} u8={u8_images}");
        assert!(reuses >= 4, "reuses={reuses}");
    }
}

#[test]
fn multi_scale_bounds_and_determinism() {
    for ((s, ms), want) in [
        ((640, 0.0), (640, 640)),
        ((640, 0.5), (320, 960)),
        ((640, 0.25), (480, 800)),
        ((64, 0.5), (64, 96)),
        ((32, 0.5), (64, 64)),
        ((48, 0.0), (48, 48)),
    ] {
        assert_eq!(multi_scale_bounds(s, ms), want);
    }
    for b in 0..10 {
        assert_eq!(multi_scale_imgsz(50, 0.0, 9, 2, b), 50);
    }
    let (mut seen_e0, mut seq_e0, mut seq_e1) = (std::collections::BTreeSet::new(), Vec::new(), Vec::new());
    for b in 0..32 {
        let (s0, s1) = (multi_scale_imgsz(640, 0.5, 42, 0, b), multi_scale_imgsz(640, 0.5, 42, 1, b));
        assert_eq!(s0, multi_scale_imgsz(640, 0.5, 42, 0, b));
        assert!([s0, s1].into_iter().all(|s| s >= 64 && s.is_multiple_of(32) && (320..=960).contains(&s)));
        seen_e0.insert(s0);
        seq_e0.push(s0);
        seq_e1.push(s1);
    }
    assert!(seen_e0.len() >= 6 && seq_e0 != seq_e1);
}

#[test]
fn multi_scale_loader_determinism_boxes_pooling_and_ram_cache() {
    let ds = rect_dataset(28);
    let aug = Some(AugmentConfig {
        copy_paste: 0.3,
        blur_prob: 0.2,
        gray_prob: 0.2,
        erasing_prob: 0.2,
        ..Default::default()
    });
    for u8_images in [true, false] {
        let base = LoaderConfig { multi_scale: 0.5, u8_images, ..loader_cfg(4, 128, 0, 17, aug) };
        let ref_e0 = assert_workers_parity(&ds, &base, &[1, 2, 4], 0);
        assert_eq!(ref_e0.len(), 7);
        let mut distinct_scales = std::collections::BTreeSet::new();
        for (b_idx, batch) in ref_e0.iter().enumerate() {
            let want_s = multi_scale_imgsz(128, 0.5, 17, 0, b_idx) as usize;
            assert!(want_s >= 64 && want_s.is_multiple_of(32) && (64..=192).contains(&want_s));
            assert_eq!(batch.shape, [4, 3, want_s, want_s]);
            let expected_elems = 4 * 3 * want_s * want_s;
            let got_lens = (batch.images_u8.len(), batch.images.len());
            assert_eq!(got_lens, if u8_images { (expected_elems, 0) } else { (0, expected_elems) });
            assert!(batch.targets.iter().all(|t| (0.0..4.0).contains(&t[0])
                && t[2..].iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))));
            distinct_scales.insert(want_s);
        }
        assert!(distinct_scales.len() >= 2, "expected varying batch scales, got {distinct_scales:?}");

        let pooled_loader =
            DataLoader::new(ds.clone(), LoaderConfig { workers: 2, prefetch_batches: 1, ..base }).unwrap();
        let recycler = pooled_loader.recycler();
        let (mut seen_ptrs, mut reuses) = (std::collections::HashSet::new(), 0usize);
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

    for cache in [CacheMode::None, CacheMode::Ram] {
        let ms_val =
            LoaderConfig { shuffle: false, multi_scale: 0.5, cache, ..loader_cfg(4, 128, 2, 23, None) };
        for (b_idx, b) in load_batches(&ds, ms_val, 0).iter().enumerate() {
            let s = multi_scale_imgsz(128, 0.5, 23, 0, b_idx);
            assert_eq!(b.shape[2..], [s as usize, s as usize]);
            assert_unmap_batch_boxes(b, ds.as_ref(), s, s, 1.5);
        }
    }

    let tiny_ds = in_mem_ds(
        (0..4)
            .map(|k| {
                sample(
                    Image {
                        width: 13,
                        height: 6,
                        data: (0..13 * 6 * 3).map(|i| ((i * 31 + k * 17) & 0xff) as u8).collect(),
                    },
                    vec![BBox::new((k % 2) as u32, 0.5, 0.5, 0.4, 0.4)],
                )
            })
            .collect(),
        &["a", "b"],
        Split::Train,
    );
    let ms_cfg = LoaderConfig { shuffle: false, multi_scale: 0.5, ..loader_cfg(2, 128, 0, 5, None) };
    assert_eq!(
        load_batches(&tiny_ds, ms_cfg.clone(), 0),
        load_batches(&tiny_ds, LoaderConfig { cache: CacheMode::Ram, ..ms_cfg }, 0)
    );
    assert_eq!(
        load_batches(&ds, cfg(2), 0),
        load_batches(&ds, LoaderConfig { multi_scale: 0.0, ..cfg(2) }, 0)
    );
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
    let ds = in_mem_ds(
        specs.into_iter().map(|(s, w, h, n)| random_rect_sample(s, w, h, n)).collect(),
        &["a", "b", "c", "d"],
        Split::Train,
    );

    let vloader = DataLoader::new_rect(
        ds.clone(),
        LoaderConfig { workers: 2, ..LoaderConfig::val(6, 512) },
        [512, 288],
    )
    .unwrap();
    assert_eq!((vloader.output_size(), vloader.config().imgsz), ([512, 288], 512));
    let vb = vloader.epoch(0).next().unwrap().unwrap();
    assert_eq!(
        (vb.shape, vb.meta[0].pad, vb.meta[1].pad, vb.meta[3].pad),
        ([6, 3, 288, 512], [0.0, 0.0], [112.0, 0.0], [0.0, 64.0])
    );
    assert!((vb.meta[0].ratio[0] - 0.4).abs() < 1e-6 && (vb.meta[1].ratio[0] - 0.45).abs() < 1e-6);
    assert!(vb.meta.iter().enumerate().all(|(k, m)| m.index == k));
    assert_unmap_batch_boxes(&vb, ds.as_ref(), 512, 288, 1e-3);

    let bar_ds = in_mem_ds(
        vec![sample(Image::new(640, 640, [20, 200, 40]), vec![BBox::new(0, 0.5, 0.5, 0.25, 0.25)])],
        &["obj"],
        Split::Val,
    );
    let bcfg = LoaderConfig { u8_images: true, workers: 0, ..LoaderConfig::val(1, 512) };
    let bb = DataLoader::new_rect(bar_ds, bcfg, [512, 288]).unwrap().epoch(0).next().unwrap().unwrap();
    let (plane, mid) = (288 * 512, 144 * 512 + 256);
    assert_eq!([bb.images_u8[0], bb.images_u8[plane], bb.images_u8[2 * plane]], [PAD_VALUE; 3]);
    assert_eq!([bb.images_u8[mid], bb.images_u8[plane + mid], bb.images_u8[2 * plane + mid]], [20, 200, 40]);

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
            permissive(AugmentConfig {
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
        epochs: 10,
        u8_images,
        cache,
        ..loader_cfg(3, 640, workers, 77, Some(full_aug))
    };
    let rect_epoch = |w, u8_im, cache, ep| {
        collect(&DataLoader::new_rect(ds.clone(), mk(w, u8_im, cache), size).unwrap(), ep)
    };
    let ref_f32 = rect_epoch(0, false, CacheMode::None, 0);
    assert_eq!(ref_f32[0].shape, [3, 3, 96, 160]);
    for w in [1, 2, 4] {
        assert_eq!(rect_epoch(w, false, CacheMode::None, 0), ref_f32);
    }
    let ram = DataLoader::new_rect(ds.clone(), mk(2, false, CacheMode::Ram), size).unwrap();
    assert_eq!(
        (collect(&ram, 0), collect(&ram, 1)),
        (ref_f32.clone(), rect_epoch(0, false, CacheMode::None, 1))
    );
    assert!(ram_cache_bytes_rect(ds.as_ref(), size) < folo_data::ram_cache_bytes(ds.as_ref(), size[0]));
    let ref_u8 = rect_epoch(0, true, CacheMode::None, 0);
    assert_eq!(rect_epoch(3, true, CacheMode::Ram, 0), ref_u8);
    assert_eq!(ref_f32.len(), ref_u8.len());
    for (bf, bu) in ref_f32.iter().zip(&ref_u8) {
        assert_eq!((bf.images.len(), &bf.targets, &bf.meta), (bu.images_u8.len(), &bu.targets, &bu.meta));
        let want_f32: Vec<f32> = bu.images_u8.iter().map(|&u| u as f32 / 255.0).collect();
        assert_f32_bits_eq(&bf.images, &want_f32, "u8 vs f32 rect");
    }

    let sq_cfg =
        LoaderConfig { multi_scale: 0.25, ..loader_cfg(2, 64, 2, 9, Some(AugmentConfig::default())) };
    assert_eq!(
        collect(&DataLoader::new_rect(ds.clone(), sq_cfg.clone(), [64, 64]).unwrap(), 0),
        load_batches(&ds, sq_cfg.clone(), 0)
    );
    for (c, sz) in [
        (sq_cfg, [128, 64]),
        (LoaderConfig::val(2, 64), [64, 4]),
        (LoaderConfig::val(2, 64), [4, 64]),
        (LoaderConfig { multi_scale: f32::NAN, ..LoaderConfig::val(2, 64) }, [128, 64]),
        (LoaderConfig::val(1, 64), [u32::MAX, 8]),
    ] {
        assert!(DataLoader::new_rect(ds.clone(), c, sz).is_err());
    }
    for s in [[0, 8], [8, 0], [0, 0]] {
        assert_eq!(ram_cache_bytes_rect(ds.as_ref(), s), u64::MAX);
    }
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
    let ref_e0 = assert_workers_parity(&ds, &base, &[1, 2, 4], 0);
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
}

/// A JPEG's pixels stay encoded until a sample shows them, which must not show: the batches (and the images
/// reported as unreadable) are those of a dataset that only hands out decoded images.
#[test]
fn deferred_jpegs_give_the_batches_of_decoded_images() {
    let dir = TempDir::new("deferred-jpeg");
    let jpeg = |seed: u32, w: u32, h: u32| {
        let mut img = Image::new(w, h, [0; 3]);
        for (i, v) in img.data.iter_mut().enumerate() {
            let (x, y) = ((i / 3) as u32 % w, (i / 3) as u32 / w);
            *v = ((x * (3 + seed) + y * 5 + (i as u32 % 3) * 70) ^ (x * y / 7)) as u8;
        }
        encode(&img, ImageFormat::Jpeg(92)).unwrap()
    };
    let mut garbled = jpeg(9, 120, 80);
    let middle = garbled.len() * 2 / 3;
    garbled[middle..middle + 40].iter_mut().for_each(|b| *b = b.wrapping_mul(7) & 0x7F);
    let cut = jpeg(8, 100, 60)[..900].to_vec();
    let changed = jpeg(11, 300, 200);
    let png = encode(&Image::new(70, 50, [200, 30, 90]), ImageFormat::Png).unwrap();
    let files: Vec<(&str, Vec<u8>)> = vec![
        ("a.jpg", jpeg(1, 150, 90)),
        ("b.jpg", jpeg(2, 64, 64)),
        ("c.jpg", jpeg(3, 300, 200)),
        ("d.jpg", with_exif_orientation(&jpeg(4, 90, 140), 6, true)),
        ("e.jpg", include_bytes!("fixtures/jpeg/s420.jpg").to_vec()),
        ("f.jpg", include_bytes!("fixtures/jpeg/s422.jpg").to_vec()),
        ("g.jpg", include_bytes!("fixtures/jpeg/progressive420.jpg").to_vec()),
        ("h.jpg", garbled),
        ("i.jpg", cut),
        ("j.jpg", b"\xFF\xD8\xFF\xE0 not a photo".to_vec()),
        ("k.png", png),
    ];
    let entries = files.iter().enumerate().map(|(i, (name, bytes))| {
        write(&dir.join(name), bytes);
        let boxes = [BBox::new(0, 0.4, 0.5, 0.5, 0.6), BBox::new(1, 0.7, 0.6, 0.3, 0.4)];
        ImageEntry {
            image: dir.join(name),
            label: None,
            size: None,
            boxes: boxes[..i % 3].to_vec(),
            weights: None,
        }
    });
    let on_disk: Arc<dyn Dataset> =
        Arc::new(FileDataset::new(Split::Train, vec!["a".into(), "b".into()], entries.collect()));
    assert!(on_disk.encoded_image(0).is_some());
    let (decoded, gets) = counting_ds(on_disk.clone());

    let base = AugmentConfig { copy_paste: 0.4, mixup: 0.3, ..AugmentConfig::default() };
    let augments = [
        Some(AugmentConfig { scale_min: Some(0.1), scale_max: Some(2.0), ..base }),
        Some(AugmentConfig { degrees: 12.0, shear: 4.0, ..base }),
        Some(AugmentConfig { mosaic: 0.0, blur_prob: 0.3, gray_prob: 0.3, erasing_prob: 0.5, ..base }),
        None,
    ];
    for (k, augment) in augments.into_iter().enumerate() {
        for (imgsz, multi_scale) in [(64, 0.0), (160, 0.25)] {
            let cfg = |workers| LoaderConfig {
                multi_scale,
                u8_images: k % 2 == 0,
                ..loader_cfg(4, imgsz, workers, k as u64, augment)
            };
            let (reference, deferred) = (
                DataLoader::new(decoded.clone(), cfg(0)).unwrap(),
                DataLoader::new(on_disk.clone(), cfg(3)).unwrap(),
            );
            // Later epochs use what the loader noted about a file, unless the file has changed since.
            for epoch in 0..4 {
                write(&dir.join("c.jpg"), if epoch < 2 { &files[2].1 } else { &changed });
                assert!(collect(&deferred, epoch) == collect(&reference, epoch), "augment {k} at {imgsz}");
            }
            assert_eq!(deferred.failures(), reference_failures(&reference, &on_disk));
        }
    }
    assert!(gets.load(Ordering::Relaxed) > 0);
}

/// `loader`'s failures, with the paths its wrapped dataset does not name.
fn reference_failures(loader: &DataLoader, files: &Arc<dyn Dataset>) -> Vec<folo_data::Issue> {
    let named = |mut issue: folo_data::Issue| {
        let index =
            issue.path.to_str().and_then(|p| p.strip_prefix('#')).and_then(|i| i.parse().ok()).unwrap();
        issue.path = files.image_path(index).unwrap().to_path_buf();
        issue
    };
    loader.failures().into_iter().map(named).collect()
}

/// Files decoded by the `image` crate alone, turned by an EXIF orientation the test states.
struct ImageCrateDataset {
    files: Vec<(Vec<u8>, u8)>,
    boxes: Vec<BBox>,
    classes: Vec<String>,
}

impl Dataset for ImageCrateDataset {
    fn len(&self) -> usize {
        self.files.len()
    }
    fn get(&self, index: usize) -> Result<Sample> {
        let (bytes, orientation) = &self.files[index];
        let mut img = image::load_from_memory(bytes).map_err(|e| DataError::Format(e.to_string()))?;
        img.apply_orientation(image::metadata::Orientation::from_exif(*orientation).unwrap());
        let rgb = img.into_rgb8();
        let image = Image { width: rgb.width(), height: rgb.height(), data: rgb.into_raw() };
        Ok(Sample { image, boxes: self.boxes.clone(), weights: None })
    }
    fn boxes(&self, _index: usize) -> &[BBox] {
        &self.boxes
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
    fn split(&self) -> Split {
        Split::Train
    }
}

/// The same promise against `image::load_from_memory` itself, which shares no code with the loader's decoder: upright
/// photos, and the same substitute for a file that only `image`'s header checks reject.
#[test]
fn deferred_jpegs_give_the_batches_of_the_image_crate() {
    let dir = TempDir::new("image-crate-jpeg");
    let s420 = include_bytes!("fixtures/jpeg/s420.jpg");
    // A DC table no component uses, whose two one-bit codes include the forbidden all-ones one.
    let mut illegal = s420[..2].to_vec();
    illegal.extend([0xFF, 0xC4, 0, 21, 0x03, 2]);
    illegal.extend([0; 15 + 2]);
    illegal.extend_from_slice(&s420[2..]);
    let s422 = include_bytes!("fixtures/jpeg/s422.jpg").to_vec();
    let boxes = vec![BBox::new(0, 0.4, 0.5, 0.5, 0.6)];
    let load = |files: Vec<(Vec<u8>, u8)>, name: &str, cfg: &LoaderConfig| {
        let entries = files.iter().enumerate().map(|(i, (bytes, _))| {
            let image = dir.join(format!("{name}{i}.jpg"));
            write(&image, bytes);
            ImageEntry { image, label: None, size: None, boxes: boxes.clone(), weights: None }
        });
        let on_disk = FileDataset::new(Split::Train, vec!["a".into()], entries.collect());
        let oracle = ImageCrateDataset { files, boxes: boxes.clone(), classes: vec!["a".into()] };
        let deferred = DataLoader::new(Arc::new(on_disk), cfg.clone()).unwrap();
        let reference =
            DataLoader::new(Arc::new(oracle), LoaderConfig { workers: 0, ..cfg.clone() }).unwrap();
        let batches = collect(&deferred, 0);
        assert!(batches == collect(&reference, 0), "{name} with {:?}", cfg.augment);
        assert_eq!(deferred.failures().len(), reference.failures().len(), "{name}");
        (batches, deferred.failures())
    };
    let plain = LoaderConfig { shuffle: false, ..loader_cfg(4, 96, 2, 5, None) };
    let mosaic = LoaderConfig {
        augment: Some(AugmentConfig {
            scale_min: Some(0.1),
            scale_max: Some(2.0),
            ..AugmentConfig::default()
        }),
        ..plain.clone()
    };
    for cfg in [&plain, &mosaic] {
        let turned = (1..=8).map(|o| (with_exif_orientation(&s422, o, o % 2 == 0), o as u8)).collect();
        assert!(load(turned, "turned", cfg).1.is_empty());
        let files = vec![(s420.to_vec(), 1), (illegal.clone(), 1), (s422.clone(), 1)];
        let (batches, failures) = load(files, "illegal", cfg);
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].path, dir.join("illegal1.jpg"));
        if cfg.augment.is_none() {
            assert_eq!(batches[0].meta.iter().map(|m| m.index).collect::<Vec<_>>(), [0, 2, 2]);
        }
    }
}
