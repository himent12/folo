//! DataLoader: determinism across thread counts, shuffling, drop_last, shutdown, failure substitution,
//! validation canvases, multi-scale, rectangular canvases, RAM cache, and deferred JPEGs.

mod common;

use common::loader::{
    WrapDs, assert_ram_parity, assert_unmap_batch_boxes, assert_workers_parity, collect_batches as collect,
    counting_ds, first_batch, flaky, flat_batches as flat, in_mem_ds, load_batches, loader_cfg, rect_dataset,
};
use common::*;
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{
    AugmentConfig, BBox, Batch, CacheMode, DataError, DataLoader, Dataset, FileDataset, Image, ImageFormat,
    LoaderConfig, Result, Split, encode, multi_scale_imgsz, multi_scale_imgsz_at, ram_cache_bytes_rect,
};
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn cfg(workers: usize) -> LoaderConfig {
    loader_cfg(4, 64, workers, 3, Some(AugmentConfig { degrees: 5.0, mixup: 0.3, ..Default::default() }))
}

#[test]
fn validation_canvases_and_image_selected_canvases() {
    let ds = rect_dataset(5);
    let (wide, tall) = ([96, 32], [32, 96]);
    let sizes = vec![wide, wide, tall, wide, wide];
    for bytes in [false, true] {
        let make = |workers| {
            let c = LoaderConfig { workers, u8_images: bytes, ..LoaderConfig::val(2, 64) };
            DataLoader::new_val_canvases(ds.clone(), c, sizes.clone()).unwrap()
        };
        let batches = collect(&make(0), 0);
        assert_eq!(batches, collect(&make(2), 0));
        assert_eq!(
            [batches[0].shape, batches[1].shape, batches[2].shape],
            [[2, 3, 32, 96], [2, 3, 64, 64], [1, 3, 32, 96]]
        );
        let shard = |w, r| make(w).epoch_shard(0, r, 2).unwrap().collect::<Result<Vec<_>>>().unwrap();
        assert_eq!((shard(0, 0), shard(0, 1)), (shard(2, 0), shard(2, 1)));
    }
    let vcfg = LoaderConfig::val(2, 64);
    assert!(DataLoader::new_val_canvases(ds.clone(), vcfg.clone(), vec![wide; 4]).is_err());
    assert!(DataLoader::new_val_canvases(ds, LoaderConfig { shuffle: true, ..vcfg }, sizes).is_err());

    let inner = rect_dataset(7);
    let choose = |im: &Image| if im.width > 115 { [96, 32] } else { [32, 64] };
    let c = LoaderConfig { workers: 2, u8_images: true, ..LoaderConfig::val(1, 64) };
    let (wrapped, gets) = counting_ds(inner.clone());
    let loader = DataLoader::new_val_by_image(wrapped, c.clone(), choose).unwrap();
    let szs = (0..inner.len()).map(|i| choose(&inner.get(i).unwrap().image)).collect();
    let reference = DataLoader::new_val_canvases(inner.clone(), c.clone(), szs).unwrap();
    assert_eq!(collect(&loader, 0), collect(&reference, 0));
    assert_eq!(gets.load(Ordering::Relaxed), 7);
    let fb = collect(&DataLoader::new_val_by_image(flaky(inner.clone(), vec![1]), c, choose).unwrap(), 0);
    assert_eq!((fb[1].meta[0].index, fb[1].shape), (2, [1, 3, 32, 96]));
    assert!(DataLoader::new_val_by_image(inner, LoaderConfig::val(2, 64), choose).is_err());
}

#[test]
fn shards_determinism_layout_drop_last_close_mosaic_and_early_drop() {
    let ds = rect_dataset(17);
    let sync = DataLoader::new(ds.clone(), cfg(0)).unwrap();
    let sharded = DataLoader::new(ds.clone(), cfg(2)).unwrap();
    let bs: Vec<_> =
        (0..3).flat_map(|r| sharded.epoch_shard(0, r, 3).unwrap()).collect::<Result<_>>().unwrap();
    assert_eq!(bs.iter().map(Batch::len).collect::<Vec<_>>(), [4, 2, 4, 2, 4, 1]);
    assert_eq!(flat(bs), flat(collect(&sync, 0)));
    assert!(sync.epoch_shard(0, 3, 3).is_err());

    let ds23 = rect_dataset(23);
    let r0 = assert_workers_parity(&ds23, &cfg(0), &[1, 2, 5], 0);
    assert_eq!((r0.len(), r0.last().unwrap().len()), (6, 3));
    let l3 = DataLoader::new(ds23, cfg(3)).unwrap();
    let e1 = collect(&l3, 1);
    assert!(e1 != r0 && collect(&l3, 1) == e1);

    let ds10 = rect_dataset(10);
    let b = first_batch(&ds10, LoaderConfig { augment: None, shuffle: false, ..cfg(2) });
    assert_eq!((b.shape, b.images.len()), ([4, 3, 64, 64], 4 * 3 * 64 * 64));
    assert_unmap_batch_boxes(&b, ds10.as_ref(), 64, 64, 1e-3);
    assert!((b.images[0] - 114.0 / 255.0).abs() < 1e-6);

    let dl =
        DataLoader::new(ds10.clone(), LoaderConfig { drop_last: true, shuffle: false, ..cfg(2) }).unwrap();
    assert_eq!(dl.batches_per_epoch(), 2);
    assert_eq!(
        collect(&dl, 0).iter().flat_map(|b| b.meta.iter().map(|m| m.index)).collect::<Vec<_>>(),
        (0..8).collect::<Vec<_>>()
    );

    let cm = DataLoader::new(
        ds10,
        LoaderConfig {
            epochs: 10,
            augment: Some(AugmentConfig { close_mosaic: 2, ..Default::default() }),
            ..cfg(2)
        },
    )
    .unwrap();
    let is_m = |b: &Batch| b.meta.iter().all(|m| m.ratio == [1.0, 1.0]);
    assert!(collect(&cm, 7).iter().all(is_m) && collect(&cm, 8).iter().all(|b| !is_m(b)));

    let synth = Arc::new(
        SyntheticDataset::new(SyntheticConfig { images: 60, imgsz: 64, ..Default::default() }, Split::Train)
            .unwrap(),
    );
    let l_drop = DataLoader::new(synth, LoaderConfig { batch_size: 2, ..cfg(4) }).unwrap();
    let mut it = l_drop.epoch(0);
    assert!(it.next().unwrap().is_ok() && it.throughput().batches == 1);
    drop(it);
}

#[test]
fn unreadable_substitution_invalid_configs_and_ram_cache() {
    let ds = flaky(rect_dataset(12), vec![3, 4, 9]);
    let a = DataLoader::new(ds.clone(), cfg(0)).unwrap();
    let ba = collect(&a, 0);
    assert_eq!(load_batches(&ds, cfg(4), 0), ba);
    assert_eq!(
        a.failures().iter().map(|i| i.path.display().to_string()).collect::<Vec<_>>(),
        ["#3", "#4", "#9"]
    );
    let ns = load_batches(&ds, LoaderConfig { augment: None, shuffle: false, ..cfg(3) }, 0);
    let used: Vec<usize> = ns.iter().flat_map(|b| b.meta.iter().map(|m| m.index)).collect();
    assert_eq!(used, vec![0, 1, 2, 5, 5, 5, 6, 7, 8, 10, 10, 11]);
    assert!(
        DataLoader::new(flaky(rect_dataset(3), vec![0, 1, 2]), LoaderConfig { augment: None, ..cfg(2) })
            .unwrap()
            .epoch(0)
            .next()
            .unwrap()
            .is_err()
    );

    let rds = rect_dataset(9);
    for c in [
        cfg(2),
        LoaderConfig { imgsz: 128, u8_images: true, ..cfg(2) },
        LoaderConfig { augment: None, shuffle: false, ..cfg(2) },
    ] {
        assert_ram_parity(&rds, &c, 0);
    }
    let (cds, gets) = counting_ds(rect_dataset(6));
    let l = DataLoader::new(cds, LoaderConfig { cache: CacheMode::Ram, ..cfg(2) }).unwrap();
    collect(&l, 0);
    assert!(gets.swap(0, Ordering::SeqCst) >= 6);
    collect(&l, 1);
    assert_eq!(gets.load(Ordering::SeqCst), 0);
    assert_err_contains(
        DataLoader::new(rect_dataset(2), LoaderConfig { imgsz: 1 << 20, cache: CacheMode::Ram, ..cfg(1) })
            .map(|_| ()),
        "--cache ram needs",
    );
}

#[test]
fn buffer_pooling_multi_scale_and_rect_loader() {
    let ds16 = rect_dataset(16);
    let l = DataLoader::new(
        ds16.clone(),
        LoaderConfig {
            u8_images: true,
            shuffle: false,
            prefetch_batches: 1,
            ..loader_cfg(4, 32, 2, 0, None)
        },
    )
    .unwrap();
    let (mut seen, mut reuses) = (std::collections::HashSet::new(), 0usize);
    let e0 = l.epoch(0);
    let rec = e0.recycler();
    let mut run = |it: folo_data::EpochIter| -> Vec<Batch> {
        it.map(|b| {
            let mut b = b.unwrap();
            reuses += usize::from(!seen.insert(b.images_u8.as_ptr() as usize));
            let snap = b.clone();
            rec.recycle_batch(&mut b);
            snap
        })
        .collect()
    };
    assert_eq!(run(e0), run(l.epoch(1)));
    assert!(reuses >= 4);

    let ds28 = rect_dataset(28);
    let ms_base = LoaderConfig {
        multi_scale: 0.5,
        multi_scale_interval: 2,
        u8_images: true,
        ..loader_cfg(4, 128, 0, 17, Some(AugmentConfig::default()))
    };
    let iv = assert_workers_parity(&ds28, &ms_base, &[2], 0);
    let mut distinct = std::collections::BTreeSet::new();
    for (bi, b) in iv.iter().enumerate() {
        let w = multi_scale_imgsz_at(128, 0.5, 2, 17, 0, bi) as usize;
        assert_eq!(b.shape, [4, 3, w, w]);
        distinct.insert(w);
    }
    assert!(distinct.len() >= 2);
    assert!(iv.as_chunks::<2>().0.iter().all(|blk| blk[0].shape[2..] == blk[1].shape[2..]));
    let ms_val = LoaderConfig {
        shuffle: false,
        multi_scale: 0.5,
        cache: CacheMode::Ram,
        ..loader_cfg(4, 128, 2, 23, None)
    };
    for (bi, b) in load_batches(&ds28, ms_val, 0).iter().enumerate() {
        let s = multi_scale_imgsz(128, 0.5, 23, 0, bi);
        assert_unmap_batch_boxes(b, ds28.as_ref(), s, s, 1.5);
    }

    // Rectangular canvas geometry, letterbox pad bars, worker/RAM/u8 parity, and validation.
    let specs = [(10u64, 1280u32, 720u32, 4), (11, 640, 640, 3), (12, 400, 800, 3), (13, 1280, 400, 3)];
    let rds = in_mem_ds(
        specs.into_iter().map(|(s, w, h, n)| random_rect_sample(s, w, h, n)).collect(),
        &["a", "b", "c", "d"],
        Split::Train,
    );
    let vl = DataLoader::new_rect(
        rds.clone(),
        LoaderConfig { workers: 2, ..LoaderConfig::val(4, 512) },
        [512, 288],
    )
    .unwrap();
    let vb = vl.epoch(0).next().unwrap().unwrap();
    assert_eq!(
        (vb.shape, vb.meta[0].pad, vb.meta[1].pad, vb.meta[3].pad),
        ([4, 3, 288, 512], [0.0, 0.0], [112.0, 0.0], [0.0, 64.0])
    );
    assert_unmap_batch_boxes(&vb, rds.as_ref(), 512, 288, 1e-3);

    let size = [160u32, 96u32];
    let mk = |w, cache| LoaderConfig { cache, ..loader_cfg(2, 640, w, 77, Some(AugmentConfig::default())) };
    let r0 = collect(&DataLoader::new_rect(rds.clone(), mk(0, CacheMode::None), size).unwrap(), 0);
    assert_eq!(collect(&DataLoader::new_rect(rds.clone(), mk(2, CacheMode::Ram), size).unwrap(), 0), r0);
    assert!(
        ram_cache_bytes_rect(rds.as_ref(), size) < folo_data::ram_cache_bytes(rds.as_ref(), size[0])
            && DataLoader::new_rect(
                rds.clone(),
                LoaderConfig { multi_scale: 0.25, ..LoaderConfig::val(2, 64) },
                [128, 64]
            )
            .is_err()
            && DataLoader::new_rect(rds, LoaderConfig::val(2, 64), [64, 4]).is_err()
    );
}

/// Deferred JPEGs match the independent `image::load_from_memory` oracle across EXIF 1..=8,
/// progressive/subsampled JPEGs, corrupt/illegal files, and file modification between epochs.
#[test]
fn deferred_jpegs_match_image_crate_oracle_and_reload_on_change() {
    let dir = TempDir::new("deferred-jpeg");
    let s420 = include_bytes!("fixtures/jpeg/s420.jpg");
    let s422 = include_bytes!("fixtures/jpeg/s422.jpg");
    let prog = include_bytes!("fixtures/jpeg/progressive420.jpg");
    let mut illegal = s420[..2].to_vec();
    illegal.extend([0xFF, 0xC4, 0, 21, 0x03, 2]);
    illegal.extend([0; 17]);
    illegal.extend_from_slice(&s420[2..]);

    let boxes = vec![BBox::new(0, 0.4, 0.5, 0.5, 0.6)];
    let mut files: Vec<(Vec<u8>, u8)> =
        (1..=8).map(|o| (with_exif_orientation(s422, o, o % 2 == 0), o as u8)).collect();
    files.extend([
        (s420.to_vec(), 1),
        (prog.to_vec(), 1),
        (illegal, 1),
        (b"\xFF\xD8\xFF\xE0 bad".to_vec(), 1),
    ]);
    let entries = files.iter().enumerate().map(|(i, (bytes, _))| {
        let p = dir.join(format!("f{i}.jpg"));
        write(&p, bytes);
        img_entry(p, boxes.clone())
    });
    let on_disk: Arc<dyn Dataset> =
        Arc::new(FileDataset::new(Split::Train, vec!["a".into()], entries.collect()));
    assert!(on_disk.encoded_image(0).is_some());
    let bo = boxes.clone();
    let oracle: Arc<dyn Dataset> = Arc::new(WrapDs {
        inner: on_disk.clone(),
        on_get: move |i| {
            let (bytes, ori) = &files[i];
            let mut im = image::load_from_memory(bytes).map_err(|e| DataError::Format(e.to_string()))?;
            im.apply_orientation(image::metadata::Orientation::from_exif(*ori).unwrap());
            let rgb = im.into_rgb8();
            Ok(sample(Image { width: rgb.width(), height: rgb.height(), data: rgb.into_raw() }, bo.clone()))
        },
    });
    for aug in
        [None, Some(AugmentConfig { scale_min: Some(0.1), scale_max: Some(2.0), ..Default::default() })]
    {
        let c = LoaderConfig { shuffle: false, ..loader_cfg(4, 96, 2, 5, aug) };
        let (def, ref_l) = (
            DataLoader::new(on_disk.clone(), c.clone()).unwrap(),
            DataLoader::new(oracle.clone(), LoaderConfig { workers: 0, ..c }).unwrap(),
        );
        assert_eq!(collect(&def, 0), collect(&ref_l, 0));
        assert_eq!(def.failures().len(), 2);
        assert_eq!(def.failures()[0].path, dir.join("f10.jpg"));
    }

    // Modifying a JPEG on disk invalidates deferred metadata on the next epoch.
    let changed = encode(&Image::new(120, 80, [40, 200, 90]), ImageFormat::Jpeg(90)).unwrap();
    let (decoded, _) = counting_ds(on_disk.clone());
    let c = LoaderConfig { u8_images: true, ..loader_cfg(4, 64, 2, 1, None) };
    let (def, ref_l) = (
        DataLoader::new(on_disk, c.clone()).unwrap(),
        DataLoader::new(decoded, LoaderConfig { workers: 0, ..c }).unwrap(),
    );
    let _ = collect(&def, 0);
    write(&dir.join("f0.jpg"), &changed);
    assert_eq!(collect(&def, 1), collect(&ref_l, 1));
}
