use super::*;
use crate::dataset::{InMemoryDataset, Split};
use crate::image::{Image, Sample};

fn tiny_ds(n: usize) -> Arc<dyn Dataset> {
    let samples = (0..n)
        .map(|k| Sample {
            image: Image { width: 32, height: 32, data: vec![(k * 17) as u8; 32 * 32 * 3] },
            boxes: Vec::new(),
            weights: None,
        })
        .collect();
    Arc::new(InMemoryDataset { samples, classes: vec!["obj".into()], split: Split::Train })
}

fn lcfg(
    batch_size: usize,
    imgsz: u32,
    workers: usize,
    seed: u64,
    augment: Option<crate::augment::AugmentConfig>,
) -> LoaderConfig {
    LoaderConfig { batch_size, imgsz, workers, seed, augment, ..Default::default() }
}

fn collect_epoch(ds: &Arc<dyn Dataset>, cfg: LoaderConfig, epoch: u32) -> Vec<Batch> {
    DataLoader::new(ds.clone(), cfg).unwrap().epoch(epoch).map(Result::unwrap).collect()
}

#[test]
fn multi_scale_interval_holds_constant_and_is_worker_deterministic() {
    for b in 0..16 {
        assert_eq!(multi_scale_imgsz_at(640, 0.25, 1, 7, 0, b), multi_scale_imgsz(640, 0.25, 7, 0, b));
        assert_eq!(multi_scale_imgsz_at(640, 0.25, 4, 7, 0, b), multi_scale_imgsz(640, 0.25, 7, 0, b / 4));
    }
    let ds = tiny_ds(24);
    assert!(
        DataLoader::new(ds.clone(), LoaderConfig { multi_scale_interval: 0, ..Default::default() }).is_err()
    );
    let base = LoaderConfig { multi_scale: 0.5, multi_scale_interval: 4, ..lcfg(2, 128, 0, 42, None) };
    let sync_batches = collect_epoch(&ds, base.clone(), 0);
    assert_eq!(sync_batches.len(), 12);
    for (b_idx, batch) in sync_batches.iter().enumerate() {
        let want = multi_scale_imgsz_at(128, 0.5, 4, 42, 0, b_idx) as usize;
        assert_eq!(batch.shape, [2, 3, want, want]);
    }
    for block in sync_batches.as_chunks::<4>().0 {
        assert!(block.iter().all(|b| b.shape[2..] == block[0].shape[2..]));
    }
    let distinct: std::collections::BTreeSet<_> = sync_batches.iter().map(|b| b.shape[2]).collect();
    assert!(distinct.len() >= 2, "expected multiple scale buckets across blocks, got {distinct:?}");
    for workers in [1, 2, 4] {
        assert_eq!(
            collect_epoch(&ds, LoaderConfig { workers, ..base.clone() }, 0),
            sync_batches,
            "workers={workers}"
        );
    }
}

fn imbalanced_ds() -> Arc<dyn Dataset> {
    use crate::bbox::BBox;
    let samples = (0..36usize)
        .map(|k| {
            let data = (0..32 * 32 * 3).map(|idx| ((k * 29 + idx * 7) & 0xff) as u8).collect();
            let boxes = match k {
                0..=24 => vec![BBox::new(0, 0.5, 0.5, 0.3, 0.3)],
                25..=28 => vec![BBox::new(1, 0.4, 0.6, 0.25, 0.25)],
                29 => vec![
                    BBox::new(2, 0.3, 0.3, 0.2, 0.2),
                    BBox::new(2, 0.7, 0.7, 0.2, 0.2),
                    BBox::new(2, 0.5, 0.5, 0.2, 0.2),
                    BBox::new(0, 0.2, 0.8, 0.15, 0.15),
                ],
                _ => Vec::new(),
            };
            Sample { image: Image { width: 32, height: 32, data }, boxes, weights: None }
        })
        .collect();
    Arc::new(InMemoryDataset {
        samples,
        classes: ["common", "rare", "ultra"].map(String::from).into(),
        split: Split::Train,
    })
}

#[test]
fn rfs_disabled_parity_validation_and_val_canvas_rejection() {
    let ds = imbalanced_ds();
    let default_cfg = lcfg(4, 64, 2, 11, Some(crate::augment::AugmentConfig::default()));
    let a = DataLoader::new(ds.clone(), default_cfg.clone()).unwrap();
    let b =
        DataLoader::new(ds.clone(), LoaderConfig { repeat_factor_t: 0.0, ..default_cfg.clone() }).unwrap();
    assert_eq!((a.epoch_len(), a.batches_per_epoch(), b.epoch_len(), b.batches_per_epoch()), (36, 9, 36, 9));
    (0..3).for_each(|e| assert_eq!(a.order(e), b.order(e)));
    assert_eq!(
        collect_epoch(&ds, default_cfg.clone(), 0),
        collect_epoch(&ds, LoaderConfig { repeat_factor_t: 0.0, ..default_cfg.clone() }, 0)
    );

    for bad in [-0.001_f32, -1.0, 1.001, 2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = DataLoader::new(ds.clone(), LoaderConfig { repeat_factor_t: bad, ..default_cfg.clone() })
            .err()
            .expect("invalid repeat_factor_t must fail");
        assert!(err.to_string().contains("repeat_factor_t"), "bad={bad}: {err}");
    }

    let val_rfs = LoaderConfig { repeat_factor_t: 0.01, ..LoaderConfig::val(2, 64) };
    assert!(DataLoader::new_val_canvases(ds.clone(), val_rfs.clone(), vec![[64, 64]; ds.len()]).is_err());
    assert!(
        DataLoader::new_val_by_image(ds, LoaderConfig { batch_size: 1, ..val_rfs }, |_| [64, 64]).is_err()
    );
}

#[test]
fn rfs_constant_epoch_distinct_duplicate_aug_worker_and_shard_parity() {
    let ds = imbalanced_ds();
    let aug = crate::augment::AugmentConfig {
        mosaic: 1.0,
        mixup: 0.2,
        fliplr: 0.5,
        scale: 0.4,
        translate: 0.1,
        ..Default::default()
    };
    let base = LoaderConfig { repeat_factor_t: 0.25, ..lcfg(6, 64, 0, 19, Some(aug)) };
    let loader_sync = DataLoader::new(ds.clone(), base.clone()).unwrap();
    assert_eq!((loader_sync.epoch_len(), loader_sync.batches_per_epoch()), (40, 7));

    let mut counts = vec![0usize; 36];
    for e in 0..200u32 {
        let ord = loader_sync.order(e);
        assert_eq!(ord.len(), 40);
        if e < 10 {
            assert_eq!(ord.iter().filter(|&&i| i == 29).count(), 3);
        }
        ord.into_iter().for_each(|i| counts[i] += 1);
    }
    for (i, &cnt) in counts.iter().enumerate() {
        match i {
            0..=24 | 30..=35 => assert_eq!(cnt, 200, "image {i}"),
            25..=28 => assert!((cnt as f64 / 200.0 - 1.5).abs() < 0.12, "rare image {i}"),
            29 => assert_eq!(cnt, 600, "ultra-rare image 29"),
            _ => unreachable!(),
        }
    }

    let e0_sync: Vec<Batch> = loader_sync.epoch(0).map(Result::unwrap).collect();
    assert_eq!((e0_sync.len(), e0_sync.iter().map(Batch::len).sum::<usize>()), (7, 40));
    let mut copy_pixels: Vec<Vec<f32>> = Vec::new();
    for b in &e0_sync {
        let slot_len = 3 * b.shape[2] * b.shape[3];
        for (k, m) in b.meta.iter().enumerate() {
            if m.index == 29 {
                copy_pixels.push(b.images[k * slot_len..(k + 1) * slot_len].to_vec());
            }
        }
    }
    assert_eq!(copy_pixels.len(), 3);
    assert!(
        copy_pixels[0] != copy_pixels[1]
            && copy_pixels[1] != copy_pixels[2]
            && copy_pixels[0] != copy_pixels[2]
    );

    let loader_par = DataLoader::new(ds.clone(), LoaderConfig { workers: 4, ..base.clone() }).unwrap();
    assert_eq!(loader_par.epoch(0).map(Result::unwrap).collect::<Vec<_>>(), e0_sync);
    assert_eq!(
        collect_epoch(&ds, LoaderConfig { workers: 4, cache: CacheMode::Ram, ..base.clone() }, 0),
        e0_sync
    );
    assert_eq!(
        collect_epoch(&ds, LoaderConfig { u8_images: true, ..base.clone() }, 1),
        collect_epoch(&ds, LoaderConfig { workers: 4, u8_images: true, ..base }, 1)
    );

    let flat = |batches: Vec<Batch>| {
        batches.into_iter().fold((Vec::new(), Vec::new()), |(mut px, mut idx), b| {
            px.extend(b.images);
            idx.extend(b.meta.iter().map(|m| m.index));
            (px, idx)
        })
    };
    let sharded: Vec<Batch> =
        (0..3).flat_map(|rank| loader_par.epoch_shard(0, rank, 3).unwrap()).map(Result::unwrap).collect();
    assert_eq!(sharded.iter().map(Batch::len).sum::<usize>(), 40);
    assert_eq!(flat(sharded), flat(e0_sync));
}

#[test]
fn rfs_composes_with_vfm_pyramid_target_weights_multi_scale_and_drop_last() {
    use crate::bbox::BBox;
    use crate::vfm::VfmStore;
    use folo_test_support::TestDir;

    struct PathWeightedDs {
        samples: Vec<Sample>,
        paths: Vec<PathBuf>,
        classes: Vec<String>,
    }

    impl Dataset for PathWeightedDs {
        fn len(&self) -> usize {
            self.samples.len()
        }
        fn get(&self, index: usize) -> Result<Sample> {
            Ok(self.samples[index].clone())
        }
        fn boxes(&self, index: usize) -> &[BBox] {
            &self.samples[index].boxes
        }
        fn weights(&self, index: usize) -> Option<&[f32]> {
            self.samples[index].weights.as_deref()
        }
        fn class_names(&self) -> &[String] {
            &self.classes
        }
        fn split(&self) -> Split {
            Split::Train
        }
        fn image_path(&self, index: usize) -> Option<&std::path::Path> {
            Some(&self.paths[index])
        }
    }

    let root = TestDir::new("loader-rfs-vfm");
    let bank_dir = root.join("bank");
    // 16 images: 15 common class 0, 1 rare class 1 -> at t=0.25, r_1 = sqrt(0.25 * 16) = 2.0 => raw epoch_len = 17.
    let (n, gh, gw, ch) = (16usize, 4usize, 4usize, 4usize);
    let mut owned_recs = Vec::with_capacity(n);
    let mut samples = Vec::with_capacity(n);
    let mut paths = Vec::with_capacity(n);
    for i in 0..n {
        let rel = format!("img_{i:02}.jpg");
        paths.push(root.join(&rel));
        let q: Vec<i8> = (0..(gh * gw * ch)).map(|j| ((i * 11 + j * 3) % 100) as i8 + 10).collect();
        owned_recs.push((rel, 0.05_f32, q));
        samples.push(Sample {
            image: Image::new(64, 64, [(i * 13) as u8, 80, 160]),
            boxes: vec![BBox::new(u32::from(i == 15), 0.5, 0.5, 0.4, 0.4)],
            weights: Some(vec![if i % 2 == 0 { 0.75 } else { 1.0 }]),
        });
    }
    let recs: Vec<_> = owned_recs.iter().map(|(f, s, q)| (f.as_str(), *s, q.clone())).collect();
    crate::test_util::write_vfm_bank(&bank_dir, gh, gw, ch, &recs);
    let store = Arc::new(VfmStore::open(&bank_dir).unwrap());

    let ds: Arc<dyn Dataset> =
        Arc::new(PathWeightedDs { samples, paths, classes: vec!["common".into(), "rare".into()] });
    // raw_epoch_len = 17, batch_size = 4, drop_last = true -> 4 full batches = 16 samples.
    let base = LoaderConfig {
        batch_size: 4,
        imgsz: 128,
        workers: 0,
        seed: 5,
        drop_last: true,
        multi_scale: 0.25,
        multi_scale_interval: 2,
        repeat_factor_t: 0.25,
        vfm: Some(store),
        vfm_p4: true,
        vfm_p3: true,
        augment: Some(crate::augment::AugmentConfig { mosaic: 1.0, fliplr: 0.5, ..Default::default() }),
        ..Default::default()
    };
    let l0 = DataLoader::new(ds.clone(), base.clone()).unwrap();
    assert_eq!((l0.epoch_len(), l0.batches_per_epoch(), l0.order(0).len()), (16, 4, 16));
    let b0: Vec<Batch> = l0.epoch(0).map(Result::unwrap).collect();
    assert_eq!(b0.len(), 4);
    for (b_idx, batch) in b0.iter().enumerate() {
        let want_s = multi_scale_imgsz_at(128, 0.25, 2, 5, 0, b_idx) as usize;
        assert_eq!(batch.shape, [4, 3, want_s, want_s]);
        assert_eq!(batch.vfm_shape, Some([4, ch, want_s / 32, want_s / 32]));
        assert_eq!(batch.vfm_p4_shape, Some([4, ch, want_s / 16, want_s / 16]));
        assert!(batch.vfm_target.is_some() && batch.vfm_mask.is_some());
        assert!(batch.vfm_p4_target.is_some() && batch.vfm_p4_mask.is_some());
        assert_eq!(batch.vfm_p3_shape, Some([4, ch, want_s / 8, want_s / 8]));
        assert!(batch.vfm_p3_target.is_some() && batch.vfm_p3_mask.is_some());
        if let Some(tw) = &batch.target_weights {
            assert_eq!(tw.len(), batch.targets.len());
            assert!(tw.iter().all(|&w| w > 0.0 && w <= 1.0));
        }
    }
    let b4 = collect_epoch(&ds, LoaderConfig { workers: 4, ..base }, 0);
    assert_eq!(b0, b4);
}
