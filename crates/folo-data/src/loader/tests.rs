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
    let base = LoaderConfig {
        batch_size: 2,
        imgsz: 128,
        workers: 0,
        seed: 42,
        multi_scale: 0.5,
        multi_scale_interval: 4,
        augment: None,
        ..Default::default()
    };
    let sync_batches: Vec<Batch> =
        DataLoader::new(ds.clone(), base.clone()).unwrap().epoch(0).map(Result::unwrap).collect();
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
        let got: Vec<Batch> = DataLoader::new(ds.clone(), LoaderConfig { workers, ..base.clone() })
            .unwrap()
            .epoch(0)
            .map(Result::unwrap)
            .collect();
        assert_eq!(got, sync_batches, "workers={workers}");
    }
}
