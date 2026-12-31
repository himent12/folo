//! Rectangular training batches ([`LoaderConfig::rect`]): images of a similar shape share a batch, and the batch is
//! only as large as they need, in place of a square that is mostly padding for wide or tall images.

use super::{Dataset, LoaderConfig, Result};
use crate::error::bail_cfg;
use crate::rng::Rng;

const STRIDE: u32 = 32;
/// The smallest side of a batch, as for multi-scale training.
const MIN_SIDE: u32 = 64;
/// RNG stream of the order of the batches.
const ORDER_STREAM: u64 = 0x7265_6374_0000_0001;

/// The size of every image of a dataset.
pub(super) struct Rect {
    sizes: Box<[[u32; 2]]>,
}

/// The smallest `[width, height]` in multiples of 32, at least 64, that holds an image of `[w, h]` pixels resized to a
/// long side of `long`. An image of unknown size gets the square.
///
/// It is computed without rounding, so the canvas never limits the scale: the image is resized as for the square.
fn canvas([w, h]: [u32; 2], long: u32) -> [u32; 2] {
    if w == 0 || h == 0 {
        return [long; 2];
    }
    let short = |short: u32, side: u32| {
        let steps = (u64::from(short) * u64::from(long)).div_ceil(u64::from(side) * u64::from(STRIDE));
        (steps as u32 * STRIDE).clamp(MIN_SIDE.min(long), long)
    };
    if w >= h { [long, short(h, w)] } else { [short(w, h), long] }
}

impl Rect {
    pub(super) fn new(ds: &dyn Dataset, cfg: &LoaderConfig, output_size: [u32; 2]) -> Result<Self> {
        if output_size[0] != output_size[1] || !cfg.imgsz.is_multiple_of(STRIDE) {
            bail_cfg!("rect needs a square imgsz that is a multiple of 32, got {output_size:?}");
        }
        let sizes = (0..ds.len()).map(|i| ds.image_size(i).map_or([0; 2], |(w, h)| [w, h])).collect();
        Ok(Rect { sizes })
    }

    /// The size of a batch of `images` for a long side of `long`.
    pub(super) fn batch_wh(&self, images: &[usize], long: u32) -> [u32; 2] {
        let sides = images.iter().map(|&i| canvas(self.sizes[i], long));
        sides.reduce(|a, b| [a[0].max(b[0]), a[1].max(b[1])]).unwrap_or([long; 2])
    }

    /// Reorders a shuffled epoch, or one worker's part of it, so that each batch has images of a similar shape, and
    /// shuffles the batches. The images left over for a smaller last batch are the last ones of the shuffle, so no
    /// shape is always among them. Without `cfg.shuffle` the batches go from wide to tall.
    pub(super) fn group(&self, order: &mut [usize], cfg: &LoaderConfig, epoch: u32) {
        let full = order.len() / cfg.batch_size;
        let order = &mut order[..full * cfg.batch_size];
        // Equal shapes stay in shuffled order (the sort is stable), so they meet others in each epoch.
        order.sort_by(|&a, &b| {
            let [a, b] = [a, b].map(|i| canvas(self.sizes[i], cfg.imgsz).map(u64::from));
            (b[0] * a[1]).cmp(&(a[0] * b[1]))
        });
        if cfg.shuffle {
            let mut batches: Vec<usize> = (0..full).collect();
            Rng::derive(&[cfg.seed, u64::from(epoch), ORDER_STREAM]).shuffle(&mut batches);
            let grouped = order.to_vec();
            for (to, from) in order.chunks_mut(cfg.batch_size).zip(batches) {
                to.copy_from_slice(&grouped[from * cfg.batch_size..][..cfg.batch_size]);
            }
        }
    }
}

/// `None` unless `cfg.rect` is set.
pub(super) fn of(ds: &dyn Dataset, cfg: &LoaderConfig, output_size: [u32; 2]) -> Result<Option<Rect>> {
    cfg.rect.then(|| Rect::new(ds, cfg, output_size)).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::augment::fit_rect_dims;
    use crate::dataset::{InMemoryDataset, Split};
    use crate::test_util::noisy_image;
    use crate::{AugmentConfig, BBox, Batch, CacheMode, DataLoader, Sample, multi_scale_imgsz};
    use std::sync::Arc;

    const SHAPES: [[u32; 2]; 5] = [[64, 36], [48, 48], [36, 64], [96, 24], [50, 40]];

    fn dataset(images: usize) -> Arc<InMemoryDataset> {
        let sample = |i: usize| {
            let [w, h] = SHAPES[i % 5];
            Sample {
                image: noisy_image(i as u64, w, h),
                boxes: vec![BBox::new((i % 2) as u32, 0.5, 0.5, 0.5, 0.25)],
                weights: None,
            }
        };
        Arc::new(InMemoryDataset {
            samples: (0..images).map(sample).collect(),
            classes: vec!["a".into(), "b".into()],
            split: Split::Train,
        })
    }

    fn cfg(workers: usize) -> LoaderConfig {
        LoaderConfig {
            batch_size: 4,
            imgsz: 128,
            workers,
            seed: 9,
            augment: None,
            rect: true,
            ..Default::default()
        }
    }

    fn batches(loader: &DataLoader, epoch: u32) -> Vec<Batch> {
        loader.epoch(epoch).map(|b| b.unwrap()).collect()
    }

    fn sorted(mut v: Vec<usize>) -> Vec<usize> {
        v.sort_unstable();
        v
    }

    #[test]
    fn a_canvas_is_the_smallest_that_keeps_the_scale_of_the_square() {
        for (size, want) in [
            ([1920, 1080], [640, 384]),
            ([1080, 1920], [384, 640]),
            ([500, 500], [640, 640]),
            ([640, 480], [640, 480]),
            ([4000, 100], [640, 64]),
            ([0, 0], [640, 640]),
            // 384.4 px: 384 would round the height down and with it the width.
            ([1000, 601], [640, 416]),
        ] {
            assert_eq!(canvas(size, 640), want, "{size:?}");
        }
        assert_eq!(canvas([10, 1], 32), [32, 32]);
        for w in (3..2000).step_by(37) {
            for h in (3..2000).step_by(41) {
                let [cw, ch] = canvas([w, h], 640);
                assert_eq!(fit_rect_dims(w, h, cw, ch), fit_rect_dims(w, h, 640, 640), "{w}x{h}");
            }
        }
    }

    #[test]
    fn batches_have_similar_shapes_and_every_image_once() {
        let ds = dataset(43);
        let loader = DataLoader::new(ds.clone(), cfg(0)).unwrap();
        let area = |b: &Batch| b.shape[0] * b.shape[2] * b.shape[3];
        let mut orders = Vec::new();
        for epoch in 0..3 {
            let got = batches(&loader, epoch);
            assert_eq!((got.len(), got[10].len()), (11, 3));
            for b in &got {
                let need = b.meta.iter().map(|m| canvas(m.orig_size, 128));
                let need = need.reduce(|a, b| [a[0].max(b[0]), a[1].max(b[1])]).unwrap();
                assert_eq!([b.shape[3], b.shape[2]], need.map(|v| v as usize));
            }
            let order: Vec<usize> = got.iter().flat_map(|b| &b.meta).map(|m| m.index).collect();
            assert_eq!(order, loader.order(epoch));
            assert_eq!(sorted(order.clone()), (0..43).collect::<Vec<_>>());
            // The least pixels any order could need, and what squares take.
            let least: u32 = ds
                .samples
                .iter()
                .map(|s| canvas([s.image.width, s.image.height], 128))
                .map(|[w, h]| w * h)
                .sum();
            let total: usize = got.iter().map(area).sum();
            assert!((least as usize..43 * 128 * 128 * 9 / 10).contains(&total), "{least} {total}");
            orders.push(order);
        }
        assert_ne!(orders[0], orders[1]);
        // The images that meet in a batch change, too, and so do the ones left over.
        let sets = |o: &[usize]| -> std::collections::BTreeSet<_> {
            o.chunks(4).map(|c| sorted(c.to_vec())).collect()
        };
        assert_ne!(sets(&orders[0]), sets(&orders[1]));
        assert_ne!(sorted(orders[0][40..].to_vec()), sorted(orders[1][40..].to_vec()));
    }

    #[test]
    fn workers_the_ram_cache_and_augmentation_do_not_change_batches() {
        let ds = dataset(22);
        for augment in [None, Some(AugmentConfig { mixup: 0.3, ..AugmentConfig::default() })] {
            for multi_scale in [0.0, 0.5] {
                let run = |workers, cache| {
                    let cfg = LoaderConfig { augment, multi_scale, cache, ..cfg(workers) };
                    batches(&DataLoader::new(ds.clone(), cfg).unwrap(), 1)
                };
                let one = run(0, CacheMode::None);
                assert!(one == run(3, CacheMode::None) && one == run(2, CacheMode::Ram));
                for (i, b) in one.iter().enumerate() {
                    let long = multi_scale_imgsz(128, multi_scale, 9, 1, i) as usize;
                    assert_eq!(b.shape[2].max(b.shape[3]), long);
                }
                assert!(one.iter().any(|b| b.shape[2] != b.shape[3]));
            }
        }
    }

    /// Each worker groups its own part, so its batches are not cut across the groups of the whole epoch.
    #[test]
    fn shards_group_their_own_images() {
        let loader = DataLoader::new(dataset(45), cfg(2)).unwrap();
        let mut seen = Vec::new();
        for rank in 0..2 {
            let shard: Vec<Batch> = loader.epoch_shard(2, rank, 2).unwrap().map(|b| b.unwrap()).collect();
            assert!(shard.iter().filter(|b| b.shape[2] != b.shape[3]).count() >= 2);
            seen.extend(shard.iter().flat_map(|b| &b.meta).map(|m| m.index));
        }
        assert_eq!(sorted(seen), (0..45).collect::<Vec<_>>());
    }

    #[test]
    fn rect_off_keeps_the_order_and_bad_sizes_are_refused() {
        let ds = dataset(12);
        let on = DataLoader::new(ds.clone(), cfg(0)).unwrap();
        let off = DataLoader::new(ds.clone(), LoaderConfig { rect: false, ..cfg(0) }).unwrap();
        assert_ne!(on.order(0), off.order(0));
        assert!(batches(&off, 0).iter().all(|b| b.shape == [4, 3, 128, 128]));
        assert!(DataLoader::new(ds.clone(), LoaderConfig { imgsz: 100, ..cfg(0) }).is_err());
        assert!(DataLoader::new_rect(ds, cfg(0), [128, 96]).is_err());
    }
}
