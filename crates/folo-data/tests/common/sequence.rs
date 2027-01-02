//! Shared assertions for world loader workers, caching, and annotation alignment.
#![allow(dead_code)]

use folo_data::CacheMode;
use folo_data::world::{SequenceBatch, SequenceLoader, SequenceLoaderConfig, WorldDataset};
use std::sync::Arc;

/// Synchronous window defaults. Tests that exercise worker scheduling override `workers`.
pub fn sequence_config(
    batch_size: usize,
    context_len: usize,
    rollout_len: usize,
    size: [u32; 2],
) -> SequenceLoaderConfig {
    SequenceLoaderConfig { batch_size, context_len, rollout_len, size, workers: 0, ..Default::default() }
}

/// Run a single epoch with the supplied configuration.
#[track_caller]
pub fn load_epoch(ds: Arc<dyn WorldDataset>, cfg: SequenceLoaderConfig, epoch: u32) -> Vec<SequenceBatch> {
    collect_epoch(&SequenceLoader::new(ds, cfg).unwrap(), epoch)
}

/// Collect a full epoch, failing on any batch error.
#[track_caller]
pub fn collect_epoch(loader: &SequenceLoader, epoch: u32) -> Vec<SequenceBatch> {
    loader.epoch(epoch).map(|b| b.unwrap()).collect()
}

/// Runs `base` at `workers = 0` and asserts every count in `workers_list` matches bit-for-bit, returning the reference epoch.
#[track_caller]
pub fn assert_seq_workers_parity(
    ds: Arc<dyn WorldDataset>,
    base: SequenceLoaderConfig,
    workers_list: &[usize],
    epoch: u32,
    ctx: &str,
) -> Vec<SequenceBatch> {
    let reference = load_epoch(ds.clone(), SequenceLoaderConfig { workers: 0, ..base.clone() }, epoch);
    for &workers in workers_list {
        let got = load_epoch(ds.clone(), SequenceLoaderConfig { workers, ..base.clone() }, epoch);
        assert_batches_bit_exact(&reference, &got, &format!("{ctx} workers={workers}"));
    }
    reference
}

/// Runs `base` with `CacheMode::None` and `CacheMode::Ram`, asserting bit-exact parity, and returns the uncached epoch.
#[track_caller]
pub fn assert_seq_ram_parity(
    ds: Arc<dyn WorldDataset>,
    base: SequenceLoaderConfig,
    epoch: u32,
    ctx: &str,
) -> Vec<SequenceBatch> {
    let uncached =
        load_epoch(ds.clone(), SequenceLoaderConfig { cache: CacheMode::None, ..base.clone() }, epoch);
    let cached = load_epoch(ds, SequenceLoaderConfig { cache: CacheMode::Ram, ..base }, epoch);
    assert_batches_bit_exact(&uncached, &cached, ctx);
    uncached
}

/// Compare all batch fields, including the raw bits of dense floating-point buffers.
#[track_caller]
pub fn assert_batches_bit_exact(a: &[SequenceBatch], b: &[SequenceBatch], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: batch count");
    for (bi, (ba, bb)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            (ba.shape, &ba.frames_u8, &ba.actions_discrete, ba.action_dim),
            (bb.shape, &bb.frames_u8, &bb.actions_discrete, bb.action_dim),
            "{ctx} batch {bi}"
        );
        assert_eq!(ba.frame_boxes, bb.frame_boxes, "{ctx} batch {bi} frame boxes");
        super::assert_f32_bits_eq(&ba.frames, &bb.frames, &format!("{ctx} batch {bi} f32"));
        super::assert_f32_bits_eq(
            &ba.actions_continuous,
            &bb.actions_continuous,
            &format!("{ctx} batch {bi} continuous action"),
        );
        super::assert_f32_bits_eq(&ba.rewards, &bb.rewards, &format!("{ctx} batch {bi} reward"));
        assert_eq!(
            (&ba.dones, &ba.frame_mask, &ba.step_mask, &ba.meta),
            (&bb.dones, &bb.frame_mask, &bb.step_mask, &bb.meta),
            "{ctx} batch {bi}"
        );
    }
}
