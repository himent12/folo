//! Shared assertions for world loader workers, caching, and annotation alignment.
use folo_data::world::{SequenceBatch, SequenceLoader, SequenceLoaderConfig, WorldDataset};
use std::sync::Arc;

/// Run a single epoch with the supplied configuration.
#[track_caller]
pub(super) fn load_epoch(
    ds: Arc<dyn WorldDataset>,
    cfg: SequenceLoaderConfig,
    epoch: u32,
) -> Vec<SequenceBatch> {
    collect_epoch(&SequenceLoader::new(ds, cfg).unwrap(), epoch)
}

/// Collect a full epoch, failing on any batch error.
pub(super) fn collect_epoch(loader: &SequenceLoader, epoch: u32) -> Vec<SequenceBatch> {
    loader.epoch(epoch).map(|b| b.unwrap()).collect()
}

/// Compare all batch fields, including the raw bits of dense floating-point buffers.
#[track_caller]
pub(super) fn assert_batches_bit_exact(a: &[SequenceBatch], b: &[SequenceBatch], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: batch count");
    for (bi, (ba, bb)) in a.iter().zip(b).enumerate() {
        let eq_f32 = |x: &[f32], y: &[f32], label: &str| {
            assert_eq!(x.len(), y.len(), "{ctx} batch {bi} {label} len");
            assert!(
                x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()),
                "{ctx} batch {bi} {label} bit mismatch"
            );
        };
        assert_eq!(
            (ba.shape, &ba.frames_u8, &ba.actions_discrete, ba.action_dim),
            (bb.shape, &bb.frames_u8, &bb.actions_discrete, bb.action_dim),
            "{ctx} batch {bi}"
        );
        assert_eq!(ba.frame_boxes, bb.frame_boxes, "{ctx} batch {bi} frame boxes");
        eq_f32(&ba.frames, &bb.frames, "f32");
        eq_f32(&ba.actions_continuous, &bb.actions_continuous, "continuous action");
        eq_f32(&ba.rewards, &bb.rewards, "reward");
        assert_eq!(
            (&ba.dones, &ba.frame_mask, &ba.step_mask, &ba.meta),
            (&bb.dones, &bb.frame_mask, &bb.step_mask, &bb.meta),
            "{ctx} batch {bi}"
        );
    }
}
