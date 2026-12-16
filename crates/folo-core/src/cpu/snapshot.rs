//! Materialize CPU operands before dispatching parallel kernels.

use super::{PooledSlice, alloc_uninit, f32s};
use crate::{Layout, Result};

/// Serial gather while the caller holds a storage read lock.
pub(super) fn snapshot_into(src: &[f32], l: &Layout, out: &mut [f32]) {
    assert_eq!(out.len(), l.numel());
    if out.is_empty() {
        return;
    }
    if let Some(r) = l.contiguous_range() {
        out.copy_from_slice(&src[r]);
        return;
    }
    let plan = crate::layout::RowPlan::new(l.dims(), [l.strides()], [l.offset()]);
    plan.for_rows(0..plan.rows, |i, [offset]| {
        let row = &mut out[i * plan.len..(i + 1) * plan.len];
        if plan.inner[0] == 1 {
            row.copy_from_slice(&src[offset..offset + plan.len]);
        } else {
            for (j, v) in row.iter_mut().enumerate() {
                *v = src[offset + j * plan.inner[0]];
            }
        }
    });
}

/// Copy CPU inputs while holding one deduplicated set of read locks. A
/// parallel iterator may run a waiting writer on the lock owner's thread.
/// Allocate before locking (even a poisoned pool fill can call Rayon), gather
/// serially and release every guard before handing work to the pool.
pub(crate) fn snapshots_f32<const N: usize>(
    tensors: [&crate::Tensor; N],
    op: &'static str,
) -> Result<[PooledSlice<'static>; N]> {
    let mut buffers = tensors.map(|x| alloc_uninit(x.numel()));
    crate::ops::with_views_of(tensors, |views| -> Result<()> {
        for (view, out) in views.iter().zip(&mut buffers) {
            snapshot_into(f32s(view, op)?, view.layout, out);
        }
        Ok(())
    })?;
    Ok(buffers.map(PooledSlice::Owned))
}
