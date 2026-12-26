//! Materialize CPU operands before dispatching parallel kernels.

use super::{PooledSlice, alloc_uninit, f32s};
use crate::{DType, Error, Layout, Result, Tensor};

/// Copy a CPU F32 tensor in logical row-major order. This gathers the entire view
/// under one read lock without scheduling other tasks while the lock is held.
pub fn snapshot_f32(x: &Tensor) -> Result<Vec<f32>> {
    const OP: &str = "snapshot_f32";
    if !x.device().is_cpu() {
        return Err(Error::NotSupported { op: OP, backend: "cpu" });
    }
    if x.dtype() != DType::F32 {
        return Err(Error::DTypeMismatch { op: OP, expected: DType::F32, got: x.dtype() });
    }
    let [copy] = snapshots_f32([x], OP)?;
    Ok(copy.into_vec())
}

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
    if let Some((_, cols)) = plan.transpose_plane() {
        let (rows, src_rs) = (plan.len, plan.inner[0]);
        for (b, dst) in out.chunks_exact_mut(rows * cols).enumerate() {
            let [base] = plan.start_offset(b * cols);
            super::elementwise::transpose_f32_2d_serial(&src[base..], src_rs, dst, rows, rows, cols);
        }
        return;
    }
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
    tensors: [&Tensor; N],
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshots_preserve_batched_offsets_padding_and_strides() -> Result<()> {
        let data: Vec<_> = (0..3 * 13 * 41).map(|i| f32::from_bits(0x7fc0_0000 + i)).collect();
        let x = Tensor::from_slice(&data, [3, 13, 41])?.narrow(0, 1, 2)?.narrow(2, 3, 36)?;
        for view in [
            x.transpose(1, 2)?,
            x.slice(2, 0, 36, 2)?.transpose(1, 2)?,
            x.narrow(0, 0, 1)?.expand([4, 13, 36])?.transpose(1, 2)?,
            x.narrow(1, 0, 0)?.transpose(1, 2)?,
        ] {
            let expected = view.to_vec::<f32>()?;
            let actual = snapshot_f32(&view)?;
            assert!(actual.into_iter().map(f32::to_bits).eq(expected.into_iter().map(f32::to_bits)));
        }
        assert!(snapshot_f32(&Tensor::from_slice(&[7u32], [1])?).is_err());
        Ok(())
    }
}
