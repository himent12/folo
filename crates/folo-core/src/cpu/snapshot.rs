//! Read CPU operands for parallel kernels without holding a storage lock across a Rayon call.

use std::sync::atomic::{AtomicBool, Ordering};

use super::gemm::with_aligned_scratch;
use super::{PooledSlice, alloc_uninit, f32s, is_poison_uninit, run_par};
use crate::backend::View;
use crate::ops::try_with_views_dyn;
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
pub(crate) fn snapshot_into(src: &[f32], l: &Layout, out: &mut [f32]) {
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

/// Run `task(inputs, scratch, t)` for every `t < tasks`, handing out `grain` consecutive tasks at a time if
/// `parallel`. All tasks see the CPU `F32` inputs as they were at one moment.
///
/// Contiguous inputs are read in place. Each hand-out takes its own non-blocking read locks and checks that no
/// writer has run since the first one, so no lock is held while Rayon may run a waiting writer on this thread.
/// If any input is strided, or a writer gets in the way, all inputs are copied together under one deduplicated
/// guard ([`snapshots_f32`]). In the latter case every task runs again, so a task must overwrite its outputs.
/// `scratch` floats are set aside before locking.
pub(crate) fn run_reading<const N: usize>(
    tensors: [&Tensor; N],
    op: &'static str,
    (tasks, grain, parallel): (usize, usize, bool),
    scratch: usize,
    task: impl Fn([&[f32]; N], &mut [f32], usize) + Sync,
) -> Result<()> {
    let grain = if parallel { grain } else { tasks }.max(1);
    let run = |inputs: [&[f32]; N], buf: &mut [f32], group: usize| {
        (group * grain..((group + 1) * grain).min(tasks)).for_each(|t| task(inputs, buf, t));
    };
    let groups = |f: &(dyn Fn(&mut [f32], usize) + Sync)| {
        run_par(tasks.div_ceil(grain), parallel, |group| {
            with_aligned_scratch(scratch, |buf| {
                if is_poison_uninit() {
                    buf.fill(f32::NAN);
                }
                f(buf, group);
            });
        });
    };
    let generations = || tensors.map(Tensor::storage_write_generation);
    let start =
        tensors.iter().all(|x| x.is_contiguous()).then(|| try_with_views_dyn(&tensors, |_| generations()));
    if let Some(start) = start.flatten() {
        let undisturbed = AtomicBool::new(true);
        groups(&|buf, group| {
            let done = try_with_views_dyn(&tensors, |views| {
                let inputs = (generations() == start).then(|| in_place(views, op)).flatten();
                inputs.map(|inputs| run(inputs, buf, group)).is_some()
            });
            if done != Some(true) {
                undisturbed.store(false, Ordering::Relaxed);
            }
        });
        if undisturbed.into_inner() {
            return Ok(());
        }
    }
    let copies = snapshots_f32(tensors, op)?;
    let inputs = copies.each_ref().map(|copy| &copy[..]);
    groups(&|buf, group| run(inputs, buf, group));
    Ok(())
}

/// The elements of contiguous inputs in their locked storage.
fn in_place<'a, const N: usize>(views: &'a [View<'_>], op: &'static str) -> Option<[&'a [f32]; N]> {
    let mut inputs = [&[][..]; N];
    for (input, view) in inputs.iter_mut().zip(views) {
        *input = f32s(view, op).ok()?.get(view.layout.contiguous_range()?)?;
    }
    Some(inputs)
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

    /// The one worker picks the queued write up after half of the tasks, when it holds no lock.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_write_between_two_tasks_starts_the_read_again() {
        use std::sync::atomic::{AtomicU32, AtomicUsize};
        let x = Tensor::zeros([64]);
        let writer = x.detach();
        let read = move || {
            let (seen, runs) = ([const { AtomicU32::new(0) }; 64], AtomicUsize::new(0));
            run_reading([&x], "test", (64, 1, true), 0, |[x], _, t| {
                seen[t].store(x[t].to_bits(), Ordering::Relaxed);
                runs.fetch_add(1, Ordering::Relaxed);
            })
            .unwrap();
            (seen.map(|x| f32::from_bits(x.into_inner())), runs.into_inner())
        };
        // A serial write, so that it is over before the next task starts.
        let write = move || writer.update_f32(|x| x.fill(1.0)).unwrap();
        let (seen, runs) = crate::cpu::test_support::with_queued_writer(read, write);
        assert_eq!(seen, [1.0; 64], "tasks before and after the write read different versions");
        assert!(runs > 64, "the write came before the first task and tested nothing");
    }
}
