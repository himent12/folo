//! Copies into many tensors at once: loading weights, optimizer state and EMAs. Also the batches in which small device
//! tensors move to and from the host.

use std::collections::HashSet;
use std::ops::Range;

use folo_core::{Device, Tensor, no_grad};
use rayon::prelude::*;

use crate::Result;

/// Fewer bytes than this are copied on the calling thread: waking the pool would cost more.
const PAR_BYTES: usize = 1 << 20;

/// Most bytes one device batch holds, unless a single tensor is larger. Well below the 128 MiB storage binding
/// every WebGPU adapter has, and small enough that a transfer needs little extra device memory.
pub(crate) const BATCH_BYTES: usize = 8 << 20;

pub(crate) fn nbytes(t: &Tensor) -> usize {
    t.numel() * t.dtype().size_in_bytes()
}

/// Split `tensors` into host tensors (alone) and runs of device tensors of one device and dtype that hold at most
/// `limit` bytes (or one larger tensor). Empty tensors have no payload and are left out.
pub(crate) fn runs(tensors: &[&Tensor], limit: usize) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    let mut held = 0usize;
    for (i, t) in tensors.iter().enumerate().filter(|(_, t)| t.numel() > 0) {
        let bytes = nbytes(t);
        if let Some(run) = out.last_mut() {
            let head = tensors[run.start];
            if run.end == i
                && !t.device().is_cpu()
                && (head.device(), head.dtype()) == (t.device(), t.dtype())
                && held.saturating_add(bytes) <= limit
            {
                run.end = i + 1;
                held += bytes;
                continue;
            }
        }
        out.push(i..i + 1);
        held = bytes;
    }
    out
}

/// Copy a value into a tensor for every item. `ends(item)` is the tensor written and, if the value is a tensor
/// already, the one read. `direct(item, host)` may write the value into `host`, a host tensor with the destination's
/// shape and dtype, and return `true`; otherwise `read(item)` gives the value.
///
/// Host destinations are written in parallel when no other item reads or writes their storages. Otherwise all items
/// go in order, so the last write to a shared tensor wins; consecutive small device tensors then share one upload.
/// The error returned is that of the first failing item in order. A parallel run has then still copied the others.
pub(crate) fn copy_each<'a, T: Sync>(
    items: &'a [T],
    ends: impl Fn(&'a T) -> (&'a Tensor, Option<&'a Tensor>),
    direct: impl Fn(&T, &Tensor) -> Result<bool> + Sync,
    read: impl Fn(&T) -> Result<Tensor> + Sync,
) -> Result<()> {
    let (dsts, srcs): (Vec<&Tensor>, Vec<Option<&Tensor>>) = items.iter().map(ends).unzip();
    let copy = |item: &T, dst: &Tensor| -> Result<()> {
        let _g = no_grad();
        if !(dst.device().is_cpu() && direct(item, dst)?) {
            dst.copy_from(&read(item)?.to_device(dst.device())?)?;
        }
        Ok(())
    };
    let mut written = HashSet::with_capacity(items.len());
    let parallel = items.len() > 1
        && dsts.iter().map(|t| nbytes(t)).sum::<usize>() >= PAR_BYTES
        && dsts.iter().all(|t| t.device().is_cpu() && written.insert(t.storage_ptr_id()))
        && srcs.iter().flatten().all(|t| !written.contains(&t.storage_ptr_id()));
    if parallel {
        let run = |(item, dst): (&T, &&Tensor)| copy(item, dst);
        let done: Vec<Result<()>> =
            folo_core::cpu::in_pool(|| items.par_iter().zip(&dsts).map(run).collect());
        return done.into_iter().collect();
    }
    let runs = runs(&dsts, BATCH_BYTES);
    let numel = |run: &Range<usize>| dsts[run.clone()].iter().map(|t| t.numel()).sum::<usize>();
    let largest = runs.iter().filter(|r| r.len() > 1).map(numel).max().unwrap_or(0);
    // Reused, so that a load holds one batch in host memory rather than one buffer for every batch.
    let mut staging: Option<Tensor> = None;
    for run in runs {
        // A source on the device can be the destination of an earlier item in the run.
        let host = srcs[run.clone()].iter().flatten().all(|t| t.device().is_cpu());
        if run.len() == 1 || !host {
            run.into_iter().try_for_each(|i| copy(&items[i], dsts[i]))?;
            continue;
        }
        let _g = no_grad();
        let (first, total) = (dsts[run.start], numel(&run));
        let staging = match &mut staging {
            Some(t) if t.dtype() == first.dtype() => t,
            other => other.insert(Tensor::zeros_with([largest], first.dtype(), Device::Cpu)?),
        };
        let parts = |of: &Tensor| -> Result<Vec<Tensor>> {
            let mut start = 0;
            let part = |dst: &&Tensor| {
                start += dst.numel();
                Ok(of.narrow(0, start - dst.numel(), dst.numel())?.reshape(dst.shape())?)
            };
            dsts[run.clone()].iter().map(part).collect()
        };
        for (item, part) in items[run.clone()].iter().zip(parts(staging)?) {
            copy(item, &part)?;
        }
        let batch = staging.narrow(0, 0, total)?.to_device(first.device())?;
        for (dst, part) in dsts[run.clone()].iter().zip(parts(&batch)?) {
            dst.copy_from(&part)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use folo_core::DType;

    use super::*;
    use crate::Error;
    use crate::test_device::{DEV, DOWNLOADS, UPLOADS, device, values};

    fn tensors(n: usize) -> Vec<Tensor> {
        (0..n).map(|i| Tensor::full([1 << 17], i as f32)).collect()
    }

    /// Whether `copy_each` left the calling thread for these `(destination, source)` pairs.
    fn left_the_thread(items: &[(Tensor, Tensor)]) -> bool {
        let here = std::thread::current().id();
        let elsewhere = std::sync::atomic::AtomicBool::new(false);
        copy_each(
            items,
            |(d, s)| (d, Some(s)),
            |_, _| Ok(false),
            |(_, s)| {
                assert!(!folo_core::is_grad_enabled());
                if std::thread::current().id() != here {
                    elsewhere.store(true, Ordering::Relaxed);
                }
                Ok(s.clone())
            },
        )
        .unwrap();
        elsewhere.into_inner()
    }

    #[test]
    fn only_disjoint_host_copies_run_in_parallel() {
        let cores = rayon::current_num_threads() > 1;
        let (dst, src) = (tensors(6), tensors(6));
        let pairs =
            |d: &[Tensor], s: &[Tensor]| d.iter().cloned().zip(s.iter().rev().cloned()).collect::<Vec<_>>();
        assert_eq!(left_the_thread(&pairs(&dst, &src)), cores);
        assert!(
            dst.iter()
                .zip(src.iter().rev())
                .all(|(d, s)| d.to_vec::<f32>().unwrap() == s.to_vec::<f32>().unwrap())
        );
        // A shared destination, and copies that read what others write, keep their order.
        assert!(!left_the_thread(&pairs(&[dst[0].clone(), dst[0].detach()], &src)));
        assert!(!left_the_thread(&pairs(&dst, &dst)));
        // Too little data.
        assert!(!left_the_thread(&[
            (Tensor::zeros([4]), Tensor::ones([4])),
            (Tensor::zeros([4]), Tensor::ones([4]))
        ]));
        copy_each(&[] as &[Tensor], |t| (t, None), |_, _| unreachable!(), |_| unreachable!()).unwrap();
    }

    #[test]
    fn the_first_error_in_order_is_returned() {
        let dst = tensors(8);
        let items: Vec<(usize, &Tensor)> = dst.iter().enumerate().collect();
        let err = copy_each(
            &items,
            |&(_, d)| (d, None),
            |&(i, _), _| if i % 3 == 2 { Err(Error::Invalid(format!("item {i}"))) } else { Ok(true) },
            |_| unreachable!(),
        );
        assert!(err.unwrap_err().to_string().contains("item 2"));
    }

    fn bits(t: &Tensor) -> Vec<u8> {
        t.to_cpu_storage().unwrap().as_bytes().to_vec()
    }

    /// Copy `pairs` with `copy_each` and return the number of uploads it took.
    fn uploads(pairs: &[(Tensor, Tensor)]) -> usize {
        let before = UPLOADS.load(Ordering::SeqCst);
        let read = |(d, s): &(Tensor, Tensor)| Ok(s.to_dtype(d.dtype())?);
        copy_each(pairs, |(d, s)| (d, Some(s)), |_, _| Ok(false), read).unwrap();
        UPLOADS.load(Ordering::SeqCst) - before
    }

    #[test]
    fn small_device_tensors_share_an_upload() {
        let _g = device(usize::MAX);
        let mut pairs = Vec::new();
        for (i, n) in [7usize, 1, 0, 64, 33, 5].into_iter().enumerate() {
            let src = Tensor::from_vec(values(n, i as u32), [n]).unwrap();
            pairs.push((Tensor::zeros_with([n], DType::F32, DEV).unwrap(), src));
        }
        // A view on the device, a transposed host source, F16 destinations of odd length, and a host destination.
        let wide = Tensor::zeros_with([4, 6], DType::F32, DEV).unwrap();
        let src = Tensor::from_vec(values(12, 9), [3, 4]).unwrap().transpose(0, 1).unwrap();
        pairs.push((wide.narrow(1, 2, 3).unwrap(), src));
        for n in [3usize, 1, 8] {
            let src = Tensor::from_vec(values(n, 5), [n]).unwrap();
            pairs.push((Tensor::zeros_with([n], DType::F16, DEV).unwrap(), src));
        }
        pairs.push((Tensor::zeros([5]), Tensor::from_vec(values(5, 1), [5]).unwrap()));
        // The empty tensor needs no copy and splits the F32 tensors into two runs.
        assert_eq!(uploads(&pairs), 3);
        for (d, s) in &pairs {
            assert_eq!(bits(d), bits(&s.to_dtype(d.dtype()).unwrap()));
        }
        assert_eq!(
            bits(&wide.narrow(1, 0, 2).unwrap()),
            [0; 32],
            "elements beside the view stay as they are"
        );
    }

    #[test]
    fn device_copies_keep_their_order() {
        let _g = device(usize::MAX);
        let full = |v: f32| Tensor::full([4], v);
        let on = |v: f32| full(v).to_device(DEV).unwrap();
        // Two host values for one device tensor: the last wins, as one at a time.
        let tied = on(0.0);
        uploads(&[(tied.clone(), full(1.0)), (on(0.0), full(2.0)), (tied.detach(), full(3.0))]);
        assert_eq!(tied.to_vec::<f32>().unwrap(), [3.0; 4]);
        // A value read from a tensor that an earlier item writes.
        let (a, b) = (on(0.0), on(1.0));
        assert_eq!(uploads(&[(a.clone(), full(5.0)), (b.clone(), a.clone())]), 1);
        assert_eq!(b.to_vec::<f32>().unwrap(), [5.0; 4]);
        // A value of the wrong shape is refused before anything is written.
        let pairs = [(a.clone(), full(7.0)), (b, Tensor::ones([3]))];
        assert!(copy_each(&pairs, |(d, s)| (d, Some(s)), |_, _| Ok(false), |(_, s)| Ok(s.clone())).is_err());
        assert_eq!(a.to_vec::<f32>().unwrap(), [5.0; 4]);
        assert_eq!(DOWNLOADS.load(Ordering::SeqCst), 3);
    }
}
