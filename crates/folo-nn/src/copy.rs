//! Copies into many tensors at once: loading weights, optimizer state and EMAs. Also the batches in which small device
//! tensors move to and from the host.

use std::collections::HashSet;
use std::ops::Range;

use folo_core::{DType, Device, Storage, Tensor, no_grad};
use rayon::prelude::*;

use crate::Result;

/// Fewer bytes than this are copied on the calling thread: waking the pool would cost more.
const PAR_BYTES: usize = 1 << 20;

/// Most bytes one device batch holds, unless a single tensor is larger. Well below the 128 MiB storage binding
/// every WebGPU adapter has, and small enough that a transfer needs little extra device memory.
pub(crate) const BATCH_BYTES: usize = 8 << 20;

/// Bytes of the elements of `t`. A broadcast view can have more elements than fit in memory.
pub(crate) fn nbytes(t: &Tensor) -> usize {
    t.numel().saturating_mul(t.dtype().size_in_bytes())
}

/// Split `tensors` into host tensors (alone) and runs of device tensors of one device and dtype that hold at most
/// `limit` bytes (or one larger tensor).
pub(crate) fn runs(tensors: &[&Tensor], limit: usize) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    let mut held = 0usize;
    for (i, t) in tensors.iter().enumerate() {
        let bytes = nbytes(t);
        if let Some(run) = out.last_mut() {
            let head = tensors[run.start];
            if !t.device().is_cpu()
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

/// Elements of the largest of `batches` whose destinations have this dtype.
fn largest_batch(dsts: &[&Tensor], batches: &[Range<usize>], dtype: DType) -> usize {
    let numel = |r: &Range<usize>| dsts[r.clone()].iter().map(|t| t.numel()).sum::<usize>();
    batches.iter().filter(|r| dsts[r.start].dtype() == dtype).map(numel).max().unwrap_or(0)
}

/// Copy the host tensor `src` into the host tensor `dst` without leaving this thread, or return `false` for tensors
/// that need [`Tensor::copy_from`].
fn copy_here(dst: &Tensor, src: &Tensor) -> Result<bool> {
    if dst.shape() != src.shape() {
        return Ok(false);
    }
    src.with_view(|v| {
        let (Some(elements), Storage::Cpu(host)) = (v.layout.contiguous_range(), v.storage) else {
            return Ok(false);
        };
        if host.dtype() != dst.dtype() {
            return Ok(false);
        }
        let size = host.dtype().size_in_bytes();
        let bytes = &host.as_bytes()[elements.start * size..elements.end * size];
        Ok(dst.try_copy_from_float_bytes(bytes, host.dtype())?)
    })
}

/// Copy a value into a tensor for every item. `ends(item)` is the tensor written and, if the value is a tensor
/// already, the one read. `direct(item, host)` may write the value into `host`, a host tensor with the destination's
/// shape and dtype, and return `true`; it must stay on its thread. Otherwise `read(item)` gives the value.
///
/// From [`PAR_BYTES`] on, host destinations are written in parallel if every value is on the host too and no other
/// item reads or writes their storages. Otherwise all items go in order, so the last write to a shared tensor wins;
/// consecutive small device tensors then share one upload. The error returned is that of the first failing item in
/// order. A parallel run has then still copied others.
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
        && rayon::current_num_threads() > 1
        && dsts.iter().fold(0usize, |sum, t| sum.saturating_add(nbytes(t))) >= PAR_BYTES
        && dsts.iter().all(|t| t.device().is_cpu() && written.insert(t.storage_ptr_id()))
        && srcs.iter().flatten().all(|t| t.device().is_cpu() && !written.contains(&t.storage_ptr_id()));
    if parallel {
        // A copy or cast that splits into pool jobs while it holds a lock could be made to wait for another item's
        // lock. So each item here stays on its thread, and what needs more than that follows one at a time.
        let on_this_thread = |i: usize| -> Result<bool> {
            let _g = no_grad();
            if direct(&items[i], dsts[i])? {
                return Ok(true);
            }
            let simple = |src: &Tensor| src.is_contiguous() && src.dtype() == dsts[i].dtype();
            Ok(srcs[i].is_none_or(simple) && copy_here(dsts[i], &read(&items[i])?)?)
        };
        let done: Vec<Result<bool>> =
            folo_core::cpu::in_pool(|| (0..items.len()).into_par_iter().map(on_this_thread).collect());
        for (i, done) in done.into_iter().enumerate() {
            if !done? {
                copy(&items[i], dsts[i])?;
            }
        }
        return Ok(());
    }
    let runs = runs(&dsts, BATCH_BYTES);
    // A source on the device can be the destination of an earlier item in the run.
    let batched =
        |r: &Range<usize>| r.len() > 1 && srcs[r.clone()].iter().flatten().all(|t| t.device().is_cpu());
    let batches: Vec<Range<usize>> = runs.iter().filter(|r| batched(r)).cloned().collect();
    // Reused, so that a load holds one batch in host memory rather than one buffer for every batch.
    let mut staging: Option<Tensor> = None;
    for run in runs {
        if !batched(&run) {
            run.into_iter().try_for_each(|i| copy(&items[i], dsts[i]))?;
            continue;
        }
        let _g = no_grad();
        let first = dsts[run.start];
        let staging = match &mut staging {
            Some(t) if t.dtype() == first.dtype() => t,
            other => {
                let numel = largest_batch(&dsts, &batches, first.dtype());
                other.insert(Tensor::zeros_with([numel], first.dtype(), Device::Cpu)?)
            }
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
        let total = dsts[run.clone()].iter().map(|t| t.numel()).sum();
        let batch = staging.narrow(0, 0, total)?.to_device(first.device())?;
        for (dst, part) in dsts[run.clone()].iter().zip(parts(&batch)?) {
            dst.copy_from(&part)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    use folo_core::Shape;

    use super::*;
    use crate::Error;
    use crate::test_device::{DEV, DOWNLOADS, UPLOADS, device, in_threads, values};

    fn tensors(n: usize) -> Vec<Tensor> {
        (0..n).map(|i| Tensor::full([1 << 17], i as f32)).collect()
    }

    /// Whether `copy_each` left the calling thread for these `(destination, source)` pairs.
    fn left_the_thread(items: &[(Tensor, Tensor)]) -> bool {
        let here = std::thread::current().id();
        let elsewhere = AtomicBool::new(false);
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
        // A device destination or source would block a worker for every transfer.
        {
            let _g = device(None);
            let on: Vec<Tensor> = src.iter().map(|t| t.to_device(DEV).unwrap()).collect();
            assert!(!left_the_thread(&pairs(&dst, &on)));
            assert!(!left_the_thread(&pairs(&on, &src)));
            assert_eq!(dst[0].to_vec::<f32>().unwrap()[0], 5.0);
        }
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
        let _g = device(None);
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
        // One for the F32 tensors, the empty one among them, and one for the F16 tensors.
        assert_eq!(uploads(&pairs), 2);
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
        let _g = device(None);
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

    #[test]
    fn staging_fits_the_largest_batch_of_its_dtype() {
        let _g = device(None);
        let on = |n: usize, dtype| Tensor::zeros_with([n], dtype, DEV).unwrap();
        let dsts = [on(4096, DType::U8), on(4096, DType::U8), on(3, DType::F32), on(5, DType::F32)];
        let dsts: Vec<&Tensor> = dsts.iter().collect();
        let batches = runs(&dsts, BATCH_BYTES);
        assert_eq!(batches, [0..2, 2..4]);
        assert_eq!(
            [DType::U8, DType::F32, DType::I64].map(|d| largest_batch(&dsts, &batches, d)),
            [8192, 8, 0]
        );
    }

    /// Values that a parallel run has to leave to `copy_from`: other dtypes, strided and broadcast sources, and
    /// empty tensors, which are validated on every path.
    #[test]
    fn every_kind_of_host_value_is_copied_on_any_thread_count() {
        let big = Tensor::from_vec(values(1 << 19, 1), [1 << 9, 1 << 10]).unwrap();
        let srcs = [
            big.clone(),
            big.t().unwrap(),
            big.narrow(1, 3, 500).unwrap(),
            Tensor::from_vec(values(5, 2), [5]).unwrap(),
            Tensor::from_vec(vec![-3i64, 9], [2]).unwrap(),
            Tensor::from_vec(vec![7u8, 8, 9], [3]).unwrap(),
            big.narrow(0, 0, 1).unwrap().to_dtype(DType::F16).unwrap(),
            Tensor::zeros([0, 4]),
            Tensor::from_vec(vec![2.5f32], Shape::scalar()).unwrap(),
        ];
        for threads in [1, 4] {
            let pairs: Vec<(Tensor, Tensor)> = srcs
                .iter()
                .map(|s| (Tensor::zeros_with(s.shape(), s.dtype(), Device::Cpu).unwrap(), s.clone()))
                .collect();
            let copy = |pairs: &[(Tensor, Tensor)]| {
                let read = |(_, s): &(Tensor, Tensor)| Ok(s.clone());
                in_threads(threads, || copy_each(pairs, |(d, s)| (d, Some(s)), |_, _| Ok(false), read))
            };
            copy(&pairs).unwrap();
            pairs.iter().for_each(|(d, s)| assert_eq!(bits(d), bits(s), "{threads} threads"));
            let mismatched = |n: usize| (Tensor::zeros([0, 4]), Tensor::zeros([n, 3]));
            for n in [0, 2] {
                let pairs = [&pairs[..], &[mismatched(n)]].concat();
                assert!(copy(&pairs).is_err(), "[{n}, 3] into [0, 4], {threads} threads");
            }
        }
    }

    /// Many items read one source while another thread keeps asking for its write lock.
    #[test]
    fn a_waiting_writer_does_not_stall_a_parallel_run() {
        let (done, finished) = mpsc::channel();
        std::thread::spawn(move || {
            let src = Tensor::full([1 << 18], 1.0);
            let pairs: Vec<_> = (0..16).map(|_| (Tensor::zeros([1 << 18]), src.clone())).collect();
            let stop = AtomicBool::new(false);
            std::thread::scope(|s| {
                s.spawn(|| {
                    while !stop.load(Ordering::Relaxed) {
                        src.fill_assign(1.0).unwrap();
                    }
                });
                for _ in 0..20 {
                    let read = |(_, s): &(Tensor, Tensor)| Ok(s.clone());
                    in_threads(4, || copy_each(&pairs, |(d, s)| (d, Some(s)), |_, _| Ok(false), read))
                        .unwrap();
                }
                stop.store(true, Ordering::Relaxed);
            });
            done.send(pairs.iter().all(|(d, _)| d.to_vec::<f32>().unwrap().iter().all(|&v| v == 1.0)))
                .unwrap();
        });
        assert!(finished.recv_timeout(Duration::from_secs(30)).expect("the copies are deadlocked"));
    }
}
