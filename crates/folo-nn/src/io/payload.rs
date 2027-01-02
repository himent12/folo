//! Tensor payloads on their way into a `.folo` file. Device tensors are read back in batches, each batch on a second
//! thread while the one before it is written. Host tensors go from their own storage straight into a [`Sink::Own`]
//! writer, and by way of one reused buffer into a caller's.

use std::borrow::Cow;
use std::io::Write;
use std::ops::Range;
use std::sync::mpsc::sync_channel;

use folo_core::{CpuStorage, DType, Tensor, no_grad};

use super::safetensors::swap_le;
use crate::copy::{BATCH_BYTES, nbytes, runs};
use crate::{Error, Result};

/// Whose writer receives the payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::io) enum Sink {
    /// A file or byte buffer of this module. It never touches a tensor or the thread pool, so it may run while the
    /// storage it reads is locked.
    Own,
    /// Any other writer. It could use the tensors or the thread pool, so it runs while none of them is locked.
    Caller,
}

/// A tensor of the file, with the dtype its header entry declares.
pub(in crate::io) struct Entry<'a> {
    pub name: &'a str,
    pub tensor: &'a Tensor,
    pub dtype: DType,
}

/// Defines compact payload writer helpers while preserving doc comments.
macro_rules! payload_fns {
    ($($tt:tt)*) => { $($tt)* };
}

impl Entry<'_> {
    payload_fns! {
        pub fn nbytes(&self) -> usize { self.tensor.numel() * self.dtype.size_in_bytes() }
        /// Another handle can convert a tensor in place after the header is written.
        fn check(&self, dtype: DType) -> Result<()> {
            if dtype != self.dtype { return Err(Error::Invalid(format!("tensor `{}` changed from {} to {dtype} while it was being saved", self.name, self.dtype))); }
            Ok(())
        }
        /// Little-endian bytes of `elements` of `host`, which holds this tensor.
        fn bytes<'b>(&self, host: &'b CpuStorage, elements: Range<usize>) -> Result<Cow<'b, [u8]>> {
            self.check(host.dtype())?;
            let size = self.dtype.size_in_bytes();
            let bytes = host.as_bytes().get(elements.start * size..elements.end * size).filter(|b| b.len() == self.tensor.numel() * size)
                .ok_or_else(|| Error::Invalid(format!("tensor `{}` changed its size while it was being saved", self.name)))?;
            Ok(swap_le(bytes, size))
        }
    }
}

payload_fns! {
    fn put(w: &mut dyn Write, bytes: &[u8]) -> Result<()> { w.write_all(bytes).map_err(Error::write) }
    /// Host copy of a run of device tensors, end to end in row-major order.
    fn read_back(run: &[&Entry<'_>]) -> Result<CpuStorage> {
        let _g = no_grad();
        let host = match run {
            [e] => e.tensor.to_cpu_storage()?,
            _ => Tensor::cat(&run.iter().map(|e| e.tensor.reshape([e.tensor.numel()])).collect::<folo_core::Result<Vec<_>>>()?, 0)?.to_cpu_storage()?,
        };
        run.iter().try_for_each(|e| e.check(host.dtype()))?;
        Ok(host)
    }
    /// Write a host tensor. `buffer` is empty or holds an earlier tensor.
    fn write_host(w: &mut dyn Write, e: &Entry<'_>, sink: Sink, buffer: &mut Vec<u8>) -> Result<()> {
        let contiguous = e.tensor.with_view(|v| -> Result<bool> {
            let Some(elements) = v.layout.contiguous_range() else { return Ok(false) };
            let bytes = e.bytes(v.storage.as_cpu("write")?, elements)?;
            if sink == Sink::Own { put(w, &bytes)?; } else { buffer.clear(); buffer.extend_from_slice(&bytes); }
            Ok(true)
        })?;
        if !contiguous { put(w, &e.bytes(&e.tensor.to_cpu_storage()?, 0..e.tensor.numel())?) }
        else if sink == Sink::Caller { put(w, buffer) }
        else { Ok(()) }
    }
    /// Write the elements of `entries` to `w`, in order and without padding.
    pub(super) fn write_all(w: &mut dyn Write, entries: &[Entry<'_>], sink: Sink) -> Result<()> { write_batched(w, entries, sink, BATCH_BYTES) }
}

fn write_batched(w: &mut dyn Write, entries: &[Entry<'_>], sink: Sink, limit: usize) -> Result<()> {
    // Empty tensors have no payload.
    let entries: Vec<&Entry<'_>> = entries.iter().filter(|e| e.tensor.numel() > 0).collect();
    let runs = runs(&entries.iter().map(|e| e.tensor).collect::<Vec<_>>(), limit);
    // Several tensors are always a device batch, even if another handle moves one to the host meanwhile.
    let on_device = |r: &Range<usize>| r.len() > 1 || !entries[r.start].tensor.device().is_cpu();
    let (device, host): (Vec<_>, Vec<_>) = runs.iter().cloned().partition(on_device);
    let batches: Vec<&[&Entry<'_>]> = device.iter().map(|r| &entries[r.clone()]).collect();
    let buffered = host.iter().map(|r| entries[r.start].tensor).filter(|t| t.is_contiguous());
    let mut buffer = match sink {
        Sink::Own => Vec::new(),
        Sink::Caller => Vec::with_capacity(buffered.map(nbytes).max().unwrap_or(0)),
    };
    let mut put_all = |next: &mut dyn FnMut(&[&Entry<'_>]) -> Result<CpuStorage>| -> Result<()> {
        let mut device = device.iter().peekable();
        for r in &runs {
            if device.next_if_eq(&r).is_some() {
                let batch = next(&entries[r.clone()])?;
                put(w, &swap_le(batch.as_bytes(), batch.dtype().size_in_bytes()))?;
            } else {
                write_host(w, entries[r.start], sink, &mut buffer)?;
            }
        }
        Ok(())
    };
    if cfg!(target_arch = "wasm32") || batches.len() < 2 {
        return put_all(&mut read_back);
    }
    std::thread::scope(|s| {
        // One finished batch waits while the next is read back, so at most three are in host memory.
        let (tx, rx) = sync_channel(1);
        let read_all = move || {
            for batch in batches {
                let host = read_back(batch);
                let failed = host.is_err();
                // A closed channel means that writing failed, which ends the save.
                if tx.send(host).is_err() || failed {
                    return;
                }
            }
        };
        let Ok(reader) = std::thread::Builder::new().name("folo-readback".into()).spawn_scoped(s, read_all)
        else {
            // No thread to spare: read each batch when its turn comes.
            return put_all(&mut read_back);
        };
        let stopped = || Error::Invalid("the checkpoint readback thread stopped".into());
        let written = put_all(&mut |_| rx.recv().unwrap_or_else(|_| Err(stopped())));
        // The reader may be waiting to hand over a batch. Joining it here turns its panic into an error.
        drop(rx);
        let read = reader.join().map_err(|_| stopped());
        written.and(read)
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;
    use std::sync::mpsc;
    use std::time::Duration;

    use folo_core::{Device, Shape};
    use folo_test_support::TestDir;
    use rayon::prelude::*;

    use super::*;
    use crate::io::safetensors::{self, write_file, write_to};
    use crate::test_device::{DEV, DOWNLOADS, Failure, device, values};

    fn mixed_tensors() -> Vec<Tensor> {
        let mut out = Vec::new();
        for (i, n) in [7usize, 1, 0, 64, 33, 100, 5, 5, 40, 3].into_iter().enumerate() {
            out.push(Tensor::from_vec(values(n, i as u32), [n]).unwrap());
        }
        let base = Tensor::from_vec(values(60, 99), [3, 4, 5]).unwrap();
        out.push(base.transpose(0, 2).unwrap());
        out.push(base.narrow(0, 1, 1).unwrap());
        out.push(base);
        for n in [3usize, 1, 0, 8] {
            out.push(Tensor::from_vec(values(n, 5), [n]).unwrap().to_dtype(DType::F16).unwrap());
        }
        out.push(Tensor::from_vec(vec![1u8, 2, 3], [3]).unwrap());
        out.push(Tensor::from_vec(vec![-7i64], Shape::scalar()).unwrap());
        out
    }

    /// The little-endian elements of every tensor.
    fn reference(tensors: &[Tensor]) -> Vec<u8> {
        let mut out = Vec::new();
        for t in tensors {
            let host = t.to_cpu_storage().unwrap();
            for element in host.as_bytes().chunks(t.dtype().size_in_bytes()) {
                if cfg!(target_endian = "big") {
                    out.extend(element.iter().rev());
                } else {
                    out.extend(element);
                }
            }
        }
        out
    }

    fn entries(tensors: &[Tensor]) -> Vec<Entry<'_>> {
        tensors.iter().map(|tensor| Entry { name: "t", tensor, dtype: tensor.dtype() }).collect()
    }

    /// What either kind of sink receives.
    fn written(tensors: &[Tensor], limit: usize) -> Result<Vec<u8>> {
        let (mut own, mut callers) = (Vec::new(), Vec::new());
        write_batched(&mut own, &entries(tensors), Sink::Own, limit)?;
        write_batched(&mut callers, &entries(tensors), Sink::Caller, limit)?;
        assert_eq!(own, callers);
        Ok(own)
    }

    #[test]
    fn host_device_and_mixed_payloads_match_per_tensor_copies() {
        let _g = device(None);
        let cpu = mixed_tensors();
        let want = reference(&cpu);
        for limit in [0, 4, 64, 256, 1 << 20] {
            assert_eq!(written(&cpu, limit).unwrap(), want, "host, limit {limit}");
            let on_device: Vec<Tensor> = cpu.iter().map(|t| t.to_device(DEV).unwrap()).collect();
            assert_eq!(written(&on_device, limit).unwrap(), want, "device, limit {limit}");
            let alternate: Vec<Tensor> = cpu
                .iter()
                .enumerate()
                .map(|(i, t)| if i % 3 == 0 { t.clone() } else { t.to_device(DEV).unwrap() })
                .collect();
            assert_eq!(written(&alternate, limit).unwrap(), want, "mixed, limit {limit}");
        }
    }

    #[test]
    fn small_device_tensors_share_a_readback() {
        let _g = device(None);
        let on_device: Vec<Tensor> =
            (0..100).map(|i| Tensor::full([4], i as f32).to_device(DEV).unwrap()).collect();
        let refs: Vec<&Tensor> = on_device.iter().collect();
        assert_eq!(runs(&refs, 160), (0..10).map(|i| i * 10..(i + 1) * 10).collect::<Vec<_>>());
        write_batched(&mut Vec::new(), &entries(&on_device), Sink::Own, 160).unwrap();
        assert_eq!(DOWNLOADS.load(Ordering::SeqCst), 10);
        // A tensor larger than a batch is read back alone.
        assert_eq!(runs(&refs[..3], 8), [0..1, 1..2, 2..3]);
    }

    #[test]
    fn a_failed_readback_or_write_ends_the_save() {
        struct Full(usize);
        impl Write for Full {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0 = self.0.checked_sub(b.len()).ok_or(std::io::ErrorKind::StorageFull)?;
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let on_device: Vec<Tensor> = {
            let _g = device(Some((3, Failure::Error)));
            let t: Vec<Tensor> = (0..64).map(|_| Tensor::ones([4]).to_device(DEV).unwrap()).collect();
            assert!(written(&t, 16).unwrap_err().to_string().contains("device lost"));
            assert_eq!(DOWNLOADS.load(Ordering::SeqCst), 4);
            t
        };
        let _g = device(None);
        let err = write_batched(&mut Full(40), &entries(&on_device), Sink::Caller, 16);
        assert!(matches!(err, Err(Error::Io { .. })));
        assert!(DOWNLOADS.load(Ordering::SeqCst) < 64, "readbacks must stop once writing has failed");
    }

    #[test]
    fn a_failed_readback_leaves_the_old_file_and_no_temporary_one() {
        let dir = TestDir::new("nn-payload-readback");
        let path = dir.join("w.folo");
        std::fs::write(&path, "old").unwrap();
        for (failure, message) in
            [(Failure::Error, "device lost"), (Failure::Panic, "readback thread stopped")]
        {
            let _g = device(Some((1, failure)));
            // Three tensors of more than half a batch each, so three readbacks.
            let big = |i| (format!("t{i}"), Tensor::zeros_with([5 << 20], DType::U8, DEV).unwrap());
            let err = write_file(&path, None, &[big(0), big(1), big(2)]).unwrap_err().to_string();
            assert!(err.contains(message), "{err}");
            assert_eq!(std::fs::read(&path).unwrap(), b"old");
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1, "a temporary file is left");
        }
    }

    /// Calls `on_write` with the number of the call and what it received.
    struct Hook<F>(usize, F);
    impl<F: FnMut(usize, &[u8])> Write for Hook<F> {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0 += 1;
            (self.1)(self.0, b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_writer_may_change_the_tensors_and_use_the_pool() {
        let (done, finished) = mpsc::channel();
        std::thread::spawn(move || {
            let t = Tensor::from_vec(values(1 << 16, 3), [1 << 16]).unwrap();
            let (alias, want) = (t.clone(), reference(std::slice::from_ref(&t)));
            let mut payload = Vec::new();
            let mut w = Hook(0, |call: usize, b: &[u8]| {
                // The first two calls bring the header and its length.
                if call > 2 {
                    payload.extend_from_slice(b);
                    alias.fill_assign(7.0).unwrap();
                    (0..64).into_par_iter().for_each(|_| assert_eq!(alias.to_vec::<f32>().unwrap()[0], 7.0));
                }
            });
            safetensors::write(&mut w, None, &[("t".into(), t)]).unwrap();
            done.send(payload == want).unwrap();
        });
        let same = finished.recv_timeout(Duration::from_secs(30)).expect("the save is deadlocked");
        assert!(same, "the file holds the values from before the write");
    }

    #[test]
    fn a_tensor_converted_during_the_save_is_an_error() {
        let _g = device(None);
        for (sink, dev, strided) in [
            (Sink::Own, Device::Cpu, false),
            (Sink::Caller, Device::Cpu, false),
            (Sink::Own, Device::Cpu, true),
            (Sink::Caller, DEV, false),
        ] {
            let tensor = || Tensor::ones([8, 4]).to_device(dev).unwrap();
            let (a, b) = (tensor(), tensor());
            let saved = if strided { b.t().unwrap() } else { b.clone() };
            // Converted while the header is written, so after its entries were made.
            let mut w = Hook(0, |call: usize, _: &[u8]| {
                if call == 1 {
                    b.to_dtype_(DType::F16).unwrap();
                }
            });
            let err = write_to(&mut w, None, &[("a".into(), a), ("b".into(), saved)], sink).unwrap_err();
            assert!(err.to_string().contains("tensor `b` changed from"), "{err}");
        }
    }
}
