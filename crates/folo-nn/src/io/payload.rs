//! Tensor payloads on their way into a `.folo` file. Host tensors are written from their own storage. Device
//! tensors are read back in batches, each batch on a second thread while the one before it is written.

use std::io::Write;
use std::ops::Range;
use std::sync::mpsc::sync_channel;

use folo_core::{CpuStorage, Tensor, no_grad};

use super::safetensors::swap_le;
use crate::copy::{BATCH_BYTES, runs};
use crate::{Error, Result};

/// Host copy of a run of device tensors, end to end in row-major order.
fn read_back(run: &[&Tensor]) -> Result<CpuStorage> {
    if let [t] = run {
        return Ok(t.to_cpu_storage()?);
    }
    let _g = no_grad();
    let flat = run.iter().map(|t| t.reshape([t.numel()])).collect::<folo_core::Result<Vec<_>>>()?;
    Ok(Tensor::cat(&flat, 0)?.to_cpu_storage()?)
}

fn write_host(w: &mut dyn Write, t: &Tensor) -> Result<()> {
    let size = t.dtype().size_in_bytes();
    let io = |source| Error::Io { path: "<writer>".into(), source };
    let direct = t.with_view(|v| -> Result<bool> {
        let Some(r) = v.layout.contiguous_range() else { return Ok(false) };
        let bytes = v.storage.as_cpu("write")?.as_bytes();
        w.write_all(&swap_le(&bytes[r.start * size..r.end * size], size)).map_err(io)?;
        Ok(true)
    })?;
    if !direct {
        w.write_all(&swap_le(t.to_cpu_storage()?.as_bytes(), size)).map_err(io)?;
    }
    Ok(())
}

/// Write the elements of `tensors` to `w`, in order and without padding.
pub(super) fn write_all(w: &mut dyn Write, tensors: &[&Tensor]) -> Result<()> {
    write_batched(w, tensors, BATCH_BYTES)
}

fn write_batched(w: &mut dyn Write, tensors: &[&Tensor], limit: usize) -> Result<()> {
    let runs = runs(tensors, limit);
    let on_device = |r: &Range<usize>| !tensors[r.start].device().is_cpu();
    let mut put = |r: &Range<usize>, read: &mut dyn FnMut(&Range<usize>) -> Result<CpuStorage>| {
        let first = tensors[r.start];
        if !on_device(r) {
            return write_host(w, first);
        }
        w.write_all(&swap_le(read(r)?.as_bytes(), first.dtype().size_in_bytes()))
            .map_err(|source| Error::Io { path: "<writer>".into(), source })
    };
    if cfg!(target_arch = "wasm32") || runs.iter().filter(|r| on_device(r)).count() < 2 {
        return runs.iter().try_for_each(|r| put(r, &mut |r| read_back(&tensors[r.clone()])));
    }
    std::thread::scope(|s| {
        // One finished batch waits while the next is read back, so at most three are in host memory.
        let (tx, rx) = sync_channel(1);
        let batches: Vec<&[&Tensor]> =
            runs.iter().filter(|r| on_device(r)).map(|r| &tensors[r.clone()]).collect();
        s.spawn(move || {
            for batch in batches {
                let host = read_back(batch);
                let failed = host.is_err();
                // A closed channel means that writing failed, which ends the save.
                if tx.send(host).is_err() || failed {
                    return;
                }
            }
        });
        let mut next = |_: &Range<usize>| {
            rx.recv().unwrap_or_else(|_| Err(Error::Invalid("the checkpoint readback thread stopped".into())))
        };
        runs.iter().try_for_each(|r| put(r, &mut next))
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use folo_core::{DType, Shape};

    use super::*;
    use crate::test_device::{DEV, DOWNLOADS, device, values};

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

    fn reference(tensors: &[Tensor]) -> Vec<u8> {
        tensors.iter().flat_map(|t| t.to_cpu_storage().unwrap().as_bytes().to_vec()).collect()
    }

    fn written(tensors: &[Tensor], limit: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        write_batched(&mut out, &tensors.iter().collect::<Vec<_>>(), limit)?;
        Ok(out)
    }

    #[test]
    fn host_device_and_mixed_payloads_match_per_tensor_copies() {
        let _g = device(usize::MAX);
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
        let _g = device(usize::MAX);
        let on_device: Vec<Tensor> =
            (0..100).map(|i| Tensor::full([4], i as f32).to_device(DEV).unwrap()).collect();
        let refs: Vec<&Tensor> = on_device.iter().collect();
        assert_eq!(runs(&refs, 160), (0..10).map(|i| i * 10..(i + 1) * 10).collect::<Vec<_>>());
        written(&on_device, 160).unwrap();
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
            let _g = device(3);
            let t: Vec<Tensor> = (0..64).map(|_| Tensor::ones([4]).to_device(DEV).unwrap()).collect();
            assert!(written(&t, 16).unwrap_err().to_string().contains("device lost"));
            assert_eq!(DOWNLOADS.load(Ordering::SeqCst), 4);
            t
        };
        let _g = device(usize::MAX);
        let refs: Vec<&Tensor> = on_device.iter().collect();
        assert!(matches!(write_batched(&mut Full(40), &refs, 16), Err(Error::Io { .. })));
        assert!(DOWNLOADS.load(Ordering::SeqCst) < 64, "readbacks must stop once writing has failed");
    }
}
