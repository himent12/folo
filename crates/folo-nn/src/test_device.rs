//! A device for unit tests whose buffers are host storages, so its results must equal the CPU's bit for bit. It counts
//! transfers and can fail a readback.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use folo_core::backend::{Backend, View, register_backend};
use folo_core::cpu::CpuBackend;
use folo_core::{CpuStorage, DType, Device, DeviceStorage, Error, Layout, Result, Storage};

pub(crate) const DEV: Device = Device::Gpu(9);
pub(crate) static UPLOADS: AtomicUsize = AtomicUsize::new(0);
pub(crate) static DOWNLOADS: AtomicUsize = AtomicUsize::new(0);
/// Downloads that succeed before one fails.
static FAIL_AFTER: AtomicUsize = AtomicUsize::new(usize::MAX);
static PANICS: AtomicBool = AtomicBool::new(false);
static LOCK: Mutex<()> = Mutex::new(());

/// How a readback fails.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Failure {
    Error,
    Panic,
}

struct HostDevice;

fn wrap(s: Storage) -> Storage {
    Storage::Device(DeviceStorage::new(DEV, s.dtype(), s.len(), s))
}

fn host(s: &Storage) -> &Storage {
    let Storage::Device(d) = s else { panic!("a host storage reached the device") };
    d.downcast_ref().expect("wrapped by `wrap`")
}

impl Backend for HostDevice {
    fn name(&self) -> &'static str {
        "host-device"
    }
    fn full(&self, _: Device, dtype: DType, len: usize, v: f64) -> Result<Storage> {
        Ok(wrap(CpuBackend.full(Device::Cpu, dtype, len, v)?))
    }
    fn upload(&self, _: Device, data: &CpuStorage) -> Result<Storage> {
        UPLOADS.fetch_add(1, Ordering::SeqCst);
        Ok(wrap(CpuBackend.upload(Device::Cpu, data)?))
    }
    fn download(&self, src: View<'_>) -> Result<CpuStorage> {
        if DOWNLOADS.fetch_add(1, Ordering::SeqCst) >= FAIL_AFTER.load(Ordering::SeqCst) {
            assert!(!PANICS.load(Ordering::SeqCst), "device lost");
            return Err(Error::Backend { backend: "test", msg: "device lost".into() });
        }
        CpuBackend.download(View::new(host(src.storage), src.layout))
    }
    fn copy_strided(&self, src: View<'_>) -> Result<Storage> {
        Ok(wrap(CpuBackend.copy_strided(View::new(host(src.storage), src.layout))?))
    }
    fn copy_into(&self, dst: &mut Storage, to: &Layout, src: View<'_>) -> Result<()> {
        let Storage::Device(d) = dst else { panic!("a host storage reached the device") };
        CpuBackend.copy_into(d.downcast_mut().expect("wrapped"), to, View::new(host(src.storage), src.layout))
    }
    fn cast(&self, src: View<'_>, dtype: DType) -> Result<Storage> {
        Ok(wrap(CpuBackend.cast(View::new(host(src.storage), src.layout), dtype)?))
    }
}

/// Register the device with its counters at zero; `failure` is the number of downloads that succeed before one fails.
/// Tests that use it run one at a time while they hold the guard.
pub(crate) fn device(failure: Option<(usize, Failure)>) -> MutexGuard<'static, ()> {
    let guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    register_backend(DEV, Arc::new(HostDevice)).unwrap();
    UPLOADS.store(0, Ordering::SeqCst);
    DOWNLOADS.store(0, Ordering::SeqCst);
    FAIL_AFTER.store(failure.map_or(usize::MAX, |f| f.0), Ordering::SeqCst);
    PANICS.store(failure.is_some_and(|f| f.1 == Failure::Panic), Ordering::SeqCst);
    guard
}

/// Bit patterns a copy could disturb: signed zeros, NaN payloads, infinities, subnormals.
pub(crate) fn values(n: usize, seed: u32) -> Vec<f32> {
    let special = [0x8000_0000, 0x7fc0_1234, 0xffa0_0001, 0x7f80_0000, 0xff80_0000, 1, 0x0000_0000];
    (0..n as u32)
        .map(|i| f32::from_bits(*special.get(i as usize).unwrap_or(&(i.wrapping_mul(2_654_435_761) ^ seed))))
        .collect()
}

pub(crate) fn in_threads<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(f)
}
