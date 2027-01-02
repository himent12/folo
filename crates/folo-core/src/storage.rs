//! Raw element buffers behind tensors.

use std::any::{Any, TypeId};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use half::f16;

use crate::shared::{Shared, recycle};
use crate::{DType, Device, Error, Result};

/// A host buffer of one dtype.
#[derive(Clone, Debug, PartialEq)]
pub enum CpuStorage {
    F32(Vec<f32>),
    F16(Vec<f16>),
    U8(Vec<u8>),
    U32(Vec<u32>),
    I64(Vec<i64>),
}

/// Run `$body` with `$v` bound to the inner `Vec` of a [`CpuStorage`], whatever its dtype.
#[macro_export]
#[doc(hidden)]
macro_rules! with_cpu_storage {
    ($s:expr, $v:ident => $body:expr) => {
        match $s {
            $crate::CpuStorage::F32($v) => $body,
            $crate::CpuStorage::F16($v) => $body,
            $crate::CpuStorage::U8($v) => $body,
            $crate::CpuStorage::U32($v) => $body,
            $crate::CpuStorage::I64($v) => $body,
        }
    };
}

macro_rules! storage_fns {
    ($($($doc:literal)? $(#[$m:meta])* $vis:vis fn $name:ident $(<$($g:ident : $b:path),*>)? ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* })*) => {
        $($(#[doc = $doc])? $(#[$m])* $vis fn $name $(<$($g : $b),*>)? ($($args)*) $(-> $ret)? { $($body)* })*
    };
}

impl CpuStorage {
    storage_fns! {
        "The element type." pub fn dtype(&self) -> DType { match self { Self::F32(_) => DType::F32, Self::F16(_) => DType::F16, Self::U8(_) => DType::U8, Self::U32(_) => DType::U32, Self::I64(_) => DType::I64 } }
        "Number of elements." pub fn len(&self) -> usize { with_cpu_storage!(self, v => v.len()) }
        "True if there are no elements." pub fn is_empty(&self) -> bool { self.len() == 0 }
        "Raw little-endian bytes (on little-endian hosts) of the buffer." pub fn as_bytes(&self) -> &[u8] { with_cpu_storage!(self, v => bytemuck::cast_slice(v)) }
        "The `f32` slice, or a dtype error naming `op`." pub fn as_f32(&self, op: &'static str) -> Result<&[f32]> { match self { Self::F32(v) => Ok(v), s => Err(Error::DTypeMismatch { op, expected: DType::F32, got: s.dtype() }) } }
        "The mutable `f32` slice, or a dtype error naming `op`." pub fn as_f32_mut(&mut self, op: &'static str) -> Result<&mut [f32]> { match self { Self::F32(v) => Ok(v), s => Err(Error::DTypeMismatch { op, expected: DType::F32, got: s.dtype() }) } }
    }

    /// A buffer of `len` copies of `value` (converted to `dtype`).
    pub fn full(dtype: DType, len: usize, value: f64) -> Self {
        match dtype {
            DType::F32 => Self::F32(vec![value as f32; len]),
            DType::F16 => Self::F16(vec![f16::from_f64(value); len]),
            DType::U8 => Self::U8(vec![value as u8; len]),
            DType::U32 => Self::U32(vec![value as u32; len]),
            DType::I64 => Self::I64(vec![value as i64; len]),
        }
    }

    /// A buffer from raw native-endian bytes (`bytes.len()` must be a multiple of element size).
    pub fn from_bytes(bytes: &[u8], dtype: DType) -> Result<Self> {
        if !bytes.len().is_multiple_of(dtype.size_in_bytes()) {
            return Err(Error::invalid_arg(
                "from_bytes",
                format!("{} bytes is not a multiple of the {dtype} element size", bytes.len()),
            ));
        }
        Ok(match dtype {
            DType::F32 => Self::F32(bytemuck::pod_collect_to_vec(bytes)),
            DType::F16 => Self::F16(bytemuck::pod_collect_to_vec(bytes)),
            DType::U8 => Self::U8(bytes.to_vec()),
            DType::U32 => Self::U32(bytemuck::pod_collect_to_vec(bytes)),
            DType::I64 => Self::I64(bytemuck::pod_collect_to_vec(bytes)),
        })
    }
}

/// A buffer owned by a device backend (opaque to folo-core).
pub struct DeviceStorage {
    device: Device,
    dtype: DType,
    len: usize,
    buffer: Box<dyn Any + Send + Sync>,
}

impl DeviceStorage {
    /// Wrap a backend buffer holding `len` elements of `dtype` on `device`.
    pub fn new(device: Device, dtype: DType, len: usize, buffer: impl Any + Send + Sync) -> Self {
        DeviceStorage { device, dtype, len, buffer: Box::new(buffer) }
    }
    storage_fns! {
        "The device." pub fn device(&self) -> Device { self.device }
        "The element type." pub fn dtype(&self) -> DType { self.dtype }
        "Number of elements." pub fn len(&self) -> usize { self.len }
        "True if there are no elements." pub fn is_empty(&self) -> bool { self.len == 0 }
        "The backend buffer, if it is a `T`." pub fn downcast_ref<T: Any>(&self) -> Option<&T> { self.buffer.downcast_ref() }
        "The backend buffer, mutably, if it is a `T`." pub fn downcast_mut<T: Any>(&mut self) -> Option<&mut T> { self.buffer.downcast_mut() }
    }
}

impl std::fmt::Debug for DeviceStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DeviceStorage({:?}, {:?}, len {})", self.device, self.dtype, self.len)
    }
}

/// The buffer behind one or more tensors.
#[derive(Debug)]
pub enum Storage {
    /// Host memory.
    Cpu(CpuStorage),
    /// Memory owned by a registered device backend.
    Device(DeviceStorage),
}

impl Storage {
    storage_fns! {
        "The element type." pub fn dtype(&self) -> DType { match self { Self::Cpu(s) => s.dtype(), Self::Device(s) => s.dtype() } }
        "The device." pub fn device(&self) -> Device { match self { Self::Cpu(_) => Device::Cpu, Self::Device(s) => s.device() } }
        "Number of elements." pub fn len(&self) -> usize { match self { Self::Cpu(s) => s.len(), Self::Device(s) => s.len() } }
        "True if there are no elements." pub fn is_empty(&self) -> bool { self.len() == 0 }
        "The host buffer, or `NotSupported` for device storage." pub fn as_cpu(&self, op: &'static str) -> Result<&CpuStorage> { match self { Self::Cpu(s) => Ok(s), Self::Device(_) => Err(Error::NotSupported { op, backend: "cpu" }) } }
        "The host buffer mutably, or `NotSupported` for device storage." pub fn as_cpu_mut(&mut self, op: &'static str) -> Result<&mut CpuStorage> { match self { Self::Cpu(s) => Ok(s), Self::Device(_) => Err(Error::NotSupported { op, backend: "cpu" }) } }
    }
}

fn clear_cached<T: Default>(flag: &AtomicBool, slot: &Mutex<T>) {
    if flag.load(Ordering::Acquire) {
        let old = {
            let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
            flag.store(false, Ordering::Release);
            std::mem::take(&mut *g)
        };
        drop(old);
    }
}

type DerivedEntry = (TypeId, u64, Arc<dyn Any + Send + Sync>);
const DERIVED_KEPT: usize = 2;

/// Values derived from a storage's data, made under the read lock and cleared under the write lock.
#[derive(Default)]
pub(crate) struct Derived {
    entries: Mutex<Vec<DerivedEntry>>,
    non_empty: AtomicBool,
}

impl Derived {
    pub(crate) fn get_or_make<T: Any + Send + Sync>(&self, key: u64, make: impl FnOnce() -> T) -> Arc<T> {
        let lock = || self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let id = TypeId::of::<T>();
        let find = |l: &[DerivedEntry]| {
            l.iter().find(|e| e.0 == id && e.1 == key).and_then(|e| e.2.clone().downcast::<T>().ok())
        };
        if self.non_empty.load(Ordering::Acquire)
            && let Some(v) = find(&lock())
        {
            return v;
        }
        let v = Arc::new(make());
        let mut l = lock();
        if let Some(kept) = find(&l) {
            return kept;
        }
        if l.len() >= DERIVED_KEPT {
            l.remove(0);
        }
        l.push((id, key, v.clone()));
        self.non_empty.store(true, Ordering::Release);
        v
    }
}

impl std::fmt::Debug for Derived {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Derived({})", self.entries.lock().map_or(0, |l| l.len()))
    }
}

static STORAGE_WRITE_EPOCH: AtomicU64 = AtomicU64::new(0);
#[inline]
pub(crate) fn write_epoch() -> u64 {
    STORAGE_WRITE_EPOCH.load(Ordering::Acquire)
}

pub(crate) struct StorageCell {
    data: RwLock<Storage>,
    derived: Derived,
    f16_cache: Mutex<Option<(u64, Shared<StorageCell>)>>,
    has_f16: AtomicBool,
    version: AtomicU64,
    write_gen: AtomicU64,
    device: AtomicU64,
    dtype: AtomicU8,
}

recycle!(StorageCell);

const DTYPES: [DType; 5] = [DType::F32, DType::F16, DType::U8, DType::U32, DType::I64];
/// Index of `d` in [`DTYPES`].
#[inline]
fn encode_dtype(d: DType) -> u8 {
    match d {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::U8 => 2,
        DType::U32 => 3,
        DType::I64 => 4,
    }
}
fn encode_device(d: Device) -> u64 {
    match d {
        Device::Cpu => 0,
        Device::Gpu(i) => i as u64 + 1,
    }
}

impl StorageCell {
    pub fn new(s: Storage) -> Self {
        let (device, dtype) =
            (AtomicU64::new(encode_device(s.device())), AtomicU8::new(encode_dtype(s.dtype())));
        StorageCell {
            data: RwLock::new(s),
            derived: Derived::default(),
            f16_cache: Mutex::new(None),
            has_f16: AtomicBool::new(false),
            version: AtomicU64::new(0),
            write_gen: AtomicU64::new(0),
            device,
            dtype,
        }
    }

    storage_fns! {
        #[inline] pub fn dtype(&self) -> DType { DTYPES[self.dtype.load(Ordering::Acquire) as usize] }
        #[inline] pub fn device(&self) -> Device { match self.device.load(Ordering::Acquire) { 0 => Device::Cpu, i => Device::Gpu((i - 1) as usize) } }
        pub fn derived(&self) -> &Derived { &self.derived }
        pub fn version(&self) -> u64 { self.version.load(Ordering::Acquire) }
        pub(crate) fn write_generation(&self) -> u64 { self.write_gen.load(Ordering::Acquire) }
        pub fn read(&self) -> RwLockReadGuard<'_, Storage> { self.data.read().unwrap_or_else(|e| e.into_inner()) }
        pub fn write(&self) -> RwLockWriteGuard<'_, Storage> { self.write_inner(true) }
        pub fn write_unversioned(&self) -> RwLockWriteGuard<'_, Storage> { self.write_inner(false) }
    }

    pub fn try_read(&self) -> Option<RwLockReadGuard<'_, Storage>> {
        match self.data.try_read() {
            Ok(g) => Some(g),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    /// Take the backing CPU `F32` buffer when exclusively owned (`&mut self`) and its length
    /// matches `expected_len`, leaving an empty `Vec` behind without touching version or caches.
    pub(crate) fn try_take_cpu_f32(&mut self, expected_len: usize) -> Option<Vec<f32>> {
        let storage = self.data.get_mut().unwrap_or_else(|e| e.into_inner());
        match storage {
            Storage::Cpu(CpuStorage::F32(v)) if v.len() == expected_len => Some(std::mem::take(v)),
            _ => None,
        }
    }

    pub fn replace(&self, guard: &mut RwLockWriteGuard<'_, Storage>, new: Storage) {
        let (device, dtype) = (new.device(), new.dtype());
        let old = std::mem::replace(&mut **guard, new);
        self.device.store(encode_device(device), Ordering::Release);
        self.dtype.store(encode_dtype(dtype), Ordering::Release);
        if let Storage::Cpu(CpuStorage::F32(v)) = old {
            crate::cpu::recycle(v);
        }
    }

    fn lock_f16(&self) -> std::sync::MutexGuard<'_, Option<(u64, Shared<StorageCell>)>> {
        self.f16_cache.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn hit_f16(slot: &Option<(u64, Shared<StorageCell>)>, ver: u64) -> Option<&Shared<StorageCell>> {
        slot.as_ref().filter(|(v, c)| *v == ver && c.version() == 0).map(|(_, c)| c)
    }

    #[inline]
    pub fn has_f16_cache(&self) -> bool {
        self.has_f16.load(Ordering::Acquire)
    }

    pub(crate) fn has_valid_f16(&self, _guard: &RwLockReadGuard<'_, Storage>) -> bool {
        self.has_f16.load(Ordering::Acquire) && Self::hit_f16(&self.lock_f16(), self.version()).is_some()
    }

    pub(crate) fn install_f16(
        &self,
        guard: &RwLockReadGuard<'_, Storage>,
        expected_ver: u64,
        storage: Storage,
    ) -> bool {
        if storage.dtype() != DType::F16
            || storage.device() != guard.device()
            || storage.len() != guard.len()
            || self.version() != expected_ver
        {
            return false;
        }
        let mut slot = self.lock_f16();
        if self.version() != expected_ver || Self::hit_f16(&slot, expected_ver).is_some() {
            return false;
        }
        *slot = Some((expected_ver, Shared::new(StorageCell::new(storage))));
        self.has_f16.store(true, Ordering::Release);
        true
    }

    pub(crate) fn get_or_make_f16(
        &self,
        _guard: &RwLockReadGuard<'_, Storage>,
        make: impl FnOnce() -> Result<Storage>,
    ) -> Result<Shared<StorageCell>> {
        let ver = self.version();
        if self.has_f16.load(Ordering::Acquire)
            && let Some(c) = Self::hit_f16(&self.lock_f16(), ver).cloned()
        {
            return Ok(c);
        }
        let f16_cell = Shared::new(StorageCell::new(make()?));
        let mut slot = self.lock_f16();
        if let Some(c) = Self::hit_f16(&slot, ver).cloned() {
            return Ok(c);
        }
        *slot = Some((ver, f16_cell.clone()));
        self.has_f16.store(true, Ordering::Release);
        Ok(f16_cell)
    }

    fn write_inner(&self, bump_version: bool) -> RwLockWriteGuard<'_, Storage> {
        // Bump `version` and `STORAGE_WRITE_EPOCH` before waiting on `data.write()` so readers
        // building derived caches can observe a queued writer (`tests/derived.rs`), then bump
        // `write_gen` under the exclusive write lock so zero-copy leaf readers detect every
        // completed write (`write()` and `write_unversioned()`) without a pre-lock race.
        if bump_version {
            self.version.fetch_add(1, Ordering::Release);
        }
        STORAGE_WRITE_EPOCH.fetch_add(1, Ordering::Release);
        let g = self.data.write().unwrap_or_else(|e| e.into_inner());
        self.write_gen.fetch_add(1, Ordering::Release);
        clear_cached(&self.derived.non_empty, &self.derived.entries);
        clear_cached(&self.has_f16, &self.f16_cache);
        g
    }

    pub fn mark_modified(&self) {
        self.version.fetch_add(1, Ordering::Release);
        self.write_gen.fetch_add(1, Ordering::Release);
        STORAGE_WRITE_EPOCH.fetch_add(1, Ordering::Release);
    }
}

impl Drop for StorageCell {
    fn drop(&mut self) {
        if let Storage::Cpu(CpuStorage::F32(v)) = self.data.get_mut().unwrap_or_else(|e| e.into_inner()) {
            crate::cpu::recycle(std::mem::take(v));
        }
    }
}
