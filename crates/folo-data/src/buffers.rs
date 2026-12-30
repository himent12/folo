//! Reuse of image-sized byte buffers on the data loader's threads.
//!
//! A sample allocates a few image-sized buffers (decoded images, resized images, the warped output) and drops them
//! a few milliseconds later. A fresh buffer of a megabyte or more is fresh memory from the system on Windows, and
//! its first writes fault every page in; with 8 to 16 loader threads doing that at once the faults serialise in
//! the kernel (measured on our test machine: 0.5-1 ms for a 1.2 MB buffer at 8-16 threads against 0.05-0.1 ms for
//! the same buffer reused; docs/notes/hill/r6-loader.md). Inside [`pooled`] (the loader's workers and collator),
//! [`zeroed`] and [`scratch`] take a buffer from a process-wide pool and [`recycle`] gives one back; elsewhere they
//! are a plain allocation and a drop. The pool holds at most [`MAX_BYTES`] and is emptied when the last pooled
//! thread leaves [`pooled`], so it never outlives the loader's threads.
//!
//! Only where a buffer comes from changes: [`zeroed`] is all zeros as `vec![0; len]` is, and [`scratch`] is used
//! only for buffers that are overwritten whole, so the bytes a kernel writes do not depend on the pool.

use std::cell::{Cell, RefCell};
use std::ops::{Deref, DerefMut};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The most bytes of free buffers the global pool keeps.
pub const MAX_BYTES: usize = 512 << 20;

/// Per-thread fast-path byte budget inside [`pooled`] before spilling to the global pool.
const TLS_POOL_MAX_BYTES: usize = 32 << 20;

/// Buffers below this size are allocated and dropped as usual (the allocator reuses small blocks cheaply).
const MIN_LEN: usize = 64 << 10;

/// Small reusable row/plan scratch limits per thread (kept warm across calls with zero mutex contention).
const TLS_SCRATCH_U8_SLOTS: usize = 4;
const TLS_SCRATCH_U8_MAX_BYTES: usize = 256 << 10;
const TLS_SCRATCH_U32_SLOTS: usize = 8;
const TLS_SCRATCH_U32_MAX_ELEMS: usize = 32 << 10;

struct Pool {
    free: Vec<Vec<u8>>,
    bytes: usize,
    /// Threads inside [`pooled`].
    users: usize,
}

#[derive(Default)]
struct TlsPool {
    free: Vec<Vec<u8>>,
    bytes: usize,
}

/// Maximum capacity of the per-thread reusable file-read buffer (keeps typical JPEGs warm with zero allocs).
const TLS_FILE_BUF_MAX_BYTES: usize = 4 << 20;
/// File-read buffers kept per thread: a mosaic holds four encoded files at once, and copy-paste one more.
const TLS_FILE_BUFS: usize = 5;
/// Maximum capacity of the per-thread reusable `box_downsample` buffer outside [`pooled`] (e.g. single-frame
/// inference `Letterbox`), avoiding repeated OS virtual page faults on Windows while bounding per-thread memory.
const TLS_BOX_BUF_MAX_BYTES: usize = 4 << 20;

#[derive(Default)]
pub(crate) struct TlsScratch {
    u8s: Vec<Vec<u8>>,
    u32s: Vec<Vec<u32>>,
    /// Idle file-read buffers.
    files: Vec<Vec<u8>>,
    box_buf: Vec<u8>,
}

static POOL: Mutex<Pool> = Mutex::new(Pool { free: Vec::new(), bytes: 0, users: 0 });
/// Total bytes retained across the global pool and every thread's `TLS_POOL`, enforcing [`MAX_BYTES`] process-wide.
static TOTAL_POOLED_BYTES: AtomicUsize = AtomicUsize::new(0);

fn try_reserve_pooled(cap: usize) -> bool {
    let mut cur = TOTAL_POOLED_BYTES.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur.checked_add(cap).filter(|&n| n <= MAX_BYTES) else {
            return false;
        };
        match TOTAL_POOLED_BYTES.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(now) => cur = now,
        }
    }
}

fn release_pooled(cap: usize) {
    if cap > 0 {
        TOTAL_POOLED_BYTES.fetch_sub(cap, Ordering::AcqRel);
    }
}

thread_local! {
    static POOLED: Cell<bool> = const { Cell::new(false) };
    static TLS_POOL: RefCell<TlsPool> = const { RefCell::new(TlsPool { free: Vec::new(), bytes: 0 }) };
    static TLS_SCRATCH: RefCell<TlsScratch> = const {
        RefCell::new(TlsScratch { u8s: Vec::new(), u32s: Vec::new(), files: Vec::new(), box_buf: Vec::new() })
    };
}

fn lock() -> std::sync::MutexGuard<'static, Pool> {
    POOL.lock().unwrap_or_else(|p| p.into_inner())
}

fn take_from(free: &mut Vec<Vec<u8>>, bytes: &mut usize, len: usize) -> Option<Vec<u8>> {
    // The smallest free buffer that holds `len` without wasting more than half of it, preferring buffers whose
    // initialised length already covers `len` so reuse needs zero zeroing.
    let best = free
        .iter()
        .enumerate()
        .filter(|(_, b)| b.capacity() >= len && b.capacity() <= len.saturating_mul(2))
        .min_by_key(|(_, b)| (b.capacity(), usize::from(b.len() < len)))
        .map(|(i, _)| i)?;
    let b = free.swap_remove(best);
    *bytes -= b.capacity();
    release_pooled(b.capacity());
    Some(b)
}

/// Runs `f` with buffer reuse on for the current thread.
pub(crate) fn pooled<R>(f: impl FnOnce() -> R) -> R {
    struct Leave(bool);
    impl Drop for Leave {
        fn drop(&mut self) {
            POOLED.with(|p| p.set(self.0));
            if !self.0 {
                TLS_POOL.with(|tp| {
                    let mut tp = tp.borrow_mut();
                    let released = std::mem::take(&mut tp.bytes);
                    tp.free = Vec::new();
                    release_pooled(released);
                });
                TLS_SCRATCH.with(|ts| *ts.borrow_mut() = TlsScratch::default());
                let mut pool = lock();
                pool.users -= 1;
                if pool.users == 0 {
                    let released = std::mem::take(&mut pool.bytes);
                    pool.free = Vec::new();
                    release_pooled(released);
                }
            }
        }
    }
    let was = POOLED.with(|p| p.replace(true));
    if !was {
        lock().users += 1;
    }
    let _leave = Leave(was);
    f()
}

/// The capacity a new buffer of `len` bytes gets: `len` rounded up to `2^k · {1, 1.25, 1.5, 1.75}`, so images of
/// nearby sizes can use each other's buffers.
fn class(len: usize) -> usize {
    let p = len.next_power_of_two();
    let quarter = (p / 8).max(1);
    len.div_ceil(quarter) * quarter
}

fn fit_len(mut b: Vec<u8>, len: usize) -> Vec<u8> {
    b.truncate(len);
    if b.len() < len {
        b.resize(len, 0);
    }
    b
}

/// A buffer of `len` bytes whose contents are unspecified (left over from an earlier use, or zeros): for a caller
/// that overwrites every byte.
pub(crate) fn scratch(len: usize) -> Vec<u8> {
    if len < MIN_LEN || !POOLED.with(|p| p.get()) {
        return vec![0; len];
    }
    let found = TLS_POOL
        .with(|tp| {
            let tp = &mut *tp.borrow_mut();
            take_from(&mut tp.free, &mut tp.bytes, len)
        })
        .or_else(|| {
            let pool = &mut *lock();
            take_from(&mut pool.free, &mut pool.bytes, len)
        });
    found.map_or_else(|| fit_len(Vec::with_capacity(class(len)), len), |b| fit_len(b, len))
}

/// A buffer of `len` zero bytes, as `vec![0; len]`.
pub(crate) fn zeroed(len: usize) -> Vec<u8> {
    let mut b = scratch(len);
    b.fill(0);
    b
}

/// Checks out a reusable byte buffer for `box_downsample` inside [`crate::resize::RowResizer`]: uses the
/// process pool inside [`pooled`], or a bounded per-thread TLS slot (up to 4 MiB) outside [`pooled`] so
/// single-frame inference avoids repeated OS page faults without unbounded memory growth.
pub(crate) fn scratch_box(len: usize) -> Vec<u8> {
    if POOLED.with(|p| p.get()) {
        return scratch(len);
    }
    if len == 0 || len > TLS_BOX_BUF_MAX_BYTES {
        return vec![0; len];
    }
    let taken = TLS_SCRATCH
        .try_with(|ts| {
            let mut ts = ts.borrow_mut();
            let cap = ts.box_buf.capacity();
            (cap >= len && cap <= TLS_BOX_BUF_MAX_BYTES).then(|| std::mem::take(&mut ts.box_buf))
        })
        .ok()
        .flatten();
    taken.map_or_else(
        || fit_len(Vec::with_capacity(class(len).min(TLS_BOX_BUF_MAX_BYTES).max(len)), len),
        |b| fit_len(b, len),
    )
}

/// Returns a buffer checked out by [`scratch_box`].
pub(crate) fn recycle_box(buf: Vec<u8>) {
    if POOLED.with(|p| p.get()) {
        recycle(buf);
        return;
    }
    let cap = buf.capacity();
    if cap == 0 || cap > TLS_BOX_BUF_MAX_BYTES {
        return;
    }
    let _ = TLS_SCRATCH.try_with(|ts| {
        let mut ts = ts.borrow_mut();
        if ts.box_buf.capacity() < cap {
            ts.box_buf = buf;
        }
    });
}

/// Gives `buf` back for reuse (on a pooled thread; elsewhere it is dropped).
pub(crate) fn recycle(buf: Vec<u8>) {
    let cap = buf.capacity();
    if cap < MIN_LEN || !POOLED.with(|p| p.get()) {
        return;
    }
    if !try_reserve_pooled(cap) {
        return;
    }
    let spilled = TLS_POOL.with(|tp| {
        let mut tp = tp.borrow_mut();
        if tp.bytes.checked_add(cap).is_some_and(|t| t <= TLS_POOL_MAX_BYTES) {
            tp.bytes += cap;
            tp.free.push(buf);
            None
        } else {
            Some(buf)
        }
    });
    if let Some(buf) = spilled {
        let mut pool = lock();
        if pool.users > 0 && pool.bytes.checked_add(cap).is_some_and(|t| t <= MAX_BYTES) {
            pool.bytes += cap;
            pool.free.push(buf);
        } else {
            release_pooled(cap);
        }
    }
}

pub(crate) trait ScratchElem: Copy + Default + 'static {
    const MAX_ELEMS: usize;
    const SLOTS: usize;
    fn pool(ts: &mut TlsScratch) -> &mut Vec<Vec<Self>>;
}

impl ScratchElem for u8 {
    const MAX_ELEMS: usize = TLS_SCRATCH_U8_MAX_BYTES;
    const SLOTS: usize = TLS_SCRATCH_U8_SLOTS;
    #[inline]
    fn pool(ts: &mut TlsScratch) -> &mut Vec<Vec<Self>> {
        &mut ts.u8s
    }
}

impl ScratchElem for u32 {
    const MAX_ELEMS: usize = TLS_SCRATCH_U32_MAX_ELEMS;
    const SLOTS: usize = TLS_SCRATCH_U32_SLOTS;
    #[inline]
    fn pool(ts: &mut TlsScratch) -> &mut Vec<Vec<Self>> {
        &mut ts.u32s
    }
}

/// Reusable per-thread scratch buffer checked out from TLS and returned on drop without truncating its
/// initialised length, so steady-state row/band scratch incurs zero allocations and zero zeroing.
pub(crate) struct ScratchBuf<T: ScratchElem> {
    buf: Vec<T>,
    len: usize,
}

impl<T: ScratchElem> ScratchBuf<T> {
    /// Empty handle that performs no TLS checkout until grown via [`ScratchBuf::ensure`].
    #[inline]
    pub(crate) const fn empty() -> Self {
        ScratchBuf { buf: Vec::new(), len: 0 }
    }

    /// Checks out a buffer with at least `len` accessible elements (contents unspecified).
    #[inline]
    pub(crate) fn new(len: usize) -> Self {
        if len == 0 {
            return Self::empty();
        }
        if len > T::MAX_ELEMS {
            return ScratchBuf { buf: vec![T::default(); len], len };
        }
        let mut buf = TLS_SCRATCH
            .try_with(|ts| {
                let mut ts = ts.borrow_mut();
                let pool = T::pool(&mut ts);
                let best = pool
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, v)| (usize::from(v.len() < len), v.capacity().abs_diff(len)))
                    .map(|(i, _)| i)?;
                Some(pool.swap_remove(best))
            })
            .ok()
            .flatten()
            .unwrap_or_default();
        if buf.len() < len {
            buf.resize(len, T::default());
        }
        ScratchBuf { buf, len }
    }

    /// Ensures at least `len` elements are accessible (contents unspecified) and returns `&mut [T]` of length `len`.
    #[inline]
    pub(crate) fn ensure(&mut self, len: usize) -> &mut [T] {
        if self.buf.is_empty() && len > 0 {
            *self = Self::new(len);
        } else {
            if self.buf.len() < len {
                self.buf.resize(len, T::default());
            }
            self.len = len;
        }
        &mut self.buf[..len]
    }
}

impl<T: ScratchElem> Deref for ScratchBuf<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        &self.buf[..self.len]
    }
}

impl<T: ScratchElem> DerefMut for ScratchBuf<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.buf[..self.len]
    }
}

impl<T: ScratchElem> Drop for ScratchBuf<T> {
    fn drop(&mut self) {
        let cap = self.buf.capacity();
        if cap == 0 || cap > T::MAX_ELEMS {
            return;
        }
        let buf = std::mem::take(&mut self.buf);
        let _ = TLS_SCRATCH.try_with(|ts| {
            let mut ts = ts.borrow_mut();
            let pool = T::pool(&mut ts);
            if pool.len() < T::SLOTS {
                pool.push(buf);
            } else if let Some((idx, smallest)) = pool.iter().enumerate().min_by_key(|(_, v)| v.capacity())
                && smallest.capacity() < cap
            {
                pool[idx] = buf;
            }
        });
    }
}

pub(crate) type ScratchU8 = ScratchBuf<u8>;
pub(crate) type ScratchU32 = ScratchBuf<u32>;

/// Checks out a reusable per-thread `u8` scratch buffer of `len` bytes.
#[inline]
pub(crate) fn scratch_u8(len: usize) -> ScratchU8 {
    ScratchU8::new(len)
}

/// Checks out a reusable per-thread `u32` scratch buffer of `len` elements.
#[inline]
pub(crate) fn scratch_u32(len: usize) -> ScratchU32 {
    ScratchU32::new(len)
}

/// A large file is read in pieces of this many bytes when it is read by several threads.
const PIECE: usize = 4 << 20;

/// [`std::fs::read`]. A large file that comes from the file cache (or from a drive about as fast) is read by several
/// threads, because then copying is what takes the time.
pub(crate) fn read_whole(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    use std::io::{Read, Seek};
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata().map_or(0, |m| m.len());
    if len >= 4 * PIECE as u64 {
        if let Some(bytes) = read_in_pieces(path, &mut file, len) {
            return Ok(bytes);
        }
        file.rewind()?;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len as usize)?;
    file.read_to_end(&mut out)?;
    Ok(out)
}

/// `None` when the file is slow to read or changing, or when a read fails: reading it in order then settles it.
fn read_in_pieces(path: &std::path::Path, file: &mut std::fs::File, len: u64) -> Option<Vec<u8>> {
    use rayon::prelude::*;
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::mem::MaybeUninit;
    /// A disk that takes longer for the first piece would only have to seek between several readers.
    const FAST: std::time::Duration = std::time::Duration::from_millis(4);

    fn fill(file: &mut File, at: usize, piece: &mut [MaybeUninit<u8>]) -> std::io::Result<()> {
        file.seek(SeekFrom::Start(at as u64))?;
        piece.chunks_mut(256 << 10).try_for_each(|part| {
            part.fill(MaybeUninit::new(0));
            // SAFETY: every byte of `part` was just set, and `u8` has the layout of `MaybeUninit<u8>`.
            file.read_exact(unsafe { &mut *(part as *mut [MaybeUninit<u8>] as *mut [u8]) })
        })
    }

    if cfg!(target_arch = "wasm32") || crate::par::is_serial() || rayon::current_num_threads() < 2 {
        return None;
    }
    let len = usize::try_from(len).ok()?;
    let mut out = Vec::new();
    out.try_reserve_exact(len).ok()?;
    let (first, rest) = out.spare_capacity_mut()[..len].split_at_mut_checked(PIECE)?;
    let start = std::time::Instant::now();
    fill(file, 0, first).ok()?;
    if start.elapsed() > FAST {
        return None;
    }
    rest.par_chunks_mut(PIECE)
        .enumerate()
        .try_for_each_init(
            || File::open(path),
            |f, (i, piece)| {
                fill(f.as_mut().map_err(|e| e.kind())?, (i + 1) * PIECE, piece).map_err(|e| e.kind())
            },
        )
        .ok()?;
    file.seek(SeekFrom::Start(len as u64)).ok()?;
    if file.read(&mut [0]).ok()? != 0 {
        return None;
    }
    // SAFETY: `first` and all of `rest`, so `len` bytes, were set.
    unsafe { out.set_len(len) };
    Some(out)
}

/// Reads `path` into a reusable per-thread buffer, avoiding a fresh heap allocation per image file on worker threads.
/// Give it back with [`recycle_file`].
pub(crate) fn read_file(path: &std::path::Path) -> crate::error::Result<Vec<u8>> {
    use std::io::Read;
    let io = |e| crate::error::DataError::io(path, e);
    let mut file = crate::guard::check(path).and_then(|_| std::fs::File::open(path)).map_err(io)?;
    let mut buf = TLS_SCRATCH.try_with(|ts| ts.borrow_mut().files.pop()).ok().flatten().unwrap_or_default();
    // `File::read_to_end` queries file size once and uses fallible `try_reserve(len + 1)`, so steady-state
    // reused buffers incur zero allocations and zero extra metadata syscalls while huge files fail cleanly.
    match file.read_to_end(&mut buf) {
        Ok(_) => Ok(buf),
        Err(e) => {
            recycle_file(buf);
            Err(io(e))
        }
    }
}

/// Gives a [`read_file`] buffer back to this thread.
pub(crate) fn recycle_file(mut buf: Vec<u8>) {
    let cap = buf.capacity();
    if cap == 0 || cap > TLS_FILE_BUF_MAX_BYTES {
        return;
    }
    buf.clear();
    let _ = TLS_SCRATCH.try_with(|ts| {
        let files = &mut ts.borrow_mut().files;
        if files.len() < TLS_FILE_BUFS {
            files.push(buf);
        } else if let Some(smallest) = files.iter_mut().min_by_key(|f| f.capacity())
            && smallest.capacity() < cap
        {
            *smallest = buf;
        }
    });
}

/// [`read_file`], with the buffer given back after `f` has used the bytes.
pub(crate) fn read_file_bytes<R>(
    path: &std::path::Path,
    f: impl FnOnce(&[u8]) -> crate::error::Result<R>,
) -> crate::error::Result<R> {
    let buf = read_file(path)?;
    let out = f(&buf);
    recycle_file(buf);
    out
}

#[cfg(test)]
pub(crate) static TEST_POOL_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_whole_reads_large_files_exactly() {
        let dir = folo_test_support::TestDir::new("read-whole");
        for len in [0usize, 1000, (16 << 20) - 1, (17 << 20) + 12_345] {
            let (path, want) = (dir.join("f"), (0..len).map(|i| (i * 7 + i / 251) as u8).collect::<Vec<_>>());
            std::fs::write(&path, &want).unwrap();
            assert!(read_whole(&path).unwrap() == want, "{len}");
            let pieces = || read_in_pieces(&path, &mut std::fs::File::open(&path).unwrap(), len as u64);
            assert!(pieces().is_none_or(|got| len >= PIECE && got == want), "{len}");
            assert!(crate::par::serial(pieces).is_none());
        }
        assert_eq!(read_whole(&dir.join("absent")).unwrap_err().kind(), std::io::ErrorKind::NotFound);
        assert_eq!(read_whole(dir.path()).is_err(), std::fs::read(dir.path()).is_err());
    }

    #[test]
    fn classes_pooled_scratch_and_file_buf_reuse() {
        assert_eq!(
            (class(1 << 20), class((1 << 20) + 1), class(640 * 480 * 3), class(640 * 640 * 3)),
            (1 << 20, 5 << 18, 1 << 20, 5 << 18)
        );
        for len in [MIN_LEN, 100_000, 921_600, 3_000_001] {
            assert!(class(len) >= len && class(len) < len + len / 4 + 1);
        }

        fn check_reuse<T: ScratchElem + PartialEq>(hi: usize, lo: usize, fill: T) {
            let p = {
                let mut s = ScratchBuf::<T>::new(hi);
                s.fill(fill);
                s.as_ptr()
            };
            for len in [lo, hi] {
                let s = ScratchBuf::<T>::new(len);
                assert!(s.as_ptr() == p && s.iter().all(|&v| v == fill));
            }
        }
        check_reuse(1920, 1200, 0xABu8);
        check_reuse(4096, 2048, 0xCAFE_BABEu32);

        let dir = folo_test_support::TestDir::new("folo-data-read-file-bytes");
        let (big, small) = (dir.path().join("big.bin"), dir.path().join("small.bin"));
        let big_data: Vec<u8> = (0..12_000usize).map(|i| (i.wrapping_mul(31) & 0xFF) as u8).collect();
        let small_data: Vec<u8> = (0..1_024usize).map(|i| (i.wrapping_mul(17) & 0xFF) as u8).collect();
        std::fs::write(&big, &big_data).unwrap();
        std::fs::write(&small, &small_data).unwrap();

        let _guard = TEST_POOL_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let len = 300_000;
        recycle(scratch(len));
        pooled(|| {
            let mut a = zeroed(len);
            a.fill(7);
            let ptr = a.as_ptr();
            recycle(a);
            let b = zeroed(len - 1000);
            assert!(b.as_ptr() == ptr && b.len() == len - 1000 && b.iter().all(|&v| v == 0));
            recycle(b);
            let c = scratch(len);
            assert!(c.as_ptr() == ptr && c.len() == len && c[..len - 1000].iter().all(|&v| v == 0));
            recycle(c);
            assert!(TOTAL_POOLED_BYTES.load(Ordering::Acquire) >= len);
            let third = scratch(len / 3);
            assert_ne!(third.as_ptr(), ptr);

            let read_ptr = |p: &std::path::Path, want: &[u8]| {
                read_file_bytes(p, |bytes| {
                    assert_eq!(bytes, want);
                    Ok(bytes.as_ptr())
                })
                .unwrap()
            };
            let first = read_ptr(&big, &big_data);
            assert_eq!((read_ptr(&small, &small_data), read_ptr(&big, &big_data)), (first, first));
        });
        assert_eq!(
            (
                TOTAL_POOLED_BYTES.load(Ordering::Acquire),
                TLS_SCRATCH.with(|ts| ts.borrow().files.iter().map(Vec::capacity).max().unwrap_or(0)),
                TLS_SCRATCH.with(|ts| ts.borrow().box_buf.capacity()),
            ),
            (0, 0, 0)
        );

        // Outside `pooled()`, `scratch_box`/`recycle_box` reuses a bounded per-thread TLS slot
        // without retaining buffers above `TLS_BOX_BUF_MAX_BYTES`.
        let p_box = {
            let mut b = scratch_box(640 * 360 * 3);
            b.fill(0x5A);
            let p = b.as_ptr();
            recycle_box(b);
            p
        };
        let b2 = scratch_box(640 * 360 * 3);
        assert_eq!(b2.as_ptr(), p_box);
        recycle_box(b2);
        // A large cached frame (<= 4 MiB) must still be reused by subsequent smaller frames.
        let p_large = {
            let b = scratch_box(3_500_000);
            let p = b.as_ptr();
            recycle_box(b);
            p
        };
        let b_small = scratch_box(200 * 1024);
        assert_eq!(b_small.as_ptr(), p_large);
        assert_eq!(b_small.len(), 200 * 1024);
        recycle_box(b_small);
        let huge = scratch_box(TLS_BOX_BUF_MAX_BYTES + 1024);
        assert_eq!(huge.len(), TLS_BOX_BUF_MAX_BYTES + 1024);
        recycle_box(huge);
        assert!(TLS_SCRATCH.with(|ts| ts.borrow().box_buf.capacity()) <= TLS_BOX_BUF_MAX_BYTES);
        // Clean TLS state via `pooled` exit.
        pooled(|| {});
        assert_eq!(TLS_SCRATCH.with(|ts| ts.borrow().box_buf.capacity()), 0);
    }
}
