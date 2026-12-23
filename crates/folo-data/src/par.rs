//! Row parallelism that can be switched off per thread.
//!
//! Image kernels (resize, warp, HSV, collation) split work by rows with rayon. Inside the [`crate::DataLoader`] the
//! worker threads already provide the parallelism, so they mark themselves serial and the kernels run single-threaded
//! there instead of oversubscribing the machine.

use rayon::prelude::*;
use std::cell::Cell;

thread_local! {
    static SERIAL: Cell<bool> = const { Cell::new(false) };
}

/// Work (in output bytes) below which kernels never bother with rayon.
const PAR_THRESHOLD_BYTES: usize = 64 * 1024;

/// Runs `f` with row parallelism disabled on the current thread.
pub fn serial<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            SERIAL.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(SERIAL.with(|s| s.replace(true)));
    f()
}

/// Whether the current thread is in [`serial`] mode.
pub fn is_serial() -> bool {
    SERIAL.with(|s| s.get())
}

/// Calls `f(y, row)` for each `row_len`-sized chunk of `buf`, in parallel when it is worth it.
pub(crate) fn for_rows<T, F>(buf: &mut [T], row_len: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    for_bands(buf, row_len, |y0, band| {
        for (i, r) in band.chunks_mut(row_len).enumerate() {
            f(y0 + i, r);
        }
    });
}

/// Choose a Rayon row-band height that keeps high-core-count CPUs (e.g. 28 threads) saturated on
/// 640×640 and 1280×720 frames without over-splitting on 1–8 threads.
#[inline]
pub(crate) fn band_rows(rows: usize, row_bytes: usize, max_band_bytes: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let by_bytes = (max_band_bytes / row_bytes.max(1)).max(1);
    let min_rows = (4 * 1024 / row_bytes.max(1)).max(1);
    let by_threads = (rows / (threads * 2)).max(min_rows);
    by_bytes.min(by_threads).max(1)
}

/// Calls `f(y0, band)` for bands of whole `row_len`-sized rows of `buf` (`y0` is the band's first row), in parallel
/// when it is worth it: one band holding every row on a [`serial`] thread or for a small buffer, else bands of
/// at most about 16 KiB (finer on high-thread-count pools). For kernels that keep scratch buffers across the rows of a band.
pub(crate) fn for_bands<T, F>(buf: &mut [T], row_len: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    if row_len == 0 {
        return;
    }
    if std::mem::size_of_val(buf) < PAR_THRESHOLD_BYTES || is_serial() || rayon::current_num_threads() <= 1 {
        f(0, buf);
    } else {
        let rows = buf.len() / row_len;
        let rows_per_task = band_rows(rows, row_len * std::mem::size_of::<T>(), 16 * 1024);
        buf.par_chunks_mut(row_len * rows_per_task)
            .enumerate()
            .for_each(|(t, chunk)| f(t * rows_per_task, chunk));
    }
}
