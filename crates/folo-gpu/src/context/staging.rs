//! New upload buffers, replaced when the CPU can hardly write to them.
//!
//! wgpu puts upload buffers into video memory that the CPU writes directly. Without resizable BAR that window is
//! 256 MiB for all processes on a GPU. Once they have fragmented it, NVIDIA's Linux driver maps a block in pieces, and
//! the kernel makes such a mapping uncached: writes fall from gigabytes to between 10 and 200 MB/s until it is freed.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use super::GpuContext;
use crate::error::Result;

const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::MAP_WRITE.union(wgpu::BufferUsages::COPY_SRC);
/// Smaller buffers share small blocks, which find a gap.
const CHECK_FROM: u64 = 4 << 20;
/// Bytes per second. Uncached memory stayed below 175 MB/s, other memory above 1.4 GB/s even while the PCIe link slept.
/// A crowded card can bring a single write down to 210 MB/s, so it takes several slow ones.
const SLOW: f64 = 300e6;
const SAMPLE: usize = 64 << 10;
/// The whole window without resizable BAR. When it is full, the driver takes system memory.
const WINDOW: u64 = 256 << 20;
/// Mapping a buffer no work uses takes one poll, unless another thread's poll picked up the callback.
const MAP_TIMEOUT: Duration = Duration::from_secs(1);

fn slow(bytes: u64, took: Duration) -> bool {
    bytes as f64 / took.as_secs_f64() < SLOW
}

/// Makes buffers of `size` bytes until one is not slow. The slow ones are kept until then, so that each new one gets
/// other memory. `None` when making one fails, or when the slow ones and the caller's would no longer fit in `WINDOW`:
/// then the last one can't have been in it.
fn first_fast<T>(
    size: u64,
    mut make: impl FnMut() -> Option<T>,
    mut is_slow: impl FnMut(&T) -> bool,
) -> Option<T> {
    let mut kept = Vec::new();
    while (kept.len() as u64 + 1) * size <= WINDOW {
        let buf = make()?;
        if !is_slow(&buf) {
            return Some(buf);
        }
        kept.push(buf);
    }
    None
}

/// Whether the map callback reports success. Another thread's poll can pick it up and still be on its way to it.
fn wait_mapped(mapped: &Receiver<bool>, mut poll: impl FnMut() -> bool) -> bool {
    let started = Instant::now();
    while started.elapsed() < MAP_TIMEOUT && poll() {
        match mapped.recv_timeout(Duration::from_millis(1)) {
            Err(RecvTimeoutError::Timeout) => {}
            result => return result == Ok(true),
        }
    }
    false
}

impl GpuContext {
    /// A new staging buffer of `size` bytes, mapped for writing.
    pub(super) fn new_staging(&self, label: &'static str, size: u64) -> Result<wgpu::Buffer> {
        let started = Instant::now();
        let buf = self.create_buf_oom_guarded(label, size, USAGE, true)?;
        // wgpu fills the buffer with zeros, so making a slow one takes long. Other causes are ruled out by a write.
        if size < CHECK_FROM || !slow(size, started.elapsed()) || !self.writes_slowly(&buf) {
            return Ok(buf);
        }
        let faster = self.faster_staging(label, size, |b| self.writes_slowly(b));
        self.check_lost()?;
        Ok(faster.unwrap_or(buf))
    }

    /// A mapped staging buffer that `is_slow` accepts. It gets each one with its first `SAMPLE` bytes mapped.
    fn faster_staging(
        &self,
        label: &'static str,
        size: u64,
        mut is_slow: impl FnMut(&wgpu::Buffer) -> bool,
    ) -> Option<wgpu::Buffer> {
        // Unmapped at first: mapping only the sample keeps wgpu from filling a slow buffer with zeros.
        let make = || {
            let buf = self.try_create_buf_oom(label, size, USAGE, false).ok()?;
            self.map_for_writing(&buf, SAMPLE as u64).then_some(buf)
        };
        let check = |buf: &wgpu::Buffer| {
            let slow = is_slow(buf);
            buf.unmap();
            slow
        };
        first_fast(size, make, check).filter(|buf| self.map_for_writing(buf, size))
    }

    /// Maps the first `len` bytes of a buffer no submitted work uses.
    fn map_for_writing(&self, buf: &wgpu::Buffer, len: u64) -> bool {
        let (done, mapped) = mpsc::channel();
        buf.slice(..len).map_async(wgpu::MapMode::Write, move |r| _ = done.send(r.is_ok()));
        wait_mapped(&mapped, || self.poll_checked(wgpu::PollType::Poll).is_ok())
    }

    /// Whether three writes to the start of a mapped buffer are all slow. One alone can be interrupted.
    fn writes_slowly(&self, buf: &wgpu::Buffer) -> bool {
        let Ok(_access) = self.device_use() else { return false };
        let zeros = vec![0; SAMPLE];
        (0..3).all(|_| {
            buf.slice(..SAMPLE as u64).get_mapped_range_mut().is_ok_and(|mut view| {
                let started = Instant::now();
                view.slice(..).copy_from_slice(&zeros);
                slow(SAMPLE as u64, started.elapsed())
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    #[test]
    fn slow_buffers_are_kept_until_a_fast_one_is_found() {
        let (made, alive) = (Cell::new(0), Rc::new(()));
        let make = || {
            made.set(made.get() + 1);
            Some((made.get(), alive.clone()))
        };
        let found = first_fast(20 << 20, make, |b| b.0 < 4).unwrap();
        assert_eq!((found.0, made.get()), (4, 4));
        assert_eq!(Rc::strong_count(&alive), 2, "the slow ones are freed with the search");
        let most = Cell::new(0);
        let all_slow = |_: &(i32, Rc<()>)| {
            most.set(most.get().max(Rc::strong_count(&alive) - 1));
            true
        };
        drop(found);
        assert!(first_fast(20 << 20, || Some((0, alive.clone())), all_slow).is_none());
        assert_eq!(most.get(), 12, "the caller's and 11 more fit the window, the 12th does not");
        for (mib, tries) in [(80, 3), (128, 2), (160, 1), (256, 1), (300, 0)] {
            made.set(0);
            assert!(first_fast(mib << 20, make, |_| true).is_none());
            assert_eq!(made.get(), tries, "{mib} MiB");
        }
        assert!(first_fast(20 << 20, || None::<()>, |_| true).is_none());
    }

    #[test]
    fn the_speed_limit_lies_between_uncached_and_sleeping_links() {
        let second = Duration::from_secs(1);
        assert!(slow(9_000_000, second) && slow(175_000_000, second));
        assert!(!slow(1_444_000_000, second) && !slow(SAMPLE as u64, Duration::ZERO));
    }

    #[test]
    fn a_replacement_buffer_is_mapped_and_uploads() {
        let Some(ctx) = crate::tests::ctx() else { return };
        let size = 5 << 20;
        let mut checked = 0;
        let second = |buf: &wgpu::Buffer| {
            buf.slice(..SAMPLE as u64)
                .get_mapped_range_mut()
                .unwrap()
                .slice(..)
                .copy_from_slice(&[7; SAMPLE]);
            checked += 1;
            checked < 2
        };
        let buf = ctx.faster_staging("folo-gpu staging test", size, second).expect("the second buffer");
        assert_eq!(checked, 2);
        let bytes: Vec<u8> = (0..size as u32 / 4).flat_map(u32::to_le_bytes).collect();
        buf.slice(..).get_mapped_range_mut().unwrap().slice(..).copy_from_slice(&bytes);
        buf.unmap();
        let out = ctx.alloc(size).unwrap();
        ctx.copy_recorded(&buf, 0, out.raw(), 0, size);
        assert!(ctx.read(out.raw(), 0, size).unwrap() == bytes);
        assert!(
            ctx.faster_staging("folo-gpu staging test", 129 << 20, |_| true).is_none(),
            "the caller keeps its own"
        );
    }

    #[test]
    fn a_late_map_callback_is_waited_for() {
        let (done, mapped) = mpsc::channel();
        let mut polls = 0;
        let third = || {
            polls += 1;
            if polls == 3 {
                done.send(true).unwrap();
            }
            true
        };
        assert!(wait_mapped(&mapped, third), "another thread runs the callback after this one's second poll");
        assert_eq!(polls, 3);
        done.send(false).unwrap();
        assert!(!wait_mapped(&mapped, || true), "mapping failed");
        assert!(!wait_mapped(&mapped, || false), "the device is lost");
        drop(done);
        assert!(!wait_mapped(&mapped, || true), "the callback was dropped");
    }
}
