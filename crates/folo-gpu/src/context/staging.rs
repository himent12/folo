//! New upload buffers, replaced when the CPU can hardly write to them.
//!
//! wgpu puts upload buffers into video memory that the CPU writes directly. Without resizable BAR that window is
//! 256 MiB for all processes on a GPU. Once they have fragmented it, NVIDIA's Linux driver maps a block in pieces, and
//! the kernel makes such a mapping uncached: writes fall from gigabytes to between 10 and 200 MB/s until it is freed.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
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

fn slow(bytes: u64, took: Duration) -> bool {
    bytes as f64 / took.as_secs_f64() < SLOW
}

/// Makes buffers of `size` bytes until one is not slow. The slow ones are kept until then, so that each new one gets
/// other memory. `None` when making one fails or `WINDOW` is used up, counting the slow buffer the caller holds.
fn first_fast<T>(
    size: u64,
    mut make: impl FnMut() -> Option<T>,
    mut is_slow: impl FnMut(&T) -> bool,
) -> Option<T> {
    let mut kept = Vec::new();
    while (kept.len() as u64 + 2) * size <= WINDOW {
        let buf = make()?;
        if !is_slow(&buf) {
            return Some(buf);
        }
        kept.push(buf);
    }
    None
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
        Ok(self.faster_staging(label, size).unwrap_or(buf))
    }

    fn faster_staging(&self, label: &'static str, size: u64) -> Option<wgpu::Buffer> {
        // Unmapped at first: mapping only the sample keeps wgpu from filling a slow buffer with zeros.
        let make = || self.try_create_buf_oom(label, size, USAGE, false).ok();
        let is_slow = |buf: &wgpu::Buffer| {
            if !self.map_for_writing(buf, SAMPLE as u64) {
                return true;
            }
            let slow = self.writes_slowly(buf);
            buf.unmap();
            slow
        };
        first_fast(size, make, is_slow).filter(|buf| self.map_for_writing(buf, size))
    }

    /// Maps the first `len` bytes of a buffer no submitted work uses.
    fn map_for_writing(&self, buf: &wgpu::Buffer, len: u64) -> bool {
        let mapped = Arc::new(AtomicBool::new(false));
        let done = mapped.clone();
        buf.slice(..len).map_async(wgpu::MapMode::Write, move |r| done.store(r.is_ok(), Ordering::Release));
        self.poll_checked(wgpu::PollType::Poll).is_ok() && mapped.load(Ordering::Acquire)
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
        assert_eq!(most.get(), 11, "with the caller's, 12 buffers of 20 MiB fit the window");
        assert!(
            first_fast(200 << 20, || -> Option<()> { panic!("no room for a second one") }, |_| true)
                .is_none()
        );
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
        let buf = ctx.faster_staging("folo-gpu staging test", size).expect("a buffer with normal speed");
        let bytes: Vec<u8> = (0..size as u32 / 4).flat_map(u32::to_le_bytes).collect();
        buf.slice(..).get_mapped_range_mut().unwrap().slice(..).copy_from_slice(&bytes);
        buf.unmap();
        let out = ctx.alloc(size).unwrap();
        ctx.copy_recorded(&buf, 0, out.raw(), 0, size);
        assert!(ctx.read(out.raw(), 0, size).unwrap() == bytes);
    }
}
