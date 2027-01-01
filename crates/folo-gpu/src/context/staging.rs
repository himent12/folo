//! New upload buffers, replaced when the CPU can hardly write to them.
//!
//! wgpu puts upload buffers into video memory that the CPU writes directly. Without resizable BAR that window is
//! 256 MiB for all processes on a GPU. Once they have fragmented it, NVIDIA's Linux driver maps a block in pieces, and
//! the kernel makes such a mapping uncached: writes fall from gigabytes to between 10 and 200 MB/s until it is freed.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use super::GpuContext;
use crate::error::{GpuError, Result};

const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::MAP_WRITE.union(wgpu::BufferUsages::COPY_SRC);
/// Smaller buffers share small blocks, which find a gap.
const CHECK_FROM: u64 = 4 << 20;
/// Bytes per second. Uncached memory stayed below 175 MB/s, other memory above 1.4 GB/s even while the PCIe link slept.
/// A crowded card can bring a single write down to 210 MB/s, so it takes several slow ones.
const SLOW: f64 = 300e6;
const SAMPLE: usize = 64 << 10;
/// The whole window without resizable BAR. When it is full, the driver takes system memory.
const WINDOW: u64 = 256 << 20;
/// Mapping a buffer no work uses takes one poll, unless another thread's poll picked up the callback. Then it is waited
/// for this many times, 1 ms each. The polls themselves don't count: one can last until the other thread has filled a
/// whole buffer with zeros.
const MAP_WAITS: u32 = 1000;

fn slow(bytes: u64, took: Duration) -> bool {
    bytes as f64 / took.as_secs_f64() < SLOW
}

/// Returns `first` or, if it is slow, makes buffers of `size` bytes until one is not. The slow ones are kept until then,
/// so that each new one gets other memory. `first` stays when making one fails, or when the slow ones no longer fit in
/// `WINDOW`: then the last one can't have been in it.
fn first_fast<T>(
    size: u64,
    first: T,
    mut make: impl FnMut() -> Option<T>,
    mut is_slow: impl FnMut(&T) -> bool,
) -> T {
    let (mut kept, mut buf) = (Vec::new(), first);
    while is_slow(&buf) {
        kept.push(buf);
        let next = if kept.len() as u64 * size <= WINDOW { make() } else { None };
        match next {
            Some(next) => buf = next,
            None => return kept.swap_remove(0),
        }
    }
    buf
}

/// Whether the map callback reports success. Another thread's poll can pick it up and still be on its way to it.
fn wait_mapped(mapped: &Receiver<bool>, mut poll: impl FnMut() -> bool) -> bool {
    for _ in 0..MAP_WAITS {
        if !poll() {
            return false;
        }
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
        if size < CHECK_FROM {
            return self.create_buf_oom_guarded(label, size, USAGE, true);
        }
        self.checked_staging(label, size, |b| self.writes_slowly(b))
    }

    /// A new staging buffer that `is_slow` accepts, or the first one if it accepts none. `is_slow` gets each one with
    /// its first `SAMPLE` bytes mapped.
    fn checked_staging(
        &self,
        label: &'static str,
        size: u64,
        mut is_slow: impl FnMut(&wgpu::Buffer) -> bool,
    ) -> Result<wgpu::Buffer> {
        // wgpu fills what it maps with zeros. For a whole buffer in slow memory that takes seconds, so only the sample
        // is mapped until the buffer has passed. A buffer whose sample can't be mapped never replaces one that works.
        let sampled = |buf: wgpu::Buffer| self.map_for_writing(&buf, SAMPLE as u64).then_some(buf);
        let failed = || {
            self.or_lost(GpuError::Map(format!("`{label}` ({size} bytes) could not be mapped for writing")))
        };
        let first = sampled(self.create_buf_oom_guarded(label, size, USAGE, false)?).ok_or_else(failed)?;
        let make = || self.try_create_buf_oom(label, size, USAGE, false).ok().and_then(sampled);
        let buf = first_fast(size, first, make, |buf| {
            let slow = is_slow(buf);
            buf.unmap();
            slow
        });
        if self.map_for_writing(&buf, size) { Ok(buf) } else { Err(failed()) }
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
    use super::super::memory::staging_size;
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    #[test]
    fn slow_buffers_are_kept_until_a_fast_one_is_found() {
        let (made, alive) = (Cell::new(0), Rc::new(()));
        let first = || (0, alive.clone());
        let make = || {
            made.set(made.get() + 1);
            Some((made.get(), alive.clone()))
        };
        assert_eq!(first_fast(20 << 20, first(), make, |_| false).0, 0);
        assert_eq!(made.get(), 0, "a fast first one is used");
        let found = first_fast(20 << 20, first(), make, |b| b.0 < 4);
        assert_eq!((found.0, made.get()), (4, 4));
        assert_eq!(Rc::strong_count(&alive), 2, "the slow ones are freed with the search");
        drop(found);
        let most = Cell::new(0);
        let all_slow = |_: &(i32, Rc<()>)| {
            most.set(most.get().max(Rc::strong_count(&alive) - 1));
            true
        };
        assert_eq!(first_fast(20 << 20, first(), make, all_slow).0, 0, "the first one stays");
        assert_eq!(most.get(), 13, "12 fit the window, the 13th does not");
        for (mib, tries) in [(80, 3), (128, 2), (160, 1), (256, 1), (300, 0)] {
            made.set(0);
            assert_eq!(first_fast(mib << 20, first(), make, |_| true).0, 0);
            assert_eq!(made.get(), tries, "{mib} MiB");
        }
        assert_eq!(
            first_fast(20 << 20, first(), || None, |_| true).0,
            0,
            "out of memory, or it can't be mapped"
        );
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
        // The first is fast, the second is, or none of them.
        for (accepted, tries) in [(1, 1), (2, 2), (u64::MAX, WINDOW / size + 1)] {
            let mut checked = 0;
            let is_slow = |buf: &wgpu::Buffer| {
                let mut view = buf.slice(..SAMPLE as u64).get_mapped_range_mut().unwrap();
                view.slice(..).copy_from_slice(&[7; SAMPLE]);
                assert!(
                    buf.slice(SAMPLE as u64..).get_mapped_range_mut().is_err(),
                    "only the sample is mapped"
                );
                checked += 1;
                checked < accepted
            };
            let buf = ctx.checked_staging("folo-gpu staging test", size, is_slow).unwrap();
            assert_eq!(checked, tries);
            let bytes: Vec<u8> = (0..size as u32 / 4).flat_map(u32::to_le_bytes).collect();
            buf.slice(..).get_mapped_range_mut().unwrap().slice(..).copy_from_slice(&bytes);
            buf.unmap();
            let out = ctx.alloc(size).unwrap();
            ctx.copy_recorded(&buf, 0, out.raw(), 0, size);
            assert!(ctx.read(out.raw(), 0, size).unwrap() == bytes);
        }
    }

    #[test]
    fn staging_buffers_never_fill_a_memory_block() {
        const KIB: u64 = 1 << 10;
        let mut sizes: Vec<u64> =
            (1024..=16 * 1024).step_by(256).map(|k| staging_size(k * KIB, u64::MAX)).collect();
        sizes.dedup();
        assert_eq!(sizes.len(), 17, "quarter steps from 1 to 16 MiB");
        // All ways to place up to four of them, as many as are kept, in one block.
        for block in (2..=7).map(|n| (KIB * KIB) << n) {
            let mut used = vec![0];
            for _ in 0..4 {
                used = used
                    .iter()
                    .flat_map(|u| sizes.iter().map(move |s| u + s))
                    .filter(|&u| u <= block)
                    .collect();
                used.sort_unstable();
                used.dedup();
                assert!(used.iter().all(|u| block - u >= 255 * KIB), "{} MiB", block >> 20);
            }
        }
        let max = 16 * KIB * KIB;
        assert_eq!(staging_size(max, max), max, "never above the limit of the device");
        assert_eq!(staging_size(max - 4, max), max);
        assert_eq!(staging_size(max + 1, max), max + 1, "the caller checks the limit");
    }

    #[test]
    fn only_staging_buffers_up_to_16_mib_have_unused_bytes() {
        let size = |mib: u64| staging_size(mib << 20, u64::MAX);
        assert_eq!(size(16), (16 << 20) + 256);
        assert_eq!(staging_size((16 << 20) + 1, u64::MAX), 20 << 20, "the next class is exact");
        for mib in [20, 32, 48, 64, 128] {
            assert_eq!(size(mib), mib << 20);
        }
        assert_eq!(staging_size(u64::MAX, u64::MAX), u64::MAX);
    }

    #[test]
    fn small_writes_need_no_new_memory_block_next_to_staging_buffers() {
        let Some(ctx) = crate::tests::private_ctx() else { return };
        let blocks = || ctx.inner.device.generate_allocator_report().map(|r| r.blocks.len());
        let target = ctx.alloc(256).unwrap();
        ctx.release_memory().unwrap();
        if blocks().is_none() {
            eprintln!("note: skipping, this backend doesn't report its memory blocks");
            return;
        }
        // With Vulkan, wgpu's first upload block has 4 MiB and each further one twice as much. While the first two are in
        // use, a staging buffer of 10 MiB gets the third. Exactly 6 MiB would fill the rest of it.
        let others =
            [3, 5].map(|mib| ctx.try_create_buf_oom("folo-gpu other upload", mib << 20, USAGE, false));
        let staged = [10, 6].map(|mib| ctx.stage(&vec![1; mib << 20]).unwrap());
        drop(others.map(Result::unwrap));
        for write in 1..=3 {
            ctx.wait_idle().unwrap();
            let before = blocks();
            ctx.write(&target, 0, &[write; 256]).unwrap();
            assert_eq!(blocks(), before, "write {write}");
            ctx.submit_uploads().unwrap();
        }
        assert_eq!(ctx.read(target.raw(), 0, 256).unwrap(), [3; 256]);
        drop(staged);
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
