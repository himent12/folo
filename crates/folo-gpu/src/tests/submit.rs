//! The submission threads (`context/submit.rs`): stream order, draining, staging reuse, loss, panics and teardown.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::try_private_gpu;
use crate::pipeline::{Access, Kernel, KernelDef, Params, Source, Spec};
use crate::{GpuBuffer, GpuContext, GpuError};

/// `X[0] = X[0] * 3 + p` in wrapping u32 arithmetic: any two steps swapped give another result.
static STEP: KernelDef = KernelDef {
    name: "test_ordered_step",
    storage: &[Access::ReadWrite],
    source: Source::Static(
        "@group(0) @binding(1) var<storage, read_write> X: array<u32>;\n\
         @compute @workgroup_size(1) fn main() { X[0] = X[0] * 3u + pu(0u); }\n",
    ),
};

fn step(x: u32, p: u32) -> u32 {
    x.wrapping_mul(3).wrapping_add(p)
}

struct Rig {
    ctx: GpuContext,
    kernel: Arc<Kernel>,
    x: GpuBuffer,
}

impl Rig {
    /// A context that closes a batch every `every` dispatches, and a zeroed counter.
    fn new(ctx: GpuContext, every: u32) -> Self {
        let kernel = ctx.kernel(&STEP, Spec::new()).unwrap();
        let x = ctx.upload(&[0; 4]).unwrap();
        ctx.set_flush_interval(every);
        ctx.sync().unwrap();
        Self { ctx, kernel, x }
    }

    fn step(&self, p: u32) {
        self.ctx.dispatch(&self.kernel, &[self.x.raw()], &Params::new().u(p), [1, 1, 1]).unwrap();
    }

    fn value(&self) -> u32 {
        self.read(&self.x)
    }

    fn read(&self, buf: &GpuBuffer) -> u32 {
        u32::from_le_bytes(self.ctx.read(buf.raw(), 0, 4).unwrap().try_into().unwrap())
    }
}

#[test]
fn queued_batches_keep_stream_order() {
    // 1: a batch per command. 1024: 600 dispatches span three chunks of the parameter arena.
    for (every, n) in [(1, 200), (7, 200), (1024, 600)] {
        for threaded in [false, true] {
            let r = Rig::new(try_private_gpu!(), every);
            r.ctx.set_submit_threads(threaded);
            let (copy, mut want, mut copied) = (r.ctx.alloc(4).unwrap(), 0, 0);
            for i in 0..n {
                r.step(i);
                want = step(want, i);
                match i % 50 {
                    20 => {
                        r.ctx.copy(r.x.raw(), 0, copy.raw(), 0, 4);
                        copied = want;
                    }
                    30 => {
                        r.ctx.clear(r.x.raw(), 4);
                        want = 0;
                    }
                    // A queue write is not a command of the batch: it must land after all of them.
                    40 => {
                        r.ctx.write(&r.x, 0, &(i + 9).to_le_bytes()).unwrap();
                        want = i + 9;
                    }
                    _ => {}
                }
            }
            let got = (r.value(), r.read(&copy));
            assert_eq!(got, (want, copied), "interval {every}, submission threads {threaded}");
            r.ctx.sync().unwrap();
        }
    }
}

#[test]
fn replays_keep_step_order_across_submissions() {
    for threaded in [false, true] {
        let r = Rig::new(try_private_gpu!(), 64);
        r.ctx.set_submit_threads(threaded);
        r.ctx.trace_begin();
        (0..200).for_each(|i| r.step(i));
        let frozen = r.ctx.freeze(&r.ctx.trace_end()).unwrap();
        r.ctx.sync().unwrap();
        let before = r.ctx.work_stats().submissions;
        r.ctx.replay_frozen(&frozen);
        // 16, 32, 64 and 64 dispatches are on their way. The last 24 stay in the open batch.
        assert_eq!(r.ctx.work_stats().submissions - before, 4);
        r.step(7);
        let want = (0..200).chain(0..200).chain([7]).fold(0, step);
        assert_eq!(r.value(), want, "submission threads {threaded}");
    }
}

#[test]
fn explicit_submissions_wait_for_queued_batches() {
    let r = Rig::new(try_private_gpu!(), 1);
    let before = r.ctx.work_stats().submissions;
    for drain in [GpuContext::flush, |c: &GpuContext| c.sync().unwrap(), |c: &GpuContext| _ = c.queue()] {
        let held = r.ctx.hold_submits();
        (0..4).for_each(|i| r.step(i));
        assert_eq!(r.ctx.queued_submits(), 4);
        std::thread::scope(|s| {
            let done = Arc::new(AtomicBool::new(false));
            let (ctx, flag) = (&r.ctx, done.clone());
            s.spawn(move || {
                drain(ctx);
                assert_eq!(ctx.queued_submits(), 0, "returned with batches off the queue");
                flag.store(true, Ordering::SeqCst);
            });
            std::thread::yield_now();
            assert!(!done.load(Ordering::SeqCst), "returned while a batch was held");
            drop(held);
        });
    }
    assert_eq!(r.ctx.work_stats().submissions - before, 12);
    let once = (0..4).fold(0, step);
    assert_eq!(r.value(), (0..4).fold((0..4).fold(once, step), step));
}

#[test]
fn a_drain_ignores_batches_queued_after_it() {
    let r = Rig::new(try_private_gpu!(), 1);
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                r.step(1);
            }
        });
        // Each drain would wait for the other thread to stop if it waited for an empty queue.
        (0..50).for_each(|_| _ = r.ctx.queue());
        stop.store(true, Ordering::Relaxed);
    });
    r.ctx.sync().unwrap();
}

#[test]
fn batches_a_drain_leaves_behind_are_still_submitted() {
    let wait = |what: &str, done: &dyn Fn() -> bool| {
        let start = std::time::Instant::now();
        while !done() {
            assert!(start.elapsed().as_secs() < 20, "{what}");
            std::thread::yield_now();
        }
    };
    let r = Rig::new(try_private_gpu!(), 1);
    r.ctx.pause_submit_threads(true);
    let held = r.ctx.hold_submits();
    r.step(0);
    std::thread::scope(|s| {
        s.spawn(|| _ = r.ctx.queue());
        wait("the drain never took the first batch", &|| r.ctx.submit_stages() == (true, 0));
        r.step(1);
        r.step(2);
        r.ctx.pause_submit_threads(false);
        // With both encoded and the first still held, the submission threads have nothing to do and sleep.
        wait("the later batches were never encoded", &|| r.ctx.submit_stages() == (true, 2));
        drop(held);
    });
    wait("a batch was left on the queue", &|| r.ctx.queued_submits() == 0);
    assert_eq!(r.value(), (0..3).fold(0, step));
}

#[test]
fn a_full_queue_makes_the_caller_submit() {
    let r = Rig::new(try_private_gpu!(), 1);
    r.ctx.pause_submit_threads(true);
    (0..100).for_each(|i| r.step(i));
    assert_eq!(r.ctx.queued_submits(), 8, "the caller must bound the queue without the thread's help");
    assert_eq!(r.value(), (0..100).fold(0, step));
    r.ctx.pause_submit_threads(false);
}

#[test]
fn staging_dropped_behind_a_queued_copy_is_reused_after_it() {
    let r = Rig::new(try_private_gpu!(), 1);
    for round in 0..20u32 {
        let held = r.ctx.hold_submits();
        let staged = r.ctx.stage(&round.to_le_bytes()).unwrap();
        let up = r.ctx.upload_staged(&staged).unwrap();
        // Mapping the buffer now would fail the copy that is still queued.
        drop(staged);
        assert_eq!((r.ctx.queued_submits(), r.ctx.idle_staging()), (2, 0));
        drop(held);
        assert_eq!(r.read(&up), round);
        r.ctx.sync().unwrap();
        assert_eq!(r.ctx.idle_staging(), 1);
    }
}

#[test]
fn threads_share_one_submission_order() {
    let r = Rig::new(try_private_gpu!(), 3);
    let bufs: Vec<_> = (0..4).map(|_| r.ctx.upload(&[0; 4]).unwrap()).collect();
    std::thread::scope(|s| {
        for (t, buf) in bufs.iter().enumerate() {
            let r = &r;
            s.spawn(move || {
                for i in 0..150 {
                    let p = Params::new().u(i + t as u32);
                    r.ctx.dispatch(&r.kernel, &[buf.raw()], &p, [1, 1, 1]).unwrap();
                    if i % 40 == 39 {
                        r.ctx.sync().unwrap();
                    }
                }
            });
        }
    });
    for (t, buf) in bufs.iter().enumerate() {
        assert_eq!(r.read(buf), (0..150).fold(0, |x, i| step(x, i + t as u32)));
    }
}

#[test]
fn destroying_the_device_drops_queued_batches() {
    let r = Rig::new(try_private_gpu!(), 1);
    let held = r.ctx.hold_submits();
    (0..5).for_each(|i| r.step(i));
    r.ctx.destroy_device();
    drop(held);
    assert!(matches!(r.ctx.sync(), Err(GpuError::DeviceLost(_))));
    assert_eq!(r.ctx.queued_submits(), 0);
    let before = r.ctx.work_stats().submissions;
    r.step(1);
    r.ctx.flush();
    assert_eq!(r.ctx.work_stats().submissions, before, "a lost device accepts no batch");
}

/// Encodes batches until a callback registered on the queue has run, on whichever thread submits.
fn run_until_lost(r: &Rig, callback: impl FnOnce() + Send + 'static) {
    r.step(0);
    r.ctx.queue().on_submitted_work_done(callback);
    let start = std::time::Instant::now();
    while r.ctx.lost_reason().is_none() {
        r.step(1);
        assert!(start.elapsed().as_secs() < 20, "the callback never ran");
    }
    assert!(matches!(r.ctx.sync(), Err(GpuError::DeviceLost(_))));
}

#[test]
fn callbacks_of_a_queued_batch_can_use_the_context() {
    let r = Rig::new(try_private_gpu!(), 1);
    let other = r.ctx.clone();
    run_until_lost(&r, move || {
        // On a submission thread `queue` drains from inside a running job.
        other.queue().submit([]);
        other.destroy_device();
    });
}

#[test]
fn a_panicking_batch_is_a_lost_device_not_a_hang() {
    let r = Rig::new(try_private_gpu!(), 1);
    run_until_lost(&r, || panic!("callback panic (expected by this test)"));
    assert!(r.ctx.lost_reason().unwrap().contains("callback panic"));
}

#[test]
fn dropping_a_context_submits_its_queued_batches() {
    let r = Rig::new(try_private_gpu!(), 1);
    let (device, queue) = (r.ctx.wgpu_device().clone(), r.ctx.queue().clone());
    // The context that would report errors is gone by the time this test maps its buffer.
    device.on_uncaptured_error(Arc::new(|e| eprintln!("uncaptured: {e}")));
    device.set_device_lost_callback(|why, msg| eprintln!("device lost: {why:?} {msg}"));
    let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
    let (x, out) = (r.x.raw().clone(), super::raw_buf(&device, 256, usage));
    (0..6).for_each(|i| r.step(i));
    drop(r);
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&x, 0, &out, 0, 4);
    queue.submit([enc.finish()]);
    out.slice(..4).map_async(wgpu::MapMode::Read, |m| m.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = out.slice(..4).get_mapped_range().unwrap().to_vec();
    assert_eq!(bytes, (0..6).fold(0, step).to_le_bytes());
}

#[test]
fn switching_the_thread_off_mid_stream_keeps_order() {
    let r = Rig::new(try_private_gpu!(), 2);
    let mut want = 0;
    for i in 0..60 {
        r.ctx.set_submit_threads(i % 10 < 5);
        r.step(i);
        want = step(want, i);
    }
    assert_eq!(r.value(), want);
}
