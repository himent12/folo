//! Context, buffer pool, pipeline cache, staging, device loss, wait spin, and batching behaviour.

use std::sync::Arc;
use std::time::Duration;

use super::pool::{pool1k, take_give};
use super::vision::{check_lb_plain, lb_desc, make_taps};
use super::{ADD_N, Rng, gpu, private_gpu, raw_buf, tensor, try_private_gpu, zeros};
use crate::context::parse_backends;
use crate::pipeline::{KernelDef, Params, Source, Spec};
use crate::pool::{BufferPool, NEED_WINDOW};
use crate::{DType, GpuBuffer, GpuContext, GpuError, GpuOptions, GpuTensor, UnaryOp};

fn upload_fill(ctx: &GpuContext, n: usize, val: u8) -> GpuBuffer {
    ctx.upload_with(n as u64, |mut d| d.copy_from_slice(&vec![val; n])).unwrap().0
}
fn rd(ctx: &GpuContext, b: &GpuBuffer, n: usize) -> Vec<u8> {
    ctx.read(b.raw(), 0, n as u64).unwrap()
}

#[test]
fn backend_parsing() {
    assert_eq!(parse_backends("vulkan"), Some(wgpu::Backends::VULKAN));
    assert_eq!(parse_backends(" DX12 , metal"), Some(wgpu::Backends::DX12 | wgpu::Backends::METAL));
    assert_eq!((parse_backends("nonsense"), parse_backends("")), (None, None));
}

#[test]
fn stale_context_cache_releases_replaced_queue_before_thread_exit() {
    let Some((ctx, dev)) = super::alloc_private_dev() else { return };
    let replacement = GpuContext::shared().unwrap();
    let old = ctx.downgrade();
    std::thread::spawn(move || {
        // Even a miss used to pin every queue. Initialize the cache before wgpu's
        // debug lock tracker, which would then be destroyed first on thread exit.
        assert!(crate::context_for(folo_core::Device::Gpu(usize::MAX)).is_none());
        assert!(crate::context_for(dev).unwrap().same_device(&ctx));
        ctx.sync().unwrap();
        drop(ctx);
        crate::register(replacement, dev).unwrap();
        // Do not refresh the stale snapshot before the thread exits.
        assert!(old.upgrade().is_none());
    })
    .join()
    .unwrap();
}

#[test]
fn vulkan_adapters_report_their_memory() {
    let ctx = gpu!();
    let s = ctx.summary();
    assert!(s.backend != "Vulkan" || s.memory_bytes >= 256 << 20, "{s}: {} bytes", s.memory_bytes);
}

#[test]
fn pool_reuses_freed_buffers() {
    let (ctx, bytes) = (gpu!(), 3 * 1024 * 1024 + 4 * 977);
    let a = ctx.alloc(bytes).unwrap();
    let size = a.size();
    assert!(size >= bytes);
    drop(a);
    let before = ctx.pool_stats();
    let b = ctx.alloc(bytes).unwrap();
    assert!(b.size() == size && ctx.pool_stats().hits > before.hits);
}

#[test]
fn release_memory_empties_the_pool_and_lowers_its_cap() {
    let (ctx, bytes) = (try_private_gpu!(), 5 * 1024 * 1024 + 4 * 1013);
    let held: Vec<_> = (0..4).map(|_| ctx.alloc(bytes).unwrap()).collect();
    let size = held[0].size();
    drop(held);
    assert!(ctx.pool_stats().cached_bytes >= 4 * size && ctx.release_memory().unwrap() >= 4 * size);
    let before = ctx.pool_stats();
    let _again = ctx.alloc(bytes).unwrap();
    assert!(ctx.pool_stats().allocated_bytes >= before.allocated_bytes + size);
}

#[test]
fn a_cleared_pool_forgets_its_old_high_water_mark() {
    let ctx = gpu!();
    let (dev, mut pool) = pool1k(&ctx);
    take_give(&mut pool, dev, 4, 2048);
    assert_eq!((pool.stats().cached_bytes, pool.stats().need_bytes), (8192, 8192));
    pool.clear();
    assert_eq!((pool.stats().cached_bytes, pool.stats().need_bytes), (0, 0));
    take_give(&mut pool, dev, 1, 2048);
    (0..2 * NEED_WINDOW).for_each(|_| _ = take_give(&mut pool, dev, 1, 1024));
    assert_eq!(pool.stats().cached_bytes, 1024);
    let held = pool.take(dev, 4096, wgpu::BufferUsages::STORAGE);
    assert_eq!(pool.stats().need_bytes, 1024 + 4096);
    pool.clear();
    assert_eq!((pool.stats().cached_bytes, pool.stats().need_bytes), (0, 4096));
    pool.give(held, 4096);
}

#[test]
fn pool_evicts_least_recently_freed_and_caches_up_to_the_high_water_mark() {
    let ctx = gpu!();
    let (dev, usage, mut pool) = (ctx.wgpu_device(), wgpu::BufferUsages::STORAGE, BufferPool::new(4096));
    let bufs = [1024u64, 2048, 1536].map(|sz| (pool.take(dev, sz, usage), sz));
    bufs.into_iter().for_each(|(b, sz)| pool.give(b, sz));
    assert_eq!(pool.stats().cached_bytes, 4608);
    (0..2 * NEED_WINDOW + 1).for_each(|_| _ = take_give(&mut pool, dev, 1, 3072));
    assert_eq!(pool.stats().cached_bytes, 1536 + 3072);
    let before = pool.stats();
    [1536, 3072, 1024].into_iter().for_each(|sz| _ = pool.take(dev, sz, usage));
    let after = pool.stats();
    assert_eq!((after.hits - before.hits, after.misses - before.misses), (2, 1));
    pool.clear();
    assert_eq!(pool.stats().cached_bytes, 0);
}

#[test]
fn upload_after_reuse_does_not_clobber_pending_reads() {
    let (ctx, n) = (gpu!(), 4096 + 17);
    let a = tensor(&ctx, &vec![1.5f32; n], &[n]);
    let y = a.unary(UnaryOp::Square).unwrap();
    drop(a);
    let b = tensor(&ctx, &vec![-7.0f32; n], &[n]);
    assert!(y.to_vec().unwrap().iter().all(|&v| v == 2.25) && b.to_vec().unwrap().iter().all(|&v| v == -7.0));
}

#[test]
fn long_chains_span_several_batches() {
    let ctx = gpu!();
    let x = Rng::new(40).vec(1000, -1.0, 1.0);
    let (one, mut t) = (tensor(&ctx, &[1.0], &[1]), tensor(&ctx, &x, &[1000]));
    (0..2500).for_each(|_| t = t.add(&one).unwrap());
    ctx.sync().unwrap();
    assert!(t.to_vec().unwrap().iter().zip(&x).all(|(g, x)| (g - (x + 2500.0)).abs() < 1e-3));
}

#[test]
fn pipeline_cache_hits() {
    let ctx = try_private_gpu!();
    let k1 = ctx.kernel(&ADD_N, Spec::new().u32("N", 1)).unwrap();
    let k2 = ctx.kernel(&ADD_N, Spec::new().u32("N", 1)).unwrap();
    let k3 = ctx.kernel(&ADD_N, Spec::new().u32("N", 2)).unwrap();
    assert!(Arc::ptr_eq(&k1, &k2) && !Arc::ptr_eq(&k1, &k3));
    let (t, p) = (zeros(&ctx, 100, DType::F32), Params::new().u(100));
    [&k1, &k3].into_iter().for_each(|k| ctx.dispatch(k, &[t.raw()], &p, [2, 1, 1]).unwrap());
    assert_eq!(t.to_vec().unwrap(), vec![3.0; 100]);
    static BAD: KernelDef =
        KernelDef { name: "test_broken", storage: &[], source: Source::Static("fn main() { nope }") };
    assert!(ctx.kernel(&BAD, Spec::new()).is_err());
}

#[test]
fn shape_and_dtype_errors() {
    let ctx = gpu!();
    assert!(GpuTensor::from_slice(&ctx, &[1.0, 2.0], &[3]).is_err());
    let t = GpuTensor::zeros(&ctx, &[2, 3], DType::F32).unwrap();
    assert!(t.reshape(&[4, 2]).is_err() && t.reshape(&[3, usize::MAX]).unwrap().shape() == [3, 2]);
    assert!(t.to_vec().unwrap() == [0.0; 6] && t.to_dtype(DType::F16).unwrap().unary(UnaryOp::Relu).is_err());
    assert!(t.to_f16_vec().is_err() && ctx.alloc(u64::MAX - 3).is_err());
    assert!(t.reshape(&[0, 1 << 40, 1 << 40]).is_err());
    for bad in [&[1usize << 32, 1 << 32][..], &[0, 1 << 40, 1 << 40], &[1 << 40], &[usize::MAX]] {
        assert!(GpuTensor::empty(&ctx, bad, DType::F32).is_err());
    }
    let e = GpuTensor::zeros(&ctx, &[0, 4], DType::F32).unwrap();
    assert!(e.unary(UnaryOp::Exp).unwrap().to_vec().unwrap().is_empty());
    assert_eq!(e.sum(1, false).unwrap().shape(), &[0]);
}

#[test]
fn staged_upload_from_another_thread() {
    let ctx = gpu!();
    for len in [1usize, 7, 4096, 300_001] {
        let data: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
        let (c, d) = (ctx.clone(), data.clone());
        let staged = std::thread::spawn(move || c.stage(&d).unwrap()).join().unwrap();
        assert_eq!(staged.len(), len as u64);
        let buf = ctx.upload_staged(&staged).unwrap();
        drop(staged);
        assert_eq!(rd(&ctx, &buf, len), data);
    }
}

#[test]
fn upload_with_reuses_mapped_staging() {
    let ctx = gpu!();
    for round in 0..2 {
        for len in [1usize, 7, 4096, 4093, 300_001] {
            let data: Vec<u8> = (0..len).map(|i| ((i + round) * 31 % 251) as u8).collect();
            let (buf, n) = ctx
                .upload_with(len as u64, |dst| {
                    let (mut a, mut b) = dst.split_at(len / 2);
                    a.copy_from_slice(&data[..len / 2]);
                    b.copy_from_slice(&data[len / 2..]);
                    len
                })
                .unwrap();
            assert_eq!((n, rd(&ctx, &buf, len)), (len, data));
        }
    }
    let (a, b) = (upload_fill(&ctx, 8, 1), upload_fill(&ctx, 8, 2));
    assert_eq!((rd(&ctx, &a, 8), rd(&ctx, &b, 8)), (vec![1; 8], vec![2; 8]));
    assert!(ctx.release_memory().is_ok());
}

#[test]
fn release_memory_drops_staging_still_being_mapped() {
    let ctx = private_gpu!();
    let a = upload_fill(&ctx, 64, 3);
    ctx.sync().unwrap();
    assert_eq!(ctx.idle_staging(), 1);
    let b = upload_fill(&ctx, 64, 4);
    let (c, ()) = ctx.upload_with(1 << 20, |mut d| d.slice(..4).copy_from_slice(&[5; 4])).unwrap();
    ctx.release_memory().unwrap();
    ctx.sync().unwrap();
    assert_eq!((ctx.idle_staging(), rd(&ctx, &a, 64)), (0, vec![3; 64]));
    assert_eq!((rd(&ctx, &b, 64), rd(&ctx, &c, 4)), (vec![4; 64], vec![5; 4]));
    let _ = upload_fill(&ctx, 64, 6);
    ctx.sync().unwrap();
    assert_eq!(ctx.idle_staging(), 1);
}

#[test]
fn lost_device_is_an_error_not_a_panic() {
    let _shared = gpu!();
    let is_lost = |r: crate::Result<()>| matches!(r, Err(GpuError::DeviceLost(_)));
    let fresh = || {
        let ctx = GpuContext::new().unwrap();
        let buf = ctx.upload(&[1, 2, 3, 4]).unwrap();
        ctx.sync().unwrap();
        ctx.destroy_device();
        (ctx, buf)
    };
    let (ctx, _) = fresh();
    assert!(is_lost(ctx.sync()) && ctx.lost_reason().is_some() && is_lost(ctx.sync()));
    let (ctx, buf) = fresh();
    assert!(is_lost(ctx.read(buf.raw(), 0, 4).map(|_| ())));
    let (ctx, _) = fresh();
    assert!(is_lost(ctx.stage(&[7; 64]).map(|_| ())));
    assert!(crate::is_device_lost(&folo_core::Error::from(ctx.sync().unwrap_err())));
    assert!(!crate::is_device_lost(&folo_core::Error::from(GpuError::Wgpu("validation".into()))));
}

#[test]
fn map_outcome_prefers_a_recorded_loss() {
    let ctx = private_gpu!();
    assert!(matches!(ctx.map_outcome(Err("rejected".into())), Err(GpuError::Map(_))));
    assert!(ctx.map_outcome(Ok(())).is_ok());
    ctx.record_error_for_test("Out of Memory allocating staging buffer");
    let drained = ctx.map_outcome(Err("map failed".into())).unwrap_err();
    assert!(matches!(drained, GpuError::Wgpu(ref m) if m.contains("Out of Memory")));
    assert!(ctx.map_outcome(Ok(())).is_ok());
    assert!(matches!(ctx.map_outcome(Err("rejected".into())), Err(GpuError::Map(_))));
    ctx.destroy_device();
    assert!(ctx.sync().is_err());
    assert!(matches!(ctx.map_outcome(Err("rejected".into())), Err(GpuError::DeviceLost(_))));
    assert!(matches!(ctx.map_outcome(Ok(())), Err(GpuError::DeviceLost(_))));
}

#[test]
fn destroy_device_drains_after_profile_locks_are_released() {
    let _shared = gpu!();
    let ctx = GpuContext::with_options(&GpuOptions { profile: true, ..GpuOptions::from_env() }).unwrap();
    if !ctx.profiling() {
        return;
    }
    let buf = ctx.alloc(256).unwrap();
    ctx.sync().unwrap();
    let (done, check) = std::sync::mpsc::channel();
    let other = ctx.clone();
    ctx.queue().on_submitted_work_done(move || {
        let probe = other.clone();
        other.queue().on_submitted_work_done(move || {
            // Check the locks needed by profile_take without hanging on a regression.
            let _ = done.send(probe.profile_idle());
        });
        other.destroy_device();
    });
    ctx.clear(buf.raw(), 256);
    ctx.flush();
    assert!(ctx.lost_reason().is_some());
    assert!(check.try_recv().is_err(), "flush must not recurse into the second callback");
    assert!(matches!(ctx.sync(), Err(GpuError::DeviceLost(_))));
    assert_eq!(check.try_recv(), Ok(true), "teardown callback needs both locks");
}

#[test]
fn profiling_context_survives_device_loss() {
    let _shared = gpu!();
    let ctx = GpuContext::with_options(&GpuOptions { profile: true, ..GpuOptions::from_env() }).unwrap();
    if !ctx.profiling() {
        return;
    }
    let (a, b) = (ctx.upload(&[1u8; 256]).unwrap(), ctx.alloc(256).unwrap());
    ctx.copy(a.raw(), 0, b.raw(), 0, 256);
    ctx.sync().unwrap();
    assert!(ctx.profile_take().iter().any(|r| r.label == "copy"));
    ctx.copy(a.raw(), 0, b.raw(), 0, 256);
    ctx.destroy_device();
    assert!(matches!(ctx.sync(), Err(GpuError::DeviceLost(_))));
    ctx.copy(a.raw(), 0, b.raw(), 0, 256);
    assert!(matches!(ctx.sync(), Err(GpuError::DeviceLost(_))));
    let _ = ctx.profile_take();
    assert!(ctx.profile_idle(), "a skipped readback must release its timestamp slots");
}

#[test]
fn waits_spin_then_block() {
    let ctx = private_gpu!();
    let env_us = std::env::var(crate::context::ENV_WAIT_SPIN_US).ok().and_then(|v| v.parse::<u64>().ok());
    let expected =
        env_us.map_or(crate::context::DEFAULT_WAIT_SPIN, |us| Duration::from_nanos(us.saturating_mul(1000)));
    assert_eq!(ctx.wait_spin(), expected);
    let one = tensor(&ctx, &[1.0], &[1]);
    let job = |spin_us: u64, len: usize, adds: usize| {
        ctx.set_wait_spin(Duration::from_micros(spin_us));
        let mut t = tensor(&ctx, &vec![0.5f32; len], &[len]);
        (0..adds).for_each(|_| t = t.add(&one).unwrap());
        let (before, start) = (ctx.work_stats(), std::time::Instant::now());
        ctx.sync().unwrap();
        let (waited, after) = (start.elapsed(), ctx.work_stats());
        assert!(t.to_vec().unwrap().iter().all(|&v| v == 0.5 + adds as f32));
        (after.spin_waits - before.spin_waits, after.blocked_waits - before.blocked_waits, waited)
    };
    let (s0, b0, _) = job(0, 4096, 300);
    assert_eq!((s0, b0), (0, 1));
    let before = ctx.work_stats();
    ctx.sync().unwrap();
    let after = ctx.work_stats();
    assert_eq!((after.spin_waits - before.spin_waits, after.blocked_waits - before.blocked_waits), (0, 1));
    let ((s1, b1, _), (s2, b2, waited)) = (job(1, 4 << 20, 200), job(5_000_000, 4096, 50));
    assert!((s1, b1) == (0, 1) && (s2, b2) == (1, 0) && waited < Duration::from_secs(2));
    ctx.destroy_device();
    assert!(matches!(ctx.sync(), Err(GpuError::DeviceLost(_))));
}

#[test]
fn letterbox_rgb8_vec3_prefilter_matches_cpu_exact() {
    let ctx = gpu!();
    let cfgs = [
        ([5usize, 3], [8usize, 6], [1usize, 1], [6usize, 4], [1usize, 1], 0usize),
        ([5, 3], [8, 6], [1, 1], [6, 4], [1, 1], 1),
        ([5, 3], [8, 6], [1, 1], [6, 4], [1, 1], 2),
        ([5, 3], [8, 6], [1, 1], [6, 4], [1, 1], 3),
        ([11, 9], [8, 8], [1, 2], [6, 5], [3, 2], 2),
    ];
    let w_fn = |i| ((i * 571 + 123) % 2049) as u32;
    let u = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    for (ci, &(src, out, pad, res, pf, off)) in cfgs.iter().enumerate() {
        let padded = (off + src[0] * src[1] * 3).next_multiple_of(4);
        let src_bytes: Vec<u8> = (0..padded).map(|i| ((i * 37 + ci * 53 + 11) % 256) as u8).collect();
        let tx = make_taps(res[0], src[0].div_ceil(pf[0]), w_fn);
        let ty = make_taps(res[1], src[1].div_ceil(pf[1]), w_fn);
        let src_buf = raw_buf(ctx.wgpu_device(), padded as u64, u);
        ctx.queue().write_buffer(&src_buf, 0, &src_bytes);
        check_lb_plain(
            &ctx,
            &src_buf,
            &src_bytes,
            &lb_desc([src, out, pad], [res, pf, [off, 0]]),
            (&tx, &ty),
        );
    }
}

#[test]
fn stage_pools_and_recycles_staging_buffers() {
    let (ctx, len) = (private_gpu!(), 16 * 1024 + 3);
    for round in 0..4u8 {
        let data: Vec<u8> = (0..len).map(|i| ((i as u8).wrapping_mul(17)).wrapping_add(round)).collect();
        let staged = ctx.stage(&data).unwrap();
        let (b1, b2) = (ctx.upload_staged(&staged).unwrap(), ctx.upload_staged(&staged).unwrap());
        drop(staged);
        assert_eq!((rd(&ctx, &b1, len), rd(&ctx, &b2, len), ctx.idle_staging()), (data.clone(), data, 1));
    }
    let stage_up = |b: &[u8]| {
        let s = ctx.stage(b).unwrap();
        ctx.upload_staged(&s).unwrap()
    };
    drop(ctx.stage(&vec![9u8; len]).unwrap());
    ctx.sync().unwrap();
    assert_eq!(ctx.idle_staging(), 1);
    let _b4 = stage_up(&[0xAA, 0xBB, 0xCC, 0xDD]);
    ctx.sync().unwrap();
    let b1 = stage_up(&[0x42]);
    assert_eq!(rd(&ctx, &b1, 4), [0x42, 0, 0, 0]);

    ctx.trace_begin();
    let td = stage_up(&[1u8, 2, 3, 4]);
    let ops = ctx.trace_end();
    ctx.sync().unwrap();
    ops.iter().for_each(|op| ctx.replay(op).unwrap());
    assert_eq!(rd(&ctx, &td, 4), [1, 2, 3, 4]);

    let v1 = ctx.cached_static_value(1, &[42], 4, || Ok::<_, GpuError>(vec![1u32, 2, 3])).unwrap();
    let v2 = ctx.cached_static_value(1, &[42], 4, || Ok::<_, GpuError>("hi")).unwrap();
    assert_eq!((v1.as_slice(), *v2, ctx.static_cache_len()), (&[1, 2, 3][..], "hi", 2));
    ctx.release_memory().unwrap();
    ctx.sync().unwrap();
    assert_eq!((ctx.idle_staging(), ctx.static_cache_len()), (0, 0));
    let f = || {
        ctx.release_memory()?;
        Ok::<_, GpuError>(vec![7u32, 8])
    };
    let uncached = ctx.cached_static_value(1, &[99], 4, f).unwrap();
    assert_eq!((uncached.as_slice(), ctx.static_cache_len()), (&[7, 8][..], 0));
}

#[test]
fn oom_error_drains_follow_on_validation_errors() {
    let ctx = private_gpu!();

    // OOM recorded alongside cascading validation errors: `take_error_locked` must classify as
    // `GpuError::OutOfMemory` and drain every queued follow-on error so the next step starts clean.
    ctx.record_oom_for_test("vram exhausted");
    ctx.record_error_for_test("cascading invalid buffer");
    ctx.record_error_for_test("cascading invalid bind group");
    let err = ctx.take_error_for_test().unwrap_err();
    assert!(
        matches!(err, GpuError::OutOfMemory(ref m) if m.contains("vram exhausted") && m.contains("2 follow-on")),
        "expected OutOfMemory with follow-on count, got {err:?}"
    );
    assert!(ctx.take_error_for_test().is_ok());
    assert!(ctx.take_oom_for_test().is_none());

    // Direct `take_oom_error` must also drain follow-on validation errors.
    ctx.record_oom_for_test("direct oom");
    ctx.record_error_for_test("stale follow-on");
    let msg = ctx.take_oom_for_test().expect("oom message");
    assert!(msg.contains("direct oom") && msg.contains("1 follow-on"), "unexpected msg: {msg}");
    assert!(ctx.take_error_for_test().is_ok());

    // `map_outcome` classifies recorded OOM as `OutOfMemory` and leaves the context clean.
    ctx.record_oom_for_test("oom during map");
    ctx.record_error_for_test("cascading map error");
    assert!(matches!(ctx.map_outcome(Err("map failed".into())), Err(GpuError::OutOfMemory(_))));
    assert!(ctx.sync().is_ok());

    // Non-OOM validation errors continue to surface as `GpuError::Wgpu`.
    ctx.record_error_for_test("plain validation");
    assert!(
        matches!(ctx.take_error_for_test(), Err(GpuError::Wgpu(ref m)) if m.contains("plain validation"))
    );
    assert!(ctx.take_error_for_test().is_ok());
}

#[test]
fn default_vram_soft_limit_edge_cases() {
    use crate::context::default_vram_soft_limit;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    for (total, want) in [
        (0, 0),
        (1, 1),
        (128 * MIB, 64 * MIB),
        (511 * MIB, 511 * MIB - (511 * MIB) / 2),
        (512 * MIB, 256 * MIB),
        (GIB, 768 * MIB),
        (2 * GIB, 1792 * MIB),
        (16 * GIB, 14 * GIB),
    ] {
        assert_eq!(default_vram_soft_limit(total), want, "total={total}");
    }
}
