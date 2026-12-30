//! Buffer pool hand-out order, need-window eviction, high-water bounds, and `MemoryBudget` tracking.

use super::{Rng, gpu, shuffle, tensor, try_private_gpu};
use crate::UnaryOp;
use crate::context::buffer_id;
use crate::pool::{BufferPool, NEED_WINDOW};

const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE;
const MIB: u64 = 1 << 20;

pub(super) fn pool1k(ctx: &crate::GpuContext) -> (&wgpu::Device, BufferPool) {
    (ctx.wgpu_device(), BufferPool::new(1024))
}

pub(super) fn take_give(pool: &mut BufferPool, dev: &wgpu::Device, count: usize, class: u64) -> Vec<u64> {
    let held: Vec<_> = (0..count).map(|_| pool.take(dev, class, USAGE)).collect();
    let ids = held.iter().map(buffer_id).collect();
    held.into_iter().for_each(|b| pool.give(b, class));
    ids
}

#[test]
fn every_step_gets_the_same_buffers_whatever_the_free_order() {
    let (ctx, mut rng) = (gpu!(), Rng::new(7));
    let (dev, mut pool) = (ctx.wgpu_device(), BufferPool::new(1 << 30));
    let classes = [256u64, 512, 1024, 256, 256, 512, 2048, 1024, 256, 512, 256, 1024];
    let (mut first, mut misses) = (None, 0);
    for step in 0..12 {
        let (mut ids, mut held) = (Vec::new(), Vec::new());
        for (i, &c) in classes.iter().enumerate() {
            let b = pool.take(dev, c, USAGE);
            ids.push(buffer_id(&b));
            held.push((i, b, c));
            if i % 3 == 2 {
                let (mut free, keep): (Vec<_>, Vec<_>) = held.drain(..).partition(|(j, _, _)| j % 2 == 0);
                held = keep;
                shuffle(&mut free, &mut rng);
                free.into_iter().for_each(|(_, b, c)| pool.give(b, c));
            }
        }
        shuffle(&mut held, &mut rng);
        held.into_iter().for_each(|(_, b, c)| pool.give(b, c));
        if step == 0 {
            (misses, first) = (pool.stats().misses, Some(ids));
        } else {
            assert_eq!(Some(&ids), first.as_ref(), "step {step}");
        }
    }
    assert_eq!(pool.stats().misses, misses);
}

#[test]
fn a_context_step_reuses_its_buffers_and_bind_groups_whatever_the_free_order() {
    let (ctx, mut rng) = (try_private_gpu!(), Rng::new(21));
    let step = |rng: &mut Rng| {
        let mut temps = Vec::new();
        for n in [3000, 5000, 9000] {
            let x = rng.vec(n, -1.0, 1.0);
            let a = tensor(&ctx, &x, &[n]);
            let b = a.mul(&a).unwrap();
            let c = b.add(&a).unwrap();
            let d = c.unary(UnaryOp::Neg).unwrap();
            let e = d.mul(&b).unwrap();
            assert!(
                e.to_vec().unwrap().iter().zip(&x).all(|(&g, &v)| (g + (v * v + v) * (v * v)).abs() <= 1e-6)
            );
            temps.extend([a, b, c, d, e]);
        }
        shuffle(&mut temps, rng);
    };
    (0..3).for_each(|_| step(&mut rng));
    let (binds, misses) = (ctx.work_stats().bind_groups, ctx.pool_stats().misses);
    for i in 0..6 {
        step(&mut rng);
        assert_eq!((ctx.pool_stats().misses, ctx.work_stats().bind_groups), (misses, binds), "step {i}");
    }
}

#[test]
fn a_miss_evicts_before_it_allocates() {
    let ctx = gpu!();
    let (dev, mut pool) = pool1k(&ctx);
    [4 * MIB, 2 * MIB].into_iter().for_each(|c| _ = take_give(&mut pool, dev, 1, c));
    assert_eq!(pool.stats().cached_bytes, 6 * MIB);
    let six = pool.take(dev, 6 * MIB, USAGE);
    let s = pool.stats();
    assert_eq!((s.live_bytes, s.cached_bytes, s.peak_held_bytes), (6 * MIB, 2 * MIB, 8 * MIB));
    pool.give(six, 6 * MIB);
    let two = pool.take(dev, 2 * MIB, USAGE);
    pool.give(two, 2 * MIB);
    let four = pool.take(dev, 4 * MIB, USAGE);
    assert!(pool.stats().peak_held_bytes == 8 * MIB && pool.stats().cached_bytes > 0);
    pool.reset_peak();
    let s = pool.stats();
    assert!((s.peak_live_bytes, s.peak_held_bytes) == (s.live_bytes, s.live_bytes + s.cached_bytes));
    assert!(s.peak_held_bytes < 8 * MIB);
    pool.give(four, 4 * MIB);
}

#[test]
fn successive_workloads_hold_no_more_than_1_5x_the_high_water_mark() {
    let ctx = gpu!();
    let (dev, mut pool) = pool1k(&ctx);
    [(4, 4 * MIB), (8, 2 * MIB), (16, MIB)]
        .into_iter()
        .for_each(|(n, c)| _ = take_give(&mut pool, dev, n, c));
    let s = pool.stats();
    assert_eq!((s.misses, s.peak_live_bytes, s.peak_held_bytes), (28, 16 * MIB, 24 * MIB));
}

#[test]
fn a_step_keeps_the_buffers_of_classes_that_peak_apart() {
    let ctx = gpu!();
    let (dev, mut pool) = pool1k(&ctx);
    let step =
        |p: &mut BufferPool| [MIB, MIB + MIB / 4].into_iter().for_each(|c| _ = take_give(p, dev, 4, c));
    step(&mut pool);
    let created = pool.stats().misses;
    assert_eq!(created, 8);
    (0..(2 * NEED_WINDOW / 8 + 20)).for_each(|_| step(&mut pool));
    let s = pool.stats();
    assert_eq!((s.misses, s.cached_bytes, s.need_bytes), (created, 7 * MIB, 7 * MIB));
    assert_eq!(s.peak_held_bytes, 7 * MIB);
}

#[test]
fn classes_no_longer_requested_leave_the_cache() {
    let ctx = gpu!();
    let (dev, mut pool) = pool1k(&ctx);
    let (a, b_class) = (take_give(&mut pool, dev, 4, MIB), MIB + MIB / 4);
    (4..2 * NEED_WINDOW + 8).step_by(4).for_each(|_| _ = take_give(&mut pool, dev, 4, b_class));
    let s = pool.stats();
    assert!(
        (s.need_bytes, s.cached_bytes) == (4 * b_class, 4 * b_class) && a.iter().all(|&id| !pool.owns(id))
    );

    let mut pool = BufferPool::new(1024);
    (1..=40u64).for_each(|i| _ = take_give(&mut pool, dev, 1, i * 64 * 1024));
    let s = pool.stats();
    assert!(s.need_bytes == (1..=40u64).sum::<u64>() * 64 * 1024 && s.cached_bytes <= 60 * 64 * 1024);
}

#[test]
fn a_window_rollover_on_a_hit_applies_the_lower_need() {
    let ctx = gpu!();
    let (dev, mut pool) = pool1k(&ctx);
    [4 * MIB, 2 * MIB].into_iter().for_each(|c| _ = take_give(&mut pool, dev, 1, c));
    assert_eq!(pool.stats().cached_bytes, 6 * MIB);
    let small = 256;
    (2..2 * NEED_WINDOW - 1).for_each(|_| _ = take_give(&mut pool, dev, 1, small));
    let b = pool.take(dev, small, USAGE);
    let s = pool.stats();
    assert!(s.need_bytes == small && s.live_bytes + s.cached_bytes <= 4 * MIB);
    pool.give(b, small);
}

#[test]
fn high_water_decays_and_evicts_cached_buffers_on_real_gpu() {
    let ctx = gpu!();
    let (dev, mut pool) = pool1k(&ctx);
    let spiked = take_give(&mut pool, dev, 16, MIB);
    let s = pool.stats();
    assert_eq!((s.misses, s.live_bytes, s.cached_bytes), (16, 0, 16 * MIB));
    for (iters, want_need, want_cached) in [
        ((NEED_WINDOW - 16) / 2, 16 * MIB, 16 * MIB),
        (NEED_WINDOW / 2, 2 * MIB, 16 * MIB),
        (NEED_WINDOW / 2, 2 * MIB, 9 * MIB),
        (NEED_WINDOW / 2, 2 * MIB, 5 * MIB),
        (NEED_WINDOW / 2, 2 * MIB, 3 * MIB),
        (NEED_WINDOW / 2, 2 * MIB, 2 * MIB),
    ] {
        (0..iters).for_each(|_| _ = take_give(&mut pool, dev, 2, MIB));
        let s = pool.stats();
        assert_eq!((s.misses, s.need_bytes, s.cached_bytes), (16, want_need, want_cached));
    }
    assert_eq!(spiked.iter().filter(|&&id| !pool.owns(id)).count(), 14);
}

#[test]
fn memory_budget_tracks_peaks_headroom_and_limit_diagnostics() {
    use crate::{AllocationKind, GpuError, HeadroomBlocker};
    let ctx = try_private_gpu!();
    // With tensor cores on, the self-test that runs when a context is created leaves its buffers in the pool.
    ctx.release_memory().unwrap();
    ctx.reset_peak_memory();
    let (bl, cl) = (ctx.memory_budget().limits, ctx.caps());
    assert_eq!(bl.max_buffer_size, cl.max_buffer_size);
    assert_eq!(bl.max_storage_buffer_binding_size, cl.max_storage_buffer_binding_size);
    let (a, b) = (ctx.alloc(4 * MIB).unwrap(), ctx.alloc(8 * MIB).unwrap());
    let d = ctx.peak_memory();
    assert!((d.live_bytes, d.peak_live_bytes) == (12 * MIB, 12 * MIB) && d.peak_held_bytes >= 12 * MIB);
    drop(b);
    let t = ctx.take_peak_memory();
    assert_eq!((t.live_bytes, t.cached_bytes, t.peak_live_bytes), (4 * MIB, 8 * MIB, 12 * MIB));
    assert_eq!((t.peak_delta_bytes(), ctx.peak_memory().peak_live_bytes), (8 * MIB, 4 * MIB));
    assert_eq!(ctx.peak_memory().peak_held_bytes, 12 * MIB);
    let br = ctx.memory_budget();
    assert!(br.usage.reclaimable_bytes() >= 8 * MIB && br.fits(16 * MIB, AllocationKind::Storage));
    let _ = ctx.release_memory().unwrap();
    let ar = ctx.memory_budget().usage.pool;
    assert_eq!((ar.cached_bytes, ar.live_bytes), (0, 4 * MIB));

    let over = cl.max_buffer_size.saturating_add(4096);
    let est = ctx.estimate_headroom(over, AllocationKind::Storage);
    use HeadroomBlocker as HB;
    assert!(
        !est.fits && matches!(est.blocker, Some(HB::ExceedsMaxBufferSize | HB::ExceedsStorageBindingLimit))
    );
    let err = ctx.alloc(over).unwrap_err();
    assert!(matches!(err, GpuError::Limit(ref m) if m.contains("pool live") && m.contains("peak live")));
    let mut fill_called = false;
    assert!(matches!(ctx.upload_with(over, |_| fill_called = true).unwrap_err(), GpuError::Limit(_)));
    assert!(!fill_called);
    drop(a);
}

#[test]
fn trim_pool_to_budget_retains_hot_classes_and_caps_idle_bytes() {
    let ctx = try_private_gpu!();
    ctx.release_memory().unwrap();

    // Populate three non-adjacent size classes (1 MiB, 2 MiB, 4 MiB -> 7 MiB cached).
    drop(ctx.alloc(MIB).unwrap());
    drop(ctx.alloc(2 * MIB).unwrap());
    drop(ctx.alloc(4 * MIB).unwrap());
    assert_eq!(ctx.pool_stats().cached_bytes, 7 * MIB);

    // Touch 1 MiB again so LRU order becomes [2 MiB (oldest), 4 MiB, 1 MiB (newest)].
    let m0 = ctx.pool_stats().misses;
    let hot1 = ctx.alloc(MIB).unwrap();
    assert_eq!(ctx.pool_stats().misses, m0);
    drop(hot1);

    // Budget above current idle bytes is a zero-eviction no-op.
    assert_eq!(ctx.trim_pool_to_budget(8 * MIB), 0);
    assert_eq!(ctx.pool_stats().cached_bytes, 7 * MIB);

    // Trimming to 5 MiB evicts only the oldest unused class (2 MiB), preserving 4 MiB + 1 MiB.
    assert_eq!(ctx.trim_pool_to_budget(5 * MIB), 2 * MIB);
    assert_eq!(ctx.pool_stats().cached_bytes, 5 * MIB);

    // Both recently-used classes hit without reallocation; evicted 2 MiB misses.
    let m1 = ctx.pool_stats().misses;
    let keep1 = ctx.alloc(MIB).unwrap();
    let keep4 = ctx.alloc(4 * MIB).unwrap();
    assert_eq!(ctx.pool_stats().misses, m1, "retained hot size classes must hit");
    let miss2 = ctx.alloc(2 * MIB).unwrap();
    assert_eq!(ctx.pool_stats().misses, m1 + 1, "evicted oldest class must miss");
    drop((keep1, keep4, miss2));

    // `dynamic_shape_pool_budget` takes 75% of remaining headroom below `soft_limit_bytes`.
    ctx.set_vram_soft_limit(Some(16 * MIB));
    assert_eq!(ctx.dynamic_shape_pool_budget(), 12 * MIB);
    let live4 = ctx.alloc(4 * MIB).unwrap();
    assert_eq!(ctx.dynamic_shape_pool_budget(), 9 * MIB);
    drop(live4);
    ctx.set_vram_soft_limit(None);
    ctx.release_memory().unwrap();
}
