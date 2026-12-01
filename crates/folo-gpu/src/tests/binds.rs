//! Bind-group cache (`context/binds.rs`) and compute-pass pipeline deduplication tests.

use std::sync::atomic::Ordering;

use super::{gpu, raw_buf, try_private_gpu, zeros};
use crate::context::binds::{BindCache, FxSet, GENERATION};
use crate::pipeline::{Access, Kernel, KernelDef, Params, Source, Spec};
use crate::pool::{BufferPool, NEED_WINDOW, Retired};
use crate::{DType, GpuContext};

const fn kdef(name: &'static str, storage: &'static [Access], src: &'static str) -> KernelDef {
    KernelDef { name, storage, source: Source::Static(src) }
}
const RW: &[Access] = &[Access::ReadWrite];
const S_ADD: &str = "@group(0) @binding(1) var<storage, read_write> X: array<f32>;\n\
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { if (g.x < pu(0u)) { X[g.x] += pf(1u); } }\n";
const S_THREE: &str = "@group(0) @binding(1) var<storage, read> A: array<f32>; @group(0) @binding(2) var<storage, read> B: array<f32>;\n\
@group(0) @binding(3) var<storage, read_write> C: array<f32>; @compute @workgroup_size(1) fn main() { C[0] = A[0] + B[0] + pf(0u); }\n";
const S_SET: &str = "@group(0) @binding(1) var<storage, read_write> X: array<f32>;\n\
@compute @workgroup_size(1) fn main() { X[pu(0u)] = pf(1u); }\n";
static ADD_PARAM: KernelDef = kdef("test_add_param", RW, S_ADD);
static THREE: KernelDef =
    kdef("test_three_buffers", &[Access::Read, Access::Read, Access::ReadWrite], S_THREE);
static SET_AT: KernelDef = kdef("test_set_at", RW, S_SET);

fn d1(ctx: &GpuContext, k: &Kernel, buf: &wgpu::Buffer, u: u32, f: f32, wg: u32) {
    ctx.dispatch(k, &[buf], &Params::new().u(u).f(f), [wg, 1, 1]).unwrap();
}
fn bgs(ctx: &GpuContext) -> u64 {
    ctx.work_stats().bind_groups
}
type Env<'a> = (&'a wgpu::Device, Kernel, wgpu::Buffer, Vec<wgpu::Buffer>);
fn env<'a>(ctx: &'a GpuContext, def: &'static KernelDef, n: usize) -> Env<'a> {
    let dev = ctx.wgpu_device();
    let k = Kernel::compile(dev, def, &Spec::new(), None).unwrap();
    let u = raw_buf(dev, 256, wgpu::BufferUsages::UNIFORM);
    let bs = (0..n).map(|_| raw_buf(dev, 256, wgpu::BufferUsages::STORAGE)).collect();
    (dev, k, u, bs)
}

#[test]
fn reused_bind_groups_read_their_own_parameters() {
    let ctx = try_private_gpu!();
    let k = ctx.kernel(&ADD_PARAM, Spec::new()).unwrap();
    let (a, b) = (zeros(&ctx, 100, DType::F32), zeros(&ctx, 100, DType::F32));
    ctx.sync().unwrap();
    let before = bgs(&ctx);
    d1(&ctx, &k, a.raw(), 100, 1.0, 2);
    assert_eq!((bgs(&ctx) - before, ctx.bind_cache_len()), (1, 0));
    (2..=300u32).for_each(|i| d1(&ctx, &k, a.raw(), 100, i as f32, 2));
    let sum = (300 * 301 / 2) as f32;
    assert_eq!((a.to_vec().unwrap(), bgs(&ctx) - before, ctx.bind_cache_len()), (vec![sum; 100], 2, 1));
    d1(&ctx, &k, b.raw(), 50, 2.5, 1);
    let got = b.to_vec().unwrap();
    assert_eq!((got[49], got[50], bgs(&ctx) - before, ctx.bind_cache_len()), (2.5, 0.0, 3, 1));

    ctx.set_flush_interval(1024);
    let (set, c) = (ctx.kernel(&SET_AT, Spec::new()).unwrap(), zeros(&ctx, 3100, DType::F32));
    ctx.sync().unwrap();
    let before = bgs(&ctx);
    (0..3100u32).for_each(|i| d1(&ctx, &set, c.raw(), i, i as f32, 1));
    let cv = c.to_vec().unwrap();
    assert!(cv.iter().enumerate().all(|(i, &v)| v == i as f32) && bgs(&ctx) - before == 8);
}

#[test]
fn dropped_buffers_leave_the_bind_cache() {
    let ctx = try_private_gpu!();
    let k = ctx.kernel(&ADD_PARAM, Spec::new()).unwrap();
    let (keep, gone) = (zeros(&ctx, 64, DType::F32), zeros(&ctx, 64, DType::F32));
    [&keep, &gone, &keep, &gone].into_iter().for_each(|t| d1(&ctx, &k, t.raw(), 64, 1.0, 1));
    ctx.sync().unwrap();
    assert_eq!(ctx.bind_cache_len(), 2);
    drop(gone);
    assert_eq!(ctx.bind_cache_len(), 2);
    ctx.trim_pool();
    assert_eq!((ctx.bind_cache_len(), ctx.bind_index_size()), (1, (1, 1)));
    d1(&ctx, &k, keep.raw(), 64, 1.0, 1);
    assert_eq!(keep.to_vec().unwrap(), [3.0; 64]);
    ctx.release_memory().unwrap();
    assert_eq!((ctx.bind_cache_len(), ctx.bind_index_size()), (0, (0, 0)));
    d1(&ctx, &k, keep.raw(), 64, 1.0, 1);
    assert_eq!(keep.to_vec().unwrap(), [4.0; 64]);
}

#[test]
fn sync_drops_the_entries_of_evicted_buffers() {
    let ctx = try_private_gpu!();
    let k = ctx.kernel(&ADD_PARAM, Spec::new()).unwrap();
    ctx.set_pool_cap(0);
    let a = ctx.alloc(256).unwrap();
    (0..2).for_each(|_| d1(&ctx, &k, a.raw(), 0, 1.0, 1));
    ctx.sync().unwrap();
    ctx.trim_pool();
    assert_eq!(ctx.bind_cache_len(), 1);
    drop(a);
    (0..2 * NEED_WINDOW).for_each(|_| drop(ctx.alloc(1024).unwrap()));
    assert_eq!(ctx.bind_cache_len(), 1);
    ctx.sync().unwrap();
    assert_eq!((ctx.bind_cache_len(), ctx.bind_index_size()), (0, (0, 0)));
}

#[test]
fn only_pool_buffers_are_cached() {
    let ctx = try_private_gpu!();
    let k = ctx.kernel(&ADD_PARAM, Spec::new()).unwrap();
    let (raw, before) = (raw_buf(ctx.wgpu_device(), 256, wgpu::BufferUsages::STORAGE), bgs(&ctx));
    (0..5).for_each(|_| d1(&ctx, &k, &raw, 0, 1.0, 1));
    assert_eq!((bgs(&ctx) - before, ctx.bind_cache_len()), (5, 0));
    (0..5).for_each(|_| d1(&ctx, &k, ctx.dummy(), 0, 1.0, 1));
    assert_eq!((bgs(&ctx) - before, ctx.bind_cache_len()), (7, 1));
    ctx.sync().unwrap();
}

#[test]
fn pool_reports_the_buffers_it_lets_go() {
    let ctx = gpu!();
    let (dev, usage, mut pool) = (ctx.wgpu_device(), wgpu::BufferUsages::STORAGE, BufferPool::new(1024));
    let (flag, a) = (pool.retired_flag(), pool.take(dev, 1024, usage));
    let id_a = crate::context::buffer_id(&a);
    assert!(pool.owns(id_a));
    pool.give(a, 1024);
    assert!(pool.owns(id_a) && matches!(pool.take_retired(), Retired::None));
    assert!(!flag.load(Ordering::Relaxed));
    let mut x = pool.take(dev, 2048, usage);
    let id_x = crate::context::buffer_id(&x);
    for _ in 0..2 * NEED_WINDOW {
        pool.give(x, 2048);
        x = pool.take(dev, 2048, usage);
    }
    pool.give(x, 2048);
    assert!(flag.load(Ordering::Relaxed));
    assert!(matches!(pool.take_retired(), Retired::Some(ids) if ids == FxSet::from_iter([id_a])));
    assert!(!pool.owns(id_a) && pool.owns(id_x) && !flag.load(Ordering::Relaxed));
    pool.clear();
    assert!(matches!(pool.take_retired(), Retired::Some(ids) if ids == FxSet::from_iter([id_x])));
    assert!(!pool.owns(id_x) && !pool.owns(crate::context::buffer_id(ctx.dummy())));

    let mut big = BufferPool::new(1 << 30);
    let held: Vec<_> = (0..5000).map(|_| big.take(dev, 256, usage)).collect();
    let ids: Vec<u64> = held.iter().map(crate::context::buffer_id).collect();
    held.into_iter().for_each(|x| big.give(x, 256));
    big.clear();
    assert!(matches!(big.take_retired(), Retired::All) && ids.iter().all(|&id| !big.owns(id)));
}

#[test]
fn bind_cache_is_bounded() {
    let ctx = gpu!();
    let (dev, k, uniform, bufs) = env(&ctx, &THREE, 24);
    let parts = |i: usize| [i % 24, i / 24 % 24, i / 576 % 24];
    let three = |i: usize| parts(i).map(|j| &bufs[j]);
    let mut cache = BindCache::default();
    let get = |c: &mut BindCache, i| {
        let mut m = false;
        c.get(dev, &k.layout, &uniform, &three(i), |_, _| true, &mut m);
        m
    };
    let holds = |c: &BindCache, i| c.holds(&k.layout, &uniform, &three(i));
    let mut created = 0;
    for i in 1..=3 * GENERATION {
        assert!(get(&mut cache, i) && holds(&cache, i).is_none());
        assert!(get(&mut cache, i) && holds(&cache, i) == Some(true));
        created += 2 + usize::from(i % 1000 == 1 && get(&mut cache, 0));
        assert!(cache.len() <= 2 * GENERATION && cache.index_size().1 <= 3 * cache.len());
    }
    let newest = 3 * GENERATION;
    assert!(created == 6 * GENERATION + 2 && holds(&cache, 0).is_some());
    assert!(cache.len() > GENERATION && cache.len() + 8 < 2 * GENERATION);
    let r = parts(newest)[0];
    let mut old = (1..newest).rev().filter(|&i| parts(i).contains(&r) && holds(&cache, i) == Some(false));
    let (probed, stays_old) = (old.next().unwrap(), old.next().unwrap());
    let un = (1..newest).rev().find(|&i| !parts(i).contains(&r) && holds(&cache, i).is_some()).unwrap();
    assert_eq!(holds(&cache, newest), Some(true));
    assert!([newest, probed, un].into_iter().all(|i| !get(&mut cache, i)));
    assert_eq!((holds(&cache, probed), holds(&cache, stays_old)), (Some(true), Some(false)));
    let before = cache.len();
    cache.retire(&FxSet::from_iter([crate::context::buffer_id(&bufs[r])]));
    assert!(cache.len() < before && cache.index_size().1 <= 3 * cache.len());
    assert!(holds(&cache, stays_old).is_none() && !get(&mut cache, un));
    assert!([newest, probed].into_iter().all(|i| holds(&cache, i).is_none() && get(&mut cache, i)));
}

#[test]
fn the_reverse_index_stays_bounded() {
    let ctx = gpu!();
    let (dev, k, u, bs) = env(&ctx, &THREE, 2);
    let (mut cache, mut made) = (BindCache::default(), false);
    for _ in 0..1000 {
        let s = raw_buf(dev, 256, wgpu::BufferUsages::STORAGE);
        for _ in 0..2 {
            cache.get(dev, &k.layout, &u, &[&bs[0], &s, &bs[1]], |_, _| true, &mut made);
        }
        assert_eq!((cache.len(), cache.index_size()), (1, (3, 3)));
        cache.retire(&FxSet::from_iter([crate::context::buffer_id(&s)]));
        assert_eq!((cache.len(), cache.index_size()), (0, (0, 0)));
    }
}

#[test]
fn the_bind_cache_can_be_switched_off() {
    let ctx = try_private_gpu!();
    let (k, a) = (ctx.kernel(&ADD_PARAM, Spec::new()).unwrap(), zeros(&ctx, 64, DType::F32));
    let run = |n| {
        let before = bgs(&ctx);
        (0..n).for_each(|_| d1(&ctx, &k, a.raw(), 64, 1.0, 1));
        bgs(&ctx) - before
    };
    assert_eq!(run(5), 2);
    ctx.set_bind_cache(false);
    assert_eq!((ctx.bind_cache_len(), run(5), ctx.bind_cache_len()), (0, 5, 0));
    ctx.set_bind_cache(true);
    assert_eq!((run(5), a.to_vec().unwrap()), (2, vec![15.0; 64]));
}

#[test]
fn pipeline_dedup_skips_redundant_set_pipeline_within_pass() {
    let ctx = try_private_gpu!();
    ctx.set_flush_interval(64);
    let (k1, k2) = (ctx.kernel(&ADD_PARAM, Spec::new()).unwrap(), ctx.kernel(&SET_AT, Spec::new()).unwrap());
    let (a, b) = (zeros(&ctx, 64, DType::F32), zeros(&ctx, 64, DType::F32));
    let (add, set) = (|f| d1(&ctx, &k1, a.raw(), 64, f, 1), |u, f| d1(&ctx, &k2, b.raw(), u, f, 1));
    let p = |f: &dyn Fn()| {
        let before = ctx.pipeline_sets();
        f();
        ctx.pipeline_sets() - before
    };
    ctx.sync().unwrap();
    assert_eq!(p(&|| (0..5).for_each(|_| add(1.0))), 1);
    assert_eq!(
        p(&|| {
            set(0, 7.0);
            set(1, 9.0);
            add(2.0);
        }),
        2
    );
    assert_eq!(
        p(&|| {
            ctx.copy(a.raw(), 0, b.raw(), 16, 16);
            add(3.0);
        }),
        1
    );
    assert_eq!(
        p(&|| {
            ctx.clear(b.raw(), 16);
            add(1.0);
        }),
        1
    );
    assert_eq!(
        p(&|| {
            ctx.flush();
            add(4.0);
        }),
        1
    );
    let bv = b.to_vec().unwrap();
    assert_eq!((a.to_vec().unwrap(), bv[0], bv[1], bv[4]), (vec![15.0; 64], 0.0, 0.0, 7.0));

    ctx.trace_begin();
    (0..2).for_each(|_| add(1.0));
    ctx.clear(b.raw(), 8);
    add(1.0);
    set(2, 42.0);
    set(3, 43.0);
    let frozen = ctx.freeze(&ctx.trace_end()).unwrap();
    ctx.sync().unwrap();
    assert_eq!(p(&|| ctx.replay_frozen(&frozen)), 3);
    let bv = b.to_vec().unwrap();
    assert_eq!((a.to_vec().unwrap(), bv[2], bv[3]), (vec![21.0; 64], 42.0, 43.0));
}

#[test]
fn bind_cache_spills_cleanly_past_inline_entry_threshold() {
    let ctx = gpu!();
    if ctx.caps().max_storage_buffers < 26 {
        return;
    }
    const N: usize = 26;
    static STORAGE_26: [Access; N] = [Access::Read; N];
    static WIDE: KernelDef = KernelDef {
        name: "test_wide_26_binds",
        storage: &STORAGE_26,
        source: Source::Generated(|_| {
            let mut s: String = (0..N)
                .map(|i| format!("@group(0) @binding({}) var<storage, read> B{i}: array<f32>;\n", i + 1))
                .collect();
            s.push_str("@compute @workgroup_size(1) fn main() { _ = B0[0] + B25[0]; }\n");
            s
        }),
    };
    let (dev, k, uniform, bufs) = env(&ctx, &WIDE, N);
    let (refs, mut cache) = (bufs.iter().collect::<Vec<_>>(), BindCache::default());
    let steps = [(false, true, 0), (false, true, 0), (true, true, 0), (true, true, 1), (true, false, 1)];
    for (allow, expect_made, expect_len) in steps {
        let mut made = false;
        cache.get(dev, &k.layout, &uniform, &refs, |_, _| allow, &mut made);
        assert_eq!((made, cache.len()), (expect_made, expect_len));
    }
    assert_eq!(cache.index_size(), (N, N));
}
