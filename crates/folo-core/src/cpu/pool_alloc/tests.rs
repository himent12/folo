use super::*;

const N: usize = MIN_POOLED;

fn put(p: &mut Pool, n: usize, limit: usize) -> usize {
    p.put(vec![0.0; n], limit).len()
}

fn workload(p: &mut Pool, n: usize, k: usize, calls: usize, limit: usize) -> Vec<usize> {
    (0..calls)
        .map(|_| {
            let bufs: Vec<_> = (0..k).map(|_| p.take(n)).collect();
            let misses = bufs.iter().filter(|b| b.is_none()).count();
            bufs.into_iter().for_each(|b| drop(p.put(b.unwrap_or_else(|| vec![0.0; n]), limit)));
            misses
        })
        .collect()
}

fn cached(p: &Pool) -> Vec<usize> {
    let mut v: Vec<_> = p.free.iter().filter(|(_, c)| !c.bufs.is_empty()).map(|(&n, _)| n).collect();
    v.sort();
    v
}

#[test]
fn pool_eviction_working_set_oversized_and_forget_invariants() {
    // 1. Full cache admits each new working set once old lengths go stale.
    let (limit, mut p) = (8 * N * 4, Pool::default());
    assert_eq!((workload(&mut p, N, 8, 1, limit), p.bytes), (vec![8], limit));
    for (n, k) in [(2 * N, 4), (4 * N, 2)] {
        let misses = workload(&mut p, n, k, 40, limit);
        assert!(
            misses[0] == k
                && misses[..4].iter().sum::<usize>() < 4 * k
                && misses[4..].iter().all(|&m| m == 0)
        );
        assert_eq!((p.bytes, cached(&p)), (limit, vec![n]));
    }

    // 2. Working set larger than cache keeps its cached part without churning once settled.
    for m in [6, 12, 24, 48] {
        let (limit, mut p, mut hits, mut gone) = (4 * (N + m) * 4, Pool::default(), 0, 0);
        for round in 0..40 {
            for n in N..N + m {
                let (hit, out) = (p.take(n).is_some(), put(&mut p, n, limit));
                if round >= 30 {
                    (hits, gone) = (hits + hit as usize, gone + out);
                }
            }
        }
        assert_eq!((hits, gone, cached(&p).len()), (40, 10 * (m - 4), 4), "{m} lengths");
    }

    // 3. Returns larger than limit never age cached lengths.
    let (limit, mut p, mut hits) = (4 * N * 4, Pool::default(), 0);
    for _ in 0..100 {
        hits += p.take(N).is_some() as usize;
        put(&mut p, N, limit);
        assert!(p.take(9 * N).is_none() && put(&mut p, 9 * N, limit) == 1);
    }
    assert_eq!((hits, p.traffic), (99, 100 * N as u64 * 4));

    // 4. Full cache skips rescan until `next_stale`; smaller limit resets stale deadline immediately.
    let (limit, mut p) = (2 * N * 4, Pool::default());
    (0..2).for_each(|_| {
        put(&mut p, N, limit);
    });
    assert_eq!(
        (put(&mut p, N + 1, limit), p.scans, p.next_stale),
        (1, 1, 2 * limit as u64 + 2 * N as u64 * 4)
    );
    assert_eq!((put(&mut p, N + 1, limit), p.scans), (1, 1));
    while p.traffic + (N as u64 + 1) * 4 < p.next_stale {
        assert_eq!(put(&mut p, N + 1, limit), 1);
    }
    assert_eq!((p.scans, put(&mut p, N + 1, limit), p.scans, p.bytes), (1, 2, 2, (N + 1) * 4));

    let (mut p, big, small) = (Pool::default(), 8 * N * 4, 2 * N * 4);
    (0..8).for_each(|_| {
        put(&mut p, N, big);
    });
    assert_eq!(put(&mut p, N + 1, big), 1);
    p.set_limit(small);
    (0..2).for_each(|_| {
        put(&mut p, N, small);
    });
    let last = p.traffic;
    while put(&mut p, 2 * N, small) != 2 {
        assert!(p.traffic < last + 3 * small as u64);
    }
    assert_eq!(cached(&p), [2 * N]);

    // 5. Unbounded limit never overflows; one-shot lengths are forgotten.
    let (mut p, mut out) = (Pool::default(), Vec::new());
    (0..64).for_each(|i| assert_eq!(put(&mut p, N + i, usize::MAX), 0));
    assert!(p.take(N).is_some());
    p.forget(usize::MAX);
    p.evict_stale(usize::MAX, &mut out);
    assert!(out.is_empty());
    assert_eq!((p.bytes, p.next_forget, p.next_stale), ((63 * N + 64 * 63 / 2) * 4, u64::MAX, u64::MAX));

    let (limit, mut p) = (4 * N * 4, Pool::default());
    (0..2000).for_each(|i| {
        put(&mut p, N + i, limit);
    });
    assert!(p.free.len() <= FORGET_LIMITS as usize * 4 + 8, "{} records", p.free.len());
}

#[test]
fn tls_magazine_hits_spills_clears_and_reclaims_on_thread_exit() {
    static TEST_CACHE: Cache = Cache::new(1 << 24);
    let slot = TEST_CACHE.register_slot();
    let rec = |n: usize| TEST_CACHE.recycle_with_slot(Some(&slot), vec![0.0; n]);
    let take_s = |n: usize| TEST_CACHE.take_with_slot(Some(&slot), n);
    let stats = || (TEST_CACHE.tls_bytes(), TEST_CACHE.bytes());

    let v = vec![1.25f32; N];
    let ptr = v.as_ptr();
    TEST_CACHE.recycle_with_slot(Some(&slot), v);
    assert_eq!(stats(), (N * 4, N * 4));
    let v = take_s(N).expect("TLS hit");
    assert_eq!((v.as_ptr(), TEST_CACHE.bytes()), (ptr, 0));

    (0..TLS_MAX_BUFS + 3).for_each(|i| rec(N + i));
    let expected_tls: usize = (3..TLS_MAX_BUFS + 3).map(|i| (N + i) * 4).sum();
    let expected_pool: usize = (0..3).map(|i| (N + i) * 4).sum();
    assert_eq!((stats().0, stats().1 - expected_tls), (expected_tls, expected_pool));
    assert!(TEST_CACHE.take_with_slot(None, N).is_some() && take_s(N + TLS_MAX_BUFS + 2).is_some());

    let ((tx_ready, rx_ready), (tx_exit, rx_exit)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
    let worker = std::thread::spawn(move || {
        let wslot = TEST_CACHE.register_slot();
        TEST_CACHE.recycle_with_slot(Some(&wslot), vec![0.0; N * 2]);
        tx_ready.send(()).unwrap();
        rx_exit.recv().unwrap();
        TEST_CACHE.recycle_with_slot(Some(&wslot), vec![0.0; N * 3]);
    });
    rx_ready.recv().unwrap();
    assert!(TEST_CACHE.bytes() >= N * 2 * 4);
    TEST_CACHE.clear();
    assert_eq!(TEST_CACHE.bytes(), 0);
    tx_exit.send(()).unwrap();
    worker.join().unwrap();
    assert_eq!(TEST_CACHE.bytes(), 0);

    rec(N);
    TEST_CACHE.set_limit(0);
    assert_eq!(TEST_CACHE.bytes(), 0);
    rec(N);
    assert_eq!(TEST_CACHE.bytes(), 0);

    TEST_CACHE.set_limit(4 * N * 4);
    for m in [1, 3] {
        rec(m * N);
    }
    assert_eq!(stats(), (N * 4, 4 * N * 4));
    assert!(take_s(3 * N).is_some() && take_s(N).is_some());
    for m in [2, 3] {
        rec(m * N);
    }
    assert_eq!(stats(), (0, 3 * N * 4));
    assert!(take_s(3 * N).is_some());
    TEST_CACHE.clear();
}

fn run_limit_race(
    cache: &'static Cache,
    new_limit: usize,
    blocker: impl FnOnce(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>) + Send + 'static,
    while_waiting: impl FnOnce(),
) {
    let ((tx_locked, rx_locked), (tx_go, rx_go)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
    let t_block = std::thread::spawn(move || blocker(tx_locked, rx_go));
    rx_locked.recv().unwrap();
    let t_shrink = std::thread::spawn(move || cache.set_limit(new_limit));
    while cache.limit.load(Ordering::Acquire) != new_limit {
        std::thread::yield_now();
    }
    while_waiting();
    tx_go.send(()).unwrap();
    t_block.join().unwrap();
    t_shrink.join().unwrap();
    assert!(cache.bytes() <= new_limit);
    cache.clear();
}

#[test]
fn cache_budget_limit_reduction_and_clear_are_atomic_across_levels() {
    static CLEAR_CACHE: Cache = Cache::new(8 * N * 4);
    let slot = CLEAR_CACHE.register_slot();
    CLEAR_CACHE.recycle_with_slot(Some(&slot), vec![0.0; N]);
    CLEAR_CACHE.recycle_with_slot(Some(&slot), vec![0.0; 5 * N]);
    assert_eq!((CLEAR_CACHE.tls_bytes(), CLEAR_CACHE.bytes()), (N * 4, 6 * N * 4));
    CLEAR_CACHE.epoch.fetch_add(1, Ordering::AcqRel);
    assert!(
        CLEAR_CACHE.take_with_slot(Some(&slot), N).is_none()
            && CLEAR_CACHE.take_with_slot(Some(&slot), 5 * N).is_none()
    );
    assert_eq!(CLEAR_CACHE.bytes(), 0);

    let old_epoch = CLEAR_CACHE.epoch.load(Ordering::Acquire);
    CLEAR_CACHE.clear();
    CLEAR_CACHE.recycle_with_slot(Some(&slot), vec![0.0; 2 * N]);
    CLEAR_CACHE.put_global([vec![0.0; 7 * N]], old_epoch);
    assert_eq!(CLEAR_CACHE.tls_bytes(), 2 * N * 4);
    assert!(CLEAR_CACHE.take_with_slot(Some(&slot), 2 * N).is_some());

    const LIMIT: usize = 8 * N * 4;
    static RACE_CACHE: Cache = Cache::new(LIMIT);
    let threads: Vec<_> = (0..4)
        .map(|tid| {
            std::thread::spawn(move || {
                let s = RACE_CACHE.register_slot();
                for step in 0..200 {
                    let len = if (tid + step) % 2 == 0 { 4 * N } else { 6 * N };
                    RACE_CACHE.recycle_with_slot(Some(&s), vec![0.0; len]);
                    assert!(RACE_CACHE.bytes() <= LIMIT);
                    let _ = RACE_CACHE.take_with_slot(Some(&s), len);
                }
            })
        })
        .collect();
    threads.into_iter().for_each(|t| t.join().unwrap());
    RACE_CACHE.clear();
    assert_eq!(RACE_CACHE.bytes(), 0);

    static LIMIT_CACHE: Cache = Cache::new(8 * N * 4);
    let wslot = LIMIT_CACHE.register_slot();
    let wslot_bg = wslot.clone();
    run_limit_race(
        &LIMIT_CACHE,
        2 * N * 4,
        move |tx, rx| {
            let mut s = wslot_bg.slot.lock().unwrap();
            let (ep, lim) =
                (LIMIT_CACHE.epoch.load(Ordering::Acquire), LIMIT_CACHE.limit.load(Ordering::Acquire));
            tx.send(()).unwrap();
            rx.recv().unwrap();
            let (mut spill, mut stale) = (Vec::new(), Vec::new());
            s.sync_epoch(ep, &mut stale, &wslot_bg.live_bytes);
            assert!(s.put(vec![0.0; 3 * N], lim, &mut spill, &wslot_bg.live_bytes).is_none());
        },
        || {},
    );
    drop(wslot);

    static COMBO_CACHE: Cache = Cache::new(8 * N * 4);
    let cslot = COMBO_CACHE.register_slot();
    run_limit_race(
        &COMBO_CACHE,
        5 * N * 4,
        |tx, rx| {
            let mut g = COMBO_CACHE.pool.lock().unwrap();
            let (lim, ep) =
                (COMBO_CACHE.limit.load(Ordering::Acquire), COMBO_CACHE.epoch.load(Ordering::Acquire));
            g.sync_epoch(ep, &COMBO_CACHE.pool_bytes, &COMBO_CACHE.total_credit);
            tx.send(()).unwrap();
            rx.recv().unwrap();
            let p = g.pool.get_or_insert_with(Pool::default);
            let before = p.bytes;
            assert!(p.put_with_budget(vec![0.0; 5 * N], lim, Some(&COMBO_CACHE.total_credit)).is_empty());
            COMBO_CACHE.pool_bytes.fetch_add(p.bytes - before, Ordering::AcqRel);
        },
        || COMBO_CACHE.recycle_with_slot(Some(&cslot), vec![0.0; 2 * N]),
    );
    drop(cslot);
}

#[test]
fn batched_credit_tls_zero_global_rmw_hot_path_and_mt_stress() {
    // 1. Batched credit: after initial credit grant, repeated hot take/recycle cycles perform zero
    // global credit updates while keeping `bytes()` and `tls_bytes()` exact.
    static HOT_CACHE: Cache = Cache::new(1 << 26);
    let slot = HOT_CACHE.register_slot();
    HOT_CACHE.recycle_with_slot(Some(&slot), vec![0.0; N]);
    let credit_after_first = HOT_CACHE.tls_credit.load(Ordering::Acquire);
    assert!(credit_after_first >= CREDIT_CHUNK, "expected batched credit >= 1 MiB, got {credit_after_first}");
    assert_eq!((HOT_CACHE.tls_bytes(), HOT_CACHE.bytes()), (N * 4, N * 4));
    for _ in 0..64 {
        let v = HOT_CACHE.take_with_slot(Some(&slot), N).expect("hot TLS hit");
        assert_eq!((HOT_CACHE.tls_bytes(), HOT_CACHE.bytes()), (0, 0));
        assert_eq!(HOT_CACHE.tls_credit.load(Ordering::Acquire), credit_after_first);
        HOT_CACHE.recycle_with_slot(Some(&slot), v);
        assert_eq!((HOT_CACHE.tls_bytes(), HOT_CACHE.bytes()), (N * 4, N * 4));
        assert_eq!(HOT_CACHE.tls_credit.load(Ordering::Acquire), credit_after_first);
    }
    drop(slot);
    assert_eq!(
        (
            HOT_CACHE.bytes(),
            HOT_CACHE.tls_credit.load(Ordering::Acquire),
            HOT_CACHE.total_credit.load(Ordering::Acquire)
        ),
        (0, 0, 0)
    );

    // 2. Multi-threaded stress: concurrent alloc/recycle across 12 threads with interleaved
    // `clear()`, `set_limit()` shrink/grow, and thread spawn/join verifying zero leaked credit/bytes.
    const MAX_LIM: usize = 32 * N * 4;
    static STRESS_CACHE: Cache = Cache::new(MAX_LIM);
    let done = Arc::new(AtomicBool::new(false));
    let done_ctrl = done.clone();
    let ctrl = std::thread::spawn(move || {
        for step in 0..40 {
            if step % 5 == 0 {
                STRESS_CACHE.clear();
            } else {
                let lim = [4 * N * 4, 16 * N * 4, 0, MAX_LIM][step % 4];
                STRESS_CACHE.set_limit(lim);
            }
            std::thread::yield_now();
        }
        STRESS_CACHE.set_limit(MAX_LIM);
        done_ctrl.store(true, Ordering::Release);
    });
    let mut workers = Vec::new();
    for tid in 0..12usize {
        let d = done.clone();
        workers.push(std::thread::spawn(move || {
            let s = STRESS_CACHE.register_slot();
            let mut step = 0usize;
            while !d.load(Ordering::Acquire) || step < 120 {
                let len = N * (1 + ((tid + step) % 6));
                let v = STRESS_CACHE.take_with_slot(Some(&s), len).unwrap_or_else(|| vec![0.0; len]);
                assert_eq!(v.len(), len);
                STRESS_CACHE.recycle_with_slot(Some(&s), v);
                assert!(STRESS_CACHE.bytes() <= MAX_LIM);
                step += 1;
            }
        }));
    }
    ctrl.join().unwrap();
    for w in workers {
        w.join().unwrap();
    }
    STRESS_CACHE.clear();
    assert_eq!(
        (
            STRESS_CACHE.bytes(),
            STRESS_CACHE.tls_bytes(),
            STRESS_CACHE.pool_bytes.load(Ordering::Acquire),
            STRESS_CACHE.tls_credit.load(Ordering::Acquire),
            STRESS_CACHE.total_credit.load(Ordering::Acquire),
        ),
        (0, 0, 0, 0, 0)
    );

    // 3. `poison_uninit(true)` fills even TLS-hit recycled buffers with NaN.
    struct PoisonGuard;
    impl Drop for PoisonGuard {
        fn drop(&mut self) {
            poison_uninit(false);
        }
    }
    let _pg = PoisonGuard;
    let buf = vec![3.25f32; N];
    recycle(buf);
    poison_uninit(true);
    let poisoned = alloc_uninit(N);
    assert_eq!(poisoned.len(), N);
    assert!(poisoned.iter().all(|v| v.is_nan()), "poison_uninit(true) must fill recycled buffers with NaN");
    recycle(poisoned);
    poison_uninit(false);
    clear_buffer_cache();
}

#[test]
fn idle_tls_credit_is_reclaimed_when_tls_global_cap_is_exhausted() {
    // Limit = 4 MiB => `tls_global_cap = 2 MiB`, `per_thread_cap = 2 MiB`, `batch_chunk = 512 KiB`.
    // Four idle slots reserve the full `2 MiB` `tls_global_cap` then empty their buffers.
    const LIMIT: usize = 4 * CREDIT_CHUNK;
    static RECLAIM_CACHE: Cache = Cache::new(LIMIT);
    let idle_slots: Vec<_> = (0..4)
        .map(|_| {
            let s = RECLAIM_CACHE.register_slot();
            RECLAIM_CACHE.recycle_with_slot(Some(&s), vec![0.0; N]);
            let _ = RECLAIM_CACHE.take_with_slot(Some(&s), N).expect("own TLS hit");
            s
        })
        .collect();
    assert_eq!(RECLAIM_CACHE.tls_bytes(), 0);
    assert_eq!(RECLAIM_CACHE.tls_credit.load(Ordering::Acquire), LIMIT / 2);

    // A new thread's slot must reclaim idle credit and keep its recycled buffer in TLS (not spill to pool).
    let fresh = RECLAIM_CACHE.register_slot();
    RECLAIM_CACHE.recycle_with_slot(Some(&fresh), vec![0.0; N]);
    assert_eq!(fresh.live_bytes.load(Ordering::Acquire), N * 4);
    assert_eq!(RECLAIM_CACHE.tls_bytes(), N * 4);
    assert_eq!(RECLAIM_CACHE.pool_bytes.load(Ordering::Acquire), 0);
    assert!(RECLAIM_CACHE.take_with_slot(Some(&fresh), N).is_some());

    drop(fresh);
    drop(idle_slots);
    assert_eq!(
        (
            RECLAIM_CACHE.bytes(),
            RECLAIM_CACHE.tls_credit.load(Ordering::Acquire),
            RECLAIM_CACHE.total_credit.load(Ordering::Acquire),
        ),
        (0, 0, 0)
    );
}
