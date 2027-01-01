use super::*;

const N: usize = MIN_POOLED;

/// Return a buffer that was once asked for and missing.
fn put(p: &mut Pool, n: usize, limit: usize) -> usize {
    p.free.entry(n).or_insert_with(|| Class::new(p.traffic)).lacked += 1;
    p.put(vec![0.0; n], limit).len()
}
fn put_n(p: &mut Pool, n: usize, limit: usize, count: usize) {
    for _ in 0..count {
        let _ = put(p, n, limit);
    }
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
fn rec(c: &Cache, s: &Arc<SlotEntry>, n: usize) {
    c.recycle_with_slot(Some(s), c.take_from_pool(n).unwrap_or_else(|| vec![0.0; n]));
}
fn take(c: &Cache, s: &Arc<SlotEntry>, n: usize) -> Option<Vec<f32>> {
    c.take_with_slot(Some(s), n)
}
fn assert_drained(c: &Cache) {
    assert_eq!(
        (
            c.bytes(),
            c.tls_bytes(),
            c.pool_bytes.load(Ordering::Acquire),
            c.tls_credit.load(Ordering::Acquire),
            c.total_credit.load(Ordering::Acquire),
        ),
        (0, 0, 0, 0, 0)
    );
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
        let _ = put(&mut p, N, limit);
        assert!(p.take(9 * N).is_none() && put(&mut p, 9 * N, limit) == 1);
    }
    assert_eq!((hits, p.traffic), (99, 100 * N as u64 * 4));

    // 4. Full cache skips rescan until `next_stale`; smaller limit resets stale deadline immediately.
    let (limit, mut p) = (2 * N * 4, Pool::default());
    put_n(&mut p, N, limit, 2);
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
    put_n(&mut p, N, big, 8);
    assert_eq!(put(&mut p, N + 1, big), 1);
    p.set_limit(small);
    put_n(&mut p, N, small, 2);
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
    for i in 0..2000 {
        let _ = put(&mut p, N + i, limit);
    }
    assert!(p.free.len() <= FORGET_LIMITS as usize * 4 + 8, "{} records", p.free.len());
}

#[test]
fn buffers_that_nobody_asked_for_are_not_kept() {
    // The pool: as many free buffers of a length as were missing, also after an eviction.
    let (limit, mut p) = (4 * N * 4, Pool::default());
    assert_eq!((p.put(vec![0.0; N], limit).len(), p.bytes, p.free.len(), p.traffic), (1, 0, 0, 0));
    assert!(p.take(N).is_none() && p.take(N).is_none());
    let left: Vec<_> = (0..3).map(|_| p.put(vec![0.0; N], limit).len()).collect();
    assert_eq!((left, p.bytes), (vec![0, 0, 1], 2 * N * 4));
    while cached(&p) != [3 * N] {
        put(&mut p, 3 * N, limit);
    }
    assert_eq!(p.put(vec![0.0; N], limit).len(), 1, "both buffers were evicted");
    assert_eq!(workload(&mut p, 2 * N, 1, 8, limit)[7], 0, "a new length finds room");

    // The time that a new buffer is in use is not idle time. Only after very long use its record is gone, and it is
    // missing once more.
    for (limits_of_traffic, misses) in [(8, 0), (40, 0), (LENT_LIMITS + 40, 1)] {
        let mut p = Pool::default();
        assert!(p.take(N).is_none());
        while p.traffic < limits_of_traffic * limit as u64 {
            workload(&mut p, 2 * N, 1, 1, limit);
        }
        p.put(vec![0.0; N], limit);
        assert_eq!(p.free.get(&N).map(|c| c.idle), (misses == 0).then_some(Some(0)));
        assert_eq!(workload(&mut p, N, 1, 4, limit), [misses, 0, 0, 0]);
    }

    // Both levels: pictures from outside leave nothing but what one magazine holds, and the work buffer stays.
    static PICTURES: Cache = Cache::new(1 << 30);
    let (slot, big, mut misses) = (PICTURES.register_slot(), TLS_MAX_BUF_BYTES / 4 + 1, 0);
    for _ in 0..50 {
        let work = take(&PICTURES, &slot, big).unwrap_or_else(|| {
            misses += 1;
            vec![0.0; big]
        });
        PICTURES.recycle_with_slot(Some(&slot), vec![0.0; 2 * big]);
        PICTURES.recycle_with_slot(Some(&slot), vec![0.0; N]);
        PICTURES.recycle_with_slot(Some(&slot), work);
    }
    assert_eq!((misses, PICTURES.pool_bytes.load(Ordering::Acquire)), (1, big * 4));
    assert!(PICTURES.tls_bytes() <= TLS_MAX_BYTES);

    // A lower limit starts the counts anew, and lengths above it leave no record.
    PICTURES.set_limit(4 * N * 4);
    assert_eq!(PICTURES.pool_bytes.load(Ordering::Acquire), 0);
    (1..100).for_each(|i| assert!(PICTURES.take_with_slot(None, 4 * N + i).is_none()));
    assert_eq!(lock(&PICTURES.pool).pool.as_ref().map_or(0, |p| p.free.len()), 0);
    for misses in [3, 0] {
        let held: Vec<_> = (0..3).map(|_| PICTURES.take_with_slot(None, N)).collect();
        assert_eq!(held.iter().filter(|b| b.is_none()).count(), misses);
        for b in held {
            PICTURES.recycle_with_slot(None, b.unwrap_or_else(|| vec![0.0; N]));
        }
        PICTURES.recycle_with_slot(None, vec![0.0; N]);
        assert_eq!(PICTURES.bytes(), 3 * N * 4);
    }
    PICTURES.clear();
}

#[test]
fn counts_follow_what_the_cache_drops_and_lends_for_long() {
    // A buffer that is held for longer than an unused record lasts, again and again, is missing once.
    let (limit, mut p) = (4 * N * 4, Pool::default());
    let missing = (0..6).filter(|_| {
        let held = p.take(N);
        workload(&mut p, 2 * N, 1, 40, limit);
        let missed = held.is_none();
        p.put(held.unwrap_or_else(|| vec![0.0; N]), limit);
        missed
    });
    assert_eq!(missing.count(), 1);
    // And the time that it was held does not protect it once others need the room.
    let last = p.traffic;
    while cached(&p) != [4 * N] {
        put(&mut p, 4 * N, limit);
        assert!(p.traffic <= last + 4 * limit as u64);
    }

    // A buffer that the pool turns away does not push work buffers out of the magazines.
    static WORK: Cache = Cache::new(8 << 20);
    let (slot, work, large) = (WORK.register_slot(), 1 << 18, 15 << 17);
    let missing = (0..12).filter(|_| {
        let buf = take(&WORK, &slot, work);
        let missed = buf.is_none();
        WORK.recycle_with_slot(Some(&slot), buf.unwrap_or_else(|| vec![0.0; work]));
        WORK.recycle_with_slot(Some(&slot), vec![0.0; large]);
        missed
    });
    assert_eq!(missing.count(), 1);

    // Work buffers that the magazines lose to a large one or to a lower limit no longer count as lent, so nothing from
    // outside can take their place.
    let lacked = |n| lock(&WORK.pool).pool.as_ref().and_then(|p| p.free.get(&n)).map(|c| c.lacked);
    assert_eq!(lacked(work), Some(1));
    assert!(take(&WORK, &slot, large).is_none());
    WORK.recycle_with_slot(Some(&slot), vec![0.0; large]);
    assert_eq!((WORK.bytes(), lacked(work), lacked(large)), (large * 4, Some(0), Some(1)));
    WORK.clear();
    WORK.set_limit(16 << 20);
    assert!(take(&WORK, &slot, 4 * work).is_none());
    WORK.recycle_with_slot(Some(&slot), vec![0.0; 4 * work]);
    WORK.set_limit(6 << 20);
    WORK.recycle_with_slot(None, vec![0.0; 4 * work]);
    assert_eq!((WORK.bytes(), lacked(4 * work)), (0, Some(0)));

    // Neither does a lent buffer that comes back while a lower limit has no room for it.
    for _ in 0..8 {
        WORK.set_limit(8 << 20);
        let held = WORK.take_with_slot(None, work).unwrap_or_else(|| vec![0.0; work]);
        WORK.set_limit(1 << 19);
        WORK.recycle_with_slot(None, held);
    }
    WORK.set_limit(8 << 20);
    (0..8).for_each(|_| WORK.recycle_with_slot(None, vec![0.0; work]));
    assert_eq!((WORK.bytes(), lacked(work)), (0, None));
}

#[test]
fn tls_magazine_hits_spills_clears_and_reclaims_on_thread_exit() {
    static TEST_CACHE: Cache = Cache::new(1 << 24);
    let slot = TEST_CACHE.register_slot();
    let stats = || (TEST_CACHE.tls_bytes(), TEST_CACHE.bytes());

    let v = vec![1.25f32; N];
    let ptr = v.as_ptr();
    TEST_CACHE.recycle_with_slot(Some(&slot), v);
    assert_eq!(stats(), (N * 4, N * 4));
    let v = take(&TEST_CACHE, &slot, N).expect("TLS hit");
    assert_eq!((v.as_ptr(), TEST_CACHE.bytes()), (ptr, 0));

    (0..TLS_MAX_BUFS + 3).for_each(|i| rec(&TEST_CACHE, &slot, N + i));
    let expected_tls: usize = (3..TLS_MAX_BUFS + 3).map(|i| (N + i) * 4).sum();
    let expected_pool: usize = (0..3).map(|i| (N + i) * 4).sum();
    assert_eq!((stats().0, stats().1 - expected_tls), (expected_tls, expected_pool));
    assert!(
        TEST_CACHE.take_with_slot(None, N).is_some()
            && take(&TEST_CACHE, &slot, N + TLS_MAX_BUFS + 2).is_some()
    );

    let ((tx_ready, rx_ready), (tx_exit, rx_exit)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
    let worker = std::thread::spawn(move || {
        let wslot = TEST_CACHE.register_slot();
        rec(&TEST_CACHE, &wslot, N * 2);
        tx_ready.send(()).unwrap();
        rx_exit.recv().unwrap();
        rec(&TEST_CACHE, &wslot, N * 3);
    });
    rx_ready.recv().unwrap();
    assert!(TEST_CACHE.bytes() >= N * 2 * 4);
    TEST_CACHE.clear();
    assert_eq!(TEST_CACHE.bytes(), 0);
    tx_exit.send(()).unwrap();
    worker.join().unwrap();
    assert_eq!(TEST_CACHE.bytes(), 0);

    rec(&TEST_CACHE, &slot, N);
    TEST_CACHE.set_limit(0);
    assert_eq!(TEST_CACHE.bytes(), 0);
    rec(&TEST_CACHE, &slot, N);
    assert_eq!(TEST_CACHE.bytes(), 0);

    TEST_CACHE.set_limit(4 * N * 4);
    [1, 3].into_iter().for_each(|m| rec(&TEST_CACHE, &slot, m * N));
    assert_eq!(stats(), (N * 4, 4 * N * 4));
    assert!(take(&TEST_CACHE, &slot, 3 * N).is_some() && take(&TEST_CACHE, &slot, N).is_some());
    [2, 3].into_iter().for_each(|m| rec(&TEST_CACHE, &slot, m * N));
    assert_eq!(stats(), (0, 3 * N * 4));
    assert!(take(&TEST_CACHE, &slot, 3 * N).is_some());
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
    [1, 5].into_iter().for_each(|m| rec(&CLEAR_CACHE, &slot, m * N));
    assert_eq!((CLEAR_CACHE.tls_bytes(), CLEAR_CACHE.bytes()), (N * 4, 6 * N * 4));
    CLEAR_CACHE.epoch.fetch_add(1, Ordering::AcqRel);
    assert!(
        take(&CLEAR_CACHE, &slot, N).is_none()
            && take(&CLEAR_CACHE, &slot, 5 * N).is_none()
            && CLEAR_CACHE.bytes() == 0
    );

    let old_epoch = CLEAR_CACHE.epoch.load(Ordering::Acquire);
    CLEAR_CACHE.clear();
    rec(&CLEAR_CACHE, &slot, 2 * N);
    CLEAR_CACHE.put_global([vec![0.0; 7 * N]], old_epoch);
    assert!(CLEAR_CACHE.tls_bytes() == 2 * N * 4 && take(&CLEAR_CACHE, &slot, 2 * N).is_some());

    const LIMIT: usize = 8 * N * 4;
    static RACE_CACHE: Cache = Cache::new(LIMIT);
    let threads: Vec<_> = (0..4)
        .map(|tid| {
            std::thread::spawn(move || {
                let s = RACE_CACHE.register_slot();
                for step in 0..200 {
                    let len = if (tid + step) % 2 == 0 { 4 * N } else { 6 * N };
                    rec(&RACE_CACHE, &s, len);
                    assert!(RACE_CACHE.bytes() <= LIMIT);
                    let _ = take(&RACE_CACHE, &s, len);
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
            assert!(p.take(5 * N).is_none());
            assert!(p.put_with_budget(vec![0.0; 5 * N], lim, Some(&COMBO_CACHE.total_credit)).is_empty());
            COMBO_CACHE.pool_bytes.fetch_add(p.bytes - before, Ordering::AcqRel);
        },
        || COMBO_CACHE.recycle_with_slot(Some(&cslot), vec![0.0; 2 * N]),
    );
    drop(cslot);
}

#[test]
fn batched_credit_tls_zero_global_rmw_hot_path_and_mt_stress() {
    static HOT_CACHE: Cache = Cache::new(1 << 26);
    let slot = HOT_CACHE.register_slot();
    rec(&HOT_CACHE, &slot, N);
    let credit = HOT_CACHE.tls_credit.load(Ordering::Acquire);
    assert!(credit >= CREDIT_CHUNK && (HOT_CACHE.tls_bytes(), HOT_CACHE.bytes()) == (N * 4, N * 4));
    for _ in 0..64 {
        let v = take(&HOT_CACHE, &slot, N).expect("hot TLS hit");
        assert_eq!(
            (HOT_CACHE.tls_bytes(), HOT_CACHE.bytes(), HOT_CACHE.tls_credit.load(Ordering::Acquire)),
            (0, 0, credit)
        );
        HOT_CACHE.recycle_with_slot(Some(&slot), v);
        assert_eq!(
            (HOT_CACHE.tls_bytes(), HOT_CACHE.bytes(), HOT_CACHE.tls_credit.load(Ordering::Acquire)),
            (N * 4, N * 4, credit)
        );
    }
    drop(slot);
    assert_drained(&HOT_CACHE);

    const MAX_LIM: usize = 32 * N * 4;
    static STRESS_CACHE: Cache = Cache::new(MAX_LIM);
    let done = Arc::new(AtomicBool::new(false));
    let done_ctrl = done.clone();
    let ctrl = std::thread::spawn(move || {
        for step in 0..40 {
            if step % 5 == 0 {
                STRESS_CACHE.clear();
            } else {
                STRESS_CACHE.set_limit([4 * N * 4, 16 * N * 4, 0, MAX_LIM][step % 4]);
            }
            std::thread::yield_now();
        }
        STRESS_CACHE.set_limit(MAX_LIM);
        done_ctrl.store(true, Ordering::Release);
    });
    let workers: Vec<_> = (0..12usize)
        .map(|tid| {
            let d = done.clone();
            std::thread::spawn(move || {
                let s = STRESS_CACHE.register_slot();
                let mut step = 0usize;
                while !d.load(Ordering::Acquire) || step < 120 {
                    let len = N * (1 + ((tid + step) % 6));
                    let v = take(&STRESS_CACHE, &s, len).unwrap_or_else(|| vec![0.0; len]);
                    assert_eq!(v.len(), len);
                    STRESS_CACHE.recycle_with_slot(Some(&s), v);
                    assert!(STRESS_CACHE.bytes() <= MAX_LIM);
                    step += 1;
                }
            })
        })
        .collect();
    ctrl.join().unwrap();
    workers.into_iter().for_each(|w| w.join().unwrap());
    STRESS_CACHE.clear();
    assert_drained(&STRESS_CACHE);

    crate::cpu::test_support::with_poison_uninit(|| {
        recycle(vec![3.25f32; N]);
        let poisoned = alloc_uninit(N);
        assert!(
            poisoned.len() == N && poisoned.iter().all(|v| v.is_nan()),
            "poison_uninit(true) must fill recycled buffers with NaN"
        );
        recycle(poisoned);
    });
    clear_buffer_cache();
}

#[test]
fn idle_tls_credit_is_reclaimed_when_tls_global_cap_is_exhausted() {
    const LIMIT: usize = 4 * CREDIT_CHUNK;
    static RECLAIM_CACHE: Cache = Cache::new(LIMIT);
    let idle_slots: Vec<_> = (0..4)
        .map(|_| {
            let s = RECLAIM_CACHE.register_slot();
            rec(&RECLAIM_CACHE, &s, N);
            let _ = take(&RECLAIM_CACHE, &s, N).expect("own TLS hit");
            s
        })
        .collect();
    assert_eq!((RECLAIM_CACHE.tls_bytes(), RECLAIM_CACHE.tls_credit.load(Ordering::Acquire)), (0, LIMIT / 2));
    let fresh = RECLAIM_CACHE.register_slot();
    rec(&RECLAIM_CACHE, &fresh, N);
    assert_eq!(
        (
            fresh.live_bytes.load(Ordering::Acquire),
            RECLAIM_CACHE.tls_bytes(),
            RECLAIM_CACHE.pool_bytes.load(Ordering::Acquire)
        ),
        (N * 4, N * 4, 0)
    );
    assert!(take(&RECLAIM_CACHE, &fresh, N).is_some());
    drop((fresh, idle_slots));
    assert_drained(&RECLAIM_CACHE);
}

#[test]
fn cache_limit_for_a_memory_limit() {
    let mib = |memory: u64| limit_for(memory << 20) >> 20;
    assert_eq!([0, 100, 256, 512, 2048, 4096, 1 << 20].map(mib), [64, 64, 64, 128, 512, 1024, 1024]);
    assert_eq!(limit_for(u64::MAX), DEFAULT_LIMIT);
}
