use super::*;

const N: usize = MIN_POOLED;

fn put(p: &mut Pool, n: usize, limit: usize) -> usize {
    p.put(vec![0.0; n], limit).len()
}

fn workload(p: &mut Pool, n: usize, k: usize, calls: usize, limit: usize) -> Vec<usize> {
    (0..calls)
        .map(|_| {
            let bufs: Vec<Option<Vec<f32>>> = (0..k).map(|_| p.take(n)).collect();
            let misses = bufs.iter().filter(|b| b.is_none()).count();
            bufs.into_iter().for_each(|b| {
                p.put(b.unwrap_or_else(|| vec![0.0; n]), limit);
            });
            misses
        })
        .collect()
}

fn cached(p: &Pool) -> Vec<usize> {
    let mut v: Vec<usize> = p.free.iter().filter(|(_, c)| !c.bufs.is_empty()).map(|(&n, _)| n).collect();
    v.sort();
    v
}

#[test]
fn pool_eviction_working_set_oversized_and_forget_invariants() {
    // 1. Full cache admits each new working set once old lengths go stale.
    let (limit, mut p) = (8 * N * 4, Pool::new());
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
        let (limit, mut p, mut hits, mut gone) = (4 * (N + m) * 4, Pool::new(), 0, 0);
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
    let (limit, mut p, mut hits) = (4 * N * 4, Pool::new(), 0);
    for _ in 0..100 {
        hits += p.take(N).is_some() as usize;
        put(&mut p, N, limit);
        assert!(p.take(9 * N).is_none() && put(&mut p, 9 * N, limit) == 1);
    }
    assert_eq!((hits, p.traffic), (99, 100 * N as u64 * 4));

    // 4. Full cache skips rescan until `next_stale`; smaller limit resets stale deadline immediately.
    let (limit, mut p) = (2 * N * 4, Pool::new());
    put(&mut p, N, limit);
    put(&mut p, N, limit);
    assert_eq!(
        (put(&mut p, N + 1, limit), p.scans, p.next_stale),
        (1, 1, 2 * limit as u64 + 2 * N as u64 * 4)
    );
    assert_eq!((put(&mut p, N + 1, limit), p.scans), (1, 1));
    while p.traffic + (N as u64 + 1) * 4 < p.next_stale {
        assert_eq!(put(&mut p, N + 1, limit), 1);
    }
    assert_eq!((p.scans, put(&mut p, N + 1, limit), p.scans, p.bytes), (1, 2, 2, (N + 1) * 4));

    let (mut p, big, small) = (Pool::new(), 8 * N * 4, 2 * N * 4);
    (0..8).for_each(|_| {
        put(&mut p, N, big);
    });
    assert_eq!(put(&mut p, N + 1, big), 1);
    p.set_limit(small);
    put(&mut p, N, small);
    put(&mut p, N, small);
    let last = p.traffic;
    while put(&mut p, 2 * N, small) != 2 {
        assert!(p.traffic < last + 3 * small as u64);
    }
    assert_eq!(cached(&p), [2 * N]);

    // 5. Unbounded limit never overflows; one-shot lengths are forgotten.
    let mut p = Pool::new();
    (0..64).for_each(|i| assert_eq!(put(&mut p, N + i, usize::MAX), 0));
    assert!(p.take(N).is_some());
    p.forget(usize::MAX);
    let mut out = Vec::new();
    p.evict_stale(usize::MAX, &mut out);
    assert!(out.is_empty());
    assert_eq!((p.bytes, p.next_forget, p.next_stale), ((63 * N + 64 * 63 / 2) * 4, u64::MAX, u64::MAX));

    let (limit, mut p) = (4 * N * 4, Pool::new());
    (0..2000).for_each(|i| {
        put(&mut p, N + i, limit);
    });
    assert!(p.free.len() <= FORGET_LIMITS as usize * 4 + 8, "{} records", p.free.len());
}

#[test]
fn tls_magazine_hits_spills_clears_and_reclaims_on_thread_exit() {
    static TEST_CACHE: Cache = Cache::new(1 << 24);
    let slot = TEST_CACHE.register_slot();

    // 1. Recycle & take on same slot hits TLS directly.
    let mut v = vec![1.25f32; N];
    let ptr = v.as_ptr();
    TEST_CACHE.recycle_with_slot(Some(&slot), v);
    assert_eq!((TEST_CACHE.tls_bytes.load(Ordering::Acquire), TEST_CACHE.bytes()), (N * 4, N * 4));
    v = TEST_CACHE.take_with_slot(Some(&slot), N).expect("TLS hit");
    assert_eq!((v.as_ptr(), TEST_CACHE.bytes()), (ptr, 0));

    // 2. Spilling past `TLS_MAX_BUFS` moves oldest entries to shared pool.
    (0..TLS_MAX_BUFS + 3).for_each(|i| TEST_CACHE.recycle_with_slot(Some(&slot), vec![0.0; N + i]));
    let expected_tls: usize = (3..TLS_MAX_BUFS + 3).map(|i| (N + i) * 4).sum();
    let expected_pool: usize = (0..3).map(|i| (N + i) * 4).sum();
    assert_eq!(
        (TEST_CACHE.tls_bytes.load(Ordering::Acquire), TEST_CACHE.bytes() - expected_tls),
        (expected_tls, expected_pool)
    );
    assert!(
        TEST_CACHE.take_with_slot(None, N).is_some()
            && TEST_CACHE.take_with_slot(Some(&slot), N + TLS_MAX_BUFS + 2).is_some()
    );

    // 3. `clear()` drains live worker slots; thread exit reclaims on `Slot::drop`.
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

    // 4. `set_limit(0)` shrinks & refuses; small custom limit drains TLS when pool needs full limit.
    TEST_CACHE.recycle_with_slot(Some(&slot), vec![0.0; N]);
    TEST_CACHE.set_limit(0);
    assert_eq!(TEST_CACHE.bytes(), 0);
    TEST_CACHE.recycle_with_slot(Some(&slot), vec![0.0; N]);
    assert_eq!(TEST_CACHE.bytes(), 0);

    TEST_CACHE.set_limit(4 * N * 4);
    TEST_CACHE.recycle_with_slot(Some(&slot), vec![0.0; N]);
    TEST_CACHE.recycle_with_slot(Some(&slot), vec![0.0; 3 * N]);
    assert_eq!((TEST_CACHE.tls_bytes.load(Ordering::Acquire), TEST_CACHE.bytes()), (N * 4, 4 * N * 4));
    assert!(
        TEST_CACHE.take_with_slot(Some(&slot), 3 * N).is_some()
            && TEST_CACHE.take_with_slot(Some(&slot), N).is_some()
    );

    TEST_CACHE.recycle_with_slot(Some(&slot), vec![0.0; 2 * N]);
    TEST_CACHE.recycle_with_slot(Some(&slot), vec![0.0; 3 * N]);
    assert_eq!((TEST_CACHE.tls_bytes.load(Ordering::Acquire), TEST_CACHE.bytes()), (0, 3 * N * 4));
    assert!(TEST_CACHE.take_with_slot(Some(&slot), 3 * N).is_some());
    TEST_CACHE.clear();
}

#[test]
fn cache_budget_limit_reduction_and_clear_are_atomic_across_levels() {
    // 1. Epoch bump invalidates both TLS and Pool; stale pre-clear spill cannot evict post-clear TLS.
    static CLEAR_CACHE: Cache = Cache::new(8 * N * 4);
    let slot = CLEAR_CACHE.register_slot();
    CLEAR_CACHE.recycle_with_slot(Some(&slot), vec![0.0; N]);
    CLEAR_CACHE.recycle_with_slot(Some(&slot), vec![0.0; 5 * N]);
    assert_eq!((CLEAR_CACHE.tls_bytes.load(Ordering::Acquire), CLEAR_CACHE.bytes()), (N * 4, 6 * N * 4));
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
    assert_eq!(CLEAR_CACHE.tls_bytes.load(Ordering::Acquire), 2 * N * 4);
    assert!(CLEAR_CACHE.take_with_slot(Some(&slot), 2 * N).is_some());

    // 2. Concurrent TLS + Pool returns never exceed `limit`.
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

    // 3. `set_limit` reduction serializes on every slot lock and drains an in-flight old-limit TLS admission.
    static LIMIT_CACHE: Cache = Cache::new(8 * N * 4);
    let wslot = LIMIT_CACHE.register_slot();
    let wslot_bg = wslot.clone();
    let ((tx_locked, rx_locked), (tx_go, rx_go)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
    let t_in_flight = std::thread::spawn(move || {
        let mut s = wslot_bg.lock().unwrap();
        let (ep, lim) =
            (LIMIT_CACHE.epoch.load(Ordering::Acquire), LIMIT_CACHE.limit.load(Ordering::Acquire));
        tx_locked.send(()).unwrap();
        rx_go.recv().unwrap();
        let (mut spill, mut stale) = (Vec::new(), Vec::new());
        s.sync_epoch(ep, &mut stale);
        assert!(s.put(vec![0.0; 3 * N], lim, &mut spill).is_none());
    });
    rx_locked.recv().unwrap();
    let t_shrink = std::thread::spawn(|| LIMIT_CACHE.set_limit(2 * N * 4));
    while LIMIT_CACHE.limit.load(Ordering::Acquire) != 2 * N * 4 {
        std::thread::yield_now();
    }
    tx_go.send(()).unwrap();
    t_in_flight.join().unwrap();
    t_shrink.join().unwrap();
    assert!(LIMIT_CACHE.bytes() <= 2 * N * 4);
    LIMIT_CACHE.clear();
    drop(wslot);

    // 4. `set_limit` enforces combined `total_bytes <= bytes` under `pool.lock()`.
    static COMBO_CACHE: Cache = Cache::new(8 * N * 4);
    let cslot = COMBO_CACHE.register_slot();
    let ((tx_held, rx_held), (tx_go, rx_go)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
    let t_pool = std::thread::spawn(move || {
        let mut g = COMBO_CACHE.pool.lock().unwrap();
        let (lim, ep) =
            (COMBO_CACHE.limit.load(Ordering::Acquire), COMBO_CACHE.epoch.load(Ordering::Acquire));
        g.sync_epoch(ep, &COMBO_CACHE.total_bytes);
        tx_held.send(()).unwrap();
        rx_go.recv().unwrap();
        let p = g.pool.get_or_insert_with(Pool::new);
        assert!(p.put_with_budget(vec![0.0; 5 * N], lim, Some(&COMBO_CACHE.total_bytes)).is_empty());
    });
    rx_held.recv().unwrap();
    let t_shrink2 = std::thread::spawn(|| COMBO_CACHE.set_limit(5 * N * 4));
    while COMBO_CACHE.limit.load(Ordering::Acquire) != 5 * N * 4 {
        std::thread::yield_now();
    }
    COMBO_CACHE.recycle_with_slot(Some(&cslot), vec![0.0; 2 * N]);
    tx_go.send(()).unwrap();
    t_pool.join().unwrap();
    t_shrink2.join().unwrap();
    assert!(COMBO_CACHE.bytes() <= 5 * N * 4);
    COMBO_CACHE.clear();
    drop(cslot);
}
