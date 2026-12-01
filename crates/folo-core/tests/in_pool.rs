//! `cpu::in_pool`: grad mode and autocast travel with the closure, restore on panic, and stay isolated.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use folo_core::cpu::in_pool;
use folo_core::{autocast, autocast_dtype, is_grad_enabled, no_grad};
use rayon::prelude::*;

#[test]
fn carries_state_restores_on_panic_and_isolates_global_pool() {
    assert!(in_pool(is_grad_enabled) && in_pool(autocast_dtype).is_none());
    {
        let _g = no_grad();
        assert!(!in_pool(is_grad_enabled) && !in_pool(|| in_pool(is_grad_enabled)));
    }
    {
        let _c = autocast();
        assert_eq!(in_pool(autocast_dtype), autocast_dtype());
    }
    assert!(in_pool(is_grad_enabled) && in_pool(autocast_dtype).is_none());

    for _ in 0..8 {
        assert!(
            std::panic::catch_unwind(|| {
                let _g = no_grad();
                in_pool::<()>(|| panic!("in the pool"))
            })
            .is_err()
        );
        assert!(is_grad_enabled() && in_pool(is_grad_enabled));
    }

    if rayon::current_num_threads() < 2 {
        return;
    }
    let (stop, seen) = (AtomicBool::new(false), AtomicUsize::new(0));
    std::thread::scope(|s| {
        s.spawn(|| {
            let _g = no_grad();
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_millis(300) {
                in_pool(|| {
                    (0..64).into_par_iter().for_each(|_| {
                        let t = Instant::now();
                        while t.elapsed() < Duration::from_micros(20) {}
                    })
                });
            }
            stop.store(true, Ordering::Relaxed);
        });
        while !stop.load(Ordering::Relaxed) {
            (0..256).into_par_iter().for_each(|_| {
                let cur = std::thread::current();
                let name = cur.name().unwrap_or_default();
                assert!(!name.starts_with("folo-cpu") && is_grad_enabled(), "leaked onto {name}");
                seen.fetch_add(1, Ordering::Relaxed);
            });
        }
    });
    assert!(seen.load(Ordering::Relaxed) > 0);
}
