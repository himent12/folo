//! `Tensor::derived_f32`: values kept per key and layout until next write.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use folo_core::Tensor;

#[test]
fn derived_values_are_kept_per_key_and_layout_and_dropped_by_writes() {
    let t = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2]).unwrap();
    let made = AtomicUsize::new(0);
    let copy = |x: &Tensor, key: u64| {
        x.derived_f32(key, |v| {
            made.fetch_add(1, Ordering::Relaxed);
            v.to_vec()
        })
        .unwrap()
    };
    let a = copy(&t, 1);
    assert_eq!((a.as_slice(), made.load(Ordering::Relaxed)), ([1.0, 2.0, 3.0, 4.0].as_slice(), 1));
    assert!(Arc::ptr_eq(&a, &copy(&t, 1)));
    assert_eq!(
        (copy(&t.transpose(0, 1).unwrap(), 1).as_slice(), made.load(Ordering::Relaxed)),
        ([1.0, 3.0, 2.0, 4.0].as_slice(), 2)
    );
    assert!(Arc::ptr_eq(&a, &copy(&t, 1)));
    t.fill_assign(0.5).unwrap();
    let b = copy(&t, 1);
    assert_eq!((b.as_slice(), made.load(Ordering::Relaxed)), ([0.5; 4].as_slice(), 3));
    assert!(!Arc::ptr_eq(&b, &copy(&t, 2)) && made.load(Ordering::Relaxed) == 4);

    // Concurrent write queued behind a build drops the stale value.
    let (t, queued, (started, wait)) =
        (Tensor::from_vec(vec![1.0f32; 4], [4]).unwrap(), AtomicBool::new(false), mpsc::channel());
    let v0 = t.storage_version();
    std::thread::scope(|s| {
        let reader = s.spawn(|| {
            t.derived_f32(7, |v| {
                started.send(()).unwrap();
                let end = Instant::now() + Duration::from_secs(10);
                while t.storage_version() == v0 && Instant::now() < end {
                    std::thread::sleep(Duration::from_millis(1));
                }
                queued.store(t.storage_version() != v0, Ordering::Relaxed);
                v.to_vec()
            })
            .unwrap()
        });
        wait.recv().unwrap();
        let writer = s.spawn(|| t.fill_assign(2.0).unwrap());
        assert_eq!(*reader.join().unwrap(), [1.0; 4]);
        writer.join().unwrap();
    });
    assert!(queued.load(Ordering::Relaxed) && *t.derived_f32(7, |v| v.to_vec()).unwrap() == [2.0; 4]);
}
