//! `Tensor::derived_f32`: values kept with a storage until its data is next written.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use folo_core::Tensor;

#[test]
fn derived_values_are_kept_per_key_and_layout_and_dropped_by_a_write() {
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
    assert_eq!(*a, [1.0, 2.0, 3.0, 4.0]);
    assert!(Arc::ptr_eq(&a, &copy(&t, 1)), "kept under its key");
    assert_eq!(made.load(Ordering::Relaxed), 1);
    // A view through another layout, under the same key and type, reads other elements: another value.
    assert_eq!(*copy(&t.transpose(0, 1).unwrap(), 1), [1.0, 3.0, 2.0, 4.0]);
    assert_eq!(made.load(Ordering::Relaxed), 2);
    // The first value is still kept right before the write, and the write drops it.
    assert!(Arc::ptr_eq(&a, &copy(&t, 1)));
    t.fill_assign(0.5).unwrap();
    let b = copy(&t, 1);
    assert_eq!(*b, [0.5; 4]);
    assert_eq!(made.load(Ordering::Relaxed), 3);
    // Another key is another value.
    assert!(!Arc::ptr_eq(&b, &copy(&t, 2)));
    assert_eq!(made.load(Ordering::Relaxed), 4);
}

#[test]
fn a_write_queued_behind_a_build_drops_the_value() {
    // A reader builds a value from the old data under the read lock while a writer bumps the version and waits
    // for the write lock: the reader gets the old data's value, and nothing keeps it past the write.
    let t = Tensor::from_vec(vec![1.0f32; 4], [4]).unwrap();
    let v0 = t.storage_version();
    let queued = AtomicBool::new(false);
    let (started, wait) = mpsc::channel();
    std::thread::scope(|s| {
        let reader = s.spawn(|| {
            t.derived_f32(7, |v| {
                started.send(()).unwrap();
                // Still under the read lock: wait (bounded) until the writer has bumped the version, so it is
                // queued on the write lock while this value is made from the old data.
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
    assert!(queued.load(Ordering::Relaxed), "the writer never queued behind the build");
    assert_eq!(*t.derived_f32(7, |v| v.to_vec()).unwrap(), [2.0; 4]);
}

#[test]
fn to_f16_cached_reuses_shadow_across_views_and_invalidates_on_write() {
    use folo_core::{DType, no_grad};

    let w = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], [2, 2]).unwrap();
    let h1 = w.to_f16_cached().unwrap();
    let h2 = w.to_f16_cached().unwrap();
    assert_eq!(h1.dtype(), DType::F16);
    assert!(h1.same_storage(&h2), "repeated calls reuse the cached F16 shadow");
    assert!(!h1.requires_grad());

    // Transposed view shares the same whole-storage F16 shadow without re-casting.
    let wt = w.t().unwrap();
    let ht = wt.to_f16_cached().unwrap();
    assert!(ht.same_storage(&h1), "transposed full-storage view reuses the same F16 shadow");
    assert_eq!(ht.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap(), vec![1.0, 3.0, 2.0, 4.0]);

    // Partial slice falls back cleanly without panicking or over-sharing.
    let slice = w.narrow(0, 1, 1).unwrap();
    let hs = slice.to_f16_cached().unwrap();
    assert_eq!(hs.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap(), vec![3.0, 4.0]);

    // In-place write invalidates the cached F16 shadow and bumps the global storage write epoch.
    let epoch_before = folo_core::backend::storage_write_epoch();
    {
        let _g = no_grad();
        w.fill_assign(5.5).unwrap();
    }
    assert!(folo_core::backend::storage_write_epoch() > epoch_before);
    let h3 = w.to_f16_cached().unwrap();
    assert!(!h3.same_storage(&h1), "write must invalidate the previous F16 shadow");
    assert_eq!(h3.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap(), vec![5.5; 4]);

    // Already-F16 tensor returns a detached view without re-casting.
    let h4 = h3.to_f16_cached().unwrap();
    assert!(h4.same_storage(&h3));
}
