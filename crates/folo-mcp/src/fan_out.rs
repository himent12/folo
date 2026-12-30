//! Independent store calls at the same time: over `--server` each one is a network round trip.

use std::sync::atomic::{AtomicUsize, Ordering};

/// `f` of every item, in the order of `items`, on up to `workers` threads (the calling one included). One worker, or one
/// item, runs everything in turn on the calling thread.
pub(crate) fn map<T: Sync, R: Send>(workers: usize, items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let workers = workers.min(items.len());
    if workers <= 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let work = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = items.get(i) else { return done };
            done.push((i, f(item)));
        }
    };
    let mut done = std::thread::scope(|s| {
        let others: Vec<_> = (1..workers).map(|_| s.spawn(work)).collect();
        let mut done = work();
        for other in others {
            done.extend(other.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)));
        }
        done
    });
    done.sort_unstable_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, r)| r).collect()
}

/// The results of `a` and `b`, at the same time when `parallel`, else `a` and then `b`.
pub(crate) fn both<A, B: Send>(
    parallel: bool,
    a: impl FnOnce() -> A,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    if !parallel {
        return (a(), b());
    }
    std::thread::scope(|s| {
        let b = s.spawn(b);
        let a = a();
        (a, b.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use super::*;

    #[test]
    fn results_keep_their_order_and_calls_overlap() {
        let items: Vec<usize> = (0..40).collect();
        for workers in [0, 1, 3, 64] {
            assert_eq!(map(workers, &items, |i| i * 2), items.iter().map(|i| i * 2).collect::<Vec<_>>());
        }
        assert!(map(8, &[] as &[u8], |b| *b).is_empty());
        // Every call waits for the others: this returns only when all of them are in flight.
        let together = Barrier::new(4);
        assert_eq!(map(4, &[1, 2, 3, 4], |i| (together.wait(), *i).1), [1, 2, 3, 4]);
        let pair = Barrier::new(2);
        assert_eq!(both(true, || (pair.wait(), 1).1, || (pair.wait(), 2).1), (1, 2));
        let order = std::sync::Mutex::new(Vec::new());
        both(false, || order.lock().unwrap().push('a'), || order.lock().unwrap().push('b'));
        assert_eq!(*order.lock().unwrap(), ['a', 'b']);
    }

    #[test]
    fn a_panicking_call_panics_the_caller() {
        for parallel in [false, true] {
            assert!(std::panic::catch_unwind(|| both(parallel, || (), || panic!("b"))).is_err());
        }
        assert!(std::panic::catch_unwind(|| map(2, &[1, 2], |_| -> () { panic!("item") })).is_err());
    }
}
