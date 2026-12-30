//! Shared `#[cfg(test)]` assertions, data generators, and thread-pool helpers for CPU kernel unit tests.

#![allow(dead_code)]

use crate::rng::Rng;
use crate::{Layout, Shape, Tensor};

pub(crate) fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
pub(crate) fn to_f32(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}
pub(crate) fn tensor_bits(t: &Tensor) -> Vec<u32> {
    bits(&to_f32(t))
}

#[track_caller]
pub(crate) fn assert_same_val(got: f32, want: f32, ctx: &str) {
    if want.is_nan() {
        assert!(got.is_nan(), "{ctx}: expected NaN, got {got}");
    } else {
        assert_eq!(got.to_bits(), want.to_bits(), "{ctx}: {got} vs {want}");
    }
}

#[track_caller]
fn check_pair<T: Copy + std::fmt::Display>(got: &[f32], want: &[T], ctx: &str, ok: impl Fn(f32, T) -> bool) {
    assert_eq!(got.len(), want.len(), "{ctx}: len");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(ok(g, w), "{ctx}[{i}]: {g} vs {w}");
    }
}

#[track_caller]
pub(crate) fn assert_bits_eq(got: &[f32], want: &[f32], ctx: &str) {
    check_pair(got, want, ctx, |g, w| g.to_bits() == w.to_bits());
}
#[track_caller]
pub(crate) fn assert_same_slice(got: &[f32], want: &[f32], ctx: &str) {
    check_pair(got, want, ctx, |g, w| if w.is_nan() { g.is_nan() } else { g.to_bits() == w.to_bits() });
}
#[track_caller]
pub(crate) fn assert_close_max(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
    check_pair(got, want, ctx, |g, w| (g - w).abs() <= tol * w.abs().max(1.0));
}
#[track_caller]
pub(crate) fn assert_close_rel(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
    check_pair(got, want, ctx, |g, w| (g - w).abs() <= tol * (1.0 + w.abs()));
}
#[track_caller]
pub(crate) fn assert_close_f64_rel(got: &[f32], want: &[f64], tol: f64, ctx: &str) {
    check_pair(got, want, ctx, |g, w| (g as f64 - w).abs() <= tol * (1.0 + w.abs()));
}
#[track_caller]
pub(crate) fn assert_close_aff(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, ctx: &str) {
    check_pair(got, want, ctx, |g, w| (g - w).abs() <= abs_tol + rel_tol * w.abs());
}

#[track_caller]
pub(crate) fn assert_bits_eq_nan(got_nan: bool, want_nan: bool, got_bits: u32, want_bits: u32, ctx: &str) {
    assert!(
        if want_nan { got_nan } else { got_bits == want_bits },
        "{ctx}: got {got_bits:#x}, want {want_bits:#x}"
    );
}
#[track_caller]
pub(crate) fn assert_tensor_bits_eq(got: &Tensor, want: &Tensor, ctx: &str) {
    assert_eq!(got.dims(), want.dims(), "{ctx}: dims");
    assert_bits_eq(&to_f32(got), &to_f32(want), ctx);
}
#[track_caller]
pub(crate) fn assert_tensor_same(got: &Tensor, want: &Tensor, ctx: &str) {
    assert_eq!(got.dims(), want.dims(), "{ctx}: dims");
    assert_same_slice(&to_f32(got), &to_f32(want), ctx);
}
#[track_caller]
pub(crate) fn assert_max_err(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len");
    assert!(got.iter().all(|v| v.is_finite()) && want.iter().all(|v| v.is_finite()), "{ctx}: non-finite");
    let max_err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(max_err < tol, "{ctx}: max_err={max_err} >= {tol}");
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn with_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(f)
}
#[cfg(target_arch = "wasm32")]
pub(crate) fn with_threads<R: Send>(_threads: usize, f: impl FnOnce() -> R + Send) -> R {
    f()
}
pub(crate) fn with_threads_no_grad<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    with_threads(threads, || {
        let _ng = crate::no_grad();
        f()
    })
}

/// Run `f` with `cpu::poison_uninit(true)` serialized across parallel unit tests and restored on drop.
pub(crate) fn with_poison_uninit<R>(f: impl FnOnce() -> R) -> R {
    static POISON_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    struct Guard<'a>(std::sync::MutexGuard<'a, ()>);
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            crate::cpu::poison_uninit(false);
        }
    }
    let _g = Guard(POISON_LOCK.lock().unwrap_or_else(|e| e.into_inner()));
    crate::cpu::poison_uninit(true);
    f()
}

/// Run `read` on a one-worker first-in-first-out pool with `write` queued behind it. If `read` calls Rayon while it
/// holds a storage lock that `write` needs, the worker picks up `write` and never returns.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn with_queued_writer<R: Send + 'static>(
    read: impl FnOnce() -> R + Send + 'static,
    write: impl FnOnce() + Send + 'static,
) -> R {
    #[allow(deprecated)]
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    pool.spawn(move || tx.send(rayon::join(read, || crate::with_no_grad(write)).0).unwrap());
    rx.recv_timeout(std::time::Duration::from_secs(10))
        .expect("deadlock between a reader and a queued writer")
}

/// Overwrite `x` with each of `versions` in turn, over and over, while `read` runs.
pub(crate) fn while_writing<R>(x: &Tensor, versions: [&Tensor; 2], read: impl FnOnce() -> R) -> R {
    use std::sync::atomic::{AtomicBool, Ordering};
    /// Stops the writer even if `read` panics. The scope would wait for it forever otherwise.
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        let _stop = Stop(&done);
        s.spawn(|| {
            for version in versions.into_iter().cycle() {
                if done.load(Ordering::Relaxed) {
                    break;
                }
                x.update_f32(|x| version.with_f32_slice(|v| x.copy_from_slice(v)).unwrap()).unwrap();
                std::thread::yield_now();
            }
        });
        read()
    })
}

pub(crate) fn hash_data(len: usize, seed: u32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) % 1000) as f32 / 500.0 - 1.0)
        .collect()
}
pub(crate) fn rand_f32(rng: &mut Rng, len: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..len).map(|_| rng.uniform(lo, hi)).collect()
}
pub(crate) fn wave(n: usize, freq: f32, scale: f32, cos: bool) -> Vec<f32> {
    (0..n).map(|i| if cos { (i as f32 * freq).cos() } else { (i as f32 * freq).sin() } * scale).collect()
}
pub(crate) fn sparse_tensor(dims: impl Into<Shape>, entries: &[(usize, f32)]) -> Tensor {
    let shape = dims.into();
    let mut data = vec![0.0f32; shape.numel()];
    entries.iter().for_each(|&(idx, val)| data[idx] = val);
    Tensor::from_vec(data, shape).unwrap()
}
pub(crate) fn lay(dims: &[usize], strides: &[usize], off: usize) -> Layout {
    Layout::new(Shape::new(dims), strides.into(), off)
}
pub(crate) fn contig(dims: &[usize]) -> Layout {
    Layout::contiguous(Shape::new(dims))
}
#[track_caller]
pub(crate) fn assert_panics_with(expected: &str, f: impl FnOnce()) {
    let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).expect_err("expected panic");
    if !expected.is_empty() {
        let msg = err
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| err.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(msg.contains(expected), "panic `{msg}` did not contain `{expected}`");
    }
}
