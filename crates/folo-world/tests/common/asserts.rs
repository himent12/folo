//! Shared `#[track_caller]` NaN/Inf-safe assertion and comparison helpers for `folo-world` tests.
#![allow(dead_code)]

use std::fmt::Debug;

use folo_core::{DType, Device, Grads, Tensor};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{BatchedRolloutEngine, RolloutEngine, WorldModel};
use serde::Serialize;
use serde::de::DeserializeOwned;

/// Copies a tensor to CPU `F32` and returns its flat `Vec<f32>`.
pub fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
}

/// Returns the IEEE-754 bit patterns of a tensor converted to CPU `F32`.
pub fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

/// Returns `(name, bit_patterns)` for every named tensor in `m`.
pub fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors().into_iter().map(|nt| (nt.name, bits(&nt.tensor))).collect()
}

/// NaN-propagating maximum for error-bound folds (unlike IEEE `f32::max`, never swallows `NaN`).
pub fn max_or_nan(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// Maximum absolute elementwise difference between two same-shape tensors; propagates non-finite values as `NaN`.
#[track_caller]
pub fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.dims(), b.dims(), "max_abs_diff: shape mismatch");
    f32s(a)
        .into_iter()
        .zip(f32s(b))
        .map(|(x, y)| if x.is_finite() && y.is_finite() { (x - y).abs() } else { f32::NAN })
        .fold(0.0f32, max_or_nan)
}

/// Compare a scalar against an exclusive absolute error limit.
#[track_caller]
pub fn assert_abs_lt(got: f32, want: f32, limit: f32, label: &str) {
    assert!((got - want).abs() < limit, "{label}: {got} vs {want} (limit={limit})");
}

/// Asserts two `f32` scalars are finite and within `atol + rtol * want.abs()`.
#[track_caller]
pub fn assert_close_f32(got: f32, want: f32, atol: f32, rtol: f32, label: &str) {
    assert!(
        got.is_finite() && want.is_finite() && (got - want).abs() <= atol + rtol * want.abs(),
        "{label}: {got} vs {want} (atol={atol}, rtol={rtol})"
    );
}

/// Asserts two `f32` slices have identical length and all finite elements within tolerance.
#[track_caller]
pub fn assert_slice_close(got: &[f32], want: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch ({} vs {})", got.len(), want.len());
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= atol + rtol * b.abs(),
            "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
        );
    }
}

/// Asserts two tensors have identical shapes and finite elements within tolerance.
#[track_caller]
pub fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    assert_slice_close(&f32s(got), &f32s(want), atol, rtol, label);
}

/// Asserts `max_abs_diff(got, want)` is finite and `<= tol`.
#[track_caller]
pub fn assert_max_diff_le(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
    let err = max_abs_diff(got, want);
    assert!(err.is_finite() && err <= tol, "{label}: max_err={err} > {tol}");
}

/// Asserts two `Option<f32>` values match in presence and (when `Some`) are finite and within `tol`.
#[track_caller]
pub fn assert_opt_close(label: &str, a: Option<f32>, b: Option<f32>, tol: f32) {
    match (a, b) {
        (Some(va), Some(vb)) => {
            assert!(
                va.is_finite() && vb.is_finite() && (va - vb).abs() <= tol,
                "{label}: {va} vs {vb} (tol={tol})"
            );
        }
        (None, None) => {}
        _ => panic!("{label}: {a:?} vs {b:?}"),
    }
}

/// Asserts every element of `t` is finite.
#[track_caller]
pub fn assert_all_finite(t: &Tensor, label: &str) {
    assert!(f32s(t).iter().all(|v| v.is_finite()), "{label}: non-finite element");
}

/// Asserts every element of `t` is finite and lies in `[lo, hi]`.
#[track_caller]
pub fn assert_in_range(t: &Tensor, lo: f32, hi: f32, label: &str) {
    assert!(f32s(t).iter().all(|&v| v.is_finite() && (lo..=hi).contains(&v)), "{label}: out of [{lo}, {hi}]");
}

/// Asserts a tensor is contiguous, zero-offset, and backed by an exact-sized storage buffer.
#[track_caller]
pub fn assert_tight_dense(t: &Tensor, label: &str) {
    assert!(t.is_contiguous(), "{label}: expected contiguous");
    assert_eq!(t.layout().offset(), 0, "{label}: expected zero offset");
    assert_eq!(t.with_view(|v| v.storage.len()), t.numel(), "{label}: expected tight storage");
}

/// Asserts JSON serialization and deserialization round-trips `val` with equality.
#[track_caller]
pub fn assert_serde_roundtrip<T: Serialize + DeserializeOwned + PartialEq + Debug>(val: &T) {
    let json = serde_json::to_string(val).unwrap();
    assert_eq!(serde_json::from_str::<T>(&json).unwrap(), *val);
}

/// Asserts every parameter of `model` has a finite gradient (and optionally non-zero magnitude).
#[track_caller]
pub fn assert_all_grads_finite(model: &impl Module, grads: &Grads, require_nonzero: bool, label: &str) {
    for (name, p) in model.named_parameters() {
        let g = grads.get(&p).unwrap_or_else(|| panic!("{label}: missing grad for `{name}`"));
        let vals = f32s(g);
        assert!(vals.iter().all(|v| v.is_finite()), "{label}: non-finite grad for `{name}`");
        if require_nonzero {
            assert!(vals.iter().any(|v| v.abs() > 0.0), "{label}: zero grad for `{name}`");
        }
    }
}

/// Asserts parameter gradients of two matching modules agree within `tol`.
#[track_caller]
pub fn assert_param_grads_close(
    cpu_m: &impl Module,
    gpu_m: &impl Module,
    gc: &Grads,
    gg: &Grads,
    tol: f32,
    require_all: bool,
    label: &str,
) {
    let (cp, gp) = (cpu_m.named_parameters(), gpu_m.named_parameters());
    assert_eq!(cp.len(), gp.len(), "{label}: parameter count mismatch");
    let mut checked = 0usize;
    for ((name, pc), (gname, pg)) in cp.into_iter().zip(gp) {
        assert_eq!(name, gname, "{label}: parameter name mismatch");
        match (gc.get(&pc), gg.get(&pg)) {
            (Some(g_ref), Some(g_got)) => {
                assert_close(g_got, g_ref, tol, tol, &format!("{label} {name}"));
                checked += 1;
            }
            (None, None) if !require_all => {}
            (r, g) => panic!(
                "{label} {name}: grad presence mismatch (ref={}, got={}, require_all={require_all})",
                r.is_some(),
                g.is_some()
            ),
        }
    }
    assert!(checked > 0, "{label}: no parameter gradients checked");
}

/// Central finite-difference check over the first `max_checks` (or all if 0) elements of `base`.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn assert_finite_diff_1d(
    base: &[f32],
    analytic: &[f32],
    eps: f32,
    atol: f32,
    rtol: f32,
    max_checks: usize,
    label: &str,
    mut eval_fn: impl FnMut(Vec<f32>) -> f32,
) {
    assert_eq!(base.len(), analytic.len(), "{label}: length mismatch");
    let count = if max_checks == 0 { base.len() } else { base.len().min(max_checks) };
    for idx in 0..count {
        let (mut p, mut m) = (base.to_vec(), base.to_vec());
        p[idx] += eps;
        m[idx] -= eps;
        let fd = (eval_fn(p) - eval_fn(m)) / (2.0 * eps);
        let a = analytic[idx];
        assert!(
            a.is_finite() && fd.is_finite() && (a - fd).abs() <= atol + rtol * fd.abs().max(a.abs()),
            "{label}[{idx}]: analytic={a} vs fd={fd}"
        );
    }
}

/// Computes the analytical step-0 zero-init residual velocity `(1 - tau) * last_ctx - x_t` divided by `max(1 - t, 0.05)`.
pub fn zero_init_expected_velocity(x_t: &Tensor, ctx: &Tensor, t: &Tensor, tau: &Tensor) -> Tensor {
    let (b, c, _, _) = x_t.dims4().unwrap();
    let ctx_c = ctx.dims()[1];
    ctx.narrow(1, ctx_c - c, c)
        .unwrap()
        .mul(&tau.reshape([b, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap())
        .unwrap()
        .sub(x_t)
        .unwrap()
        .div(&t.reshape([b, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap().maximum_scalar(0.05).unwrap())
        .unwrap()
}

/// Asserts that forking a `RolloutEngine`, stepping `actions`, restoring, and re-stepping produces bit-identical frames (and memory if `check_mem`).
#[track_caller]
pub fn assert_fork_restore_exact<W: WorldModel>(
    eng: &mut RolloutEngine<W>,
    actions: &[Action],
    check_mem: bool,
) {
    let snap = eng.fork_state();
    let a: Vec<_> = actions
        .iter()
        .map(|act| {
            let s = eng.step(act).unwrap();
            (bits(&s.frame), bits(&s.raw_latent))
        })
        .collect();
    let ma = check_mem.then(|| bits(eng.state().memory.as_ref().unwrap()));
    eng.restore_state(snap).unwrap();
    let b: Vec<_> = actions
        .iter()
        .map(|act| {
            let s = eng.step(act).unwrap();
            (bits(&s.frame), bits(&s.raw_latent))
        })
        .collect();
    let mb = check_mem.then(|| bits(eng.state().memory.as_ref().unwrap()));
    assert_eq!((a, ma), (b, mb));
}

/// Steps a `BatchedRolloutEngine` alongside `B` independent `RolloutEngine`s and checks frame, raw_latent, and optional reward/done parity.
#[track_caller]
pub fn assert_batched_vs_singles<W: WorldModel>(
    batched: &mut BatchedRolloutEngine<W>,
    singles: &mut [RolloutEngine<W>],
    schedule: &[&[Action]],
    check_heads: bool,
    tol: f32,
    label: &str,
) {
    for (t, acts) in schedule.iter().enumerate() {
        let bs = batched.step_batch(acts).unwrap();
        for (bi, (eng, act)) in singles.iter_mut().zip(acts.iter()).enumerate() {
            let ss = eng.step(act).unwrap();
            let tag = format!("{label} t={t} b={bi}");
            assert_close(&bs.frames.as_ref().unwrap().narrow(0, bi, 1).unwrap(), &ss.frame, tol, tol, &tag);
            assert_close(&bs.raw_latents.narrow(0, bi, 1).unwrap(), &ss.raw_latent, tol, tol, &tag);
            if check_heads {
                assert_close(
                    &bs.reward_tensor.as_ref().unwrap().narrow(0, bi, 1).unwrap(),
                    ss.reward_tensor.as_ref().unwrap(),
                    tol,
                    tol,
                    &format!("{tag} rew"),
                );
                assert_close(
                    &bs.done_logits.as_ref().unwrap().narrow(0, bi, 1).unwrap(),
                    ss.done_logits.as_ref().unwrap(),
                    tol,
                    tol,
                    &format!("{tag} done"),
                );
            }
        }
    }
}
