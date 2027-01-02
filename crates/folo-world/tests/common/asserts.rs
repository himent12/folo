//! Shared `#[track_caller]` NaN/Inf-safe assertion and comparison helpers for `folo-world` tests.
#![allow(dead_code)]

use std::fmt::Debug;

use folo_core::{DType, Device, Grads, Tensor};
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{BatchedRolloutEngine, RolloutEngine, WorldModel};
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::builders::row;

pub fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
}

pub fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

pub fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors().into_iter().map(|nt| (nt.name, bits(&nt.tensor))).collect()
}

pub fn max_or_nan(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

#[track_caller]
pub fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.dims(), b.dims(), "max_abs_diff: shape mismatch");
    f32s(a)
        .into_iter()
        .zip(f32s(b))
        .map(|(x, y)| if x.is_finite() && y.is_finite() { (x - y).abs() } else { f32::NAN })
        .fold(0.0f32, max_or_nan)
}

#[track_caller]
pub fn assert_abs_lt(got: f32, want: f32, limit: f32, label: &str) {
    assert!((got - want).abs() < limit, "{label}: {got} vs {want} (limit={limit})");
}

#[track_caller]
pub fn assert_close_f32(got: f32, want: f32, atol: f32, rtol: f32, label: &str) {
    assert!(
        got.is_finite() && want.is_finite() && (got - want).abs() <= atol + rtol * want.abs(),
        "{label}: {got} vs {want} (atol={atol}, rtol={rtol})"
    );
}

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

#[track_caller]
pub fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    assert_slice_close(&f32s(got), &f32s(want), atol, rtol, label);
}

#[track_caller]
pub fn assert_max_diff_le(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
    let err = max_abs_diff(got, want);
    assert!(err.is_finite() && err <= tol, "{label}: max_err={err} > {tol}");
}

#[track_caller]
pub fn assert_all_finite(t: &Tensor, label: &str) {
    assert!(f32s(t).iter().all(|v| v.is_finite()), "{label}: non-finite element");
}

#[track_caller]
pub fn assert_in_range(t: &Tensor, lo: f32, hi: f32, label: &str) {
    assert!(f32s(t).iter().all(|&v| v.is_finite() && (lo..=hi).contains(&v)), "{label}: out of [{lo}, {hi}]");
}

#[track_caller]
pub fn assert_tight_dense(t: &Tensor, label: &str) {
    assert!(t.is_contiguous() && t.layout().offset() == 0, "{label}: expected contiguous zero-offset");
    assert_eq!(t.with_view(|v| v.storage.len()), t.numel(), "{label}: expected tight storage");
}

#[track_caller]
pub fn assert_serde_roundtrip<T: Serialize + DeserializeOwned + PartialEq + Debug>(val: &T) {
    assert_eq!(serde_json::from_str::<T>(&serde_json::to_string(val).unwrap()).unwrap(), *val);
}

#[track_caller]
pub fn assert_all_grads_finite(model: &impl Module, grads: &Grads, min_abs: Option<f32>, label: &str) {
    for (name, p) in model.named_parameters() {
        let g = grads.get(&p).unwrap_or_else(|| panic!("{label}: missing grad for `{name}`"));
        let vals = f32s(g);
        assert!(vals.iter().all(|v| v.is_finite()), "{label}: non-finite grad for `{name}`");
        if let Some(floor) = min_abs {
            assert!(
                vals.iter().any(|v| v.abs() > floor),
                "{label}: zero/tiny grad for `{name}` (floor={floor})"
            );
        }
    }
}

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

#[track_caller]
#[allow(clippy::too_many_arguments)]
fn assert_finite_diff_1d_inner(
    base: &[f32],
    analytic: &[f32],
    eps: f32,
    atol: f32,
    rtol: f32,
    max_checks: usize,
    symmetric_scale: bool,
    label: &str,
    mut eval_fn: impl FnMut(Vec<f32>) -> f32,
) {
    assert_eq!(base.len(), analytic.len(), "{label}: length mismatch");
    let count = if max_checks == 0 { base.len() } else { base.len().min(max_checks) };
    for idx in 0..count {
        let (mut p, mut m) = (base.to_vec(), base.to_vec());
        (p[idx], m[idx]) = (p[idx] + eps, m[idx] - eps);
        let (fd, a) = ((eval_fn(p) - eval_fn(m)) / (2.0 * eps), analytic[idx]);
        let scale = if symmetric_scale { fd.abs().max(a.abs()) } else { fd.abs() };
        assert!(
            a.is_finite() && fd.is_finite() && (a - fd).abs() <= atol + rtol * scale,
            "{label}[{idx}]: analytic={a} vs fd={fd}"
        );
    }
}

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
    eval_fn: impl FnMut(Vec<f32>) -> f32,
) {
    assert_finite_diff_1d_inner(base, analytic, eps, atol, rtol, max_checks, true, label, eval_fn);
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn assert_finite_diff_1d_vs_fd(
    base: &[f32],
    analytic: &[f32],
    eps: f32,
    atol: f32,
    rtol: f32,
    max_checks: usize,
    label: &str,
    eval_fn: impl FnMut(Vec<f32>) -> f32,
) {
    assert_finite_diff_1d_inner(base, analytic, eps, atol, rtol, max_checks, false, label, eval_fn);
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn assert_finite_diff_param(
    param: &Tensor,
    analytic: &[f32],
    indices: &[usize],
    eps: f32,
    tol: f32,
    label: &str,
    mut eval_fn: impl FnMut() -> f32,
) {
    let orig = f32s(param);
    assert_eq!(orig.len(), analytic.len(), "{label}: length mismatch");
    for &idx in indices {
        let mut at = |delta: f32| {
            let mut v = orig.clone();
            v[idx] += delta;
            let _ng = folo_core::no_grad();
            param.copy_from(&Tensor::from_vec(v, param.dims()).unwrap()).unwrap();
            let out = eval_fn();
            param.copy_from(&Tensor::from_vec(orig.clone(), param.dims()).unwrap()).unwrap();
            out
        };
        let (fd, a) = ((at(eps) - at(-eps)) / (2.0 * eps), analytic[idx]);
        assert!(
            a.is_finite() && fd.is_finite() && (a - fd).abs() <= tol * (1.0 + fd.abs()),
            "{label}[{idx}]: {a} vs {fd}"
        );
    }
}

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

/// Assert that forking `eng`, stepping through `actions`, restoring the fork, and re-stepping
/// yields bit-identical frames, raw latents, and recurrent memory.
///
/// Captures immutable F32 bit snapshots immediately after each step so buffer reuse across passes
/// cannot mask overwrites, and requires `eng.state().memory` to be `Some` iff `expect_memory`.
#[track_caller]
pub fn assert_fork_restore_exact<W: WorldModel>(
    eng: &mut RolloutEngine<W>,
    actions: &[Action],
    expect_memory: bool,
) -> Vec<folo_world::RolloutStep> {
    let snap = eng.fork_state();
    let capture = |eng: &mut RolloutEngine<W>| {
        let mut steps = Vec::with_capacity(actions.len());
        let mut step_bits = Vec::with_capacity(actions.len());
        for a in actions {
            let s = eng.step(a).unwrap();
            let mem = if expect_memory {
                Some(bits(eng.state().memory.as_ref().expect("expected recurrent memory state")))
            } else {
                assert!(eng.state().memory.is_none(), "unexpected recurrent memory state");
                None
            };
            step_bits.push((bits(&s.frame), bits(&s.raw_latent), mem));
            steps.push(s);
        }
        (steps, step_bits)
    };
    let (_, first_bits) = capture(eng);
    eng.restore_state(snap).unwrap();
    let (second_steps, second_bits) = capture(eng);
    for (i, (a, b)) in first_bits.iter().zip(&second_bits).enumerate() {
        assert_eq!(a, b, "fork/restore step {i}");
    }
    second_steps
}

/// Assert that every item in `items` produces `Err` under `check`.
#[track_caller]
pub fn assert_all_err<T: Debug, U, E>(
    items: impl IntoIterator<Item = T>,
    mut check: impl FnMut(T) -> std::result::Result<U, E>,
) {
    for item in items {
        let dbg = format!("{item:?}");
        assert!(check(item).is_err(), "expected error for {dbg}");
    }
}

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
        let brew = check_heads.then(|| bs.rewards().unwrap().unwrap());
        for (bi, (eng, act)) in singles.iter_mut().zip(acts.iter()).enumerate() {
            let ss = eng.step(act).unwrap();
            let tag = format!("{label} t={t} b={bi}");
            assert_close(&row(bs.frames.as_ref().unwrap(), bi), &ss.frame, tol, tol, &tag);
            assert_close(&row(&bs.raw_latents, bi), &ss.raw_latent, tol, tol, &tag);
            if let Some(ref brew) = brew {
                assert_close(
                    &row(bs.reward_tensor.as_ref().unwrap(), bi),
                    ss.reward_tensor.as_ref().unwrap(),
                    tol,
                    tol,
                    &format!("{tag} rew"),
                );
                assert_abs_lt(brew[bi], ss.reward().unwrap().unwrap(), tol, &format!("{tag} rew_decoded"));
                assert_close(
                    &row(bs.done_logits.as_ref().unwrap(), bi),
                    ss.done_logits.as_ref().unwrap(),
                    tol,
                    tol,
                    &format!("{tag} done"),
                );
            }
        }
    }
}
