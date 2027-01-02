//! Shared test fixtures, tensor assertions, gradient checks, and GPU helpers for `folo-nn` integration tests.

#![allow(dead_code)]

use std::collections::BTreeMap;

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Grads, Tensor, autocast, no_grad};
use folo_nn::io::{
    CustomMetadata, FileKind, FileMetadata, FoloFile, TaskKind, safetensors, save_weights_any,
};
use folo_nn::optim::{AdamW, MuSgd, OptimKind, Optimizer, ParamGroup, Sgd};
use folo_nn::{BatchNorm2d, Error, Module, Result, TensorKind};
use folo_test_support::TestDir;
use serde::Serialize;
use serde::de::DeserializeOwned;

pub fn core_err(e: Error) -> folo_core::Error {
    match e {
        Error::Core(c) => c,
        other => folo_core::Error::InvalidArgument { op: "test", msg: other.to_string() },
    }
}

pub fn f32s(t: &Tensor) -> Vec<f32> {
    if t.dtype() == DType::F32 {
        t.to_vec::<f32>().unwrap()
    } else {
        t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
    }
}

pub fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

pub fn param_names(v: &[(String, Tensor)]) -> Vec<&str> {
    v.iter().map(|(n, _)| n.as_str()).collect()
}

pub fn randn(dims: &[usize], rng: &mut Rng) -> Tensor {
    Tensor::randn(dims, 0.0, 1.0, rng)
}

pub fn param(v: &[f32]) -> Tensor {
    Tensor::from_slice(v, [v.len()]).unwrap().requires_grad_()
}

pub fn vec1(v: &[f32]) -> Tensor {
    Tensor::from_slice(v, [v.len()]).unwrap()
}

pub fn grads_for(p: &Tensor, g: &[f32]) -> Grads {
    let gt = Tensor::from_slice(g, p.shape().clone()).unwrap();
    p.mul(&gt).unwrap().sum_all().unwrap().backward().unwrap()
}

pub fn grads_map(entries: &[(&Tensor, Tensor)]) -> Grads {
    let mut g = Grads::default();
    for (p, t) in entries {
        g.insert(p, t.clone());
    }
    g
}

pub fn in_threads<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(f)
}

pub fn non_contig_pair(vals: &[f32], rows: usize, cols: usize) -> (Tensor, Tensor) {
    let fast = Tensor::from_slice(vals, [rows, cols]).unwrap().requires_grad_();
    let base_t = Tensor::from_slice(vals, [cols, rows]).unwrap().t().unwrap();
    {
        let _g = no_grad();
        base_t.copy_from(&fast.detach()).unwrap();
    }
    let slow = base_t.requires_grad_();
    assert!(!slow.is_contiguous());
    (fast, slow)
}

#[track_caller]
pub fn assert_bits_eq(got: &Tensor, want: &Tensor, what: &str) {
    assert_eq!((got.dims(), bits(got)), (want.dims(), bits(want)), "{what}");
}

#[track_caller]
pub fn assert_max_diff(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, |acc, d| if d.is_nan() || acc.is_nan() { f32::NAN } else { acc.max(d) });
    assert!(worst <= tol, "{label}: max diff {worst}");
}

#[track_caller]
pub fn close_f64(a: &[f32], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!((x as f64 - y).abs() <= tol * (1.0 + y.abs()), "element {i}: {x} vs {y}");
    }
}

#[track_caller]
pub fn close_rel(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape");
    for (i, (&a, &b)) in f32s(got).iter().zip(&f32s(want)).enumerate() {
        assert!(a.is_finite() && (a - b).abs() <= tol * (1.0 + b.abs()), "{label}[{i}]: {a} vs {b}");
    }
}

#[track_caller]
pub fn close_tol(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, what: &str) {
    assert_eq!(got.dims(), want.dims(), "{what}: shape");
    for (i, (&a, &b)) in f32s(got).iter().zip(&f32s(want)).enumerate() {
        assert!((a - b).abs() <= atol + rtol * b.abs(), "{what}[{i}]: got {a}, want {b}");
    }
}

#[track_caller]
pub fn close_or_nan_tol(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, what: &str) {
    assert_eq!(got.dims(), want.dims(), "{what}: shape");
    for (i, (&a, &b)) in f32s(got).iter().zip(&f32s(want)).enumerate() {
        assert_eq!(a.is_nan(), b.is_nan(), "{what}[{i}]: {a} vs {b}");
        assert!(b.is_nan() || (a - b).abs() <= atol + rtol * b.abs(), "{what}[{i}]: {a} vs {b}");
    }
}

#[track_caller]
pub fn gc(ins: &[Tensor], opts: &GradCheck, f: impl Fn(&[Tensor]) -> Result<Tensor>) {
    grad_check_with(|v| f(v).map_err(core_err), ins, opts).unwrap();
}

pub fn gpu() -> Option<Device> {
    let ctx = folo_gpu::GpuContext::shared().ok()?;
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return None;
    }
    folo_gpu::init().ok()
}

pub fn to_dev(t: &Tensor, dev: Device) -> Tensor {
    t.to_device(dev).unwrap()
}

pub fn to_gpu_leaf(t: &Tensor, dev: Device) -> Tensor {
    t.detach().to_device(dev).unwrap().requires_grad_()
}

pub fn gpu_zeros(shape: &[usize], dev: Device) -> Tensor {
    Tensor::zeros_with(shape, DType::F32, dev).unwrap()
}

pub fn copy_module(dst: &dyn Module, src: &dyn Module) {
    let _g = no_grad();
    for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
        d.tensor.copy_from(&s.tensor).unwrap();
    }
}

pub fn clone_to_gpu<M: Module>(src: &M, mut dst: M, dev: Device) -> M {
    copy_module(&dst, src);
    dst.to_device(dev).unwrap();
    dst
}

#[track_caller]
pub fn assert_all_finite(t: &Tensor, label: &str) {
    assert!(f32s(t).iter().all(|v| v.is_finite()), "{label}: non-finite values");
}

#[track_caller]
pub fn check_gpu_fwd_bwd_parity(
    yc: &Tensor,
    yg: &Tensor,
    xc: &Tensor,
    xg: &Tensor,
    fwd_tol: f32,
    bwd_tol: f32,
    label: &str,
) {
    close_rel(yg, yc, fwd_tol, label);
    let gc = yc.sum_all().unwrap().backward().unwrap();
    let gg = yg.sum_all().unwrap().backward().unwrap();
    close_rel(gg.get(xg).unwrap(), gc.get(xc).unwrap(), bwd_tol, &format!("{label} gx"));
}

pub fn randomize_bn(bn: &BatchNorm2d, c: usize, rng: &mut Rng) {
    let _g = no_grad();
    bn.weight.copy_from(&Tensor::rand_uniform([c], 0.5, 1.5, rng)).unwrap();
    bn.bias.copy_from(&Tensor::rand_uniform([c], -0.5, 0.5, rng)).unwrap();
    bn.running_mean.copy_from(&Tensor::rand_uniform([c], -0.3, 0.3, rng)).unwrap();
    bn.running_var.copy_from(&Tensor::rand_uniform([c], 0.2, 2.0, rng)).unwrap();
}

pub fn paired_grads(
    cpu_ps: &[Tensor],
    gpu_ps: &[Tensor],
    dev: Device,
    mut mk: impl FnMut(usize, &Tensor) -> Option<Tensor>,
) -> (Grads, Grads) {
    assert_eq!(cpu_ps.len(), gpu_ps.len());
    let (mut gc, mut gg) = (Grads::default(), Grads::default());
    for (i, (pc, pg)) in cpu_ps.iter().zip(gpu_ps).enumerate() {
        if let Some(g) = mk(i, pc) {
            gg.insert(pg, to_dev(&g, dev));
            gc.insert(pc, g);
        }
    }
    (gc, gg)
}

pub fn causal_mask(n: usize) -> Tensor {
    let mut mv = vec![0.0f32; n * n];
    for i in 0..n {
        mv[i * n + i + 1..(i + 1) * n].fill(f32::NEG_INFINITY);
    }
    Tensor::from_vec(mv, [1, 1, n, n]).unwrap()
}

pub fn padded_last_row_mask(n: usize) -> Tensor {
    let mut pv = vec![0.0f32; n * n];
    pv[(n - 1) * n..].fill(f32::NEG_INFINITY);
    Tensor::from_vec(pv, [1, 1, n, n]).unwrap()
}

pub fn assert_world_weights_round_trip<C, M>(
    tag: &str,
    arch: &str,
    cfg: &C,
    src: &M,
    dst: &M,
    eval_fn: impl Fn(&M) -> Tensor,
) where
    C: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug,
    M: Module,
{
    let dir = TestDir::new(tag);
    let path = dir.join(format!("{tag}.folo"));
    let meta = CustomMetadata::new(TaskKind::World, FileKind::Weights, arch, cfg).unwrap();
    save_weights_any(&path, &FileMetadata::from(meta), src).unwrap();
    let file = FoloFile::open(&path).unwrap();
    assert_eq!(file.task(), TaskKind::World);
    assert_eq!(&file.as_custom_metadata().unwrap().parse_config::<C>().unwrap(), cfg);
    let rep = file.load_for_inference(dst).unwrap();
    assert!(rep.missing.is_empty() && rep.skipped.is_empty());
    let _g = no_grad();
    assert_eq!(bits(&eval_fn(dst)), bits(&eval_fn(src)));
}

#[track_caller]
pub fn check_amp_fwd_bwd(
    want_cpu: &Tensor,
    input_gpu: &Tensor,
    tol: f32,
    label: &str,
    fwd: impl FnOnce() -> Tensor,
    loss: impl FnOnce(&Tensor) -> Tensor,
) {
    let _a = autocast();
    let ya = fwd();
    close_rel(&ya, want_cpu, tol, label);
    let ga = loss(&ya).backward().unwrap();
    assert!(f32s(ga.get(input_gpu).unwrap()).iter().all(|v| v.is_finite()), "{label}: non-finite grad");
}

/// Minimal [`Module`] backed by a flat list of named parameters and buffers.
pub struct TensorModule(pub Vec<(String, Tensor, TensorKind)>);

impl TensorModule {
    /// Build a module whose tensors are all [`TensorKind::Parameter`].
    pub fn params<S: Into<String>>(items: impl IntoIterator<Item = (S, Tensor)>) -> Self {
        Self(items.into_iter().map(|(n, t)| (n.into(), t, TensorKind::Parameter)).collect())
    }
    /// Build a single-parameter module.
    pub fn single(name: &str, t: Tensor) -> Self {
        Self::params([(name, t)])
    }
}

impl Module for TensorModule {
    fn visit_tensors(&self, visit: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        self.0.iter().for_each(|(n, t, k)| visit(n, t, *k));
    }
}

/// Construct an `F32` tensor from a slice and shape.
pub fn t_f32<const N: usize>(v: &[f32], s: [usize; N]) -> Tensor {
    Tensor::from_slice(v, s).unwrap()
}

/// Construct an `I64` tensor from a slice and shape.
pub fn t_i64<const N: usize>(v: &[i64], s: [usize; N]) -> Tensor {
    Tensor::from_slice(v, s).unwrap()
}

/// Borrow a slice of tensors as `Vec<&Tensor>`.
pub fn refs(v: &[Tensor]) -> Vec<&Tensor> {
    v.iter().collect()
}

/// Run `f` inside a `no_grad()` guard.
pub fn no_grad_run<R>(f: impl FnOnce() -> R) -> R {
    let _g = no_grad();
    f()
}

/// Clone `t` into a fresh CPU leaf tensor with `requires_grad = true`.
pub fn clone_leaf(t: &Tensor) -> Tensor {
    Tensor::from_vec(f32s(t), t.shape().clone()).unwrap().requires_grad_()
}

/// Upload each tensor in `cpu` into a fresh leaf tensor on `dev`.
pub fn to_gpu_leaves(cpu: &[Tensor], dev: Device) -> Vec<Tensor> {
    cpu.iter().map(|t| to_gpu_leaf(t, dev)).collect()
}

/// Clone each tensor in `init` into paired CPU and `dev` leaf tensors.
pub fn paired_leaves(init: &[Tensor], dev: Device) -> (Vec<Tensor>, Vec<Tensor>) {
    (init.iter().map(clone_leaf).collect(), to_gpu_leaves(init, dev))
}

/// Assert `res` is `Err` and its display message contains `needle`.
#[track_caller]
pub fn assert_err_contains<T, E: std::fmt::Display>(res: std::result::Result<T, E>, needle: &str) {
    let err = match res {
        Ok(_) => panic!("expected error containing `{needle}`, got Ok"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains(needle), "expected `{needle}` in error: {err}");
}

/// Snapshot a module's named tensors as `(name, f32_bits)` pairs.
pub fn state_bits(m: &dyn Module) -> Vec<(String, Vec<u32>)> {
    m.named_tensors().into_iter().map(|nt| (nt.name, bits(&nt.tensor))).collect()
}

/// Construct a boxed optimizer of `kind` over `groups`.
pub fn mk_opt(kind: OptimKind, groups: Vec<ParamGroup>) -> Box<dyn Optimizer> {
    match kind {
        OptimKind::Sgd => Box::new(Sgd::new(groups).unwrap()),
        OptimKind::AdamW => Box::new(AdamW::new(groups).unwrap()),
        OptimKind::MuSgd => Box::new(MuSgd::new(groups).unwrap()),
    }
}

/// Build paired CPU/GPU gradients via `mk_g` and step both optimizers.
pub fn step_opt_pair(
    oc: &mut dyn Optimizer,
    og: &mut dyn Optimizer,
    cp: &[Tensor],
    gp: &[Tensor],
    dev: Device,
    mk_g: impl FnMut(usize, &Tensor) -> Option<Tensor>,
) {
    let (gc, gg) = paired_grads(cp, gp, dev, mk_g);
    oc.step(&gc).unwrap();
    og.step(&gg).unwrap();
}

/// Step paired CPU/GPU optimizers on a single paired parameter with gradient `g`.
pub fn step_one_pair(
    (oc, og): (&mut dyn Optimizer, &mut dyn Optimizer),
    (pc, pg): (&Tensor, &Tensor),
    dev: Device,
    g: Tensor,
) {
    step_opt_pair(oc, og, std::slice::from_ref(pc), std::slice::from_ref(pg), dev, |_, _| Some(g.clone()));
}

/// Assert every element of `t` is exactly `0.0`.
#[track_caller]
pub fn assert_all_zero(t: &Tensor, label: &str) {
    assert!(f32s(t).iter().all(|&v| v == 0.0), "{label}: expected all zeros");
}

/// Compute gradients of `sum(y * w)` with respect to its leaf inputs.
pub fn weighted_bwd(y: &Tensor, w: &Tensor) -> Grads {
    y.mul(w).unwrap().sum_all().unwrap().backward().unwrap()
}

/// Assert corresponding tensors in `got` and `want` match within `atol + rtol * |want|`.
#[track_caller]
pub fn assert_pair_close(got: &[Tensor], want: &[Tensor], atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (g, c)) in got.iter().zip(want).enumerate() {
        close_tol(g, c, atol, rtol, &format!("{label}[{i}]"));
    }
}

/// Serialize `val` to JSON, deserialize it back, assert equality, and return `(deserialized, json)`.
#[track_caller]
pub fn json_round_trip<T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug>(
    val: &T,
) -> (T, String) {
    let json = serde_json::to_string(val).unwrap();
    let back: T = serde_json::from_str(&json).unwrap();
    assert_eq!(back, *val, "json round-trip: {json}");
    (back, json)
}

/// Serialize `meta` and `tensors` to an in-memory safetensors byte buffer.
pub fn safetensors_bytes(meta: Option<&BTreeMap<String, String>>, tensors: &[(String, Tensor)]) -> Vec<u8> {
    let mut buf = Vec::new();
    safetensors::write(&mut buf, meta, tensors).unwrap();
    buf
}

/// Assert that `f()` returns an error containing `needle` without modifying any tensor of `m`.
#[track_caller]
pub fn assert_unchanged_err<T, E: std::fmt::Display>(
    m: &dyn Module,
    needle: &str,
    f: impl FnOnce() -> std::result::Result<T, E>,
) {
    let before = state_bits(m);
    assert_err_contains(f(), needle);
    assert_eq!(state_bits(m), before, "module tensors changed on error `{needle}`");
}
