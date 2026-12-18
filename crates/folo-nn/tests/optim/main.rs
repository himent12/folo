//! Optimizers, groups, accumulation, clipping, schedule application, MuSGD/orthogonalisation, and EMA.

mod ema;
mod grads;
mod muon;
mod normuon;
mod sched_math;
mod step;

use folo_core::{Grads, Tensor, no_grad};
use folo_nn::{Module, TensorKind};

pub(crate) const G1: [f32; 2] = [0.5, 0.25];
pub(crate) const G2: [f32; 2] = [-1.0, 2.0];

pub(crate) struct VecModule(pub(crate) Vec<(String, Tensor, TensorKind)>);

impl VecModule {
    pub(crate) fn single(name: &str, t: Tensor) -> Self {
        VecModule(vec![(name.into(), t, TensorKind::Parameter)])
    }

    pub(crate) fn params<S: Into<String>>(entries: impl IntoIterator<Item = (S, Tensor)>) -> Self {
        VecModule(entries.into_iter().map(|(n, t)| (n.into(), t, TensorKind::Parameter)).collect())
    }
}

impl Module for VecModule {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for (name, t, kind) in &self.0 {
            f(name, t, *kind);
        }
    }
}

pub(crate) fn param_names(v: &[(String, Tensor)]) -> Vec<&str> {
    v.iter().map(|(n, _)| n.as_str()).collect()
}

#[track_caller]
pub(crate) fn close(a: &[f32], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!((x as f64 - y).abs() <= tol * (1.0 + y.abs()), "element {i}: {x} vs {y}");
    }
}

pub(crate) fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}

pub(crate) fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

#[track_caller]
pub(crate) fn assert_bits_eq(a: &Tensor, b: &Tensor, msg: &str) {
    let (ba, bb) = (bits(a), bits(b));
    assert_eq!(ba.len(), bb.len(), "{msg}: len");
    assert_eq!(ba, bb, "{msg}");
}

/// Gradients for `p` from a backward pass of `sum(p * g)`, which is exactly `g`.
pub(crate) fn grads_for(p: &Tensor, g: &[f32]) -> Grads {
    let gt = Tensor::from_slice(g, p.shape().clone()).unwrap();
    p.mul(&gt).unwrap().sum_all().unwrap().backward().unwrap()
}

pub(crate) fn grads_map(entries: &[(&Tensor, Tensor)]) -> Grads {
    let mut g = Grads::default();
    for (p, t) in entries {
        g.insert(p, t.clone());
    }
    g
}

pub(crate) fn param(v: &[f32]) -> Tensor {
    Tensor::from_slice(v, [v.len()]).unwrap().requires_grad_()
}

pub(crate) fn vec1(v: &[f32]) -> Tensor {
    Tensor::from_slice(v, [v.len()]).unwrap()
}

pub(crate) fn in_threads<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(f)
}

pub(crate) fn non_contig_pair(vals: &[f32], rows: usize, cols: usize) -> (Tensor, Tensor) {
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
