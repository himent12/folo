//! Optimizers, groups, accumulation, clipping, schedule application, MuSGD/orthogonalisation, and EMA.

#[path = "../common/mod.rs"]
mod common;
mod ema;
mod grads;
mod muon;
mod normuon;
mod sched_math;
mod step;

use folo_core::Tensor;
use folo_nn::{Module, TensorKind};

pub(crate) use common::{
    assert_bits_eq, bits, close_f64 as close, f32s, gpu, grads_for, grads_map, in_threads, non_contig_pair,
    paired_grads, param, param_names, to_gpu_leaf, vec1,
};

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

pub(crate) fn cautious_apply_f64(p: &mut [f64], u: &[f64], ref_g: &[f64], lr: f64) {
    let same = |ui: f64, gi: f64| (ui > 0.0 && gi > 0.0) || (ui < 0.0 && gi < 0.0);
    let active = u.iter().zip(ref_g).filter(|&(&ui, &gi)| same(ui, gi)).count();
    let step = lr * (p.len() as f64) / (active.max(1) as f64);
    for ((pi, &ui), &gi) in p.iter_mut().zip(u).zip(ref_g) {
        if same(ui, gi) {
            *pi -= step * ui;
        }
    }
}

pub(crate) fn sgd_ref_f64(
    p: &mut [f64],
    s: &mut [f64],
    g: &[f64],
    lr: f64,
    mu: f64,
    wd: f64,
    cautious: bool,
) {
    let (mut d, mut u) = (Vec::with_capacity(p.len()), Vec::with_capacity(p.len()));
    for ((&pi, si), &gi) in p.iter().zip(s.iter_mut()).zip(g) {
        let di = gi + wd * pi;
        *si = mu * *si + di;
        d.push(di);
        u.push(di + mu * *si);
    }
    if cautious {
        cautious_apply_f64(p, &u, &d, lr);
    } else {
        for (pi, ui) in p.iter_mut().zip(&u) {
            *pi -= lr * ui;
        }
    }
}
