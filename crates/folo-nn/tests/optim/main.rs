//! Optimizers, groups, accumulation, clipping, schedule application, MuSGD/orthogonalisation, and EMA.

#[path = "../common/mod.rs"]
mod common;
mod ema;
mod grads;
mod muon;
mod normuon;
mod sched_math;
mod step;

use folo_core::rng::Rng;
use folo_core::{Grads, Tensor};
use folo_nn::optim::Optimizer;

pub(crate) use common::{
    TensorModule as VecModule, assert_bits_eq, bits, clone_leaf, close_f64 as close, f32s, gpu, grads_for,
    grads_map, in_threads, json_round_trip, mk_opt, no_grad_run, non_contig_pair, paired_leaves, param,
    param_names, step_opt_pair, t_f32, vec1,
};

pub(crate) fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}

pub(crate) fn muon_mom_step_f64(m: &mut [f64], g: &[f64], mu: f64) -> Vec<f64> {
    for (mi, gi) in m.iter_mut().zip(g) {
        *mi = mu * *mi + (1.0 - mu) * gi;
    }
    m.iter().zip(g).map(|(mi, gi)| mu * mi + (1.0 - mu) * gi).collect()
}

pub(crate) fn step_cpu_pair(
    (oa, ob): (&mut dyn Optimizer, &mut dyn Optimizer),
    (pa, pb): (&[Tensor], &[Tensor]),
    std: f32,
    threads: Option<(usize, usize)>,
    rng: &mut Rng,
) {
    let (mut ga, mut gb) = (Grads::default(), Grads::default());
    for (a, b) in pa.iter().zip(pb) {
        let gv = Tensor::randn(a.shape().clone(), 0.0, std, rng);
        ga.insert(a, gv.clone());
        gb.insert(b, gv);
    }
    let run = |o: &mut dyn Optimizer, g: &Grads, t: Option<usize>| match t {
        Some(n) => in_threads(n, || o.step(g).unwrap()),
        None => o.step(g).unwrap(),
    };
    run(oa, &ga, threads.map(|t| t.0));
    run(ob, &gb, threads.map(|t| t.1));
}

pub(crate) const G1: [f32; 2] = [0.5, 0.25];
pub(crate) const G2: [f32; 2] = [-1.0, 2.0];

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
