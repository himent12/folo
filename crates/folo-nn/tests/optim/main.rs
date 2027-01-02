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
    TensorModule as VecModule, assert_bits_eq, bits, clone_leaf, close_f64 as close, f32s, grads_for,
    grads_map, in_threads, json_round_trip, mk_opt, no_grad_run, non_contig_pair, param, param_names, t_f32,
    vec1,
};

/// Widen a slice of `f32` values to `Vec<f64>` for double-precision reference checks.
pub(crate) fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}

/// Advance a Muon Nesterov momentum buffer in `f64` and return the lookahead update.
pub(crate) fn muon_mom_step_f64(m: &mut [f64], g: &[f64], mu: f64) -> Vec<f64> {
    for (mi, gi) in m.iter_mut().zip(g) {
        *mi = mu * *mi + (1.0 - mu) * gi;
    }
    m.iter().zip(g).map(|(mi, gi)| mu * mi + (1.0 - mu) * gi).collect()
}

/// Build a Rayon thread pool with `n` worker threads for persistent multi-step parity tests.
pub(crate) fn thread_pool(n: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap()
}

/// Generate identical Gaussian gradients for paired CPU parameter slices and step both optimizers.
pub(crate) fn step_cpu_pair(
    (oa, ob): (&mut dyn Optimizer, &mut dyn Optimizer),
    (pa, pb): (&[Tensor], &[Tensor]),
    std: f32,
    pools: Option<(&rayon::ThreadPool, &rayon::ThreadPool)>,
    rng: &mut Rng,
) {
    assert_eq!(pa.len(), pb.len());
    let (mut ga, mut gb) = (Grads::default(), Grads::default());
    for (a, b) in pa.iter().zip(pb) {
        let gv = Tensor::randn(a.shape().clone(), 0.0, std, rng);
        ga.insert(a, gv.clone());
        gb.insert(b, gv);
    }
    let run = |o: &mut dyn Optimizer, g: &Grads, p: Option<&rayon::ThreadPool>| match p {
        Some(pool) => pool.install(|| o.step(g).unwrap()),
        None => o.step(g).unwrap(),
    };
    run(oa, &ga, pools.map(|p| p.0));
    run(ob, &gb, pools.map(|p| p.1));
}

/// Reference gradient step 1 for 2-element optimizer tests.
pub(crate) const G1: [f32; 2] = [0.5, 0.25];
/// Reference gradient step 2 for 2-element optimizer tests.
pub(crate) const G2: [f32; 2] = [-1.0, 2.0];

/// Apply a cautious masked update in `f64` where update `u` agrees in sign with `ref_g`.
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

/// Run one Nesterov SGD reference step in `f64`, optionally with cautious masking.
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
