//! CPU normalisation layers and optimizer steps at folo-n's shapes: `cargo bench -p folo-nn --bench norm_optim`.
//!
//! Only public API, so the same file builds on an older commit: build it on both, then alternate the two
//! binaries (docs/NN.md, "Benchmarks"). A name filter follows `--`, e.g. `-- bn` or `-- musgd`.

use std::hint::black_box;
use std::time::{Duration, Instant};

use folo_core::rng::Rng;
use folo_core::{Grads, Tensor};
use folo_nn::optim::{AdamW, MuSgd, Optimizer, ParamGroup, Sgd};
use folo_nn::{Activation, BatchNorm2d, Forward, GroupNorm, LayerNorm, RmsNorm};

/// `(out, in, kernel, count)` of a folo-n-like network's conv weights (2.2M scalars).
const CONVS: &[(usize, usize, usize, usize)] = &[
    (16, 3, 3, 1),
    (32, 16, 3, 1),
    (64, 64, 3, 8),
    (128, 128, 3, 2),
    (256, 128, 3, 1),
    (32, 32, 3, 8),
    (64, 32, 3, 4),
    (32, 64, 3, 2),
    (64, 128, 3, 2),
    (64, 256, 3, 1),
    (16, 8, 3, 2),
    (8, 16, 3, 1),
    (128, 128, 1, 6),
    (256, 256, 1, 3),
    (256, 384, 1, 2),
    (128, 384, 1, 1),
    (128, 192, 1, 2),
    (64, 64, 1, 8),
    (64, 96, 1, 2),
    (80, 80, 1, 6),
    (80, 256, 1, 1),
    (256, 512, 1, 1),
    (64, 1, 3, 1),
    (80, 1, 3, 3),
    (128, 1, 3, 1),
    (256, 1, 3, 1),
];

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Best and median of each of `N` phases over a time budget, after one warm-up call.
fn report<const N: usize>(name: &str, phases: [&str; N], mut f: impl FnMut() -> [Duration; N]) {
    f();
    let (mut runs, start): (Vec<[Duration; N]>, _) = (Vec::new(), Instant::now());
    while runs.len() < 5 || (start.elapsed() < Duration::from_millis(250) && runs.len() < 400) {
        runs.push(f());
    }
    print!("{name:<30}");
    for (i, phase) in phases.iter().enumerate() {
        let mut v: Vec<Duration> = runs.iter().map(|r| r[i]).collect();
        v.sort();
        print!("  {phase} best {:8.3} median {:8.3} ms", ms(v[0]), ms(v[v.len() / 2]));
    }
    println!();
}

fn fwd_bwd(name: &str, x: &Tensor, f: impl Fn(&Tensor) -> folo_nn::Result<Tensor>) {
    let g = Tensor::randn(x.shape().clone(), 0.0, 1e-3, &mut Rng::seed(3));
    report(name, ["fwd", "bwd"], || {
        let t0 = Instant::now();
        let y = f(x).unwrap();
        let t1 = Instant::now();
        let grads = black_box(y.backward_with(&g).unwrap());
        let t2 = Instant::now();
        drop((y, grads));
        [t1 - t0, t2 - t1]
    });
}

fn main() {
    let filter = std::env::args().skip(1).find(|a| !a.starts_with("--")).unwrap_or_default();
    let on = |name: &str| name.contains(&filter);
    let mut rng = Rng::seed(0);
    println!("folo-nn norm_optim bench, {} rayon threads", rayon::current_num_threads());

    for (act, tag) in [(Activation::Silu, "bn+silu"), (Activation::Identity, "bn")] {
        for (n, c, hw) in [(8, 16, 160), (8, 64, 80), (8, 64, 40), (8, 128, 20), (8, 256, 10)] {
            let name = format!("{tag} [{n},{c},{hw},{hw}]");
            if on(&name) {
                let x = Tensor::randn([n, c, hw, hw], 0.3, 1.5, &mut rng).requires_grad_();
                let bn = BatchNorm2d::new(c);
                fwd_bwd(&name, &x, |x| bn.forward_act(x, act));
            }
        }
    }
    let (ln, rms) = (LayerNorm::new(384).unwrap(), RmsNorm::new(384).unwrap());
    let gn = GroupNorm::new(8, 64).unwrap();
    let norms: [(&str, &[usize], &dyn Forward); 3] = [
        ("layernorm [2,257,384]", &[2, 257, 384], &ln),
        ("rmsnorm [2,257,384]", &[2, 257, 384], &rms),
        ("groupnorm [8,64,40,40]", &[8, 64, 40, 40], &gn),
    ];
    for (name, dims, layer) in norms {
        if on(name) {
            let x = Tensor::randn(dims, 0.0, 1.0, &mut rng).requires_grad_();
            fwd_bwd(name, &x, |x| layer.forward(x));
        }
    }

    let mut params: Vec<(String, Tensor)> = Vec::new();
    for &(o, i, k, count) in CONVS {
        for _ in 0..count {
            let t = Tensor::randn([o, i, k, k], 0.0, 0.05, &mut rng).requires_grad_();
            params.push((format!("{}.weight", params.len()), t));
        }
    }
    let mut grads = Grads::default();
    for (_, p) in &params {
        grads.insert(p, Tensor::randn(p.shape().clone(), 0.0, 1e-3, &mut rng));
    }
    let group = || vec![ParamGroup::new("decay", params.clone()).lr(1e-5).momentum(0.937).weight_decay(5e-4)];
    let mut optims: [(&str, Box<dyn Optimizer>); 3] = [
        ("sgd folo-n", Box::new(Sgd::new(group()).unwrap())),
        ("adamw folo-n", Box::new(AdamW::new(group()).unwrap())),
        ("musgd folo-n", Box::new(MuSgd::new(group()).unwrap())),
    ];
    if optims.iter().any(|(name, _)| on(name)) {
        println!(
            "{} conv weights, {} parameters",
            params.len(),
            params.iter().map(|p| p.1.numel()).sum::<usize>()
        );
    }
    for (name, opt) in &mut optims {
        if on(name) {
            report(name, ["step"], || {
                let t = Instant::now();
                opt.step(&grads).unwrap();
                [t.elapsed()]
            });
        }
    }
}
