//! folo-nn hot paths: `cargo bench -p folo-nn --bench nn`.

use std::time::{Duration, Instant};

use folo_core::rng::Rng;
use folo_core::{Grads, Tensor};
use folo_nn::io::{FileKind, LoadOptions, Metadata, ModelConfig, ModelFile, Purpose, save_weights};
use folo_nn::optim::{AdamW, GradAccumulator, MuSgd, Optimizer, ParamGroup, Sgd};
use folo_nn::{Activation, BatchNorm2d, Conv2d, Conv2dConfig, Forward, Linear, ModelEma, ModuleList};

fn bench(budget: Duration, mut f: impl FnMut()) -> Duration {
    f();
    let (mut best, start, mut runs) = (Duration::MAX, Instant::now(), 0);
    while runs < 3 || start.elapsed() < budget {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed());
        runs += 1;
    }
    best
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn conditioning() {
    let (_ng, mut rng) = (folo_core::no_grad(), Rng::seed(174));
    println!("Nano DiT conditioning, six 256 -> 1536 projections, median ms after a weight update");
    for rows in [1, 2] {
        let layers: Vec<_> = (0..6).map(|_| Linear::new(256, 1536, true, &mut rng)).collect();
        let x = Tensor::randn([rows, 256], 0., 1., &mut rng);
        let mut samples = [[0.; 31]; 3];
        for i in 0..31 {
            for layer in &layers {
                layer.weight.update_f32(|w| w[0] = i as f32 / 32.).unwrap();
            }
            for call in &mut samples {
                let start = Instant::now();
                for layer in &layers {
                    std::hint::black_box(layer.forward(&x).unwrap());
                }
                call[i] = ms(start.elapsed());
            }
        }
        let times = samples.map(|mut calls| {
            calls.sort_by(f64::total_cmp);
            calls[calls.len() / 2]
        });
        println!("  rows={rows}, calls 1/2/3 {times:.4?}");
    }
}

fn bn_composite(x: &Tensor, bn: &BatchNorm2d) -> Tensor {
    let sh = [1, bn.channels(), 1, 1];
    let diff = x.sub(&x.mean([0, 2, 3], true).unwrap()).unwrap();
    let var = diff.square().unwrap().mean([0, 2, 3], true).unwrap();
    let scale =
        var.add_scalar(bn.eps as f32).unwrap().rsqrt().unwrap().mul(&bn.weight.reshape(sh).unwrap()).unwrap();
    diff.mul(&scale).unwrap().add(&bn.bias.reshape(sh).unwrap()).unwrap()
}

fn main() {
    conditioning();
    if std::env::args().nth(1).as_deref() == Some("conditioning") {
        return;
    }
    let (budget, mut rng) = (Duration::from_millis(1500), Rng::seed(0));

    println!("BatchNorm2d train, forward + backward");
    for (n, c, hw) in [(16, 32, 160), (16, 64, 80), (16, 256, 20)] {
        let (x, bn) =
            (Tensor::randn([n, c, hw, hw], 0.0, 1.0, &mut rng).requires_grad_(), BatchNorm2d::new(c));
        let run = |f: fn(&Tensor, &BatchNorm2d) -> Tensor| {
            bench(budget, || {
                let _ = f(&x, &bn).sum_all().unwrap().backward().unwrap();
            })
        };
        let fused = run(|x, bn| bn.forward(x).unwrap());
        let fused_silu = run(|x, bn| bn.forward_act(x, Activation::Silu).unwrap());
        let comp = run(bn_composite);
        let gb = (n * c * hw * hw * 4) as f64 / 1e9;
        println!(
            "  [{n}, {c}, {hw}, {hw}] ({gb:.2} GB): fused {:.2} ms, fused+SiLU {:.2} ms, composite {:.2} ms ({:.1}x)",
            ms(fused),
            ms(fused_silu),
            ms(comp),
            comp.as_secs_f64() / fused.as_secs_f64()
        );
    }

    let mk_stack = |r: &mut Rng| {
        ModuleList::new((0..255).map(|_| Conv2d::new(Conv2dConfig::new(32, 36, 3).bias(false), r)).collect())
    };
    let model = mk_stack(&mut rng);
    let params = folo_nn::Module::named_parameters(&model);
    let numel: usize = params.iter().map(|(_, t)| t.numel()).sum();
    let mut grads = Grads::default();
    for (_, p) in &params {
        grads.insert(p, Tensor::randn(p.shape().clone(), 0.0, 1e-3, &mut rng));
    }
    println!("optimizer step over {} tensors, {:.2}M scalars", params.len(), numel as f64 / 1e6);
    let group = || vec![ParamGroup::new("decay", params.clone()).lr(1e-3).momentum(0.9).weight_decay(5e-4)];
    let mut optims: [(&str, Box<dyn Optimizer>); 3] = [
        ("SGD (Nesterov, L2)", Box::new(Sgd::new(group()).unwrap())),
        ("AdamW", Box::new(AdamW::new(group()).unwrap())),
        ("MuSGD (Polar4)", Box::new(MuSgd::new(group()).unwrap())),
    ];
    for (name, opt) in &mut optims {
        println!("  {name}: {:.2} ms", ms(bench(budget, || opt.step(&grads).unwrap())));
    }
    let p_only: Vec<Tensor> = params.iter().map(|(_, p)| p.clone()).collect();
    let mut acc = GradAccumulator::new(&p_only);
    acc.add(&grads).unwrap();
    let mut ema = ModelEma::new(mk_stack(&mut rng), &model).unwrap();
    let dir = std::env::temp_dir().join("folo-nn-bench");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("w.folo");
    let meta =
        Metadata::new(FileKind::Weights, ModelConfig::new("n", 1).unwrap(), vec!["a".into()], 640).unwrap();
    let report = |label: &str, f: &mut dyn FnMut()| println!("  {label}: {:.2} ms", ms(bench(budget, f)));
    report("GradAccumulator::unscale_clip (max_norm=10)", &mut || {
        let _ = acc.unscale_clip(1.0, 10.0).unwrap();
    });
    report("EMA update", &mut || ema.update(&model).unwrap());
    report("save weights", &mut || save_weights(&path, &meta, &model).unwrap());
    report("open + strict load", &mut || {
        ModelFile::open(&path).unwrap().load(&model, &LoadOptions::strict(Purpose::Training)).unwrap();
    });
}
