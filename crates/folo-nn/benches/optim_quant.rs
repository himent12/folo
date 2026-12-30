//! What a CPU step does around the gradients (accumulate, clip, update, EMA), and what a finished model goes through
//! (Conv+BN fusion, export, LUT packing): `cargo bench -p folo-nn --bench optim_quant`.
//!
//! Only public API, so the same file builds on an older commit: build it on both, then alternate the two
//! binaries (docs/NN.md, "Benchmarks"). Name filters follow `--`, e.g. `-- adamw` or `-- "folo-n clip" lut`.
//! `FOLO_BENCH_MS` sets the time budget of each case (default 400).

use std::hint::black_box;
use std::time::{Duration, Instant};

use folo_core::rng::Rng;
use folo_core::{Grads, Tensor};
use folo_nn::io::{
    FileKind, FloatDType, Metadata, ModelConfig, fuse_bn_tensors, pack_lut1_block, pack_lut1_bytes,
    write_export,
};
use folo_nn::optim::{
    AdamW, GradAccumulator, MuSgd, MuSgdWeights, MuonGeoMode, MuonOrtho, Optimizer, ParamGroup, Sgd,
};
use folo_nn::{Forward, Linear, ModelEma, Module, TensorKind, init};

/// `(out, in, kernel, count)` of a folo-n-like detector's convs (2.2M weights).
const FOLO_N: &[(usize, usize, usize, usize)] = &[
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

/// The convs of a folo2-l-like detector (28M weights).
const FOLO_L: &[(usize, usize, usize, usize)] = &[
    (512, 512, 3, 4),
    (256, 256, 3, 12),
    (512, 512, 1, 20),
    (256, 256, 1, 38),
    (128, 128, 3, 16),
    (128, 128, 1, 60),
    (64, 64, 3, 12),
    (64, 64, 1, 17),
];

struct Net(Vec<(String, Tensor, TensorKind)>);

impl Module for Net {
    fn visit_tensors(&self, visit: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        self.0.iter().for_each(|(n, t, k)| visit(n, t, *k));
    }
}

impl Net {
    fn add(&mut self, name: String, shape: &[usize], std: f32, kind: TensorKind, rng: &mut Rng) {
        let t = Tensor::randn(shape, if std == 0.0 { 1.0 } else { 0.0 }, std, rng);
        self.0.push((name, if kind == TensorKind::Parameter { t.requires_grad_() } else { t }, kind));
    }

    /// Conv + BatchNorm blocks.
    fn detector(convs: &[(usize, usize, usize, usize)], rng: &mut Rng) -> Self {
        let (mut net, mut i) = (Net(Vec::new()), 0);
        for &(o, c, k, count) in convs {
            for _ in 0..count {
                let std = 1.0 / ((c * k * k) as f32).sqrt();
                net.add(format!("b.{i}.conv.weight"), &[o, c, k, k], std, TensorKind::Parameter, rng);
                net.add(format!("b.{i}.bn.weight"), &[o], 0.0, TensorKind::Parameter, rng);
                net.add(format!("b.{i}.bn.bias"), &[o], 0.1, TensorKind::Parameter, rng);
                net.add(format!("b.{i}.bn.running_mean"), &[o], 0.1, TensorKind::Buffer, rng);
                net.add(format!("b.{i}.bn.running_var"), &[o], 0.0, TensorKind::Buffer, rng);
                i += 1;
            }
        }
        net
    }

    /// The blocks of a ViT-S (12 layers of width 384, 21.3M weights).
    fn vit_s(rng: &mut Rng) -> Self {
        let mut net = Net(Vec::new());
        for i in 0..12 {
            for (name, o, c) in
                [("qkv", 1152, 384), ("proj", 384, 384), ("fc1", 1536, 384), ("fc2", 384, 1536)]
            {
                net.add(format!("b.{i}.{name}.weight"), &[o, c], 0.02, TensorKind::Parameter, rng);
                net.add(format!("b.{i}.{name}.bias"), &[o], 0.02, TensorKind::Parameter, rng);
            }
            for name in ["norm1", "norm2"] {
                net.add(format!("b.{i}.{name}.weight"), &[384], 0.0, TensorKind::Parameter, rng);
                net.add(format!("b.{i}.{name}.bias"), &[384], 0.02, TensorKind::Parameter, rng);
            }
        }
        net
    }

    fn params(&self) -> Vec<(String, Tensor)> {
        self.0.iter().filter(|t| t.2 == TensorKind::Parameter).map(|t| (t.0.clone(), t.1.clone())).collect()
    }

    fn tensors(&self) -> Vec<(String, Tensor)> {
        self.0.iter().map(|t| (t.0.clone(), t.1.clone())).collect()
    }

    fn grads(&self, rng: &mut Rng) -> Grads {
        let mut grads = Grads::default();
        for (_, p) in self.params() {
            grads.insert(&p, Tensor::randn(p.shape().clone(), 0.0, 1e-3, rng));
        }
        grads
    }
}

struct Bench {
    filters: Vec<String>,
    budget: Duration,
}

impl Bench {
    fn on(&self, name: &str) -> bool {
        self.filters.is_empty() || self.filters.iter().any(|f| name.contains(f.as_str()))
    }

    /// Best and median after one warm-up call. `f` times itself, so set-up can stay outside the clock.
    fn timed(&self, name: &str, mut f: impl FnMut() -> Duration) {
        if !self.on(name) {
            return;
        }
        f();
        let (mut v, start) = (Vec::new(), Instant::now());
        while v.len() < 5 || (start.elapsed() < self.budget && v.len() < 2000) {
            v.push(f().as_secs_f64() * 1e3);
        }
        v.sort_by(f64::total_cmp);
        println!("{name:<34} best {:9.3} median {:9.3} ms", v[0], v[v.len() / 2]);
    }

    fn run(&self, name: &str, mut f: impl FnMut()) {
        self.timed(name, || {
            let t = Instant::now();
            f();
            t.elapsed()
        });
    }
}

/// Every case of [`optimizers`], so that a filter naming none of them skips the set-up.
const OPTIM_CASES: [&str; 13] = [
    "adamw",
    "sgd",
    "sgd wd-mask",
    "adamw cautious",
    "sgd cautious",
    "musgd",
    "musgd cautious+normuon",
    "accumulate",
    "clip (below)",
    "clip (unscale, above)",
    "agc",
    "ema",
    "window",
];

fn optimizers(b: &Bench, tag: &str, net: &Net, muon: bool, rng: &mut Rng) {
    if !OPTIM_CASES.iter().any(|n| b.on(&format!("{tag} {n}"))) {
        return;
    }
    let grads = net.grads(rng);
    let group = |lr: f64| {
        let (w, rest): (Vec<_>, Vec<_>) = net.params().into_iter().partition(|(_, t)| t.rank() > 1);
        vec![
            ParamGroup::new("decay", w).lr(lr).momentum(0.9).weight_decay(5e-4),
            ParamGroup::new("bn", rest).lr(lr).momentum(0.9),
        ]
    };
    let map = |g: Vec<ParamGroup>, f: fn(ParamGroup) -> ParamGroup| g.into_iter().map(f).collect::<Vec<_>>();
    type Make<'a> = Box<dyn Fn() -> Box<dyn Optimizer> + 'a>;
    let geo = |g| {
        let w = MuSgdWeights { muon: 0.5, sgd: 0.5 };
        MuSgd::with_ortho_and_geo(g, w, MuonOrtho::Polar4, MuonGeoMode::Geo).unwrap()
    };
    let mut cases: Vec<(&str, Make)> = vec![
        ("adamw", Box::new(|| Box::new(AdamW::new(group(1e-6)).unwrap()))),
        ("sgd", Box::new(|| Box::new(Sgd::new(group(1e-6)).unwrap()))),
        (
            "sgd wd-mask",
            Box::new(|| {
                let g = map(group(1e-6), |g| g.decoupled_wd(true).cautious_wd(true));
                Box::new(Sgd::new(g).unwrap())
            }),
        ),
        (
            "adamw cautious",
            Box::new(|| Box::new(AdamW::new(map(group(1e-6), |g| g.cautious(true))).unwrap())),
        ),
        ("sgd cautious", Box::new(|| Box::new(Sgd::new(map(group(1e-6), |g| g.cautious(true))).unwrap()))),
    ];
    if muon {
        cases.push(("musgd", Box::new(|| Box::new(geo(group(1e-6))))));
        cases.push((
            "musgd cautious+normuon",
            Box::new(|| Box::new(geo(map(group(1e-6), |g| g.cautious(true))).with_normuon(0.95).unwrap())),
        ));
    }
    for (name, make) in &cases {
        let name = format!("{tag} {name}");
        if b.on(&name) {
            let mut opt = make();
            b.run(&name, || opt.step(&grads).unwrap());
        }
    }

    let only: Vec<Tensor> = net.params().into_iter().map(|p| p.1).collect();
    let mut acc = GradAccumulator::new(&only);
    acc.add(&grads).unwrap();
    b.run(&format!("{tag} accumulate"), || acc.add(&grads).unwrap());
    let refill = |acc: &mut GradAccumulator| {
        acc.zero();
        acc.add(&grads).unwrap();
    };
    refill(&mut acc);
    b.run(&format!("{tag} clip (below)"), || assert!(acc.unscale_clip(1.0, 1e9).unwrap()));
    b.timed(&format!("{tag} clip (unscale, above)"), || {
        refill(&mut acc);
        let t = Instant::now();
        assert!(acc.unscale_clip(0.5, 1e-3).unwrap());
        t.elapsed()
    });
    b.timed(&format!("{tag} agc"), || {
        refill(&mut acc);
        let t = Instant::now();
        black_box(acc.clip_grad_agc(0.01, 1e-3, true).unwrap());
        t.elapsed()
    });
    let mut ema = ModelEma::new(Net(net.0.iter().map(copy_of).collect()), net).unwrap();
    b.run(&format!("{tag} ema"), || ema.update(net).unwrap());
    let mut opt = AdamW::new(group(1e-6)).unwrap();
    b.run(&format!("{tag} window"), || {
        acc.zero();
        acc.add(&grads).unwrap();
        assert!(acc.unscale_clip(0.5, 1e-3).unwrap());
        opt.step(&acc).unwrap();
        ema.update(net).unwrap();
    });
}

fn copy_of((n, t, k): &(String, Tensor, TensorKind)) -> (String, Tensor, TensorKind) {
    (n.clone(), Tensor::zeros(t.shape().clone()), *k)
}

fn layers(b: &Bench, rng: &mut Rng) {
    for (tokens, c, o) in [
        (2 * 257, 384, 1536),
        (2 * 257, 1536, 384),
        (2 * 257, 384, 384),
        (2 * 1370, 384, 1536),
        (2 * 1370, 1536, 384),
        (32, 256, 1536),
    ] {
        let name = format!("linear [{tokens},{c}->{o}]");
        if !["fwd", "bwd", "bwd+keep"].iter().any(|n| b.on(&format!("{name} {n}"))) {
            continue;
        }
        let layer = Linear::new(c, o, true, rng);
        let x = Tensor::randn([tokens, c], 0.0, 1.0, rng).requires_grad_();
        let g = Tensor::randn([tokens, o], 0.0, 1e-3, rng);
        b.run(&format!("{name} fwd"), || drop(black_box(layer.forward(&x).unwrap())));
        b.timed(&format!("{name} bwd"), || {
            let y = layer.forward(&x).unwrap();
            let t = Instant::now();
            black_box(y.backward_with(&g).unwrap());
            t.elapsed()
        });
        let mut acc = GradAccumulator::new(&[layer.weight.clone(), layer.bias.clone().unwrap()]);
        b.timed(&format!("{name} bwd+keep"), || {
            let y = layer.forward(&x).unwrap();
            let t = Instant::now();
            acc.zero();
            acc.add_owned(y.backward_with(&g).unwrap()).unwrap();
            t.elapsed()
        });
    }
}

fn finished_model(b: &Bench, rng: &mut Rng) {
    for (tag, arch, convs) in [("folo-n", "n", FOLO_N), ("folo2-l", "l", FOLO_L)] {
        if !["fuse", "export f16", "lut pack"].iter().any(|n| b.on(&format!("{tag} {n}"))) {
            continue;
        }
        let tensors = Net::detector(convs, rng).tensors();
        let mut meta =
            Metadata::new(FileKind::Weights, ModelConfig::new(arch, 1).unwrap(), vec!["a".into()], 640)
                .unwrap();
        b.run(&format!("{tag} fuse"), || {
            black_box(fuse_bn_tensors(tensors.clone(), 1e-3).unwrap());
        });
        b.run(&format!("{tag} export f16"), || {
            write_export(&mut std::io::sink(), &meta, tensors.clone(), FloatDType::F16).unwrap();
        });
        let fused = fuse_bn_tensors(tensors.clone(), 1e-3).unwrap();
        (meta.fused, meta.dtype) = (true, FloatDType::F16);
        b.run(&format!("{tag} lut pack"), || {
            black_box(pack_lut1_bytes(&meta, &fused).unwrap());
        });
    }
    for bits in [4u8, 5, 6, 8] {
        let w = Tensor::randn([256, 256, 3, 3], 0.0, 0.02, rng).to_vec::<f32>().unwrap();
        b.run(&format!("lut block {bits} bits [256,256,3,3]"), || {
            black_box(pack_lut1_block(&w, &[256, 256, 3, 3], bits).unwrap());
        });
    }
    for (o, i) in [(256, 256), (384, 1536)] {
        b.run(&format!("orthogonal [{o},{i}]"), || {
            black_box(init::orthogonal([o, i], 1.0, &mut Rng::seed(1)).unwrap());
        });
    }
}

fn main() {
    let ms = std::env::var("FOLO_BENCH_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
    let b = Bench {
        filters: std::env::args().skip(1).filter(|a| !a.starts_with("--")).collect(),
        budget: Duration::from_millis(ms),
    };
    let mut rng = Rng::seed(0);
    println!("folo-nn optim_quant bench, {} rayon threads", rayon::current_num_threads());
    optimizers(&b, "folo-n", &Net::detector(FOLO_N, &mut rng), true, &mut rng);
    optimizers(&b, "vit-s", &Net::vit_s(&mut rng), false, &mut rng);
    layers(&b, &mut rng);
    finished_model(&b, &mut rng);
}
