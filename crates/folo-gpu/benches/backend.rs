//! YOLOv8n-shaped network on the GPU backend vs CPU backend (`cargo bench -p folo-gpu --bench backend`).

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{Device, Result, Tensor, no_grad};

fn mv(t: &Tensor, d: Device, train: bool) -> Tensor {
    let t = t.to_device(d).unwrap().detach();
    if train { t.requires_grad_() } else { t }
}

struct ConvBn {
    w: Tensor,
    gamma: Tensor,
    beta: Tensor,
    bias: Tensor,
    stride: usize,
    pad: usize,
}

impl ConvBn {
    fn new(c1: usize, c2: usize, k: usize, s: usize, rng: &mut Rng) -> Self {
        Self {
            w: Tensor::randn([c2, c1, k, k], 0.0, (2.0 / (c1 * k * k) as f32).sqrt(), rng),
            gamma: Tensor::ones([1, c2, 1, 1]),
            beta: Tensor::zeros([1, c2, 1, 1]),
            bias: Tensor::randn([c2], 0.0, 0.01, rng),
            stride: s,
            pad: k / 2,
        }
    }

    fn to(&self, d: Device, tr: bool) -> Self {
        Self {
            w: mv(&self.w, d, tr),
            gamma: mv(&self.gamma, d, tr),
            beta: mv(&self.beta, d, tr),
            bias: mv(&self.bias, d, tr),
            stride: self.stride,
            pad: self.pad,
        }
    }

    fn params<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        out.extend([&self.w, &self.gamma, &self.beta]);
    }

    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        count_macs(x, &self.w, self.stride);
        if !train {
            return x.conv2d(&self.w, Some(&self.bias), self.stride, self.pad, 1, 1)?.silu();
        }
        let y = x.conv2d(&self.w, None, self.stride, self.pad, 1, 1)?;
        let d = y.sub(&y.mean([0, 2, 3], true)?)?;
        let var = d.square()?.mean([0, 2, 3], true)?;
        d.mul(&var.add_scalar(1e-3)?.rsqrt()?)?.mul(&self.gamma)?.add(&self.beta)?.silu()
    }
}

struct Plain {
    w: Tensor,
    b: Tensor,
}

impl Plain {
    fn new(c1: usize, c2: usize, rng: &mut Rng) -> Self {
        Self { w: Tensor::randn([c2, c1, 1, 1], 0.0, (1.0 / c1 as f32).sqrt(), rng), b: Tensor::zeros([c2]) }
    }
    fn to(&self, d: Device, tr: bool) -> Self {
        Self { w: mv(&self.w, d, tr), b: mv(&self.b, d, tr) }
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        count_macs(x, &self.w, 1);
        x.conv2d(&self.w, Some(&self.b), 1, 0, 1, 1)
    }
}

struct C2f {
    cv1: ConvBn,
    cv2: ConvBn,
    m: Vec<(ConvBn, ConvBn)>,
    shortcut: bool,
}

impl C2f {
    fn new(c1: usize, c2: usize, n: usize, shortcut: bool, rng: &mut Rng) -> Self {
        let c = c2 / 2;
        Self {
            cv1: ConvBn::new(c1, 2 * c, 1, 1, rng),
            cv2: ConvBn::new((2 + n) * c, c2, 1, 1, rng),
            m: (0..n).map(|_| (ConvBn::new(c, c, 3, 1, rng), ConvBn::new(c, c, 3, 1, rng))).collect(),
            shortcut,
        }
    }
    fn to(&self, d: Device, tr: bool) -> Self {
        Self {
            cv1: self.cv1.to(d, tr),
            cv2: self.cv2.to(d, tr),
            m: self.m.iter().map(|(a, b)| (a.to(d, tr), b.to(d, tr))).collect(),
            shortcut: self.shortcut,
        }
    }
    fn params<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        self.cv1.params(out);
        self.cv2.params(out);
        for (a, b) in &self.m {
            a.params(out);
            b.params(out);
        }
    }
    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let mut ys = self.cv1.forward(x, train)?.chunk(2, 1)?;
        for (a, b) in &self.m {
            let last = ys.last().expect("two chunks").clone();
            let z = b.forward(&a.forward(&last, train)?, train)?;
            ys.push(if self.shortcut { z.add(&last)? } else { z });
        }
        self.cv2.forward(&Tensor::cat(&ys, 1)?, train)
    }
}

struct Sppf {
    cv1: ConvBn,
    cv2: ConvBn,
}

impl Sppf {
    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let x = self.cv1.forward(x, train)?;
        let y1 = x.max_pool2d(5, 1, 2)?;
        let y2 = y1.max_pool2d(5, 1, 2)?;
        let y3 = y2.max_pool2d(5, 1, 2)?;
        self.cv2.forward(&Tensor::cat(&[&x, &y1, &y2, &y3], 1)?, train)
    }
}

struct Head {
    reg: (ConvBn, ConvBn, Plain),
    cls: (ConvBn, ConvBn, Plain),
}

impl Head {
    fn new(c: usize, rng: &mut Rng) -> Self {
        let branch = |out, rng: &mut Rng| {
            (ConvBn::new(c, out, 3, 1, rng), ConvBn::new(out, out, 3, 1, rng), Plain::new(out, out, rng))
        };
        Self { reg: branch(64, rng), cls: branch(80, rng) }
    }
    fn to(&self, d: Device, tr: bool) -> Self {
        let t = |b: &(ConvBn, ConvBn, Plain)| (b.0.to(d, tr), b.1.to(d, tr), b.2.to(d, tr));
        Self { reg: t(&self.reg), cls: t(&self.cls) }
    }
    fn params<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        for b in [&self.reg, &self.cls] {
            b.0.params(out);
            b.1.params(out);
            out.extend([&b.2.w, &b.2.b]);
        }
    }
    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let f = |b: &(ConvBn, ConvBn, Plain)| b.2.forward(&b.1.forward(&b.0.forward(x, train)?, train)?);
        Tensor::cat(&[f(&self.reg)?, f(&self.cls)?], 1)
    }
}

struct Net {
    stem: Vec<ConvBn>,
    c2f: Vec<C2f>,
    downs: Vec<ConvBn>,
    sppf: Sppf,
    neck: Vec<C2f>,
    neck_down: Vec<ConvBn>,
    heads: Vec<Head>,
}

impl Net {
    fn new(seed: u64) -> Self {
        let rng = &mut Rng::seed(seed);
        Self {
            stem: vec![ConvBn::new(3, 16, 3, 2, rng), ConvBn::new(16, 32, 3, 2, rng)],
            c2f: vec![
                C2f::new(32, 32, 1, true, rng),
                C2f::new(64, 64, 2, true, rng),
                C2f::new(128, 128, 2, true, rng),
                C2f::new(256, 256, 1, true, rng),
            ],
            downs: vec![
                ConvBn::new(32, 64, 3, 2, rng),
                ConvBn::new(64, 128, 3, 2, rng),
                ConvBn::new(128, 256, 3, 2, rng),
            ],
            sppf: Sppf { cv1: ConvBn::new(256, 128, 1, 1, rng), cv2: ConvBn::new(512, 256, 1, 1, rng) },
            neck: vec![
                C2f::new(384, 128, 1, false, rng),
                C2f::new(192, 64, 1, false, rng),
                C2f::new(192, 128, 1, false, rng),
                C2f::new(384, 256, 1, false, rng),
            ],
            neck_down: vec![ConvBn::new(64, 64, 3, 2, rng), ConvBn::new(128, 128, 3, 2, rng)],
            heads: vec![Head::new(64, rng), Head::new(128, rng), Head::new(256, rng)],
        }
    }

    fn to(&self, d: Device, tr: bool) -> Self {
        Self {
            stem: self.stem.iter().map(|c| c.to(d, tr)).collect(),
            c2f: self.c2f.iter().map(|c| c.to(d, tr)).collect(),
            downs: self.downs.iter().map(|c| c.to(d, tr)).collect(),
            sppf: Sppf { cv1: self.sppf.cv1.to(d, tr), cv2: self.sppf.cv2.to(d, tr) },
            neck: self.neck.iter().map(|c| c.to(d, tr)).collect(),
            neck_down: self.neck_down.iter().map(|c| c.to(d, tr)).collect(),
            heads: self.heads.iter().map(|h| h.to(d, tr)).collect(),
        }
    }

    fn params(&self) -> Vec<&Tensor> {
        let mut p = Vec::new();
        for c in self.stem.iter().chain(&self.downs).chain(&self.neck_down) {
            c.params(&mut p);
        }
        for c in self.c2f.iter().chain(&self.neck) {
            c.params(&mut p);
        }
        self.sppf.cv1.params(&mut p);
        self.sppf.cv2.params(&mut p);
        self.heads.iter().for_each(|h| h.params(&mut p));
        p
    }

    fn forward(&self, x: &Tensor, train: bool) -> Result<Vec<Tensor>> {
        let x = self.stem[1].forward(&self.stem[0].forward(x, train)?, train)?;
        let x = self.c2f[0].forward(&x, train)?;
        let p3 = self.c2f[1].forward(&self.downs[0].forward(&x, train)?, train)?;
        let p4 = self.c2f[2].forward(&self.downs[1].forward(&p3, train)?, train)?;
        let p5 =
            self.sppf.forward(&self.c2f[3].forward(&self.downs[2].forward(&p4, train)?, train)?, train)?;
        let n4 = self.neck[0].forward(&Tensor::cat(&[p5.upsample_nearest2d(2)?, p4], 1)?, train)?;
        let n3 = self.neck[1].forward(&Tensor::cat(&[n4.upsample_nearest2d(2)?, p3], 1)?, train)?;
        let o4 =
            self.neck[2].forward(&Tensor::cat(&[self.neck_down[0].forward(&n3, train)?, n4], 1)?, train)?;
        let o5 =
            self.neck[3].forward(&Tensor::cat(&[self.neck_down[1].forward(&o4, train)?, p5], 1)?, train)?;
        Ok(vec![
            self.heads[0].forward(&n3, train)?,
            self.heads[1].forward(&o4, train)?,
            self.heads[2].forward(&o5, train)?,
        ])
    }

    fn gflops(&self) -> f64 {
        let x = Tensor::zeros([1, 3, 64, 64]);
        let _g = no_grad();
        MACS.with(|m| m.set(0));
        COUNT.with(|c| c.set(true));
        let _ = self.forward(&x, false);
        COUNT.with(|c| c.set(false));
        2.0 * MACS.with(|m| m.get()) as f64 * 100.0 / 1e9
    }
}

thread_local! {
    static MACS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static COUNT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn count_macs(x: &Tensor, w: &Tensor, stride: usize) {
    if COUNT.with(|c| c.get()) {
        let (h, wd) = (x.dims()[2].div_ceil(stride), x.dims()[3].div_ceil(stride));
        MACS.with(|m| m.set(m.get() + (h * wd * w.numel()) as u64));
    }
}

fn time<F: FnMut()>(dev: Device, warmup: usize, iters: usize, mut f: F) -> f64 {
    common::time_ms(warmup, iters, || {
        f();
        folo_core::backend::synchronize(dev).unwrap();
    })
}

fn bench(dev: Device, net: &Net, batch: usize, iters: usize) -> (f64, f64, f64) {
    let x = Tensor::rand_uniform([batch, 3, 640, 640], 0.0, 1.0, &mut Rng::seed(1)).to_device(dev).unwrap();
    let (infer, train) = (net.to(dev, false), net.to(dev, true));
    let warm = if dev.is_gpu() { 10 } else { 1 };
    let t_inf = time(dev, warm, iters, || {
        let _g = no_grad();
        drop(infer.forward(&x, false).unwrap());
    });
    let t_fwd = time(dev, warm, iters, || drop(train.forward(&x, true).unwrap()));
    let params = train.params();
    let t_bwd = time(dev, warm, iters, || {
        let out = train.forward(&x, true).unwrap();
        let loss = out
            .iter()
            .map(|o| o.square().unwrap().mean_all().unwrap())
            .reduce(|a, b| a.add(&b).unwrap())
            .unwrap();
        let g = loss.backward().unwrap();
        assert!(params.iter().all(|p| g.get(p).is_some()));
    });
    (t_inf, t_fwd, t_bwd)
}

fn main() {
    let Some((dev, ctx)) = common::init_dev("backend") else { return };
    println!("adapter: {}", ctx.summary());
    let iters: usize = std::env::var("FOLO_BENCH_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let cpu = std::env::var("FOLO_BENCH_CPU").map(|v| v != "0").unwrap_or(true);
    let net = Net::new(0);
    let nparams: usize = net.params().iter().map(|p| p.numel()).sum();
    println!(
        "yolov8n-shaped net: {:.2} M params (BN gamma/beta included), {:.1} conv GFLOPs per 640x640 image",
        nparams as f64 / 1e6,
        net.gflops()
    );
    {
        let x = Tensor::zeros([1, 3, 640, 640]).to_device(dev).unwrap();
        let (inf, tr) = (net.to(dev, false), net.to(dev, true));
        for (name, f) in [
            ("infer", Box::new(|| drop(inf.forward(&x, false).unwrap())) as Box<dyn Fn()>),
            (
                "train fwd+bwd",
                Box::new(|| {
                    let out = tr.forward(&x, true).unwrap();
                    let l =
                        out.iter().map(|o| o.sum_all().unwrap()).reduce(|a, b| a.add(&b).unwrap()).unwrap();
                    l.backward().unwrap();
                }),
            ),
        ] {
            let _g = (name == "infer").then(no_grad);
            f();
            folo_core::backend::synchronize(dev).unwrap();
            let before = ctx.work_stats();
            f();
            folo_core::backend::synchronize(dev).unwrap();
            let after = ctx.work_stats();
            println!(
                "{name}: {} dispatches, {} submissions per pass",
                after.dispatches - before.dispatches,
                after.submissions - before.submissions
            );
        }
    }
    if std::env::var("FOLO_BENCH_PROFILE").is_ok() {
        let x = Tensor::zeros([1, 3, 640, 640]).to_device(dev).unwrap();
        let inf = net.to(dev, false);
        let _g = no_grad();
        for _ in 0..5 {
            drop(inf.forward(&x, false).unwrap());
            folo_core::backend::synchronize(dev).unwrap();
        }
        for _ in 0..5 {
            let t0 = Instant::now();
            let out = inf.forward(&x, false).unwrap();
            let t1 = t0.elapsed().as_secs_f64() * 1e3;
            ctx.flush();
            let t2 = t0.elapsed().as_secs_f64() * 1e3;
            folo_core::backend::synchronize(dev).unwrap();
            let t3 = t0.elapsed().as_secs_f64() * 1e3;
            drop(out);
            let t4 = Instant::now();
            folo_core::backend::synchronize(dev).unwrap();
            let t5 = t4.elapsed().as_secs_f64() * 1e3;
            println!(
                "encode {t1:.2} ms, flush {t2:.2}, sync {t3:.2}; empty sync {t5:.3} ms; pool {:?}",
                ctx.pool_stats()
            );
        }
    }
    println!("| batch | device | infer (BN folded) ms | train fwd ms | train fwd+bwd ms |");
    println!("|---|---|---|---|---|");
    for batch in [1usize, 16] {
        let (a, b, c) = bench(dev, &net, batch, iters);
        println!("| {batch} | GPU (wgpu) | {a:.2} | {b:.2} | {c:.2} |");
        if cpu {
            let (a, b, c) = bench(Device::Cpu, &net, batch, if batch == 1 { 5 } else { 2 });
            println!("| {batch} | CPU | {a:.1} | {b:.1} | {c:.1} |");
        }
    }
    println!("pool: {:?}", ctx.pool_stats());
}
