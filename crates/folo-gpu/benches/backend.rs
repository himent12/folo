//! YOLOv8n-shaped network on the GPU backend vs CPU backend (`cargo bench -p folo-gpu --bench backend`).

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{Device, Result, Tensor, no_grad};

fn mv(t: &Tensor, d: Device, train: bool) -> Tensor {
    let t = t.to_device(d).unwrap().detach();
    if train { t.requires_grad_() } else { t }
}

fn sync(dev: Device) {
    folo_core::backend::synchronize(dev).unwrap();
}

fn sum_loss(out: &[Tensor], sq: bool) -> Tensor {
    out.iter()
        .map(|o| if sq { o.square().unwrap().mean_all().unwrap() } else { o.sum_all().unwrap() })
        .reduce(|a, b| a.add(&b).unwrap())
        .unwrap()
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
        self.m.iter().for_each(|(a, b)| {
            a.params(out);
            b.params(out);
        });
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

struct Head([(ConvBn, ConvBn, Tensor, Tensor); 2]);

impl Head {
    fn new(c: usize, rng: &mut Rng) -> Self {
        Self([64, 80].map(|o| {
            (
                ConvBn::new(c, o, 3, 1, rng),
                ConvBn::new(o, o, 3, 1, rng),
                Tensor::randn([o, o, 1, 1], 0.0, (1.0 / o as f32).sqrt(), rng),
                Tensor::zeros([o]),
            )
        }))
    }
    fn to(&self, d: Device, tr: bool) -> Self {
        Self(self.0.each_ref().map(|(c0, c1, w, b)| (c0.to(d, tr), c1.to(d, tr), mv(w, d, tr), mv(b, d, tr))))
    }
    fn params<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        for (c0, c1, w, b) in &self.0 {
            c0.params(out);
            c1.params(out);
            out.extend([w, b]);
        }
    }
    fn forward(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let mut outs = Vec::with_capacity(2);
        for (c0, c1, w, b) in &self.0 {
            let h = c1.forward(&c0.forward(x, train)?, train)?;
            count_macs(&h, w, 1);
            outs.push(h.conv2d(w, Some(b), 1, 0, 1, 1)?);
        }
        Tensor::cat(&outs, 1)
    }
}

struct Net {
    stem: [ConvBn; 2],
    c2f: [C2f; 4],
    downs: [ConvBn; 3],
    sppf: [ConvBn; 2],
    neck: [C2f; 4],
    neck_down: [ConvBn; 2],
    heads: [Head; 3],
}

impl Net {
    fn new(seed: u64) -> Self {
        let rng = &mut Rng::seed(seed);
        Self {
            stem: [(3, 16), (16, 32)].map(|(a, b)| ConvBn::new(a, b, 3, 2, rng)),
            c2f: [(32, 32, 1), (64, 64, 2), (128, 128, 2), (256, 256, 1)]
                .map(|(a, b, n)| C2f::new(a, b, n, true, rng)),
            downs: [(32, 64), (64, 128), (128, 256)].map(|(a, b)| ConvBn::new(a, b, 3, 2, rng)),
            sppf: [(256, 128), (512, 256)].map(|(a, b)| ConvBn::new(a, b, 1, 1, rng)),
            neck: [(384, 128), (192, 64), (192, 128), (384, 256)].map(|(a, b)| C2f::new(a, b, 1, false, rng)),
            neck_down: [(64, 64), (128, 128)].map(|(a, b)| ConvBn::new(a, b, 3, 2, rng)),
            heads: [64, 128, 256].map(|c| Head::new(c, rng)),
        }
    }

    fn to(&self, d: Device, tr: bool) -> Self {
        Self {
            stem: self.stem.each_ref().map(|c| c.to(d, tr)),
            c2f: self.c2f.each_ref().map(|c| c.to(d, tr)),
            downs: self.downs.each_ref().map(|c| c.to(d, tr)),
            sppf: self.sppf.each_ref().map(|c| c.to(d, tr)),
            neck: self.neck.each_ref().map(|c| c.to(d, tr)),
            neck_down: self.neck_down.each_ref().map(|c| c.to(d, tr)),
            heads: self.heads.each_ref().map(|h| h.to(d, tr)),
        }
    }

    fn params(&self) -> Vec<&Tensor> {
        let mut p = Vec::new();
        self.stem
            .iter()
            .chain(&self.downs)
            .chain(&self.neck_down)
            .chain(&self.sppf)
            .for_each(|c| c.params(&mut p));
        self.c2f.iter().chain(&self.neck).for_each(|c| c.params(&mut p));
        self.heads.iter().for_each(|h| h.params(&mut p));
        p
    }

    fn forward(&self, x: &Tensor, train: bool) -> Result<Vec<Tensor>> {
        let x = self.stem[1].forward(&self.stem[0].forward(x, train)?, train)?;
        let x = self.c2f[0].forward(&x, train)?;
        let p3 = self.c2f[1].forward(&self.downs[0].forward(&x, train)?, train)?;
        let p4 = self.c2f[2].forward(&self.downs[1].forward(&p3, train)?, train)?;
        let s0 =
            self.sppf[0].forward(&self.c2f[3].forward(&self.downs[2].forward(&p4, train)?, train)?, train)?;
        let y1 = s0.max_pool2d(5, 1, 2)?;
        let y2 = y1.max_pool2d(5, 1, 2)?;
        let y3 = y2.max_pool2d(5, 1, 2)?;
        let p5 = self.sppf[1].forward(&Tensor::cat(&[&s0, &y1, &y2, &y3], 1)?, train)?;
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
        let (_g, x) = (no_grad(), Tensor::zeros([1, 3, 64, 64]));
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

fn time(dev: Device, warmup: usize, iters: usize, mut f: impl FnMut()) -> f64 {
    common::time_ms(warmup, iters, || {
        f();
        sync(dev);
    })
}

fn bench(dev: Device, net: &Net, batch: usize, iters: usize) -> (f64, f64, f64) {
    let x = Tensor::rand_uniform([batch, 3, 640, 640], 0.0, 1.0, &mut Rng::seed(1)).to_device(dev).unwrap();
    let (infer, train, warm) = (net.to(dev, false), net.to(dev, true), if dev.is_gpu() { 10 } else { 1 });
    let t_inf = time(dev, warm, iters, || {
        let _g = no_grad();
        drop(infer.forward(&x, false).unwrap());
    });
    let t_fwd = time(dev, warm, iters, || drop(train.forward(&x, true).unwrap()));
    let params = train.params();
    let t_bwd = time(dev, warm, iters, || {
        let g = sum_loss(&train.forward(&x, true).unwrap(), true).backward().unwrap();
        assert!(params.iter().all(|p| g.get(p).is_some()));
    });
    (t_inf, t_fwd, t_bwd)
}

fn main() {
    let Some((dev, ctx)) = common::init_dev("backend") else { return };
    let iters: usize = std::env::var("FOLO_BENCH_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let cpu = std::env::var("FOLO_BENCH_CPU").map(|v| v != "0").unwrap_or(true);
    let net = Net::new(0);
    println!(
        "yolov8n-shaped net: {:.2} M params (BN gamma/beta included), {:.1} conv GFLOPs per 640x640 image",
        net.params().iter().map(|p| p.numel()).sum::<usize>() as f64 / 1e6,
        net.gflops()
    );
    {
        let x = Tensor::zeros([1, 3, 640, 640]).to_device(dev).unwrap();
        let (inf, tr) = (net.to(dev, false), net.to(dev, true));
        for (name, is_inf) in [("infer", true), ("train fwd+bwd", false)] {
            let run = || {
                if is_inf {
                    drop(inf.forward(&x, false).unwrap());
                } else {
                    sum_loss(&tr.forward(&x, true).unwrap(), false).backward().unwrap();
                }
            };
            let _g = is_inf.then(no_grad);
            run();
            sync(dev);
            let before = ctx.work_stats();
            run();
            sync(dev);
            let after = ctx.work_stats();
            println!(
                "{name}: {} dispatches, {} submissions per pass",
                after.dispatches - before.dispatches,
                after.submissions - before.submissions
            );
        }
        drop(tr);
        if common::env_flag("FOLO_BENCH_PROFILE") {
            let _g = no_grad();
            for _ in 0..5 {
                drop(inf.forward(&x, false).unwrap());
                sync(dev);
            }
            for _ in 0..5 {
                let t0 = Instant::now();
                let out = inf.forward(&x, false).unwrap();
                let t1 = t0.elapsed().as_secs_f64() * 1e3;
                ctx.flush();
                let t2 = t0.elapsed().as_secs_f64() * 1e3;
                sync(dev);
                let t3 = t0.elapsed().as_secs_f64() * 1e3;
                drop(out);
                let t4 = Instant::now();
                sync(dev);
                println!(
                    "encode {t1:.2} ms, flush {t2:.2}, sync {t3:.2}; empty sync {:.3} ms; pool {:?}",
                    t4.elapsed().as_secs_f64() * 1e3,
                    ctx.pool_stats()
                );
            }
        }
    }
    println!(
        "| batch | device | infer (BN folded) ms | train fwd ms | train fwd+bwd ms |\n|---|---|---|---|---|"
    );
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
