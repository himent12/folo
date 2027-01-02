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

struct ConvBn {
    t: [Tensor; 4], // [w, gamma, beta, bias]
    s: usize,
    p: usize,
}

impl ConvBn {
    fn new(c1: usize, c2: usize, k: usize, s: usize, rng: &mut Rng) -> Self {
        Self {
            t: [
                Tensor::randn([c2, c1, k, k], 0.0, (2.0 / (c1 * k * k) as f32).sqrt(), rng),
                Tensor::ones([1, c2, 1, 1]),
                Tensor::zeros([1, c2, 1, 1]),
                Tensor::randn([c2], 0.0, 0.01, rng),
            ],
            s,
            p: k / 2,
        }
    }
    fn to(&self, d: Device, tr: bool) -> Self {
        Self { t: self.t.each_ref().map(|x| mv(x, d, tr)), s: self.s, p: self.p }
    }
    fn params<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        out.extend(&self.t[..3]);
    }
    fn fwd(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let [w, g, b, bias] = &self.t;
        count_macs(x, w, self.s);
        if !train {
            return x.conv2d(w, Some(bias), self.s, self.p, 1, 1)?.silu();
        }
        let y = x.conv2d(w, None, self.s, self.p, 1, 1)?;
        let d = y.sub(&y.mean([0, 2, 3], true)?)?;
        let var = d.square()?.mean([0, 2, 3], true)?;
        d.mul(&var.add_scalar(1e-3)?.rsqrt()?)?.mul(g)?.add(b)?.silu()
    }
}

struct C2f {
    cv: [ConvBn; 2],
    m: Vec<[ConvBn; 2]>,
    shortcut: bool,
}

impl C2f {
    fn new(c1: usize, c2: usize, n: usize, shortcut: bool, rng: &mut Rng) -> Self {
        let c = c2 / 2;
        Self {
            cv: [ConvBn::new(c1, 2 * c, 1, 1, rng), ConvBn::new((2 + n) * c, c2, 1, 1, rng)],
            m: (0..n).map(|_| [ConvBn::new(c, c, 3, 1, rng), ConvBn::new(c, c, 3, 1, rng)]).collect(),
            shortcut,
        }
    }
    fn to(&self, d: Device, tr: bool) -> Self {
        Self {
            cv: self.cv.each_ref().map(|c| c.to(d, tr)),
            m: self.m.iter().map(|p| p.each_ref().map(|c| c.to(d, tr))).collect(),
            shortcut: self.shortcut,
        }
    }
    fn params<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        self.cv.iter().chain(self.m.iter().flatten()).for_each(|c| c.params(out));
    }
    fn fwd(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let mut ys = self.cv[0].fwd(x, train)?.chunk(2, 1)?;
        for [a, b] in &self.m {
            let last = ys.last().expect("two chunks").clone();
            let z = b.fwd(&a.fwd(&last, train)?, train)?;
            ys.push(if self.shortcut { z.add(&last)? } else { z });
        }
        self.cv[1].fwd(&Tensor::cat(&ys, 1)?, train)
    }
}

struct Head([([ConvBn; 2], [Tensor; 2]); 2]);

impl Head {
    fn new(c: usize, rng: &mut Rng) -> Self {
        Self([64, 80].map(|o| {
            (
                [ConvBn::new(c, o, 3, 1, rng), ConvBn::new(o, o, 3, 1, rng)],
                [Tensor::randn([o, o, 1, 1], 0.0, (1.0 / o as f32).sqrt(), rng), Tensor::zeros([o])],
            )
        }))
    }
    fn to(&self, d: Device, tr: bool) -> Self {
        Self(
            self.0
                .each_ref()
                .map(|(cs, wb)| (cs.each_ref().map(|c| c.to(d, tr)), wb.each_ref().map(|t| mv(t, d, tr)))),
        )
    }
    fn params<'a>(&'a self, out: &mut Vec<&'a Tensor>) {
        for (cs, wb) in &self.0 {
            cs.iter().for_each(|c| c.params(out));
            out.extend(wb);
        }
    }
    fn fwd(&self, x: &Tensor, train: bool) -> Result<Tensor> {
        let outs: Vec<_> = self
            .0
            .iter()
            .map(|([c0, c1], [w, b])| {
                let h = c1.fwd(&c0.fwd(x, train)?, train)?;
                count_macs(&h, w, 1);
                h.conv2d(w, Some(b), 1, 0, 1, 1)
            })
            .collect::<Result<_>>()?;
        Tensor::cat(&outs, 1)
    }
}

struct Net {
    convs: [ConvBn; 9], // stem[0..2], downs[2..5], sppf[5..7], neck_down[7..9]
    c2fs: [C2f; 8],     // backbone[0..4], neck[4..8]
    heads: [Head; 3],
}

impl Net {
    fn new(seed: u64) -> Self {
        let r = &mut Rng::seed(seed);
        let cspecs = [
            (3, 16, 3, 2),
            (16, 32, 3, 2),
            (32, 64, 3, 2),
            (64, 128, 3, 2),
            (128, 256, 3, 2),
            (256, 128, 1, 1),
            (512, 256, 1, 1),
            (64, 64, 3, 2),
            (128, 128, 3, 2),
        ];
        let fspecs = [
            (32, 32, 1, true),
            (64, 64, 2, true),
            (128, 128, 2, true),
            (256, 256, 1, true),
            (384, 128, 1, false),
            (192, 64, 1, false),
            (192, 128, 1, false),
            (384, 256, 1, false),
        ];
        Self {
            convs: cspecs.map(|(a, b, k, s)| ConvBn::new(a, b, k, s, r)),
            c2fs: fspecs.map(|(a, b, n, sc)| C2f::new(a, b, n, sc, r)),
            heads: [64, 128, 256].map(|c| Head::new(c, r)),
        }
    }
    fn to(&self, d: Device, tr: bool) -> Self {
        Self {
            convs: self.convs.each_ref().map(|c| c.to(d, tr)),
            c2fs: self.c2fs.each_ref().map(|c| c.to(d, tr)),
            heads: self.heads.each_ref().map(|h| h.to(d, tr)),
        }
    }
    fn params(&self) -> Vec<&Tensor> {
        let mut p = Vec::new();
        self.convs.iter().for_each(|c| c.params(&mut p));
        self.c2fs.iter().for_each(|c| c.params(&mut p));
        self.heads.iter().for_each(|h| h.params(&mut p));
        p
    }
    fn forward(&self, x: &Tensor, tr: bool) -> Result<Vec<Tensor>> {
        let (cv, f) = (&self.convs, &self.c2fs);
        let x = f[0].fwd(&cv[1].fwd(&cv[0].fwd(x, tr)?, tr)?, tr)?;
        let p3 = f[1].fwd(&cv[2].fwd(&x, tr)?, tr)?;
        let p4 = f[2].fwd(&cv[3].fwd(&p3, tr)?, tr)?;
        let s0 = cv[5].fwd(&f[3].fwd(&cv[4].fwd(&p4, tr)?, tr)?, tr)?;
        let y1 = s0.max_pool2d(5, 1, 2)?;
        let y2 = y1.max_pool2d(5, 1, 2)?;
        let y3 = y2.max_pool2d(5, 1, 2)?;
        let p5 = cv[6].fwd(&Tensor::cat(&[&s0, &y1, &y2, &y3], 1)?, tr)?;
        let n4 = f[4].fwd(&Tensor::cat(&[p5.upsample_nearest2d(2)?, p4], 1)?, tr)?;
        let n3 = f[5].fwd(&Tensor::cat(&[n4.upsample_nearest2d(2)?, p3], 1)?, tr)?;
        let o4 = f[6].fwd(&Tensor::cat(&[cv[7].fwd(&n3, tr)?, n4], 1)?, tr)?;
        let o5 = f[7].fwd(&Tensor::cat(&[cv[8].fwd(&o4, tr)?, p5], 1)?, tr)?;
        Ok(vec![self.heads[0].fwd(&n3, tr)?, self.heads[1].fwd(&o4, tr)?, self.heads[2].fwd(&o5, tr)?])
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

fn sum_loss(out: &[Tensor], sq: bool) -> Tensor {
    out.iter()
        .map(|o| if sq { o.square().unwrap().mean_all().unwrap() } else { o.sum_all().unwrap() })
        .reduce(|a, b| a.add(&b).unwrap())
        .unwrap()
}

fn bench(dev: Device, net: &Net, batch: usize, iters: usize) -> (f64, f64, f64) {
    fn run(dev: Device, warm: usize, iters: usize, mut f: impl FnMut()) -> f64 {
        common::time_ms(warm, iters, || {
            f();
            sync(dev);
        })
    }
    let x = Tensor::rand_uniform([batch, 3, 640, 640], 0.0, 1.0, &mut Rng::seed(1)).to_device(dev).unwrap();
    let (infer, train, warm) = (net.to(dev, false), net.to(dev, true), if dev.is_gpu() { 10 } else { 1 });
    let t_inf = run(dev, warm, iters, || {
        let _g = no_grad();
        drop(infer.forward(&x, false).unwrap());
    });
    let t_fwd = run(dev, warm, iters, || drop(train.forward(&x, true).unwrap()));
    let params = train.params();
    let t_bwd = run(dev, warm, iters, || {
        let g = sum_loss(&train.forward(&x, true).unwrap(), true).backward().unwrap();
        assert!(params.iter().all(|p| g.get(p).is_some()));
    });
    (t_inf, t_fwd, t_bwd)
}

fn main() {
    let Some((dev, ctx)) = common::init_dev("backend") else { return };
    let iters = common::env_usize("FOLO_BENCH_ITERS", 20);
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
