//! One CPU training step of a folo-n-sized network: `cargo bench -p folo-nn --bench train_step`.
//!
//! `-- --steps N` runs N timed steps (default 5); `-- --loop` runs forever for a sampling profiler.

use std::borrow::Borrow;
use std::time::{Duration, Instant};

use folo_core::rng::Rng;
use folo_core::{Grads, Tensor};
use folo_nn::optim::{Optimizer, ParamGroup, Sgd};
use folo_nn::{
    Activation, Concat, Conv2d, Conv2dConfig, ConvBnAct, Forward, Layer, MaxPool2d, Module, ModuleList,
    Result, Sequential, Upsample,
};

fn conv(c1: usize, c2: usize, k: usize, s: usize, rng: &mut Rng) -> ConvBnAct {
    ConvBnAct::new(c1, c2, k, s, 1, Activation::Silu, rng)
}
fn dwconv(c: usize, k: usize, rng: &mut Rng) -> ConvBnAct {
    ConvBnAct::new(c, c, k, 1, c, Activation::Silu, rng)
}
fn cat<T: Borrow<Tensor>>(xs: &[T]) -> Result<Tensor> {
    Concat::channels().forward(xs)
}

macro_rules! impl_module {
    ($ty:ty => $($field:ident),+ $(,)?) => {
        impl Module for $ty {
            fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
                $(f(stringify!($field), &self.$field);)+
            }
        }
    };
}

struct Bottleneck {
    cv1: ConvBnAct,
    cv2: ConvBnAct,
}
impl_module!(Bottleneck => cv1, cv2);
impl Bottleneck {
    fn new(c: usize, e: f64, rng: &mut Rng) -> Self {
        let h = (c as f64 * e) as usize;
        Self { cv1: conv(c, h, 3, 1, rng), cv2: conv(h, c, 3, 1, rng) }
    }
}
impl Forward for Bottleneck {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.add(&self.cv2.forward(&self.cv1.forward(x)?)?)?)
    }
}

struct C3k {
    cv1: ConvBnAct,
    cv2: ConvBnAct,
    cv3: ConvBnAct,
    blocks: ModuleList<Bottleneck>,
}
impl_module!(C3k => cv1, cv2, cv3, blocks);
impl C3k {
    fn new(c1: usize, c2: usize, rng: &mut Rng) -> Self {
        let h = c2 / 2;
        Self {
            cv1: conv(c1, h, 1, 1, rng),
            cv2: conv(c1, h, 1, 1, rng),
            cv3: conv(2 * h, c2, 1, 1, rng),
            blocks: ModuleList::new(vec![Bottleneck::new(h, 1.0, rng), Bottleneck::new(h, 1.0, rng)]),
        }
    }
}
impl Forward for C3k {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let a = self.blocks.iter().try_fold(self.cv1.forward(x)?, |a, b| b.forward(&a))?;
        self.cv3.forward(&cat(&[a, self.cv2.forward(x)?])?)
    }
}

struct C3k2 {
    c: usize,
    cv1: ConvBnAct,
    cv2: ConvBnAct,
    block: Box<dyn Layer>,
}
impl Module for C3k2 {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("cv1", &self.cv1);
        f("cv2", &self.cv2);
        f("block", self.block.as_ref());
    }
}
impl C3k2 {
    fn new(c1: usize, c2: usize, c3k: bool, e: f64, rng: &mut Rng) -> Self {
        let c = (c2 as f64 * e) as usize;
        let cv1 = conv(c1, 2 * c, 1, 1, rng);
        let block: Box<dyn Layer> =
            if c3k { Box::new(C3k::new(c, c, rng)) } else { Box::new(Bottleneck::new(c, 0.5, rng)) };
        Self { c, cv1, cv2: conv(3 * c, c2, 1, 1, rng), block }
    }
}
impl Forward for C3k2 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let p = self.cv1.forward(x)?.split_sizes(&[self.c, self.c], 1)?;
        let y2 = self.block.forward(&p[1])?;
        self.cv2.forward(&cat(&[&p[0], &p[1], &y2])?)
    }
}

struct Sppf {
    cv1: ConvBnAct,
    cv2: ConvBnAct,
}
impl_module!(Sppf => cv1, cv2);
impl Sppf {
    fn new(c1: usize, c2: usize, rng: &mut Rng) -> Self {
        Self { cv1: conv(c1, c1 / 2, 1, 1, rng), cv2: conv(2 * c1, c2, 1, 1, rng) }
    }
}
impl Forward for Sppf {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let pool = MaxPool2d::new(5, 1, 2);
        let x = self.cv1.forward(x)?;
        let y1 = pool.forward(&x)?;
        let y2 = pool.forward(&y1)?;
        let y3 = pool.forward(&y2)?;
        self.cv2.forward(&cat(&[x, y1, y2, y3])?)
    }
}

struct HeadLevel {
    bx: Sequential,
    cls: Sequential,
}
impl_module!(HeadLevel => bx, cls);
impl HeadLevel {
    fn new(c: usize, c_box: usize, c_cls: usize, nc: usize, rng: &mut Rng) -> Self {
        Self {
            bx: Sequential::new()
                .push(conv(c, c_box, 3, 1, rng))
                .push(conv(c_box, c_box, 3, 1, rng))
                .push(Conv2d::new(Conv2dConfig::new(c_box, 64, 1), rng)),
            cls: Sequential::new()
                .push(dwconv(c, 3, rng))
                .push(conv(c, c_cls, 1, 1, rng))
                .push(dwconv(c_cls, 3, rng))
                .push(conv(c_cls, c_cls, 1, 1, rng))
                .push(Conv2d::new(Conv2dConfig::new(c_cls, nc, 1), rng)),
        }
    }
}
impl Forward for HeadLevel {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        cat(&[self.bx.forward(x)?, self.cls.forward(x)?])
    }
}

struct Net {
    stem: ConvBnAct,
    down2: ConvBnAct,
    stage2: C3k2,
    down3: ConvBnAct,
    stage3: C3k2,
    down4: ConvBnAct,
    stage4: C3k2,
    down5: ConvBnAct,
    stage5: C3k2,
    sppf: Sppf,
    td4: C3k2,
    out3: C3k2,
    down3n: ConvBnAct,
    out4: C3k2,
    down4n: ConvBnAct,
    out5: C3k2,
    head: ModuleList<HeadLevel>,
}
impl_module!(Net => stem, down2, stage2, down3, stage3, down4, stage4, down5, stage5, sppf, td4, out3, down3n, out4, down4n, out5, head);

impl Net {
    fn new(rng: &mut Rng) -> Self {
        Self {
            stem: conv(3, 16, 3, 2, rng),
            down2: conv(16, 32, 3, 2, rng),
            stage2: C3k2::new(32, 64, false, 0.25, rng),
            down3: conv(64, 64, 3, 2, rng),
            stage3: C3k2::new(64, 128, false, 0.25, rng),
            down4: conv(128, 128, 3, 2, rng),
            stage4: C3k2::new(128, 128, true, 0.5, rng),
            down5: conv(128, 256, 3, 2, rng),
            stage5: C3k2::new(256, 256, true, 0.5, rng),
            sppf: Sppf::new(256, 256, rng),
            td4: C3k2::new(384, 128, false, 0.5, rng),
            out3: C3k2::new(256, 64, false, 0.5, rng),
            down3n: conv(64, 64, 3, 2, rng),
            out4: C3k2::new(192, 128, false, 0.5, rng),
            down4n: conv(128, 128, 3, 2, rng),
            out5: C3k2::new(384, 256, true, 0.5, rng),
            head: ModuleList::new([64, 128, 256].map(|c| HeadLevel::new(c, 64, 80, 80, rng)).into()),
        }
    }

    fn forward(&self, x: &Tensor) -> Result<[Tensor; 3]> {
        let up = Upsample::nearest(2);
        let x = self.stage2.forward(&self.down2.forward(&self.stem.forward(x)?)?)?;
        let p3 = self.stage3.forward(&self.down3.forward(&x)?)?;
        let p4 = self.stage4.forward(&self.down4.forward(&p3)?)?;
        let p5 = self.sppf.forward(&self.stage5.forward(&self.down5.forward(&p4)?)?)?;
        let t4 = self.td4.forward(&cat(&[up.forward(&p5)?, p4])?)?;
        let o3 = self.out3.forward(&cat(&[up.forward(&t4)?, p3])?)?;
        let o4 = self.out4.forward(&cat(&[self.down3n.forward(&o3)?, t4])?)?;
        let o5 = self.out5.forward(&cat(&[self.down4n.forward(&o4)?, p5])?)?;
        Ok([self.head[0].forward(&o3)?, self.head[1].forward(&o4)?, self.head[2].forward(&o5)?])
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let forever = args.iter().any(|a| a == "--loop");
    let steps = args
        .iter()
        .position(|a| a == "--steps")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(5usize);
    let (batch, size, mut rng) = (8, 320, Rng::seed(0));
    let net = Net::new(&mut rng);
    let params = net.named_parameters();
    let numel: usize = params.iter().map(|(_, t)| t.numel()).sum();
    let mut sgd = Sgd::new(vec![
        ParamGroup::new("all", params).lr(1e-3).momentum(0.9).weight_decay(5e-4).nesterov(true),
    ])
    .unwrap();
    let x = Tensor::rand_uniform([batch, 3, size, size], 0.0, 1.0, &mut rng);
    println!(
        "train step: folo-n-like conv stack, {:.2}M parameters, batch {batch}, {size} px, {} rayon threads",
        numel as f64 / 1e6,
        rayon::current_num_threads()
    );

    let mut step = || -> ([Duration; 4], Grads) {
        let t0 = Instant::now();
        let outs = net.forward(&x).unwrap();
        let loss = outs[1..].iter().fold(outs[0].square().unwrap().mean_all().unwrap(), |l, o| {
            l.add(&o.square().unwrap().mean_all().unwrap()).unwrap()
        });
        let t1 = Instant::now();
        let grads = loss.backward().unwrap();
        drop((outs, loss));
        let t2 = Instant::now();
        sgd.step(&grads).unwrap();
        let t3 = Instant::now();
        ([t1 - t0, t2 - t1, t3 - t2, t3 - t0], grads)
    };

    drop(step());
    if forever {
        loop {
            drop(step());
        }
    }
    let mut times: [Vec<Duration>; 4] = Default::default();
    for _ in 0..steps {
        let (ts, grads) = step();
        drop(grads);
        for (slot, dt) in times.iter_mut().zip(ts) {
            slot.push(dt);
        }
    }
    for (name, mut v) in ["forward", "backward", "sgd", "total"].into_iter().zip(times) {
        v.sort();
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        println!("  {name:<9} best {:8.1} ms   median {:8.1} ms", ms(v[0]), ms(v[v.len() / 2]));
    }
}
