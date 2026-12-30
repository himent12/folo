//! Host cost of graphs made of many small ops: `cargo bench -p folo-core --bench small_ops`.
//!
//! Each case runs on two devices. `null` has no kernels (`common/null_backend.rs`), so its time is dispatch, metadata
//! and tape. `cpu` computes real values on tensors small enough that the kernels do not hide the rest, and prints a
//! hash of the bits of the loss and of every gradient, which two builds must agree on. A name filter follows `--`,
//! e.g. `-- cpu/rl`; `--steps N` times `N` steps instead of a time budget.

mod common;
#[path = "common/null_backend.rs"]
mod null_backend;

use std::hint::black_box;
use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Grads, Result, Tensor, with_no_grad};
use null_backend::{CountingAlloc, count_allocs, null_device};

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

/// Seeded tensors on one device.
struct Ctx {
    dev: Device,
    rng: Rng,
    params: Vec<Tensor>,
}

impl Ctx {
    fn new(dev: Device) -> Self {
        Self { dev, rng: Rng::seed(7), params: Vec::new() }
    }

    fn input(&mut self, shape: &[usize]) -> Tensor {
        Tensor::randn(shape, 0.0, 1.0, &mut self.rng).to_device(self.dev).expect("input")
    }

    fn param(&mut self, shape: &[usize]) -> Tensor {
        let p = Tensor::randn(shape, 0.0, 0.2, &mut self.rng).to_device(self.dev).expect("param");
        self.params.push(p.requires_grad_());
        self.params.last().expect("just pushed").clone()
    }

    fn index(&self, n: usize, k: usize) -> Tensor {
        let v: Vec<i64> = (0..n).map(|i| (i * 7 % k) as i64).collect();
        Tensor::from_vec(v, [n, 1]).and_then(|t| t.to_device(self.dev)).expect("index")
    }
}

struct Linear(Tensor, Tensor);

impl Linear {
    fn new(c: &mut Ctx, i: usize, o: usize) -> Self {
        Self(c.param(&[i, o]), c.param(&[o]))
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.matmul(&self.0)?.add(&self.1)
    }
}

/// `Linear -> LayerNorm -> SiLU` trunk with a linear head, as in the actor and critic networks.
struct Mlp {
    hidden: Vec<(Linear, Tensor, Tensor)>,
    head: Linear,
}

impl Mlp {
    fn new(c: &mut Ctx, i: usize, h: usize, o: usize, layers: usize) -> Self {
        let hidden = (0..layers)
            .map(|l| (Linear::new(c, if l == 0 { i } else { h }, h), c.param(&[h]), c.param(&[h])))
            .collect();
        Self { hidden, head: Linear::new(c, h, o) }
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.hidden.iter().try_fold(x.clone(), |h, (lin, w, b)| {
            lin.forward(&h)?.layer_norm(Some(w), Some(b), 1e-5)?.silu()
        })?;
        self.head.forward(&h)
    }
}

const BATCH: usize = 16;
const FEAT: usize = 32;
const ACTIONS: usize = 8;
const BINS: usize = 15;
const HORIZON: usize = 15;

/// Imagination actor-critic update: a gated recurrent rollout, then the clipped expected-Q actor loss with entropy
/// and the two-hot critic losses at every imagined step.
struct Rl {
    gate: Linear,
    cand: Linear,
    actor: Mlp,
    critics: Vec<Mlp>,
    start: Tensor,
    noise: Vec<Tensor>,
    target: Tensor,
    bins: Tensor,
    taken: Tensor,
    zero: Tensor,
}

impl Rl {
    fn new(c: &mut Ctx) -> Self {
        Self {
            gate: Linear::new(c, FEAT + ACTIONS, 2 * FEAT),
            cand: Linear::new(c, FEAT + ACTIONS, FEAT),
            actor: Mlp::new(c, FEAT, FEAT, ACTIONS, 2),
            critics: (0..2).map(|_| Mlp::new(c, FEAT, FEAT, BINS, 2)).collect(),
            start: c.input(&[BATCH, FEAT]),
            noise: (0..HORIZON).map(|_| c.input(&[BATCH, ACTIONS])).collect(),
            target: c.input(&[BATCH, 1]),
            bins: c.input(&[1, BINS]),
            taken: c.index(BATCH, ACTIONS),
            zero: Tensor::zeros_with([1, 1], DType::F32, c.dev).expect("zero"),
        }
    }

    fn cell(&self, h: &Tensor, a: &Tensor) -> Result<Tensor> {
        let x = Tensor::cat(&[h, a], 1)?;
        let gates = self.gate.forward(&x)?.sigmoid()?;
        let (update, reset) = (gates.narrow(1, 0, FEAT)?, gates.narrow(1, FEAT, FEAT)?);
        let cand = self.cand.forward(&Tensor::cat(&[&h.mul(&reset)?, a], 1)?)?.tanh()?;
        h.mul(&update.rsub_scalar(1.0)?)?.add(&cand.mul(&update)?)
    }

    fn actor_loss(&self, probs: &Tensor, q: &Tensor) -> Result<Tensor> {
        let logp = probs.log()?;
        let safe = probs.eq_scalar(0.0)?.where_cond(&self.zero, &logp)?;
        let entropy = probs.mul(&safe)?.sum(1, false)?.neg()?;
        let (old, q) = (probs.detach(), q.detach());
        let adv = q.sub(&old.mul(&q)?.sum(1, true)?)?.div_scalar(1.5)?;
        let adv = adv.div(&adv.square()?.mean_all()?.sqrt()?.maximum_scalar(0.1)?)?.detach();
        let clipped = old.add(&probs.sub(&old)?.clamp(-0.2, 0.2)?)?;
        let gain = probs.mul(&adv)?.minimum(&clipped.mul(&adv)?)?.sum(1, false)?;
        let picked = logp.gather(1, &self.taken)?.reshape([BATCH])?.mul_scalar(0.05)?;
        gain.add(&picked)?.neg()?.sub(&entropy.mul_scalar(3e-3)?)?.mean_all()
    }

    fn critic_loss(&self, logits: &Tensor) -> Result<Tensor> {
        let w = self.target.sub(&self.bins)?.abs()?.rsub_scalar(1.0)?.clamp(0.0, 1.0)?;
        let logp = logits.log_softmax(1)?;
        let safe = w.eq_scalar(0.0)?.where_cond(&self.zero, &logp)?;
        w.mul(&safe)?.sum(1, false)?.neg()?.mean_all()
    }

    fn loss(&self) -> Result<Tensor> {
        let (mut h, mut losses) = (self.start.clone(), Vec::with_capacity(3 * HORIZON));
        for noise in &self.noise {
            let logits = self.actor.forward(&h)?;
            let probs = logits.softmax(1)?.mul_scalar(0.99)?.add_scalar(0.01 / ACTIONS as f32)?;
            losses.push(self.actor_loss(&probs, noise)?);
            for critic in &self.critics {
                losses.push(self.critic_loss(&critic.forward(&h)?)?);
            }
            h = self.cell(&h, &probs.add(&noise.mul_scalar(0.1)?)?)?;
        }
        let n = losses.len() as f32;
        let total = losses.iter().skip(1).try_fold(losses[0].clone(), |a, l| a.add(l))?;
        total.div_scalar(n)
    }
}

/// Transformer blocks with adaptive LayerNorm, written with views and elementwise ops as in the world models.
struct Dit {
    blocks: Vec<DitBlock>,
    x: Tensor,
    cond: Tensor,
}
struct DitBlock {
    modulation: Linear,
    qkv: Linear,
    out: Linear,
    ffn: (Linear, Linear),
}

impl Dit {
    const TOKENS: usize = 8;
    const HEADS: usize = 4;

    fn new(c: &mut Ctx) -> Self {
        let block = |c: &mut Ctx| DitBlock {
            modulation: Linear::new(c, FEAT, 6 * FEAT),
            qkv: Linear::new(c, FEAT, 3 * FEAT),
            out: Linear::new(c, FEAT, FEAT),
            ffn: (Linear::new(c, FEAT, 2 * FEAT), Linear::new(c, 2 * FEAT, FEAT)),
        };
        Self {
            blocks: (0..16).map(|_| block(c)).collect(),
            x: c.input(&[2, Self::TOKENS, FEAT]),
            cond: c.input(&[2, FEAT]),
        }
    }

    fn loss(&self) -> Result<Tensor> {
        let (n, hd) = (Self::TOKENS, FEAT / Self::HEADS);
        let modulate = |x: &Tensor, shift: &Tensor, scale: &Tensor| {
            x.layer_norm(None, None, 1e-6)?.mul(&scale.add_scalar(1.0)?)?.add(shift)
        };
        let flat = |lin: &Linear, x: &Tensor| {
            let o = lin.0.dims()[1];
            lin.forward(&x.reshape([2 * n, x.dims()[2]])?)?.reshape([2, n, o])
        };
        let mut x = self.x.clone();
        for b in &self.blocks {
            let m = b.modulation.forward(&self.cond.silu()?)?.unsqueeze(1)?.chunk(6, 2)?;
            let qkv = flat(&b.qkv, &modulate(&x, &m[0], &m[1])?)?;
            let qkv = qkv.reshape([2, n, 3, Self::HEADS, hd])?.permute([2, 0, 3, 1, 4])?;
            let part = |i: usize| qkv.narrow(0, i, 1)?.squeeze(0);
            let (q, k, v) = (part(0)?, part(1)?, part(2)?);
            let att = q.matmul(&k.t()?)?.mul_scalar(1.0 / (hd as f32).sqrt())?.softmax(-1)?;
            let y = att.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape([2, n, FEAT])?;
            x = x.add(&flat(&b.out, &y)?.mul(&m[2])?)?;
            let y = flat(&b.ffn.1, &flat(&b.ffn.0, &modulate(&x, &m[3], &m[4])?)?.gelu()?)?;
            x = x.add(&y.mul(&m[5])?)?;
        }
        x.square()?.mean_all()
    }
}

/// Token bookkeeping: split, reorder, tag and merge pieces of one tensor.
fn views(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let mut x = x.mul(w)?;
    for _ in 0..60 {
        let parts = x.reshape([4, 2, 4, 8])?.permute([1, 0, 2, 3])?.chunk(4, 2)?;
        let merged = Tensor::cat(&[&parts[1], &parts[0], &parts[3], &parts[2]], 2)?;
        let y = merged.transpose(0, 1)?.flatten(1, 2)?;
        x = y.narrow(1, 0, 8)?.unsqueeze(1)?.squeeze(1)?.reshape([4, 64])?;
    }
    x.square()?.sum_all()
}

/// Scalar bookkeeping of many loss terms over shared weights: accumulation and fan-out.
fn terms(ws: &[Tensor], x: &Tensor) -> Result<Tensor> {
    let mut total = ws[0].sum_all()?;
    for i in 0..300 {
        let (a, b) = (&ws[i % ws.len()], &ws[(i * 5 + 1) % ws.len()]);
        let t = a.mul(x)?.sub(b)?.square()?.mean_all()?;
        total = total.add(&t.mul_scalar(0.1 + i as f32 * 1e-3)?)?;
    }
    Ok(total)
}

fn fnv(h: u64, v: &[f32]) -> u64 {
    v.iter().fold(h, |h, x| (h ^ u64::from(x.to_bits())).wrapping_mul(0x100_0000_01b3))
}

/// Hash of the bits of `loss` and of every gradient, in parameter order.
fn bits(params: &[Tensor], loss: &Tensor, grads: &Grads) -> u64 {
    let start = fnv(0xcbf2_9ce4_8422_2325, &loss.to_vec::<f32>().expect("loss"));
    params.iter().filter_map(|p| grads.get(p)).fold(start, |h, g| fnv(h, &g.to_vec::<f32>().expect("grad")))
}

fn quartile(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 4]
}

fn run(name: &str, c: &Ctx, forward: &dyn Fn() -> Result<Tensor>) {
    let device = if c.dev.is_cpu() { "cpu" } else { "null" };
    let (name, (filter, steps)) = (format!("{device}/{name}"), null_backend::args());
    if filter.is_some_and(|f| !name.contains(&f)) {
        return;
    }
    let step = || drop(black_box(forward().unwrap().backward_consuming().unwrap()));
    (0..20).for_each(|_| step());
    let (mut fwd, mut bwd, mut free) = (Vec::new(), Vec::new(), Vec::new());
    let (start, budget) = (Instant::now(), common::budget(600));
    while steps.map_or(fwd.len() < 20 || start.elapsed() < budget, |n| fwd.len() < n) {
        let t0 = Instant::now();
        let loss = forward().unwrap();
        let t1 = Instant::now();
        drop(black_box(loss.backward_consuming().unwrap()));
        let t2 = Instant::now();
        drop(black_box(with_no_grad(forward).unwrap()));
        fwd.push((t1 - t0).as_secs_f64() * 1e6);
        bwd.push((t2 - t1).as_secs_f64() * 1e6);
        free.push(t2.elapsed().as_secs_f64() * 1e6);
    }
    let (allocs, bytes) = count_allocs(step);
    let loss = forward().unwrap();
    let hash = if c.dev.is_cpu() { bits(&c.params, &loss, &loss.backward().unwrap()) } else { 0 };
    println!(
        "{name:<12} forward {:8.1} us  backward {:8.1} us  no_grad {:8.1} us  {allocs:>6} allocs {:6.0} KiB  \
         bits {hash:016x}",
        quartile(fwd),
        quartile(bwd),
        quartile(free),
        bytes as f64 / 1024.0
    );
}

fn main() {
    for dev in [null_device(), Device::Cpu] {
        let mut c = Ctx::new(dev);
        let rl = Rl::new(&mut c);
        run("rl", &c, &|| rl.loss());

        let mut c = Ctx::new(dev);
        let dit = Dit::new(&mut c);
        run("dit", &c, &|| dit.loss());

        let mut c = Ctx::new(dev);
        let (x, w) = (c.input(&[4, 64]), c.param(&[4, 64]));
        run("views", &c, &|| views(&x, &w));

        let mut c = Ctx::new(dev);
        let (ws, x) = ((0..12).map(|_| c.param(&[16])).collect::<Vec<_>>(), c.input(&[16]));
        run("terms", &c, &|| terms(&ws, &x));
    }
}
