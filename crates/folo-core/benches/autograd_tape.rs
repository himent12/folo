//! Host cost of the autograd tape: `cargo bench -p folo-core --bench autograd_tape`.
//!
//! The graphs have the shapes of a DINOv2-S detector step but run on a backend without kernels
//! (`common/null_backend.rs`), so the times are what the CPU spends recording, walking and freeing the graph.
//! `peak` is the device memory the live buffers would need. A name filter follows `--`, e.g. `-- vit`. On a busy
//! machine, compare instructions rather than times: `-- vit --steps N` under `perf stat` for two values of `N`.

mod common;
#[path = "common/null_backend.rs"]
mod null_backend;

use std::hint::black_box;
use std::time::Instant;

use folo_core::{DType, Grads, Result, Tensor, autocast, checkpoint, with_no_grad};
use null_backend::{CountingAlloc, count_allocs, input, leaf, peak_device_bytes};

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

const B: usize = 8;
const N: usize = 1604;
const C: usize = 384;
const H: usize = 6;

/// One Pre-LN transformer block with autocast linears, recorded as separate ops. `folo_nn::Linear` is one node, so
/// a real block has fewer nodes than this one, which is kept as it is to compare tapes on the same graph.
#[derive(Clone)]
struct Block {
    norm: [(Tensor, Tensor); 2],
    lin: [(Tensor, Tensor); 4],
    ls: [Tensor; 2],
}

impl Block {
    fn new() -> Self {
        let lin = |i: usize, o: usize| (leaf(&[o, i]), leaf(&[o]));
        Self {
            norm: [(leaf(&[C]), leaf(&[C])), (leaf(&[C]), leaf(&[C]))],
            lin: [lin(C, 3 * C), lin(C, C), lin(C, 4 * C), lin(4 * C, C)],
            ls: [leaf(&[C]), leaf(&[C])],
        }
    }

    fn params(&self) -> Vec<Tensor> {
        let pairs = self.norm.iter().chain(&self.lin).flat_map(|(w, b)| [w.clone(), b.clone()]);
        pairs.chain(self.ls.iter().cloned()).collect()
    }

    fn linear(&self, i: usize, x: &Tensor) -> Result<Tensor> {
        let (w, b) = &self.lin[i];
        let (o, inp) = w.dims2()?;
        let y = x.reshape([B * N, inp])?.matmul(&w.t()?)?;
        let out = with_no_grad(|| y.add(&b.to_f16_cached()?))?;
        Tensor::custom_op_no_saved("linear_bias", &[&y, b], out, |g| {
            Ok(vec![Some(g.clone()), Some(g.reduce_sum_as([0], false, DType::F32)?)])
        })?
        .reshape([B, N, o])
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let norm = |i: usize, x: &Tensor| x.layer_norm(Some(&self.norm[i].0), Some(&self.norm[i].1), 1e-6);
        let scaled = |i: usize, x: &Tensor, d: Tensor| {
            x.add(&d.to_dtype(DType::F32)?.mul(&self.ls[i].reshape([1, 1, C])?)?)
        };
        let qkv = self.linear(0, &norm(0, x)?)?;
        let head =
            |i: usize| qkv.narrow(2, i * C, C)?.reshape([B, N, H, C / H])?.transpose(1, 2)?.contiguous();
        let y = Tensor::flash_attn_with(&head(0)?, &head(1)?, &head(2)?, 0.125, false, 0, true)?;
        let x = scaled(0, x, self.linear(1, &y.reshape([B, N, C])?)?)?;
        let y = self.linear(3, &self.linear(2, &norm(1, &x)?)?.gelu()?)?;
        scaled(1, &x, y)
    }
}

fn vit(blocks: &[Block], x: &Tensor, ckpt: bool) -> Result<Tensor> {
    let _ac = autocast();
    blocks.iter().try_fold(x.clone(), |x, b| {
        if !ckpt {
            return b.forward(&x);
        }
        let inner = b.clone();
        checkpoint(&[&x], &b.params(), move |xs| inner.forward(&xs[0]))
    })
}

/// Sparse-gather style nodes: one saved index tensor, one input.
fn custom_chain(x: &Tensor, idx: &Tensor, n: usize) -> Result<Tensor> {
    (0..n).try_fold(x.clone(), |x, _| {
        let out = with_no_grad(|| x.add_scalar(1.0))?;
        let i = idx.detach();
        Tensor::custom_op_only_saved("gather", &[&x], &[idx], out, move |g| {
            black_box(&i);
            Ok(vec![Some(g.clone())])
        })
    })
}

/// Shared weights reached from `views` inputs, with residual fan-in: gradient accumulation and slot lookup.
fn multi_view(ws: &[Tensor], xs: &[Tensor]) -> Result<Tensor> {
    let mut total: Option<Tensor> = None;
    for x in xs {
        let y = ws.iter().try_fold(x.clone(), |h, w| h.add(&h.mul(w)?))?.mean_all()?;
        total = Some(match total {
            Some(t) => t.add(&y)?,
            None => y,
        });
    }
    Ok(total.expect("at least one view"))
}

/// Lower quartile of `v`: steadier than the median on a machine that runs other work.
fn quartile(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 4]
}

fn run(name: &str, nodes: usize, consuming: bool, forward: &dyn Fn() -> Result<Tensor>) {
    let (filter, steps) = null_backend::args();
    if filter.is_some_and(|f| !name.contains(&f)) {
        return;
    }
    let back = |loss: Tensor| -> Grads {
        if consuming { loss.backward_consuming().unwrap() } else { loss.backward().unwrap() }
    };
    let step = || drop(black_box(back(forward().unwrap())));
    (0..5).for_each(|_| step());
    let (mut fwd, mut bwd) = (Vec::new(), Vec::new());
    let (start, budget) = (Instant::now(), common::budget(1500));
    while steps.map_or(fwd.len() < 20 || start.elapsed() < budget, |n| fwd.len() < n) {
        let t0 = Instant::now();
        let loss = forward().unwrap();
        let t1 = Instant::now();
        drop(black_box(back(loss)));
        fwd.push((t1 - t0).as_secs_f64() * 1e6);
        bwd.push(t1.elapsed().as_secs_f64() * 1e6);
    }
    let ((allocs, bytes), peak) = (count_allocs(step), peak_device_bytes(step));
    let (f, b) = (quartile(fwd), quartile(bwd));
    println!(
        "{name:<22} {nodes:>5} nodes  forward {f:8.1} us  backward {b:8.1} us  {:6.0} ns/node  {allocs:>6} allocs \
         {:7.0} KiB  peak {:9.1} MiB",
        (f + b) * 1e3 / nodes as f64,
        bytes as f64 / 1024.0,
        peak as f64 / 1048576.0
    );
}

fn main() {
    let blocks: Vec<Block> = (0..12).map(|_| Block::new()).collect();
    let x = input(&[B, N, C]);
    // 45 recorded nodes per block (20 in the linears, which take five ops each here, 12 split the heads, 8 scale and
    // add), and the loss.
    let vit_nodes = 12 * 45 + 2;
    for (suffix, consuming) in [("", false), ("-consuming", true)] {
        run(&format!("vit{suffix}"), vit_nodes, consuming, &|| vit(&blocks, &x, false)?.mean_all());
        run(&format!("vit-ckpt{suffix}"), vit_nodes, consuming, &|| vit(&blocks, &x, true)?.mean_all());
    }

    let (h, idx) = (leaf(&[B, 300, 256]), input(&[B, 300]));
    run("custom-op", 1002, false, &|| custom_chain(&h, &idx, 1000)?.mean_all());

    let ws: Vec<Tensor> = (0..100).map(|_| leaf(&[1, 1, C])).collect();
    let xs: Vec<Tensor> = [1604, 1604, 256, 256].iter().map(|&n| input(&[B, n, C])).collect();
    run("multi-view", 4 * 202 + 3, true, &|| multi_view(&ws, &xs));

    let scalar = leaf(&[1]);
    run("add-chain", 2000, true, &|| (0..2000).try_fold(scalar.clone(), |x, _| x.add_scalar(1.0)));
}
