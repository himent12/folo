//! Host cost of the training layers: `cargo bench -p folo-nn --bench host_overhead`.
//!
//! Every layer runs forward and backward under autocast on a device backend without kernels, so the times are
//! validation, F16 shadow lookups and graph recording, and the peaks are the device memory its graph pins. A name
//! filter follows `--`, e.g. `-- linear`, and `--steps N` fixes the number of timed steps (see folo-core's
//! `autograd_tape`).

#[path = "../../folo-core/benches/common/null_backend.rs"]
mod null_backend;

use std::hint::black_box;
use std::time::{Duration, Instant};

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, autocast};
use folo_nn::{
    Activation, BatchNorm2d, Conv2d, Conv2dConfig, ConvBnAct, Forward, LayerNorm, Linear, Module, Result,
    impl_module_children,
};
use null_backend::{CountingAlloc, count_allocs, input, null_device, peak_device_bytes};

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

/// Layers per timed graph, so the loss and the walk's setup are a small share.
const DEPTH: usize = 64;

fn on_device<M: Module>(m: M) -> M {
    fn walk(m: &dyn Module) {
        m.visit_tensors(&mut |_, t, _| t.to_device_(null_device()).unwrap());
        m.visit_children(&mut |_, c| walk(c));
    }
    walk(&m);
    m
}

/// Time `depth` applications of `layer` forward and backward, and report the peak device memory of the graph with
/// `backward_consuming` and with the graph kept (`backward`).
fn run(name: &str, x: &Tensor, depth: usize, layer: &dyn Fn(usize, &Tensor) -> Result<Tensor>) {
    let (filter, steps) = null_backend::args();
    if filter.is_some_and(|f| !name.contains(&f)) {
        return;
    }
    let forward = || -> Result<Tensor> {
        let _ac = autocast();
        let y = (0..depth).try_fold(x.clone(), |h, i| layer(i, &h))?;
        Ok(y.to_dtype(DType::F32)?.mean_all()?)
    };
    let step = || drop(black_box(forward().unwrap().backward_consuming().unwrap()));
    (0..20).for_each(|_| step());
    let (mut fwd, mut bwd, start) = (Vec::new(), Vec::new(), Instant::now());
    while steps.map_or(start.elapsed() < Duration::from_millis(1000), |n| fwd.len() < n) {
        let t0 = Instant::now();
        let loss = forward().unwrap();
        let t1 = Instant::now();
        drop(black_box(loss.backward_consuming().unwrap()));
        fwd.push((t1 - t0).as_secs_f64() * 1e9 / depth as f64);
        bwd.push(t1.elapsed().as_secs_f64() * 1e9 / depth as f64);
    }
    // Lower quartile: steadier than the median on a machine that runs other work.
    let quartile = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 4]
    };
    let (f, b) = (quartile(&mut fwd), quartile(&mut bwd));
    let mib = |bytes: usize| bytes as f64 / 1048576.0;
    let (allocs, _) = count_allocs(step);
    let consuming = peak_device_bytes(step);
    let kept = peak_device_bytes(|| drop(black_box(forward().unwrap().backward().unwrap())));
    println!(
        "{name:<13} forward {f:6.0} ns  backward {b:6.0} ns  total {:6.0} ns  {:5.1} allocs per layer   \
         peak {:8.1} MiB consuming {:8.1} MiB kept",
        f + b,
        allocs as f64 / depth as f64,
        mib(consuming),
        mib(kept),
    );
}

/// The Linear, LayerNorm and residual part of a transformer block: `qkv`, `proj`, `fc1`, GELU, `fc2`.
struct Mixer {
    norm: [LayerNorm; 2],
    qkv: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
}
impl_module_children!(Mixer => (each "norm": norm), qkv, proj, fc1, fc2);

impl Mixer {
    fn new(c: usize, rng: &mut Rng) -> Self {
        Self {
            norm: [LayerNorm::new(c).unwrap(), LayerNorm::new(c).unwrap()],
            qkv: Linear::new(c, 3 * c, true, rng),
            proj: Linear::new(c, c, true, rng),
            fc1: Linear::new(c, 4 * c, true, rng),
            fc2: Linear::new(4 * c, c, true, rng),
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let c = x.dims()[2];
        let qkv = self.qkv.forward(&self.norm[0].forward(x)?)?;
        let v = qkv.narrow(2, 2 * c, c)?.contiguous()?;
        let x = x.add(&self.proj.forward(&v)?.to_dtype(DType::F32)?)?;
        let y = self.fc2.forward(&self.fc1.forward(&self.norm[1].forward(&x)?)?.gelu()?)?;
        Ok(x.add(&y.to_dtype(DType::F32)?)?)
    }
}

fn main() {
    let rng = &mut Rng::seed(0);
    let tokens = input(&[8, 1604, 384]).requires_grad_();
    let flat = input(&[8 * 1604, 384]).requires_grad_();
    let map = input(&[8, 128, 80, 80]).requires_grad_();
    let linear = on_device(Linear::new(384, 384, true, rng));
    let conv = on_device(Conv2d::new(Conv2dConfig::new(128, 128, 3), rng));
    let silu = |i: usize, o: usize, k: usize, rng: &mut Rng| {
        on_device(ConvBnAct::new(i, o, k, 1, 1, Activation::Silu, rng))
    };
    let cba = silu(128, 128, 3, rng);
    let csp = [silu(128, 64, 1, rng), silu(64, 64, 3, rng), silu(192, 128, 1, rng)];
    let bn = on_device(BatchNorm2d::new(128));
    let ln = on_device(LayerNorm::new(384).unwrap());
    let mixer = on_device(Mixer::new(384, rng));

    run("linear", &tokens, DEPTH, &|_, x| linear.forward(x));
    run("linear-2d", &flat, DEPTH, &|_, x| linear.forward(x));
    run("layer-norm", &tokens, DEPTH, &|_, x| ln.forward(x));
    run("conv2d", &map, DEPTH, &|_, x| conv.forward(x));
    run("batch-norm", &map, DEPTH, &|_, x| bn.forward(x));
    run("conv-bn-silu", &map, DEPTH, &|_, x| cba.forward(x));
    run("vit-mixer", &tokens, 12, &|_, x| mixer.forward(x));
    // A CSP stage: split, one bottleneck, concatenation, 1x1 fusion.
    run("csp", &map, 12, &|_, x| {
        let a = csp[0].forward(x)?;
        let b = csp[1].forward(&a)?;
        let c = csp[1].forward(&b)?;
        csp[2].forward(&Tensor::cat(&[&a, &b, &c], 1)?)
    });
}
