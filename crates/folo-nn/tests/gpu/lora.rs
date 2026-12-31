//! LoRA layers and adapters: the GPU computes what the CPU does.

use folo_nn::lora::{LoraAdapters, LoraBaseCheck, LoraConfig, LoraConv2d, LoraFile, LoraLinear, LoraTarget};

use super::*;

fn cfg() -> LoraConfig {
    LoraConfig::new(3).alpha(4.5).target(LoraTarget::CustomPatterns(vec!["*".into()]))
}

fn fill(params: &[(String, Tensor)], seed: u64) {
    let rng = &mut Rng::seed(seed);
    for (_, t) in params {
        init::copy_(t, &to_dev(&Tensor::randn(t.shape(), 0.0, 0.2, rng), t.device())).unwrap();
    }
}

fn conv(seed: u64) -> LoraConv2d {
    let r = &mut Rng::seed(seed);
    LoraConv2d::new(Conv2d::new(Conv2dConfig::new(6, 10, 3).stride(2), r), &cfg(), r).unwrap()
}

fn linear(seed: u64) -> LoraLinear {
    let r = &mut Rng::seed(seed);
    LoraLinear::new(Linear::new(12, 7, true, r), &cfg(), r).unwrap()
}

/// Forward, gradients and merging of a layer against its CPU twin.
fn check<L: Layer>(
    mut mk: impl FnMut() -> L,
    dims: &[usize],
    dev: Device,
    merge: impl Fn(&mut L),
    what: &str,
) {
    let mut on_cpu = mk();
    fill(&on_cpu.named_parameters(), 2);
    let mut on_gpu = common::clone_to_gpu(&on_cpu, mk(), dev);
    let x = Tensor::randn(dims, 0.0, 1.0, &mut Rng::seed(3));
    let (xc, xg) = (x.clone().requires_grad_(), to_gpu_leaf(&x, dev));
    let (yc, yg) = (on_cpu.forward(&xc).unwrap(), on_gpu.forward(&xg).unwrap());
    close(&yg, &yc, 1e-5, 1e-4, what);
    let grads = |y: &Tensor| y.square().unwrap().sum_all().unwrap().backward().unwrap();
    let (gc, gg) = (grads(&yc), grads(&yg));
    close(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), 1e-4, 1e-3, &format!("{what} x"));
    for ((n, c), (_, g)) in on_cpu.named_parameters().iter().zip(on_gpu.named_parameters()) {
        close(gg.get(&g).unwrap(), gc.get(c).unwrap(), 1e-4, 1e-3, &format!("{what} {n}"));
    }
    for (n, b) in on_gpu.named_buffers() {
        assert!(gg.get(&b).is_none(), "{what} {n}");
    }
    merge(&mut on_cpu);
    merge(&mut on_gpu);
    close(&on_gpu.forward(&xg).unwrap(), &yc, 1e-5, 1e-4, &format!("{what} merged"));
    close_named(&on_gpu.named_tensors(), &on_cpu.named_tensors(), dev, 1e-6, 1e-5, what);
}

#[test]
fn layers_match_the_cpu() {
    let dev = gpu!();
    check(|| conv(1), &[2, 6, 9, 9], dev, |l| l.merge_weights().unwrap(), "conv");
    check(|| linear(1), &[2, 5, 12], dev, |l| l.merge_weights().unwrap(), "linear");
}

/// A merged layer does not list its factors, so they have to follow the weight when it is unmerged.
#[test]
fn factors_follow_a_move_and_a_conversion_made_while_merged() {
    let dev = gpu!();
    fn go<L: Layer>(mut l: L, dims: &[usize], dev: Device, merge: fn(&mut L), unmerge: fn(&mut L)) {
        fill(&l.named_parameters(), 2);
        let x = Tensor::randn(dims, 0.0, 1.0, &mut Rng::seed(3));
        let want = l.forward(&x).unwrap();
        merge(&mut l);
        l.to_device(dev).unwrap();
        unmerge(&mut l);
        assert!(l.named_tensors().iter().all(|t| t.tensor.device() == dev));
        close(&l.forward(&to_dev(&x, dev)).unwrap(), &want, 1e-5, 1e-4, "after the move");

        merge(&mut l);
        l.to_dtype(DType::F16).unwrap();
        unmerge(&mut l);
        assert!(l.named_tensors().iter().all(|t| t.tensor.dtype() == DType::F16));
        let half = l.forward(&to_dev(&x, dev).to_dtype(DType::F16).unwrap()).unwrap();
        close(&half.to_dtype(DType::F32).unwrap(), &want, 2e-2, 2e-2, "after the conversion");
    }
    go(conv(1), &[2, 6, 9, 9], dev, |l| l.merge_weights().unwrap(), |l| l.unmerge_weights().unwrap());
    go(linear(1), &[2, 5, 12], dev, |l| l.merge_weights().unwrap(), |l| l.unmerge_weights().unwrap());
}

fn net() -> Sequential {
    let r = &mut Rng::seed(5);
    Sequential::new()
        .push_named("a", ConvBnAct::new(4, 8, 3, 1, 1, Activation::Silu, r))
        .push_named("b", ConvBnAct::new(8, 6, 1, 1, 1, Activation::Silu, r))
        .push_named("head", Conv2d::new(Conv2dConfig::new(6, 3, 1), r))
}

/// One training step through merged weights with frozen BatchNorm, as the trainer runs it.
#[test]
fn a_step_through_merged_weights_matches_the_cpu() {
    let dev = gpu!();
    let x = Tensor::randn([2, 4, 8, 8], 0.0, 1.0, &mut Rng::seed(6));
    let run = |dev: Device| {
        let mut net = net();
        net.to_device(dev).unwrap();
        net.eval();
        for t in net.named_tensors().iter().filter(|t| !t.name.starts_with("head")) {
            t.tensor.set_requires_grad(false);
        }
        let l = LoraAdapters::attach(&net, &cfg(), &|p| !p.starts_with("head"), &mut Rng::seed(7)).unwrap();
        fill(&l.named_factors(), 8);
        l.write_weights().unwrap();
        let y = net.forward(&to_dev(&x, dev)).unwrap();
        let mut g = y.square().unwrap().mean_all().unwrap().backward().unwrap();
        l.project_grads(&mut g).unwrap();
        let grads: Vec<_> =
            l.named_factors().iter().map(|(_, t)| to_dev(g.get(t).unwrap(), Device::Cpu)).collect();
        let mut opt = Sgd::new(vec![ParamGroup::new("f", l.named_factors()).lr(0.1)]).unwrap();
        let mut acc = GradAccumulator::new(&l.parameters());
        acc.add_owned(g).unwrap();
        opt.step(&acc).unwrap();
        l.write_weights().unwrap();
        (net, l, grads)
    };
    let ((nc, lc, gc), (ng, lg, gg)) = (run(Device::Cpu), run(dev));
    for ((c, g), (n, _)) in gc.iter().zip(&gg).zip(lc.named_factors()) {
        close(g, c, 1e-5, 1e-3, &format!("gradient of {n}"));
    }
    close_named(&ng.named_tensors(), &nc.named_tensors(), dev, 1e-5, 1e-4, "model");
    close_named(&lg.named_tensors(), &lc.named_tensors(), dev, 1e-5, 1e-4, "adapters");

    // Frozen weights are the same bits on both devices, so an adapter from one fits the other.
    let base = lg.base_fingerprint(&ng).unwrap();
    assert_eq!(base, lc.base_fingerprint(&nc).unwrap());
    let file = LoraFile {
        config: cfg(),
        factors: lg.factors().clone(),
        trained: lg.trained_tensors(&ng),
        base: Some(base),
        model: Default::default(),
    };
    let fresh = net();
    file.apply(&fresh, LoraBaseCheck::Require).unwrap();
    close_named(&ng.named_tensors(), &fresh.named_tensors(), dev, 1e-6, 1e-5, "rebuilt on the CPU");
}

#[test]
fn an_ema_with_fixed_tensors_moves_only_the_others() {
    let dev = gpu!();
    let (mut live, mut start) = (net(), net());
    live.to_device(dev).unwrap();
    start.to_device(dev).unwrap();
    fill(&live.named_parameters(), 9);
    let mut ema = ModelEma::with_params(net(), &start, 0.5, 1e-9).unwrap();
    ema.set_fixed(
        live.named_tensors().into_iter().map(|t| t.name).filter(|n| !n.starts_with("head")).collect(),
    );
    ema.update(&live).unwrap();
    for (t, s) in ema.module().named_tensors().iter().zip(start.named_tensors()) {
        let moved = f32s(&t.tensor) != f32s(&s.tensor);
        assert_eq!(moved, s.name.starts_with("head"), "{}", s.name);
    }
}
