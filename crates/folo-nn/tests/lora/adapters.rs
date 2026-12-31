//! [`LoraAdapters`] over a plain model.

use folo_nn::lora::{LoraAdapters, LoraConv2d, LoraFile, LoraLinear, LoraPair};
use folo_nn::optim::{GradAccumulator, Optimizer, ParamGroup, Sgd};
use folo_test_support::TestDir;

use super::*;

fn attach(net: &Net, cfg: &LoraConfig) -> Result<LoraAdapters> {
    LoraAdapters::attach(net, cfg, &|p| !p.starts_with("head"), &mut Rng::seed(21))
}

fn layers(l: &LoraAdapters) -> Vec<&str> {
    l.factors().0.iter().map(|p| p.layer.as_str()).collect()
}

#[test]
fn targets_select_layers() {
    let net = Net::new(1, 4);
    let (stem, qkv, proj) = ("backbone.stem.conv", "backbone.attn.qkv.conv", "backbone.attn.proj.conv");
    for (target, want) in [
        (LoraTarget::AttentionQkvProj, vec![qkv, proj]),
        (LoraTarget::AllLinear, vec!["neck.gate.proj"]),
        (LoraTarget::AllConv1x1, vec![qkv, proj]),
        (LoraTarget::BackboneAndNeck, vec![stem, qkv, proj, "neck.gate.proj"]),
        (patterns(&["stem", "neck.*"]), vec![stem, "neck.gate.proj"]),
    ] {
        let l = attach(&net, &LoraConfig::new(2).target(target.clone())).unwrap();
        assert_eq!(layers(&l), want, "{target:?}");
        assert_eq!(l.grouped_layers(), ["backbone.attn.pe.conv"]);
    }
    // The head is not eligible here, so naming it finds nothing.
    let e = attach(&net, &LoraConfig::new(2).target(patterns(&["head"]))).err().unwrap().to_string();
    assert!(e.contains("no layer") && e.contains("head"), "{e}");
    let e = attach(&net, &LoraConfig::new(2).dropout(0.1)).err().unwrap().to_string();
    assert!(e.contains("dropout"), "{e}");
}

#[test]
fn attaching_changes_no_weight() {
    let (net, twin) = (Net::new(1, 4), Net::new(1, 4));
    let l = attach(&net, &LoraConfig::new(2)).unwrap();
    l.write_weights().unwrap();
    for (a, b) in net.named_tensors().iter().zip(twin.named_tensors()) {
        assert_bits_eq(&a.tensor, &b.tensor, &b.name);
    }
}

#[test]
fn projected_gradients_match_finite_differences() {
    let net = Net::new(1, 4);
    freeze_all_but_head(&net);
    let l = attach(&net, &LoraConfig::new(2).alpha(3.0)).unwrap();
    randomize(&l.named_factors(), &mut Rng::seed(22));
    l.write_weights().unwrap();
    let x = randn(&[2, 3, 6, 6], &mut Rng::seed(23));
    let y = net.forward(&x).unwrap();
    let w = randn(y.dims(), &mut Rng::seed(24));
    let mut grads = y.mul(&w).unwrap().sum_all().unwrap().backward().unwrap();
    l.project_grads(&mut grads).unwrap();
    for t in net.named_tensors() {
        assert_eq!(grads.get(&t.tensor).is_some(), t.name.starts_with("head."), "{}", t.name);
    }
    let loss = || {
        let _g = no_grad();
        l.write_weights().unwrap();
        weighted_sum(&net.forward(&x).unwrap(), &w)
    };
    for (name, t) in l.named_factors() {
        check_grad(&name, &t, grads.get(&t).expect(&name), &loss);
    }
}

/// Training through the merged weights is training the LoRA layers.
#[test]
fn a_step_equals_one_of_the_lora_layers() {
    let cfg = LoraConfig::new(2).alpha(4.0);
    let conv = || Conv2d::new(Conv2dConfig::new(3, 5, 3).stride(2), &mut Rng::seed(31));
    let fc = || Linear::new(5, 4, true, &mut Rng::seed(32));
    let plain = Sequential::new().push_named("conv", conv()).push_named("pool", Pool).push_named("fc", fc());
    let target = cfg.clone().target(patterns(&["*"]));
    let adapters = LoraAdapters::attach(&plain, &target, &|_| true, &mut Rng::seed(33)).unwrap();
    for (_, t) in plain.named_parameters().iter().filter(|(n, _)| n.ends_with("bias")) {
        t.set_requires_grad(false);
    }
    let r = &mut Rng::seed(33);
    let layered = Sequential::new()
        .push_named("conv", LoraConv2d::new(conv(), &cfg, r).unwrap())
        .push_named("pool", Pool)
        .push_named("fc", LoraLinear::new(fc(), &cfg, r).unwrap());

    let opt =
        |p: Vec<(String, Tensor)>| Sgd::new(vec![ParamGroup::new("f", p).lr(0.05).momentum(0.9)]).unwrap();
    let (mut oa, mut ob) = (opt(adapters.named_factors()), opt(layered.named_parameters()));
    let (mut aa, mut ab) =
        (GradAccumulator::new(&adapters.parameters()), GradAccumulator::new(&layered.parameters()));
    let data = &mut Rng::seed(34);
    for step in 0..6 {
        let x = randn(&[3, 3, 8, 8], data);
        let loss = |m: &dyn Layer| m.forward(&x).unwrap().square().unwrap().mean_all().unwrap();
        let (la, lb) = (loss(&plain), loss(&layered));
        close_tol(&la, &lb, 1e-6, 1e-4, &format!("loss {step}"));
        let mut g = la.backward().unwrap();
        adapters.project_grads(&mut g).unwrap();
        aa.zero();
        ab.zero();
        aa.add_owned(g).unwrap();
        ab.add_owned(lb.backward().unwrap()).unwrap();
        oa.step(&aa).unwrap();
        ob.step(&ab).unwrap();
        adapters.write_weights().unwrap();
    }
    for ((n, a), (_, b)) in adapters.named_factors().iter().zip(layered.named_parameters()) {
        close_tol(a, &b, 1e-5, 1e-3, n);
        assert!(f32s(a).iter().any(|v| *v != 0.0), "{n} was trained");
    }
}

struct Pool;
impl Module for Pool {}
impl Forward for Pool {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.mean([2, 3], false)?)
    }
}

#[test]
fn averaged_factors_give_the_averaged_model() {
    let (net, avg) = (Net::new(1, 4), Net::new(1, 4));
    let l = attach(&net, &LoraConfig::new(2).alpha(4.0)).unwrap();
    let mut ema = ModelEma::with_params(l.factors().snapshot().unwrap(), l.factors(), 0.5, 1e-9).unwrap();
    randomize(&l.named_factors(), &mut Rng::seed(41));
    ema.update(l.factors()).unwrap();
    l.write_weights_to(ema.module(), &avg).unwrap();
    l.write_weights().unwrap();

    // `B` moved half way from zero and `A` did not move, so the averaged update is half the live one.
    let base = Net::new(1, 4);
    for ((live, avg), base) in net.named_tensors().iter().zip(avg.named_tensors()).zip(base.named_tensors()) {
        let half = live.tensor.add(&base.tensor).unwrap().mul_scalar(0.5).unwrap();
        close_tol(&avg.tensor, &half, 1e-6, 1e-5, &base.name);
    }
}

/// A file lists its tensors by name, which need not be the order of the model.
#[test]
fn factors_in_another_order_reach_their_own_layers() {
    let model = |seed| {
        let r = &mut Rng::seed(seed);
        let mut fc = || Linear::new(4, 4, true, r);
        Sequential::new().push_named("z", fc()).push_named("a", fc())
    };
    let dir = TestDir::new("lora-order");
    let (net, copy) = (model(1), model(2));
    let cfg = LoraConfig::new(2).target(LoraTarget::AllLinear);
    let l = LoraAdapters::attach(&net, &cfg, &|_| true, &mut Rng::seed(3)).unwrap();
    randomize(&l.named_factors(), &mut Rng::seed(4));
    l.write_weights().unwrap();
    let (factors, base) = (l.factors().clone(), Some(l.base_fingerprint(&net).unwrap()));
    let file = LoraFile { config: cfg, factors, trained: Vec::new(), base, model: Default::default() };
    file.save(dir.join("a.folo")).unwrap();
    let factors = LoraFile::open(dir.join("a.folo")).unwrap().factors;
    assert_eq!(factors.0.iter().map(|p| p.layer.as_str()).collect::<Vec<_>>(), ["a", "z"]);
    l.write_weights_to(&factors, &copy).unwrap();
    for (got, want) in copy.named_tensors().iter().zip(net.named_tensors()) {
        if got.name.ends_with("weight") {
            assert_bits_eq(&got.tensor, &want.tensor, &got.name);
        }
    }

    // Factors that do not fit are refused before the first weight changes.
    let weights = || copy.named_tensors().iter().map(|t| bits(&t.tensor)).collect::<Vec<_>>();
    let before = weights();
    let with = |change: &dyn Fn(&mut Vec<LoraPair>)| {
        let mut f = factors.clone();
        change(&mut f.0);
        l.write_weights_to(&f, &copy).unwrap_err().to_string()
    };
    for (want, e) in [
        ("0 different layers", with(&|f| f.clear())),
        ("1 different layers in 2 pairs", with(&|f| f[1] = f[0].clone())),
        ("no factors of the right shape for `z`", with(&|f| f[1].layer = "y".into())),
        ("no factors of the right shape for `z`", with(&|f| f[1].a = f[1].b.clone())),
    ] {
        assert!(e.contains(want), "{want}: {e}");
    }
    let other = Sequential::new().push_named("z", Linear::new(4, 4, true, &mut Rng::seed(1)));
    assert!(l.write_weights_to(&factors, &other).unwrap_err().to_string().contains("no `a.weight`"));
    assert_eq!(weights(), before);
}

#[test]
fn fixed_tensors_stay_out_of_the_average() {
    let (live, start) = (Net::new(2, 4), Net::new(1, 4));
    let mut ema = ModelEma::with_params(Net::new(1, 4), &start, 0.5, 1e-9).unwrap();
    let fixed = |n: &str| n.starts_with("backbone.");
    ema.set_fixed(live.named_tensors().into_iter().map(|t| t.name).filter(|n| fixed(n)).collect());
    ema.update(&live).unwrap();
    assert_eq!(ema.updates(), 1);
    let moved = |a: &Tensor, b: &Tensor| bits(a) != bits(b);
    for (t, s) in ema.module().named_tensors().iter().zip(start.named_tensors()) {
        assert_eq!(moved(&t.tensor, &s.tensor), !fixed(&s.name), "{}", s.name);
    }
}
