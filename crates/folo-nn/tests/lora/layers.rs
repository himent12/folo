//! [`LoraLinear`] and [`LoraConv2d`].

use folo_core::DType::{F16, F32};
use folo_nn::lora::{LoraConv2d, LoraLinear, freeze_base};
use folo_nn::optim::StandardGroups;

use super::*;

trait LoraLayer: Layer {
    fn merge(&mut self);
    fn unmerge(&mut self);
}
macro_rules! impl_lora_layer {
    ($($t:ty),+) => {$(
        impl LoraLayer for $t {
            fn merge(&mut self) { self.merge_weights().unwrap(); }
            fn unmerge(&mut self) { self.unmerge_weights().unwrap(); }
        }
    )+};
}
impl_lora_layer!(LoraLinear, LoraConv2d);

fn linear(seed: u64) -> Linear {
    Linear::new(6, 5, true, &mut Rng::seed(seed))
}

fn convs() -> [Conv2dConfig; 3] {
    [
        Conv2dConfig::new(4, 6, 1),
        Conv2dConfig::new(4, 6, 3).stride(2),
        Conv2dConfig::new(4, 3, 3).padding(2).dilation(2).bias(false),
    ]
}

type LayerCase = (String, Box<dyn LoraLayer>, Box<dyn Layer>, Tensor);

fn cases(cfg: &LoraConfig) -> Vec<LayerCase> {
    let r = &mut Rng::seed(3);
    let mut out: Vec<LayerCase> = Vec::new();
    for dims in [vec![3, 6], vec![2, 4, 6]] {
        let layer = LoraLinear::new(linear(1), cfg, r).unwrap();
        out.push((format!("linear {dims:?}"), Box::new(layer), Box::new(linear(1)), randn(&dims, r)));
    }
    for c in convs() {
        let base = || Conv2d::new(c, &mut Rng::seed(2));
        let layer = LoraConv2d::new(base(), cfg, r).unwrap();
        out.push((format!("{c:?}"), Box::new(layer), Box::new(base()), randn(&[2, 4, 7, 7], r)));
    }
    out
}

#[test]
fn lora_layers_init_grad_merge_and_half() {
    // Init identity + Kaiming uniform A / zero B.
    let base = Conv2d::new(Conv2dConfig::new(32, 16, 3), &mut Rng::seed(0));
    let layer = LoraConv2d::new(base, &LoraConfig::new(8), &mut Rng::seed(1)).unwrap();
    let (a, b) = layer.factors();
    assert_eq!((a.dims(), b.dims()), ([8, 32, 3, 3].as_slice(), [16, 8, 1, 1].as_slice()));
    assert_all_zero(b, "lora_b");
    let (bound, v) = (1.0 / (32.0f32 * 9.0).sqrt(), f32s(a));
    assert!(v.iter().all(|v| v.abs() <= bound) && v.iter().any(|v| v.abs() > 0.95 * bound));
    let std = (v.iter().map(|v| v * v).sum::<f32>() / v.len() as f32).sqrt();
    assert!((std - bound / 3f32.sqrt()).abs() < 0.03 * bound, "{std}");

    // Identity at init, finite-diff grads (base frozen), merge/unmerge idempotence, and F16 conversion while merged.
    let cfg = LoraConfig::new(3).alpha(4.5);
    for ((what, mut layer, plain, x), (_, mut twin, ..)) in cases(&cfg).into_iter().zip(cases(&cfg)) {
        assert_bits_eq(&layer.forward(&x).unwrap(), &plain.forward(&x).unwrap(), &what);
        let params = layer.named_parameters();
        assert_eq!(param_names(&params), ["lora_a", "lora_b"]);
        randomize(&params, &mut Rng::seed(7));
        randomize(&twin.named_parameters(), &mut Rng::seed(7));

        let xg = x.clone().requires_grad_();
        let y = layer.forward(&xg).unwrap();
        let w = randn(y.dims(), &mut Rng::seed(8));
        let grads = weighted_bwd(&y, &w);
        for (name, t) in layer.named_buffers() {
            assert!(!t.requires_grad() && grads.get(&t).is_none(), "{what}: {name}");
        }
        let loss = || no_grad_run(|| weighted_sum(&layer.forward(&xg).unwrap(), &w));
        for (name, t) in params.iter().map(|(n, t)| (n.as_str(), t)).chain([("x", &xg)]) {
            check_grad(&format!("{what} {name}"), t, grads.get(t).expect(name), &loss);
        }

        let before = layer.forward(&x).unwrap();
        assert!(bits(&before) != bits(&plain.forward(&x).unwrap()), "{what}");
        layer.merge();
        layer.merge();
        close_tol(&layer.forward(&x).unwrap(), &before, 2e-6, 2e-5, &what);
        let names = |m: &dyn Layer| m.named_tensors().into_iter().map(|t| t.name).collect::<Vec<_>>();
        assert_eq!((names(&*layer as &dyn Layer), layer.num_parameters()), (names(&*plain), 0), "{what}");
        layer.unmerge();
        layer.unmerge();
        for (got, want) in layer.named_buffers().iter().zip(plain.named_parameters()) {
            assert_bits_eq(&got.1, &want.1, &format!("{what} {}", want.0));
        }
        assert_bits_eq(&layer.forward(&x).unwrap(), &before, &what);

        // Conversion while merged keeps factors aligned with unmerged conversion.
        layer.merge();
        layer.to_dtype(F16).unwrap();
        layer.unmerge();
        assert!(layer.named_tensors().iter().all(|t| t.tensor.dtype() == F16), "{what}");
        assert!(layer.named_parameters().iter().all(|(_, t)| t.requires_grad()), "{what}");
        twin.to_dtype(F16).unwrap();
        layer.to_dtype(F32).unwrap();
        twin.to_dtype(F32).unwrap();
        assert_bits_eq(&layer.forward(&x).unwrap(), &twin.forward(&x).unwrap(), &what);
    }

    // into_merged & F16 merge/unmerge.
    let r = &mut Rng::seed(4);
    let lc = LoraConv2d::new(Conv2d::new(convs()[1], r), &LoraConfig::new(2), r).unwrap();
    randomize(&lc.named_parameters(), r);
    let x = randn(&[1, 4, 8, 8], r);
    let want = lc.forward(&x).unwrap();
    close_tol(&lc.into_merged().unwrap().forward(&x).unwrap(), &want, 2e-6, 2e-5, "merged");

    let mut lf = LoraLinear::new(linear(1), &LoraConfig::new(2), r).unwrap();
    randomize(&lf.named_parameters(), r);
    lf.to_dtype(F16).unwrap();
    let w_bits = |l: &LoraLinear| bits(&l.base().weight.to_dtype(F32).unwrap());
    let base = w_bits(&lf);
    lf.merge_weights().unwrap();
    assert!(w_bits(&lf) != base);
    lf.unmerge_weights().unwrap();
    assert_eq!(w_bits(&lf), base);
}

#[test]
fn lora_layers_dropout_groups_and_errors() {
    let cfg = LoraConfig::new(4).dropout(0.25);
    let layer = LoraLinear::new(linear(1), &cfg, &mut Rng::seed(5)).unwrap();
    randomize(&layer.named_parameters(), &mut Rng::seed(6));
    let x = randn(&[2, 6], &mut Rng::seed(7));
    layer.eval();
    let want = f32s(&layer.forward(&x).unwrap());
    assert_eq!(f32s(&layer.forward(&x).unwrap()), want);
    layer.train();
    let n = 4000;
    let mut mean = vec![0f64; want.len()];
    for _ in 0..n {
        for (m, v) in mean.iter_mut().zip(f32s(&layer.forward(&x).unwrap())) {
            *m += f64::from(v) / f64::from(n);
        }
    }
    let twin = LoraLinear::new(linear(1), &cfg, &mut Rng::seed(5)).unwrap();
    randomize(&twin.named_parameters(), &mut Rng::seed(6));
    assert!(f32s(&twin.forward(&x).unwrap()) != want, "some inputs are dropped");
    for (m, w) in mean.iter().zip(&want) {
        assert!((m - f64::from(*w)).abs() < 0.05, "{m} vs {w}");
    }

    // Only factors reach optimizer; F16 and grouped convs refused.
    let r = &mut Rng::seed(4);
    let net = Sequential::new()
        .push_named("a", LoraConv2d::new(Conv2d::new(convs()[1], r), &LoraConfig::new(2), r).unwrap())
        .push_named("bn", BatchNorm2d::new(6));
    freeze_base(&net);
    let trained: Vec<String> =
        net.named_tensors().into_iter().filter(|t| t.tensor.requires_grad()).map(|t| t.name).collect();
    assert_eq!(trained, ["a.lora_a", "a.lora_b"]);
    assert_eq!(param_names(&StandardGroups::from_module(&net).decay), ["a.lora_a", "a.lora_b"]);

    let (mut fc, mut conv) = (linear(1), Conv2d::new(convs()[1], r));
    fc.to_dtype(F16).unwrap();
    conv.to_dtype(F16).unwrap();
    let c2 = LoraConfig::new(2);
    assert_err_contains(LoraLinear::new(fc, &c2, r), "training needs F32");
    assert_err_contains(LoraConv2d::new(conv, &c2, r), "training needs F32");
    let dw = Conv2d::new(Conv2dConfig::new(8, 8, 3).groups(8), r);
    assert_err_contains(LoraConv2d::new(dw, &c2, r), "one group, got 8");
}
