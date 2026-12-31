//! [`LoraLinear`] and [`LoraConv2d`].

use folo_nn::lora::{LoraConv2d, LoraLinear, freeze_base};
use folo_nn::optim::StandardGroups;

use super::*;

trait LoraLayer: Layer {
    fn merge(&mut self);
    fn unmerge(&mut self);
}
impl LoraLayer for LoraLinear {
    fn merge(&mut self) {
        self.merge_weights().unwrap();
    }
    fn unmerge(&mut self) {
        self.unmerge_weights().unwrap();
    }
}
impl LoraLayer for LoraConv2d {
    fn merge(&mut self) {
        self.merge_weights().unwrap();
    }
    fn unmerge(&mut self) {
        self.unmerge_weights().unwrap();
    }
}

fn linear(seed: u64) -> Linear {
    Linear::new(6, 5, true, &mut Rng::seed(seed))
}

fn convs() -> Vec<Conv2dConfig> {
    vec![
        Conv2dConfig::new(4, 6, 1),
        Conv2dConfig::new(4, 6, 3).stride(2),
        Conv2dConfig::new(4, 3, 3).padding(2).dilation(2).bias(false),
    ]
}

/// A layer under test, its plain twin and an input.
type Case = (String, Box<dyn LoraLayer>, Box<dyn Layer>, Tensor);

fn cases(cfg: &LoraConfig) -> Vec<Case> {
    let r = &mut Rng::seed(3);
    let mut out: Vec<Case> = Vec::new();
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
fn a_new_adapter_leaves_the_output_as_it_was() {
    for (what, layer, plain, x) in cases(&LoraConfig::new(3).alpha(6.0)) {
        assert_bits_eq(&layer.forward(&x).unwrap(), &plain.forward(&x).unwrap(), &what);
    }
}

#[test]
fn a_starts_kaiming_uniform_and_b_at_zero() {
    let base = Conv2d::new(Conv2dConfig::new(32, 16, 3), &mut Rng::seed(0));
    let layer = LoraConv2d::new(base, &LoraConfig::new(8), &mut Rng::seed(1)).unwrap();
    let (a, b) = layer.factors();
    assert_eq!((a.dims(), b.dims()), ([8, 32, 3, 3].as_slice(), [16, 8, 1, 1].as_slice()));
    assert!(f32s(b).iter().all(|v| *v == 0.0));
    let bound = 1.0 / (32.0f32 * 9.0).sqrt();
    let v = f32s(a);
    assert!(v.iter().all(|v| v.abs() <= bound) && v.iter().any(|v| v.abs() > 0.95 * bound));
    let std = (v.iter().map(|v| v * v).sum::<f32>() / v.len() as f32).sqrt();
    assert!((std - bound / 3f32.sqrt()).abs() < 0.03 * bound, "{std}");
}

#[test]
fn gradients_match_finite_differences_and_the_base_gets_none() {
    for (what, layer, _, x) in cases(&LoraConfig::new(2).alpha(3.0)) {
        let params = layer.named_parameters();
        assert_eq!(params.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["lora_a", "lora_b"]);
        randomize(&params, &mut Rng::seed(7));
        let x = x.requires_grad_();
        let y = layer.forward(&x).unwrap();
        let w = randn(y.dims(), &mut Rng::seed(8));
        let grads = y.mul(&w).unwrap().sum_all().unwrap().backward().unwrap();
        for (name, t) in layer.named_buffers() {
            assert!(!t.requires_grad() && grads.get(&t).is_none(), "{what}: {name} is frozen");
        }
        let loss = || {
            let _g = no_grad();
            weighted_sum(&layer.forward(&x).unwrap(), &w)
        };
        for (name, t) in params.iter().map(|(n, t)| (n.as_str(), t)).chain([("x", &x)]) {
            check_grad(&format!("{what} {name}"), t, grads.get(t).expect(name), &loss);
        }
    }
}

#[test]
fn merging_keeps_the_function_and_unmerging_restores_the_weight() {
    for (what, mut layer, plain, x) in cases(&LoraConfig::new(3).alpha(4.5)) {
        randomize(&layer.named_parameters(), &mut Rng::seed(9));
        let before = layer.forward(&x).unwrap();
        assert!(bits(&before) != bits(&plain.forward(&x).unwrap()), "{what}: the adapter does something");
        layer.merge();
        layer.merge();
        close_tol(&layer.forward(&x).unwrap(), &before, 2e-6, 2e-5, &what);

        // A merged layer is the plain one: same tensors, nothing to train, loads into it.
        let names = |m: &dyn Layer| m.named_tensors().into_iter().map(|t| t.name).collect::<Vec<_>>();
        assert_eq!(names(&*layer as &dyn Layer), names(&*plain), "{what}");
        assert_eq!(layer.num_parameters(), 0);

        layer.unmerge();
        layer.unmerge();
        for (got, want) in layer.named_buffers().iter().zip(plain.named_parameters()) {
            assert_bits_eq(&got.1, &want.1, &format!("{what} {}", want.0));
        }
        assert_bits_eq(&layer.forward(&x).unwrap(), &before, &what);
    }
}

#[test]
fn into_merged_gives_the_plain_layer() {
    let r = &mut Rng::seed(4);
    let layer = LoraConv2d::new(Conv2d::new(convs()[1], r), &LoraConfig::new(2), r).unwrap();
    randomize(&layer.named_parameters(), r);
    let x = randn(&[1, 4, 8, 8], r);
    let want = layer.forward(&x).unwrap();
    let plain: Conv2d = layer.into_merged().unwrap();
    close_tol(&plain.forward(&x).unwrap(), &want, 2e-6, 2e-5, "merged");
}

#[test]
fn half_precision_layers_merge_too() {
    let r = &mut Rng::seed(4);
    let mut layer = LoraLinear::new(linear(1), &LoraConfig::new(2), r).unwrap();
    randomize(&layer.named_parameters(), r);
    layer.to_dtype(folo_core::DType::F16).unwrap();
    let base = bits(&layer.base().weight.to_dtype(folo_core::DType::F32).unwrap());
    layer.merge_weights().unwrap();
    assert!(bits(&layer.base().weight.to_dtype(folo_core::DType::F32).unwrap()) != base);
    layer.unmerge_weights().unwrap();
    assert_eq!(bits(&layer.base().weight.to_dtype(folo_core::DType::F32).unwrap()), base);
}

/// A merged layer does not list its factors, so a conversion of the model cannot reach them. The CPU computes only in
/// `F32`, so `tests/gpu/lora.rs` has the forward in `F16`.
#[test]
fn factors_follow_a_conversion_made_while_merged() {
    use folo_core::DType::{F16, F32};
    let trained = || {
        let cases = cases(&LoraConfig::new(3).alpha(4.5));
        cases.iter().for_each(|c| randomize(&c.1.named_parameters(), &mut Rng::seed(9)));
        cases
    };
    for ((what, mut layer, _, x), (_, mut twin, ..)) in trained().into_iter().zip(trained()) {
        layer.merge();
        layer.to_dtype(F16).unwrap();
        layer.unmerge();
        assert!(layer.named_tensors().iter().all(|t| t.tensor.dtype() == F16), "{what}");
        assert!(layer.named_parameters().iter().all(|(_, t)| t.requires_grad()), "{what}");

        // The same as converting it unmerged.
        twin.to_dtype(F16).unwrap();
        layer.to_dtype(F32).unwrap();
        twin.to_dtype(F32).unwrap();
        assert_bits_eq(&layer.forward(&x).unwrap(), &twin.forward(&x).unwrap(), &what);
    }
}

#[test]
fn a_half_precision_layer_cannot_be_adapted() {
    let r = &mut Rng::seed(4);
    let (mut fc, mut conv) = (linear(1), Conv2d::new(convs()[1], r));
    fc.to_dtype(folo_core::DType::F16).unwrap();
    conv.to_dtype(folo_core::DType::F16).unwrap();
    let cfg = LoraConfig::new(2);
    for e in [LoraLinear::new(fc, &cfg, r).err().unwrap(), LoraConv2d::new(conv, &cfg, r).err().unwrap()] {
        assert!(e.to_string().contains("training needs F32"), "{e}");
    }
}

#[test]
fn dropout_acts_only_in_training_and_keeps_the_mean() {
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
}

#[test]
fn only_factors_reach_the_optimizer() {
    let r = &mut Rng::seed(4);
    let net = Sequential::new()
        .push_named("a", LoraConv2d::new(Conv2d::new(convs()[1], r), &LoraConfig::new(2), r).unwrap())
        .push_named("bn", BatchNorm2d::new(6));
    freeze_base(&net);
    let trained: Vec<String> =
        net.named_tensors().into_iter().filter(|t| t.tensor.requires_grad()).map(|t| t.name).collect();
    assert_eq!(trained, ["a.lora_a", "a.lora_b"]);
    let groups = StandardGroups::from_module(&net);
    assert_eq!(groups.decay.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["a.lora_a", "a.lora_b"]);
}

#[test]
fn grouped_convolutions_are_refused() {
    let r = &mut Rng::seed(4);
    let dw = Conv2d::new(Conv2dConfig::new(8, 8, 3).groups(8), r);
    let e = LoraConv2d::new(dw, &LoraConfig::new(2), r).err().unwrap().to_string();
    assert!(e.contains("one group, got 8"), "{e}");
}
