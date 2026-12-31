use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Tensor, no_grad};

use super::super::{VitBackboneSpec, VitStaBackbone};
use super::*;
use crate::test_util::{assert_all_params_finite_nonzero, assert_tensors_close, f32v};

const OUT: [usize; 4] = [8, 16, 16, 16];

fn tiny_spec() -> VitBackboneSpec {
    VitBackboneSpec {
        name: "custom",
        dim: 16,
        depth: 2,
        heads: 2,
        mlp_ratio: 2,
        window_size: 2,
        global_layers: [1, 0, 0, 0],
        num_global_layers: 1,
        base_grid: 2,
        tap_layers: [0, 0, 1],
        sta_channels: [4, 8, 8],
        ..VitBackboneSpec::VIT_T
    }
}

fn set_gammas(m: &dyn Module, v: f32) {
    let gammas: Vec<_> = m.named_parameters().into_iter().filter(|(n, _)| n.ends_with("gamma")).collect();
    assert!(!gammas.is_empty());
    gammas.iter().for_each(|(_, g)| folo_nn::init::constant_(g, v).unwrap());
}

fn autograd_err(e: Error) -> folo_core::Error {
    folo_core::Error::Autograd(e.to_string())
}

fn outputs(bb: &VitStaBackbone, x: &Tensor) -> [Tensor; 5] {
    let _g = no_grad();
    let (p2, p3, p4, p5, gs) = bb.forward_pyramid(x).unwrap();
    [p2, p3, p4, p5, gs]
}

#[test]
fn rich_blocks_match_finite_differences_and_train_every_parameter() {
    let mut rng = Rng::seed(9);
    let block = RichStaBlock::new(6, &mut Init::new(&mut rng));
    let inject = RichStaInject::new(4, 6, &mut Init::new(&mut rng));
    set_gammas(&block, 0.6);
    set_gammas(&inject, 0.6);
    block.eval();
    inject.eval();
    let x8 = Tensor::randn([2, 6, 5, 4], 0.0, 0.8, &mut rng);
    let x4 = Tensor::randn([2, 4, 10, 8], 0.0, 0.8, &mut rng);
    let probe = Tensor::randn([2, 6, 5, 4], 0.0, 1.0, &mut rng);
    let read = |y: Result<Tensor>| y.map_err(autograd_err)?.mul(&probe)?.mean_all();
    let opts = GradCheck { eps: 5e-3, atol: 2e-3, rtol: 2e-2, max_checks: 32, seed: 3 };
    grad_check_with(|xs| read(block.forward(&xs[0])), std::slice::from_ref(&x8), &opts).unwrap();
    grad_check_with(|xs| read(inject.forward(&xs[0], &xs[1])), &[x4.clone(), x8.clone()], &opts).unwrap();

    let grads = read(block.forward(&x8)).unwrap().backward().unwrap();
    assert_all_params_finite_nonzero(&block, &grads, 0.0);
    let grads = read(inject.forward(&x4, &x8)).unwrap().backward().unwrap();
    assert_all_params_finite_nonzero(&inject, &grads, 0.0);
    // The scale itself matches a central difference as well.
    let gamma = inject.gamma.as_ref().unwrap();
    let base = f32v(gamma);
    let eval = |d: f32| {
        let v: Vec<f32> = base.iter().enumerate().map(|(i, g)| if i == 2 { g + d } else { *g }).collect();
        let _g = no_grad();
        folo_nn::init::copy_(gamma, &Tensor::from_vec(v, [6]).unwrap()).unwrap();
        f32v(&read(inject.forward(&x4, &x8)).unwrap())[0]
    };
    let numeric = (eval(0.05) - eval(-0.05)) / 0.1;
    let analytic = f32v(grads.get(gamma).unwrap())[2];
    assert!((numeric - analytic).abs() < 1e-3 + 2e-2 * analytic.abs(), "{numeric} vs {analytic}");
}

#[test]
fn rich_sta_starts_as_the_plain_backbone_and_folds_its_scales_when_fused() {
    let (spec, x) = (tiny_spec(), Tensor::randn([1, 3, 64, 96], 0.0, 0.5, &mut Rng::seed(4)));
    let mut rng = Rng::seed(21);
    let plain = VitStaBackbone::new(spec, 3, OUT, &mut Init::new(&mut rng)).unwrap();
    let mut rich = VitStaBackbone::new(spec, 3, OUT, &mut Init::new(&mut Rng::seed(21)))
        .unwrap()
        .with_rich_sta(&mut Init::new(&mut rng));
    plain.eval();
    rich.eval();
    let base = outputs(&plain, &x);
    for (k, (a, b)) in base.iter().zip(&outputs(&rich, &x)).enumerate() {
        assert_eq!(f32v(a), f32v(b), "output {k} changes before the first step");
    }

    set_gammas(&rich, 0.4);
    let scaled = outputs(&rich, &x);
    for k in 0..3 {
        assert_ne!(f32v(&base[k]), f32v(&scaled[k]), "pyramid level {k} ignores the refinement");
    }
    rich.fuse_().unwrap();
    assert!(rich.named_parameters().iter().all(|(n, _)| !n.ends_with("gamma")));
    for (k, (a, b)) in scaled.iter().zip(&outputs(&rich, &x)).enumerate() {
        assert_tensors_close(a, b, 1e-4, &format!("fused output {k}"));
    }
    rich.fuse_().unwrap();
}
