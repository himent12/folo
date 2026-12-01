//! Autograd & optimizer steps through a small YOLO-style conv net on GPU vs CPU and finite differences.

use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Device, Result, Tensor};

use super::backend::{assert_close_t, dev, randn};
use super::on_dev;

fn batch_norm(x: &Tensor, gamma: &Tensor, beta: &Tensor) -> Result<Tensor> {
    let d = x.sub(&x.mean([0, 2, 3], true)?)?;
    d.mul(&d.square()?.mean([0, 2, 3], true)?.add_scalar(1e-5)?.rsqrt()?)?.mul(gamma)?.add(beta)
}

fn net(v: &[Tensor], pool: bool) -> Result<Tensor> {
    let y1 = batch_norm(&v[0].conv2d(&v[1], None, 1, 1, 1, 1)?, &v[2], &v[3])?.silu()?;
    let y2 = batch_norm(&y1.conv2d(&v[4], None, 2, 1, 1, 1)?, &v[5], &v[6])?.silu()?;
    let u = if pool { y2.max_pool2d(3, 1, 1)? } else { y2 }.upsample_nearest2d(2)?;
    Tensor::cat(&[&y1, &u], 1)?.conv2d(&v[7], Some(&v[8]), 1, 0, 1, 1)
}

fn params() -> Vec<Tensor> {
    let s = |shape: &[usize], seed, scale, bias| {
        randn(shape, seed).mul_scalar(scale).unwrap().add_scalar(bias).unwrap()
    };
    vec![
        s(&[2, 3, 16, 16], 1, 1.0, 0.0),
        s(&[8, 3, 3, 3], 2, 0.3, 0.0),
        s(&[1, 8, 1, 1], 3, 0.2, 1.0),
        s(&[1, 8, 1, 1], 4, 0.1, 0.0),
        s(&[8, 8, 3, 3], 5, 0.15, 0.0),
        s(&[1, 8, 1, 1], 6, 0.2, 1.0),
        s(&[1, 8, 1, 1], 7, 0.1, 0.0),
        s(&[4, 16, 1, 1], 8, 0.25, 0.0),
        s(&[4], 9, 0.1, 0.0),
    ]
}

#[test]
fn net_gradients_match_cpu() {
    let dev = dev!();
    let run = |d: Device| {
        let leaves: Vec<Tensor> =
            params().into_iter().map(|t| on_dev(t, d).detach().requires_grad_()).collect();
        let out = net(&leaves, true).unwrap();
        let loss = out.square().unwrap().mean_all().unwrap().add(&out.mean_all().unwrap()).unwrap();
        let grads = loss.backward().unwrap();
        (out, loss, leaves.iter().map(|l| grads.get(l).expect("grad").clone()).collect::<Vec<_>>())
    };
    let ((oc, lc, gc), (og, lg, gg)) = (run(Device::Cpu), run(dev));
    assert!(og.device().is_gpu() && lg.device().is_gpu());
    assert_close_t(&og, &oc, 1e-4, 1e-3, "net output");
    assert_close_t(&lg, &lc, 1e-5, 1e-4, "net loss");
    for ((g, c), name) in gg.iter().zip(&gc).zip(["x", "w1", "g1", "b1", "w2", "g2", "b2", "w3", "b3"]) {
        assert!(g.device().is_gpu(), "grad of {name} left GPU");
        assert_close_t(g, c, 1e-4, 1e-3, name);
    }
}

#[test]
fn net_gradients_match_finite_differences() {
    let dev = dev!();
    let opts = GradCheck { eps: 1e-2, atol: 3e-3, rtol: 2e-2, max_checks: 6, seed: 7 };
    let eval = |v: &[Tensor]| -> Result<Tensor> {
        net(&v.iter().map(|t| t.to_device(dev)).collect::<Result<Vec<_>>>()?, false)?.to_device(Device::Cpu)
    };
    grad_check_with(eval, &params(), &opts).unwrap();
}

#[test]
fn optimizer_steps_match_cpu() {
    use folo_nn::optim::{AdamW, Optimizer, ParamGroup, Sgd};
    let dev = dev!();
    let run = |d: Device, adam: bool| -> Vec<Tensor> {
        let p = params();
        let (x, b) = (on_dev(p[0].clone(), d), on_dev(p[8].clone(), d));
        let w = on_dev(p[1].clone(), d).detach().requires_grad_();
        let head = on_dev(randn(&[4, 8, 3, 3], 11), d).detach().requires_grad_();
        let named = vec![("w".into(), w.clone()), ("head".into(), head.clone())];
        let g = ParamGroup::new("decay", named).lr(0.05).momentum(0.9).weight_decay(5e-4);
        let mut opt: Box<dyn Optimizer> = match adam {
            true => Box::new(AdamW::new(vec![g.adam(0.999, 1e-8)]).unwrap()),
            false => Box::new(Sgd::new(vec![g]).unwrap()),
        };
        for _ in 0..3 {
            let y = x.conv2d(&w, None, 1, 1, 1, 1).unwrap().silu().unwrap();
            let loss = y.conv2d(&head, Some(&b), 2, 1, 1, 1).unwrap().square().unwrap().mean_all().unwrap();
            opt.step(&loss.backward().unwrap()).unwrap();
        }
        vec![w, head]
    };
    for adam in [false, true] {
        for (g, c) in run(dev, adam).iter().zip(&run(Device::Cpu, adam)) {
            assert!(g.device().is_gpu());
            assert_close_t(g, c, 1e-5, 1e-5, if adam { "adamw" } else { "sgd" });
        }
    }
}
