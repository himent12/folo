//! A weight per class of the classification loss ([`RunTerms::class_weights`]): both CPU implementations against a
//! sum over the classes, their gradients against finite differences, and the GPU kernels against the CPU.

use folo_core::Device;
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};

use super::terms::loss_impl_in_run;
use super::tests::{f32v, grad_vec, img_t, make_asg};
use super::*;
use crate::decode::make_anchors;

const W: [f32; 3] = [0.25, 3.0, 0.0];

fn weights(w: &[f32], dev: Device) -> Tensor {
    Tensor::from_slice(w, [w.len()]).unwrap().to_device(dev).unwrap()
}

fn cls_modes(reg_max: usize) -> [LossConfig; 5] {
    let base = LossConfig { reg_max, box_gain: 0.0, dfl_gain: 0.0, cls_gain: 1.0, ..LossConfig::default() };
    let (vfl, qfl) = (ClsLossKind::Vfl, ClsLossKind::Qfl);
    [
        base,
        LossConfig { mal_gamma: 1.5, ..base },
        LossConfig { cls_loss: vfl, ..base },
        LossConfig { cls_loss: qfl, qfl_beta: 2.0, ..base },
        LossConfig { cls_loss: qfl, qfl_beta: 0.0, ..base },
    ]
}

struct Fixture {
    bx: Tensor,
    cx: Tensor,
    anchors: Anchors,
    asg: BatchAssignment,
}

fn fixture() -> Fixture {
    let anchors = make_anchors(32, 32, &[8], 0.5);
    let (b, nc, a) = (2, 3, anchors.len());
    let mut rng = Rng::seed(5150);
    let fg = [(0, 2, 0, 0.7), (0, 9, 1, 0.9), (1, 5, 2, 0.4), (1, 6, 1, 0.55)];
    let mut asg = make_asg(b, nc, a, &fg, vec![Xyxy::new(4.0, 4.0, 20.0, 20.0); fg.len()]);
    asg.ignore_cls = vec![1, a + 3, (nc + 1) * a + 4];
    Fixture {
        bx: Tensor::rand_uniform([b, 16, a], -1.0, 1.0, &mut rng),
        cx: Tensor::rand_uniform([b, nc, a], -2.5, 2.5, &mut rng),
        anchors,
        asg,
    }
}

impl Fixture {
    fn loss(
        &self,
        cx: &Tensor,
        asg: &BatchAssignment,
        cfg: &LossConfig,
        w: Option<&Tensor>,
        fused: bool,
    ) -> LossOutput {
        let run = RunTerms { class_weights: w, ..RunTerms::default() };
        loss_impl_in_run(&self.bx, cx, &self.anchors, asg, cfg, fused, run).unwrap()
    }
}

#[test]
fn weights_scale_each_class_and_ones_change_nothing() {
    let f = fixture();
    let one_hot = |c: usize| weights(&std::array::from_fn::<f32, 3, _>(|i| f32::from(i == c)), Device::Cpu);
    let no_fg =
        BatchAssignment { ignore_cls: Vec::new(), ..make_asg(2, 3, f.anchors.len(), &[], Vec::new()) };
    for asg in [&f.asg, &no_fg] {
        for cfg in cls_modes(4) {
            for fused in [true, false] {
                let run = |w: Option<&Tensor>| {
                    let leaf = f.cx.detach().requires_grad_();
                    let out = f.loss(&leaf, asg, &cfg, w, fused);
                    (out.total_value, grad_vec(&out.total, &leaf))
                };
                let plain = run(None);
                assert_eq!(plain, run(Some(&weights(&[1.0; 3], Device::Cpu))), "{cfg:?}, {fused}");
                let parts = [0, 1, 2].map(|c| run(Some(&one_hot(c))));
                let (val, grad) = run(Some(&weights(&W, Device::Cpu)));
                let want = parts.iter().zip(W).map(|(p, w)| w * p.0).sum::<f32>();
                assert!((val - want).abs() <= 1e-5 * want, "{cfg:?}, {fused}: {val} vs {want}");
                for (i, g) in grad.iter().enumerate() {
                    let wg = parts.iter().zip(W).map(|(p, w)| w * p.1[i]).sum::<f32>();
                    assert!((g - wg).abs() <= 1e-6 + 1e-5 * wg.abs(), "{cfg:?}, {fused}");
                    if fused {
                        assert_eq!(*g, W[i / f.anchors.len() % 3] * plain.1[i], "{cfg:?}, [{i}]");
                    }
                }
                let ones = parts.iter().map(|p| p.0).sum::<f32>();
                assert!((ones - plain.0).abs() <= 1e-5 * plain.0, "{cfg:?}, {fused}");
            }
        }
    }
}

#[test]
fn weighted_gradients_match_finite_differences() {
    let f = fixture();
    let w = weights(&W, Device::Cpu);
    let opt = GradCheck { eps: 2e-3, atol: 2e-3, rtol: 2e-2, max_checks: 24, seed: 3 };
    for cfg in cls_modes(4) {
        for fused in [true, false] {
            let total = |x: &[Tensor]| Ok(f.loss(&x[0], &f.asg, &cfg, Some(&w), fused).total);
            grad_check_with(total, std::slice::from_ref(&f.cx), &opt).unwrap();
        }
    }
}

#[test]
fn a_wrong_number_of_weights_is_an_error() {
    let f = fixture();
    let run = RunTerms { class_weights: Some(&weights(&[1.0, 2.0], Device::Cpu)), ..RunTerms::default() };
    for fused in [true, false] {
        let err =
            loss_impl_in_run(&f.bx, &f.cx, &f.anchors, &f.asg, &cls_modes(4)[0], fused, run).err().unwrap();
        assert!(err.to_string().contains("one per class"), "{err}");
    }
}

/// The whole loss, assigner included, on a GPU against the CPU. The box losses that only the CPU code has run there as
/// tensor operations on the GPU.
#[test]
fn the_gpu_gives_the_weighted_loss_and_gradient_of_the_cpu() {
    let Some(dev) = crate::test_util::test_gpu() else { return };
    let anchors = make_anchors(64, 64, &[8, 16, 32], 0.5);
    let mut rng = Rng::seed(88);
    let head = |ch, lo, hi, rng: &mut Rng| Tensor::rand_uniform([2, ch, anchors.len()], lo, hi, rng);
    let (bx, cx) = (head(16, 0.0, 2.0, &mut rng), head(3, -3.0, 2.0, &mut rng));
    let targets = [
        img_t(&[[8.0, 8.0, 40.0, 44.0], [30.0, 4.0, 60.0, 28.0]], &[1, 0]),
        img_t(&[[16.0, 12.0, 56.0, 52.0]], &[1]),
    ];
    let mut modes: Vec<LossConfig> = cls_modes(4)
        .into_iter()
        .map(|c| LossConfig { box_gain: 7.5, dfl_gain: 1.5, cls_gain: 0.5, ..c })
        .collect();
    modes.push(LossConfig { box_loss: BoxLossKind::InnerCiou, ..modes[0] });
    for cfg in modes {
        let run = |dev| {
            let leaf = |t: &Tensor| t.to_device(dev).unwrap().detach().requires_grad_();
            let (b, c, w) = (leaf(&bx), leaf(&cx), weights(&W, dev));
            let run = RunTerms { class_weights: Some(&w), ..RunTerms::default() };
            let out = detection_loss_in_run(&b, &c, &anchors, &targets, &cfg, run).unwrap();
            assert!(out.num_fg > 0);
            let grads = out.total.backward().unwrap();
            (out.items, f32v(grads.get(&b).unwrap()), f32v(grads.get(&c).unwrap()))
        };
        let (cpu, gpu) = (run(Device::Cpu), run(dev));
        let near = |x: f32, y: f32| (x - y).abs() <= 2e-5 + 2e-4 * y.abs();
        assert!(near(gpu.0.cls, cpu.0.cls) && near(gpu.0.box_, cpu.0.box_), "{cfg:?}");
        assert!(gpu.1.iter().zip(&cpu.1).chain(gpu.2.iter().zip(&cpu.2)).all(|(g, c)| near(*g, *c)));
    }
}
