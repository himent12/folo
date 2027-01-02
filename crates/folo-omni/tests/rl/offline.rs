//! Distilling planner returns and exporting models trained on standardized features.

use super::*;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_world::SymlogTwoHot;

fn learner(q: bool) -> OmniActorCritic {
    let mut rng = Rng::seed(251);
    let cfg = set_fields!(OmniActorCriticConfig::default(); feature_dim = 4, hidden_dim = 12, num_layers = 2, num_critics = 2, action = disc_act(3), twohot = SymlogTwoHot::new(9, 2.0).unwrap(), use_q_critic = q);
    let ac = OmniActorCritic::new(cfg, &mut rng).unwrap();
    perturb_critic_out_weights(ac.active_critics_module(), 0.25, &mut rng);
    perturb_critic_out_weights(ac.active_target_critics_module(), 0.25, &mut rng);
    ac
}

fn samples() -> (Tensor, Tensor, Tensor) {
    (
        t_f32(&[0.1, -1., 4., 0., -1.3, 0.2, 2., 0.1], [2, 4]),
        t_f32(&[0.25, -1.0, 1.5, 0.1, 0.8, 0.2], [2, 3]),
        t_f32(&[0.75, 1.25], [2]),
    )
}

#[test]
fn distillation_grad_check_edge_cases_and_folded_normalization() {
    let ac = learner(true);
    let (x, y, w) = samples();
    let (yg, wg) = (y.clone().requires_grad_(), w.clone().requires_grad_());
    let (actor, critics) = ac.distill_action_values(&x, &yg, 0.25, Some(&wg)).unwrap();
    let log_p = ac.forward_actor(&x).unwrap().discrete_log_probs().unwrap();
    let reference = yg
        .mul_scalar(4.)
        .unwrap()
        .softmax(1)
        .unwrap()
        .mul(&log_p)
        .unwrap()
        .sum(1, false)
        .unwrap()
        .mul(&wg)
        .unwrap()
        .mean_all()
        .unwrap()
        .neg()
        .unwrap();
    close(&actor, &reference, 1e-6, "actor");
    let mut total = 0.;
    for member in ac.forward_q_critic_logits(&x).unwrap() {
        for a in 0..3 {
            let one = ac.gather_action_q_logits(&member, &t_u32(&[a as u32; 2], [2, 1])).unwrap();
            total +=
                f32_vec(&ac.twohot_loss_from_logits(&one, &yg.narrow(1, a, 1).unwrap(), Some(&wg)).unwrap())
                    [0];
        }
    }
    assert!((f32_vec(&critics)[0] - total / 6.).abs() < 1e-5);
    let grads = actor.add(&critics).unwrap().backward().unwrap();
    assert!(
        grads.get(&yg).is_none()
            && grads.get(&wg).is_none()
            && ac
                .actor
                .parameters()
                .iter()
                .chain(ac.critic_parameters().iter())
                .all(|p| grads.get(p).is_some())
            && ac
                .active_target_critics_module()
                .named_tensors()
                .iter()
                .all(|nt| grads.get(&nt.tensor).is_none())
    );
    grad_check_with(
        |inputs| {
            let (a, q) = ac.distill_action_values(&inputs[0], &y, 0.4, Some(&w)).unwrap();
            a.add(&q)
        },
        std::slice::from_ref(&x),
        &GradCheck { eps: 2e-3, atol: 1e-3, rtol: 2e-2, max_checks: 8, seed: 251 },
    )
    .unwrap();

    assert!(
        learner(false).distill_action_values(&x, &y, 1., None).is_err()
            && ac.distill_action_values(&x, &x, 1., None).is_err()
            && ac.distill_action_values(&x, &y, 1., Some(&y)).is_err()
            && ac.distill_action_values(&w, &y, 1., None).is_err()
            && ac.with_folded_input_normalization(&[0.; 3], &[1.; 4]).is_err()
            && ac.with_folded_input_normalization(&[f32::NAN; 4], &[1.; 4]).is_err()
    );
    for v in [0., -1., f32::NAN, f32::INFINITY, f32::from_bits(1)] {
        assert!(
            ac.distill_action_values(&x, &y, v, None).is_err()
                && ac.with_folded_input_normalization(&[0.; 4], &[v; 4]).is_err()
        );
    }

    let scores = t_f32(&[1.0, -1.0, 0.0, -1.0, 0.0, 1.0], [2, 3]);
    close(
        &ac.distill_action_values(&x, &scores.mul_scalar(f32::MAX).unwrap(), f32::MAX, None).unwrap().0,
        &ac.distill_action_values(&x, &scores, 1.0, None).unwrap().0,
        1e-6,
        "scaled",
    );
    let gaps = t_f32(&[0.0, 8., 0., 8., 0., 0.], [2, 3]);
    close(
        &ac.distill_action_values(&x, &gaps.add_scalar(100_000_016.).unwrap(), 1.25, None).unwrap().0,
        &ac.distill_action_values(&x, &gaps, 1.25, None).unwrap().0,
        1e-6,
        "shift",
    );
    assert!(
        f32_vec(&ac.distill_action_values(&x, &Tensor::full([2, 3], 1e35), 1e-6, None).unwrap().0)[0]
            .is_finite()
    );
    let (a0, v0) = ac.distill_action_values(&x, &y, 0.5, Some(&Tensor::zeros([2]))).unwrap();
    assert_eq!((f32_vec(&a0), f32_vec(&v0)), (vec![0.0], vec![0.0]));

    let (mean, std) = ([1., -0.25, 2., 0.5], [0.25, 3., 1.5, 0.75]);
    let z = x.sub(&t_f32(&mean, [1, 4])).unwrap().div(&t_f32(&std, [1, 4])).unwrap();
    let outputs = |m: &OmniActorCritic, inp: &Tensor, q: bool| {
        let mut ys = vec![m.forward_actor(inp).unwrap().discrete_probs().unwrap()];
        if q {
            ys.extend(m.forward_q_critic_logits(inp).unwrap());
            ys.extend(m.forward_target_q_critic_logits(inp).unwrap());
        } else {
            ys.extend(m.forward_critic_logits(inp).unwrap());
            ys.extend(m.forward_target_critic_logits(inp).unwrap());
        }
        ys
    };
    for q in [false, true] {
        let m = learner(q);
        m.eval();
        let before = outputs(&m, &z, q);
        let export = m.with_folded_input_normalization(&mean, &std).unwrap();
        assert_eq!(m.is_training(), export.is_training());
        for ((orig, got), unchanged) in before.iter().zip(&outputs(&export, &x, q)).zip(&outputs(&m, &z, q)) {
            assert_close(got, orig, 2e-5, 1e-5, "folded");
            assert_close(unchanged, orig, 0., 0., "source");
        }
    }

    let _ng = no_grad();
    for nt in ac.actor.named_tensors() {
        if nt.tensor.dims() == [12, 4] {
            nt.tensor.copy_from(&Tensor::full([12, 4], 1.0)).unwrap();
        } else if nt.name.ends_with(".bias") && nt.tensor.dims() == [12] {
            nt.tensor.copy_from(&Tensor::full([12], 0.001)).unwrap();
        }
    }
    assert!(
        ac.with_folded_input_normalization(&[1., 0., 0., 0.], &[1e-5, 1., 1., 1.])
            .is_err_and(|e| e.to_string().contains("loses precision"))
    );
}

#[test]
fn gpu_matches_cpu_for_weighted_distillation() {
    let Some(device) = gpu() else { return };
    let (x, y, w) = samples();
    let mut ac = learner(true);
    let run = |model: &OmniActorCritic, dev: Device| {
        let x = x.to_device(dev).unwrap().detach().requires_grad_();
        let (a, q) = model
            .distill_action_values(&x, &y.to_device(dev).unwrap(), 0.3, Some(&w.to_device(dev).unwrap()))
            .unwrap();
        let grads = a.add(&q).unwrap().backward().unwrap();
        [a, q, grads.get(&x).unwrap().clone()]
    };
    let reference = run(&ac, Device::Cpu);
    ac.to_device(device).unwrap();
    for (u, v) in run(&ac, device).iter().zip(&reference) {
        assert_close(u, v, 2e-4, 2e-4, "GPU distillation");
    }
}
