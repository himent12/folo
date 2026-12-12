//! Distilling planner returns and exporting models trained on standardized features.
use super::{assert_close, gpu};
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{Device, Tensor, no_grad};
use folo_nn::Module;
use folo_omni::{OmniActorCritic, OmniActorCriticConfig};
use folo_world::{SymlogTwoHot, WorldActionConfig};

fn learner(q: bool) -> OmniActorCritic {
    let mut rng = Rng::seed(251);
    let cfg = OmniActorCriticConfig {
        feature_dim: 4,
        hidden_dim: 12,
        num_layers: 2,
        num_critics: 2,
        action: WorldActionConfig::Discrete { num_actions: 3 },
        twohot: SymlogTwoHot::new(9, 2.0).unwrap(),
        use_q_critic: q,
        ..Default::default()
    };
    let ac = OmniActorCritic::new(cfg, &mut rng).unwrap();
    // Distinct nonzero output projections let the tests detect missing or swapped trunks.
    let _ng = no_grad();
    for m in [ac.active_critics_module(), ac.active_target_critics_module()] {
        for nt in m.named_tensors() {
            if nt.name.ends_with(".out.weight") {
                nt.tensor.copy_from(&Tensor::randn(nt.tensor.dims(), 0.0, 0.25, &mut rng)).unwrap();
            }
        }
    }
    ac
}

fn samples() -> (Tensor, Tensor, Tensor) {
    let x = Tensor::from_slice(&[0.1_f32, -1., 4., 0., -1.3, 0.2, 2., 0.1], [2, 4]).unwrap();
    let y = Tensor::from_slice(&[0.25_f32, -1.0, 1.5, 0.1, 0.8, 0.2], [2, 3]).unwrap();
    let w = Tensor::from_slice(&[0.75_f32, 1.25], [2]).unwrap();
    (x, y, w)
}

#[test]
fn complete_table_matches_per_action_cross_entropies_and_detaches_teacher() {
    let ac = learner(true);
    let (x, y, w) = samples();
    let y = y.requires_grad_();
    let w = w.requires_grad_();
    let (actor, critics) = ac.distill_action_values(&x, &y, 0.25, Some(&w)).unwrap();
    let log_p = ac.forward_actor(&x).unwrap().discrete_log_probs().unwrap();
    let reference = y
        .mul_scalar(4.)
        .unwrap()
        .softmax(1)
        .unwrap()
        .mul(&log_p)
        .unwrap()
        .sum(1, false)
        .unwrap()
        .mul(&w)
        .unwrap()
        .mean_all()
        .unwrap()
        .neg()
        .unwrap();
    assert_close(&actor, &reference, 1e-6, 1e-6, "actor");
    let mut total = 0.;
    for member in ac.forward_q_critic_logits(&x).unwrap() {
        for a in 0..3 {
            let indices = Tensor::from_vec(vec![a as u32; 2], [2, 1]).unwrap();
            let one = ac.gather_action_q_logits(&member, &indices).unwrap();
            let targets = y.narrow(1, a, 1).unwrap();
            let loss = ac.twohot_loss_from_logits(&one, &targets, Some(&w)).unwrap();
            total += loss.to_vec::<f32>().unwrap()[0];
        }
    }
    assert!((critics.to_vec::<f32>().unwrap()[0] - total / 6.).abs() < 1e-5);
    let grads = actor.add(&critics).unwrap().backward().unwrap();
    assert!(grads.get(&y).is_none() && grads.get(&w).is_none());
    for p in ac.actor.parameters().iter().chain(ac.critic_parameters().iter()) {
        assert!(grads.get(p).is_some());
    }
    for nt in ac.active_target_critics_module().named_tensors() {
        assert!(grads.get(&nt.tensor).is_none());
    }
}

#[test]
fn complete_table_feature_gradients() {
    let ac = learner(true);
    let (x, y, w) = samples();
    grad_check_with(
        |inputs| {
            let (a, q) = ac.distill_action_values(&inputs[0], &y, 0.4, Some(&w)).unwrap();
            a.add(&q)
        },
        &[x],
        &GradCheck { eps: 2e-3, atol: 1e-3, rtol: 2e-2, max_checks: 8, seed: 251 },
    )
    .unwrap();
}

#[test]
fn invalid_supervision_and_statistics_are_rejected() {
    let (x, y, w) = samples();
    let ac = learner(true);
    assert!(learner(false).distill_action_values(&x, &y, 1., None).is_err());
    assert!(ac.distill_action_values(&x, &x, 1., None).is_err());
    assert!(ac.distill_action_values(&x, &y, 1., Some(&y)).is_err());
    assert!(ac.distill_action_values(&w, &y, 1., None).is_err());
    assert!(ac.with_folded_input_normalization(&[0.; 3], &[1.; 4]).is_err());
    assert!(ac.with_folded_input_normalization(&[f32::NAN; 4], &[1.; 4]).is_err());
    for v in [0., -1., f32::NAN, f32::INFINITY, f32::from_bits(1)] {
        assert!(ac.distill_action_values(&x, &y, v, None).is_err());
        assert!(ac.with_folded_input_normalization(&[0.; 4], &[v; 4]).is_err());
    }
}

#[test]
fn high_temperature_preserves_mass_for_opposite_finite_returns() {
    let ac = learner(true);
    let (x, _, _) = samples();
    let scores = Tensor::from_slice(&[1.0, -1.0, 0.0, -1.0, 0.0, 1.0], [2, 3]).unwrap();
    let (reference, _) = ac.distill_action_values(&x, &scores, 1.0, None).unwrap();
    let extreme = scores.mul_scalar(f32::MAX).unwrap();
    let (large, _) = ac.distill_action_values(&x, &extreme, f32::MAX, None).unwrap();
    assert_close(&large, &reference, 1e-6, 1e-6, "scaled teacher");
}

#[test]
fn teacher_retains_small_gaps_on_a_large_common_return() {
    let ac = learner(true);
    let (x, _, _) = samples();
    let gaps = Tensor::from_slice(&[0.0, 8., 0., 8., 0., 0.], [2, 3]).unwrap();
    let shifted = gaps.add_scalar(100_000_016.).unwrap();
    let (reference, _) = ac.distill_action_values(&x, &gaps, 1.25, None).unwrap();
    let (actual, _) = ac.distill_action_values(&x, &shifted, 1.25, None).unwrap();
    assert_close(&actual, &reference, 1e-6, 1e-6, "teacher translation invariance");
}

#[test]
fn folded_export_rejects_bias_cancellation() {
    let ac = learner(true);
    let _ng = no_grad();
    for nt in ac.actor.named_tensors() {
        if nt.tensor.dims() == [12, 4] {
            nt.tensor.copy_from(&Tensor::full([12, 4], 1.0)).unwrap();
        } else if nt.name.ends_with(".bias") && nt.tensor.dims() == [12] {
            nt.tensor.copy_from(&Tensor::full([12], 0.001)).unwrap();
        }
    }
    let result = ac.with_folded_input_normalization(&[1., 0., 0., 0.], &[1e-5, 1., 1., 1.]);
    assert!(result.is_err_and(|e| e.to_string().contains("loses precision")));
}

#[test]
fn low_temperature_and_zero_weight_rows() {
    let ac = learner(true);
    let (x, y, _) = samples();
    let high = Tensor::from_vec(vec![1e35_f32; 6], [2, 3]).unwrap();
    let (a, _) = ac.distill_action_values(&x, &high, 1e-6, None).unwrap();
    assert!(a.to_vec::<f32>().unwrap()[0].is_finite());
    let zero = Tensor::from_slice(&[0.0_f32; 2], [2]).unwrap();
    let (a, v) = ac.distill_action_values(&x, &y, 0.5, Some(&zero)).unwrap();
    assert_eq!(a.to_vec::<f32>().unwrap(), [0.0]);
    assert_eq!(v.to_vec::<f32>().unwrap(), [0.0]);
}

fn outputs(ac: &OmniActorCritic, x: &Tensor, q: bool) -> Vec<Tensor> {
    let mut ys = vec![ac.forward_actor(x).unwrap().discrete_probs().unwrap()];
    if q {
        ys.extend(ac.forward_q_critic_logits(x).unwrap());
        ys.extend(ac.forward_target_q_critic_logits(x).unwrap());
    } else {
        ys.extend(ac.forward_critic_logits(x).unwrap());
        ys.extend(ac.forward_target_critic_logits(x).unwrap());
    }
    ys
}

#[test]
fn folded_raw_inputs_match_standardized_inputs_in_every_trunk() {
    let (x, _, _) = samples();
    let mean = [1., -0.25, 2., 0.5];
    let std = [0.25, 3., 1.5, 0.75];
    let z = x
        .sub(&Tensor::from_slice(&mean, [1, 4]).unwrap())
        .unwrap()
        .div(&Tensor::from_slice(&std, [1, 4]).unwrap())
        .unwrap();
    for q in [false, true] {
        let ac = learner(q);
        ac.eval();
        let before = outputs(&ac, &z, q);
        let export = ac.with_folded_input_normalization(&mean, &std).unwrap();
        assert_eq!(ac.is_training(), export.is_training());
        let raw = outputs(&export, &x, q);
        let after = outputs(&ac, &z, q);
        for ((orig, got), unchanged) in before.iter().zip(&raw).zip(&after) {
            assert_close(got, orig, 2e-5, 1e-5, "folded");
            assert_close(unchanged, orig, 0., 0., "source");
        }
    }
}

#[test]
fn gpu_matches_cpu_for_weighted_distillation() {
    let Some(device) = gpu() else { return };
    let (x, y, w) = samples();
    let mut ac = learner(true);
    let training = |model: &OmniActorCritic, device: Device| {
        let x = x.to_device(device).unwrap().detach().requires_grad_();
        let y = y.to_device(device).unwrap();
        let w = w.to_device(device).unwrap();
        let (a, q) = model.distill_action_values(&x, &y, 0.3, Some(&w)).unwrap();
        let grads = a.add(&q).unwrap().backward().unwrap();
        [a, q, grads.get(&x).unwrap().clone()]
    };
    let reference = training(&ac, Device::Cpu);
    ac.to_device(device).unwrap();
    for (u, v) in training(&ac, device).iter().zip(&reference) {
        assert_close(u, v, 2e-4, 2e-4, "GPU distillation");
    }
}
