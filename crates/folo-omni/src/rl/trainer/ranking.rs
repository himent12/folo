//! Compare distinct first actions from the same logged state. The labels use only
//! finite-horizon rewards, without a critic bootstrap in the labels.

use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_data::world::Action;

use crate::error::Result;

/// Sample each ordered subset uniformly by a partial Fisher-Yates shuffle.
/// Continuing from the previous permutation keeps storage linear in the action count.
pub(super) fn proposals(b: usize, num_actions: usize, k: usize, rng: &mut Rng) -> Vec<Action> {
    let mut pool: Vec<_> = (0..num_actions as u32).collect();
    let mut out = Vec::with_capacity(b);
    for _ in 0..b / k {
        for i in 0..k {
            let j = i + rng.below((num_actions - i) as u64) as usize;
            pool.swap(i, j);
            out.push(Action::Discrete(pool[i]));
        }
    }
    out
}

/// Positive excess over the mean within a root gives a soft improvement target.
/// Downweight near ties relative to this batch's typical range. Offsets shared by
/// siblings and a global positive change of reward units leave the labels unchanged.
pub(super) fn targets(rewards: &[Vec<f32>], survival: &[Vec<f32>], k: usize) -> Vec<f32> {
    let mut scores = vec![0.0_f64; rewards[0].len()];
    for (row, weights) in rewards.iter().zip(survival) {
        for ((score, &r), &w) in scores.iter_mut().zip(row).zip(weights) {
            *score += f64::from(w) * f64::from(r);
        }
    }
    let spans: Vec<_> = scores
        .chunks_exact(k)
        .map(|group| {
            let hi = group.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lo = group.iter().copied().fold(f64::INFINITY, f64::min);
            hi - lo
        })
        .collect();
    let scale = 0.25 * spans.iter().sum::<f64>() / spans.len() as f64;
    let mut labels = vec![0.0; scores.len()];
    for ((group, out), span) in scores.chunks_exact_mut(k).zip(labels.chunks_exact_mut(k)).zip(spans) {
        if span == 0.0 {
            continue;
        }
        let mean = group.iter().sum::<f64>() / k as f64;
        for value in group.iter_mut() {
            *value = (*value - mean).max(0.0);
        }
        let z = group.iter().sum::<f64>();
        let confidence = span / (span + scale);
        if z > 0.0 {
            for (label, &x) in out.iter_mut().zip(group.iter()) {
                *label = (confidence * x / z) as f32;
            }
        }
    }
    labels
}

crate::short_fns!(pub(super) fn loss(scores: &Tensor, targets: &Tensor, k: usize) -> Result<Tensor> => { let b = targets.numel(); let logp = scores.narrow(0, 0, b)?.reshape([b / k, k])?.log_softmax(1)?; Ok(logp.mul(&targets.reshape([b / k, k])?)?.sum(1, false)?.mean_all()?.neg()?) } => "Use log probabilities for uniform discrete proposals, or log likelihood\nratios relative to the sampling policy for continuous pairs.";);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::OmniPolicyDist;
    use folo_core::testing::{GradCheck, grad_check_with};

    #[test]
    fn comparison_ignores_ties_and_future_rewards_after_termination() {
        let survival = vec![vec![1.0; 6], vec![0.5, 0.0, 0.5, 0.0, 0.0, 0.0]];
        let rewards = vec![vec![0.0, 1.0, 0.0, 2.0, 2.0, 2.0], vec![4.0, 100.0, 0.0, 0.0, 0.0, 0.0]];
        let labels = targets(&rewards, &survival, 3);
        assert!((labels[0] - 8.0 / 9.0).abs() < 1e-6);
        assert_eq!(&labels[1..], &[0.0; 5]);
        let actions = Tensor::from_vec(vec![2_u32, 0, 1, 1, 2, 0], [6, 1]).unwrap();
        let y = Tensor::from_vec(labels, [6]).unwrap();
        let logits = Tensor::zeros([6, 3]);
        grad_check_with(
            |inputs| {
                let dist = OmniPolicyDist::Discrete { logits: inputs[0].clone(), unimix: 0.01 };
                Ok(loss(&dist.log_prob_discrete(&actions).unwrap(), &y, 3).unwrap())
            },
            &[logits],
            &GradCheck::default(),
        )
        .unwrap();
    }

    #[test]
    fn continuous_pairs_reflect_root_noise_and_share_followup_noise() {
        use folo_data::world::ActionSpace;

        let space =
            ActionSpace::Continuous { dim: 1, names: vec!["steer".into()], low: vec![-2.0], high: vec![3.0] };
        let policy = |mean: &Tensor| OmniPolicyDist::Continuous {
            mean: mean.clone(),
            log_std: Tensor::zeros([2, 1]),
            log_std_min: -5.0,
            log_std_max: 2.0,
        };
        let mu = Tensor::from_vec(vec![0.75_f32; 2], [2, 1]).unwrap();
        let dist = policy(&mu);
        let draw = |root| dist.sample_grouped(&space, &mut Rng::seed(19), 2, root).unwrap().1.unwrap();
        let u = draw(true);
        let v = u.to_vec::<f32>().unwrap();
        let next = draw(false).to_vec::<f32>().unwrap();
        assert!((v[0] + v[1] - 1.5).abs() < 1e-6);
        assert!((v[0] - v[1]).abs() > 1e-3);
        assert_eq!(next, [v[0], v[0]]);

        let old = dist.log_prob_continuous_raw(&u, &space).unwrap();
        let y = Tensor::from_vec(vec![1.0_f32, 0.0], [2]).unwrap();
        let objective = |mean: &Tensor| {
            let logp = policy(mean).log_prob_continuous_raw(&u, &space).unwrap();
            loss(&logp.sub(&old).unwrap(), &y, 2).unwrap()
        };
        assert!((objective(&mu).item::<f32>().unwrap() - std::f32::consts::LN_2).abs() < 1e-6);
        grad_check_with(|ins| Ok(objective(&ins[0])), &[mu], &GradCheck::default()).unwrap();
    }
}
