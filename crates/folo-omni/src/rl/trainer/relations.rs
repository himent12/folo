//! Infer a discrete action prior from two associations in real replay. Which
//! object separations predict reward, and which ones can an action change?

use folo_core::{Device, Tensor, no_grad, with_autocast};

use crate::error::{Result, bail_omni, ensure_omni};
use crate::rl::{MAX_GEOSPATIAL_PAIRWISE_CLASSES, OmniPolicyDist};

use super::CachedRlEpisode;

mod interaction;
use interaction::{ConditionalMotion, Evidence};

#[derive(Clone, Default)]
struct Moments {
    mean: f64,
    ss: f64,
}

impl Moments {
    // Welford's update. Return the residual against the previous mean for covariance.
    fn add(&mut self, x: f64, n: f64) -> f64 {
        let delta = x - self.mean;
        self.mean += delta / n;
        self.ss += delta * (x - self.mean);
        delta
    }
}

#[derive(Clone, Default)]
struct Axis {
    distance: Moments,
    cross: f64,
    motion: Moments,
}

pub(super) struct RelationPrior {
    start: usize,
    weights: Tensor,
    conditional: Option<ConditionalMotion>,
    actions: Tensor,
}

impl RelationPrior {
    pub(super) fn fit(
        episodes: &[CachedRlEpisode],
        classes: usize,
        actions: usize,
        gamma: f32,
        device: Device,
    ) -> Result<Option<Self>> {
        // ObjectRelations stores the gated class centroids first, followed by
        // spread and quadrant means, then local displacements in x/y pair order.
        let k = classes.min(MAX_GEOSPATIAL_PAIRWISE_CLASSES);
        let mut coords = Vec::new();
        for offset in [0, classes] {
            for i in 0..k {
                for j in i + 1..k {
                    coords.push((offset + i, offset + j));
                }
            }
        }
        let width = coords.len();
        let mut counts = vec![0usize; actions];
        let mut reward = Moments::default();
        let mut samples = 0usize;
        for ep in episodes {
            let Some(rewards) = &ep.scored_rewards else { continue };
            for (t, &r) in rewards.iter().enumerate() {
                samples += 1;
                reward.add(f64::from(r), samples as f64);
                if !ep.episode.dones[t].is_done() {
                    counts[ep.episode.actions_discrete[t] as usize] += 1;
                }
            }
        }
        let supported: Vec<_> = (0..actions).filter(|&a| counts[a] >= 2).collect();
        if supported.len() < 2 || reward.ss == 0.0 {
            return Ok(None);
        }

        let mut axes = vec![Axis::default(); width];
        let mut sums = vec![0.0; actions * width];
        let mut returns = Moments::default();
        let (mut n, mut moves) = (0usize, 0usize);
        // Limit the trace to about five decisions. Subtract the average reward
        // first so a constant offset cannot turn time-to-reset into a target.
        let discount = f64::from(gamma).min(0.8);
        for ep in episodes {
            let Some(rewards) = &ep.scored_rewards else { continue };
            let mut g = 0.0;
            for t in (0..rewards.len()).rev() {
                let done = ep.episode.dones[t].is_done();
                g = (f64::from(rewards[t]) - reward.mean) + if done { 0.0 } else { discount * g };
                n += 1;
                returns.add(g, n as f64);
                let action = ep.episode.actions_discrete[t] as usize;
                let use_motion = !done && counts[action] >= 2;
                if use_motion {
                    moves += 1;
                }
                let row = &mut sums[action * width..][..width];
                let (now, next) = (ep.feature_slice(t), ep.feature_slice(t + 1));
                for ((&(i, j), axis), sum) in coords.iter().zip(&mut axes).zip(row) {
                    let gap = |f: &[f32]| f64::from(f[j]) - f64::from(f[i]);
                    let d = gap(now);
                    axis.cross += axis.distance.add(d.abs(), n as f64) * (g - returns.mean);
                    // Keep the terminal reward but never infer motion across a reset.
                    if use_motion {
                        let change = d - gap(next);
                        axis.motion.add(change, moves as f64);
                        *sum += change;
                    }
                }
            }
        }

        if returns.ss == 0.0 {
            return Ok(None);
        }
        // Discount the chance fit of one slope and of a separate motion mean
        // per action. Otherwise normalizing the rows can amplify sampling noise.
        let reward_floor = 1.0 / (n - 1) as f64;
        let motion_floor = (supported.len() - 1) as f64 / (moves - 1) as f64;
        let mut weights = vec![0.0; supported.len() * width];
        // Pool evidence across the two axes of a pair in proportion to how
        // much motion the actions explain. A horizontal control should ignore
        // reward timing correlated with an uncontrolled vertical trajectory.
        let pairs = width / 2;
        let mut gain_by_axis = vec![0.; width];
        for pair in 0..pairs {
            let mut evidence = 0.0;
            let mut total = 0.0;
            for p in [pair, pair + pairs] {
                let axis = &axes[p];
                if axis.distance.ss == 0.0 || axis.motion.ss == 0.0 {
                    continue;
                }
                let mut between = 0.0;
                for (row, &a) in supported.iter().enumerate() {
                    let effect = sums[a * width + p] / counts[a] as f64 - axis.motion.mean;
                    between += counts[a] as f64 * effect * effect;
                    weights[row * width + p] = effect;
                }
                let control = (between / axis.motion.ss - motion_floor).max(0.0);
                evidence -= control * axis.cross / (axis.distance.ss * returns.ss).sqrt();
                total += control;
                gain_by_axis[p] = control.sqrt();
                for row in weights.chunks_exact_mut(width) {
                    row[p] *= control.sqrt();
                }
            }
            if total > 0.0 {
                let align = evidence / total;
                let gain = (align * align - reward_floor).max(0.0).copysign(align);
                gain_by_axis[pair] *= gain;
                gain_by_axis[pair + pairs] *= gain;
                for row in weights.chunks_exact_mut(width) {
                    row[pair] *= gain;
                    row[pair + pairs] *= gain;
                }
            }
        }
        ensure_omni!(weights.iter().all(|w| w.is_finite()), "non-finite replay relation prior");
        let norm = |row: &[f64]| row.iter().map(|x| x * x).sum::<f64>().sqrt();
        let peak = weights.chunks_exact(width).map(norm).fold(0.0, f64::max);
        if peak == 0.0 {
            return Ok(None);
        }
        // Compare directions without magnifying small or stationary controls.
        let scales: Vec<_> = weights.chunks_exact(width).map(|row| 3.0 / norm(row).max(0.5 * peak)).collect();
        let conditional = ConditionalMotion::fit(
            Evidence {
                episodes,
                coords: &coords,
                classes,
                counts: &counts,
                supported: &supported,
                sums: &sums,
                gain: &gain_by_axis,
            },
            &mut weights,
            &scales,
            device,
        )?;
        for (row, scale) in weights.chunks_exact_mut(width).zip(scales) {
            for w in row {
                *w *= scale;
            }
        }
        let rows = supported.len();
        let weights = Tensor::from_vec(weights.into_iter().map(|x| x as f32).collect(), [rows, width])?;
        let actions = Tensor::from_vec(supported.into_iter().map(|a| a as u32).collect(), [rows])?;
        Ok(Some(Self {
            start: 8 * classes,
            conditional,
            weights: weights.to_device(device)?,
            actions: actions.to_device(device)?,
        }))
    }

    /// Project the *local* target directions at real roots. All branches of
    /// a ranked group have the same target, so the batch mean counts each root equally.
    pub(super) fn targets(&self, feats: &Tensor, batch: usize) -> Result<RelationTargets> {
        let _ng = no_grad();
        with_autocast(false, || {
            let local = feats.narrow(0, 0, batch)?.narrow(1, self.start, self.weights.dims()[1])?;
            let scores = local.matmul(&self.weights.transpose(0, 1)?)?;
            let scores = match &self.conditional {
                Some(condition) => scores.add(&condition.scores(&local)?)?,
                None => scores,
            };
            let confidence = scores.max(1, true)?.sub(&scores.min(1, true)?)?.clamp(0.0, 1.0)?;
            let labels = scores.softmax(1)?.mul(&confidence)?;
            Ok(RelationTargets { actions: self.actions.clone(), labels })
        })
    }
}

pub(super) struct RelationTargets {
    actions: Tensor,
    labels: Tensor,
}

impl RelationTargets {
    pub(super) fn loss(&self, dist: &OmniPolicyDist) -> Result<Tensor> {
        let OmniPolicyDist::Discrete { logits, .. } = dist else {
            bail_omni!("relation targets require a discrete actor");
        };
        // Condition on supported actions before the exploration mixture so
        // missing actions receive no gradient from this term.
        let roots = logits.narrow(0, 0, self.labels.dims()[0])?;
        let logp = roots.index_select(1, &self.actions)?.log_softmax(1)?;
        Ok(logp.mul(&self.labels)?.sum(1, false)?.mean_all()?.neg()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rl::{OmniRlEpisode, OmniRlFeatureMode};
    use folo_core::testing::{GradCheck, grad_check_with};
    use folo_data::world::DoneFlag;

    #[test]
    fn replay_distinguishes_approach_from_avoidance_and_leaves_unseen_actions_alone() {
        // Two classes, only x moves. Action 2 closes a positive gap, action 0 widens it.
        // The last frame after the reset must not change either action's motion estimate.
        let gaps = [0.5, 0.25, 0., 0.25, 0.5, 0.25, 0., 0.25, -1.];
        let mut features = vec![0.0; 19 * gaps.len()];
        for (row, d) in features.as_chunks_mut::<19>().0.iter_mut().zip(gaps) {
            row[1] = d;
        }
        let mut dones = vec![DoneFlag::Running; 8];
        dones[7] = DoneFlag::Truncated;
        let episode = OmniRlEpisode {
            num_frames: gaps.len(),
            frame_shape: [1; 3],
            frames: vec![0.; gaps.len()],
            actions_discrete: vec![2, 2, 0, 0, 2, 2, 0, 0],
            actions_continuous: vec![],
            rewards: None,
            dones,
        };
        let mut replay =
            [CachedRlEpisode::new(episode, features, 19, OmniRlFeatureMode::ObjectRelations, None, 1.)];
        let mut roots = vec![0.0f32; 3 * 19];
        roots[16] = 1.;
        roots[19 + 16] = -1.;
        let roots = Tensor::from_vec(roots, [3, 19]).unwrap();
        for sign in [1., -1., 0.] {
            replay[0].scored_rewards = Some(gaps[..8].iter().map(|d| 5. - sign * d).collect());
            let prior = RelationPrior::fit(&replay, 2, 3, 0.0, Device::Cpu).unwrap();
            if sign == 0. {
                assert!(prior.is_none());
                continue;
            }
            let targets = prior.unwrap().targets(&roots, 3).unwrap();
            let labels = targets.labels.to_vec::<f32>().unwrap();
            let best = usize::from(sign > 0.);
            assert!(labels[best] > 0.99 && labels[3 - best] > 0.99);
            assert_eq!(&labels[4..], &[0., 0.]);
            let logits = Tensor::zeros([4, 3]);
            let loss = |x: &Tensor| {
                targets.loss(&OmniPolicyDist::Discrete { logits: x.clone(), unimix: 0.01 }).unwrap()
            };
            // Only the supported pair contributes at each non-tied real root.
            assert!((loss(&logits).item::<f32>().unwrap() - 2.0 * std::f32::consts::LN_2 / 3.0).abs() < 1e-6);
            grad_check_with(|xs| Ok(loss(&xs[0])), &[logits], &GradCheck::default()).unwrap();
        }
    }

    #[test]
    fn only_action_dependent_motion_changes_the_preferred_turn() {
        // A moves toward B on average with command 0. The vertical position
        // of C can change that response, or merely predict common drift.
        for (changes_effect, scale) in [(false, 1.), (false, 0.00016), (true, 1.)] {
            let mut replay = Vec::new();
            for sample in 0..512 {
                let action = (sample % 2) as u32;
                let sign = if action == 0 { 1.0 } else { -1.0 };
                // Shared drift, but one command sees mostly neutral poses.
                // Independent ridge fits would shrink its slope much more.
                let mut cue = if sample / 2 % 2 == 0 { 0.5 } else { -0.5 };
                if !changes_effect && action == 1 && sample >= 4 {
                    cue = 0.;
                }
                let gap = 0.5 + 0.25 * ((sample / 4 % 2) as f32);
                let drift = 0.4 * cue * if changes_effect { sign } else { 1.0 };
                let next = gap - 0.02 * sign - drift;
                let mut features = vec![0.; 3 * 33];
                for (row, d) in features.as_chunks_mut::<33>().0.iter_mut().zip([gap, next]) {
                    row[0] = -d * 0.5;
                    row[1] = d * 0.5;
                    row[24] = 1.; // local A→B, x
                    if scale < 1. {
                        // A much larger independent x axis must not hide shared drift on y.
                        row[25] = if sample / 8 % 2 == 0 { 0.5 } else { -0.5 };
                    }
                    row[28] = cue * scale; // local A→C, y
                }
                let ep = OmniRlEpisode {
                    num_frames: 3,
                    frame_shape: [1; 3],
                    frames: vec![0.; 3],
                    actions_discrete: vec![action; 2],
                    actions_continuous: vec![],
                    rewards: None,
                    dones: vec![DoneFlag::Running, DoneFlag::Truncated],
                };
                let mut cached =
                    CachedRlEpisode::new(ep, features, 33, OmniRlFeatureMode::ObjectRelations, None, 1.);
                cached.scored_rewards = Some(vec![-gap, -next]);
                replay.push(cached);
            }
            let prior = RelationPrior::fit(&replay, 3, 2, 0., Device::Cpu).unwrap().unwrap();
            assert_eq!(prior.conditional.is_some(), changes_effect);
            let mut query = vec![0.; 2 * 33];
            for (x, y) in query.as_chunks_mut::<33>().0.iter_mut().zip([0.5, -0.5]) {
                x[24] = 1.;
                x[28] = y * scale;
            }
            let roots = Tensor::from_vec(query, [2, 33]).unwrap();
            let p = prior.targets(&roots, 2).unwrap().labels.to_vec::<f32>().unwrap();
            assert!(p[0] > p[1]);
            assert_eq!(p[3] > p[2], changes_effect);
        }
    }
}
