//! Compare steady controls and visually steered alternatives with a greedy actor.

use folo_core::{no_grad, with_autocast};
use folo_data::world::Environment;
use folo_data::{Rng, mix_seed};

use super::rollout::{Controllers, Trials};
use super::turn::{Point, Steering, fit_turn};
use super::{MAX_CLASSES, OmniSteeringPolicy};
use crate::engine::OmniModel;
use crate::error::{Result, ensure_omni};
use crate::rl::model::validate_action_space_compat;
use crate::rl::{OmniActorCritic, OmniActorCriticConfig, OmniRlFeatureMode};

pub(super) struct Probe {
    pub command: Vec<f32>,
    pub paths: Vec<Vec<Point>>,
    scores: Vec<f64>,
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

// Require an improvement of more than two paired standard errors. This
// is a selection heuristic on fresh starts, not a significance test.
fn improves(scores: &[f64], base: &[f64]) -> bool {
    let n = scores.len() as f64;
    let d = mean(scores) - mean(base);
    let ss = scores.iter().zip(base).map(|(a, b)| (a - b - d).powi(2)).sum::<f64>();
    d > 2. * (ss / (n * (n - 1.))).sqrt()
}

// The columns a, b, a+b, ..., a+4b over integers mod 5 cover every
// combination of any two axes once, even for a six-dimensional control.
fn commands(dim: usize) -> impl Iterator<Item = Vec<f32>> {
    const LEVELS: [f32; 5] = [0., -0.5, 0.5, -0.999, 0.999];
    (0..if dim == 1 { 5 } else { 25 }).map(move |i| {
        let (a, b) = (i % 5, i / 5);
        (0..dim)
            .map(|axis| {
                LEVELS[match axis {
                    0 => a,
                    1 => b,
                    _ => (a + b * (axis - 1)) % 5,
                }]
            })
            .collect()
    })
}

fn probe<M: OmniModel>(trials: &Trials<'_, M>, seed: u64) -> Result<Vec<Probe>> {
    let dim = trials.space.size();
    let mut probes = Vec::new();
    let key = mix_seed(&[seed, 0x3E02_3D12, 0]);
    for command in commands(dim) {
        let mut paths = Vec::new();
        let scores =
            trials.steady(&command, key, if dim == 1 { 15 } else { 2 }, (dim <= 2).then_some(&mut paths))?;
        probes.push(Probe { command, paths, scores });
    }
    if dim > 1 {
        // Promote promising commands even if only one of two short trials
        // found a sparse reward. Rank finalists by all seven returns.
        let peak = |p: &Probe| p.scores[0].max(p.scores[1]);
        probes.sort_by(|p, q| peak(q).total_cmp(&peak(p)));
        let key = mix_seed(&[seed, 0x3E02_3D12, 1]);
        for p in probes.iter_mut().take(5) {
            p.scores.extend(trials.steady(&p.command, key, 5, None)?);
        }
    }
    probes[..5].sort_by(|p, q| mean(&q.scores).total_cmp(&mean(&p.scores)));
    Ok(probes)
}

fn steering<M: OmniModel>(
    trials: &Trials<'_, M>,
    probes: &[Probe],
    steady: &OmniSteeringPolicy,
    seed: u64,
) -> Result<Option<OmniSteeringPolicy>> {
    let k = steady.classes.min(MAX_CLASSES);
    if steady.command.len() > 2 || k < 2 {
        return Ok(None);
    }
    let samples = (trials.steps / 3 + 1).min(32);
    let Some((axis, source, rate)) = fit_turn(probes, &steady.command, k, samples) else { return Ok(None) };
    // Cover each potential target before spending more trials on gain.
    let mut targets: Vec<_> = (0..k).filter(|&i| i != source).collect();
    let mut rng = Rng::derive(&[seed, 0x5F2D_779D]);
    for i in 0..targets.len() {
        let next = i + rng.below(targets.len() - i);
        targets.swap(i, next);
    }
    let candidates: Vec<_> = [3., -3., 1.5, -1.5, 6., -6.]
        .into_iter()
        .flat_map(|a| {
            targets.iter().map(move |&target| {
                let steering = Some(Steering { axis, source, target, rate, gain: rate.signum() * a });
                OmniSteeringPolicy { steering, ..steady.clone() }
            })
        })
        .take(12)
        .collect();
    let initial = trials.scores(Controllers::Candidates(&candidates), mix_seed(&[seed, 0x2BAF_7ADA]), 3)?;
    let mut order: Vec<_> = (0..candidates.len()).collect();
    order.sort_by(|&i, &j| mean(&initial[j]).total_cmp(&mean(&initial[i])));
    let finalists: Vec<_> = order.iter().take(3).map(|&i| candidates[i].clone()).collect();
    let mut results =
        trials.scores(Controllers::Candidates(&finalists), mix_seed(&[seed, 0x99AE_C821]), 12)?;
    for (scores, i) in results.iter_mut().zip(order) {
        scores.extend_from_slice(&initial[i]);
    }
    let mut best = 0;
    for i in 1..results.len() {
        if mean(&results[i]) > mean(&results[best]) {
            best = i;
        }
    }
    Ok(Some(finalists[best].clone()))
}

impl OmniSteeringPolicy {
    /// Search a deterministic environment for a steady or visually steered
    /// policy that improves on a continuous ObjectRelations actor.
    ///
    /// Use a frozen model and actor in evaluation mode on the same device.
    /// The simulator must support seeded resets and the model's resolution.
    /// Every trial starts with `context_len - 1` random warm-up actions, then
    /// scores up to `steps` actions (stopping on termination). The search
    /// uses 107 to 195 resets. It leaves the supplied environment untouched.
    ///
    /// One or two controls support turning. Three to six support steady
    /// commands only. Returns `None` to keep the actor if neither alternative
    /// clears the paired comparison. Evaluate again on independent seeds.
    pub fn search<M: OmniModel>(
        model: &M,
        actor: &OmniActorCritic,
        env: &dyn Environment,
        steps: usize,
        seed: u64,
    ) -> Result<Option<Self>> {
        let cfg = model.omni_model().config();
        let space = env.action_space();
        validate_action_space_compat(&cfg.action, &space, "steering")?;
        validate_action_space_compat(&actor.config().action, &space, "steering")?;
        ensure_omni!(
            space.is_continuous() && (1..=6).contains(&space.size()),
            "steering needs one to six continuous controls"
        );
        ensure_omni!(
            steps > 0 && env.resolution() == model.config().image_size,
            "steering needs a positive horizon and the model's resolution"
        );
        ensure_omni!(!model.is_training(), "steering needs an evaluation-mode world");
        let mode = OmniRlFeatureMode::ObjectRelations;
        ensure_omni!(
            actor.config().feature_mode == mode
                && actor.config().feature_dim == OmniActorCriticConfig::feature_dim_for_model_mode(cfg, mode)
                && actor.device() == model.device(),
            "steering needs a matching ObjectRelations actor on the model device"
        );
        let _ng = no_grad();
        with_autocast(false, || {
            let trials = Trials { model, env, steps, space };
            let probes = probe(&trials, seed)?;
            let steady =
                Self { classes: cfg.num_classes, command: probes[0].command.clone(), steering: None };
            let candidate = steering(&trials, &probes, &steady, seed)?;
            let key = mix_seed(&[seed, 0xD75B_EDDE]);
            let base = trials.scores(Controllers::Actor(actor), key, 16)?.remove(0);
            let fixed = trials.steady(&steady.command, key, 16, None)?;
            let keep_steady = improves(&fixed, &base);
            if let Some(policy) = candidate {
                let scores =
                    trials.scores(Controllers::Candidates(std::slice::from_ref(&policy)), key, 16)?.remove(0);
                if improves(&scores, &base) && (!keep_steady || mean(&scores) > mean(&fixed)) {
                    return Ok(Some(policy));
                }
            }
            Ok(keep_steady.then_some(steady))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_data::world::{Action, ActionSpace};

    #[test]
    fn rotating_tracks_identify_the_control_and_remove_heading_lag() {
        let rate = -20. / 93.;
        let make = |u: f32| {
            let paths = [0., 1.].map(|phase| {
                let mut path = Vec::new();
                for t in 0..32 {
                    let (s, c) = (phase + rate * u * 3. * t as f32).sin_cos();
                    path.extend([[0.1, 0.4], [0.3 + 0.4 * c, 0.2 + 0.4 * s]]);
                }
                path
            });
            Probe { command: vec![u], paths: paths.into(), scores: vec![] }
        };
        let probes = [make(-1.), make(1.)];
        let (axis, source, fitted) = fit_turn(&probes, &[0.5], 2, 32).unwrap();
        assert_eq!((axis, source), (0, 1));
        assert!((fitted - rate).abs() < 1e-6);
        assert!(fit_turn(&probes[..1], &[0.5], 2, 32).is_none());

        let policy = OmniSteeringPolicy {
            classes: 2,
            command: vec![0.5],
            steering: Some(Steering { axis, source, target: 0, rate: fitted, gain: -3. }),
        };
        let space =
            ActionSpace::Continuous { dim: 1, names: vec!["turn".into()], low: vec![-1.], high: vec![1.] };
        let mut state = Default::default();
        let mut row = [0.; 19];
        // The target points along the true current tangent. A heading
        // delayed by even one frame would change the steering command.
        for t in 0..30 {
            let (s, c) = (rate * 0.5 * t as f32).sin_cos();
            row[1] += 0.04 * c;
            row[3] += 0.04 * s;
            row[16] = -c;
            row[17] = -s;
            let Action::Continuous(u) = policy.action(&space, &row, &mut state).unwrap() else {
                unreachable!()
            };
            assert!((u[0] - 0.5).abs() < 1e-4, "step {t}: {u:?}");
        }
    }
}
