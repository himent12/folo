//! Active policy search for continuous control from object motion and episode rewards.

mod rollout;
mod search;
mod turn;

use folo_data::world::{Action, ActionSpace};
use serde::{Deserialize, Serialize};

use super::config::{MAX_GEOSPATIAL_PAIRWISE_CLASSES as MAX_CLASSES, OmniActorCriticConfig};
use crate::error::{Result, bail_omni, ensure_omni};
use turn::Steering;

pub use turn::OmniSteeringState;

/// A greedy continuous policy fitted by [`OmniSteeringPolicy::search`].
///
/// The policy either holds a steady command or corrects one control based
/// on the heading of a visible object relative to another. Serialize it
/// with serde and keep the same world, class order and action space.
/// It is independent of the incumbent actor and carries no critic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmniSteeringPolicy {
    classes: usize,
    command: Vec<f32>,
    steering: Option<Steering>,
}

impl OmniSteeringPolicy {
    /// Whether this policy needs visual feedback on each step.
    pub fn uses_feedback(&self) -> bool {
        self.steering.is_some()
    }

    /// Act on one CPU row of [`ObjectRelations`](super::OmniRlFeatureMode::ObjectRelations).
    /// The row can be empty for a steady policy. Keep one state per stream
    /// and replace it with its default value at episode boundaries.
    pub fn action(&self, space: &ActionSpace, row: &[f32], state: &mut OmniSteeringState) -> Result<Action> {
        space.validate()?;
        ensure_omni!(
            space.is_continuous()
                && space.size() == self.command.len()
                && self.command.iter().all(|x| (-1.0..=1.0).contains(x)),
            "invalid steering command or incompatible controls"
        );
        let mut u = self.command.clone();
        if let Some(f) = self.steering {
            let nc = self.classes;
            let k = nc.min(MAX_CLASSES);
            let pairs = OmniActorCriticConfig::geospatial_pairwise_count(k);
            ensure_omni!(
                f.axis < u.len()
                    && f.source < k
                    && f.target < k
                    && f.target != f.source
                    && f.rate.is_finite()
                    && f.gain.is_finite(),
                "invalid steering parameters"
            );
            ensure_omni!(
                nc <= row.len() / 8 && row.len() - 8 * nc == 3 * pairs && row.iter().all(|x| x.is_finite()),
                "expected a finite ObjectRelations row for {nc} classes"
            );
            f.adjust(state, row, nc, &mut u);
        }
        bounded_action(space, u)
    }
}

fn bounded_action(space: &ActionSpace, mut u: Vec<f32>) -> Result<Action> {
    let ActionSpace::Continuous { low, high, .. } = space else {
        bail_omni!("steering needs continuous controls")
    };
    for ((x, &lo), &hi) in u.iter_mut().zip(low).zip(high) {
        ensure_omni!(x.is_finite(), "non-finite steering control");
        let (l, h) = (f64::from(lo), f64::from(hi));
        *x = ((0.5 * (l + h) + 0.5 * (h - l) * f64::from(*x)) as f32).clamp(lo, hi);
    }
    Ok(Action::Continuous(u))
}
