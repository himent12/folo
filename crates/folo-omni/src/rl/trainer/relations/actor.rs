//! Encode the replay scores in an ordinary one-layer LayerNorm + SiLU policy.
//! The policy needs no new features, checkpoint fields or runtime operations.

use folo_core::rng::Rng;
use folo_nn::Module;

use super::{Device, RelationPrior, Result, ensure_omni};
use crate::rl::{OmniActorCritic, OmniActorCriticConfig};

impl RelationPrior {
    pub(in crate::rl::trainer) fn actor(
        &self,
        cfg: OmniActorCriticConfig,
        device: Device,
    ) -> Result<Option<OmniActorCritic>> {
        let (outputs, width) = self.weights.dims2()?;
        // The prior stores supported outputs in ascending action order. A missing
        // discrete logit of zero could beat every supported action. A missing
        // continuous command could drive the actuator toward its midpoint.
        if outputs != cfg.action.size() {
            return Ok(None);
        }
        let linear = self.weights.to_device(Device::Cpu)?.to_vec::<f32>()?;
        let products = usize::from(self.conditional.is_some()) * 4;
        let hidden = 2 * width + 4 * products + 2;
        let dim = cfg.feature_dim;
        let mut projection = vec![0.; hidden * dim];
        let mut bias = vec![0.; hidden];
        let mut scores = vec![0.; outputs * hidden];

        // Opposite rows make the hidden mean zero. The two constant rows give
        // a unit baseline variance so LayerNorm scales the linear and quadratic
        // terms almost equally. The local features have magnitude at most three.
        const T: f32 = 1. / 16.;
        bias[hidden - 2] = (hidden as f32 / 2.).sqrt();
        bias[hidden - 1] = -bias[hidden - 2];
        // SiLU(z) - SiLU(-z) = z.
        for j in 0..width {
            let u = 2 * j;
            projection[u * dim + self.start + j] = T;
            projection[(u + 1) * dim + self.start + j] = -T;
            for (row, w) in scores.chunks_exact_mut(hidden).zip(linear.chunks_exact(width)) {
                row[u] = w[j] / T;
                row[u + 1] = -row[u];
            }
        }

        if let Some(pose) = &self.conditional {
            // E(z) = SiLU(z) + SiLU(-z) = z tanh(z/2).
            // (E(t(x+y)) - E(t(x-y))) / (2 t²) = xy + O(t²).
            let coeff = pose.coeff.to_device(Device::Cpu)?.to_vec::<f32>()?;
            for term in 0..4 {
                let x = self.start + pose.goal + (term / 2) * (width / 2);
                let y = self.start + pose.cue + (term % 2) * (width / 2);
                let u = 2 * width + 4 * term;
                for (i, (sx, sy)) in [(T, T), (-T, -T), (T, -T), (-T, T)].into_iter().enumerate() {
                    let at = (u + i) * dim;
                    projection[at + x] += sx;
                    projection[at + y] += sy; // x and y may be the same coordinate
                }
                for (row, w) in scores.chunks_exact_mut(hidden).zip(coeff.as_chunks::<4>().0) {
                    let c = w[term] / (2. * T * T);
                    row[u..u + 4].copy_from_slice(&[c, c, -c, -c]);
                }
            }
        }
        ensure_omni!(scores.iter().all(|v| v.is_finite()), "non-finite replay actor scores");
        let config = cfg.with_q_critic(false).with_num_critics(1).with_num_layers(1).with_hidden_dim(hidden);
        let mut actor = OmniActorCritic::new(config, &mut Rng::seed(0))?;
        actor.actor.set_motion_projection(projection, bias, scores)?;
        actor.to_device(device)?;
        actor.eval();
        Ok(Some(actor))
    }
}
