//! Evaluate candidate policies from pixels on reproducible simulator starts.
//! Never use simulator boxes, class names or event flags to choose an action.

use folo_core::{DType, Device, Tensor};
use folo_data::world::{ActionSpace, Environment, Policy, PolicyKind, ScriptedPolicy, StepOut};
use folo_data::{Image, Rng, mix_seed};
use folo_world::images_to_context_tensor;

use crate::engine::OmniModel;
use crate::error::{Result, ensure_omni};
use crate::rl::features::{object_relations, policy_class_map};
use crate::rl::{OmniActorCritic, OmniRlFeatureMode};

use super::turn::Point;
use super::{MAX_CLASSES, OmniSteeringPolicy, OmniSteeringState, bounded_action};

pub(super) struct Trials<'a, M> {
    pub model: &'a M,
    pub env: &'a dyn Environment,
    pub space: ActionSpace,
    pub steps: usize,
}

pub(super) enum Controllers<'a> {
    Actor(&'a OmniActorCritic),
    Candidates(&'a [OmniSteeringPolicy]),
}

impl<M: OmniModel> Trials<'_, M> {
    // ObjectRelations uses only the current frame. Pack the independent
    // images together, run the codec and one encoder pass, and skip dynamics.
    fn features(&self, images: &[Image]) -> Result<Tensor> {
        let world = self.model.omni_model();
        let [w, h] = self.model.config().image_size;
        let pixels = images_to_context_tensor(images, images.len(), [w, h], self.model.device(), DType::F32)?
            .reshape([images.len(), 3, h as usize, w as usize])?;
        let frames = if self.model.codec().is_pixel_identity() {
            pixels
        } else {
            self.model.codec().encode(&pixels.add_scalar(1.)?.mul_scalar(0.5)?)?
        };
        let inputs = world.encoder.forward_neck_inputs_opt(&frames.to_dtype(world.weight_dtype())?, false)?;
        let neck = world.neck.forward_from_inputs_opt(&inputs, false)?;
        let mode = OmniRlFeatureMode::ObjectRelations;
        let s3 = policy_class_map(world, &neck, None, mode)?;
        Ok(object_relations(&s3, neck.n3.dtype())?.tensor)
    }

    fn start(&self, env: &mut dyn Environment, seed: u64, id: usize) -> StepOut {
        let mut obs = env.reset(mix_seed(&[seed, 0x0A16_C105, id as u64]));
        let mut rng = Rng::derive(&[seed, 0x0A16_AA01, id as u64]);
        let mut warm = ScriptedPolicy::new(PolicyKind::Random { sticky_prob: 0.2 });
        for _ in 1..self.model.config().context_len {
            if obs.done.is_done() {
                break;
            }
            obs = env.step(&warm.act(env.name(), &self.space, &obs.info, &mut rng));
        }
        obs
    }

    pub fn steady(
        &self,
        u: &[f32],
        seed: u64,
        starts: usize,
        mut paths: Option<&mut Vec<Vec<Point>>>,
    ) -> Result<Vec<f64>> {
        let action = bounded_action(&self.space, u.to_vec())?;
        let nc = self.model.omni_model().config().num_classes;
        let mut env = self.env.clone_box();
        let mut scores = Vec::with_capacity(starts);
        let mut images = Vec::new();
        for i in 0..starts {
            let mut obs = self.start(&mut *env, seed, i);
            let mut score = 0.;
            images.clear();
            for t in 0..=self.steps {
                if paths.is_some() && t.is_multiple_of(3) && images.len() < 32 {
                    images.push(obs.frame);
                }
                if obs.done.is_done() || t == self.steps {
                    break;
                }
                obs = env.step(&action);
                score += f64::from(obs.reward);
            }
            ensure_omni!(score.is_finite(), "non-finite steady return");
            scores.push(score);
            if let Some(traces) = paths.as_deref_mut() {
                let features = self.features(&images)?;
                let data = features.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
                let mut path = Vec::with_capacity(images.len() * nc.min(MAX_CLASSES));
                for row in data.chunks_exact(features.dims()[1]) {
                    for j in 0..nc.min(MAX_CLASSES) {
                        path.push([row[j], row[nc + j]])
                    }
                }
                traces.push(path);
            }
        }
        Ok(scores)
    }

    // Pack different candidates in the same forward pass. Each candidate
    // visits exactly the same start ids regardless of batch boundaries.
    pub fn scores(&self, controllers: Controllers<'_>, seed: u64, starts: usize) -> Result<Vec<Vec<f64>>> {
        let count = match controllers {
            Controllers::Actor(_) => 1,
            Controllers::Candidates(p) => p.len(),
        };
        let mut scores = vec![vec![0.; starts]; count];
        for first in (0..count * starts).step_by(32) {
            let b = (count * starts - first).min(32);
            let mut envs = Vec::with_capacity(b);
            let mut images = Vec::with_capacity(b);
            let mut states = vec![OmniSteeringState::default(); b];
            let mut done = Vec::with_capacity(b);
            for i in 0..b {
                let mut env = self.env.clone_box();
                let obs = self.start(&mut *env, seed, (first + i) % starts);
                envs.push(env);
                images.push(obs.frame);
                done.push(obs.done.is_done());
            }
            for _ in 0..self.steps {
                if done.iter().all(|x| *x) {
                    break;
                }
                let f = self.features(&images)?;
                let actions = match controllers {
                    Controllers::Actor(ac) => {
                        ac.forward_actor(&f.to_dtype(ac.weight_dtype())?)?.greedy_actions(&self.space)?
                    }
                    Controllers::Candidates(p) => {
                        let buf = f.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
                        buf.chunks_exact(f.dims()[1])
                            .enumerate()
                            .map(|(i, row)| p[(first + i) / starts].action(&self.space, row, &mut states[i]))
                            .collect::<Result<Vec<_>>>()?
                    }
                };
                for i in 0..b {
                    if done[i] {
                        continue;
                    }
                    let obs = envs[i].step(&actions[i]);
                    let score = &mut scores[(first + i) / starts][(first + i) % starts];
                    *score += f64::from(obs.reward);
                    ensure_omni!(score.is_finite(), "non-finite controller return");
                    images[i] = obs.frame;
                    done[i] = obs.done.is_done();
                }
            }
        }
        Ok(scores)
    }
}
