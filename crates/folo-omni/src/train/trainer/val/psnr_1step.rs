//! Fast zero-clone batched 1-step pixel-space world PSNR validation (`eval_world_val_psnr_1step`)
//! for [`super::super::OmniTrainer`].
//!
//! Runs [`crate::engine::sampler::sample_next_frame_omni_opts`] ONCE per validation batch with
//! `emit_future = false` and `compute_reward_done = false`, matching `WorldEvaluator`'s
//! `val_psnr_1step` determinism, Philox seeds, and full configured-horizon input validation while
//! avoiding weight cloning, redundant perception passes, unused multi-step rollouts, counterfactual
//! probes, and terminal probes.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{ActionSpace, EpisodeTransitions, WorldDataset, psnr};
use folo_world::WorldActionConfig;

use super::super::OmniTrainer;
use super::{U8_TO_NEG_ONE_ONE, append_image_planar_lut, fit_frame};
use crate::engine::sampler::sample_next_frame_omni_opts;
use crate::error::{OmniError, Result};
use crate::model::FoloOmniModel;

/// Finite upper cap (dB) applied to exact-match PSNR (matching `folo_world::eval::MAX_EVAL_PSNR_DB`).
const MAX_EVAL_PSNR_DB: f64 = 100.0;

#[inline]
fn neg_one_to_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let u = ((v.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0 + 0.5).floor();
    u.clamp(0.0, 255.0) as u8
}

struct QualifiedValEpisode {
    ep: usize,
    trans: EpisodeTransitions,
}

impl OmniTrainer {
    /// Evaluate exact deterministic 1-step world rollout PSNR (`val_psnr_1step`) across up to
    /// `cfg.val_episodes` qualifying episodes in batched GPU/CPU passes using borrowed `eval_model`
    /// (zero weight cloning, once-per-step `OmniPerceptionContext`, skipping `FuturePyramid`,
    /// `OmniRewardDoneHead`, unused horizon `2..H` steps, ACS probes, and terminal probes).
    pub(super) fn eval_world_val_psnr_1step(
        &self,
        eval_model: &FoloOmniModel,
        vds: &dyn WorldDataset,
    ) -> Result<Option<f32>> {
        self.cfg.sample.validate()?;
        if vds.is_empty() {
            return Err(OmniError::Invalid("cannot evaluate on an empty WorldDataset".into()));
        }
        let mcfg = eval_model.config();
        let ctx_len = mcfg.context_len;
        let target_w = mcfg.image_size[0] as u32;
        let target_h = mcfg.image_size[1] as u32;
        let target_size = [target_w, target_h];
        let h_steps = self.cfg.val_horizon.max(1);
        let space = vds.action_space();
        let ds_act = WorldActionConfig::from_action_space(space)?;
        if ds_act != mcfg.action {
            return Err(OmniError::Invalid(format!(
                "val_psnr_1step: dataset action config {ds_act:?} does not match model {:?}",
                mcfg.action
            )));
        }

        let mut qualifying = Vec::with_capacity(self.cfg.val_episodes.min(vds.len()));
        for ep in 0..vds.len() {
            if qualifying.len() >= self.cfg.val_episodes {
                break;
            }
            let n = vds.episode_len(ep);
            if n < ctx_len + h_steps {
                continue;
            }
            let trans = vds.get_transitions(ep)?;
            let expected_trans = n - 1;
            match space {
                ActionSpace::Discrete { names } => {
                    let acts = &trans.actions_discrete;
                    if acts.len() != expected_trans {
                        return Err(OmniError::Invalid(format!(
                            "val episode {ep}: discrete actions len {} != expected {expected_trans}",
                            acts.len()
                        )));
                    }
                    let na = names.len() as u32;
                    if let Some(&bad) = acts.iter().find(|&&a| a >= na) {
                        return Err(OmniError::Invalid(format!(
                            "val episode {ep}: discrete action {bad} out of range (num_actions={na})"
                        )));
                    }
                }
                ActionSpace::Continuous { dim, .. } => {
                    let acts = &trans.actions_continuous;
                    let expected_vals = expected_trans.checked_mul(*dim).ok_or_else(|| {
                        OmniError::Invalid(format!(
                            "val episode {ep}: continuous actions length {expected_trans} * {dim} overflows usize"
                        ))
                    })?;
                    if acts.len() != expected_vals {
                        return Err(OmniError::Invalid(format!(
                            "val episode {ep}: continuous actions len {} != expected {expected_vals}",
                            acts.len(),
                        )));
                    }
                    // Validate continuous action finiteness through `0..(ctx_len + h_steps - 1)`
                    // transitions (clamped to available transitions), matching `WorldEvaluator`'s
                    // full configured-horizon rollout checks while executing fast 1-step inference.
                    let check_trans = ctx_len.saturating_add(h_steps).saturating_sub(1).min(expected_trans);
                    for slot in 0..check_trans {
                        let off = slot * *dim;
                        if let Some((dim_i, &v)) =
                            acts[off..off + *dim].iter().enumerate().find(|(_, v)| !v.is_finite())
                        {
                            return Err(OmniError::Invalid(format!(
                                "val episode {ep} (`{}`) transition {slot}: non-finite continuous action[{dim_i}] = {v}",
                                vds.episode_id(ep)
                            )));
                        }
                    }
                }
            }
            if vds.has_rewards()
                && let Some(ref r) = trans.rewards
                && r.len() < expected_trans
            {
                return Err(OmniError::Invalid(format!(
                    "val episode {ep} (`{}`): rewards len {} < expected {expected_trans}",
                    vds.episode_id(ep),
                    r.len()
                )));
            }
            if vds.has_dones()
                && let Some(ref d) = trans.dones
                && d.len() < expected_trans
            {
                return Err(OmniError::Invalid(format!(
                    "val episode {ep} (`{}`): dones len {} < expected {expected_trans}",
                    vds.episode_id(ep),
                    d.len()
                )));
            }
            qualifying.push(QualifiedValEpisode { ep, trans });
        }
        if qualifying.is_empty() {
            return Err(OmniError::Invalid(format!(
                "no episode in dataset had at least context_len ({ctx_len}) + horizon ({h_steps}) frames"
            )));
        }

        let _ng = no_grad();
        let eval_seed = self.cfg.seed ^ 0xE7A2;
        let device = eval_model.device();
        let dtype = eval_model.weight_dtype();
        let (w, h) = (target_w as usize, target_h as usize);
        let plane = w * h;
        let frame_elems = 3 * plane;
        let chunk_b = self.cfg.batch_size.max(1).min(qualifying.len());
        let mut psnr_sum = 0.0f64;
        let mut rgb = vec![0u8; frame_elems];

        with_autocast(false, || -> Result<Option<f32>> {
            for chunk in qualifying.chunks(chunk_b) {
                let k = chunk.len();
                let mut ctx_buf = Vec::with_capacity(k * ctx_len * frame_elems);
                let mut gt_frames = Vec::with_capacity(k);

                for q in chunk {
                    for fi in 0..ctx_len {
                        let img = fit_frame(vds.get_frame(q.ep, fi)?, target_size);
                        append_image_planar_lut(&img, &U8_TO_NEG_ONE_ONE, &mut ctx_buf)?;
                    }
                    gt_frames.push(fit_frame(vds.get_frame(q.ep, ctx_len)?, target_size));
                }

                let mut ctx_batch = Tensor::from_vec(ctx_buf, [k, 3 * ctx_len, h, w])?;
                if dtype != DType::F32 {
                    ctx_batch = ctx_batch.to_dtype(dtype)?;
                }
                if !device.is_cpu() {
                    ctx_batch = ctx_batch.to_device(device)?;
                }

                let act_batch = build_val_action_batch(chunk, &mcfg.action, ctx_len, dtype, device)?;

                let z0_batch = if self.cfg.sample.deterministic_init {
                    Tensor::zeros_with([k, 3, h, w], dtype, device)?
                } else {
                    let mut parts = Vec::with_capacity(k);
                    for q in chunk {
                        let rollout_seed = folo_data::mix_seed(&[eval_seed, q.ep as u64]);
                        let mut step_rng = Rng::seed(folo_data::mix_seed(&[rollout_seed, 0, 0x574F_524C]));
                        parts.push(Tensor::randn_on([1, 3, h, w], 0.0, 1.0, dtype, device, &mut step_rng)?);
                    }
                    if k == 1 { parts.pop().expect("non-empty") } else { Tensor::cat(&parts, 0)? }
                };

                let (sampled, _) = sample_next_frame_omni_opts(
                    eval_model,
                    &ctx_batch,
                    &act_batch,
                    &z0_batch,
                    None,
                    None,
                    None,
                    &self.cfg.sample,
                    false,
                    false,
                )?;

                let raw_cpu = if sampled.raw_frame.dtype() == DType::F32 {
                    sampled.raw_frame.to_device(Device::Cpu)?
                } else {
                    sampled.raw_frame.to_dtype(DType::F32)?.to_device(Device::Cpu)?
                };
                let raw_vals = raw_cpu.to_vec::<f32>()?;
                if !raw_vals.iter().all(|v| v.is_finite()) {
                    return Ok(None);
                }

                for (slot_i, gt_img) in gt_frames.iter().enumerate() {
                    let slice = &raw_vals[slot_i * frame_elems..(slot_i + 1) * frame_elems];
                    let (r, rest) = slice.split_at(plane);
                    let (g, b) = rest.split_at(plane);
                    for px in 0..plane {
                        rgb[px * 3] = neg_one_to_u8(r[px]);
                        rgb[px * 3 + 1] = neg_one_to_u8(g[px]);
                        rgb[px * 3 + 2] = neg_one_to_u8(b[px]);
                    }
                    let pred_img = Image { width: target_w, height: target_h, data: rgb };
                    let raw_p = psnr(&pred_img, gt_img)?;
                    rgb = pred_img.data;
                    let p =
                        if raw_p.is_finite() { raw_p.clamp(0.0, MAX_EVAL_PSNR_DB) } else { MAX_EVAL_PSNR_DB };
                    psnr_sum += p;
                }
            }
            Ok(Some((psnr_sum / qualifying.len() as f64) as f32))
        })
    }
}

fn build_val_action_batch(
    chunk: &[QualifiedValEpisode],
    action_cfg: &WorldActionConfig,
    ctx_len: usize,
    dtype: DType,
    device: Device,
) -> Result<Tensor> {
    let k = chunk.len();
    match *action_cfg {
        WorldActionConfig::Discrete { .. } => {
            let mut vals = Vec::with_capacity(k * ctx_len);
            for q in chunk {
                vals.extend_from_slice(&q.trans.actions_discrete[..ctx_len]);
            }
            let t = if ctx_len > 1 {
                Tensor::from_vec(vals, [k, ctx_len])?
            } else {
                Tensor::from_vec(vals, [k])?
            };
            Ok(if device.is_cpu() { t } else { t.to_device(device)? })
        }
        WorldActionConfig::Continuous { dim } => {
            let mut vals = Vec::with_capacity(k * ctx_len * (dim + 1));
            for q in chunk {
                let acts = &q.trans.actions_continuous;
                for slot in 0..ctx_len {
                    let off = slot * dim;
                    let slice = &acts[off..off + dim];
                    if let Some((dim_i, &v)) = slice.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                        return Err(OmniError::Invalid(format!(
                            "val episode {} transition {slot}: non-finite continuous action[{dim_i}] = {v}",
                            q.ep
                        )));
                    }
                    vals.extend_from_slice(slice);
                    vals.push(1.0);
                }
            }
            let mut t = if ctx_len > 1 {
                Tensor::from_vec(vals, [k, ctx_len, dim + 1])?
            } else {
                Tensor::from_vec(vals, [k, dim + 1])?
            };
            if dtype != DType::F32 {
                t = t.to_dtype(dtype)?;
            }
            Ok(if device.is_cpu() { t } else { t.to_device(device)? })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use folo_api::OmniTrainMode;
    use folo_core::Device;
    use folo_core::rng::Rng;
    use folo_data::world::{ActionSpace, DoneFlag, EpisodeTransitions, WorldDataset};
    use folo_data::{Image, Split};
    use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

    use crate::config::{OmniModelConfig, OmniScale};
    use crate::error::OmniError;
    use crate::model::FoloOmniModel;
    use crate::train::{OmniTrainConfig, OmniTrainer};

    struct ContValDs {
        space: ActionSpace,
        frames: Vec<Image>,
        trans: EpisodeTransitions,
    }
    impl ContValDs {
        fn new(
            n: usize,
            actions_continuous: Vec<f32>,
            rewards: Option<Vec<f32>>,
            dones: Option<Vec<DoneFlag>>,
        ) -> Self {
            Self {
                space: ActionSpace::Continuous {
                    dim: 2,
                    names: vec!["dx".into(), "dy".into()],
                    low: vec![-1.0; 2],
                    high: vec![1.0; 2],
                },
                frames: (0..n)
                    .map(|i| Image { width: 32, height: 32, data: vec![(32 + i * 20) as u8; 32 * 32 * 3] })
                    .collect(),
                trans: EpisodeTransitions {
                    actions_discrete: Vec::new(),
                    actions_continuous,
                    rewards,
                    dones,
                },
            }
        }
    }
    impl WorldDataset for ContValDs {
        fn split(&self) -> Split {
            Split::Val
        }
        fn len(&self) -> usize {
            1
        }
        fn episode_len(&self, _: usize) -> usize {
            self.frames.len()
        }
        fn episode_id(&self, _: usize) -> &str {
            "ep_cont_0"
        }
        fn action_space(&self) -> &ActionSpace {
            &self.space
        }
        fn fps(&self) -> f32 {
            10.0
        }
        fn resolution(&self) -> [u32; 2] {
            [32, 32]
        }
        fn episode_resolution(&self, _: usize) -> [u32; 2] {
            [32, 32]
        }
        fn has_rewards(&self) -> bool {
            self.trans.rewards.is_some()
        }
        fn has_dones(&self) -> bool {
            self.trans.dones.is_some()
        }
        fn get_frame(&self, _: usize, f: usize) -> folo_data::Result<Image> {
            Ok(self.frames[f].clone())
        }
        fn get_transitions(&self, _: usize) -> folo_data::Result<EpisodeTransitions> {
            Ok(self.trans.clone())
        }
        fn get_meta_json(&self, _: usize) -> folo_data::Result<Option<String>> {
            Ok(None)
        }
    }

    #[test]
    fn eval_world_val_psnr_1step_rejects_non_finite_continuous_actions_and_short_aux() {
        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            2,
            2,
            WorldActionConfig::Continuous { dim: 2 },
        )
        .with_reward_done(false);
        let valid_ds: Arc<dyn WorldDataset> =
            Arc::new(ContValDs::new(4, vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.2], None, None));
        let run = |val_ds: Arc<dyn WorldDataset>, val_horizon: usize| {
            let cfg = OmniTrainConfig {
                mode: OmniTrainMode::WorldSelfSupervised,
                epochs: 1,
                batch_size: 2,
                use_ema: false,
                val_every: 1,
                val_episodes: 1,
                val_horizon,
                sample: SampleConfig::new(OdeSolver::Euler, 1),
                device: Device::Cpu,
                ..OmniTrainConfig::default()
            };
            OmniTrainer::new_world(
                FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(721)).unwrap(),
                valid_ds.clone(),
                Some(val_ds),
                cfg,
                None,
            )
            .unwrap()
            .run_validation()
        };
        for (ds, h, needle) in [
            (ContValDs::new(4, vec![0.1, f32::NAN, 0.3, 0.4, -0.5, 0.2], None, None), 1, "transition 0"),
            (
                ContValDs::new(4, vec![0.1, -0.2, f32::INFINITY, 0.4, -0.5, 0.2], None, None),
                1,
                "transition 1",
            ),
            (
                ContValDs::new(5, vec![0.1, -0.2, 0.3, 0.4, f32::NAN, 0.2, -0.1, 0.5], None, None),
                3,
                "transition 2",
            ),
            (ContValDs::new(4, vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.2], Some(vec![0.0]), None), 1, "rewards"),
            (
                ContValDs::new(4, vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.2], None, Some(vec![DoneFlag::Running])),
                1,
                "dones",
            ),
        ] {
            let err = run(Arc::new(ds), h).unwrap_err();
            assert!(
                matches!(err, OmniError::Invalid(ref s) if s.contains(needle)),
                "expected `{needle}`, got {err:?}"
            );
        }
        let m = run(valid_ds.clone(), 1).unwrap();
        assert!(
            m.val_psnr_1step.is_some_and(f32::is_finite)
                && m.val_det_loss.is_none()
                && m.expect_psnr
                && !m.expect_det
        );
    }
}
