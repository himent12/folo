//! Batched rollout state ([`BatchedRolloutState`]) and per-step output ([`BatchedRolloutStep`])
//! types with single-transfer CPU decoding helpers.

use folo_core::{DType, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::DoneFlag;

use super::helpers::ensure_tight_dense;
use crate::codec::{neg_one_tensor_to_image, neg_one_tensor_to_image_checked, tensor_all_finite};
use crate::error::{Result, WorldError};
use crate::model::symexp_f32;
use crate::rollout::RolloutState;

/// Snapshot of a [`crate::BatchedRolloutEngine`]'s device-resident batched context buffer, action
/// history ring, optional recurrent spatial memory state, batch size, step count, and Philox RNG
/// stream.
///
/// Cloning a [`BatchedRolloutState`] is O(1) (shared immutable tensor storage + counters), making
/// counterfactual tree branching instantaneous and deterministic.
#[derive(Debug, Clone)]
pub struct BatchedRolloutState {
    /// Device-resident context tensor `[B, C_z * L, H_z, W_z]` (`[-1.0, 1.0]` RGB for
    /// [`crate::PixelIdentityCodec`], or scaled codec latent space for [`crate::LatentFlowWorldModel`]).
    pub context: Tensor,
    /// Device-resident rolling action history (`[B, L]` `U32` for discrete, `[B, L, dim + 1]` for
    /// continuous), right-aligned so `narrow(1, 1, L - 1)` yields the `L - 1` actions immediately
    /// preceding the next step.
    pub action_history: Tensor,
    /// Optional device-resident recurrent spatial memory state `[B, C_mem, H_b, W_b]` (`None` for
    /// stateless Markov models where [`crate::WorldModel::memory_shape`] returns `None`).
    pub memory: Option<Tensor>,
    /// Number of parallel trajectories (`B >= 1`).
    pub batch_size: usize,
    /// Number of transitions stepped since the last reset.
    pub step: u64,
    /// Base Philox seed for sampling noise.
    pub seed: u64,
    /// Monotonic counter deriving each step's Philox noise stream.
    pub rng_counter: u64,
}

impl BatchedRolloutState {
    /// Extract a single trajectory `branch` (`0..self.batch_size`) as a tight, zero-offset
    /// single-stream [`RolloutState`] suitable for [`crate::RolloutEngine::restore_state`] or
    /// [`crate::BatchedRolloutEngine::reset_from_rollout_state`].
    pub fn branch_state(&self, branch: usize) -> Result<RolloutState> {
        let ctx_b = self.context.dims().first().copied().unwrap_or(0);
        if self.batch_size == 0 || ctx_b != self.batch_size {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutState::branch_state: inconsistent batch_size {} vs context dims {:?}",
                self.batch_size,
                self.context.dims()
            )));
        }
        let ah_b = self.action_history.dims().first().copied().unwrap_or(0);
        if ah_b != self.batch_size {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutState::branch_state: inconsistent batch_size {} vs action_history dims {:?}",
                self.batch_size,
                self.action_history.dims()
            )));
        }
        if let Some(ref m) = self.memory {
            let mem_b = m.dims().first().copied().unwrap_or(0);
            if mem_b != self.batch_size {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutState::branch_state: inconsistent batch_size {} vs memory dims {:?}",
                    self.batch_size,
                    m.dims()
                )));
            }
        }
        if branch >= self.batch_size {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutState::branch_state: branch {branch} out of range 0..{}",
                self.batch_size
            )));
        }
        let _ng = no_grad();
        let context = ensure_tight_dense(&self.context.narrow(0, branch, 1)?)?;
        let action_history = ensure_tight_dense(&self.action_history.narrow(0, branch, 1)?)?;
        let memory = match &self.memory {
            Some(m) => Some(ensure_tight_dense(&m.narrow(0, branch, 1)?)?),
            None => None,
        };
        Ok(RolloutState {
            context,
            action_history,
            memory,
            step: self.step,
            seed: self.seed,
            rng_counter: self.rng_counter,
        })
    }
}

/// Output of one batched autoregressive transition ([`crate::BatchedRolloutEngine::step_batch`] or
/// [`crate::BatchedRolloutEngine::step_batch_latents`]).
#[derive(Debug, Clone)]
pub struct BatchedRolloutStep {
    /// Device-resident predicted RGB frames `[B, 3, H, W]` in `[-1.0, 1.0]`, or `None` when pixel
    /// decoding was skipped via [`crate::BatchedRolloutEngine::step_batch_latents`].
    pub frames: Option<Tensor>,
    /// Pre-clamp sampled latents `[B, C_z, H_z, W_z]` directly from the ODE integrator so planners
    /// and evaluators can detect `NaN`/`±inf` before clamping or RGB decoding, or decode selected
    /// branches lazily with [`crate::BatchedRolloutEngine::decode_latents`].
    pub raw_latents: Tensor,
    /// Optional device-resident symlog rewards `[B, 1]`.
    pub reward_tensor: Option<Tensor>,
    /// Optional device-resident 2-class done logits `[B, 2]` (`[running, terminated]`).
    pub done_logits: Option<Tensor>,
    /// 1-based step index after applying the action batch.
    pub step: u64,
}

impl BatchedRolloutStep {
    /// Number of parallel trajectories `B` in this step output.
    pub fn batch_size(&self) -> usize {
        self.raw_latents.dims().first().copied().unwrap_or(0)
    }

    /// Download and invert symlog reward scalars for all `B` branches in a single CPU transfer.
    ///
    /// Returns [`WorldError::Invalid`] if `reward_tensor` has an unexpected shape, contains any
    /// non-finite prediction, or overflows `f32` under `symexp`.
    pub fn rewards(&self) -> Result<Option<Vec<f32>>> {
        let Some(ref t) = self.reward_tensor else {
            return Ok(None);
        };
        let b = self.batch_size();
        if b == 0 || (t.dims() != [b, 1] && t.dims() != [b]) {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutStep::rewards: expected reward_tensor shape [{b}, 1] or [{b}], got {:?}",
                t.dims()
            )));
        }
        let vals = t.to_dtype(DType::F32)?.to_vec::<f32>()?;
        let mut rewards = Vec::with_capacity(vals.len());
        for (branch, raw) in vals.into_iter().enumerate() {
            if !raw.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutStep::rewards: branch {branch} contains non-finite symlog reward ({raw})"
                )));
            }
            let decoded = symexp_f32(raw);
            if !decoded.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutStep::rewards: branch {branch} symexp({raw}) overflowed to non-finite ({decoded})"
                )));
            }
            rewards.push(decoded);
        }
        Ok(Some(rewards))
    }

    /// Download 2-class done logits for all `B` branches in a single CPU transfer and compute
    /// numerically stable `P(terminated) = softmax(done_logits)[..., 1]`.
    ///
    /// Returns [`WorldError::Invalid`] if `done_logits` has an unexpected shape or contains any
    /// non-finite (`NaN`/`±inf`) logit.
    pub fn done_probs(&self) -> Result<Option<Vec<f32>>> {
        let Some(vals) = self.download_done_logits("done_probs")? else {
            return Ok(None);
        };
        let mut probs = Vec::with_capacity(vals.len() / 2);
        for (branch, &[l0, l1]) in vals.as_chunks::<2>().0.iter().enumerate() {
            if !l0.is_finite() || !l1.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutStep::done_probs: branch {branch} contains non-finite logits ({l0}, {l1})"
                )));
            }
            // Compute in f64 so `l0 - l1` cannot overflow even at extreme finite f32 magnitudes.
            let diff = f64::from(l0) - f64::from(l1);
            let p = if diff >= 0.0 {
                let e = (-diff).exp();
                e / (1.0 + e)
            } else {
                1.0 / (1.0 + diff.exp())
            };
            probs.push(p as f32);
        }
        Ok(Some(probs))
    }

    /// Download 2-class done logits for all `B` branches in a single CPU transfer and decode each
    /// branch into a [`DoneFlag`] (`Terminated` iff `logit_terminated > logit_running`).
    ///
    /// Returns [`WorldError::Invalid`] if `done_logits` has an unexpected shape or contains any
    /// non-finite (`NaN`/`±inf`) logit.
    pub fn dones(&self) -> Result<Option<Vec<DoneFlag>>> {
        let Some(vals) = self.download_done_logits("dones")? else {
            return Ok(None);
        };
        let mut flags = Vec::with_capacity(vals.len() / 2);
        for (branch, &[l0, l1]) in vals.as_chunks::<2>().0.iter().enumerate() {
            if !l0.is_finite() || !l1.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "BatchedRolloutStep::dones: branch {branch} contains non-finite logits ({l0}, {l1})"
                )));
            }
            flags.push(if l1 > l0 { DoneFlag::Terminated } else { DoneFlag::Running });
        }
        Ok(Some(flags))
    }

    /// Download and convert the decoded RGB frame for trajectory `branch` (`0..B`) into an [`Image`].
    ///
    /// Returns [`WorldError::Invalid`] if `branch >= B` or if [`Self::frames`] is `None` (produced
    /// by [`crate::BatchedRolloutEngine::step_batch_latents`]).
    pub fn frame_image(&self, branch: usize) -> Result<Image> {
        let frames = self.require_frames("frame_image", branch)?;
        let single = frames.narrow(0, branch, 1)?;
        neg_one_tensor_to_image(&single)
    }

    /// Download and convert the decoded RGB frame for trajectory `branch` (`0..B`) into an [`Image`],
    /// returning `Ok(None)` if either that branch's [`Self::raw_latents`] (pre-clamp) or
    /// [`Self::frames`] contains any non-finite value (`NaN`/`±inf`).
    pub fn frame_image_checked(&self, branch: usize) -> Result<Option<Image>> {
        let frames = self.require_frames("frame_image_checked", branch)?;
        let raw_single = self.raw_latents.narrow(0, branch, 1)?;
        if !tensor_all_finite(&raw_single)? {
            return Ok(None);
        }
        let single = frames.narrow(0, branch, 1)?;
        neg_one_tensor_to_image_checked(&single)
    }

    /// Download and convert all `B` decoded RGB frames in a single CPU transfer.
    pub fn frame_images(&self) -> Result<Vec<Image>> {
        let Some(ref frames) = self.frames else {
            return Err(WorldError::Invalid(
                "BatchedRolloutStep::frame_images: frames were not decoded for this step (use step_batch or BatchedRolloutEngine::decode_latents)".into(),
            ));
        };
        let (b, c, h, w) = frames.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "BatchedRolloutStep::frame_images: expected [B, 3, H, W], got {:?}",
                frames.dims()
            ))
        })?;
        if b == 0 || c != 3 || h == 0 || w == 0 {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutStep::frame_images: shape [{b}, {c}, {h}, {w}] does not match [B>0, 3, H>0, W>0]"
            )));
        }
        let vals = frames.to_dtype(DType::F32)?.to_vec::<f32>()?;
        let plane = h * w;
        let stride = 3 * plane;
        let mut images = Vec::with_capacity(b);
        for chunk in vals.chunks_exact(stride) {
            let (r, rest) = chunk.split_at(plane);
            let (g, bl) = rest.split_at(plane);
            let mut rgb = vec![0u8; stride];
            for i in 0..plane {
                rgb[i * 3] = neg_one_to_u8(r[i]);
                rgb[i * 3 + 1] = neg_one_to_u8(g[i]);
                rgb[i * 3 + 2] = neg_one_to_u8(bl[i]);
            }
            images.push(Image { width: w as u32, height: h as u32, data: rgb });
        }
        Ok(images)
    }

    /// Download and convert all `B` decoded RGB frames in a single CPU transfer (plus one transfer
    /// for `raw_latents` to catch pre-clamp non-finites), returning `(all_finite, image)` per
    /// branch.
    ///
    /// When `all_finite == false`, `image` still holds the `neg_one_to_u8`-clamped fallback frame
    /// (matching [`crate::RolloutStep::frame_image_checked`] + [`crate::RolloutStep::frame_image`]).
    pub(crate) fn frame_images_checked(&self) -> Result<Vec<(bool, Image)>> {
        let Some(ref frames) = self.frames else {
            return Err(WorldError::Invalid(
                "BatchedRolloutStep::frame_images_checked: frames were not decoded for this step".into(),
            ));
        };
        let (b, c, h, w) = frames.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "BatchedRolloutStep::frame_images_checked: expected [B, 3, H, W], got {:?}",
                frames.dims()
            ))
        })?;
        if b == 0 || c != 3 || h == 0 || w == 0 {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutStep::frame_images_checked: shape [{b}, {c}, {h}, {w}] does not match [B>0, 3, H>0, W>0]"
            )));
        }
        let raw_b = self.raw_latents.dims().first().copied().unwrap_or(0);
        if raw_b != b || self.raw_latents.numel() == 0 || !self.raw_latents.numel().is_multiple_of(b) {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutStep::frame_images_checked: raw_latents shape {:?} incompatible with batch {b}",
                self.raw_latents.dims()
            )));
        }
        let frame_vals = if frames.dtype() == DType::F32 {
            frames.to_vec::<f32>()?
        } else {
            frames.to_dtype(DType::F32)?.to_vec::<f32>()?
        };
        let aliased = self.raw_latents.id() == frames.id();
        let raw_finite: Vec<bool> = if aliased {
            vec![true; b]
        } else {
            let raw_vals = if self.raw_latents.dtype() == DType::F32 {
                self.raw_latents.to_vec::<f32>()?
            } else {
                self.raw_latents.to_dtype(DType::F32)?.to_vec::<f32>()?
            };
            let raw_stride = raw_vals.len() / b;
            raw_vals
                .chunks_exact(raw_stride)
                .map(|raw_chunk| raw_chunk.iter().all(|v| v.is_finite()))
                .collect()
        };
        let plane = h * w;
        let stride = 3 * plane;
        let mut out = Vec::with_capacity(b);
        for (raw_ok, chunk) in raw_finite.into_iter().zip(frame_vals.chunks_exact(stride)) {
            let mut finite = raw_ok;
            let (r, rest) = chunk.split_at(plane);
            let (g, bl) = rest.split_at(plane);
            let mut rgb = vec![0u8; stride];
            for i in 0..plane {
                let (rv, gv, bv) = (r[i], g[i], bl[i]);
                if finite && (!rv.is_finite() || !gv.is_finite() || !bv.is_finite()) {
                    finite = false;
                }
                rgb[i * 3] = neg_one_to_u8(rv);
                rgb[i * 3 + 1] = neg_one_to_u8(gv);
                rgb[i * 3 + 2] = neg_one_to_u8(bv);
            }
            out.push((finite, Image { width: w as u32, height: h as u32, data: rgb }));
        }
        Ok(out)
    }

    /// Download and invert symlog reward scalars for all `B` branches in a single CPU transfer,
    /// preserving non-finite values so evaluators can invalidate `reward_mae` per active branch
    /// (matching [`crate::RolloutStep::reward`]) instead of aborting on an inactive/diverged slot.
    pub(crate) fn rewards_raw(&self) -> Result<Option<Vec<f32>>> {
        let Some(ref t) = self.reward_tensor else {
            return Ok(None);
        };
        let b = self.batch_size();
        if b == 0 || (t.dims() != [b, 1] && t.dims() != [b]) {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutStep::rewards_raw: expected reward_tensor shape [{b}, 1] or [{b}], got {:?}",
                t.dims()
            )));
        }
        let vals = if t.dtype() == DType::F32 {
            t.to_vec::<f32>()?
        } else {
            t.to_dtype(DType::F32)?.to_vec::<f32>()?
        };
        Ok(Some(vals.into_iter().map(symexp_f32).collect()))
    }

    /// Download 2-class done logits for all `B` branches in a single CPU transfer and decode each
    /// branch with evaluator semantics (`None` on indeterminate `NaN` / matching-sign infinities,
    /// `Some(DoneFlag)` otherwise, matching [`crate::RolloutStep::done_checked`]).
    pub(crate) fn dones_checked(&self) -> Result<Option<Vec<Option<DoneFlag>>>> {
        let Some(vals) = self.download_done_logits("dones_checked")? else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(vals.len() / 2);
        for &[running, done] in vals.as_chunks::<2>().0 {
            if (f64::from(done) - f64::from(running)).is_nan() {
                out.push(None);
            } else {
                out.push(Some(if done > running { DoneFlag::Terminated } else { DoneFlag::Running }));
            }
        }
        Ok(Some(out))
    }

    fn download_done_logits(&self, caller: &str) -> Result<Option<Vec<f32>>> {
        let Some(ref t) = self.done_logits else {
            return Ok(None);
        };
        let b = self.batch_size();
        if b == 0 || t.dims() != [b, 2] {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutStep::{caller}: expected done_logits shape [{b}, 2], got {:?}",
                t.dims()
            )));
        }
        let vals = t.to_dtype(DType::F32)?.to_vec::<f32>()?;
        Ok(Some(vals))
    }

    fn require_frames(&self, caller: &str, branch: usize) -> Result<&Tensor> {
        let Some(ref frames) = self.frames else {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutStep::{caller}: frames were not decoded for this step (use step_batch or BatchedRolloutEngine::decode_latents)"
            )));
        };
        let (b, c, _, _) = frames.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "BatchedRolloutStep::{caller}: expected frames shape [B, 3, H, W], got {:?}",
                frames.dims()
            ))
        })?;
        if c != 3 {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutStep::{caller}: expected 3 channels, got {c}"
            )));
        }
        if branch >= b {
            return Err(WorldError::Invalid(format!(
                "BatchedRolloutStep::{caller}: branch {branch} out of range 0..{b}"
            )));
        }
        Ok(frames)
    }
}

#[inline]
fn neg_one_to_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let u = ((v.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0 + 0.5).floor();
    u.clamp(0.0, 255.0) as u8
}
