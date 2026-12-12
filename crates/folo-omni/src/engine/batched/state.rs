//! Batched rollout state ([`BatchedOmniState`]) and per-step output ([`BatchedOmniStep`])
//! types with single-transfer CPU decoding helpers.

use folo_core::{DType, Device, Tensor, TensorId, no_grad};
use folo_data::Image;
use folo_data::world::DoneFlag;
use folo_world::codec::{neg_one_tensor_to_image_checked, tensor_all_finite};
use folo_world::neg_one_tensor_to_image;

use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, FuturePyramid};

use super::super::helpers::{
    PrevN3Tag, check_wasm_gpu_readback, done_and_alive_probs_f64, ensure_tight_dense,
    future_pyramid_weights_sig, neg_one_to_u8,
};
use super::super::rollout::OmniRolloutState;
use super::super::{decode_symlog_rewards, download_pair_f32, map_future_pyramid};

/// Vision → World perception prior strategy for multi-step imagination inside
/// [`super::BatchedOmniRolloutEngine`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum BatchedPriorMode {
    /// Run `OmniPerceptionEncoder + OmniNeck` on imagined frames at every step (100% bit-exact
    /// backward-compatible default).
    #[default]
    FullEncode,
    /// On imagination steps `h >= 1` (after step 0 encodes the real root frame), build
    /// [`crate::OmniPerceptionContext`] directly from the preceding step's V-JEPA-aligned
    /// [`FuturePyramid`] (`state.last_future`) inside a dedicated cached [`folo_gpu::ForwardPlans`]
    /// slot — skipping `OmniPerceptionEncoder` and `OmniNeck` completely.
    ///
    /// Falls back cleanly to [`Self::FullEncode`] on step 0, when `state.last_future` is absent or
    /// invalidated, or when `neck_c5 != enc_c5`.
    FuturePyramidReuse,
}

/// Tamper-proof provenance tag authenticating [`BatchedOmniState::last_future`] against the
/// originating engine, unmodified `context`, all three [`FuturePyramid`] tensors (`f3`, `f4`,
/// `f5`) by `(TensorId, storage_version)`, and live world/perception weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FuturePyramidTag {
    pub(crate) engine_id: u64,
    pub(crate) context_id: TensorId,
    pub(crate) context_version: u64,
    pub(crate) f3: (TensorId, u64),
    pub(crate) f4: (TensorId, u64),
    pub(crate) f5: (TensorId, u64),
    pub(crate) weights_sig: u64,
}

impl FuturePyramidTag {
    /// Mint a [`FuturePyramidTag`] binding `future` to `(engine_id, context)` with `weights_sig`.
    #[inline]
    pub(crate) fn new_with_sig(
        engine_id: u64,
        context: &Tensor,
        future: &FuturePyramid,
        weights_sig: u64,
    ) -> Self {
        Self {
            engine_id,
            context_id: context.id(),
            context_version: context.storage_version(),
            f3: (future.f3.id(), future.f3.storage_version()),
            f4: (future.f4.id(), future.f4.storage_version()),
            f5: (future.f5.id(), future.f5.storage_version()),
            weights_sig,
        }
    }

    /// Validate `self` against `(context, future, omni)` (for read-only planner extractors that do
    /// not hold `engine_id`).
    pub(crate) fn matches_tensors_and_weights(
        &self,
        context: &Tensor,
        future: &FuturePyramid,
        omni: &FoloOmniModel,
    ) -> bool {
        self.context_id == context.id()
            && self.context_version == context.storage_version()
            && self.f3 == (future.f3.id(), future.f3.storage_version())
            && self.f4 == (future.f4.id(), future.f4.storage_version())
            && self.f5 == (future.f5.id(), future.f5.storage_version())
            && self.weights_sig == future_pyramid_weights_sig(omni)
    }
}

/// Tamper-proof provenance tag authenticating [`BatchedOmniState::prev_future_f3`] (approximate
/// P3 neck feature carried across consecutive [`BatchedPriorMode::FuturePyramidReuse`] steps,
/// strictly separated from exact encoder+neck [`BatchedOmniState::prev_n3`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrevFutureF3Tag {
    pub(crate) engine_id: u64,
    pub(crate) context_id: TensorId,
    pub(crate) context_version: u64,
    pub(crate) f3_id: TensorId,
    pub(crate) f3_version: u64,
    pub(crate) weights_sig: u64,
}

impl PrevFutureF3Tag {
    /// Mint a [`PrevFutureF3Tag`] binding `prev_future_f3` to `(engine_id, context)` with `weights_sig`.
    #[inline]
    pub(crate) fn new_with_sig(
        engine_id: u64,
        context: &Tensor,
        prev_future_f3: &Tensor,
        weights_sig: u64,
    ) -> Self {
        Self {
            engine_id,
            context_id: context.id(),
            context_version: context.storage_version(),
            f3_id: prev_future_f3.id(),
            f3_version: prev_future_f3.storage_version(),
            weights_sig,
        }
    }

    /// Validate `self` against `(context, prev_future_f3, omni)` (for read-only planner extractors).
    pub(crate) fn matches_tensors_and_weights(
        &self,
        context: &Tensor,
        prev_future_f3: &Tensor,
        omni: &FoloOmniModel,
    ) -> bool {
        self.context_id == context.id()
            && self.context_version == context.storage_version()
            && self.f3_id == prev_future_f3.id()
            && self.f3_version == prev_future_f3.storage_version()
            && self.weights_sig == future_pyramid_weights_sig(omni)
    }
}

/// Snapshot of a [`super::BatchedOmniRolloutEngine`]'s device-resident batched context ring,
/// action history ring, optional recurrent spatial memory, latest batched [`FuturePyramid`],
/// batch size, step count, and Philox RNG stream.
///
/// Cloning is O(1) (shared immutable tensor storage + counters).
#[derive(Debug, Clone)]
pub struct BatchedOmniState {
    /// Device-resident context tensor `[B, C_z * L, H_op, W_op]`.
    pub context: Tensor,
    /// Device-resident rolling action history (`[B, L]` `U32` or `[B, L, dim + 1]`).
    pub action_history: Tensor,
    /// Optional device-resident recurrent spatial memory `[B, C_mem, H_op/8, W_op/8]`.
    pub memory: Option<Tensor>,
    /// Optional device-resident batched [`FuturePyramid`] `[B, ...]`.
    pub last_future: Option<FuturePyramid>,
    /// Tamper-proof provenance tag authenticating `last_future.{f3, f4, f5}`, `context`,
    /// `engine_id`, and live world/perception weights before reusing `last_future`.
    pub(crate) last_future_tag: Option<FuturePyramidTag>,
    /// Optional cached exact P3 neck feature `n3(c_prev)` (`[B, neck_c3, H_op/8, W_op/8]`)
    /// produced strictly by `OmniPerceptionEncoder + OmniNeck` (`FullEncode` or `reset_*`).
    pub(crate) prev_n3: Option<Tensor>,
    /// Provenance tag validating that exact `prev_n3` matches this engine, `context`, and live
    /// perception weights.
    pub(crate) prev_n3_tag: Option<PrevN3Tag>,
    /// Optional cached approximate P3 feature `f3(c_prev)` (`[B, neck_c3, H_op/8, W_op/8]`)
    /// carried across [`BatchedPriorMode::FuturePyramidReuse`] steps, kept strictly separate from
    /// exact [`Self::prev_n3`] so `FullEncode` and exact RL extraction never consume approximate `f3`.
    pub(crate) prev_future_f3: Option<Tensor>,
    /// Provenance tag validating `prev_future_f3` against this engine, `context`, tensor version,
    /// and live world/perception weights.
    pub(crate) prev_future_f3_tag: Option<PrevFutureF3Tag>,
    /// True immediately after a single-root broadcast reset (`reset_broadcast`,
    /// `reset_tensor_broadcast`, `reset_from_rollout_state`) so step 0 runs perception once at
    /// `B = 1` and tiles across `B` branches; cleared after stepping.
    pub(crate) broadcast_root: bool,
    /// Tamper-proof `(engine_id, context.id(), context.storage_version())` tag verifying that
    /// `broadcast_root` still corresponds to an unmodified broadcast context across `restore_state`.
    pub(crate) broadcast_root_tag: Option<(u64, TensorId, u64)>,
    /// Number of parallel trajectories `B >= 1`.
    pub batch_size: usize,
    /// Number of transitions stepped since the last reset.
    pub step: u64,
    /// Base Philox seed for sampling noise.
    pub seed: u64,
    /// Monotonic counter deriving each step's Philox noise stream.
    pub philox_counter: u64,
}

impl BatchedOmniState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_reset(
        context: Tensor,
        action_history: Tensor,
        memory: Option<Tensor>,
        prev_n3: Option<Tensor>,
        prev_n3_tag: Option<PrevN3Tag>,
        broadcast_root_tag: Option<(u64, TensorId, u64)>,
        batch_size: usize,
        seed: u64,
    ) -> Self {
        Self {
            context,
            action_history,
            memory,
            last_future: None,
            last_future_tag: None,
            prev_n3,
            prev_n3_tag,
            prev_future_f3: None,
            prev_future_f3_tag: None,
            broadcast_root: broadcast_root_tag.is_some(),
            broadcast_root_tag,
            batch_size,
            step: 0,
            seed,
            philox_counter: 0,
        }
    }

    pub(super) fn has_valid_last_future(&self, engine_id: u64, future_weights_sig: Option<u64>) -> bool {
        matches!(
            (&self.last_future, self.last_future_tag, future_weights_sig),
            (Some(fp), Some(tag), Some(sig))
                if tag == FuturePyramidTag::new_with_sig(engine_id, &self.context, fp, sig)
        )
    }

    pub(super) fn has_valid_prev_future_f3(&self, engine_id: u64, future_weights_sig: Option<u64>) -> bool {
        matches!(
            (&self.prev_future_f3, self.prev_future_f3_tag, future_weights_sig),
            (Some(pf3), Some(tag), Some(sig))
                if tag == PrevFutureF3Tag::new_with_sig(engine_id, &self.context, pf3, sig)
        )
    }

    /// Extract a single trajectory `branch` (`0..self.batch_size`) as a tight, zero-offset
    /// [`OmniRolloutState`].
    pub fn branch_state(&self, branch: usize) -> Result<OmniRolloutState> {
        let ctx_b = self.context.dims().first().copied().unwrap_or(0);
        if self.batch_size == 0 || ctx_b != self.batch_size {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniState::branch_state: inconsistent batch_size {} vs context dims {:?}",
                self.batch_size,
                self.context.dims()
            )));
        }
        if branch >= self.batch_size {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniState::branch_state: branch {branch} out of range 0..{}",
                self.batch_size
            )));
        }
        let _ng = no_grad();
        let slice = |t: &Tensor| ensure_tight_dense(&t.narrow(0, branch, 1)?);
        Ok(OmniRolloutState {
            context: slice(&self.context)?,
            action_history: slice(&self.action_history)?,
            memory: self.memory.as_ref().map(slice).transpose()?,
            last_future: self.last_future.as_ref().map(|fp| map_future_pyramid(fp, slice)).transpose()?,
            prev_n3: self.prev_n3.as_ref().map(slice).transpose()?,
            prev_n3_tag: None,
            step: self.step,
            seed: self.seed,
            philox_counter: self.philox_counter,
        })
    }
}

/// Output of one batched autoregressive transition ([`super::BatchedOmniRolloutEngine::step_batch`]
/// or [`super::BatchedOmniRolloutEngine::step_batch_latents`]).
#[derive(Debug, Clone)]
pub struct BatchedOmniStep {
    /// Device-resident predicted RGB frames `[B, 3, H, W]` in `[-1.0, 1.0]`, or `None` when
    /// pixel decoding was skipped via `step_batch_latents`.
    pub frames: Option<Tensor>,
    /// Pre-clamp sampled latents `[B, C_z, H_op, W_op]` directly from the ODE integrator.
    pub raw_latents: Tensor,
    /// Optional device-resident symlog rewards `[B, 1]`.
    pub reward_tensor: Option<Tensor>,
    /// Optional device-resident 2-class done logits `[B, 2]` (`[running, done]`).
    pub done_logits: Option<Tensor>,
    /// Optional device-resident batched [`FuturePyramid`] (`[B, ...]`) for zero-pixel-decode
    /// anticipatory detection across all `B` branches.
    pub future_pyramid: Option<FuturePyramid>,
    /// 1-based step index after applying the action batch.
    pub step: u64,
}

/// Active-lane decoded rewards and full-precision `f64` `(P(done), P(alive))` probabilities.
pub(crate) struct ActiveBatchScores {
    pub rewards: Vec<f32>,
    pub done_probs_f64: Vec<f64>,
    pub alive_probs_f64: Vec<f64>,
}

impl BatchedOmniStep {
    /// Number of parallel trajectories `B` in this step output.
    pub fn batch_size(&self) -> usize {
        self.raw_latents.dims().first().copied().unwrap_or(0)
    }

    /// Download and invert symlog reward scalars for all `B` branches in a single CPU transfer.
    pub fn rewards(&self) -> Result<Option<Vec<f32>>> {
        let Some(ref t) = self.reward_tensor else {
            return Ok(None);
        };
        check_wasm_gpu_readback(t.device(), "BatchedOmniStep::rewards")?;
        let b = self.batch_size();
        if b == 0 || (t.dims() != [b, 1] && t.dims() != [b]) {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniStep::rewards: expected shape [{b}, 1] or [{b}], got {:?}",
                t.dims()
            )));
        }
        let vals = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
        Ok(Some(decode_symlog_rewards(&vals, "BatchedOmniStep::rewards")?))
    }

    /// Download 2-class done logits for all `B` branches in a single CPU transfer and compute
    /// numerically stable `f64` `P(terminated)` in `[0.0, 1.0]`.
    pub fn done_probs(&self) -> Result<Option<Vec<f32>>> {
        let Some(vals) = self.download_done_logits("done_probs")? else {
            return Ok(None);
        };
        vals.as_chunks::<2>()
            .0
            .iter()
            .map(|&[l0, l1]| Ok(done_and_alive_probs_f64(l0, l1, "BatchedOmniStep::done_probs")?.0 as f32))
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    /// Download 2-class done logits for all `B` branches and decode each into [`DoneFlag`].
    pub fn dones(&self) -> Result<Option<Vec<DoneFlag>>> {
        let Some(vals) = self.download_done_logits("dones")? else {
            return Ok(None);
        };
        vals.as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .map(|(branch, &[l0, l1])| {
                if !l0.is_finite() || !l1.is_finite() {
                    return Err(OmniError::Invalid(format!(
                        "BatchedOmniStep::dones: branch {branch} contains non-finite logits ({l0}, {l1})"
                    )));
                }
                Ok(if l1 > l0 { DoneFlag::Terminated } else { DoneFlag::Running })
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    /// Download and convert the decoded RGB frame for trajectory `branch` (`0..B`) into an [`Image`].
    pub fn frame_image(&self, branch: usize) -> Result<Image> {
        let frames = self.require_frames("frame_image", branch)?;
        check_wasm_gpu_readback(frames.device(), "BatchedOmniStep::frame_image")?;
        Ok(neg_one_tensor_to_image(&frames.narrow(0, branch, 1)?)?)
    }

    /// Download and convert the decoded RGB frame for `branch`, returning `Ok(None)` on non-finites.
    pub fn frame_image_checked(&self, branch: usize) -> Result<Option<Image>> {
        let frames = self.require_frames("frame_image_checked", branch)?;
        check_wasm_gpu_readback(frames.device(), "BatchedOmniStep::frame_image_checked")?;
        if !tensor_all_finite(&self.raw_latents.narrow(0, branch, 1)?)? {
            return Ok(None);
        }
        Ok(neg_one_tensor_to_image_checked(&frames.narrow(0, branch, 1)?)?)
    }

    /// Download and convert all `B` decoded RGB frames in a single CPU transfer.
    pub fn frame_images(&self) -> Result<Vec<Image>> {
        let Some(ref frames) = self.frames else {
            return Err(OmniError::Invalid(
                "BatchedOmniStep::frame_images: frames were not decoded (use step_batch or decode_latents)"
                    .into(),
            ));
        };
        check_wasm_gpu_readback(frames.device(), "BatchedOmniStep::frame_images")?;
        let (b, c, h, w) = frames.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "BatchedOmniStep::frame_images: expected [B, 3, H, W], got {:?}",
                frames.dims()
            ))
        })?;
        if b == 0 || c != 3 || h == 0 || w == 0 {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniStep::frame_images: invalid shape [{b}, {c}, {h}, {w}]"
            )));
        }
        let vals = frames.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
        let plane = h * w;
        let stride = 3 * plane;
        let images = vals
            .chunks_exact(stride)
            .map(|chunk| {
                let (r, rest) = chunk.split_at(plane);
                let (g, bl) = rest.split_at(plane);
                let mut rgb = vec![0u8; stride];
                for i in 0..plane {
                    rgb[i * 3] = neg_one_to_u8(r[i]);
                    rgb[i * 3 + 1] = neg_one_to_u8(g[i]);
                    rgb[i * 3 + 2] = neg_one_to_u8(bl[i]);
                }
                Image { width: w as u32, height: h as u32, data: rgb }
            })
            .collect();
        Ok(images)
    }

    /// Extract active-lane `0..active_branches` rewards (only when `decode_rewards` is `true`,
    /// otherwise filled with `0.0` without downloading or running `symexp`) and full-precision
    /// `f64` `(P(done), P(alive))`, ignoring inactive padding slots so padded lanes never abort MPC.
    pub(crate) fn extract_active_scores(
        &self,
        active_branches: usize,
        decode_rewards: bool,
    ) -> Result<ActiveBatchScores> {
        let b = self.batch_size();
        if active_branches > b {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniStep::extract_active_scores: active_branches ({active_branches}) > batch_size ({b})"
            )));
        }
        if active_branches == 0 {
            return Ok(ActiveBatchScores {
                rewards: Vec::new(),
                done_probs_f64: Vec::new(),
                alive_probs_f64: Vec::new(),
            });
        }
        let slice_active = |t: &Tensor| -> Result<Tensor> {
            check_wasm_gpu_readback(t.device(), "BatchedOmniStep::extract_active_scores")?;
            Ok(if active_branches == b { t.clone() } else { t.narrow(0, 0, active_branches)? })
        };
        let active_rew = if decode_rewards {
            self.reward_tensor
                .as_ref()
                .map(|t| {
                    if t.dims() != [b, 1] && t.dims() != [b] {
                        return Err(OmniError::Invalid(format!(
                            "BatchedOmniStep: reward_tensor shape {:?} != [{b}, 1] or [{b}]",
                            t.dims()
                        )));
                    }
                    slice_active(t)
                })
                .transpose()?
        } else {
            None
        };
        let active_done = self
            .done_logits
            .as_ref()
            .map(|t| {
                if t.dims() != [b, 2] {
                    return Err(OmniError::Invalid(format!(
                        "BatchedOmniStep: done_logits shape {:?} != [{b}, 2]",
                        t.dims()
                    )));
                }
                slice_active(t)
            })
            .transpose()?;

        let (rew_host, done_host) = download_pair_f32(active_rew.as_ref(), active_done.as_ref())?;
        let rewards = match rew_host {
            Some(vals) => decode_symlog_rewards(&vals, "BatchedOmniStep")?,
            None => vec![0.0f32; active_branches],
        };
        let (done_probs_f64, alive_probs_f64) = match done_host {
            Some(vals) => {
                let mut dones = Vec::with_capacity(active_branches);
                let mut alives = Vec::with_capacity(active_branches);
                for &[l0, l1] in vals.as_chunks::<2>().0 {
                    let (pd, pa) =
                        done_and_alive_probs_f64(l0, l1, "BatchedOmniStep::extract_active_scores")?;
                    dones.push(pd);
                    alives.push(pa);
                }
                (dones, alives)
            }
            None => (vec![0.0; active_branches], vec![1.0; active_branches]),
        };
        Ok(ActiveBatchScores { rewards, done_probs_f64, alive_probs_f64 })
    }

    fn download_done_logits(&self, caller: &str) -> Result<Option<Vec<f32>>> {
        let Some(ref t) = self.done_logits else {
            return Ok(None);
        };
        check_wasm_gpu_readback(t.device(), &format!("BatchedOmniStep::{caller}"))?;
        let b = self.batch_size();
        if b == 0 || t.dims() != [b, 2] {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniStep::{caller}: expected done_logits shape [{b}, 2], got {:?}",
                t.dims()
            )));
        }
        Ok(Some(t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?))
    }

    fn require_frames(&self, caller: &str, branch: usize) -> Result<&Tensor> {
        let Some(ref frames) = self.frames else {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniStep::{caller}: frames were not decoded (use step_batch or decode_latents)"
            )));
        };
        let (b, c, _, _) = frames.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "BatchedOmniStep::{caller}: expected [B, 3, H, W], got {:?}",
                frames.dims()
            ))
        })?;
        if c != 3 {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniStep::{caller}: expected 3 channels, got {c}"
            )));
        }
        if branch >= b {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniStep::{caller}: branch {branch} out of range 0..{b}"
            )));
        }
        Ok(frames)
    }
}
