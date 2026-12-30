//! Scores of imagined steps that stay on the device until one shared download.
//!
//! A blocking readback drains the GPU queue. Rewards, done logits and candidate boxes do not influence an
//! open-loop rollout, so [`ScoreQueue`] collects them across steps and waits once per [`MAX_QUEUED_STEPS`].
//! Closed-loop search still waits at each decision, but for all of that decision's outputs together.

use folo_core::{Device, Tensor};
use folo_vision::nms::{Detection, NmsConfig};

use crate::engine::helpers::{check_wasm_gpu_readback, done_and_alive_probs_f64, future_pyramid_pixel_hw};
use crate::engine::{BatchedOmniRolloutEngine, BatchedOmniStep, OmniModel, decode_symlog_rewards};
use crate::error::{OmniError, Result, ensure_omni};
use crate::model::fast_infer::{PendingDetections, host_tensor_to_f32_vec};

use super::objectives::ObjectAwareBranchScorer;

/// Horizon and action repeat are unbounded, so cap the steps held on the device.
const MAX_QUEUED_STEPS: usize = 16;
/// Candidate tables grow with the image. Cap their total size too.
const MAX_QUEUED_BYTES: usize = 64 << 20;

/// What a scorer reads from every imagined step.
#[derive(Clone, Copy)]
pub(crate) struct ScoreSpec<'a> {
    rewards: bool,
    detections: Option<(&'a NmsConfig, f32)>,
}

impl<'a> ScoreSpec<'a> {
    pub(crate) fn new(scorer: &ObjectAwareBranchScorer, nms: &'a NmsConfig, iou_alpha: f32) -> Self {
        Self {
            rewards: scorer.uses_neural_reward(),
            detections: scorer.needs_detections().then_some((nms, iou_alpha)),
        }
    }
}

/// Decoded outputs of one imagined step for its active branches.
pub(crate) struct StepScores {
    pub rewards: Vec<f32>,
    pub done_probs: Vec<f64>,
    pub alive_probs: Vec<f64>,
    /// Boxes per branch with the pixel `[height, width]` they refer to.
    pub detections: Option<(Vec<Vec<Detection>>, [usize; 2])>,
}

struct QueuedStep {
    branches: usize,
    reward: Option<Tensor>,
    done: Option<Tensor>,
    detections: Option<(PendingDetections, [usize; 2])>,
}

impl QueuedStep {
    /// Keep only the active branches so padding lanes cannot abort a valid search.
    fn new<M: OmniModel>(
        engine: &BatchedOmniRolloutEngine<M>,
        step: &BatchedOmniStep,
        branches: usize,
        spec: ScoreSpec<'_>,
    ) -> Result<Self> {
        const CALLER: &str = "ScoreQueue::push";
        let b = step.batch_size();
        ensure_omni!(branches <= b, "{CALLER}: active_branches ({branches}) > batch_size ({b})");
        let active = |t: &Tensor| -> Result<Tensor> {
            check_wasm_gpu_readback(t.device(), CALLER)?;
            Ok(if branches == b { t.detach() } else { t.detach().narrow(0, 0, branches)? })
        };
        let reward = match &step.reward_tensor {
            Some(t) if spec.rewards => {
                ensure_omni!(
                    t.dims() == [b, 1] || t.dims() == [b],
                    "BatchedOmniStep: reward_tensor shape {:?} != [{b}, 1] or [{b}]",
                    t.dims()
                );
                Some(active(t)?)
            }
            _ => None,
        };
        let done = match &step.done_logits {
            Some(t) => {
                ensure_omni!(
                    t.dims() == [b, 2],
                    "BatchedOmniStep: done_logits shape {:?} != [{b}, 2]",
                    t.dims()
                );
                Some(active(t)?)
            }
            None => None,
        };
        let detections = match spec.detections {
            Some((nms, iou_alpha)) => {
                let future = step.future_pyramid.as_ref().ok_or_else(|| {
                    OmniError::Invalid(
                        "object-centric objectives require FuturePyramid from BatchedOmniRolloutEngine"
                            .into(),
                    )
                })?;
                let image_hw = future_pyramid_pixel_hw(future, engine.omni_model())?;
                Some((engine.defer_active_branch_detections(future, branches, nms, iou_alpha)?, image_hw))
            }
            None => None,
        };
        Ok(Self { branches, reward, done, detections })
    }

    fn bytes(&self) -> usize {
        self.detections.as_ref().map_or(0, |(d, _)| d.device_bytes())
    }

    fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        let boxes = self.detections.as_ref().and_then(|(d, _)| d.device_prefix());
        self.reward.iter().chain(&self.done).chain(boxes)
    }

    /// `host` yields the downloads of [`Self::tensors`] in order.
    fn decode(self, host: &mut impl Iterator<Item = Tensor>, spec: ScoreSpec<'_>) -> Result<StepScores> {
        let mut next = || host.next().expect("one download per queued tensor");
        let rewards = match self.reward {
            Some(_) => decode_symlog_rewards(&host_tensor_to_f32_vec(&next())?, "BatchedOmniStep")?,
            None => vec![0.0; self.branches],
        };
        let (done_probs, alive_probs) = match self.done {
            Some(_) => decode_done_alive_probs(&host_tensor_to_f32_vec(&next())?)?,
            None => (vec![0.0; self.branches], vec![1.0; self.branches]),
        };
        let detections = match (self.detections, spec.detections) {
            (Some((boxes, image_hw)), Some((nms, _))) => {
                let prefix = boxes.device_prefix().is_some().then(&mut next);
                Some((boxes.finish(prefix.as_ref(), nms)?, image_hw))
            }
            _ => None,
        };
        Ok(StepScores { rewards, done_probs, alive_probs, detections })
    }
}

/// Holds the outputs of imagined steps on the device until [`Self::drain`] downloads them together.
///
/// Drain a full queue before the next step, not after the last one. Outputs that only exist once the
/// rollout ends then share the final download.
pub(crate) struct ScoreQueue<'a> {
    spec: ScoreSpec<'a>,
    queued: Vec<QueuedStep>,
    queued_bytes: usize,
}

impl<'a> ScoreQueue<'a> {
    pub(crate) fn new(spec: ScoreSpec<'a>) -> Self {
        Self { spec, queued: Vec::new(), queued_bytes: 0 }
    }

    pub(crate) fn is_full(&self) -> bool {
        self.queued.len() >= MAX_QUEUED_STEPS || self.queued_bytes >= MAX_QUEUED_BYTES
    }

    /// Queue the first `branches` lanes of `step`.
    pub(crate) fn push<M: OmniModel>(
        &mut self,
        engine: &BatchedOmniRolloutEngine<M>,
        step: &BatchedOmniStep,
        branches: usize,
    ) -> Result<()> {
        let step = QueuedStep::new(engine, step, branches, self.spec)?;
        self.queued_bytes = self.queued_bytes.saturating_add(step.bytes());
        self.queued.push(step);
        Ok(())
    }

    /// Empty the queue with one wait. Returns the scores of its steps, each decoded when it is read, and
    /// host copies of `extra`.
    pub(crate) fn drain(
        &mut self,
        extra: &[&Tensor],
    ) -> Result<(impl Iterator<Item = Result<StepScores>> + use<'a>, Vec<Tensor>)> {
        let queued = std::mem::take(&mut self.queued);
        self.queued_bytes = 0;
        let tensors: Vec<&Tensor> =
            queued.iter().flat_map(QueuedStep::tensors).chain(extra.iter().copied()).collect();
        let mut host = download_many_to_host(&tensors)?;
        let extra = host.split_off(host.len() - extra.len());
        let (spec, mut host) = (self.spec, host.into_iter());
        Ok((queued.into_iter().map(move |step| step.decode(&mut host, spec)), extra))
    }
}

pub(crate) fn download_many_to_host(tensors: &[&Tensor]) -> Result<Vec<Tensor>> {
    if tensors.is_empty() {
        return Ok(Vec::new());
    }
    let dev = tensors[0].device();
    if !dev.is_cpu()
        && tensors.iter().all(|t| t.device() == dev)
        && let Some(ctx) = folo_gpu::context_for(dev)
    {
        return Ok(folo_gpu::download_many(&ctx, tensors)?);
    }
    let mut out = Vec::with_capacity(tensors.len());
    for t in tensors {
        out.push(if t.device().is_cpu() { (*t).clone() } else { t.to_device(Device::Cpu)? });
    }
    Ok(out)
}

fn decode_done_alive_probs(vals: &[f32]) -> Result<(Vec<f64>, Vec<f64>)> {
    let (mut dones, mut alives) = (Vec::with_capacity(vals.len() / 2), Vec::with_capacity(vals.len() / 2));
    for &[l0, l1] in vals.as_chunks::<2>().0 {
        let (pd, pa) = done_and_alive_probs_f64(l0, l1, "BatchedOmniStep")?;
        dones.push(pd);
        alives.push(pa);
    }
    Ok((dones, alives))
}
