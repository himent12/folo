//! Sustained multi-frame entity occlusion span state machine and O(1)-VRAM detached
//! `SpatialMemoryCell` gap-carry helper for [`super::bptt::compute_omni_bptt_microbatch`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::SequenceBatch;
use folo_world::WorldActionConfig;

use super::{move_to, u32_idx_on};
use crate::config::OmniModelConfig;
use crate::error::Result;
use crate::model::FoloOmniModel;
use crate::model::ops::match_dtype;
use crate::objective::{OmniObjectiveConfig, corrupt_span_with_fixed_rects, frame_box_to_occlusion_rect};

#[derive(Debug, Clone)]
struct LaneOcclusionSpan {
    rect: [usize; 4],
    occ_start_t: usize,
    occ_end_t: usize,
    active: bool,
}

/// Per-microbatch state tracking consistent multi-frame entity occlusion spans and optional
/// detached O(1)-VRAM `SpatialMemoryCell` gap-carry roll-forwards across BPTT steps.
pub(super) struct SustainedOcclusionState {
    lanes: Vec<Option<LaneOcclusionSpan>>,
    gap_lanes: Vec<u32>,
    gap_rects: Vec<[usize; 4]>,
    gap_steps: usize,
    pixel_fill: f32,
    pixel_space: bool,
    c_z: usize,
    context_len: usize,
}

fn pick_lane_target_rect(
    batch: &SequenceBatch,
    bi: usize,
    cue_t: usize,
    [h, w]: [usize; 2],
    pad: f32,
    use_boxes: bool,
    rng: &mut Rng,
) -> [usize; 4] {
    if use_boxes && let Some(fb) = batch.frame_boxes.as_ref() {
        let ep_slots = &fb[bi];
        for slot in [cue_t, cue_t + 1] {
            if let Some(boxes) = ep_slots.get(slot) {
                let rects: Vec<[usize; 4]> =
                    boxes.iter().filter_map(|b| frame_box_to_occlusion_rect(b, h, w, pad)).collect();
                if !rects.is_empty() {
                    return rects[(rng.next_u64() as usize) % rects.len()];
                }
            }
        }
    }
    let rw = ((w as f32 * rng.uniform(0.20, 0.40)).round() as usize).clamp(1, w);
    let rh = ((h as f32 * rng.uniform(0.20, 0.40)).round() as usize).clamp(1, h);
    let x0 = if w > rw { (rng.next_u64() as usize) % (w - rw + 1) } else { 0 };
    let y0 = if h > rh { (rng.next_u64() as usize) % (h - rh + 1) } else { 0 };
    [x0, y0, x0 + rw, y0 + rh]
}

fn null_action_window(
    action_cfg: &WorldActionConfig,
    batch: usize,
    context_len: usize,
    device: Device,
) -> Result<Tensor> {
    match *action_cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let null_idx = num_actions as u32;
            move_to(Tensor::from_vec(vec![null_idx; batch * context_len], [batch, context_len])?, device)
        }
        WorldActionConfig::Continuous { dim } => {
            Ok(Tensor::zeros_with([batch, context_len, dim + 1], DType::F32, device)?)
        }
    }
}

fn splice_gap_memory(
    base: Tensor,
    updates: Tensor,
    lanes: &[u32],
    batch: usize,
    device: Device,
) -> Result<Tensor> {
    let mut merge: Vec<u32> = (0..batch as u32).collect();
    for (pos, &lane) in lanes.iter().enumerate() {
        merge[lane as usize] = (batch + pos) as u32;
    }
    let m_idx = u32_idx_on(&merge, device)?;
    if device.is_cpu() && base.dtype() == DType::F16 && base.requires_grad() && folo_core::is_grad_enabled() {
        Ok(Tensor::cat(&[match_dtype(&base, DType::F32)?, match_dtype(&updates, DType::F32)?], 0)?
            .index_select(0, &m_idx)?)
    } else {
        Ok(Tensor::cat(&[base.clone(), match_dtype(&updates, base.dtype())?], 0)?.index_select(0, &m_idx)?)
    }
}

impl SustainedOcclusionState {
    /// Sample a deterministic sustained-occlusion & gap-carry plan for one BPTT microbatch.
    ///
    /// Returns `None` with ZERO RNG consumption when both `sustained_occlusion_prob == 0.0` and
    /// (`memory_gap_steps_max == 0 || mcfg.memory_channels == 0`), preserving bit-identical legacy
    /// BPTT trajectories.
    pub(super) fn sample(
        batch: &SequenceBatch,
        mcfg: &OmniModelConfig,
        ocfg: &OmniObjectiveConfig,
        bptt_steps: usize,
        use_boxes: bool,
        rng: &mut Rng,
    ) -> Option<Self> {
        let want_occ = ocfg.sustained_occlusion_prob > 0.0;
        let want_gap = ocfg.memory_gap_steps_max > 0 && mcfg.memory_channels > 0;
        if bptt_steps < 2 || (!want_occ && !want_gap) {
            return None;
        }

        let [b, _, c_z, h, w] = batch.shape;
        let l = mcfg.context_len;
        let pixel_space = !mcfg.latent_space;
        let pad = if pixel_space { 2.0 } else { 1.0 };
        let pixel_fill = if pixel_space && rng.next_f32() < 0.80 { -1.0f32 } else { 0.0f32 };

        let mut lanes: Vec<Option<LaneOcclusionSpan>> = vec![None; b];
        if want_occ {
            for (bi, slot) in lanes.iter_mut().enumerate() {
                if ocfg.sustained_occlusion_prob >= 1.0 || rng.next_f32() < ocfg.sustained_occlusion_prob {
                    let rect = pick_lane_target_rect(batch, bi, l - 1, [h, w], pad, use_boxes, rng);
                    let occ_start_t = l;
                    let occ_end_t = if bptt_steps >= 3 {
                        l + bptt_steps - 1
                    } else if rng.next_f32() < 0.5 {
                        l + 1
                    } else {
                        l + 2
                    };
                    *slot = Some(LaneOcclusionSpan { rect, occ_start_t, occ_end_t, active: true });
                }
            }
        }

        let (gap_steps, gap_lanes, gap_rects) = if want_gap {
            let span = ocfg.memory_gap_steps_max - ocfg.memory_gap_steps_min + 1;
            let g = ocfg.memory_gap_steps_min + ((rng.next_u64() as usize) % span);
            let mut g_lanes = Vec::new();
            let mut g_rects = Vec::new();
            if g > 0 {
                for (bi, lane_span) in lanes.iter().enumerate() {
                    if want_occ {
                        if let Some(sp) = lane_span {
                            g_lanes.push(bi as u32);
                            g_rects.push(sp.rect);
                        }
                    } else if rng.next_f32() < 0.5 {
                        let rect = pick_lane_target_rect(batch, bi, l - 1, [h, w], pad, use_boxes, rng);
                        g_lanes.push(bi as u32);
                        g_rects.push(rect);
                    }
                }
            }
            (g, g_lanes, g_rects)
        } else {
            (0, Vec::new(), Vec::new())
        };

        Some(Self { lanes, gap_lanes, gap_rects, gap_steps, pixel_fill, pixel_space, c_z, context_len: l })
    }

    /// Deactivate sustained occlusion spans on any lane that crossed an episode boundary.
    pub(super) fn on_boundaries(&mut self, boundary_lanes: &[u32]) {
        for &lane in boundary_lanes {
            if let Some(Some(span)) = self.lanes.get_mut(lane as usize) {
                span.active = false;
            }
        }
    }

    /// Mask every rolling context slot `s in 0..context_len` whose timeline frame `k + s` falls
    /// within a lane's active occlusion span `[occ_start_t, occ_end_t)`.
    ///
    /// Returns `(masked_ctx, modified_lanes)`. At `k == 0`, every slot satisfies `k + s < l ==
    /// occ_start_t`, so the visible cue context is never modified.
    pub(super) fn mask_step_context(&self, ctx: &Tensor, k: usize) -> Result<(Tensor, Vec<bool>)> {
        let b = self.lanes.len();
        let l = self.context_len;
        let mut lane_rects: Vec<Option<[usize; 4]>> = Vec::with_capacity(b);
        let mut slot_masks: Vec<Vec<bool>> = Vec::with_capacity(b);
        let mut modified = vec![false; b];

        for (bi, span_opt) in self.lanes.iter().enumerate() {
            if let Some(span) = span_opt
                && span.active
            {
                let mut m = vec![false; l];
                for (s, flag) in m.iter_mut().enumerate() {
                    let t_slot = k + s;
                    if t_slot >= span.occ_start_t && t_slot < span.occ_end_t {
                        *flag = true;
                        modified[bi] = true;
                    }
                }
                lane_rects.push(modified[bi].then_some(span.rect));
                slot_masks.push(m);
            } else {
                lane_rects.push(None);
                slot_masks.push(vec![false; l]);
            }
        }

        if !modified.iter().any(|&m| m) {
            return Ok((ctx.clone(), modified));
        }
        let (out, _) = corrupt_span_with_fixed_rects(
            ctx,
            self.c_z,
            &lane_rects,
            &slot_masks,
            self.pixel_space,
            self.pixel_fill,
        )?;
        Ok((out, modified))
    }

    /// Return per-lane fixed occlusion rects for `x1` (timeline frame `k + context_len`) at BPTT
    /// step `k` (`None` on unoccluded or reappearance steps).
    pub(super) fn step_x1_rects(&self, k: usize) -> (Vec<Option<[usize; 4]>>, bool) {
        let t_x1 = k + self.context_len;
        let mut any = false;
        let rects = self
            .lanes
            .iter()
            .map(|span_opt| {
                if let Some(span) = span_opt
                    && span.active
                    && t_x1 >= span.occ_start_t
                    && t_x1 < span.occ_end_t
                {
                    any = true;
                    Some(span.rect)
                } else {
                    None
                }
            })
            .collect();
        (rects, any)
    }

    /// Pixel-space fill value (`-1.0` or `0.0`) sampled for this microbatch's occlusion spans.
    pub(super) fn pixel_fill(&self) -> f32 {
        self.pixel_fill
    }

    /// After encoding the visible cue step (`k == 0`), roll `SpatialMemoryCell` forward for
    /// `self.gap_steps` occluded/background steps under `no_grad()` (strictly O(1) autograd VRAM)
    /// on every selected non-boundary gap lane and splice the carried states back into `h`.
    pub(super) fn apply_detached_gap_carry(
        &self,
        model: &FoloOmniModel,
        cue_ctx: &Tensor,
        h_after_cue: Tensor,
        boundary_after_cue: &[u32],
        device: Device,
    ) -> Result<Tensor> {
        if self.gap_steps == 0 || self.gap_lanes.is_empty() || model.config().memory_channels == 0 {
            return Ok(h_after_cue);
        }
        let mut active_lanes = Vec::with_capacity(self.gap_lanes.len());
        let mut active_rects: Vec<Option<[usize; 4]>> = Vec::with_capacity(self.gap_lanes.len());
        for (&lane, &rect) in self.gap_lanes.iter().zip(&self.gap_rects) {
            if !boundary_after_cue.contains(&lane) {
                active_lanes.push(lane);
                active_rects.push(Some(rect));
            }
        }
        if active_lanes.is_empty() {
            return Ok(h_after_cue);
        }

        let b = self.lanes.len();
        let k_gap = active_lanes.len();
        let all_lanes = k_gap == b && active_lanes.iter().enumerate().all(|(i, &l)| l as usize == i);
        let (h_gap_out, _) = {
            let _ng = no_grad();
            let (ctx_sub, h_sub) = if all_lanes {
                (cue_ctx.detach(), h_after_cue.detach())
            } else {
                let idx = u32_idx_on(&active_lanes, device)?;
                (cue_ctx.detach().index_select(0, &idx)?, h_after_cue.detach().index_select(0, &idx)?)
            };
            let (_, _, h, w) = ctx_sub.dims4()?;
            let all_slots = vec![vec![true; self.context_len]; k_gap];
            let (occ_ctx, _) = corrupt_span_with_fixed_rects(
                &ctx_sub,
                self.c_z,
                &active_rects,
                &all_slots,
                self.pixel_space,
                self.pixel_fill,
            )?;
            let prior_cond = match &model.object_prior {
                Some(injector) => {
                    let pctx = model.extract_perception_context(&occ_ctx)?;
                    let (_, cond) = injector.forward(&pctx)?;
                    Some(cond)
                }
                None => None,
            };
            let z0 = Tensor::zeros_with([k_gap, self.c_z, h, w], DType::F32, device)?;
            let t0 = Tensor::zeros_with([k_gap], DType::F32, device)?;
            let tau0 = Tensor::zeros_with([k_gap], DType::F32, device)?;
            let null_act = null_action_window(&model.config().action, k_gap, self.context_len, device)?;
            let h_carried = model.dynamics.roll_memory_gap_no_grad(
                &z0,
                &occ_ctx,
                &t0,
                &tau0,
                &null_act,
                &h_sub,
                prior_cond.as_ref(),
                self.gap_steps,
            )?;
            (h_carried, ())
        };

        if all_lanes {
            Ok(match_dtype(&h_gap_out, h_after_cue.dtype())?)
        } else {
            splice_gap_memory(h_after_cue, h_gap_out, &active_lanes, b, device)
        }
    }
}
