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
    gap_steps: usize,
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

#[allow(clippy::too_many_arguments)]
fn pick_lane_target_rect(
    batch: &SequenceBatch,
    bi: usize,
    cue_t: usize,
    span_end_t: usize,
    [h, w]: [usize; 2],
    pad: f32,
    use_boxes: bool,
    rng: &mut Rng,
) -> [usize; 4] {
    if use_boxes && let Some(ep_slots) = batch.frame_boxes.as_ref().and_then(|fb| fb.get(bi)) {
        for slot in [cue_t, cue_t.saturating_add(1)] {
            if let Some(boxes) = ep_slots.get(slot) {
                let valid: Vec<_> = boxes
                    .iter()
                    .filter_map(|b| frame_box_to_occlusion_rect(b, h, w, pad).map(|r| (*b, r)))
                    .collect();
                if !valid.is_empty() {
                    let (mut tracked, mut union) = valid[(rng.next_u64() as usize) % valid.len()];
                    // Track the chosen entity across the BPTT occlusion span so a single fixed
                    // rectangle covers its entire trajectory without shrinking or leaking motion.
                    for t in (slot + 1)..=span_end_t {
                        if let Some(next_boxes) = ep_slots.get(t)
                            && let Some((nb, nr)) = next_boxes
                                .iter()
                                .filter(|b| b.class_id == tracked.class_id)
                                .filter_map(|b| frame_box_to_occlusion_rect(b, h, w, pad).map(|r| (*b, r)))
                                .min_by(|(a, _), (b, _)| {
                                    let da = (a.cx - tracked.cx).powi(2) + (a.cy - tracked.cy).powi(2);
                                    let db = (b.cx - tracked.cx).powi(2) + (b.cy - tracked.cy).powi(2);
                                    da.total_cmp(&db)
                                })
                        {
                            tracked = nb;
                            union = [
                                union[0].min(nr[0]),
                                union[1].min(nr[1]),
                                union[2].max(nr[2]),
                                union[3].max(nr[3]),
                            ];
                        }
                    }
                    return union;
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
        let sampled_gap = if want_gap {
            let span = ocfg.memory_gap_steps_max.saturating_sub(ocfg.memory_gap_steps_min).saturating_add(1);
            ocfg.memory_gap_steps_min.saturating_add((rng.next_u64() as usize) % span.max(1))
        } else {
            0
        };
        let span_end_t = l.saturating_add(bptt_steps).saturating_sub(1);
        let mut gap_lanes = Vec::new();
        let mut gap_rects = Vec::new();

        if want_occ {
            for (bi, slot) in lanes.iter_mut().enumerate() {
                if ocfg.sustained_occlusion_prob >= 1.0 || rng.next_f32() < ocfg.sustained_occlusion_prob {
                    let rect =
                        pick_lane_target_rect(batch, bi, l - 1, span_end_t, [h, w], pad, use_boxes, rng);
                    let occ_start_t = l;
                    let occ_end_t = if bptt_steps >= 3 {
                        l.saturating_add(sampled_gap).saturating_add(bptt_steps - 1)
                    } else if rng.next_f32() < 0.5 {
                        l.saturating_add(sampled_gap).saturating_add(1)
                    } else {
                        l.saturating_add(sampled_gap).saturating_add(2)
                    };
                    *slot = Some(LaneOcclusionSpan {
                        rect,
                        occ_start_t,
                        occ_end_t,
                        gap_steps: sampled_gap,
                        active: true,
                    });
                    if sampled_gap > 0 {
                        gap_lanes.push(bi as u32);
                        gap_rects.push(rect);
                    }
                }
            }
        } else if sampled_gap > 0 {
            // Gap-only mode (`sustained_occlusion_prob == 0`, `memory_gap_steps_max > 0`):
            // populate `lanes` so post-gap context slots `k >= 1` are masked consistently with the
            // detached memory gap instead of leaking the visible target in `ctx`.
            for (bi, slot) in lanes.iter_mut().enumerate() {
                if rng.next_f32() < 0.5 {
                    let rect =
                        pick_lane_target_rect(batch, bi, l - 1, span_end_t, [h, w], pad, use_boxes, rng);
                    let occ_start_t = l;
                    let occ_end_t = l.saturating_add(sampled_gap).saturating_add(bptt_steps);
                    *slot = Some(LaneOcclusionSpan {
                        rect,
                        occ_start_t,
                        occ_end_t,
                        gap_steps: sampled_gap,
                        active: true,
                    });
                    gap_lanes.push(bi as u32);
                    gap_rects.push(rect);
                }
            }
        }

        Some(Self {
            lanes,
            gap_lanes,
            gap_rects,
            gap_steps: sampled_gap,
            pixel_fill,
            pixel_space,
            c_z,
            context_len: l,
        })
    }

    /// Deactivate sustained occlusion spans on any lane that crossed an episode boundary.
    pub(super) fn on_boundaries(&mut self, boundary_lanes: &[u32]) {
        for &lane in boundary_lanes {
            if let Some(Some(span)) = self.lanes.get_mut(lane as usize) {
                span.active = false;
            }
        }
    }

    /// Mask every rolling context slot `s in 0..context_len` whose virtual timeline frame
    /// `k + s + post_gap_shift` falls within a lane's active occlusion span
    /// `[occ_start_t, occ_end_t)`.
    ///
    /// Returns `(masked_ctx, modified_lanes, c_last_masked_lanes)`. At `k == 0`, every slot
    /// satisfies `s < l == occ_start_t`, so the visible cue context is never modified. At `k >= 1`
    /// after a gap of `gap_steps >= context_len`, all `context_len` slots fall inside the occlusion
    /// span and are masked so post-gap steps must rely on carried `SpatialMemoryCell` state.
    pub(super) fn mask_step_context(&self, ctx: &Tensor, k: usize) -> Result<(Tensor, Vec<bool>, Vec<bool>)> {
        let b = self.lanes.len();
        let l = self.context_len;
        let mut lane_rects: Vec<Option<[usize; 4]>> = Vec::with_capacity(b);
        let mut slot_masks: Vec<Vec<bool>> = Vec::with_capacity(b);
        let mut modified = vec![false; b];
        let mut c_last_masked = vec![false; b];

        for (bi, span_opt) in self.lanes.iter().enumerate() {
            if let Some(span) = span_opt
                && span.active
            {
                let shift = if k == 0 { 0 } else { span.gap_steps };
                let mut m = vec![false; l];
                for (s, flag) in m.iter_mut().enumerate() {
                    let t_slot = k.saturating_add(s).saturating_add(shift);
                    if t_slot >= span.occ_start_t && t_slot < span.occ_end_t {
                        *flag = true;
                        modified[bi] = true;
                        if s + 1 == l {
                            c_last_masked[bi] = true;
                        }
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
            return Ok((ctx.clone(), modified, c_last_masked));
        }
        let (out, _) = corrupt_span_with_fixed_rects(
            ctx,
            self.c_z,
            &lane_rects,
            &slot_masks,
            self.pixel_space,
            self.pixel_fill,
        )?;
        Ok((out, modified, c_last_masked))
    }

    /// Return per-lane fixed occlusion rects for `x1` (virtual timeline frame
    /// `k + context_len + post_gap_shift`) at BPTT step `k` (`None` on unoccluded or reappearance steps).
    pub(super) fn step_x1_rects(&self, k: usize) -> (Vec<Option<[usize; 4]>>, bool) {
        let mut any = false;
        let rects = self
            .lanes
            .iter()
            .map(|span_opt| {
                if let Some(span) = span_opt
                    && span.active
                {
                    let shift = if k == 0 { 0 } else { span.gap_steps };
                    let t_x1 = k.saturating_add(self.context_len).saturating_add(shift);
                    if t_x1 >= span.occ_start_t && t_x1 < span.occ_end_t {
                        any = true;
                        return Some(span.rect);
                    }
                }
                None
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::tiny_disc_cfg;
    use folo_data::world::FrameBox;

    fn dummy_batch(
        b: usize,
        t: usize,
        h: usize,
        w: usize,
        boxes: Option<Vec<Vec<Vec<FrameBox>>>>,
    ) -> SequenceBatch {
        SequenceBatch {
            frames: vec![0.5f32; b * t * 3 * h * w],
            frames_u8: Vec::new(),
            shape: [b, t, 3, h, w],
            actions_discrete: vec![0u32; b * (t - 1)],
            actions_continuous: Vec::new(),
            action_dim: 0,
            rewards: Vec::new(),
            dones: Vec::new(),
            frame_mask: vec![1u8; b * t],
            step_mask: vec![1u8; b * (t - 1)],
            meta: Vec::new(),
            frame_boxes: boxes,
        }
    }

    #[test]
    fn post_gap_masks_all_context_slots_and_gap_only_populates_lanes() {
        let mut mcfg = tiny_disc_cfg(3).with_memory_channels(8);
        mcfg.context_len = 3;
        let boxes = vec![
            vec![
                vec![FrameBox { class_id: 0, cx: 0.3, cy: 0.5, w: 0.15, h: 0.15 }],
                vec![FrameBox { class_id: 0, cx: 0.35, cy: 0.5, w: 0.15, h: 0.15 }],
                vec![FrameBox { class_id: 0, cx: 0.4, cy: 0.5, w: 0.15, h: 0.15 }],
                vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.15, h: 0.15 }],
                vec![FrameBox { class_id: 0, cx: 0.6, cy: 0.5, w: 0.15, h: 0.15 }],
            ];
            2
        ];
        let batch = dummy_batch(2, 5, 32, 32, Some(boxes));

        // 1. Sustained occlusion + gap >= context_len masks ALL L=3 slots on post-gap step k=1.
        let ocfg = OmniObjectiveConfig {
            sustained_occlusion_prob: 1.0,
            memory_gap_steps_min: 6,
            memory_gap_steps_max: 6,
            ..OmniObjectiveConfig::default()
        };
        let state =
            SustainedOcclusionState::sample(&batch, &mcfg, &ocfg, 2, true, &mut Rng::seed(11)).unwrap();
        let ctx = Tensor::full([2, 9, 32, 32], 0.75);
        let (_, mod0, clast0) = state.mask_step_context(&ctx, 0).unwrap();
        assert!(mod0.iter().all(|&m| !m) && clast0.iter().all(|&m| !m), "k=0 cue must stay unmasked");

        let (masked1, mod1, clast1) = state.mask_step_context(&ctx, 1).unwrap();
        assert!(mod1.iter().all(|&m| m) && clast1.iter().all(|&m| m), "k=1 post-gap must mask c_last");
        // Verify ALL 3 context slots contain masked fill values inside the union rect (covering cx 0.4..0.6).
        for slot in 0..3 {
            let sl =
                masked1.narrow(0, 0, 1).unwrap().narrow(1, slot * 3, 3).unwrap().to_vec::<f32>().unwrap();
            assert!(
                sl.iter().any(|&v| (v - 0.75).abs() > 0.1),
                "post-gap slot {slot} must be masked when gap_steps >= context_len"
            );
        }

        // 2. Gap-only mode (`sustained_occlusion_prob == 0.0, memory_gap_steps_max > 0`) MUST
        //    populate `lanes` and mask post-gap context slots on selected gap lanes.
        let gap_only = OmniObjectiveConfig {
            sustained_occlusion_prob: 0.0,
            memory_gap_steps_min: 4,
            memory_gap_steps_max: 4,
            ..OmniObjectiveConfig::default()
        };
        let mut found_selected = false;
        for seed in 1..20u64 {
            let st = SustainedOcclusionState::sample(&batch, &mcfg, &gap_only, 2, true, &mut Rng::seed(seed))
                .unwrap();
            if !st.gap_lanes.is_empty() {
                found_selected = true;
                let (_, mod_g, clast_g) = st.mask_step_context(&ctx, 1).unwrap();
                for &lane in &st.gap_lanes {
                    assert!(mod_g[lane as usize], "gap-only lane {lane} must mask post-gap ctx");
                    assert!(clast_g[lane as usize], "gap-only lane {lane} must mask c_last");
                }
                break;
            }
        }
        assert!(found_selected, "expected at least one gap-only lane selected");
    }

    #[test]
    fn causal_memory_carry_ignores_hidden_x1_pixels_across_bptt_step() {
        let mcfg =
            tiny_disc_cfg(2).with_memory_channels(8).with_object_prior(true).with_predictive_fusion(true);
        let model = FoloOmniModel::new(mcfg, &mut Rng::seed(901)).unwrap();
        let mut drng = Rng::seed(902);
        let x1_a = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
        let x1_b = x1_a.mul_scalar(-1.5).unwrap().add_scalar(0.3).unwrap().clamp(-1.0, 1.0).unwrap();
        let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
        let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
        let h0 = Tensor::randn([2, 8, 4, 4], 0.0, 0.3, &mut drng);
        let boxes = vec![
            vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 }],
            vec![FrameBox { class_id: 1, cx: 0.4, cy: 0.6, w: 0.25, h: 0.25 }],
        ];
        let obj = crate::objective::OmniObjective::new(OmniObjectiveConfig {
            t_zero_prob: 0.0, // force t > 0 so x_t always mixes clean x1!
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            temporal_corrupt_prob: 1.0,
            temporal_det_weight: 0.25,
            temporal_prior_grad: true,
            ..OmniObjectiveConfig::default()
        })
        .unwrap();
        let ov = crate::objective::SpanOcclusionOverride {
            x1_rects: &[Some([8, 8, 24, 24]), Some([8, 8, 24, 24])],
            pixel_fill: -1.0,
            causal_memory_carry: true,
            cur_det_valid_lanes: None,
        };
        let (_, h_a, _) = obj
            .compute_joint_step_tensors_with_reuse_and_span(
                &model,
                None,
                &x1_a,
                &ctx,
                &act,
                None,
                None,
                Some(&boxes),
                Some(&boxes),
                Some(&h0),
                0.5,
                1.0,
                None,
                None,
                1.0,
                None,
                false,
                Some(&ov),
                &mut Rng::seed(903),
            )
            .unwrap();
        let (_, h_b, _) = obj
            .compute_joint_step_tensors_with_reuse_and_span(
                &model,
                None,
                &x1_b,
                &ctx,
                &act,
                None,
                None,
                Some(&boxes),
                Some(&boxes),
                Some(&h0),
                0.5,
                1.0,
                None,
                None,
                1.0,
                None,
                false,
                Some(&ov),
                &mut Rng::seed(903),
            )
            .unwrap();
        let ha_bits: Vec<u32> = h_a.unwrap().to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        let hb_bits: Vec<u32> = h_b.unwrap().to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        assert_eq!(ha_bits, hb_bits, "causal memory carry must not depend on x1 pixels even when t > 0");
    }
}
