//! Single-window decoding, resize, sequence augmentation, planar pixel formatting, and transition extraction.

use super::index::WindowSpec;
use super::{FrameNormalize, Shared, StartPadding};
use crate::error::Result;
use crate::rng::Rng;
use crate::simd::PlanarRow;
use crate::simd::hsv::{HsvTables, hsv_row_inplace_scalar, rgb_row_to_planar_fused};
use crate::simd::planar::{rgb_to_planar_f32_div255, rgb_to_planar_u8};
use crate::world::augment::{WindowAugmentPlan, resize_frame};
use crate::world::boxes::FrameBox;
use crate::world::dataset::EpisodeTransitions;
use crate::world::ram_cache::CachedEpisode;
use crate::world::types::WindowMeta;

/// Exact LUT for `v as f32 * (2.0 / 255.0) - 1.0` so `NegOneToOne` is bit-exact across platforms.
const NEG_ONE_TO_ONE_LUT: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = i as f32 * (2.0 / 255.0) - 1.0;
        i += 1;
    }
    t[255] = 1.0;
    t
};

pub(super) struct BuiltWindow {
    pub(super) frames_f32: Vec<f32>,
    pub(super) frames_u8: Vec<u8>,
    pub(super) actions_discrete: Vec<u32>,
    pub(super) actions_continuous: Vec<f32>,
    pub(super) rewards: Vec<f32>,
    pub(super) dones: Vec<u8>,
    pub(super) frame_mask: Vec<u8>,
    pub(super) step_mask: Vec<u8>,
    pub(super) meta: WindowMeta,
    pub(super) frame_boxes: Option<Vec<Vec<FrameBox>>>,
}

impl Shared {
    pub(super) fn build_window(&self, spec: WindowSpec, epoch: u32, pos: usize) -> Result<BuiltWindow> {
        let mut rng = Rng::derive(&[self.cfg.seed, epoch as u64, pos as u64]);
        let plan = WindowAugmentPlan::sample(self.cfg.augment.as_ref(), &mut rng);
        let flip_map = self.cfg.augment.as_ref().and_then(|a| a.flip_action_map.as_ref());

        let t_len = self.total_t();
        let steps = t_len - 1;
        let stride = self.cfg.frame_stride;
        let [w, h] = self.cfg.size;
        let (wu, hu) = (w as usize, h as usize);
        let plane = wu * hu;
        let frame_elems = 3 * plane;

        let cached = match &self.ram {
            Some(c) => Some(c.get_episode(spec.ep)?),
            None => None,
        };
        let owned_transitions;
        let (orig_size, transitions): ([u32; 2], &EpisodeTransitions) = match &cached {
            Some(c) => (c.orig_size, c.transitions.as_ref().expect("SequenceLoader caches transitions")),
            None => {
                owned_transitions = self.ds.get_transitions(spec.ep)?;
                (self.ds.episode_resolution(spec.ep), &owned_transitions)
            }
        };

        let mut frames_f32 = if self.cfg.u8_frames { Vec::new() } else { vec![0.0f32; t_len * frame_elems] };
        let mut frames_u8 = if self.cfg.u8_frames { vec![0u8; t_len * frame_elems] } else { Vec::new() };
        let mut frame_mask = vec![0u8; t_len];
        let mut step_mask = vec![0u8; steps];
        let mut padded_prefix = 0usize;
        let mut first_real_frame: Option<usize> = None;

        // Resolve frame indices for all T slots using overflow-free unsigned arithmetic.
        let mut slot_indices = Vec::with_capacity(t_len);
        let ctx_off = self.cfg.context_len - 1;
        for (k, mask) in frame_mask.iter_mut().enumerate() {
            let maybe_idx = if k < ctx_off {
                let back = (ctx_off - k) * stride;
                spec.c_last.checked_sub(back)
            } else {
                Some(spec.c_last + (k - ctx_off) * stride)
            };
            match maybe_idx {
                None => {
                    padded_prefix += 1;
                    slot_indices.push(None);
                }
                Some(idx) => {
                    if first_real_frame.is_none() {
                        first_real_frame = Some(idx);
                    }
                    *mask = 1;
                    slot_indices.push(Some(idx));
                }
            }
        }

        // Write pixels for each slot (reusing frame 0 buffer for RepeatFirst) and record exact per-slot source dims.
        let mut repeat_zero_u8: Option<(Vec<u8>, [u32; 2])> = None;
        let mut repeat_zero_f32: Option<(Vec<f32>, [u32; 2])> = None;
        let mut slot_src_sizes = vec![orig_size; t_len];
        for (k, &maybe_idx) in slot_indices.iter().enumerate() {
            let dst_off = k * frame_elems;
            match maybe_idx {
                None => match self.cfg.start_padding {
                    StartPadding::Zero => {
                        // Already zero-filled!
                    }
                    StartPadding::RepeatFirst => {
                        if self.cfg.u8_frames {
                            if repeat_zero_u8.is_none() {
                                let mut b = vec![0u8; frame_elems];
                                let src_size =
                                    self.write_frame_u8(spec.ep, 0, cached.as_deref(), &plan, &mut b)?;
                                repeat_zero_u8 = Some((b, src_size));
                            }
                            let (buf, src_size) = repeat_zero_u8.as_ref().expect("populated");
                            frames_u8[dst_off..dst_off + frame_elems].copy_from_slice(buf);
                            slot_src_sizes[k] = *src_size;
                        } else {
                            if repeat_zero_f32.is_none() {
                                let mut b = vec![0.0f32; frame_elems];
                                let src_size =
                                    self.write_frame_f32(spec.ep, 0, cached.as_deref(), &plan, &mut b)?;
                                repeat_zero_f32 = Some((b, src_size));
                            }
                            let (buf, src_size) = repeat_zero_f32.as_ref().expect("populated");
                            frames_f32[dst_off..dst_off + frame_elems].copy_from_slice(buf);
                            slot_src_sizes[k] = *src_size;
                        }
                    }
                    StartPadding::None => unreachable!("unpadded window has negative frame index"),
                },
                Some(idx) => {
                    let src_size = if self.cfg.u8_frames {
                        self.write_frame_u8(
                            spec.ep,
                            idx,
                            cached.as_deref(),
                            &plan,
                            &mut frames_u8[dst_off..dst_off + frame_elems],
                        )?
                    } else {
                        self.write_frame_f32(
                            spec.ep,
                            idx,
                            cached.as_deref(),
                            &plan,
                            &mut frames_f32[dst_off..dst_off + frame_elems],
                        )?
                    };
                    slot_src_sizes[k] = src_size;
                }
            }
        }

        // Populate actions, rewards, dones, and step_mask for T - 1 transitions.
        let mut actions_discrete = if self.continuous { Vec::new() } else { vec![0u32; steps] };
        let mut actions_continuous =
            if self.continuous { vec![0.0f32; steps * self.action_dim] } else { Vec::new() };
        let mut rewards = vec![0.0f32; steps];
        let mut dones = vec![0u8; steps];

        for k in 0..steps {
            if let (Some(f_src), Some(_f_dst)) = (slot_indices[k], slot_indices[k + 1]) {
                step_mask[k] = 1;
                if self.continuous {
                    let a_off = f_src * self.action_dim;
                    let dst = &mut actions_continuous[k * self.action_dim..(k + 1) * self.action_dim];
                    dst.copy_from_slice(&transitions.actions_continuous[a_off..a_off + self.action_dim]);
                    plan.map_continuous_inplace(dst, flip_map);
                } else {
                    actions_discrete[k] = plan.map_discrete(transitions.actions_discrete[f_src], flip_map);
                }
                if let Some(ref r) = transitions.rewards {
                    // Sum rewards over strided substeps `[f_src .. f_src + stride)` (exact single step when stride == 1).
                    let end = (f_src + stride).min(r.len());
                    rewards[k] = r[f_src..end].iter().copied().sum();
                }
                if let Some(ref d) = transitions.dones {
                    let end = (f_src + stride).min(d.len());
                    // Propagate the strongest termination flag in the strided interval.
                    let mut flag = 0u8;
                    for &df in &d[f_src..end] {
                        let v = df.as_u8();
                        if v != 0 {
                            flag = v;
                            break;
                        }
                    }
                    dones[k] = flag;
                }
            }
        }

        let frame_boxes = self.episode_boxes.as_ref().map(|all_ep_boxes| {
            let ep_boxes = &all_ep_boxes[spec.ep];
            let mut win_boxes = Vec::with_capacity(t_len);
            let transform_slot = |src: &[FrameBox], src_size: [u32; 2]| -> Vec<FrameBox> {
                src.iter()
                    .filter_map(|b| {
                        let mapped = b.map_resize(src_size, self.cfg.size, self.cfg.resize_mode)?;
                        Some(if plan.flip_lr { mapped.flip_horizontal() } else { mapped })
                    })
                    .collect()
            };
            let mut repeat_zero_boxes: Option<Vec<FrameBox>> = None;
            for (k, &maybe_idx) in slot_indices.iter().enumerate() {
                match maybe_idx {
                    None => match self.cfg.start_padding {
                        StartPadding::Zero => win_boxes.push(Vec::new()),
                        StartPadding::RepeatFirst => {
                            let cached_first = repeat_zero_boxes
                                .get_or_insert_with(|| transform_slot(&ep_boxes[0], slot_src_sizes[k]));
                            win_boxes.push(cached_first.clone());
                        }
                        StartPadding::None => unreachable!("unpadded window has negative frame index"),
                    },
                    Some(idx) => win_boxes.push(transform_slot(&ep_boxes[idx], slot_src_sizes[k])),
                }
            }
            win_boxes
        });

        let meta = WindowMeta {
            episode_index: spec.ep,
            episode_id: self.ds.episode_id(spec.ep).to_string(),
            start_frame: first_real_frame.unwrap_or(0),
            frame_stride: stride,
            padded_prefix,
            valid_frames: t_len - padded_prefix,
            orig_size,
        };
        Ok(BuiltWindow {
            frames_f32,
            frames_u8,
            actions_discrete,
            actions_continuous,
            rewards,
            dones,
            frame_mask,
            step_mask,
            meta,
            frame_boxes,
        })
    }

    fn write_frame_u8(
        &self,
        ep: usize,
        frame_idx: usize,
        cached: Option<&CachedEpisode>,
        plan: &WindowAugmentPlan,
        dst: &mut [u8],
    ) -> Result<[u32; 2]> {
        let [w, h] = self.cfg.size;
        let (wu, hu) = (w as usize, h as usize);
        let plane = wu * hu;
        let (r, rest) = dst.split_at_mut(plane);
        let (g, b) = rest.split_at_mut(plane);
        let rgb_slice_owned;
        let (rgb, src_size): (&[u8], [u32; 2]) = if let Some(c) = cached {
            (c.frame_slice(frame_idx), c.frame_orig_sizes[frame_idx])
        } else if self.ds.episode_resolution(ep) == self.cfg.size
            && let Some(raw) = self.ds.get_raw_rgb24(ep, frame_idx)
            && raw.len() == plane * 3
        {
            (raw, self.cfg.size)
        } else {
            let img = self.ds.get_frame(ep, frame_idx)?;
            let dims = [img.width, img.height];
            rgb_slice_owned = resize_frame(&img, self.cfg.size, self.cfg.resize_mode);
            (&rgb_slice_owned.data, dims)
        };
        let stride = wu * 3;
        for y in 0..hu {
            let src_row = &rgb[y * stride..(y + 1) * stride];
            let rng = y * wu..(y + 1) * wu;
            if let Some(ref hsv) = plan.hsv {
                let mut pr = PlanarRow::U8 { r: &mut r[rng.clone()], g: &mut g[rng.clone()], b: &mut b[rng] };
                rgb_row_to_planar_fused(src_row, Some(hsv), plan.flip_lr, &mut pr);
            } else {
                rgb_to_planar_u8(
                    src_row,
                    &mut r[rng.clone()],
                    &mut g[rng.clone()],
                    &mut b[rng],
                    plan.flip_lr,
                );
            }
        }
        Ok(src_size)
    }

    fn write_frame_f32(
        &self,
        ep: usize,
        frame_idx: usize,
        cached: Option<&CachedEpisode>,
        plan: &WindowAugmentPlan,
        dst: &mut [f32],
    ) -> Result<[u32; 2]> {
        let [w, h] = self.cfg.size;
        let (wu, hu) = (w as usize, h as usize);
        let plane = wu * hu;
        let (r, rest) = dst.split_at_mut(plane);
        let (g, b) = rest.split_at_mut(plane);
        let rgb_slice_owned;
        let (rgb, src_size): (&[u8], [u32; 2]) = if let Some(c) = cached {
            (c.frame_slice(frame_idx), c.frame_orig_sizes[frame_idx])
        } else if self.ds.episode_resolution(ep) == self.cfg.size
            && let Some(raw) = self.ds.get_raw_rgb24(ep, frame_idx)
            && raw.len() == plane * 3
        {
            (raw, self.cfg.size)
        } else {
            let img = self.ds.get_frame(ep, frame_idx)?;
            let dims = [img.width, img.height];
            rgb_slice_owned = resize_frame(&img, self.cfg.size, self.cfg.resize_mode);
            (&rgb_slice_owned.data, dims)
        };
        let stride = wu * 3;
        let mut tmp_row = if self.cfg.normalize == FrameNormalize::NegOneToOne && plan.hsv.is_some() {
            vec![0u8; stride]
        } else {
            Vec::new()
        };
        for y in 0..hu {
            let src_row = &rgb[y * stride..(y + 1) * stride];
            let rng = y * wu..(y + 1) * wu;
            match self.cfg.normalize {
                FrameNormalize::ZeroToOne => {
                    if let Some(ref hsv) = plan.hsv {
                        let mut pr = PlanarRow::F32Div255 {
                            r: &mut r[rng.clone()],
                            g: &mut g[rng.clone()],
                            b: &mut b[rng],
                        };
                        rgb_row_to_planar_fused(src_row, Some(hsv), plan.flip_lr, &mut pr);
                    } else {
                        rgb_to_planar_f32_div255(
                            src_row,
                            &mut r[rng.clone()],
                            &mut g[rng.clone()],
                            &mut b[rng],
                            plan.flip_lr,
                        );
                    }
                }
                FrameNormalize::NegOneToOne => {
                    let row = if let Some(ref hsv) = plan.hsv {
                        tmp_row.copy_from_slice(src_row);
                        apply_hsv_row(&mut tmp_row, hsv);
                        &tmp_row[..]
                    } else {
                        src_row
                    };
                    let (rr, gg, bb) = (&mut r[rng.clone()], &mut g[rng.clone()], &mut b[rng]);
                    for (x, px) in row.as_chunks::<3>().0.iter().enumerate() {
                        let d = if plan.flip_lr { wu - 1 - x } else { x };
                        rr[d] = NEG_ONE_TO_ONE_LUT[px[0] as usize];
                        gg[d] = NEG_ONE_TO_ONE_LUT[px[1] as usize];
                        bb[d] = NEG_ONE_TO_ONE_LUT[px[2] as usize];
                    }
                }
            }
        }
        Ok(src_size)
    }
}

#[inline]
fn apply_hsv_row(row: &mut [u8], t: &HsvTables) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::has_avx2() {
        crate::simd::hsv::hsv_row_inplace(row, t);
        return;
    }
    hsv_row_inplace_scalar(row, t);
}
