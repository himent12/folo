//! Single-window decoding, resize, sequence augmentation, planar pixel formatting, and transition extraction.

use super::index::WindowSpec;
use super::{FrameNormalize, Shared, StartPadding};
use crate::error::Result;
use crate::rng::Rng;
use crate::simd::PlanarRow;
use crate::simd::hsv::rgb_row_to_planar_fused;
use crate::simd::planar::{rgb_to_planar_f32_div255, rgb_to_planar_u8};
use crate::world::augment::{WindowAugmentPlan, apply_hsv_row, crop_rgb_slice, resize_frame, resolve_crop};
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

#[inline]
fn rgb_row_to_neg_one_to_one(row: &[u8], r: &mut [f32], g: &mut [f32], b: &mut [f32], flip_lr: bool) {
    let w = r.len();
    for (x, px) in row.as_chunks::<3>().0.iter().enumerate() {
        let d = if flip_lr { w - 1 - x } else { x };
        r[d] = NEG_ONE_TO_ONE_LUT[px[0] as usize];
        g[d] = NEG_ONE_TO_ONE_LUT[px[1] as usize];
        b[d] = NEG_ONE_TO_ONE_LUT[px[2] as usize];
    }
}

#[inline]
fn split_planes_mut<T>(dst: &mut [T], plane: usize) -> (&mut [T], &mut [T], &mut [T]) {
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    (r, g, b)
}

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

        let (t_len, stride) = (self.total_t(), self.cfg.frame_stride);
        let steps = t_len - 1;
        let frame_elems = 3 * self.cfg.size[0] as usize * self.cfg.size[1] as usize;

        let cached = self.ram.as_ref().map(|c| c.get_episode(spec.ep)).transpose()?;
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
                spec.c_last.checked_sub((ctx_off - k) * stride)
            } else {
                Some(spec.c_last + (k - ctx_off) * stride)
            };
            match maybe_idx {
                None => {
                    padded_prefix += 1;
                    slot_indices.push(None);
                }
                Some(idx) => {
                    first_real_frame.get_or_insert(idx);
                    *mask = 1;
                    slot_indices.push(Some(idx));
                }
            }
        }

        let mut repeat_slot: Option<(usize, [u32; 2])> = None;
        let mut rgb_scratch =
            if plan.needs_rgb_buffer() && plan.crop.is_none() { vec![0u8; frame_elems] } else { Vec::new() };
        let mut slot_src_sizes = vec![orig_size; t_len];
        for (k, &maybe_idx) in slot_indices.iter().enumerate() {
            let dst_rng = k * frame_elems..(k + 1) * frame_elems;
            let frame_idx = match maybe_idx {
                Some(idx) => idx,
                None => match self.cfg.start_padding {
                    StartPadding::Zero => continue,
                    StartPadding::RepeatFirst => {
                        if let Some((src_k, sz)) = repeat_slot {
                            let src_rng = src_k * frame_elems..(src_k + 1) * frame_elems;
                            if self.cfg.u8_frames {
                                frames_u8.copy_within(src_rng, dst_rng.start);
                            } else {
                                frames_f32.copy_within(src_rng, dst_rng.start);
                            }
                            slot_src_sizes[k] = sz;
                            continue;
                        }
                        0
                    }
                    StartPadding::None => unreachable!("unpadded window has negative frame index"),
                },
            };
            let sz = if self.cfg.u8_frames {
                self.write_frame_u8(
                    spec.ep,
                    frame_idx,
                    cached.as_deref(),
                    &plan,
                    &mut rgb_scratch,
                    &mut frames_u8[dst_rng],
                )?
            } else {
                self.write_frame_f32(
                    spec.ep,
                    frame_idx,
                    cached.as_deref(),
                    &plan,
                    &mut rgb_scratch,
                    &mut frames_f32[dst_rng],
                )?
            };
            slot_src_sizes[k] = sz;
            if maybe_idx.is_none() {
                repeat_slot = Some((k, sz));
            }
        }

        // Populate actions, rewards, dones, and step_mask for T - 1 transitions.
        let mut actions_discrete = if self.continuous { Vec::new() } else { vec![0u32; steps] };
        let mut actions_continuous =
            if self.continuous { vec![0.0f32; steps * self.action_dim] } else { Vec::new() };
        let mut rewards = vec![0.0f32; steps];
        let mut dones = vec![0u8; steps];

        for k in 0..steps {
            if let (Some(f_src), Some(_)) = (slot_indices[k], slot_indices[k + 1]) {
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
                    let end = (f_src + stride).min(r.len());
                    rewards[k] = r[f_src..end].iter().copied().sum();
                }
                if let Some(ref d) = transitions.dones {
                    let end = (f_src + stride).min(d.len());
                    dones[k] = d[f_src..end].iter().map(|df| df.as_u8()).find(|&v| v != 0).unwrap_or(0);
                }
            }
        }

        let frame_boxes = self.episode_boxes.as_ref().map(|all_ep_boxes| {
            let ep_boxes = &all_ep_boxes[spec.ep];
            let transform = |src: &[FrameBox], src_size: [u32; 2]| -> Vec<FrameBox> {
                src.iter()
                    .filter_map(|b| plan.map_box(b, src_size, self.cfg.size, self.cfg.resize_mode))
                    .collect()
            };
            let mut repeat_zero: Option<Vec<FrameBox>> = None;
            slot_indices
                .iter()
                .enumerate()
                .map(|(k, &maybe_idx)| match maybe_idx {
                    None => match self.cfg.start_padding {
                        StartPadding::Zero => Vec::new(),
                        StartPadding::RepeatFirst => repeat_zero
                            .get_or_insert_with(|| transform(&ep_boxes[0], slot_src_sizes[k]))
                            .clone(),
                        StartPadding::None => unreachable!("unpadded window has negative frame index"),
                    },
                    Some(idx) => transform(&ep_boxes[idx], slot_src_sizes[k]),
                })
                .collect()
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

    fn with_rgb(
        &self,
        ep: usize,
        frame_idx: usize,
        cached: Option<&CachedEpisode>,
        resized: bool,
        f: impl FnOnce(&[u8], [u32; 2]),
    ) -> Result<[u32; 2]> {
        let [w, h] = self.cfg.size;
        let plane = w as usize * h as usize;
        if let Some(c) = cached {
            if let Some((src_rgb, src_dims)) = c.source_frame(frame_idx) {
                if !resized || src_dims == self.cfg.size {
                    f(src_rgb, src_dims);
                } else {
                    let src_img =
                        crate::Image { width: src_dims[0], height: src_dims[1], data: src_rgb.to_vec() };
                    f(&resize_frame(&src_img, self.cfg.size, self.cfg.resize_mode).data, src_dims);
                }
                return Ok(src_dims);
            }
            if resized || c.frame_orig_sizes[frame_idx] == self.cfg.size {
                let dims = if resized { c.frame_orig_sizes[frame_idx] } else { self.cfg.size };
                f(c.frame_slice(frame_idx), dims);
                return Ok(dims);
            }
        }
        if self.ds.episode_resolution(ep) == self.cfg.size
            && let Some(raw) = self.ds.get_raw_rgb24(ep, frame_idx)
            && raw.len() == plane * 3
        {
            f(raw, self.cfg.size);
            return Ok(self.cfg.size);
        }
        let img = self.ds.get_frame(ep, frame_idx)?;
        let dims = [img.width, img.height];
        if resized {
            f(&resize_frame(&img, self.cfg.size, self.cfg.resize_mode).data, dims);
        } else {
            f(&img.data, dims);
        }
        Ok(dims)
    }

    fn with_frame_rgb(
        &self,
        ep: usize,
        frame_idx: usize,
        cached: Option<&CachedEpisode>,
        plan: &WindowAugmentPlan,
        rgb_scratch: &mut Vec<u8>,
        f: impl FnOnce(&[u8], bool),
    ) -> Result<[u32; 2]> {
        if plan.needs_rgb_buffer() {
            let (wu, hu) = (self.cfg.size[0] as usize, self.cfg.size[1] as usize);
            let dims = if let Some(crop) = plan.crop {
                self.with_rgb(ep, frame_idx, cached, false, |src, src_dims| {
                    let cropped = crop_rgb_slice(src, src_dims, resolve_crop(crop, src_dims).0);
                    *rgb_scratch = resize_frame(&cropped, self.cfg.size, self.cfg.resize_mode).data;
                })?
            } else {
                self.with_rgb(ep, frame_idx, cached, true, |rgb, _| rgb_scratch.copy_from_slice(rgb))?
            };
            plan.apply_rgb_inplace(rgb_scratch, wu, hu);
            f(rgb_scratch, false);
            Ok(dims)
        } else {
            self.with_rgb(ep, frame_idx, cached, true, |rgb, _| f(rgb, true))
        }
    }

    fn write_frame_u8(
        &self,
        ep: usize,
        frame_idx: usize,
        cached: Option<&CachedEpisode>,
        plan: &WindowAugmentPlan,
        rgb_scratch: &mut Vec<u8>,
        dst: &mut [u8],
    ) -> Result<[u32; 2]> {
        let (wu, hu) = (self.cfg.size[0] as usize, self.cfg.size[1] as usize);
        let (r, g, b) = split_planes_mut(dst, wu * hu);
        let stride = wu * 3;
        self.with_frame_rgb(ep, frame_idx, cached, plan, rgb_scratch, |rgb, need_hsv| {
            let hsv = need_hsv.then_some(plan.hsv.as_ref()).flatten();
            for y in 0..hu {
                let (src_row, rng) = (&rgb[y * stride..(y + 1) * stride], y * wu..(y + 1) * wu);
                if let Some(h) = hsv {
                    let mut pr =
                        PlanarRow::U8 { r: &mut r[rng.clone()], g: &mut g[rng.clone()], b: &mut b[rng] };
                    rgb_row_to_planar_fused(src_row, Some(h), plan.flip_lr, &mut pr);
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
        })
    }

    fn write_frame_f32(
        &self,
        ep: usize,
        frame_idx: usize,
        cached: Option<&CachedEpisode>,
        plan: &WindowAugmentPlan,
        rgb_scratch: &mut Vec<u8>,
        dst: &mut [f32],
    ) -> Result<[u32; 2]> {
        let (wu, hu) = (self.cfg.size[0] as usize, self.cfg.size[1] as usize);
        let (r, g, b) = split_planes_mut(dst, wu * hu);
        let stride = wu * 3;
        let mut tmp_row = Vec::new();
        self.with_frame_rgb(ep, frame_idx, cached, plan, rgb_scratch, |rgb, need_hsv| {
            let hsv = need_hsv.then_some(plan.hsv.as_ref()).flatten();
            if self.cfg.normalize == FrameNormalize::NegOneToOne && hsv.is_some() {
                tmp_row.resize(stride, 0);
            }
            for y in 0..hu {
                let (src_row, rng) = (&rgb[y * stride..(y + 1) * stride], y * wu..(y + 1) * wu);
                let (rr, gg, bb) = (&mut r[rng.clone()], &mut g[rng.clone()], &mut b[rng]);
                match self.cfg.normalize {
                    FrameNormalize::ZeroToOne => {
                        if let Some(h) = hsv {
                            let mut pr = PlanarRow::F32Div255 { r: rr, g: gg, b: bb };
                            rgb_row_to_planar_fused(src_row, Some(h), plan.flip_lr, &mut pr);
                        } else {
                            rgb_to_planar_f32_div255(src_row, rr, gg, bb, plan.flip_lr);
                        }
                    }
                    FrameNormalize::NegOneToOne => {
                        let row = if let Some(h) = hsv {
                            tmp_row.copy_from_slice(src_row);
                            apply_hsv_row(&mut tmp_row, h);
                            &tmp_row[..]
                        } else {
                            src_row
                        };
                        rgb_row_to_neg_one_to_one(row, rr, gg, bb, plan.flip_lr);
                    }
                }
            }
        })
    }
}
