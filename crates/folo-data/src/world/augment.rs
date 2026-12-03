//! Sequence resizing and temporally consistent per-window augmentation (HSV jitter + action-mapped horizontal flip).

use crate::error::{DataError, Result};
use crate::image::Image;
use crate::letterbox::{LetterboxOptions, letterbox};
use crate::resize::resize;
use crate::rng::Rng;
use crate::simd::hsv::HsvTables;
use crate::world::types::ActionSpace;
use serde::{Deserialize, Serialize};

/// How source frames are fitted to [`crate::world::loader::SequenceLoaderConfig::size`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResizeMode {
    /// Direct bilinear resize to `[width, height]`.
    #[default]
    Stretch,
    /// Aspect-preserving resize with centred grey (`114`) padding.
    Letterbox,
    /// Aspect-preserving scale to cover `[width, height]`, then centre-crop.
    CenterCrop,
}

/// Resizes `img` to `[target_w, target_h]` according to `mode`.
pub fn resize_frame(img: &Image, size: [u32; 2], mode: ResizeMode) -> Image {
    let [tw, th] = size;
    if img.width == tw && img.height == th {
        return img.clone();
    }
    match mode {
        ResizeMode::Stretch => resize(img, tw, th),
        ResizeMode::Letterbox => letterbox(img, tw, th, &LetterboxOptions::default()).0,
        ResizeMode::CenterCrop => {
            let scale = (tw as f64 / img.width as f64).max(th as f64 / img.height as f64);
            let rw = ((img.width as f64 * scale).round() as u32).max(tw);
            let rh = ((img.height as f64 * scale).round() as u32).max(th);
            let scaled = resize(img, rw, rh);
            let ox = ((rw - tw) / 2) as usize;
            let oy = ((rh - th) / 2) as usize;
            let src_stride = rw as usize * 3;
            let dst_stride = tw as usize * 3;
            let mut data = vec![0u8; dst_stride * th as usize];
            for y in 0..th as usize {
                let src_row = &scaled.data[(oy + y) * src_stride + ox * 3..][..dst_stride];
                data[y * dst_stride..(y + 1) * dst_stride].copy_from_slice(src_row);
            }
            Image { width: tw, height: th, data }
        }
    }
}

/// Explicit action transformation paired with a horizontal frame flip.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FlipActionMap {
    /// Discrete action permutation: `new_action = perm[old_action as usize]`.
    Discrete {
        /// Mapping table of length `num_actions`.
        perm: Vec<u32>,
    },
    /// Continuous action indices whose sign is negated on horizontal flip.
    ContinuousNegate {
        /// Dimension indices in `0..dim` to negate.
        dims: Vec<usize>,
    },
}

/// Temporally consistent per-window augmentation settings.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SequenceAugmentConfig {
    /// HSV jitter gains `[h, s, v]` applied identically to every frame of a window.
    pub hsv: [f32; 3],
    /// Probability in `[0, 1]` of flipping every frame of a window horizontally and remapping actions.
    pub flip_lr: f32,
    /// Action remapping required whenever `flip_lr > 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flip_action_map: Option<FlipActionMap>,
}

impl SequenceAugmentConfig {
    /// Validates augmentation parameters against `space`.
    pub fn validate(&self, space: &ActionSpace) -> Result<()> {
        for (name, g) in [("hsv[0]", self.hsv[0]), ("hsv[1]", self.hsv[1]), ("hsv[2]", self.hsv[2])] {
            if !g.is_finite() || g < 0.0 {
                return Err(DataError::Config(format!("augment {name} must be finite and >= 0, got {g}")));
            }
        }
        if !self.flip_lr.is_finite() || !(0.0..=1.0).contains(&self.flip_lr) {
            return Err(DataError::Config(format!(
                "augment flip_lr must be in [0, 1], got {}",
                self.flip_lr
            )));
        }
        if self.flip_lr > 0.0 && self.flip_action_map.is_none() {
            return Err(DataError::Config("augment flip_lr > 0 requires an explicit flip_action_map".into()));
        }
        if let Some(map) = &self.flip_action_map {
            match (space, map) {
                (ActionSpace::Discrete { names }, FlipActionMap::Discrete { perm }) => {
                    if perm.len() != names.len() {
                        return Err(DataError::Config(format!(
                            "flip_action_map perm length {} != {} discrete actions",
                            perm.len(),
                            names.len()
                        )));
                    }
                    for (i, &target) in perm.iter().enumerate() {
                        if (target as usize) >= names.len() {
                            return Err(DataError::Config(format!(
                                "flip_action_map perm[{i}] = {target} out of range (num_actions={})",
                                names.len()
                            )));
                        }
                    }
                }
                (ActionSpace::Continuous { dim, .. }, FlipActionMap::ContinuousNegate { dims }) => {
                    for &d in dims {
                        if d >= *dim {
                            return Err(DataError::Config(format!(
                                "flip_action_map dim {d} out of range (dim={dim})"
                            )));
                        }
                    }
                }
                _ => {
                    return Err(DataError::Config(
                        "flip_action_map kind does not match dataset action_space".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Per-window sampled augmentation parameters applied identically across all `T` frames of the window.
pub(crate) struct WindowAugmentPlan {
    pub(crate) hsv: Option<HsvTables>,
    pub(crate) flip_lr: bool,
}

impl WindowAugmentPlan {
    /// Draws window-level augmentation parameters from `rng`.
    pub(crate) fn sample(cfg: Option<&SequenceAugmentConfig>, rng: &mut Rng) -> Self {
        let Some(cfg) = cfg else {
            return WindowAugmentPlan { hsv: None, flip_lr: false };
        };
        let r = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)];
        let hsv = if cfg.hsv.iter().all(|&g| g == 0.0) {
            None
        } else {
            HsvTables::new(r[0] * cfg.hsv[0], 1.0 + r[1] * cfg.hsv[1], 1.0 + r[2] * cfg.hsv[2])
        };
        let flip_lr = rng.chance(cfg.flip_lr);
        WindowAugmentPlan { hsv, flip_lr }
    }

    /// Maps a discrete action when `flip_lr` is active.
    #[inline]
    pub(crate) fn map_discrete(&self, action: u32, map: Option<&FlipActionMap>) -> u32 {
        if !self.flip_lr {
            return action;
        }
        match map {
            Some(FlipActionMap::Discrete { perm }) => perm.get(action as usize).copied().unwrap_or(action),
            _ => action,
        }
    }

    /// Applies horizontal-flip sign negation in place to a continuous action slice when `flip_lr` is active.
    #[inline]
    pub(crate) fn map_continuous_inplace(&self, vals: &mut [f32], map: Option<&FlipActionMap>) {
        if !self.flip_lr {
            return;
        }
        if let Some(FlipActionMap::ContinuousNegate { dims }) = map {
            for &d in dims {
                if let Some(v) = vals.get_mut(d) {
                    *v = -*v;
                }
            }
        }
    }
}
