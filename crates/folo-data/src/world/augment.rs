//! Sequence resizing and temporally consistent per-window augmentation (HSV jitter, brightness/contrast,
//! white-balance color temperature, grayscale, 3×3 box blur, Irwin-Hall sensor noise, random crop/zoom,
//! replicate-edge translation, and action-mapped horizontal flip).

use crate::augment::box_blur_3x3;
use crate::error::Result;
use crate::image::Image;
use crate::letterbox::{LetterboxOptions, letterbox};
use crate::resize::resize;
use crate::rng::Rng;
use crate::simd::hsv::HsvTables;
use crate::world::boxes::FrameBox;
use crate::world::types::ActionSpace;
use serde::{Deserialize, Serialize};

/// Minimum fraction of a box's area that must remain after crop/translate clipping to be kept.
pub(crate) const MIN_CROP_AREA_RATIO: f32 = 0.10;
/// Minimum box side length in target pixels after crop/translate clipping to be kept.
pub(crate) const MIN_BOX_SIDE_PX: f32 = 2.0;
/// Exact `sqrt(3)` constant for zero-`libm` unit-variance Irwin-Hall-4 sensor noise.
const SQRT_3: f32 = 1.732_050_8;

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
///
/// Every enabled transform is sampled once per sequence window and applied identically across all `T` frames
/// of that window so temporal dynamics remain coherent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SequenceAugmentConfig {
    /// HSV jitter gains `[h, s, v]` applied identically to every frame of a window.
    pub hsv: [f32; 3],
    /// Probability in `[0, 1]` of flipping every frame of a window horizontally and remapping actions.
    pub flip_lr: f32,
    /// Action remapping required whenever `flip_lr > 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flip_action_map: Option<FlipActionMap>,
    /// Affine RGB `[brightness, contrast]` jitter magnitudes in `[0, 1]` (`gain = 1 + u_c * c`, `bias = u_b * b`).
    pub brightness_contrast: [f32; 2],
    /// White-balance colour-temperature shift magnitude in `[0, 1]` (`R*(1+d), G, B*(1-d)`).
    pub color_temp: f32,
    /// Probability in `[0, 1]` of converting every frame in the window to BT.601 luminance grayscale.
    pub gray_prob: f32,
    /// Probability in `[0, 1]` of applying separable 3×3 box blur to every frame in the window.
    pub blur_prob: f32,
    /// Additive zero-`libm` Irwin-Hall sensor noise standard deviation in `[0, 1]`.
    pub noise_std: f32,
    /// Window-consistent random zoom/crop fraction `[min, max]` in `(0, 1]` applied before resize.
    pub crop_scale: [f32; 2],
    /// Window-consistent random translation fraction in `[0, 1)` with replicate-edge padding.
    pub translate_frac: f32,
}

impl Default for SequenceAugmentConfig {
    fn default() -> Self {
        Self {
            hsv: [0.0; 3],
            flip_lr: 0.0,
            flip_action_map: None,
            brightness_contrast: [0.0, 0.0],
            color_temp: 0.0,
            gray_prob: 0.0,
            blur_prob: 0.0,
            noise_std: 0.0,
            crop_scale: [1.0, 1.0],
            translate_frac: 0.0,
        }
    }
}

impl SequenceAugmentConfig {
    /// Non-destructive domain-generalization preset combining photometric, sensor, and mild crop/translate
    /// augmentation without requiring an action-specific `flip_action_map`.
    pub fn domain_generalization() -> Self {
        Self {
            hsv: [0.02, 0.25, 0.25],
            flip_lr: 0.0,
            flip_action_map: None,
            brightness_contrast: [0.15, 0.20],
            color_temp: 0.12,
            gray_prob: 0.05,
            blur_prob: 0.10,
            noise_std: 0.02,
            crop_scale: [0.85, 1.0],
            translate_frac: 0.06,
        }
    }

    /// True if any pixel-space (non-flip) augmentation is enabled.
    pub fn has_pixel_augment(&self) -> bool {
        self.hsv.iter().any(|&g| g > 0.0)
            || self.brightness_contrast.iter().any(|&g| g > 0.0)
            || self.color_temp > 0.0
            || self.gray_prob > 0.0
            || self.blur_prob > 0.0
            || self.noise_std > 0.0
            || self.crop_scale[0] < 1.0
            || self.crop_scale[1] < 1.0
            || self.translate_frac > 0.0
    }

    /// True if any augmentation (pixel-space or horizontal flip) is enabled.
    pub fn is_active(&self) -> bool {
        self.has_pixel_augment() || self.flip_lr > 0.0
    }

    /// Validates all scalar parameter ranges independent of an [`ActionSpace`].
    pub fn validate_params(&self) -> Result<()> {
        use crate::world::{bail_cfg, check_closed_f32};
        for (i, g) in self.hsv.into_iter().enumerate() {
            if !g.is_finite() || g < 0.0 {
                bail_cfg!("augment hsv[{i}] must be finite and >= 0, got {g}");
            }
        }
        for (name, v) in [
            ("augment flip_lr", self.flip_lr),
            ("augment brightness_contrast[0]", self.brightness_contrast[0]),
            ("augment brightness_contrast[1]", self.brightness_contrast[1]),
            ("augment color_temp", self.color_temp),
            ("augment gray_prob", self.gray_prob),
            ("augment blur_prob", self.blur_prob),
            ("augment noise_std", self.noise_std),
        ] {
            check_closed_f32(name, v, 0.0, 1.0)?;
        }
        let [cmin, cmax] = self.crop_scale;
        if !cmin.is_finite() || !cmax.is_finite() || cmin <= 0.0 || cmin > cmax || cmax > 1.0 {
            bail_cfg!("augment crop_scale must satisfy 0 < min <= max <= 1, got [{cmin}, {cmax}]");
        }
        if !self.translate_frac.is_finite() || !(0.0..1.0).contains(&self.translate_frac) {
            bail_cfg!("augment translate_frac must be finite in [0, 1), got {}", self.translate_frac);
        }
        if self.flip_lr > 0.0 && self.flip_action_map.is_none() {
            bail_cfg!("augment flip_lr > 0 requires an explicit flip_action_map");
        }
        Ok(())
    }

    /// Validates augmentation parameters against `space`.
    pub fn validate(&self, space: &ActionSpace) -> Result<()> {
        use crate::world::bail_cfg;
        self.validate_params()?;
        if let Some(map) = &self.flip_action_map {
            match (space, map) {
                (ActionSpace::Discrete { names }, FlipActionMap::Discrete { perm }) => {
                    if perm.len() != names.len() {
                        bail_cfg!(
                            "flip_action_map perm length {} != {} discrete actions",
                            perm.len(),
                            names.len()
                        );
                    }
                    if let Some((i, &target)) =
                        perm.iter().enumerate().find(|&(_, &t)| (t as usize) >= names.len())
                    {
                        bail_cfg!(
                            "flip_action_map perm[{i}] = {target} out of range (num_actions={})",
                            names.len()
                        );
                    }
                }
                (ActionSpace::Continuous { dim, .. }, FlipActionMap::ContinuousNegate { dims }) => {
                    if let Some(&d) = dims.iter().find(|&&d| d >= *dim) {
                        bail_cfg!("flip_action_map dim {d} out of range (dim={dim})");
                    }
                }
                _ => bail_cfg!("flip_action_map kind does not match dataset action_space"),
            }
        }
        Ok(())
    }
}

/// Normalized window-consistent crop specification sampled once per window.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CropSpec {
    pub(crate) x0_frac: f32,
    pub(crate) y0_frac: f32,
    pub(crate) scale: f32,
}

/// Resolves a normalized [`CropSpec`] to exact integer pixel rect `[x0, y0, cw, ch]` and exact normalized
/// bounds `[nx0, ny0, nx1, ny1]` on a source frame of `src_size`.
#[inline]
pub(crate) fn resolve_crop(crop: CropSpec, src_size: [u32; 2]) -> ([u32; 4], [f32; 4]) {
    let [ow, oh] = src_size;
    let cw = ((crop.scale * ow as f32).round() as u32).clamp(1, ow);
    let ch = ((crop.scale * oh as f32).round() as u32).clamp(1, oh);
    let x0 = ((crop.x0_frac * ow as f32).round() as u32).min(ow - cw);
    let y0 = ((crop.y0_frac * oh as f32).round() as u32).min(oh - ch);
    let norm = [
        x0 as f32 / ow as f32,
        y0 as f32 / oh as f32,
        (x0 + cw) as f32 / ow as f32,
        (y0 + ch) as f32 / oh as f32,
    ];
    ([x0, y0, cw, ch], norm)
}

/// Resolves a normalized translation `(tx_frac, ty_frac)` to integer pixel offsets `(dx_px, dy_px)`.
#[inline]
pub(crate) fn resolve_translate(tx_frac: f32, ty_frac: f32, target_size: [u32; 2]) -> (i32, i32) {
    let dx = (tx_frac * target_size[0] as f32).round() as i32;
    let dy = (ty_frac * target_size[1] as f32).round() as i32;
    (dx, dy)
}

/// Crops an RGB24 buffer of `[ow, oh]` to pixel rect `[x0, y0, cw, ch]`.
pub(crate) fn crop_rgb_slice(src: &[u8], src_size: [u32; 2], rect: [u32; 4]) -> Image {
    let [ow, _oh] = src_size;
    let [x0, y0, cw, ch] = rect;
    let src_stride = ow as usize * 3;
    let dst_stride = cw as usize * 3;
    let mut data = vec![0u8; dst_stride * ch as usize];
    for y in 0..ch as usize {
        let src_off = (y0 as usize + y) * src_stride + x0 as usize * 3;
        data[y * dst_stride..(y + 1) * dst_stride].copy_from_slice(&src[src_off..src_off + dst_stride]);
    }
    Image { width: cw, height: ch, data }
}

/// Neutral constant pad value (`114` gray, matching letterbox padding) used for exposed borders on translation
/// so foreground pixels touching an image edge are never smeared outside their ground-truth bounding boxes.
const TRANSLATE_PAD_RGB: u8 = 114;

/// Shifts a tightly packed RGB24 image buffer `[w, h]` in place by `(dx_px, dy_px)` using constant neutral gray
/// padding (`114`) on newly exposed borders so object edges are never smeared outside their labels.
pub(crate) fn translate_rgb_inplace(buf: &mut [u8], w: usize, h: usize, dx_px: i32, dy_px: i32) {
    if w == 0 || h == 0 || (dx_px == 0 && dy_px == 0) {
        return;
    }
    let stride = w * 3;
    // 1. Vertical shift in place.
    if dy_px != 0 {
        let dy = (dy_px.unsigned_abs() as usize).min(h);
        if dy >= h {
            buf.fill(TRANSLATE_PAD_RGB);
            return;
        }
        if dy_px > 0 {
            for y in (dy..h).rev() {
                buf.copy_within((y - dy) * stride..(y - dy + 1) * stride, y * stride);
            }
            buf[..dy * stride].fill(TRANSLATE_PAD_RGB);
        } else {
            let keep = h - dy;
            for y in 0..keep {
                buf.copy_within((y + dy) * stride..(y + dy + 1) * stride, y * stride);
            }
            buf[keep * stride..h * stride].fill(TRANSLATE_PAD_RGB);
        }
    }
    // 2. Horizontal shift in place, row by row.
    if dx_px != 0 {
        let dx = (dx_px.unsigned_abs() as usize).min(w);
        let keep = w - dx;
        for row in buf.chunks_exact_mut(stride) {
            if dx_px > 0 {
                if keep > 0 {
                    row.copy_within(0..keep * 3, dx * 3);
                }
                row[..dx * 3].fill(TRANSLATE_PAD_RGB);
            } else {
                if keep > 0 {
                    row.copy_within(dx * 3..stride, 0);
                }
                row[keep * 3..stride].fill(TRANSLATE_PAD_RGB);
            }
        }
    }
}

/// Applies a precomputed per-channel RGB `[u8; 256]` LUT in place to tightly packed RGB24 pixels.
#[inline]
pub(crate) fn apply_rgb_lut(buf: &mut [u8], lut: &[[u8; 256]; 3]) {
    for px in buf.as_chunks_mut::<3>().0 {
        px[0] = lut[0][px[0] as usize];
        px[1] = lut[1][px[1] as usize];
        px[2] = lut[2][px[2] as usize];
    }
}

/// Builds a precomputed per-channel RGB `[u8; 256]` LUT combining affine brightness/contrast (`gain`, `bias`)
/// and colour temperature (`wb_shift`: `R*(1+d), G, B*(1-d)`).
pub(crate) fn build_rgb_lut(gain: f32, bias: f32, wb_shift: f32) -> [[u8; 256]; 3] {
    [1.0 + wb_shift, 1.0, 1.0 - wb_shift].map(|s| {
        std::array::from_fn(|i| {
            (((i as f32 * (1.0 / 255.0) * gain + bias) * s) * 255.0).round().clamp(0.0, 255.0) as u8
        })
    })
}

/// Per-window sampled augmentation parameters applied identically across all `T` frames of the window.
#[derive(Default)]
pub(crate) struct WindowAugmentPlan {
    pub(crate) hsv: Option<HsvTables>,
    pub(crate) flip_lr: bool,
    pub(crate) rgb_lut: Option<[[u8; 256]; 3]>,
    pub(crate) grayscale: bool,
    pub(crate) blur: bool,
    pub(crate) noise_std: f32,
    pub(crate) noise_seed: u64,
    pub(crate) crop: Option<CropSpec>,
    pub(crate) translate: Option<(f32, f32)>,
}

impl WindowAugmentPlan {
    /// Draws window-level augmentation parameters from `rng`.
    ///
    /// Preserves the exact RNG consumption order of `hsv` and `flip_lr` first so legacy configs with only
    /// `hsv`/`flip_lr` remain bit-identical.
    pub(crate) fn sample(cfg: Option<&SequenceAugmentConfig>, rng: &mut Rng) -> Self {
        let Some(cfg) = cfg else { return Self::default() };
        let r = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)];
        let hsv = if cfg.hsv.iter().all(|&g| g == 0.0) {
            None
        } else {
            HsvTables::new(r[0] * cfg.hsv[0], 1.0 + r[1] * cfg.hsv[1], 1.0 + r[2] * cfg.hsv[2])
        };
        let flip_lr = rng.chance(cfg.flip_lr);

        let [b_mag, c_mag] = cfg.brightness_contrast;
        let rgb_lut = (b_mag > 0.0 || c_mag > 0.0 || cfg.color_temp > 0.0).then(|| {
            let bias = if b_mag > 0.0 { rng.uniform(-1.0, 1.0) * b_mag } else { 0.0 };
            let gain = if c_mag > 0.0 { 1.0 + rng.uniform(-1.0, 1.0) * c_mag } else { 1.0 };
            let wb = if cfg.color_temp > 0.0 { rng.uniform(-1.0, 1.0) * cfg.color_temp } else { 0.0 };
            build_rgb_lut(gain, bias, wb)
        });
        let (grayscale, blur) = (rng.chance(cfg.gray_prob), rng.chance(cfg.blur_prob));
        let (noise_std, noise_seed) =
            if cfg.noise_std > 0.0 { (cfg.noise_std, rng.next_u64()) } else { (0.0, 0) };
        let crop = (cfg.crop_scale[0] < 1.0 || cfg.crop_scale[1] < 1.0).then(|| {
            let scale = if cfg.crop_scale[0] == cfg.crop_scale[1] {
                cfg.crop_scale[0]
            } else {
                rng.uniform(cfg.crop_scale[0], cfg.crop_scale[1])
            };
            let max_off = (1.0 - scale).max(0.0);
            let off = |r: &mut Rng| if max_off > 0.0 { r.uniform(0.0, max_off) } else { 0.0 };
            CropSpec { x0_frac: off(rng), y0_frac: off(rng), scale }
        });
        let translate = (cfg.translate_frac > 0.0).then(|| {
            (
                rng.uniform(-cfg.translate_frac, cfg.translate_frac),
                rng.uniform(-cfg.translate_frac, cfg.translate_frac),
            )
        });

        WindowAugmentPlan { hsv, flip_lr, rgb_lut, grayscale, blur, noise_std, noise_seed, crop, translate }
    }

    /// True if any post-resize or pre-resize transform beyond HSV/flip requires an intermediate RGB buffer.
    #[inline]
    pub(crate) fn needs_rgb_buffer(&self) -> bool {
        self.rgb_lut.is_some()
            || self.grayscale
            || self.blur
            || self.noise_std > 0.0
            || self.crop.is_some()
            || self.translate.is_some()
    }

    /// Applies the sampled post-resize RGB transforms (translate, HSV, brightness/contrast/color-temp LUT,
    /// BT.601 grayscale, 3×3 box blur, and deterministic Irwin-Hall sensor noise) in place to `buf`.
    pub(crate) fn apply_rgb_inplace(&self, buf: &mut Vec<u8>, w: usize, h: usize) {
        if let Some((tx, ty)) = self.translate {
            let (dx, dy) = resolve_translate(tx, ty, [w as u32, h as u32]);
            translate_rgb_inplace(buf, w, h, dx, dy);
        }
        if let Some(ref hsv) = self.hsv {
            let stride = w * 3;
            for y in 0..h {
                apply_hsv_row(&mut buf[y * stride..(y + 1) * stride], hsv);
            }
        }
        if let Some(ref lut) = self.rgb_lut {
            apply_rgb_lut(buf, lut);
        }
        if self.grayscale {
            for px in buf.as_chunks_mut::<3>().0 {
                let luma = ((77 * px[0] as u32 + 150 * px[1] as u32 + 29 * px[2] as u32 + 128) >> 8) as u8;
                *px = [luma, luma, luma];
            }
        }
        if self.blur {
            let data = std::mem::take(buf);
            let mut img = Image { width: w as u32, height: h as u32, data };
            box_blur_3x3(&mut img);
            *buf = img.data;
        }
        if self.noise_std > 0.0 {
            let scale = self.noise_std * (255.0 * SQRT_3 / 65536.0);
            let mut nrng = Rng::new(self.noise_seed);
            for b in buf.iter_mut() {
                let bits = nrng.next_u64();
                let sum = (bits & 0xFFFF) as i32
                    + ((bits >> 16) & 0xFFFF) as i32
                    + ((bits >> 32) & 0xFFFF) as i32
                    + ((bits >> 48) & 0xFFFF) as i32;
                let delta = (sum as f32 - 131_070.0) * scale;
                *b = (*b as f32 + delta).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    /// Maps a [`FrameBox`] through this window's crop, resize, translate, visibility filtering, and horizontal flip.
    pub(crate) fn map_box(
        &self,
        b: &FrameBox,
        src_size: [u32; 2],
        target_size: [u32; 2],
        resize_mode: ResizeMode,
    ) -> Option<FrameBox> {
        let mut cur = *b;
        let mut surviving_area_ratio = 1.0f32;
        let mut geom_clipped = false;

        if let Some(crop) = self.crop {
            geom_clipped = true;
            if src_size[0] == 0 || src_size[1] == 0 {
                return None;
            }
            let ([_, _, cw, ch], [nx0, ny0, nx1, ny1]) = resolve_crop(crop, src_size);
            cur = clip_and_remap_box(cur, [0.0, 0.0], [nx0, ny0, nx1, ny1], &mut surviving_area_ratio)?;
            cur = cur.map_resize([cw, ch], target_size, resize_mode)?;
        } else {
            cur = cur.map_resize(src_size, target_size, resize_mode)?;
        }

        if let Some((tx, ty)) = self.translate {
            if target_size[0] == 0 || target_size[1] == 0 {
                return None;
            }
            let (dx_px, dy_px) = resolve_translate(tx, ty, target_size);
            if dx_px != 0 || dy_px != 0 {
                geom_clipped = true;
                let shift = [dx_px as f32 / target_size[0] as f32, dy_px as f32 / target_size[1] as f32];
                cur = clip_and_remap_box(cur, shift, [0.0, 0.0, 1.0, 1.0], &mut surviving_area_ratio)?;
            }
        }

        if geom_clipped
            && (cur.w * (target_size[0] as f32) < MIN_BOX_SIDE_PX - 1e-4
                || cur.h * (target_size[1] as f32) < MIN_BOX_SIDE_PX - 1e-4)
        {
            return None;
        }

        Some(if self.flip_lr { cur.flip_horizontal() } else { cur })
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

fn clip_and_remap_box(
    b: FrameBox,
    shift: [f32; 2],
    [nx0, ny0, nx1, ny1]: [f32; 4],
    surviving_area_ratio: &mut f32,
) -> Option<FrameBox> {
    let (span_x, span_y) = (nx1 - nx0, ny1 - ny0);
    if span_x <= 0.0 || span_y <= 0.0 {
        return None;
    }
    let (bx0, bx1) = (b.cx - b.w * 0.5, b.cx + b.w * 0.5);
    let (by0, by1) = (b.cy - b.h * 0.5, b.cy + b.h * 0.5);
    let orig_area = (bx1 - bx0).max(0.0) * (by1 - by0).max(0.0);
    if orig_area <= 0.0 {
        return None;
    }
    let (ix0, ix1) = ((bx0 + shift[0]).clamp(nx0, nx1), (bx1 + shift[0]).clamp(nx0, nx1));
    let (iy0, iy1) = ((by0 + shift[1]).clamp(ny0, ny1), (by1 + shift[1]).clamp(ny0, ny1));
    *surviving_area_ratio *= ((ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0)) / orig_area;
    if *surviving_area_ratio < MIN_CROP_AREA_RATIO - 1e-5 {
        return None;
    }
    FrameBox::from_xyxy(
        b.class_id,
        ((ix0 - nx0) / span_x).clamp(0.0, 1.0),
        ((iy0 - ny0) / span_y).clamp(0.0, 1.0),
        ((ix1 - nx0) / span_x).clamp(0.0, 1.0),
        ((iy1 - ny0) / span_y).clamp(0.0, 1.0),
    )
}

#[inline]
pub(crate) fn apply_hsv_row(row: &mut [u8], t: &HsvTables) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::has_avx2() {
        crate::simd::hsv::hsv_row_inplace(row, t);
        return;
    }
    crate::simd::hsv::hsv_row_inplace_scalar(row, t);
}
