//! Entity bounding-box bridge for FOLO-Omni world datasets: semantic class registries for all 10 built-in
//! synthetic environments, normalized [`FrameBox`] conversion, zero-`libm` spatial object masks for
//! Object-Aware Rectified Flow weighting, additive `<split>_boxes.json` sidecar storage, and a YOLO dataset
//! export bridge for apples-to-apples detector benchmarks.

mod export;

pub use export::export_world_split_to_yolo;

use crate::bbox::BBox;
use crate::convert::{mkdir, write_file_atomic};
use crate::dataset::Split;
use crate::error::{DataError, Result};
use crate::letterbox::{Letterbox, LetterboxOptions};
use crate::world::augment::ResizeMode;
use crate::world::types::EntityState;
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

const ARENA_CLASSES: &[&str] = &["player", "bouncer", "star", "obstacle"];
const BREAKOUT_CLASSES: &[&str] = &["paddle", "ball", "brick"];
const DRIVE_CLASSES: &[&str] = &["car", "checkpoint", "hazard"];
const PONG_CLASSES: &[&str] = &["paddle", "opponent", "ball"];
const SNAKE_CLASSES: &[&str] = &["head", "apple", "body"];
const SHOOTER_CLASSES: &[&str] = &["player", "enemy", "player_bullet", "enemy_bullet"];
const PACMAN_CLASSES: &[&str] = &["player", "ghost", "frightened_ghost", "pellet", "power_pellet"];
const FPS3D_CLASSES: &[&str] =
    &["player", "aim", "enemy", "enemy_projectile", "health_pickup", "ammo_pickup"];
const FLIGHT3D_CLASSES: &[&str] = &["player", "ring", "pillar", "asteroid", "bolt"];
const RACER3D_CLASSES: &[&str] = &["player", "checkpoint", "rival", "boost"];

/// Canonical deterministic ordered semantic entity class list for each of the 10 built-in world environments.
///
/// Returns `None` for unknown environment names.
pub fn env_entity_classes(env_name: &str) -> Option<&'static [&'static str]> {
    if env_name.eq_ignore_ascii_case("arena") {
        Some(ARENA_CLASSES)
    } else if env_name.eq_ignore_ascii_case("breakout") {
        Some(BREAKOUT_CLASSES)
    } else if env_name.eq_ignore_ascii_case("drive") {
        Some(DRIVE_CLASSES)
    } else if env_name.eq_ignore_ascii_case("pong") {
        Some(PONG_CLASSES)
    } else if env_name.eq_ignore_ascii_case("snake") {
        Some(SNAKE_CLASSES)
    } else if env_name.eq_ignore_ascii_case("shooter") {
        Some(SHOOTER_CLASSES)
    } else if env_name.eq_ignore_ascii_case("pacman") {
        Some(PACMAN_CLASSES)
    } else if env_name.eq_ignore_ascii_case("fps3d") {
        Some(FPS3D_CLASSES)
    } else if env_name.eq_ignore_ascii_case("flight3d") {
        Some(FLIGHT3D_CLASSES)
    } else if env_name.eq_ignore_ascii_case("racer3d") {
        Some(RACER3D_CLASSES)
    } else {
        None
    }
}

/// One entity bounding box in normalized `[0, 1]` YOLO centre coordinates `(cx, cy, w, h)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameBox {
    /// Semantic class index (`0..classes.len()`).
    pub class_id: u32,
    /// Normalized box centre x in `[0, 1]`.
    pub cx: f32,
    /// Normalized box centre y in `[0, 1]`.
    pub cy: f32,
    /// Normalized box width in `(0, 1]`.
    pub w: f32,
    /// Normalized box height in `(0, 1]`.
    pub h: f32,
}

impl FrameBox {
    /// Converts this box to `[class_id as f32, cx, cy, w, h]`.
    #[inline]
    pub fn to_array(&self) -> [f32; 5] {
        [self.class_id as f32, self.cx, self.cy, self.w, self.h]
    }

    /// Reconstructs a [`FrameBox`] from `[class_id, cx, cy, w, h]`.
    #[inline]
    pub fn from_array(arr: [f32; 5]) -> Self {
        let class_id =
            if arr[0].is_finite() && arr[0] >= 0.0 { arr[0].round().min(u32::MAX as f32) as u32 } else { 0 };
        FrameBox { class_id, cx: arr[1], cy: arr[2], w: arr[3], h: arr[4] }
    }

    /// Mirrors this box horizontally (`cx -> 1.0 - cx`).
    #[inline]
    pub fn flip_horizontal(&self) -> Self {
        FrameBox {
            class_id: self.class_id,
            cx: (1.0 - self.cx).clamp(0.0, 1.0),
            cy: self.cy,
            w: self.w,
            h: self.h,
        }
    }

    /// Converts this [`FrameBox`] to a [`BBox`].
    #[inline]
    pub fn to_bbox(&self) -> BBox {
        BBox::new(self.class_id, self.cx, self.cy, self.w, self.h)
    }

    /// Converts a [`BBox`] to a [`FrameBox`].
    #[inline]
    pub fn from_bbox(b: BBox) -> Self {
        FrameBox { class_id: b.class, cx: b.cx, cy: b.cy, w: b.w, h: b.h }
    }

    /// Maps normalized coordinates across [`ResizeMode`] when source and target frame dimensions differ.
    pub(crate) fn map_resize(
        &self,
        orig_size: [u32; 2],
        target_size: [u32; 2],
        mode: ResizeMode,
    ) -> Option<Self> {
        if orig_size == target_size
            || mode == ResizeMode::Stretch
            || orig_size[0] == 0
            || orig_size[1] == 0
            || target_size[0] == 0
            || target_size[1] == 0
        {
            return Some(*self);
        }
        match mode {
            ResizeMode::Stretch => Some(*self),
            ResizeMode::Letterbox => {
                let lb = Letterbox::compute(
                    orig_size[0],
                    orig_size[1],
                    target_size[0],
                    target_size[1],
                    &LetterboxOptions::default(),
                );
                let mapped = lb.map_box(&self.to_bbox()).clipped();
                (mapped.w > 0.0 && mapped.h > 0.0).then_some(FrameBox::from_bbox(mapped))
            }
            ResizeMode::CenterCrop => {
                let [ow, oh] = orig_size;
                let [tw, th] = target_size;
                let scale = (tw as f64 / ow as f64).max(th as f64 / oh as f64);
                let rw = ((ow as f64 * scale).round() as u32).max(tw);
                let rh = ((oh as f64 * scale).round() as u32).max(th);
                let ox = ((rw - tw) / 2) as f32;
                let oy = ((rh - th) / 2) as f32;
                let (rwf, rhf, twf, thf) = (rw as f32, rh as f32, tw as f32, th as f32);
                let [nx0, ny0, nx1, ny1] = self.to_bbox().xyxy();
                let x0 = ((nx0 * rwf - ox) / twf).clamp(0.0, 1.0);
                let x1 = ((nx1 * rwf - ox) / twf).clamp(0.0, 1.0);
                let y0 = ((ny0 * rhf - oy) / thf).clamp(0.0, 1.0);
                let y1 = ((ny1 * rhf - oy) / thf).clamp(0.0, 1.0);
                let w = x1 - x0;
                let h = y1 - y0;
                (w > 0.0 && h > 0.0).then_some(FrameBox {
                    class_id: self.class_id,
                    cx: (x0 + x1) * 0.5,
                    cy: (y0 + y1) * 0.5,
                    w,
                    h,
                })
            }
        }
    }
}

/// Converts an axis-aligned pixel rectangle `[x0, y0, x1, y1]` into a clamped normalized [`FrameBox`].
///
/// Returns `None` if `resolution` has a zero dimension, any coordinate is non-finite, or the clamped box has
/// zero area. Deterministic and zero-`libm`.
pub(crate) fn rect_to_frame_box(
    class_id: u32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    resolution: [u32; 2],
) -> Option<FrameBox> {
    if resolution[0] == 0
        || resolution[1] == 0
        || !x0.is_finite()
        || !y0.is_finite()
        || !x1.is_finite()
        || !y1.is_finite()
    {
        return None;
    }
    let (wf, hf) = (resolution[0] as f32, resolution[1] as f32);
    let cx0 = x0.clamp(0.0, wf);
    let cx1 = x1.clamp(0.0, wf);
    let cy0 = y0.clamp(0.0, hf);
    let cy1 = y1.clamp(0.0, hf);
    if cx1 <= cx0 || cy1 <= cy0 {
        return None;
    }
    let nx0 = (cx0 / wf).clamp(0.0, 1.0);
    let nx1 = (cx1 / wf).clamp(0.0, 1.0);
    let ny0 = (cy0 / hf).clamp(0.0, 1.0);
    let ny1 = (cy1 / hf).clamp(0.0, 1.0);
    let w = nx1 - nx0;
    let h = ny1 - ny0;
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    Some(FrameBox { class_id, cx: (nx0 + nx1) * 0.5, cy: (ny0 + ny1) * 0.5, w, h })
}

/// Converts active visible [`EntityState`]s into exact clamped normalized [`FrameBox`]es.
///
/// Uses `[x - radius, x + radius]` × `[y - radius, y + radius]` clamped to `[0, width]` × `[0, height]`,
/// skipping inactive, non-finite, zero-area, out-of-frame, or unrecognized entity kinds. Deterministic and
/// zero-`libm`.
pub fn entities_to_frame_boxes(
    entities: &[EntityState],
    resolution: [u32; 2],
    classes: &[&str],
) -> Vec<FrameBox> {
    if resolution[0] == 0 || resolution[1] == 0 || classes.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(entities.len());
    for e in entities {
        if !e.active || !e.x.is_finite() || !e.y.is_finite() || !e.radius.is_finite() || e.radius <= 0.0 {
            continue;
        }
        let Some(class_idx) = classes.iter().position(|&c| c == e.kind.as_str()) else {
            continue;
        };
        if let Some(fb) = rect_to_frame_box(
            class_idx as u32,
            e.x - e.radius,
            e.y - e.radius,
            e.x + e.radius,
            e.y + e.radius,
            resolution,
        ) {
            out.push(fb);
        }
    }
    out
}

/// Renders a deterministic, zero-`libm` spatial importance mask of length `width * height` with values in
/// `[0.0, 1.0]`.
///
/// Pixels whose centre `(x + 0.5, y + 0.5)` lies inside any box get `1.0`; pixels outside decay smoothly to
/// `0.0` with a quadratic cosine-free falloff `(1.0 - dist / feather_px)^2` over `feather_px` pixels from the
/// box boundary. Overlapping boxes combine via elementwise maximum. Used for Object-Aware Rectified Flow loss
/// weighting.
pub fn render_object_mask(boxes: &[FrameBox], width: usize, height: usize, feather_px: f32) -> Vec<f32> {
    let len = width.checked_mul(height).expect("render_object_mask dimensions overflow");
    let mut mask = vec![0.0f32; len];
    if len == 0 || boxes.is_empty() {
        return mask;
    }
    let feather = if feather_px.is_finite() && feather_px > 0.0 { feather_px } else { 0.0 };
    let feather2 = feather * feather;
    let inv_feather = if feather > 0.0 { 1.0 / feather } else { 0.0 };
    let (wf, hf) = (width as f32, height as f32);

    for b in boxes {
        if !b.cx.is_finite()
            || !b.cy.is_finite()
            || !b.w.is_finite()
            || !b.h.is_finite()
            || b.w <= 0.0
            || b.h <= 0.0
        {
            continue;
        }
        let x0 = ((b.cx - b.w * 0.5) * wf).clamp(0.0, wf);
        let x1 = ((b.cx + b.w * 0.5) * wf).clamp(0.0, wf);
        let y0 = ((b.cy - b.h * 0.5) * hf).clamp(0.0, hf);
        let y1 = ((b.cy + b.h * 0.5) * hf).clamp(0.0, hf);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let px0 = ((x0 - feather).floor().max(0.0) as usize).min(width);
        let px1 = ((x1 + feather).ceil().clamp(0.0, wf) as usize).min(width);
        let py0 = ((y0 - feather).floor().max(0.0) as usize).min(height);
        let py1 = ((y1 + feather).ceil().clamp(0.0, hf) as usize).min(height);

        for py in py0..py1 {
            let cy_px = py as f32 + 0.5;
            let dy = if cy_px < y0 {
                y0 - cy_px
            } else if cy_px > y1 {
                cy_px - y1
            } else {
                0.0
            };
            let dy2 = dy * dy;
            if dy > 0.0 && dy2 >= feather2 {
                continue;
            }
            let row = &mut mask[py * width..py * width + width];
            for (px, slot) in row.iter_mut().enumerate().take(px1).skip(px0) {
                if *slot >= 1.0 {
                    continue;
                }
                let cx_px = px as f32 + 0.5;
                let dx = if cx_px < x0 {
                    x0 - cx_px
                } else if cx_px > x1 {
                    cx_px - x1
                } else {
                    0.0
                };
                let val = if dx == 0.0 && dy == 0.0 {
                    1.0
                } else if feather > 0.0 {
                    let d2 = dx * dx + dy2;
                    if d2 < feather2 {
                        let t = (1.0 - d2.sqrt() * inv_feather).clamp(0.0, 1.0);
                        t * t
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                if val > *slot {
                    *slot = val;
                }
            }
        }
    }
    mask
}

fn deserialize_unique_episodes<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, Vec<Vec<FrameBox>>>, D::Error>
where
    D: Deserializer<'de>,
{
    struct UniqueEpisodesVisitor;

    impl<'de> serde::de::Visitor<'de> for UniqueEpisodesVisitor {
        type Value = BTreeMap<String, Vec<Vec<FrameBox>>>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a map of unique episode IDs to per-frame box lists")
        }

        fn visit_map<M>(self, mut access: M) -> std::result::Result<Self::Value, M::Error>
        where
            M: serde::de::MapAccess<'de>,
        {
            let mut map = BTreeMap::new();
            while let Some((k, v)) = access.next_entry::<String, Vec<Vec<FrameBox>>>()? {
                if map.contains_key(&k) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate episode key {k:?} in world box sidecar"
                    )));
                }
                map.insert(k, v);
            }
            Ok(map)
        }
    }

    deserializer.deserialize_map(UniqueEpisodesVisitor)
}

/// Additive per-frame entity bounding-box sidecar for one split of a world dataset (`<split>_boxes.json`).
///
/// Stored alongside existing `.fep` v1 shards without modifying any `.fep` bytes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorldBoxSidecar {
    /// Ordered semantic class names (`FrameBox::class_id` indexes into this vector).
    pub classes: Vec<String>,
    /// Deterministic mapping from `episode_id` to per-frame box lists (`episodes[id].len() == num_frames`).
    #[serde(deserialize_with = "deserialize_unique_episodes")]
    pub episodes: BTreeMap<String, Vec<Vec<FrameBox>>>,
}

impl WorldBoxSidecar {
    /// Validates class names, class id bounds, and finite normalized coordinates for every box.
    pub fn validate(&self) -> Result<()> {
        let mut seen = HashSet::with_capacity(self.classes.len());
        for (i, c) in self.classes.iter().enumerate() {
            if c.trim().is_empty() {
                return Err(DataError::Format(format!("world box sidecar class {i} has an empty name")));
            }
            if !seen.insert(c.as_str()) {
                return Err(DataError::Format(format!("world box sidecar lists duplicate class {c:?}")));
            }
        }
        let nc = self.classes.len();
        const SLACK: f32 = 1e-4;
        for (ep_id, frames) in &self.episodes {
            for (fi, boxes) in frames.iter().enumerate() {
                for (bi, b) in boxes.iter().enumerate() {
                    if (b.class_id as usize) >= nc {
                        return Err(DataError::Format(format!(
                            "world box sidecar episode {ep_id:?} frame {fi} box {bi}: class_id {} out of range for {nc} classes",
                            b.class_id
                        )));
                    }
                    if !(b.cx.is_finite() && b.cy.is_finite() && b.w.is_finite() && b.h.is_finite()) {
                        return Err(DataError::Format(format!(
                            "world box sidecar episode {ep_id:?} frame {fi} box {bi}: non-finite coordinates"
                        )));
                    }
                    if b.w <= 0.0 || b.h <= 0.0 || b.w > 1.0 + SLACK || b.h > 1.0 + SLACK {
                        return Err(DataError::Format(format!(
                            "world box sidecar episode {ep_id:?} frame {fi} box {bi}: invalid box size ({}, {})",
                            b.w, b.h
                        )));
                    }
                    let x0 = b.cx - b.w * 0.5;
                    let x1 = b.cx + b.w * 0.5;
                    let y0 = b.cy - b.h * 0.5;
                    let y1 = b.cy + b.h * 0.5;
                    if x0 < -SLACK || y0 < -SLACK || x1 > 1.0 + SLACK || y1 > 1.0 + SLACK {
                        return Err(DataError::Format(format!(
                            "world box sidecar episode {ep_id:?} frame {fi} box {bi}: normalized coordinates out of [0, 1]"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn parse_split_name(split: &str) -> Result<Split> {
    match split {
        "train" => Ok(Split::Train),
        "val" => Ok(Split::Val),
        "test" => Ok(Split::Test),
        _ => Err(DataError::Config(format!(
            "invalid world split {split:?}; expected \"train\", \"val\", or \"test\""
        ))),
    }
}

/// Canonical path of the additive box sidecar file (`<root>/<split>_boxes.json`).
pub fn world_boxes_path(root: &Path, split: &str) -> Result<PathBuf> {
    let split = parse_split_name(split)?;
    Ok(root.join(format!("{}_boxes.json", split.as_str())))
}

/// Atomically saves a validated [`WorldBoxSidecar`] as compact deterministic JSON at `<root>/<split>_boxes.json`.
pub fn save_world_boxes(root: &Path, split: &str, sidecar: &WorldBoxSidecar) -> Result<()> {
    let path = world_boxes_path(root, split)?;
    sidecar.validate()?;
    mkdir(root)?;
    write_file_atomic(&path, |w| {
        serde_json::to_writer(w, sidecar).map_err(|e| {
            DataError::Format(format!("failed to serialize {}: {e}", crate::paths::shown(&path)))
        })
    })
}

/// Verifies `sidecar_path` passes [`crate::guard::check`] and resolves strictly inside `root`
/// (refusing symlinks or junctions escaping `root`, as well as dangling links).
///
/// Returns `Ok(None)` when `sidecar_path` does not exist.
pub(crate) fn resolve_contained_sidecar(
    root: &Path,
    sidecar_path: &Path,
) -> Result<Option<(PathBuf, std::fs::Metadata)>> {
    crate::guard::check(sidecar_path).map_err(|e| DataError::io(sidecar_path, e))?;
    match std::fs::symlink_metadata(sidecar_path) {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(DataError::io(sidecar_path, e)),
    }
    let canon_root = std::fs::canonicalize(root).map_err(|e| DataError::io(root, e))?;
    let canon_path = std::fs::canonicalize(sidecar_path).map_err(|e| DataError::io(sidecar_path, e))?;
    if !canon_path.starts_with(&canon_root) || canon_path == canon_root {
        return Err(DataError::Config(format!(
            "refusing to read box sidecar outside dataset root {}: {} resolves outside root",
            crate::paths::shown(root),
            crate::paths::shown(sidecar_path),
        )));
    }
    crate::guard::check(&canon_path).map_err(|e| DataError::io(&canon_path, e))?;
    let meta = std::fs::metadata(&canon_path).map_err(|e| DataError::io(&canon_path, e))?;
    Ok(Some((canon_path, meta)))
}

pub(crate) fn load_world_boxes_from_path(path: &Path) -> Result<WorldBoxSidecar> {
    crate::guard::check(path).map_err(|e| DataError::io(path, e))?;
    let bytes = std::fs::read(path).map_err(|e| DataError::io(path, e))?;
    let sidecar: WorldBoxSidecar = serde_json::from_slice(&bytes).map_err(|e| {
        DataError::Format(format!("{}: invalid world box sidecar JSON: {e}", crate::paths::shown(path)))
    })?;
    sidecar.validate()?;
    Ok(sidecar)
}

/// Loads and validates `<root>/<split>_boxes.json`, returning `Ok(None)` when no sidecar file is present.
pub fn load_world_boxes(root: &Path, split: &str) -> Result<Option<WorldBoxSidecar>> {
    let path = world_boxes_path(root, split)?;
    let Some((canon_path, _)) = resolve_contained_sidecar(root, &path)? else {
        return Ok(None);
    };
    load_world_boxes_from_path(&canon_path).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_resize_center_crop_clips_and_drops_outside_boxes() {
        // 128x64 -> 64x64 CenterCrop keeps central x in [32..96] -> normalized x in [0.25..0.75].
        let centered = FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.5 };
        let mapped_c = centered.map_resize([128, 64], [64, 64], ResizeMode::CenterCrop).unwrap();
        assert!((mapped_c.cx - 0.5).abs() < 1e-5);
        assert!((mapped_c.cy - 0.5).abs() < 1e-5);
        assert!((mapped_c.w - 0.5).abs() < 1e-5);
        assert!((mapped_c.h - 0.5).abs() < 1e-5);

        // Box spanning x in [0.15..0.35] is partially clipped to [0.25..0.35] -> [0.0..0.2] in 64x64.
        let partial = FrameBox { class_id: 1, cx: 0.25, cy: 0.5, w: 0.2, h: 0.25 };
        let mapped_p = partial.map_resize([128, 64], [64, 64], ResizeMode::CenterCrop).unwrap();
        assert_eq!(mapped_p.class_id, 1);
        assert!((mapped_p.cx - 0.1).abs() < 1e-5, "got {mapped_p:?}");
        assert!((mapped_p.w - 0.2).abs() < 1e-5, "got {mapped_p:?}");
        assert!((mapped_p.cy - 0.5).abs() < 1e-5);
        assert!((mapped_p.h - 0.25).abs() < 1e-5);

        // Box completely inside cropped-out left strip [0.0..0.2] -> None.
        let cropped_out_left = FrameBox { class_id: 2, cx: 0.1, cy: 0.5, w: 0.15, h: 0.2 };
        assert!(cropped_out_left.map_resize([128, 64], [64, 64], ResizeMode::CenterCrop).is_none());

        // Box completely inside cropped-out right strip [0.8..1.0] -> None.
        let cropped_out_right = FrameBox { class_id: 2, cx: 0.9, cy: 0.5, w: 0.15, h: 0.2 };
        assert!(cropped_out_right.map_resize([128, 64], [64, 64], ResizeMode::CenterCrop).is_none());
    }

    #[test]
    fn resolve_contained_sidecar_rejects_paths_outside_root() {
        let root_dir = folo_test_support::TestDir::new("world-boxes-contain-root");
        let outside_dir = folo_test_support::TestDir::new("world-boxes-contain-out");
        let outside_file = outside_dir.path().join("secret_boxes.json");
        std::fs::write(&outside_file, r#"{"classes":["a"],"episodes":{}}"#).unwrap();

        // Direct outside path and parent-traversal path must both be rejected cleanly.
        let err_abs = resolve_contained_sidecar(root_dir.path(), &outside_file).unwrap_err().to_string();
        assert!(err_abs.contains("outside"), "unexpected error: {err_abs}");

        let rel_escape = root_dir
            .path()
            .join("..")
            .join(outside_dir.path().file_name().unwrap())
            .join("secret_boxes.json");
        let err_rel = resolve_contained_sidecar(root_dir.path(), &rel_escape).unwrap_err().to_string();
        assert!(err_rel.contains("outside"), "unexpected error: {err_rel}");

        // Nonexistent sidecar inside root returns Ok(None).
        assert!(
            resolve_contained_sidecar(root_dir.path(), &root_dir.path().join("train_boxes.json"))
                .unwrap()
                .is_none()
        );

        // Real regular sidecar strictly inside root succeeds.
        let inside_file = root_dir.path().join("train_boxes.json");
        std::fs::write(&inside_file, r#"{"classes":["a"],"episodes":{}}"#).unwrap();
        let (canon, meta) =
            resolve_contained_sidecar(root_dir.path(), &inside_file).unwrap().expect("contained file");
        assert!(meta.is_file());
        assert!(canon.starts_with(std::fs::canonicalize(root_dir.path()).unwrap()));
    }
}
