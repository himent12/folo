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
use crate::world::{bail_cfg, bail_fmt, guard_io};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

const ENV_CLASSES: &[(&str, &[&str])] = &[
    ("arena", &["player", "bouncer", "star", "obstacle"]),
    ("breakout", &["paddle", "ball", "brick"]),
    ("drive", &["car", "checkpoint", "hazard"]),
    ("pong", &["paddle", "opponent", "ball"]),
    ("snake", &["head", "apple", "body"]),
    ("shooter", &["player", "enemy", "player_bullet", "enemy_bullet"]),
    ("pacman", &["player", "ghost", "frightened_ghost", "pellet", "power_pellet"]),
    ("fps3d", &["player", "aim", "enemy", "enemy_projectile", "health_pickup", "ammo_pickup"]),
    ("flight3d", &["player", "ring", "pillar", "asteroid", "bolt"]),
    ("racer3d", &["player", "checkpoint", "rival", "boost"]),
];

/// Canonical deterministic ordered semantic entity class list for each of the 10 built-in world environments.
///
/// Returns `None` for unknown environment names.
pub fn env_entity_classes(env_name: &str) -> Option<&'static [&'static str]> {
    ENV_CLASSES.iter().find(|(n, _)| env_name.eq_ignore_ascii_case(n)).map(|(_, c)| *c)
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

    /// Builds a [`FrameBox`] from normalized `[x0, y0, x1, y1]` if width and height are positive.
    #[inline]
    pub(crate) fn from_xyxy(class_id: u32, x0: f32, y0: f32, x1: f32, y1: f32) -> Option<Self> {
        let (w, h) = (x1 - x0, y1 - y0);
        (w > 0.0 && h > 0.0).then_some(FrameBox { class_id, cx: (x0 + x1) * 0.5, cy: (y0 + y1) * 0.5, w, h })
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
            || orig_size.contains(&0)
            || target_size.contains(&0)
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
                let ([ow, oh], [tw, th]) = (orig_size, target_size);
                let scale = (tw as f64 / ow as f64).max(th as f64 / oh as f64);
                let (rw, rh) = (
                    ((ow as f64 * scale).round() as u32).max(tw),
                    ((oh as f64 * scale).round() as u32).max(th),
                );
                let (ox, oy) = (((rw - tw) / 2) as f32, ((rh - th) / 2) as f32);
                let (rwf, rhf, twf, thf) = (rw as f32, rh as f32, tw as f32, th as f32);
                let [nx0, ny0, nx1, ny1] = self.to_bbox().xyxy();
                Self::from_xyxy(
                    self.class_id,
                    ((nx0 * rwf - ox) / twf).clamp(0.0, 1.0),
                    ((ny0 * rhf - oy) / thf).clamp(0.0, 1.0),
                    ((nx1 * rwf - ox) / twf).clamp(0.0, 1.0),
                    ((ny1 * rhf - oy) / thf).clamp(0.0, 1.0),
                )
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
    if resolution.contains(&0) || ![x0, y0, x1, y1].iter().all(|v| v.is_finite()) {
        return None;
    }
    let (wf, hf) = (resolution[0] as f32, resolution[1] as f32);
    let (cx0, cx1, cy0, cy1) = (x0.clamp(0.0, wf), x1.clamp(0.0, wf), y0.clamp(0.0, hf), y1.clamp(0.0, hf));
    if cx1 <= cx0 || cy1 <= cy0 {
        return None;
    }
    FrameBox::from_xyxy(
        class_id,
        (cx0 / wf).clamp(0.0, 1.0),
        (cy0 / hf).clamp(0.0, 1.0),
        (cx1 / wf).clamp(0.0, 1.0),
        (cy1 / hf).clamp(0.0, 1.0),
    )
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
        if !([b.cx, b.cy, b.w, b.h].iter().all(|v| v.is_finite()) && b.w > 0.0 && b.h > 0.0) {
            continue;
        }
        let (x0, x1) = (((b.cx - b.w * 0.5) * wf).clamp(0.0, wf), ((b.cx + b.w * 0.5) * wf).clamp(0.0, wf));
        let (y0, y1) = (((b.cy - b.h * 0.5) * hf).clamp(0.0, hf), ((b.cy + b.h * 0.5) * hf).clamp(0.0, hf));
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let (px0, px1) = (
            ((x0 - feather).floor().max(0.0) as usize).min(width),
            ((x1 + feather).ceil().clamp(0.0, wf) as usize).min(width),
        );
        let (py0, py1) = (
            ((y0 - feather).floor().max(0.0) as usize).min(height),
            ((y1 + feather).ceil().clamp(0.0, hf) as usize).min(height),
        );

        let axis_dist = |p: f32, lo: f32, hi: f32| {
            if p < lo {
                lo - p
            } else if p > hi {
                p - hi
            } else {
                0.0
            }
        };
        for py in py0..py1 {
            let dy = axis_dist(py as f32 + 0.5, y0, y1);
            let dy2 = dy * dy;
            if dy > 0.0 && dy2 >= feather2 {
                continue;
            }
            for (px, slot) in mask[py * width..(py + 1) * width].iter_mut().enumerate().take(px1).skip(px0) {
                if *slot >= 1.0 {
                    continue;
                }
                let dx = axis_dist(px as f32 + 0.5, x0, x1);
                let val = if dx == 0.0 && dy == 0.0 {
                    1.0
                } else if feather > 0.0 && dx * dx + dy2 < feather2 {
                    let t = (1.0 - (dx * dx + dy2).sqrt() * inv_feather).clamp(0.0, 1.0);
                    t * t
                } else {
                    0.0
                };
                *slot = slot.max(val);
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
    /// Builds a validated per-episode slice table aligned 1:1 with `ds`, checking unique episode IDs and frame counts.
    pub(crate) fn align_to_dataset<'a>(
        &'a self,
        ds: &dyn crate::world::dataset::WorldDataset,
        split_ctx: Option<&str>,
    ) -> Result<Vec<&'a [Vec<FrameBox>]>> {
        let split_tag = split_ctx.map_or_else(String::new, |s| format!(" split {s:?}"));
        let for_split = split_ctx.map_or_else(String::new, |s| format!(" for split {s:?}"));
        let mut seen_ids = HashSet::with_capacity(ds.len());
        let mut by_ep = Vec::with_capacity(ds.len());
        for ep in 0..ds.len() {
            let ep_id = ds.episode_id(ep);
            if !seen_ids.insert(ep_id) {
                bail_fmt!("world dataset{split_tag} contains duplicate episode id {ep_id:?}");
            }
            let ep_len = ds.episode_len(ep);
            let frames = self.episodes.get(ep_id).ok_or_else(|| {
                DataError::Format(format!("world box sidecar{for_split} is missing episode {ep_id:?}"))
            })?;
            if frames.len() != ep_len {
                bail_fmt!(
                    "world box sidecar episode {ep_id:?} has {} frames, expected {ep_len}",
                    frames.len()
                );
            }
            by_ep.push(frames.as_slice());
        }
        Ok(by_ep)
    }

    /// Validates class names, class id bounds, and finite normalized coordinates for every box.
    pub fn validate(&self) -> Result<()> {
        let mut seen = HashSet::with_capacity(self.classes.len());
        for (i, c) in self.classes.iter().enumerate() {
            if c.trim().is_empty() {
                bail_fmt!("world box sidecar class {i} has an empty name");
            }
            if !seen.insert(c.as_str()) {
                bail_fmt!("world box sidecar lists duplicate class {c:?}");
            }
        }
        let nc = self.classes.len();
        const SLACK: f32 = 1e-4;
        for (ep_id, frames) in &self.episodes {
            for (fi, boxes) in frames.iter().enumerate() {
                for (bi, b) in boxes.iter().enumerate() {
                    let ctx = |msg: String| {
                        DataError::Format(format!(
                            "world box sidecar episode {ep_id:?} frame {fi} box {bi}: {msg}"
                        ))
                    };
                    if (b.class_id as usize) >= nc {
                        return Err(ctx(format!("class_id {} out of range for {nc} classes", b.class_id)));
                    }
                    if ![b.cx, b.cy, b.w, b.h].iter().all(|v| v.is_finite()) {
                        return Err(ctx("non-finite coordinates".into()));
                    }
                    if b.w <= 0.0 || b.h <= 0.0 || b.w > 1.0 + SLACK || b.h > 1.0 + SLACK {
                        return Err(ctx(format!("invalid box size ({}, {})", b.w, b.h)));
                    }
                    let (x0, x1, y0, y1) =
                        (b.cx - b.w * 0.5, b.cx + b.w * 0.5, b.cy - b.h * 0.5, b.cy + b.h * 0.5);
                    if x0 < -SLACK || y0 < -SLACK || x1 > 1.0 + SLACK || y1 > 1.0 + SLACK {
                        return Err(ctx("normalized coordinates out of [0, 1]".into()));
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
        _ => bail_cfg!("invalid world split {split:?}; expected \"train\", \"val\", or \"test\""),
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
    guard_io(sidecar_path)?;
    match std::fs::symlink_metadata(sidecar_path) {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(DataError::io(sidecar_path, e)),
    }
    let canon_root = std::fs::canonicalize(root).map_err(|e| DataError::io(root, e))?;
    let canon_path = std::fs::canonicalize(sidecar_path).map_err(|e| DataError::io(sidecar_path, e))?;
    if !canon_path.starts_with(&canon_root) || canon_path == canon_root {
        bail_cfg!(
            "refusing to read box sidecar outside dataset root {}: {} resolves outside root",
            crate::paths::shown(root),
            crate::paths::shown(sidecar_path),
        );
    }
    guard_io(&canon_path)?;
    let meta = std::fs::metadata(&canon_path).map_err(|e| DataError::io(&canon_path, e))?;
    Ok(Some((canon_path, meta)))
}

pub(crate) fn load_world_boxes_from_path(path: &Path) -> Result<WorldBoxSidecar> {
    guard_io(path)?;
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
        let map = |class_id, cx, cy, w, h| {
            FrameBox { class_id, cx, cy, w, h }.map_resize([128, 64], [64, 64], ResizeMode::CenterCrop)
        };
        let near = |b: FrameBox, [cx, cy, w, h]: [f32; 4]| {
            (b.cx - cx).abs() < 1e-5
                && (b.cy - cy).abs() < 1e-5
                && (b.w - w).abs() < 1e-5
                && (b.h - h).abs() < 1e-5
        };
        assert!(near(map(0, 0.5, 0.5, 0.25, 0.5).unwrap(), [0.5, 0.5, 0.5, 0.5]));
        let partial = map(1, 0.25, 0.5, 0.2, 0.25).unwrap();
        assert!(partial.class_id == 1 && near(partial, [0.1, 0.5, 0.2, 0.25]));
        assert!(map(2, 0.1, 0.5, 0.15, 0.2).is_none() && map(2, 0.9, 0.5, 0.15, 0.2).is_none());
    }

    #[test]
    fn resolve_contained_sidecar_rejects_paths_outside_root() {
        let root_dir = folo_test_support::TestDir::new("world-boxes-contain-root");
        let outside_dir = folo_test_support::TestDir::new("world-boxes-contain-out");
        let outside_file = outside_dir.path().join("secret_boxes.json");
        let body = r#"{"classes":["a"],"episodes":{}}"#;
        std::fs::write(&outside_file, body).unwrap();
        let rel_escape = root_dir
            .path()
            .join("..")
            .join(outside_dir.path().file_name().unwrap())
            .join("secret_boxes.json");
        for bad in [&outside_file, &rel_escape] {
            assert!(
                resolve_contained_sidecar(root_dir.path(), bad).unwrap_err().to_string().contains("outside")
            );
        }
        assert!(
            resolve_contained_sidecar(root_dir.path(), &root_dir.path().join("train_boxes.json"))
                .unwrap()
                .is_none()
        );
        let inside_file = root_dir.path().join("train_boxes.json");
        std::fs::write(&inside_file, body).unwrap();
        let (canon, meta) = resolve_contained_sidecar(root_dir.path(), &inside_file).unwrap().unwrap();
        assert!(meta.is_file() && canon.starts_with(std::fs::canonicalize(root_dir.path()).unwrap()));
    }
}
