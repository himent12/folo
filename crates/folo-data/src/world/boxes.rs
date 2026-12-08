//! Entity bounding-box bridge for FOLO-Omni world datasets: semantic class registries for all 10 built-in
//! synthetic environments, normalized [`FrameBox`] conversion, zero-`libm` spatial object masks for
//! Object-Aware Rectified Flow weighting, additive `<split>_boxes.json` sidecar storage, and a YOLO dataset
//! export bridge for apples-to-apples detector benchmarks.

use crate::bbox::BBox;
use crate::convert::{format_yolo_labels, format_yolo_yaml, mkdir, write_file_atomic, write_text_atomic};
use crate::dataset::Split;
use crate::dataset::labels::BoxDedup;
use crate::error::{DataError, Result};
use crate::image::{ImageFormat, write_image};
use crate::letterbox::{Letterbox, LetterboxOptions};
use crate::world::augment::ResizeMode;
use crate::world::dataset::{WorldDataset, open_world};
use crate::world::types::EntityState;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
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
    let (wf, hf) = (resolution[0] as f32, resolution[1] as f32);
    let mut out = Vec::with_capacity(entities.len());
    for e in entities {
        if !e.active || !e.x.is_finite() || !e.y.is_finite() || !e.radius.is_finite() || e.radius <= 0.0 {
            continue;
        }
        let Some(class_idx) = classes.iter().position(|&c| c == e.kind.as_str()) else {
            continue;
        };
        let x0 = (e.x - e.radius).clamp(0.0, wf);
        let x1 = (e.x + e.radius).clamp(0.0, wf);
        let y0 = (e.y - e.radius).clamp(0.0, hf);
        let y1 = (e.y + e.radius).clamp(0.0, hf);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let nx0 = (x0 / wf).clamp(0.0, 1.0);
        let nx1 = (x1 / wf).clamp(0.0, 1.0);
        let ny0 = (y0 / hf).clamp(0.0, 1.0);
        let ny1 = (y1 / hf).clamp(0.0, 1.0);
        let w = nx1 - nx0;
        let h = ny1 - ny0;
        if w <= 0.0 || h <= 0.0 {
            continue;
        }
        out.push(FrameBox { class_id: class_idx as u32, cx: (nx0 + nx1) * 0.5, cy: (ny0 + ny1) * 0.5, w, h });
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

/// Additive per-frame entity bounding-box sidecar for one split of a world dataset (`<split>_boxes.json`).
///
/// Stored alongside existing `.fep` v1 shards without modifying any `.fep` bytes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WorldBoxSidecar {
    /// Ordered semantic class names (`FrameBox::class_id` indexes into this vector).
    pub classes: Vec<String>,
    /// Deterministic mapping from `episode_id` to per-frame box lists (`episodes[id].len() == num_frames`).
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

fn parse_split_name(split: &str) -> Result<Split> {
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

/// Loads and validates `<root>/<split>_boxes.json`, returning `Ok(None)` when no sidecar file is present.
pub fn load_world_boxes(root: &Path, split: &str) -> Result<Option<WorldBoxSidecar>> {
    let path = world_boxes_path(root, split)?;
    crate::guard::check(&path).map_err(|e| DataError::io(&path, e))?;
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(DataError::io(&path, e)),
    };
    let sidecar: WorldBoxSidecar = serde_json::from_slice(&bytes).map_err(|e| {
        DataError::Format(format!("{}: invalid world box sidecar JSON: {e}", crate::paths::shown(&path)))
    })?;
    sidecar.validate()?;
    Ok(Some(sidecar))
}

fn sanitize_filename_component(s: &str) -> String {
    let out: String =
        s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    if out.is_empty() { "ep".into() } else { out }
}

fn parse_yaml_class_names(yaml_path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(yaml_path).map_err(|e| DataError::io(yaml_path, e))?;
    let v: serde_yaml::Value = serde_yaml::from_str(text.strip_prefix('\u{feff}').unwrap_or(&text))
        .map_err(|e| DataError::Format(format!("{}: invalid YAML: {e}", crate::paths::shown(yaml_path))))?;
    let Some(names) = v.get("names") else {
        return Err(DataError::Format(format!(
            "{}: existing data.yaml is missing `names`",
            crate::paths::shown(yaml_path)
        )));
    };
    match names {
        serde_yaml::Value::Sequence(seq) => seq
            .iter()
            .map(|item| {
                item.as_str().map(str::to_string).ok_or_else(|| {
                    DataError::Format(format!(
                        "{}: non-string entry in `names`",
                        crate::paths::shown(yaml_path)
                    ))
                })
            })
            .collect(),
        serde_yaml::Value::Mapping(map) => {
            let mut indexed = Vec::with_capacity(map.len());
            for (k, val) in map {
                let idx = k.as_u64().ok_or_else(|| {
                    DataError::Format(format!(
                        "{}: non-integer key in `names`",
                        crate::paths::shown(yaml_path)
                    ))
                })? as usize;
                let name = val.as_str().ok_or_else(|| {
                    DataError::Format(format!(
                        "{}: non-string value in `names`",
                        crate::paths::shown(yaml_path)
                    ))
                })?;
                indexed.push((idx, name.to_string()));
            }
            indexed.sort_by_key(|(idx, _)| *idx);
            for (expected, (idx, _)) in indexed.iter().enumerate() {
                if *idx != expected {
                    return Err(DataError::Format(format!(
                        "{}: non-contiguous `names` index {idx} (expected {expected})",
                        crate::paths::shown(yaml_path)
                    )));
                }
            }
            Ok(indexed.into_iter().map(|(_, n)| n).collect())
        }
        _ => Err(DataError::Format(format!(
            "{}: `names` must be a sequence or integer-keyed mapping",
            crate::paths::shown(yaml_path)
        ))),
    }
}

fn dir_is_empty_or_missing(dir: &Path) -> Result<bool> {
    match std::fs::read_dir(dir) {
        Ok(mut rd) => Ok(rd.next().is_none()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(true),
        Err(e) => Err(DataError::io(dir, e)),
    }
}

fn dedup_frame_boxes_as_bboxes(boxes: &[FrameBox]) -> Vec<BBox> {
    let mut out = Vec::with_capacity(boxes.len());
    let mut dedup = BoxDedup::new(boxes.len());
    for fb in boxes {
        let b = fb.to_bbox().clipped();
        if b.w <= 0.0 || b.h <= 0.0 {
            continue;
        }
        if !dedup.is_dup(&out, &b) {
            out.push(b);
        }
    }
    out
}

/// Exports a box-annotated world dataset split into a standard FOLO/YOLO detection dataset directory
/// (`data.yaml`, `images/<split>/`, `labels/<split>/`) and returns the number of exported frames.
///
/// May be called once for a fresh directory (e.g. `"train"`) or repeatedly into the same `out_dir` across
/// distinct splits (`"train"`, `"val"`, `"test"`) sharing identical classes to build a complete multi-split
/// YOLO dataset for apples-to-apples detector benchmarks.
pub fn export_world_split_to_yolo(
    world_root: &Path,
    split: &str,
    out_dir: &Path,
    frame_stride: usize,
) -> Result<usize> {
    if frame_stride == 0 {
        return Err(DataError::Config("frame_stride must be at least 1".into()));
    }
    let split_enum = parse_split_name(split)?;
    let loaded = open_world(world_root)?;
    let ds = loaded.split(split_enum);
    if ds.is_empty() {
        return Err(DataError::Config(format!(
            "world dataset at {} has zero episodes in split {split:?}",
            crate::paths::shown(&loaded.root)
        )));
    }
    let sidecar = load_world_boxes(&loaded.root, split)?.ok_or_else(|| {
        DataError::Format(format!(
            "world dataset at {} is missing {split}_boxes.json sidecar",
            crate::paths::shown(&loaded.root)
        ))
    })?;
    if sidecar.classes.is_empty() {
        return Err(DataError::Format(format!(
            "world box sidecar for split {split:?} declares zero classes"
        )));
    }

    // Validate episode alignment upfront before creating any output files.
    let mut jobs: Vec<(usize, usize, String, Vec<BBox>)> = Vec::new();
    for ep in 0..ds.len() {
        let ep_id = ds.episode_id(ep);
        let n_frames = ds.episode_len(ep);
        let ep_boxes = sidecar.episodes.get(ep_id).ok_or_else(|| {
            DataError::Format(format!("world box sidecar for split {split:?} is missing episode {ep_id:?}"))
        })?;
        if ep_boxes.len() != n_frames {
            return Err(DataError::Format(format!(
                "world box sidecar episode {ep_id:?} has {} frames, expected {n_frames}",
                ep_boxes.len()
            )));
        }
        let safe_id = sanitize_filename_component(ep_id);
        for frame_idx in (0..n_frames).step_by(frame_stride) {
            let stem = format!("ep{ep:06}_{safe_id}_f{frame_idx:06}");
            let boxes = dedup_frame_boxes_as_bboxes(&ep_boxes[frame_idx]);
            jobs.push((ep, frame_idx, stem, boxes));
        }
    }

    let split_str = split_enum.as_str();
    let img_dir = out_dir.join("images").join(split_str);
    let lbl_dir = out_dir.join("labels").join(split_str);

    crate::unfinished::check(out_dir)?;
    let yaml_path = out_dir.join("data.yaml");
    let claim = if dir_is_empty_or_missing(out_dir)? {
        Some(crate::unfinished::claim(out_dir)?)
    } else {
        if !yaml_path.is_file() {
            return Err(DataError::Config(format!(
                "output directory {} is non-empty and has no data.yaml",
                crate::paths::shown(out_dir)
            )));
        }
        let existing_classes = parse_yaml_class_names(&yaml_path)?;
        if existing_classes != sidecar.classes {
            return Err(DataError::Config(format!(
                "existing data.yaml classes {:?} do not match world box classes {:?}",
                existing_classes, sidecar.classes
            )));
        }
        if !dir_is_empty_or_missing(&img_dir)? || !dir_is_empty_or_missing(&lbl_dir)? {
            return Err(DataError::Config(format!(
                "YOLO split {split_str:?} already exists in {}",
                crate::paths::shown(out_dir)
            )));
        }
        None
    };

    mkdir(&img_dir)?;
    mkdir(&lbl_dir)?;

    jobs.par_iter().try_for_each(|(ep, frame_idx, stem, boxes)| -> Result<()> {
        let img = ds.get_frame(*ep, *frame_idx)?;
        let img_path = img_dir.join(format!("{stem}.png"));
        let lbl_path = lbl_dir.join(format!("{stem}.txt"));
        write_image(&img, &img_path, ImageFormat::Png)?;
        let text = format_yolo_labels(boxes);
        std::fs::write(&lbl_path, text).map_err(|e| DataError::io(&lbl_path, e))
    })?;

    // Enumerate every exported split directory in canonical [train, val, test] order so data.yaml stays complete.
    let mut splits_yaml = String::new();
    for s in Split::ALL {
        let s_name = s.as_str();
        if s == split_enum || out_dir.join("images").join(s_name).is_dir() {
            let _ = writeln!(splits_yaml, "{s_name}: images/{s_name}");
        }
    }
    let header = format!("# exported by FOLO world box bridge from {}", loaded.root.display());
    let yaml = format_yolo_yaml(&header, &splits_yaml, &sidecar.classes);
    write_text_atomic(&yaml_path, &yaml)?;

    if let Some(c) = claim {
        c.finish()?;
    }
    Ok(jobs.len())
}
