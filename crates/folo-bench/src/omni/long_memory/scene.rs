//! Deterministic anti-shortcut fixed-occluder scenario generator and pure-pixel perception helpers
//! for `folo-bench::omni::long_memory`.

use folo_core::rng::Rng;
use folo_data::{Image, mix_seed};
use folo_vision::{Detection, Xyxy};

use super::{LongMemoryConfig, LongMemoryOccluder, LongMemoryRegime, OmniBenchError, Result};
use crate::pixels::fill_rect_rgb;

/// Maximum number of tracked same-class objects supported per long-memory episode.
pub const MAX_LONG_MEMORY_OBJECTS: usize = 8;

/// Uniform dark slate background color for rendered synthetic long-memory scenes.
const BG_COLOR: [u8; 3] = [18, 22, 30];

/// Subtle 1px arena boundary rail color marking the fixed curtain horizontal zone `[cx0, cx1)` on
/// visible frames of [`LongMemoryRegime::MovingBehindOccluder`] + [`LongMemoryOccluder::FixedCurtain`].
const RAIL_COLOR: [u8; 3] = [42, 48, 60];

/// Uniform solid color for the static target-independent middle-50% occluder curtain.
const CURTAIN_COLOR: [u8; 3] = [64, 70, 84];

/// Uniform solid color for full-frame camera blackout occlusion.
const BLACKOUT_COLOR: [u8; 3] = [0, 0, 0];

/// Shared RGB color for every same-class (`class_id = 0`) sprite instance so single-frame appearance
/// and class labels cannot shortcut cross-occlusion identity re-identification.
const SPRITE_COLOR: [u8; 3] = [235, 64, 52];

/// Ground-truth target state for one object on one frame of a [`LongMemoryEpisode`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LongMemoryTarget {
    /// Stable ground-truth object index within the episode (`0..num_objects` for persistent tracked
    /// targets; `>= num_objects` for newly-appearing post-occlusion distractors).
    pub object_id: u32,
    /// Object class index (`0` for all shared-class instances).
    pub class_id: u32,
    /// Ground-truth bounding box in pixel coordinates.
    pub bbox: Xyxy,
    /// `true` iff this target's bounding box is 100% covered by the static occluder.
    pub fully_occluded: bool,
}

/// Rendered frame paired with its ground-truth targets.
#[derive(Clone, Debug, PartialEq)]
pub struct LongMemoryFrame {
    /// Rendered RGB24 frame.
    pub image: Image,
    /// Ground-truth target states on this frame.
    pub targets: Vec<LongMemoryTarget>,
}

/// Complete deterministic long-horizon occlusion episode for one duration `D`.
///
/// All `D` fully-occluded frames share a single pre-rendered [`Self::occluded_frame`] so evaluation
/// stays fast and memory-light even at `D = 900` frames (30 seconds at 30 FPS) while guaranteeing
/// zero pixel leakage from hidden target positions.
#[derive(Clone, Debug, PartialEq)]
pub struct LongMemoryEpisode {
    /// Visible warmup frames (`len() == cfg.warmup_frames`).
    pub warmup: Vec<LongMemoryFrame>,
    /// Single static, target-independent occluded RGB24 image replayed for all `D` occlusion frames.
    pub occluded_frame: Image,
    /// Per-frame ground-truth targets during the `D`-frame occlusion window (`len() == duration_frames`).
    pub occluded_targets: Vec<Vec<LongMemoryTarget>>,
    /// Visible post-occlusion reappearance frames (`len() == cfg.reappear_frames`).
    pub reappear: Vec<LongMemoryFrame>,
    /// Static target-independent occluder rectangle active during the occlusion window.
    pub occluder_rect: Xyxy,
}

/// Generates one deterministic, anti-shortcut [`LongMemoryEpisode`] for `(duration_frames, episode_idx)`.
///
/// Note: initial object layouts are paired across `duration_frames` (seeded by `(cfg.seed, regime,
/// occluder, episode_idx)` without `duration_frames`) so retention curves isolate occlusion length
/// cleanly. For held-out evaluation against external contestants, use an evaluator-owned `cfg.seed`.
pub fn generate_long_memory_episode(
    cfg: &LongMemoryConfig,
    duration_frames: u32,
    episode_idx: usize,
) -> Result<LongMemoryEpisode> {
    cfg.validate()?;
    if duration_frames == 0 {
        return Err(OmniBenchError::Config("duration_frames must be >= 1".into()));
    }
    super::validate_duration_budget(cfg, duration_frames)?;
    Ok(build_episode(cfg, duration_frames, episode_idx))
}

/// Computes the deterministic sprite side length for a given frame resolution.
#[inline]
pub(super) fn sprite_side(resolution: [u32; 2]) -> usize {
    ((resolution[0].min(resolution[1]) as usize) / 10).clamp(4, 10)
}

/// Returns the static middle-50% vertical curtain `[x0, x1)` for a frame width `w`.
#[inline]
pub(super) fn curtain_x_bounds(w: usize) -> (usize, usize) {
    let x0 = w / 4;
    let x1 = w - x0;
    (x0, x1)
}

/// Elastic 1-D bounce step inside `[x_min, x_max]` (pure IEEE 754 arithmetic, zero `libm`).
#[inline]
pub(super) fn step_reflect_1d(mut x: f32, mut vx: f32, x_min: f32, x_max: f32) -> (f32, f32) {
    if x_max <= x_min {
        return (x_min, 0.0);
    }
    x += vx;
    for _ in 0..4 {
        if x > x_max {
            x = x_max - (x - x_max);
            vx = -vx;
        } else if x < x_min {
            x = x_min + (x_min - x);
            vx = -vx;
        } else {
            break;
        }
    }
    (x.clamp(x_min, x_max), vx)
}

fn boxes_disjoint_with_margin(a: &Xyxy, b: &Xyxy, margin: f32) -> bool {
    a.x2 + margin <= b.x1 || b.x2 + margin <= a.x1 || a.y2 + margin <= b.y1 || b.y2 + margin <= a.y1
}

/// Chooses a deterministic non-overlapping top-left-biased distractor position for reappearance frames
/// so stateless rank-by-y / rank-by-x ID assigners shift every target's rank and cannot cheat re-ID.
fn pick_reappearance_distractor(
    w: usize,
    h: usize,
    s: usize,
    reappear_target_sets: &[Vec<LongMemoryTarget>],
    distractor_object_id: u32,
) -> Option<LongMemoryTarget> {
    let sf = s as f32;
    let max_x = w.saturating_sub(s);
    let max_y = h.saturating_sub(s);
    let mut candidates = vec![(0usize, 0usize), (1, 0), (1, 1), (0, max_y), (max_x, 0), (max_x, max_y)];
    for x in (0..=max_x).step_by(2) {
        candidates.push((x, 0));
    }
    for x in (0..=max_x).step_by(2) {
        candidates.push((x, max_y));
    }
    for (cx, cy) in candidates {
        if cx > max_x || cy > max_y {
            continue;
        }
        let cand = Xyxy::new(cx as f32, cy as f32, cx as f32 + sf, cy as f32 + sf);
        let clear = reappear_target_sets
            .iter()
            .all(|frame_ts| frame_ts.iter().all(|t| boxes_disjoint_with_margin(&cand, &t.bbox, 2.0)));
        if clear {
            return Some(LongMemoryTarget {
                object_id: distractor_object_id,
                class_id: 0,
                bbox: cand,
                fully_occluded: false,
            });
        }
    }
    None
}

pub(super) fn build_episode(
    cfg: &LongMemoryConfig,
    duration_frames: u32,
    episode_idx: usize,
) -> LongMemoryEpisode {
    let (w, h) = (cfg.resolution[0] as usize, cfg.resolution[1] as usize);
    let s = sprite_side(cfg.resolution);
    let sf = s as f32;
    let (cx0, cx1) = curtain_x_bounds(w);

    // Duration is intentionally excluded so episode `episode_idx` shares identical initial layouts
    // and trajectories across all evaluated horizons (paired duration ablation).
    let ep_seed = mix_seed(&[
        cfg.seed,
        0x4C4F_4E47_4D45_4D32,
        cfg.regime.tag() as u64,
        cfg.occluder.tag() as u64,
        episode_idx as u64,
    ]);
    let mut rng = Rng::seed(ep_seed);

    let mut lane_order: Vec<usize> = (0..cfg.num_objects).collect();
    for i in (1..lane_order.len()).rev() {
        let j = rng.below((i + 1) as u64) as usize;
        lane_order.swap(i, j);
    }

    // Reserve >= 2px vertical separation between adjacent lanes (and keep lane 0 at y >= 2 when
    // slack permits so a top-left distractor at y = 0 cannot share a row band with lane 0).
    let lane_h = h / cfg.num_objects;
    let mut ys = vec![0usize; cfg.num_objects];
    for (lane_idx, &obj_idx) in lane_order.iter().enumerate() {
        let base = lane_idx * lane_h;
        let slack = lane_h.saturating_sub(s + 2);
        let min_off = if lane_idx == 0 && slack >= 2 { 2 } else { 0 };
        let range = slack.saturating_sub(min_off);
        let jitter = if range > 0 { rng.below((range + 1) as u64) as usize } else { 0 };
        ys[obj_idx] = (base + min_off + jitter).min(h - s);
    }

    let occluder_rect = match cfg.occluder {
        LongMemoryOccluder::FixedCurtain => Xyxy::new(cx0 as f32, 0.0, cx1 as f32, h as f32),
        LongMemoryOccluder::FullBlackout => Xyxy::new(0.0, 0.0, w as f32, h as f32),
    };

    let bg_canvas = Image::new(cfg.resolution[0], cfg.resolution[1], BG_COLOR);
    let occluded_frame = match cfg.occluder {
        LongMemoryOccluder::FixedCurtain => {
            let mut c = bg_canvas.clone();
            fill_rect_rgb(&mut c.data, w, h, cx0, 0, cx1, h, CURTAIN_COLOR);
            c
        }
        LongMemoryOccluder::FullBlackout => Image::new(cfg.resolution[0], cfg.resolution[1], BLACKOUT_COLOR),
    };
    let snapshot = |xs: &[f32], fully_occluded: bool| -> Vec<LongMemoryTarget> {
        (0..cfg.num_objects)
            .map(|i| LongMemoryTarget {
                object_id: i as u32,
                class_id: 0,
                bbox: Xyxy::new(xs[i], ys[i] as f32, xs[i] + sf, (ys[i] + s) as f32),
                fully_occluded,
            })
            .collect()
    };

    match cfg.regime {
        LongMemoryRegime::StationaryHidden => {
            let x_span = cx1.saturating_sub(cx0 + s);
            let xs: Vec<f32> = (0..cfg.num_objects)
                .map(|_| (cx0 + if x_span > 0 { rng.below((x_span + 1) as u64) as usize } else { 0 }) as f32)
                .collect();
            let visible_targets = snapshot(&xs, false);
            let hidden_targets = snapshot(&xs, true);
            let visible_img = render_targets_on(&bg_canvas, &visible_targets);
            let warmup = vec![
                LongMemoryFrame { image: visible_img, targets: visible_targets.clone() };
                cfg.warmup_frames
            ];
            let occluded_targets = vec![hidden_targets; duration_frames as usize];

            let mut reap_targets = visible_targets;
            if let Some(dist) = pick_reappearance_distractor(
                w,
                h,
                s,
                std::slice::from_ref(&reap_targets),
                cfg.num_objects as u32,
            ) {
                reap_targets.push(dist);
            }
            let reap_img = render_targets_on(&bg_canvas, &reap_targets);
            let reappear =
                vec![LongMemoryFrame { image: reap_img, targets: reap_targets }; cfg.reappear_frames];

            LongMemoryEpisode { warmup, occluded_frame, occluded_targets, reappear, occluder_rect }
        }
        LongMemoryRegime::MovingBehindOccluder => {
            let (bound_min_u, bound_max_u) = match cfg.occluder {
                LongMemoryOccluder::FixedCurtain => (cx0, cx1.saturating_sub(s).max(cx0)),
                LongMemoryOccluder::FullBlackout => (0, w.saturating_sub(s)),
            };
            let (x_min, x_max) = (bound_min_u as f32, bound_max_u as f32);
            let x_span = bound_max_u.saturating_sub(bound_min_u);

            let (mut cur_x, mut cur_vx) =
                (Vec::with_capacity(cfg.num_objects), Vec::with_capacity(cfg.num_objects));
            for _ in 0..cfg.num_objects {
                let offset = if x_span > 0 { rng.below((x_span + 1) as u64) as usize } else { 0 };
                let dir = if rng.below(2) == 0 { 1.0f32 } else { -1.0f32 };
                cur_x.push((bound_min_u + offset) as f32);
                cur_vx.push(if x_max > x_min { dir } else { 0.0 });
            }

            let mut visible_base = bg_canvas;
            if cfg.occluder == LongMemoryOccluder::FixedCurtain {
                if cx0 > 0 {
                    fill_rect_rgb(&mut visible_base.data, w, h, cx0 - 1, 0, cx0, h, RAIL_COLOR);
                }
                if cx1 < w {
                    fill_rect_rgb(&mut visible_base.data, w, h, cx1, 0, cx1 + 1, h, RAIL_COLOR);
                }
            }

            let advance = |xs: &mut [f32], vxs: &mut [f32]| {
                for i in 0..xs.len() {
                    (xs[i], vxs[i]) = step_reflect_1d(xs[i], vxs[i], x_min, x_max);
                }
            };

            let mut warmup = Vec::with_capacity(cfg.warmup_frames);
            for k in 0..cfg.warmup_frames {
                if k > 0 {
                    advance(&mut cur_x, &mut cur_vx);
                }
                let targets = snapshot(&cur_x, false);
                warmup.push(LongMemoryFrame { image: render_targets_on(&visible_base, &targets), targets });
            }

            let occluded_targets = (0..duration_frames)
                .map(|_| {
                    advance(&mut cur_x, &mut cur_vx);
                    snapshot(&cur_x, true)
                })
                .collect();

            let reappear_sets: Vec<_> = (0..cfg.reappear_frames)
                .map(|_| {
                    advance(&mut cur_x, &mut cur_vx);
                    snapshot(&cur_x, false)
                })
                .collect();
            let distractor = pick_reappearance_distractor(w, h, s, &reappear_sets, cfg.num_objects as u32);
            let reappear = reappear_sets
                .into_iter()
                .map(|mut targets| {
                    if let Some(d) = distractor {
                        targets.push(d);
                    }
                    LongMemoryFrame { image: render_targets_on(&visible_base, &targets), targets }
                })
                .collect();

            LongMemoryEpisode { warmup, occluded_frame, occluded_targets, reappear, occluder_rect }
        }
    }
}

fn render_targets_on(canvas: &Image, targets: &[LongMemoryTarget]) -> Image {
    let mut img = canvas.clone();
    let (w, h) = (img.width as usize, img.height as usize);
    for t in targets {
        let x0 = t.bbox.x1.round().max(0.0) as usize;
        let y0 = t.bbox.y1.round().max(0.0) as usize;
        let x1 = t.bbox.x2.round().max(0.0) as usize;
        let y1 = t.bbox.y2.round().max(0.0) as usize;
        fill_rect_rgb(&mut img.data, w, h, x0, y0, x1, y1, SPRITE_COLOR);
    }
    img
}

/// Detects all visible shared-class (`class = 0`) sprites purely from RGB24 pixels via deterministic
/// 4-connected component extraction over [`SPRITE_COLOR`].
pub(super) fn detect_visible_sprites(frame: &Image) -> Vec<Detection> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    if w == 0 || h == 0 || frame.data.len() != w * h * 3 {
        return Vec::new();
    }
    let pixels = frame.data.as_chunks::<3>().0;
    let mut visited = vec![false; w * h];
    let mut stack = Vec::new();
    let mut dets = Vec::new();

    for sy in 0..h {
        for sx in 0..w {
            let start = sy * w + sx;
            if visited[start] || pixels[start] != SPRITE_COLOR {
                continue;
            }
            visited[start] = true;
            stack.push((sx, sy));
            let (mut min_x, mut min_y, mut max_x, mut max_y) = (sx, sy, sx, sy);
            while let Some((x, y)) = stack.pop() {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                let neighbors = [
                    (x > 0).then(|| (x - 1, y)),
                    (x + 1 < w).then(|| (x + 1, y)),
                    (y > 0).then(|| (x, y - 1)),
                    (y + 1 < h).then(|| (x, y + 1)),
                ];
                for (nx, ny) in neighbors.into_iter().flatten() {
                    let ni = ny * w + nx;
                    if !visited[ni] && pixels[ni] == SPRITE_COLOR {
                        visited[ni] = true;
                        stack.push((nx, ny));
                    }
                }
            }
            dets.push(Detection {
                bbox: Xyxy::new(min_x as f32, min_y as f32, (max_x + 1) as f32, (max_y + 1) as f32),
                score: 1.0,
                class: 0,
            });
        }
    }
    dets
}

/// Detects horizontal bounce arena bounds `[x0, x1)` purely from visible frame pixels (either the
/// solid static curtain or the 1px vertical arena rails); returns `None` when no internal barrier
/// is present (meaning sprites bounce off the full frame borders `[0, frame.width)`).
pub(super) fn detect_arena_x_bounds(frame: &Image) -> Option<(f32, f32)> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    if w == 0 || h == 0 || frame.data.len() != w * h * 3 {
        return None;
    }
    let mut curtain: Option<(usize, usize)> = None;
    let mut rail: Option<(usize, usize)> = None;
    let extend = |span: &mut Option<(usize, usize)>, x: usize| {
        *span = Some(span.map_or((x, x), |(lo, hi)| (lo.min(x), hi.max(x))));
    };
    for (x, &px) in frame.data[..w * 3].as_chunks::<3>().0.iter().enumerate() {
        if px == CURTAIN_COLOR {
            extend(&mut curtain, x);
        } else if px == RAIL_COLOR {
            extend(&mut rail, x);
        }
    }
    if let Some((min_c, max_c)) = curtain {
        return Some((min_c as f32, (max_c + 1) as f32));
    }
    rail.filter(|&(min_r, max_r)| max_r > min_r + 1).map(|(min_r, max_r)| ((min_r + 1) as f32, max_r as f32))
}
