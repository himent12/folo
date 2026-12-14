//! Deterministic anti-shortcut fixed-occluder scenario generator and pure-pixel perception helpers
//! for `folo-bench::omni::long_memory`.

use folo_core::rng::Rng;
use folo_data::{Image, mix_seed};
use folo_vision::{Detection, Xyxy};

use super::{LongMemoryConfig, LongMemoryOccluder, LongMemoryRegime, OmniBenchError, Result};

/// Maximum number of distinct object classes supported by the built-in deterministic sprite palette.
pub const MAX_LONG_MEMORY_OBJECTS: usize = 8;

/// Uniform dark slate background color for rendered synthetic long-memory scenes.
const BG_COLOR: [u8; 3] = [18, 22, 30];

/// Uniform solid color for the static target-independent middle-50% occluder curtain.
const CURTAIN_COLOR: [u8; 3] = [64, 70, 84];

/// Uniform solid color for full-frame camera blackout occlusion.
const BLACKOUT_COLOR: [u8; 3] = [0, 0, 0];

/// High-contrast deterministic RGB palette for classes `0..MAX_LONG_MEMORY_OBJECTS`.
const ENTITY_PALETTE: [[u8; 3]; MAX_LONG_MEMORY_OBJECTS] = [
    [235, 64, 52],
    [46, 204, 113],
    [52, 152, 219],
    [241, 196, 15],
    [230, 126, 34],
    [155, 89, 182],
    [26, 188, 156],
    [236, 112, 169],
];

/// Ground-truth target state for one object on one frame of a [`LongMemoryEpisode`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LongMemoryTarget {
    /// Stable ground-truth object index within the episode (`0..num_objects`).
    pub object_id: u32,
    /// Object class index matching [`folo_vision::TrackedDetection::class_id`].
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
pub fn generate_long_memory_episode(
    cfg: &LongMemoryConfig,
    duration_frames: u32,
    episode_idx: usize,
) -> Result<LongMemoryEpisode> {
    cfg.validate()?;
    if duration_frames == 0 {
        return Err(OmniBenchError::Config("duration_frames must be >= 1".into()));
    }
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

pub(super) fn build_episode(
    cfg: &LongMemoryConfig,
    duration_frames: u32,
    episode_idx: usize,
) -> LongMemoryEpisode {
    let (w, h) = (cfg.resolution[0] as usize, cfg.resolution[1] as usize);
    let s = sprite_side(cfg.resolution);
    let sf = s as f32;
    let (cx0, cx1) = curtain_x_bounds(w);

    let ep_seed = mix_seed(&[
        cfg.seed,
        0x4C4F_4E47_4D45_4D31,
        cfg.regime.tag() as u64,
        cfg.occluder.tag() as u64,
        duration_frames as u64,
        episode_idx as u64,
    ]);
    let mut rng = Rng::seed(ep_seed);

    let mut lane_order: Vec<usize> = (0..cfg.num_objects).collect();
    for i in (1..lane_order.len()).rev() {
        let j = rng.below((i + 1) as u64) as usize;
        lane_order.swap(i, j);
    }

    let lane_h = h / cfg.num_objects;
    let mut ys = vec![0usize; cfg.num_objects];
    for (lane_idx, &obj_idx) in lane_order.iter().enumerate() {
        let base = lane_idx * lane_h;
        let slack = lane_h.saturating_sub(s + 1);
        let jitter = if slack > 0 { rng.below((slack + 1) as u64) as usize } else { 0 };
        ys[obj_idx] = (base + jitter).min(h - s);
    }

    let occluder_rect = match cfg.occluder {
        LongMemoryOccluder::FixedCurtain => Xyxy::new(cx0 as f32, 0.0, cx1 as f32, h as f32),
        LongMemoryOccluder::FullBlackout => Xyxy::new(0.0, 0.0, w as f32, h as f32),
    };

    let bg_canvas = Image::new(cfg.resolution[0], cfg.resolution[1], BG_COLOR);
    let mut curtain_canvas = bg_canvas.clone();
    fill_rect(&mut curtain_canvas, cx0, 0, cx1, h, CURTAIN_COLOR);

    let occluded_frame = match cfg.occluder {
        LongMemoryOccluder::FixedCurtain => curtain_canvas.clone(),
        LongMemoryOccluder::FullBlackout => Image::new(cfg.resolution[0], cfg.resolution[1], BLACKOUT_COLOR),
    };

    match cfg.regime {
        LongMemoryRegime::StationaryHidden => {
            let x_span = cx1.saturating_sub(cx0 + s);
            let mut xs = Vec::with_capacity(cfg.num_objects);
            for _ in 0..cfg.num_objects {
                let offset = if x_span > 0 { rng.below((x_span + 1) as u64) as usize } else { 0 };
                xs.push((cx0 + offset) as f32);
            }

            let visible_targets: Vec<LongMemoryTarget> = (0..cfg.num_objects)
                .map(|i| LongMemoryTarget {
                    object_id: i as u32,
                    class_id: i as u32,
                    bbox: Xyxy::new(xs[i], ys[i] as f32, xs[i] + sf, (ys[i] + s) as f32),
                    fully_occluded: false,
                })
                .collect();
            let hidden_targets: Vec<LongMemoryTarget> =
                visible_targets.iter().map(|t| LongMemoryTarget { fully_occluded: true, ..*t }).collect();

            let visible_img = render_targets_on(&bg_canvas, &visible_targets);
            let warmup = (0..cfg.warmup_frames)
                .map(|_| LongMemoryFrame { image: visible_img.clone(), targets: visible_targets.clone() })
                .collect();
            let occluded_targets = vec![hidden_targets; duration_frames as usize];
            let reappear = (0..cfg.reappear_frames)
                .map(|_| LongMemoryFrame { image: visible_img.clone(), targets: visible_targets.clone() })
                .collect();

            LongMemoryEpisode { warmup, occluded_frame, occluded_targets, reappear, occluder_rect }
        }
        LongMemoryRegime::MovingBehindOccluder => {
            let left_max_x = (cx0.saturating_sub(s)) as f32;
            let right_max_x = (w.saturating_sub(s)) as f32;
            let vx_vis = if cfg.warmup_frames > 1 {
                (left_max_x / (cfg.warmup_frames - 1) as f32).min(1.0)
            } else {
                1.0
            };
            let vx_reap = if cfg.reappear_frames > 1 {
                ((right_max_x - cx1 as f32).max(0.0) / (cfg.reappear_frames - 1) as f32).min(vx_vis)
            } else {
                vx_vis
            };

            let visible_base = match cfg.occluder {
                LongMemoryOccluder::FixedCurtain => &curtain_canvas,
                LongMemoryOccluder::FullBlackout => &bg_canvas,
            };

            let mut warmup = Vec::with_capacity(cfg.warmup_frames);
            for k in 0..cfg.warmup_frames {
                let steps_before_end = (cfg.warmup_frames - 1 - k) as f32;
                let x = (left_max_x - steps_before_end * vx_vis).max(0.0);
                let targets: Vec<LongMemoryTarget> = (0..cfg.num_objects)
                    .map(|i| LongMemoryTarget {
                        object_id: i as u32,
                        class_id: i as u32,
                        bbox: Xyxy::new(x, ys[i] as f32, x + sf, (ys[i] + s) as f32),
                        fully_occluded: false,
                    })
                    .collect();
                let image = render_targets_on(visible_base, &targets);
                warmup.push(LongMemoryFrame { image, targets });
            }

            let x_min = cx0 as f32;
            let x_max = (cx1.saturating_sub(s)).max(cx0) as f32;
            let mut cur_x = x_min;
            let mut cur_vx = vx_vis;
            let mut occluded_targets = Vec::with_capacity(duration_frames as usize);
            for t in 0..duration_frames {
                if t > 0 {
                    (cur_x, cur_vx) = step_reflect_1d(cur_x, cur_vx, x_min, x_max);
                }
                let targets: Vec<LongMemoryTarget> = (0..cfg.num_objects)
                    .map(|i| LongMemoryTarget {
                        object_id: i as u32,
                        class_id: i as u32,
                        bbox: Xyxy::new(cur_x, ys[i] as f32, cur_x + sf, (ys[i] + s) as f32),
                        fully_occluded: true,
                    })
                    .collect();
                occluded_targets.push(targets);
            }

            let mut reappear = Vec::with_capacity(cfg.reappear_frames);
            for r in 0..cfg.reappear_frames {
                let x = (cx1 as f32 + r as f32 * vx_reap).min(right_max_x);
                let targets: Vec<LongMemoryTarget> = (0..cfg.num_objects)
                    .map(|i| LongMemoryTarget {
                        object_id: i as u32,
                        class_id: i as u32,
                        bbox: Xyxy::new(x, ys[i] as f32, x + sf, (ys[i] + s) as f32),
                        fully_occluded: false,
                    })
                    .collect();
                let image = render_targets_on(visible_base, &targets);
                reappear.push(LongMemoryFrame { image, targets });
            }

            LongMemoryEpisode { warmup, occluded_frame, occluded_targets, reappear, occluder_rect }
        }
    }
}

fn fill_rect(img: &mut Image, x0: usize, y0: usize, x1: usize, y1: usize, color: [u8; 3]) {
    let (w, h) = (img.width as usize, img.height as usize);
    let (x0, x1) = (x0.min(w), x1.min(w));
    let (y0, y1) = (y0.min(h), y1.min(h));
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    for y in y0..y1 {
        let row = &mut img.data[(y * w + x0) * 3..(y * w + x1) * 3];
        for px in row.as_chunks_mut::<3>().0 {
            *px = color;
        }
    }
}

fn render_targets_on(canvas: &Image, targets: &[LongMemoryTarget]) -> Image {
    let mut img = canvas.clone();
    for t in targets {
        let color = ENTITY_PALETTE[(t.class_id as usize) % MAX_LONG_MEMORY_OBJECTS];
        let x0 = t.bbox.x1.round().max(0.0) as usize;
        let y0 = t.bbox.y1.round().max(0.0) as usize;
        let x1 = t.bbox.x2.round().max(0.0) as usize;
        let y1 = t.bbox.y2.round().max(0.0) as usize;
        fill_rect(&mut img, x0, y0, x1, y1, color);
    }
    img
}

/// Detects visible entity sprites purely from RGB24 pixels using the known entity palette.
pub(super) fn detect_visible_sprites(frame: &Image) -> Vec<Detection> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    if w == 0 || h == 0 || frame.data.len() != w * h * 3 {
        return Vec::new();
    }
    let mut bounds = [(usize::MAX, usize::MAX, 0usize, 0usize, 0u32); MAX_LONG_MEMORY_OBJECTS];
    for (idx, &rgb) in frame.data.as_chunks::<3>().0.iter().enumerate() {
        if rgb == BG_COLOR || rgb == CURTAIN_COLOR || rgb == BLACKOUT_COLOR {
            continue;
        }
        if let Some(cls) = ENTITY_PALETTE.iter().position(|&c| c == rgb) {
            let x = idx % w;
            let y = idx / w;
            let b = &mut bounds[cls];
            b.0 = b.0.min(x);
            b.1 = b.1.min(y);
            b.2 = b.2.max(x);
            b.3 = b.3.max(y);
            b.4 += 1;
        }
    }

    let mut dets = Vec::new();
    for (cls, &(min_x, min_y, max_x, max_y, count)) in bounds.iter().enumerate() {
        if count > 0 {
            dets.push(Detection {
                bbox: Xyxy::new(min_x as f32, min_y as f32, (max_x + 1) as f32, (max_y + 1) as f32),
                score: 1.0,
                class: cls as u32,
            });
        }
    }
    dets
}

/// Detects the horizontal extent `[x0, x1)` of the static occluder curtain purely from frame pixels.
pub(super) fn detect_curtain_x_bounds(frame: &Image) -> Option<(f32, f32)> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    if w == 0 || h == 0 || frame.data.len() != w * h * 3 {
        return None;
    }
    let row = &frame.data[..w * 3];
    let (mut min_x, mut max_x, mut found) = (usize::MAX, 0usize, false);
    for (x, &px) in row.as_chunks::<3>().0.iter().enumerate() {
        if px == CURTAIN_COLOR {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            found = true;
        }
    }
    found.then_some((min_x as f32, (max_x + 1) as f32))
}
