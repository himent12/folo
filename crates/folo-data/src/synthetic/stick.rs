//! Synthetic stick figures with 13 keypoints, for pose estimation without a download.
//!
//! Figures face the viewer, so a figure's left side is on the right of the image. Both sides look alike: only the
//! position tells them apart, and a mirrored image is another valid image of this dataset.

use super::math::sin_cos;
use super::raster::{Background, Canvas, Paint, Prim, bounds_of, hsv_to_rgb};
use crate::bbox::BBox;
use crate::dataset::Split;
use crate::dataset::pose::{KeypointLabel, KeypointLayout, PoseLabel, PoseSample, Visibility};
use crate::dataset::task::{TaskDataset, write_task};
use crate::error::{DataError, Result, bail_cfg};
use crate::image::ImageFormat;
use crate::rng::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};

/// Names of the keypoints, in label order.
pub const STICK_KEYPOINTS: [&str; 13] = [
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
];

/// Pairs of keypoints joined by a limb.
pub const STICK_LIMBS: [[usize; 2]; 14] = [
    [0, 1],
    [0, 2],
    [1, 2],
    [1, 3],
    [2, 4],
    [3, 5],
    [4, 6],
    [1, 7],
    [2, 8],
    [7, 8],
    [7, 9],
    [8, 10],
    [9, 11],
    [10, 12],
];

/// The layout of stick-figure labels: 13 keypoints with visibility flags, left and right swapping when mirrored.
pub fn stick_layout() -> KeypointLayout {
    // After the head come pairs of left and right.
    let flip = (0..STICK_KEYPOINTS.len()).map(|k| if k == 0 { 0 } else { ((k - 1) ^ 1) + 1 });
    KeypointLayout { kpt_shape: [STICK_KEYPOINTS.len(), 3], flip_idx: Some(flip.collect()) }
}

/// Settings of the stick-figure dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StickConfig {
    /// Number of images (train + val).
    pub images: usize,
    /// Side of the square images in pixels.
    pub imgsz: u32,
    /// Seed. The same seed gives byte-identical datasets.
    pub seed: u64,
    /// Fewest figures in an image.
    pub min_figures: usize,
    /// Most figures in an image. Crowded images can hold fewer, because figures do not overlap.
    pub max_figures: usize,
    /// Fraction of figures with a board in front of them. The keypoints behind it are labelled as hidden.
    pub hidden_fraction: f32,
    /// Fraction of images in the validation split.
    pub val_fraction: f32,
    /// Sensor grain amplitude in 8-bit levels.
    pub grain: f32,
}

impl Default for StickConfig {
    fn default() -> Self {
        StickConfig {
            images: 200,
            imgsz: 640,
            seed: 0,
            min_figures: 1,
            max_figures: 4,
            hidden_fraction: 0.25,
            val_fraction: 0.2,
            grain: 5.0,
        }
    }
}

impl StickConfig {
    /// Fails with [`DataError::Config`] when the generator cannot use this config.
    pub fn check(&self) -> Result<()> {
        if self.imgsz < 32 {
            bail_cfg!("synthetic imgsz must be at least 32, got {}", self.imgsz);
        }
        if self.min_figures > self.max_figures {
            bail_cfg!("min_figures must not exceed max_figures");
        }
        for (name, f) in [("hidden_fraction", self.hidden_fraction), ("val_fraction", self.val_fraction)] {
            if !(0.0..=1.0).contains(&f) {
                bail_cfg!("{name} must be in [0, 1], got {f}");
            }
        }
        if !(self.grain.is_finite() && self.grain >= 0.0) {
            bail_cfg!("grain must be finite and not negative, got {}", self.grain);
        }
        Ok(())
    }

    fn split_range(&self, split: Split) -> std::ops::Range<usize> {
        let val = ((self.images as f64 * f64::from(self.val_fraction)).round() as usize).min(self.images);
        match split {
            Split::Train => 0..self.images - val,
            Split::Val => self.images - val..self.images,
            Split::Test => self.images..self.images,
        }
    }
}

struct Figure {
    prims: Vec<Prim>,
    board: Option<Prim>,
    colors: [[f32; 3]; 2],
    label: PoseLabel,
}

struct Scene {
    background: Background,
    figures: Vec<Figure>,
    grain_seed: u64,
}

/// A limb as a quadrilateral around the segment from `a` to `b`.
fn limb(a: [f32; 2], b: [f32; 2], half: f32) -> Prim {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len = (dx * dx + dy * dy).sqrt().max(1e-3);
    let (nx, ny) = (-dy / len * half, dx / len * half);
    Prim::Poly(vec![
        [a[0] + nx, a[1] + ny],
        [b[0] + nx, b[1] + ny],
        [b[0] - nx, b[1] - ny],
        [a[0] - nx, a[1] - ny],
    ])
}

/// Keypoints of a figure of height 1 around the origin, with y pointing down.
fn pose(rng: &mut Rng) -> [[f32; 2]; 13] {
    let mut p = [[0.0; 2]; 13];
    p[0] = [rng.uniform(-0.02, 0.02), -0.4];
    for (side, left) in [(1.0, true), (-1.0, false)] {
        let at = |k: usize| if left { k } else { k + 1 };
        let step = |from: [f32; 2], angle: f32, len: f32| {
            let (s, c) = sin_cos(angle);
            [from[0] + side * s * len, from[1] + c * len]
        };
        // Angles are measured from straight down, outwards.
        let (upper, lower) = (rng.uniform(0.15, 2.4), rng.uniform(-0.3, 1.2));
        let (thigh, shin) = (rng.uniform(0.02, 0.5), rng.uniform(-0.35, 0.05));
        p[at(1)] = [side * 0.12, -0.24];
        p[at(3)] = step(p[at(1)], upper, 0.17);
        p[at(5)] = step(p[at(3)], upper + lower, 0.16);
        p[at(7)] = [side * 0.08, 0.06];
        p[at(9)] = step(p[at(7)], thigh, 0.21);
        p[at(11)] = step(p[at(9)], thigh + shin, 0.2);
    }
    p
}

fn layout(cfg: &StickConfig, index: usize) -> Scene {
    let mut rng = Rng::derive(&[cfg.seed, index as u64, 0x571C]);
    let side = cfg.imgsz as f32;
    let hue = rng.f32();
    let tone = |rng: &mut Rng| {
        hsv_to_rgb(hue + rng.uniform(-0.1, 0.1), rng.uniform(0.05, 0.4), rng.uniform(0.55, 0.95))
    };
    let background = Background {
        kind: rng.below(4) as u8,
        colors: [tone(&mut rng), tone(&mut rng), tone(&mut rng)],
        angle: rng.uniform(0.0, TAU),
        scale: rng.uniform(0.2, 0.6) * side,
        strength: rng.uniform(0.1, 0.3),
        stripe_freq: rng.uniform(0.02, 0.08),
        vignette: 0.0,
        seed: rng.next_u64(),
    };
    let n = cfg.min_figures + rng.below(cfg.max_figures - cfg.min_figures + 1);
    let layout = stick_layout();
    let mut figures: Vec<Figure> = Vec::with_capacity(n);
    let mut taken: Vec<[f32; 4]> = Vec::with_capacity(n);
    for _ in 0..n {
        for _attempt in 0..24 {
            let height = side * rng.uniform(0.3, 0.8);
            let (tilt_s, tilt_c) = sin_cos(rng.uniform(-0.2, 0.2));
            let unit = pose(&mut rng).map(|[x, y]| [x * tilt_c - y * tilt_s, x * tilt_s + y * tilt_c]);
            let half = (height * 0.018).max(0.8);
            let prims_at = |c: [f32; 2]| {
                let p = unit.map(|[x, y]| [c[0] + x * height, c[1] + y * height]);
                let mut prims: Vec<Prim> = STICK_LIMBS.iter().map(|&[a, b]| limb(p[a], p[b], half)).collect();
                prims.extend(p[1..].iter().map(|&c| Prim::Disc { c, r: half * 1.5 }));
                prims.push(Prim::Disc { c: p[0], r: height * 0.075 });
                (p, prims)
            };
            let b = bounds_of(&prims_at([0.0, 0.0]).1);
            let room = [side - (b[2] - b[0]) - 2.0, side - (b[3] - b[1]) - 2.0];
            if room[0] <= 0.0 || room[1] <= 0.0 {
                continue;
            }
            let c = [1.0 - b[0] + rng.f32() * room[0], 1.0 - b[1] + rng.f32() * room[1]];
            let (points, prims) = prims_at(c);
            let b = bounds_of(&prims);
            if taken.iter().any(|t| b[0] < t[2] && t[0] < b[2] && b[1] < t[3] && t[1] < b[3]) {
                continue;
            }
            let board = rng.chance(cfg.hidden_fraction).then(|| {
                let (w, h) = ((b[2] - b[0]) * rng.uniform(0.3, 0.6), (b[3] - b[1]) * rng.uniform(0.15, 0.35));
                let at = [b[0] + rng.f32() * (b[2] - b[0] - w), b[1] + rng.f32() * (b[3] - b[1] - h)];
                [at[0], at[1], at[0] + w, at[1] + h]
            });
            let keypoints = points
                .iter()
                .map(|&[x, y]| {
                    let behind = board.is_some_and(|[x0, y0, x1, y1]| x > x0 && x < x1 && y > y0 && y < y1);
                    let visibility = if behind { Visibility::Hidden } else { Visibility::Visible };
                    KeypointLabel::new(x / side, y / side, visibility)
                })
                .collect();
            let label = PoseLabel::new(BBox::from_pixel_xyxy(0, b, cfg.imgsz, cfg.imgsz), keypoints, &layout);
            let board =
                board.map(|[x0, y0, x1, y1]| Prim::Poly(vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]));
            let colors = [
                hsv_to_rgb(rng.f32(), rng.uniform(0.5, 1.0), rng.uniform(0.1, 0.4)),
                hsv_to_rgb(rng.f32(), rng.uniform(0.2, 0.6), rng.uniform(0.4, 0.9)),
            ];
            taken.push(b);
            figures.push(Figure { prims, board, colors, label });
            break;
        }
    }
    Scene { background, figures, grain_seed: rng.next_u64() }
}

fn render(cfg: &StickConfig, scene: Scene) -> PoseSample {
    let side = cfg.imgsz as usize;
    let mut canvas = Canvas::new(side, side);
    scene.background.paint(&mut canvas);
    let paint = |color| Paint { color, shade: 0.05, shadow: ([0.0, 0.0], 0.0), rim: 0.0 };
    for f in &scene.figures {
        canvas.draw(&f.prims, &paint(f.colors[0]));
        if let Some(board) = &f.board {
            canvas.draw(std::slice::from_ref(board), &paint(f.colors[1]));
        }
    }
    PoseSample {
        image: canvas.to_image(cfg.grain, scene.grain_seed),
        labels: scene.figures.into_iter().map(|f| f.label).collect(),
    }
}

/// Image `index` (over train and val) of the dataset `cfg` describes.
pub fn generate_pose(cfg: &StickConfig, index: usize) -> Result<PoseSample> {
    cfg.check()?;
    Ok(render(cfg, layout(cfg, index)))
}

/// A synthetic pose split. Labels are in memory, images are drawn on demand.
#[derive(Clone, Debug)]
pub struct SyntheticPoseDataset {
    cfg: StickConfig,
    start: usize,
    classes: Vec<String>,
    layout: KeypointLayout,
    labels: Vec<Vec<PoseLabel>>,
}

impl SyntheticPoseDataset {
    /// The `split` part of the dataset `cfg` describes. Its only class is `person`.
    pub fn new(cfg: StickConfig, split: Split) -> Result<Self> {
        cfg.check()?;
        let range = cfg.split_range(split);
        let start = range.start;
        let labels = range
            .into_par_iter()
            .map(|i| layout(&cfg, i).figures.into_iter().map(|f| f.label).collect())
            .collect();
        Ok(SyntheticPoseDataset {
            cfg,
            start,
            classes: vec!["person".into()],
            layout: stick_layout(),
            labels,
        })
    }
}

impl TaskDataset<PoseLabel> for SyntheticPoseDataset {
    fn len(&self) -> usize {
        self.labels.len()
    }
    fn get(&self, index: usize) -> Result<PoseSample> {
        if index >= self.len() {
            return Err(DataError::OutOfRange { index, len: self.len() });
        }
        generate_pose(&self.cfg, self.start + index)
    }
    fn labels(&self, index: usize) -> &[PoseLabel] {
        &self.labels[index]
    }
    fn class_names(&self) -> &[String] {
        &self.classes
    }
    fn layout(&self) -> &KeypointLayout {
        &self.layout
    }
}

/// Writes the dataset in YOLO pose layout to the empty or new folder `dir` and returns its `data.yaml`.
pub fn write_pose_yolo(cfg: &StickConfig, dir: &Path, format: ImageFormat) -> Result<PathBuf> {
    cfg.check()?;
    let layout = stick_layout();
    let header = format!("# FOLO synthetic pose dataset: {} images, seed {}", cfg.images, cfg.seed);
    let extra =
        format!("kpt_shape: {:?}\nflip_idx: {:?}\n", layout.kpt_shape, layout.flip_idx.unwrap_or_default());
    let counts = [cfg.split_range(Split::Train).len(), cfg.images];
    write_task(dir, counts, format, &["person".into()], &header, &extra, |i| generate_pose(cfg, i))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::pose::open_pose;
    use folo_test_support::TestDir;

    fn config() -> StickConfig {
        StickConfig { images: 12, imgsz: 128, seed: 4, hidden_fraction: 0.5, ..StickConfig::default() }
    }

    #[test]
    fn the_layout_swaps_every_left_and_right_pair() {
        let layout = stick_layout();
        layout.check().unwrap();
        for (k, &m) in layout.flip_idx.as_ref().unwrap().iter().enumerate() {
            let mirrored = match STICK_KEYPOINTS[k].split_once('_') {
                Some(("left", part)) => format!("right_{part}"),
                Some(("right", part)) => format!("left_{part}"),
                _ => STICK_KEYPOINTS[k].to_string(),
            };
            assert_eq!(STICK_KEYPOINTS[m], mirrored);
        }
    }

    #[test]
    fn keypoints_lie_on_their_figures_and_left_is_right_of_right() {
        let cfg = StickConfig { grain: 0.0, ..config() };
        let (mut figures, mut hidden, mut compared) = (0, 0, 0);
        for i in 0..cfg.images {
            let scene = layout(&cfg, i);
            let drawn: Vec<_> = scene
                .figures
                .iter()
                .map(|f| (f.colors[0], f.board.as_ref().map_or([-9.0; 4], Prim::bounds)))
                .collect();
            let s = render(&cfg, scene);
            assert!(!s.labels.is_empty());
            for (label, (color, board)) in s.labels.iter().zip(drawn) {
                figures += 1;
                let [x1, y1, x2, y2] = label.bbox.xyxy();
                assert!(x1 >= 0.0 && y1 >= 0.0 && x2 <= 1.0 && y2 <= 1.0);
                for k in &label.keypoints {
                    assert!(k.x > x1 && k.x < x2 && k.y > y1 && k.y < y2);
                    let (x, y) = (k.x * 128.0, k.y * 128.0);
                    let px = s.image.pixel(x as u32, y as u32);
                    // The soft edge of a board can tint a visible point next to it.
                    let near_board =
                        x > board[0] - 2.0 && x < board[2] + 2.0 && y > board[1] - 2.0 && y < board[3] + 2.0;
                    let off = (0..3).map(|c| (f32::from(px[c]) / 255.0 - color[c]).abs()).fold(0.0, f32::max);
                    if k.visibility == Visibility::Hidden {
                        hidden += 1;
                    } else if !near_board {
                        compared += 1;
                        assert!(off < 0.12, "image {i}: {px:?} is not {color:?}");
                    }
                }
                assert!(label.keypoints[1].x > label.keypoints[2].x, "a figure faces the viewer");
            }
        }
        assert!(figures > 12 && hidden > 5 && compared > 100, "{figures}, {hidden}, {compared}");
        for bad in [
            StickConfig { imgsz: 8, ..config() },
            StickConfig { min_figures: 9, ..config() },
            StickConfig { hidden_fraction: 1.5, ..config() },
            StickConfig { grain: f32::NAN, ..config() },
        ] {
            assert!(generate_pose(&bad, 0).is_err());
        }
    }

    #[test]
    fn a_written_dataset_reads_back_with_the_same_labels() {
        let dir = TestDir::new("pose-synth");
        let cfg = StickConfig { images: 5, ..config() };
        let ds = open_pose(write_pose_yolo(&cfg, &dir.join("ds"), ImageFormat::Png).unwrap()).unwrap();
        assert!(ds.report.issues.is_empty(), "{:?}", ds.report.issues);
        assert_eq!((ds.train.len(), ds.val.len()), (4, 1));
        assert_eq!((ds.layout, &ds.classes[..]), (stick_layout(), &["person".to_string()][..]));
        let val = SyntheticPoseDataset::new(cfg, Split::Val).unwrap();
        let (got, want) = (ds.val.get(0).unwrap(), val.get(0).unwrap());
        assert_eq!((got.image.data, &got.labels), (want.image.data, &want.labels));
        assert!(val.labels(0) == want.labels && val.get(1).is_err());
    }
}
