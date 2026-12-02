//! Procedural scenes and datasets (`Theme`, `Scene`, `ProcDataset`, `DatasetEntry`) plus [`MockStore`] dataset ops.

use std::path::Path;
use std::sync::Arc;

use axum::http::StatusCode;
use folo_api::{
    BBox, Dataset, DatasetFormat, DatasetIssue, ImageInfo, ImagePage, IssuePage, IssueSeverity,
    RegisterDataset, Split, Splits, SyntheticDataset,
};

use crate::error::{Error, Result};
use crate::index::{Index, default_name, free_name, read_image, requested_path};
use crate::raster::{Canvas, Rgb, hsv, shade};
use crate::stats::StatsBuilder;
use crate::store::{ImageData, ImageQuery, IssueQuery};
use crate::util::{Rng, fnv1a, mix64, rfc3339, unique_id, unix_now};

use super::MockStore;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Theme {
    Shapes,
    Traffic,
    Fasteners,
}

#[derive(Clone, Copy, Debug)]
enum ShapeKind {
    Circle,
    Square,
    Triangle,
    Star,
}

#[derive(Clone, Debug)]
enum Draw {
    Ellipse(Rgb),
    Rect(Rgb),
    Poly(Vec<(f32, f32)>, Rgb),
    Vehicle(Rgb, u32),
    Person(Rgb),
    Bicycle(Rgb),
    Bolt(Rgb),
    Nut(Vec<(f32, f32)>, Rgb),
}

#[derive(Clone, Debug)]
struct Obj {
    class: u32,
    geo: [f32; 4],
    draw: Draw,
}

#[derive(Clone, Debug)]
struct Scene {
    w: u32,
    h: u32,
    theme: Theme,
    seed: u64,
    bg: [Rgb; 4],
    objs: Vec<Obj>,
}

fn kind_for(class: u32, name: &str) -> ShapeKind {
    match name.to_ascii_lowercase().as_str() {
        "circle" => ShapeKind::Circle,
        "square" | "rectangle" => ShapeKind::Square,
        "triangle" => ShapeKind::Triangle,
        "star" => ShapeKind::Star,
        _ => [ShapeKind::Circle, ShapeKind::Square, ShapeKind::Triangle, ShapeKind::Star][class as usize % 4],
    }
}

fn soft_color(r: &mut Rng) -> Rgb {
    hsv(r.range(0.0, 360.0), r.range(0.05, 0.35), r.range(0.25, 0.85))
}

fn poly_box(pts: &[(f32, f32)]) -> [f32; 4] {
    pts.iter().fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |b, &(x, y)| {
        [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)]
    })
}

fn shadow_poly(c: &mut Canvas, pts: &[(f32, f32)], off: f32, shadow: Rgb, color: Rgb) {
    let sh: Vec<_> = pts.iter().map(|&(x, y)| (x + off, y + off)).collect();
    c.polygon(&sh, shadow);
    c.polygon(pts, color);
}

fn regular_poly(
    cx: f32,
    cy: f32,
    n: usize,
    rot: f32,
    mut radius: impl FnMut(usize) -> f32,
    cos_first: bool,
) -> Vec<(f32, f32)> {
    (0..n)
        .map(|i| {
            let (a, rr) = (rot + i as f32 * std::f32::consts::TAU / n as f32, radius(i));
            if cos_first {
                (cx + rr * a.cos(), cy + rr * a.sin())
            } else {
                (cx + rr * a.sin(), cy - rr * a.cos())
            }
        })
        .collect()
}

impl Scene {
    fn generate(theme: Theme, classes: &[String], w: u32, h: u32, seed: u64, index: u64) -> Scene {
        let s = mix64(seed ^ mix64(index.wrapping_add(1)));
        let mut r = Rng::new(s);
        let bg = [soft_color(&mut r), soft_color(&mut r), soft_color(&mut r), soft_color(&mut r)];
        let mut scene = Scene { w, h, theme, seed: s, bg, objs: Vec::new() };
        let ((wf, hf), nc) = ((w as f32, h as f32), classes.len().max(1) as u64);
        match theme {
            Theme::Shapes => {
                let (n, side) = (if r.chance(0.012) { 0 } else { 1 + r.below(7) + r.below(2) }, wf.min(hf));
                for _ in 0..n {
                    let class = r.below(nc) as u32;
                    let kind = kind_for(class, classes.get(class as usize).map_or("", String::as_str));
                    let size = side * r.range(0.06, 0.3);
                    let (cx, cy) =
                        (r.range(size * 0.5, wf - size * 0.5), r.range(size * 0.5, hf - size * 0.5));
                    let color = hsv(r.range(0.0, 360.0), r.range(0.55, 0.95), r.range(0.6, 1.0));
                    let (geo, draw) = match kind {
                        ShapeKind::Circle => {
                            let rad = size * 0.5;
                            ([cx - rad, cy - rad, cx + rad, cy + rad], Draw::Ellipse(color))
                        }
                        ShapeKind::Square => {
                            let (hw, hh) = (size * 0.5 * r.range(0.8, 1.15), size * 0.5 * r.range(0.8, 1.15));
                            ([cx - hw, cy - hh, cx + hw, cy + hh], Draw::Rect(color))
                        }
                        ShapeKind::Triangle => {
                            let pts = regular_poly(cx, cy, 3, r.range(-0.4, 0.4), |_| size * 0.55, false);
                            (poly_box(&pts), Draw::Poly(pts, color))
                        }
                        ShapeKind::Star => {
                            let (rad, rot) = (size * 0.55, r.range(0.0, 1.2));
                            let pts = regular_poly(
                                cx,
                                cy,
                                10,
                                rot,
                                |i| if i % 2 == 0 { rad } else { rad * 0.45 },
                                false,
                            );
                            (poly_box(&pts), Draw::Poly(pts, color))
                        }
                    };
                    scene.objs.push(Obj { class, geo, draw });
                }
            }
            Theme::Traffic => {
                let (horizon, n) = (hf * 0.38, 3 + r.below(9) + r.below(3));
                let mut objs = Vec::new();
                for _ in 0..n {
                    let class: u32 = match r.f32() {
                        p if p < 0.55 => 0,
                        p if p < 0.67 => 1,
                        p if p < 0.73 => 2,
                        p if p < 0.93 => 3,
                        _ => 4,
                    }
                    .min(nc as u32 - 1);
                    let foot = horizon + 12.0 + (hf * 1.02 - horizon - 12.0) * r.f32().powf(0.8);
                    let base = 14.0 + 190.0 * ((foot - horizon) / (hf - horizon)).clamp(0.0, 1.1);
                    let (sw, sh) = [(1.5, 0.72), (1.9, 1.25), (2.7, 1.15), (0.3, 0.9), (0.75, 0.5)]
                        [class.min(4) as usize];
                    let (bw, bh) = (base * sw, base * sh);
                    let cx = r.range(-bw * 0.2, wf + bw * 0.2);
                    let geo = [cx - bw * 0.5, foot - bh, cx + bw * 0.5, foot];
                    let draw = match class {
                        0..=2 => Draw::Vehicle(
                            hsv(r.range(0.0, 360.0), r.range(0.0, 0.8), r.range(0.3, 0.95)),
                            if class == 2 { 3 } else { 2 },
                        ),
                        3 => Draw::Person(hsv(r.range(0.0, 360.0), r.range(0.3, 0.8), r.range(0.3, 0.8))),
                        _ => Draw::Bicycle(hsv(r.range(0.0, 360.0), 0.7, 0.8)),
                    };
                    objs.push((foot, Obj { class, geo, draw }));
                }
                objs.sort_by(|a, b| a.0.total_cmp(&b.0));
                scene.objs = objs.into_iter().map(|(_, o)| o).collect();
                scene.bg = [[118, 162, 214], [214, 228, 240], [92, 94, 98], [58, 60, 64]];
            }
            Theme::Fasteners => {
                let n = if r.chance(0.03) { 0 } else { 1 + r.below(5) + r.below(2) };
                let metals = [[148, 156, 168], [182, 164, 118], [116, 124, 136]];
                scene.bg = [[44, 48, 54], [62, 66, 74], [36, 40, 46], [52, 56, 64]];
                for k in 0..n {
                    let class = if k == 0 || nc <= 1 { 0 } else { r.below(nc) as u32 };
                    let color = shade(metals[r.below(3) as usize], r.range(0.85, 1.15));
                    if class == 0 {
                        let len = r.range(120.0, 260.0);
                        let thick = len * r.range(0.24, 0.34);
                        let (cx, cy) =
                            (r.range(len * 0.6, wf - len * 0.6), r.range(thick * 0.8, hf - thick * 0.8));
                        let geo = [cx - len * 0.5, cy - thick * 0.5, cx + len * 0.5, cy + thick * 0.5];
                        scene.objs.push(Obj { class: 0, geo, draw: Draw::Bolt(color) });
                    } else {
                        let rad = r.range(36.0, 78.0);
                        let (cx, cy) =
                            (r.range(rad * 1.2, wf - rad * 1.2), r.range(rad * 1.2, hf - rad * 1.2));
                        let pts = regular_poly(cx, cy, 6, 0.0, |_| rad, true);
                        scene.objs.push(Obj { class, geo: poly_box(&pts), draw: Draw::Nut(pts, color) });
                    }
                }
            }
        }
        scene
    }

    fn labels(&self) -> Vec<BBox> {
        let (wf, hf) = (self.w as f32, self.h as f32);
        self.objs
            .iter()
            .filter_map(|o| {
                let b = BBox {
                    class: o.class,
                    x1: o.geo[0].clamp(0.0, wf).round(),
                    y1: o.geo[1].clamp(0.0, hf).round(),
                    x2: o.geo[2].clamp(0.0, wf).round(),
                    y2: o.geo[3].clamp(0.0, hf).round(),
                };
                (b.x2 - b.x1 >= 2.0 && b.y2 - b.y1 >= 2.0).then_some(b)
            })
            .collect()
    }

    fn render(&self, long_side: Option<u32>) -> Canvas {
        let scale = long_side.map_or(1.0, |l| (l as f32 / self.w.max(self.h) as f32).min(1.0));
        let mut c = Canvas::new(
            ((self.w as f32 * scale).round() as u32).max(1),
            ((self.h as f32 * scale).round() as u32).max(1),
            scale,
        );
        let (wf, hf) = (self.w as f32, self.h as f32);
        match self.theme {
            Theme::Shapes => c.gradient(0.0, hf, self.bg[0], self.bg[1], 22.0, wf.min(hf) / 14.0, self.seed),
            Theme::Traffic => {
                let horizon = hf * 0.38;
                c.gradient(0.0, horizon, self.bg[0], self.bg[1], 4.0, 90.0, self.seed);
                c.gradient(horizon, hf, self.bg[2], self.bg[3], 10.0, 6.0, self.seed ^ 1);
                for k in [-1.2f32, -0.4, 0.4, 1.2] {
                    c.line(
                        (wf * 0.5, horizon),
                        (wf * 0.5 + k * wf * 0.55, hf),
                        2.0 + 10.0 * k.abs(),
                        [210, 206, 190],
                    );
                }
            }
            Theme::Fasteners => {
                c.gradient(0.0, hf, self.bg[0], self.bg[1], 14.0, 28.0, self.seed);
                for slot in 1..6 {
                    let y = hf * (slot as f32 / 6.0);
                    c.line((0.0, y), (wf, y), 3.0, self.bg[2]);
                }
            }
        }
        let off = wf.min(hf) * 0.008;
        for o in &self.objs {
            let [x1, y1, x2, y2] = o.geo;
            let ((bw, bh), cx, cy) = ((x2 - x1, y2 - y1), (x1 + x2) * 0.5, (y1 + y2) * 0.5);
            match &o.draw {
                Draw::Ellipse(col) => {
                    c.ellipse(cx + off, cy + off, bw * 0.5, bh * 0.5, [20, 20, 24]);
                    c.ellipse(cx, cy, bw * 0.5, bh * 0.5, *col);
                }
                Draw::Rect(col) => {
                    c.rect(x1 + off, y1 + off, x2 + off, y2 + off, [20, 20, 24]);
                    c.rect(x1, y1, x2, y2, *col);
                }
                Draw::Poly(pts, col) => shadow_poly(&mut c, pts, off, [20, 20, 24], *col),
                Draw::Vehicle(col, wheels) => {
                    let wr = bh * 0.2;
                    c.rect(x1, y1 + bh * 0.3, x2, y2 - wr * 0.6, *col);
                    c.rect(x1 + bw * 0.12, y1, x2 - bw * 0.12, y1 + bh * 0.34, shade(*col, 0.9));
                    c.rect(x1 + bw * 0.18, y1 + bh * 0.06, x2 - bw * 0.18, y1 + bh * 0.3, [40, 58, 80]);
                    for i in 0..*wheels {
                        c.ellipse(
                            x1 + bw * (0.1 + 0.8 * (i as f32 + 0.5) / *wheels as f32),
                            y2 - wr,
                            wr,
                            wr,
                            [18, 18, 18],
                        );
                    }
                }
                Draw::Person(col) => {
                    let hr = bw * 0.42;
                    c.ellipse(cx, y1 + hr, hr, hr, [224, 186, 150]);
                    c.rect(x1 + bw * 0.1, y1 + hr * 2.0, x2 - bw * 0.1, y1 + bh * 0.6, *col);
                    c.rect(x1 + bw * 0.15, y1 + bh * 0.6, cx - bw * 0.05, y2, [40, 44, 60]);
                    c.rect(cx + bw * 0.05, y1 + bh * 0.6, x2 - bw * 0.15, y2, [40, 44, 60]);
                }
                Draw::Bicycle(col) => {
                    let (wr, lw) = (bh * 0.32, (bh * 0.07).max(1.0));
                    c.ellipse(x1 + wr, y2 - wr, wr, wr, [24, 24, 24]);
                    c.ellipse(x2 - wr, y2 - wr, wr, wr, [24, 24, 24]);
                    c.line((x1 + wr, y2 - wr), (cx, y1 + bh * 0.25), lw, *col);
                    c.line((cx, y1 + bh * 0.25), (x2 - wr, y2 - wr), lw, *col);
                    c.line((x1 + bw * 0.3, y1), (x2 - bw * 0.3, y1), lw, [30, 30, 30]);
                }
                Draw::Bolt(col) => {
                    let (head_w, sh) = (bw * 0.24, bh * 0.24);
                    c.rect(x1 + off, y1 + off, x1 + head_w + off, y2 + off, [18, 20, 24]);
                    c.rect(x1 + head_w, cy - sh + off, x2 + off, cy + sh + off, [18, 20, 24]);
                    c.rect(x1, y1, x1 + head_w, y2, shade(*col, 1.08));
                    c.rect(x1 + head_w, cy - sh, x2, cy + sh, *col);
                }
                Draw::Nut(pts, col) => {
                    shadow_poly(&mut c, pts, off, [18, 20, 24], *col);
                    c.ellipse(cx, cy, bw * 0.21, bw * 0.21, [34, 38, 44]);
                }
            }
        }
        c
    }
}

pub(super) struct ProcDataset {
    pub(super) meta: Dataset,
    theme: Theme,
    w: u32,
    h: u32,
    seed: u64,
    labels: Vec<Vec<BBox>>,
    stats: folo_api::DatasetStats,
}

impl ProcDataset {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        theme: Theme,
        classes: Vec<String>,
        w: u32,
        h: u32,
        splits: Splits,
        seed: u64,
        created: impl Into<String>,
        broken: u64,
    ) -> Self {
        let (name, n) = (name.into(), splits.train + splits.val + splits.test);
        let labels: Vec<Vec<BBox>> =
            (0..n).map(|i| Scene::generate(theme, &classes, w, h, seed, i).labels()).collect();
        let (mut sb, wf, hf) = (StatsBuilder::new(classes.len()), w as f32, h as f32);
        for l in &labels {
            sb.add_image(l.iter().map(|b| (b.class, (b.x2 - b.x1) / wf, (b.y2 - b.y1) / hf)));
        }
        sb.add_broken(broken);
        let meta = Dataset {
            id: id.into(),
            path: format!("mock://{name}"),
            name,
            format: DatasetFormat::Yolo,
            classes,
            created: created.into(),
            splits,
            stats: None,
            revision: None,
        };
        ProcDataset { meta, theme, w, h, seed, labels, stats: sb.finish() }
    }

    fn split_of(&self, i: u64) -> Split {
        let s = self.meta.splits;
        if i < s.train {
            Split::Train
        } else if i < s.train + s.val {
            Split::Val
        } else {
            Split::Test
        }
    }

    fn index(&self, image_id: &str) -> Result<u64> {
        image_id
            .parse::<u64>()
            .ok()
            .filter(|&i| (i as usize) < self.labels.len() && format!("{i:06}") == image_id)
            .ok_or_else(|| Error::not_found("image", image_id))
    }

    fn issues(&self) -> Vec<DatasetIssue> {
        let issue = |kind: &str, severity, file: String, line: Option<u32>, message: String| {
            let fix = match (kind, line) {
                ("empty_image", _) => None,
                ("clipped_box", Some(l)) => Some(format!("clip the box on line {l} to the image")),
                (_, Some(l)) => Some(format!("delete line {l}")),
                _ => Some(match message.strip_prefix("same bytes as ") {
                    Some(first) => format!("remove this copy (and its label file); keep {first}"),
                    None => "remove the image and its label file".into(),
                }),
            };
            DatasetIssue { kind: kind.into(), severity, file, line, message, fix }
        };
        let (mut out, n, nc) = (Vec::new(), self.labels.len() as u64, self.meta.classes.len());
        for k in 0..self.stats.broken_labels {
            let (kind, msg) = match k % 3 {
                0 => (
                    "broken_label",
                    "expected 5 values (class cx cy w h) or a polygon, got 4 (the loader skips this image)"
                        .into(),
                ),
                1 => (
                    "class_overflow",
                    format!(
                        "class id {} out of range for {nc} classes (the loader skips this image)",
                        nc + k as usize
                    ),
                ),
                _ => (
                    "out_of_range_box",
                    "coordinates out of [0, 1]: labels must be normalised (the loader skips this image)"
                        .into(),
                ),
            };
            out.push(issue(
                kind,
                IssueSeverity::Error,
                format!("labels/train/{:06}.txt", n + k),
                Some(1 + (k % 4) as u32),
                msg,
            ));
        }
        for i in 0..n {
            let (split, labels) = (self.split_of(i).as_str(), &self.labels[i as usize]);
            if labels.is_empty() {
                out.push(issue(
                    "empty_image",
                    IssueSeverity::Info,
                    format!("images/{split}/{i:06}.jpg"),
                    None,
                    "no label file (background image)".into(),
                ));
                continue;
            }
            let h = mix64(self.seed ^ 0x155e ^ i);
            if h.is_multiple_of(97) {
                let line = 1 + (h >> 8) % labels.len() as u64;
                out.push(issue(
                    "clipped_box",
                    IssueSeverity::Warning,
                    format!("labels/{split}/{i:06}.txt"),
                    Some(line as u32),
                    "box extends slightly past the image edge".into(),
                ));
            }
            if h % 389 == 1 && i > 0 {
                let j = (h >> 16) % i;
                out.push(issue(
                    "duplicate_image",
                    IssueSeverity::Warning,
                    format!("images/{split}/{i:06}.jpg"),
                    None,
                    format!("same bytes as images/{}/{j:06}.jpg", self.split_of(j).as_str()),
                ));
            }
        }
        out
    }

    fn info(&self, i: u64) -> ImageInfo {
        let split = self.split_of(i);
        ImageInfo {
            id: format!("{i:06}"),
            file: format!("images/{}/{i:06}.jpg", split.as_str()),
            split,
            width: self.w,
            height: self.h,
            boxes: self.labels[i as usize].clone(),
        }
    }
}

pub(super) enum DatasetEntry {
    Proc(ProcDataset),
    Disk(Dataset, Box<Index>, Option<std::path::PathBuf>),
}

impl DatasetEntry {
    pub(super) fn meta(&self) -> &Dataset {
        match self {
            DatasetEntry::Proc(d) => &d.meta,
            DatasetEntry::Disk(m, _, _) => m,
        }
    }

    pub(super) fn with_stats(&self) -> Dataset {
        let (meta, stats) = match self {
            DatasetEntry::Proc(d) => (&d.meta, &d.stats),
            DatasetEntry::Disk(m, idx, _) => (m, &idx.stats),
        };
        Dataset { stats: Some(stats.clone()), ..meta.clone() }
    }

    pub(super) fn list_images(&self, q: &ImageQuery) -> ImagePage {
        match self {
            DatasetEntry::Disk(_, idx, _) => idx.list_images(q),
            DatasetEntry::Proc(d) => {
                let matches = |i: u64| {
                    q.split.is_none_or(|s| s == d.split_of(i))
                        && q.class.is_none_or(|c| d.labels[i as usize].iter().any(|b| b.class == c))
                };
                let n = d.labels.len() as u64;
                let total = (0..n).filter(|&i| matches(i)).count() as u64;
                let images = (0..n)
                    .filter(|&i| matches(i))
                    .skip(q.offset as usize)
                    .take(q.limit as usize)
                    .map(|i| d.info(i))
                    .collect();
                ImagePage { total, images }
            }
        }
    }

    pub(super) fn image(&self, image_id: &str, thumb: Option<u32>) -> Result<ImageData> {
        match self {
            DatasetEntry::Disk(_, idx, _) => read_image(&idx.image_path(image_id)?, thumb, None),
            DatasetEntry::Proc(d) => {
                let scene = Scene::generate(d.theme, &d.meta.classes, d.w, d.h, d.seed, d.index(image_id)?);
                let bytes = scene.render(thumb).to_jpeg(if thumb.is_some() { 80 } else { 90 });
                Ok(ImageData { content_type: "image/jpeg", bytes, immutable: true })
            }
        }
    }

    pub(super) fn truth(&self, image_id: &str) -> Result<(u32, u32, Vec<BBox>)> {
        match self {
            DatasetEntry::Disk(_, idx, _) => idx.truth(image_id),
            DatasetEntry::Proc(d) => Ok((d.w, d.h, d.labels[d.index(image_id)? as usize].clone())),
        }
    }

    pub(super) fn list_issues(&self, q: &IssueQuery) -> IssuePage {
        match self {
            DatasetEntry::Disk(_, idx, _) => idx.list_issues(q),
            DatasetEntry::Proc(d) => q.page(d.issues().iter()),
        }
    }

    pub(super) fn sample_ids(&self, n: usize) -> Vec<String> {
        let split = if self.meta().splits.val > 0 { Split::Val } else { Split::Train };
        let all =
            self.list_images(&ImageQuery { split: Some(split), offset: 0, limit: u64::MAX, class: None });
        let step = (all.images.len() / n.max(1)).max(1);
        all.images.into_iter().step_by(step).take(n).map(|im| im.id).collect()
    }
}

impl MockStore {
    pub(super) fn dataset(&self, id: &str) -> Result<Arc<DatasetEntry>> {
        self.datasets
            .read()
            .unwrap()
            .iter()
            .find(|d| d.meta().id == id)
            .cloned()
            .ok_or_else(|| Error::not_found("dataset", id))
    }

    fn next_ds_id(
        list: &[Arc<DatasetEntry>],
        retired: &[(Option<std::path::PathBuf>, DatasetFormat, String)],
        seed: u64,
    ) -> String {
        unique_id("ds", seed, |id| {
            list.iter().any(|d| d.meta().id == id) || retired.iter().any(|r| r.2 == id)
        })
    }

    pub(super) fn register_dataset_impl(&self, mut req: RegisterDataset) -> Result<Dataset> {
        req.path = requested_path(&req.path)?;
        let want = std::fs::canonicalize(&req.path).ok();
        let same = |list: &[Arc<DatasetEntry>], want: Option<&std::path::PathBuf>| {
            let want = want?;
            list.iter().find_map(|d| match &**d {
                DatasetEntry::Disk(meta, _, canonical)
                    if canonical.as_ref() == Some(want)
                        && (req.format == DatasetFormat::Auto || req.format == meta.format) =>
                {
                    Some(d.with_stats())
                }
                _ => None,
            })
        };
        if let Some(d) = same(&self.datasets.read().unwrap(), want.as_ref()) {
            return Ok(d);
        }
        let index = Index::build(&req.path, req.format, &[])?;
        let canonical = want.or_else(|| std::fs::canonicalize(&req.path).ok());
        let mut list = self.datasets.write().unwrap();
        if let Some(d) = same(&list, canonical.as_ref()) {
            return Ok(d);
        }
        let mut retired = self.retired.write().unwrap();
        let back = retired.iter().position(|(p, f, id)| {
            p.is_some() && *p == canonical && *f == index.format && !list.iter().any(|d| d.meta().id == *id)
        });
        let id = match back {
            Some(i) => retired.remove(i).2,
            None => Self::next_ds_id(&list, &retired, fnv1a(req.path.as_bytes()) ^ unix_now().to_bits()),
        };
        let name = req.name.filter(|n| !n.trim().is_empty()).unwrap_or_else(|| {
            default_name(Path::new(&req.path), |n| list.iter().any(|d| d.meta().name.eq_ignore_ascii_case(n)))
        });
        let meta = Dataset {
            id,
            name,
            path: req.path,
            format: index.format,
            classes: index.classes.clone(),
            created: rfc3339(unix_now()),
            splits: index.splits,
            stats: None,
            revision: None,
        };
        let entry = DatasetEntry::Disk(meta, Box::new(index), canonical);
        let out = entry.with_stats();
        list.push(Arc::new(entry));
        Ok(out)
    }

    pub(super) fn create_synthetic_impl(&self, req: SyntheticDataset) -> Result<Dataset> {
        for (ok, msg) in [
            (!req.name.trim().is_empty(), "name must not be empty"),
            ((1..=100_000).contains(&req.images), "images must be in 1..=100000"),
            (
                !req.classes.is_empty()
                    && req.classes.len() <= 80
                    && req.classes.iter().all(|c| !c.trim().is_empty()),
                "classes must hold 1..=80 non-empty names",
            ),
            ((32..=4096).contains(&req.imgsz), "imgsz must be in 32..=4096"),
        ] {
            if !ok {
                return Err(Error::new(StatusCode::BAD_REQUEST, "invalid_body", msg));
            }
        }
        let seed = fnv1a(req.name.as_bytes()) ^ req.seed ^ unix_now().to_bits();
        let train = (req.images as f64 * 0.8).round() as u64;
        let splits = Splits { train, val: req.images - train, test: 0 };
        let mut ds = ProcDataset::new(
            String::new(),
            req.name,
            Theme::Shapes,
            req.classes,
            req.imgsz,
            req.imgsz,
            splits,
            mix64(req.seed ^ 0x5717),
            rfc3339(unix_now()),
            0,
        );
        let mut list = self.datasets.write().unwrap();
        ds.meta.id = Self::next_ds_id(&list, &self.retired.read().unwrap(), seed);
        ds.meta.name = free_name(std::mem::take(&mut ds.meta.name), |n| {
            list.iter().any(|d| d.meta().name.eq_ignore_ascii_case(n))
        });
        let entry = Arc::new(DatasetEntry::Proc(ds));
        let out = entry.with_stats();
        list.push(entry);
        Ok(out)
    }

    pub(super) fn delete_dataset_files_impl(&self, id: &str) -> Result<()> {
        if matches!(&*self.dataset(id)?, DatasetEntry::Disk(..)) {
            return Err(Error::new(
                StatusCode::BAD_REQUEST,
                "invalid_query",
                "a folder registered from disk is not one this server wrote; its files are never deleted",
            ));
        }
        if let Some(name) = self.active_user_run() {
            return Err(Error::conflict(
                "run_active",
                format!("run {name} is queued or training; files are deleted only while no run is"),
            )
            .hint("wait for it to end, or stop it first"));
        }
        self.delete_dataset_impl(id)
    }

    pub(super) fn delete_dataset_impl(&self, id: &str) -> Result<()> {
        let mut ds = self.datasets.write().unwrap();
        let i = ds.iter().position(|d| d.meta().id == id).ok_or_else(|| Error::not_found("dataset", id))?;
        let gone = ds.remove(i);
        let path = match &*gone {
            DatasetEntry::Disk(_, _, canonical) => canonical.clone(),
            DatasetEntry::Proc(_) => None,
        };
        self.retired.write().unwrap().push((path, gone.meta().format, id.to_string()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).into()).collect()
    }

    #[test]
    fn deterministic_and_inside_image() {
        for (theme, classes, w, h) in [
            (Theme::Shapes, names(&["circle", "square", "triangle"]), 640, 640),
            (Theme::Traffic, names(&["car", "truck", "bus", "person", "bicycle"]), 1280, 720),
            (Theme::Fasteners, names(&["bolt", "nut"]), 1920, 1080),
        ] {
            for i in 0..50 {
                let a = Scene::generate(theme, &classes, w, h, 9, i).labels();
                assert_eq!(a, Scene::generate(theme, &classes, w, h, 9, i).labels());
                for bx in &a {
                    assert!(
                        (bx.class as usize) < classes.len()
                            && bx.x1 >= 0.0
                            && bx.x2 <= w as f32
                            && bx.x1 < bx.x2
                            && bx.y1 >= 0.0
                            && bx.y2 <= h as f32
                            && bx.y1 < bx.y2
                    );
                }
            }
        }
    }

    #[test]
    fn fastener_boxes_are_what_is_drawn() {
        let (classes, mut bolts, mut nuts) = (names(&["bolt", "nut"]), 0, 0);
        for i in 0..40 {
            for o in Scene::generate(Theme::Fasteners, &classes, 1920, 1080, 5, i).objs {
                match &o.draw {
                    Draw::Bolt(_) => bolts += 1,
                    Draw::Nut(pts, _) => {
                        nuts += 1;
                        let b = poly_box(pts);
                        assert!((0..4).all(|k| (b[k] - o.geo[k]).abs() < 1e-3));
                        let (w, h) = (o.geo[2] - o.geo[0], o.geo[3] - o.geo[1]);
                        assert!((h / w - 3f32.sqrt() / 2.0).abs() < 1e-3);
                    }
                    _ => panic!("only bolts and nuts"),
                }
            }
        }
        assert!(bolts > 20 && nuts > 20, "{bolts} bolts, {nuts} nuts");
    }

    #[test]
    fn renders_at_thumbnail_size() {
        let s = Scene::generate(Theme::Traffic, &names(&["car"]), 1280, 720, 1, 0);
        let (thumb, full) = (s.render(Some(256)), s.render(None));
        assert_eq!((thumb.w, thumb.h, full.w, full.h), (256, 144, 1280, 720));
    }
}
