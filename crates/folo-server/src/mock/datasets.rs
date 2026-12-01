//! The mock's datasets: procedural ones (rendered on request, labels and issues derived from a seed) and
//! ones registered from disk.

use folo_api::{
    BBox, Dataset, DatasetFormat, DatasetIssue, ImageInfo, ImagePage, IssuePage, IssueSeverity, Split, Splits,
};

use crate::error::{Error, Result};
use crate::index::{Index, read_image};
use crate::stats::StatsBuilder;
use crate::store::{ImageData, ImageQuery, IssueQuery};
use crate::util::mix64;

use super::scene::{Scene, Theme};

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
        let name = name.into();
        let n = splits.train + splits.val + splits.test;
        let labels: Vec<Vec<BBox>> =
            (0..n).map(|i| Scene::generate(theme, &classes, w, h, seed, i).labels()).collect();
        let mut sb = StatsBuilder::new(classes.len());
        let (wf, hf) = (w as f32, h as f32);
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
        let mut out = Vec::new();
        let n = self.labels.len() as u64;
        for k in 0..self.stats.broken_labels {
            let (kind, message) = match k % 3 {
                0 => (
                    "broken_label",
                    "expected 5 values (class cx cy w h) or a polygon, got 4 (the loader skips this image)"
                        .into(),
                ),
                1 => (
                    "class_overflow",
                    format!(
                        "class id {} out of range for {} classes (the loader skips this image)",
                        self.meta.classes.len() + k as usize,
                        self.meta.classes.len()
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
                message,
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
    Disk(Dataset, Box<Index>),
}

impl DatasetEntry {
    pub(super) fn meta(&self) -> &Dataset {
        match self {
            DatasetEntry::Proc(d) => &d.meta,
            DatasetEntry::Disk(meta, _) => meta,
        }
    }

    pub(super) fn with_stats(&self) -> Dataset {
        let (meta, stats) = match self {
            DatasetEntry::Proc(d) => (&d.meta, &d.stats),
            DatasetEntry::Disk(meta, index) => (meta, &index.stats),
        };
        Dataset { stats: Some(stats.clone()), ..meta.clone() }
    }

    pub(super) fn list_images(&self, q: &ImageQuery) -> ImagePage {
        match self {
            DatasetEntry::Disk(_, index) => index.list_images(q),
            DatasetEntry::Proc(d) => {
                let matches = |i: u64| {
                    q.split.is_none_or(|s| s == d.split_of(i))
                        && q.class.is_none_or(|c| d.labels[i as usize].iter().any(|b| b.class == c))
                };
                let n = d.labels.len() as u64;
                let total = (0..n).filter(|&i| matches(i)).count() as u64;
                let images = (0..n).filter(|&i| matches(i)).skip(q.offset as usize).take(q.limit as usize);
                ImagePage { total, images: images.map(|i| d.info(i)).collect() }
            }
        }
    }

    pub(super) fn image(&self, image_id: &str, thumb: Option<u32>) -> Result<ImageData> {
        match self {
            DatasetEntry::Disk(_, index) => read_image(&index.image_path(image_id)?, thumb, None),
            DatasetEntry::Proc(d) => {
                let i = d.index(image_id)?;
                let scene = Scene::generate(d.theme, &d.meta.classes, d.w, d.h, d.seed, i);
                let bytes = scene.render(thumb).to_jpeg(if thumb.is_some() { 80 } else { 90 });
                Ok(ImageData { content_type: "image/jpeg", bytes, immutable: true })
            }
        }
    }

    pub(super) fn truth(&self, image_id: &str) -> Result<(u32, u32, Vec<BBox>)> {
        match self {
            DatasetEntry::Disk(_, index) => index.truth(image_id),
            DatasetEntry::Proc(d) => Ok((d.w, d.h, d.labels[d.index(image_id)? as usize].clone())),
        }
    }

    pub(super) fn list_issues(&self, q: &IssueQuery) -> IssuePage {
        match self {
            DatasetEntry::Disk(_, index) => index.list_issues(q),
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
