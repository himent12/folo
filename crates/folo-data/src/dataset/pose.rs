//! Pose labels: a box and `K` keypoints per object, in YOLO's text format.
//!
//! A label line is `class cx cy w h` and then `x y v` per keypoint, or `x y` in a dataset without visibility flags,
//! all normalised to the image. `data.yaml` gives the layout: `kpt_shape: [K, 3]` (or `[K, 2]`) and, for mirroring,
//! `flip_idx`.

use super::task::{self, LoadedTask, TaskBatch, TaskEntry, TaskLabel, TaskLine, TaskSample};
use crate::bbox::BBox;
use crate::error::{DataError, Result, bail_cfg};
use crate::letterbox::Letterbox;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::path::Path;

pub use crate::synthetic::stick::{
    STICK_KEYPOINTS, STICK_LIMBS, StickConfig, SyntheticPoseDataset, generate_pose, stick_layout,
    write_pose_yolo,
};

/// A pose image with its labels.
pub type PoseSample = TaskSample<PoseLabel>;
/// A batch of pose images.
pub type PoseBatch = TaskBatch<PoseLabel>;
/// One image file with its poses.
pub type PoseEntry = TaskEntry<PoseLabel>;
/// An opened pose dataset.
pub type LoadedPose = LoadedTask<PoseLabel>;

/// Largest number of keypoints a layout may have.
pub const MAX_KEYPOINTS: usize = 1024;

/// The left and right partners of the 17 COCO person keypoints.
pub const COCO_FLIP_IDX: [usize; 17] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15];

/// How many keypoints an object has, whether they carry a visibility flag, and which ones swap in a mirror image.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeypointLayout {
    /// `[K, D]`: keypoints per object, and 3 values per keypoint (`x y v`) or 2 (`x y`).
    pub kpt_shape: [usize; 2],
    /// `flip_idx[k]` is the keypoint that takes the place of `k` in a mirror image, for example the right eye for the
    /// left one. Without it, images of this dataset are never mirrored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flip_idx: Option<Vec<usize>>,
}

impl KeypointLayout {
    /// A checked layout.
    pub fn new(kpt_shape: [usize; 2], flip_idx: Option<Vec<usize>>) -> Result<Self> {
        let layout = KeypointLayout { kpt_shape, flip_idx };
        layout.check()?;
        Ok(layout)
    }

    /// The 17 COCO person keypoints with visibility flags.
    pub fn coco() -> Self {
        KeypointLayout { kpt_shape: [17, 3], flip_idx: Some(COCO_FLIP_IDX.to_vec()) }
    }

    /// Fails with [`DataError::Config`] unless the shape is supported and `flip_idx` pairs up all keypoints.
    pub fn check(&self) -> Result<()> {
        let [k, dims] = self.kpt_shape;
        if !(1..=MAX_KEYPOINTS).contains(&k) || !(2..=3).contains(&dims) {
            bail_cfg!("kpt_shape must be [K, 2] or [K, 3] with 1 <= K <= {MAX_KEYPOINTS}, got [{k}, {dims}]");
        }
        if let Some(flip) = &self.flip_idx {
            if flip.len() != k {
                bail_cfg!("flip_idx has {} entries for {k} keypoints", flip.len());
            }
            // Mirroring twice gives the original image, so every pair must point at each other.
            if let Some(i) = (0..k).find(|&i| flip.get(flip[i]) != Some(&i)) {
                bail_cfg!("flip_idx[{i}] = {} does not point back: left and right must swap", flip[i]);
            }
        }
        Ok(())
    }

    /// Keypoints per object.
    pub fn num_keypoints(&self) -> usize {
        self.kpt_shape[0]
    }

    /// Whether labels have a visibility flag.
    pub fn has_visibility(&self) -> bool {
        self.kpt_shape[1] == 3
    }
}

/// COCO's visibility flag of a labelled keypoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Visibility {
    /// Not labelled (0). Its position means nothing.
    #[default]
    Unlabeled = 0,
    /// Labelled but hidden (1).
    Hidden = 1,
    /// Labelled and visible (2).
    Visible = 2,
}

/// A labelled keypoint, normalised to the image.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KeypointLabel {
    /// Horizontal position in `0..=1`; 0 when unlabelled.
    pub x: f32,
    /// Vertical position in `0..=1`; 0 when unlabelled.
    pub y: f32,
    /// Whether the keypoint is labelled, and visible.
    pub visibility: Visibility,
}

impl KeypointLabel {
    /// A labelled keypoint.
    pub fn new(x: f32, y: f32, visibility: Visibility) -> Self {
        if visibility == Visibility::Unlabeled { Self::default() } else { KeypointLabel { x, y, visibility } }
    }

    /// Whether the position means something (visibility above 0).
    pub fn is_labeled(&self) -> bool {
        self.visibility != Visibility::Unlabeled
    }
}

/// The box and keypoints of one object.
#[derive(Clone, Debug, PartialEq)]
pub struct PoseLabel {
    /// The object's box, normalised to the image.
    pub bbox: BBox,
    /// One entry per keypoint of the layout.
    pub keypoints: Vec<KeypointLabel>,
    /// Whether the label format has a visibility flag, so that lines are written the way they were read.
    has_visibility: bool,
}

impl PoseLabel {
    /// A label for a dataset with this layout.
    ///
    /// # Panics
    /// If the number of keypoints is not the layout's.
    pub fn new(bbox: BBox, keypoints: Vec<KeypointLabel>, layout: &KeypointLayout) -> Self {
        assert_eq!(keypoints.len(), layout.num_keypoints(), "keypoints of another layout");
        PoseLabel { bbox, keypoints, has_visibility: layout.has_visibility() }
    }
}

impl TaskLabel for PoseLabel {
    type Layout = KeypointLayout;

    fn class(&self) -> u32 {
        self.bbox.class
    }
    fn bbox(&self) -> BBox {
        self.bbox
    }
    fn can_flip(layout: &KeypointLayout) -> bool {
        layout.flip_idx.is_some()
    }
    fn flip_horizontal(&mut self, layout: &KeypointLayout) -> Result<()> {
        // The fields are public, so a layout may not have been checked yet.
        layout.check()?;
        let Some(flip) = layout.flip_idx.as_ref().filter(|f| f.len() == self.keypoints.len()) else {
            bail_cfg!("cannot mirror {} keypoints without a flip_idx for them", self.keypoints.len());
        };
        let mirrored = |&from: &usize| {
            let k = &self.keypoints[from];
            KeypointLabel::new(1.0 - k.x, k.y, k.visibility)
        };
        self.keypoints = flip.iter().map(mirrored).collect();
        self.bbox.cx = 1.0 - self.bbox.cx;
        Ok(())
    }
    fn letterbox(&mut self, lb: &Letterbox) {
        self.bbox = lb.map_box(&self.bbox);
        let map = |v: f32, axis: usize| {
            (v * lb.orig[axis] as f32 * lb.ratio[axis] + lb.pad[axis]) / lb.out[axis] as f32
        };
        for k in self.keypoints.iter_mut().filter(|k| k.is_labeled()) {
            (k.x, k.y) = (map(k.x, 0), map(k.y, 1));
        }
    }
    fn write_line(&self, out: &mut String) {
        let b = &self.bbox;
        let _ = write!(out, "{} {} {} {} {}", b.class, b.cx, b.cy, b.w, b.h);
        for k in &self.keypoints {
            let _ = write!(out, " {} {}", k.x, k.y);
            if self.has_visibility {
                let _ = write!(out, " {}", k.visibility as u8);
            }
        }
    }
}

fn parse_line(
    line: &str,
    num_classes: Option<usize>,
    layout: &KeypointLayout,
) -> Result<TaskLine<PoseLabel>, String> {
    let [k, dims] = layout.kpt_shape;
    let mut tokens = line.split_ascii_whitespace();
    let (count, want) = (tokens.clone().count(), 5 + k * dims);
    if count != want {
        return Err(format!(
            "expected {want} values (class cx cy w h and {k} x {dims} keypoints), got {count}"
        ));
    }
    let mut next = || tokens.next().expect("the tokens were counted");
    let class = task::parse_class(next(), num_classes)?;
    let [cx, cy, w, h] = [next(), next(), next(), next()].map(task::parse_number);
    let (cx, cy, w, h) = (cx?, cy?, w?, h?);
    if w < 0.0 || h < 0.0 {
        return Err(format!("negative box size (w={w}, h={h})"));
    }
    let mut bbox = BBox::new(class, cx, cy, w, h);
    let corners = bbox.xyxy();
    let outside = |slack: f32| corners.iter().any(|v| !(-slack..=1.0 + slack).contains(v));
    if outside(task::COORD_TOLERANCE) {
        return Err("box is outside [0, 1]: labels must be normalised".into());
    }
    let mut clipped = outside(1e-5);
    if clipped {
        bbox = bbox.clipped();
    }
    let mut keypoints = Vec::with_capacity(k);
    for _ in 0..k {
        let (x, y) = (next(), next());
        let visibility = if dims == 3 {
            match task::parse_number(next())? {
                0.0 => Visibility::Unlabeled,
                1.0 => Visibility::Hidden,
                2.0 => Visibility::Visible,
                v => return Err(format!("keypoint visibility must be 0, 1 or 2, got {v}")),
            }
        } else if task::parse_number(x)? == 0.0 && task::parse_number(y)? == 0.0 {
            // Without a flag, exporters write a missing keypoint as the origin.
            Visibility::Unlabeled
        } else {
            Visibility::Visible
        };
        if visibility == Visibility::Unlabeled {
            // Unused, but still has to be a number.
            task::parse_number(x)?;
            task::parse_number(y)?;
            keypoints.push(KeypointLabel::default());
            continue;
        }
        let ((x, moved_x), (y, moved_y)) = (task::parse_coord(x)?, task::parse_coord(y)?);
        clipped |= moved_x || moved_y;
        keypoints.push(KeypointLabel { x, y, visibility });
    }
    if bbox.w <= 0.0 || bbox.h <= 0.0 {
        return Ok(TaskLine::Empty);
    }
    Ok(TaskLine::Label { label: PoseLabel::new(bbox, keypoints, layout), clipped })
}

/// Parses the text of a YOLO pose label file into its labels and warnings. A malformed line fails with its 1-based
/// number and what is wrong with it, and a layout that is not supported as line 0.
pub fn parse_pose_labels(
    text: &str,
    num_classes: Option<usize>,
    layout: &KeypointLayout,
) -> Result<(Vec<PoseLabel>, Vec<String>), (usize, String)> {
    layout.check().map_err(|e| (0, e.to_string()))?;
    task::parse_text(text, |line| parse_line(line, num_classes, layout))
}

fn layout_from_yaml(yaml: &serde_yaml::Value, shown: &str) -> Result<KeypointLayout> {
    let list = |key: &str| -> Result<Option<Vec<usize>>> {
        match yaml.get(key) {
            None | Some(serde_yaml::Value::Null) => Ok(None),
            Some(v) => serde_yaml::from_value(v.clone())
                .map(Some)
                .map_err(|e| DataError::Format(format!("{shown}: `{key}` must be a list of integers: {e}"))),
        }
    };
    let Some(shape) = list("kpt_shape")? else {
        return Err(DataError::Format(format!(
            "{shown}: a pose dataset needs `kpt_shape: [keypoints, 2 or 3]` in its data.yaml"
        )));
    };
    let shape: [usize; 2] = shape.try_into().map_err(|s: Vec<usize>| {
        DataError::Format(format!("{shown}: `kpt_shape` must have two values, got {}", s.len()))
    })?;
    KeypointLayout::new(shape, list("flip_idx")?.filter(|f| !f.is_empty()))
        .map_err(|e| DataError::Format(format!("{shown}: {e}")))
}

/// Opens a YOLO pose dataset: a `data.yaml` with `kpt_shape`, or the folder that holds it.
pub fn open_pose(path: impl AsRef<Path>) -> Result<LoadedPose> {
    task::open_task(path.as_ref(), layout_from_yaml, parse_line)
}

#[cfg(test)]
mod tests {
    use super::super::task::{TaskLoaderConfig, epoch_batches};
    use super::*;
    use crate::image::{Image, ImageFormat, write_image};
    use folo_test_support::TestDir;

    fn layout(dims: usize) -> KeypointLayout {
        KeypointLayout::new([3, dims], Some(vec![0, 2, 1])).unwrap()
    }

    #[test]
    fn layouts_are_checked() {
        assert!(KeypointLayout::coco().check().is_ok());
        for (shape, flip, part) in [
            ([0, 3], None, "kpt_shape"),
            ([3, 4], None, "kpt_shape"),
            ([MAX_KEYPOINTS + 1, 2], None, "kpt_shape"),
            ([3, 3], Some(vec![0, 1]), "2 entries"),
            ([3, 3], Some(vec![1, 2, 0]), "point back"),
            ([3, 3], Some(vec![0, 1, 3]), "point back"),
        ] {
            let e = KeypointLayout::new(shape, flip).unwrap_err().to_string();
            assert!(e.contains(part), "{shape:?}: {e}");
        }
        let json = serde_json::to_string(&KeypointLayout::new([4, 2], None).unwrap()).unwrap();
        assert_eq!(json, r#"{"kpt_shape":[4,2]}"#);
        assert_eq!(serde_json::from_str::<KeypointLayout>(&json).unwrap().flip_idx, None);
    }

    #[test]
    fn lines_parse_with_and_without_visibility() {
        let text =
            "1 0.5 0.5 0.4 0.6 0.4 0.3 2 0 0 0 0.6 1.004 1\n1 0.5 0.5 0.4 0.6 0.4 0.3 2 7 -3 0 0.6 1.004 1\n";
        let (labels, warnings) = parse_pose_labels(text, Some(2), &layout(3)).unwrap();
        // The second line differs only in the position of an unlabelled point, so it is a duplicate.
        assert_eq!((labels.len(), warnings.len()), (1, 2), "{warnings:?}");
        let want = [
            KeypointLabel::new(0.4, 0.3, Visibility::Visible),
            KeypointLabel::default(),
            KeypointLabel::new(0.6, 1.0, Visibility::Hidden),
        ];
        assert_eq!(labels[0].keypoints, want);
        assert_eq!(labels[0].bbox, BBox::new(1, 0.5, 0.5, 0.4, 0.6));

        let two = "0 0.5 0.5 0.4 0.6 0.4 0.3 0 0 0.6 0.7\n0 0.5 0.5 0 0.6 0.4 0.3 0 0 0.6 0.7";
        let (flat, warnings) = parse_pose_labels(two, None, &layout(2)).unwrap();
        assert_eq!((flat.len(), warnings.len()), (1, 1), "{warnings:?}");
        let flags: Vec<u8> = flat[0].keypoints.iter().map(|k| k.visibility as u8).collect();
        assert_eq!(flags, [2, 0, 2]);
        for (labels, layout) in [(&labels, layout(3)), (&flat, layout(2))] {
            let mut line = String::new();
            labels[0].write_line(&mut line);
            assert_eq!(&parse_pose_labels(&line, None, &layout).unwrap().0, labels, "{line}");
        }

        for (line, part) in [
            ("0 0.5 0.5 0.4 0.6 0.4 0.3 2", "expected 14 values"),
            ("0 0.5 0.5 0.4 0.6 0.4 0.3 3 0 0 0 0 0 0", "visibility"),
            ("0 0.5 0.5 0.4 0.6 4 3 2 0 0 0 0 0 0", "normalised"),
            ("0 0.5 0.5 0.4 0.6 0 0 0 x 0 0 0 0 0", "not a finite number"),
            ("0 0.5 0.5 -0.4 0.6 0 0 0 0 0 0 0 0 0", "negative box size"),
            ("0 0.9 0.5 0.4 0.6 0 0 0 0 0 0 0 0 0", "outside"),
            ("9 0.5 0.5 0.4 0.6 0 0 0 0 0 0 0 0 0", "out of range"),
        ] {
            let e = parse_pose_labels(line, Some(2), &layout(3)).unwrap_err();
            assert!(e.0 == 1 && e.1.contains(part), "{line}: {e:?}");
        }
        let one_value = KeypointLayout { kpt_shape: [1, 1], flip_idx: None };
        let e = parse_pose_labels("0 0.5 0.5 1 1 0.5", Some(1), &one_value).unwrap_err();
        assert!(e.0 == 0 && e.1.contains("kpt_shape"), "{e:?}");
    }

    #[test]
    fn mirroring_swaps_left_and_right_and_undoes_itself() {
        let points = vec![
            KeypointLabel::new(0.5, 0.1, Visibility::Visible),
            KeypointLabel::new(0.25, 0.5, Visibility::Hidden),
            KeypointLabel::default(),
        ];
        let label = PoseLabel::new(BBox::new(0, 0.375, 0.5, 0.25, 0.5), points, &layout(3));
        let mut flipped = label.clone();
        flipped.flip_horizontal(&layout(3)).unwrap();
        assert_eq!(flipped.bbox.cx, 0.625);
        assert_eq!(flipped.keypoints[1], KeypointLabel::default());
        assert_eq!(flipped.keypoints[2], KeypointLabel::new(0.75, 0.5, Visibility::Hidden));
        flipped.flip_horizontal(&layout(3)).unwrap();
        assert_eq!(flipped, label);

        let no_flip = KeypointLayout::new([3, 3], None).unwrap();
        let mut sample = PoseSample { image: Image::new(4, 2, [7; 3]), labels: vec![label.clone()] };
        assert!(sample.flip_horizontal(&no_flip).is_err() && sample.labels[0] == label);
        assert!(flipped.flip_horizontal(&no_flip).is_err());
        // A layout for other keypoints, and ones whose fields were set without a check: an index out of range, one
        // keypoint used twice, and too few entries.
        let unchecked =
            |k: usize, flip: &[usize]| KeypointLayout { kpt_shape: [k, 3], flip_idx: Some(flip.to_vec()) };
        let broken = [unchecked(3, &[0, 2, 3]), unchecked(3, &[0, 1, 1]), unchecked(4, &[0, 2, 1])];
        let mut image = Image::new(4, 2, [7; 3]);
        image.data[0] = 200;
        for layout in broken.into_iter().chain([KeypointLayout::coco()]) {
            let mut sample = PoseSample { image: image.clone(), labels: vec![label.clone()] };
            assert!(sample.flip_horizontal(&layout).is_err(), "{layout:?}");
            assert!(sample.image.data == image.data && sample.labels[0] == label);
            let mut alone = label.clone();
            assert!(alone.flip_horizontal(&layout).is_err() && alone == label);
        }
    }

    #[test]
    fn letterboxing_moves_labelled_points_only() {
        let points = vec![
            KeypointLabel::new(0.5, 0.0, Visibility::Visible),
            KeypointLabel::default(),
            KeypointLabel::new(1.0, 1.0, Visibility::Hidden),
        ];
        let mut label = PoseLabel::new(BBox::new(0, 0.5, 0.5, 1.0, 1.0), points, &layout(3));
        label.letterbox(&Letterbox::compute(200, 100, 64, 64, &Default::default()));
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;
        assert!(close(label.bbox.h, 0.5) && close(label.bbox.w, 1.0) && close(label.bbox.cy, 0.5));
        assert!(close(label.keypoints[0].x, 0.5) && close(label.keypoints[0].y, 0.25));
        assert_eq!(label.keypoints[1], KeypointLabel::default());
        assert!(close(label.keypoints[2].x, 1.0) && close(label.keypoints[2].y, 0.75));
    }

    #[test]
    fn a_dataset_needs_a_layout_and_mirrors_only_with_flip_idx() {
        let dir = TestDir::new("pose-open");
        for kind in ["images", "labels"] {
            std::fs::create_dir_all(dir.join(kind).join("val")).unwrap();
        }
        write_image(&Image::new(8, 8, [50; 3]), &dir.join("images/val/a.png"), ImageFormat::Png).unwrap();
        std::fs::write(dir.join("labels/val/a.txt"), "0 0.5 0.5 0.4 0.4 0.4 0.5 2 0.6 0.5 2\n").unwrap();
        let open = |extra: &str| {
            let yaml = format!("val: images/val\nnames: {{0: person}}\n{extra}\n");
            std::fs::write(dir.join("data.yaml"), yaml).unwrap();
            open_pose(dir.path())
        };
        for (extra, part) in [
            ("", "needs `kpt_shape"),
            ("kpt_shape: [2]", "two values"),
            ("kpt_shape: two", "list of integers"),
            ("kpt_shape: [2, 3]\nflip_idx: [0]", "1 entries"),
        ] {
            let e = open(extra).unwrap_err().to_string();
            assert!(e.contains(part), "{extra}: {e}");
        }
        assert_eq!(open("kpt_shape: [3, 3]").unwrap().report.broken_labels(), 1);

        let cfg = TaskLoaderConfig { flip_lr: 1.0, imgsz: 32, ..TaskLoaderConfig::default() };
        // The points are at 0.4 and 0.6. Mirrored, they trade places, and with [1, 0] also names.
        for (flip_idx, x) in [("[1, 0]", 0.4), ("[0, 1]", 0.6), ("[]", 0.4)] {
            let ds = open(&format!("kpt_shape: [2, 3]\nflip_idx: {flip_idx}")).unwrap();
            assert_eq!(ds.layout.flip_idx.is_some(), flip_idx != "[]");
            let batch = epoch_batches(&ds.val, &cfg, 0).unwrap().next().unwrap().unwrap();
            assert!((batch.labels[0][0].keypoints[0].x - x).abs() < 1e-6, "{flip_idx}");
        }
    }
}
