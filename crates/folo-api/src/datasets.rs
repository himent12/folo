//! Datasets (docs/API.md, *Datasets*): registered datasets, their statistics, images, boxes and issues.

use serde::{Deserialize, Serialize};

use crate::default_imgsz;

defaults! {
    fn default_synth_images() -> u64 = 1000;
    fn default_synth_classes() -> Vec<String> = vec!["circle".into(), "square".into(), "triangle".into()];
}

/// Every issue kind, in the order `folo dataset check` reports counts. Errors: `broken_label`, `class_overflow`,
/// `out_of_range_box`, `corrupt_image`, `missing_image`; warnings: `clipped_box`, `zero_size_box`,
/// `duplicate_label`, `duplicate_image`, `other`; info: `empty_image`.
pub const ISSUE_KINDS: [&str; 11] = [
    "broken_label",
    "class_overflow",
    "out_of_range_box",
    "clipped_box",
    "zero_size_box",
    "duplicate_label",
    "corrupt_image",
    "missing_image",
    "duplicate_image",
    "empty_image",
    "other",
];

api_enums! {
    /// Dataset format. `auto` is only valid in requests.
    #[serde(rename_all = "lowercase")]
    [Default]
    DatasetFormat {
        #[default] Auto => "Detect from the folder contents (requests only).",
        Yolo => "YOLO txt labels + `data.yaml`.",
        Coco => "COCO JSON.",
    }
    /// A dataset split.
    #[serde(rename_all = "lowercase")]
    [Hash]
    Split { Train => "Training split.", Val => "Validation split.", Test => "Test split." }
    /// How serious a [`DatasetIssue`] is (ordered most serious first).
    #[serde(rename_all = "lowercase")]
    [PartialOrd, Ord, Hash]
    IssueSeverity {
        Error => "The loader skips the image.",
        Warning => "Fixed up on load, or suspicious.",
        Info => "Not a problem (a background image).",
    }
}

enum_str!(Split [ALL] { Train => "train", Val => "val", Test => "test" });
enum_str!(IssueSeverity [ALL, parse] { Error => "error", Warning => "warning", Info => "info" });

api_structs! {
    /// `GET /api/datasets`.
    DatasetList { pub datasets: Vec<Dataset> => "Registered datasets, oldest first." }
    /// A registered dataset.
    Dataset {
        pub id: String => "Opaque id, e.g. `ds_8f2c`.",
        pub name: String => "Display name.",
        pub path: String => "Root folder on disk (`mock://<name>` in mock mode).",
        pub format: DatasetFormat => "On-disk format.",
        pub classes: Vec<String> => "Class names; a box's `class` indexes this list.",
        pub created: String => "RFC 3339 registration time.",
        pub splits: Splits => "Image count per split.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub stats: Option<DatasetStats> =>
            "Statistics; present on `GET /api/datasets/{id}`, omitted in lists.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub revision: Option<String> =>
            "Opaque; changes whenever the dataset's files do (a box moved in a label file too, which may leave `stats` as they were). Beside `stats` from servers that track it, else omitted.",
    }
    /// Image counts per split.
    [Copy, Default, Eq]
    Splits {
        pub train: u64 => "Training images.", pub val: u64 => "Validation images.", pub test: u64 => "Test images.",
    }
    /// Dataset statistics.
    DatasetStats {
        pub boxes: u64 => "Total boxes over all splits.",
        pub empty_images: u64 => "Images with no boxes.",
        pub broken_labels: u64 =>
            "Labels left out because they cannot be read. For YOLO one per label file with a line that cannot be parsed or is out of range, however many such lines it has, and its image is left out. For COCO one per image left out because annotations of it cannot be read (a bad `bbox` or category), however many it has, and one per category, image or annotation entry that cannot be read and per annotation file that is not COCO JSON (the entry or file is dropped, the other images are kept). Not a count of images. Each broken line or entry is an error in `/issues`.",
        pub class_counts: Vec<u64> => "Boxes per class, indexed like `classes`.",
        pub box_size_hist: Histogram => "Histogram of relative box size `sqrt(box_area / image_area)`.",
        pub boxes_per_image_hist: Histogram => "Histogram of boxes per image.",
    }
    /// A histogram: `counts[i]` counts values in `[edges[i], edges[i + 1])`; the last bin also takes values at or above its upper edge. `edges.len() == counts.len() + 1`.
    Histogram { pub edges: Vec<f64> => "Bin edges, ascending.", pub counts: Vec<u64> => "Counts per bin." }
    /// `POST /api/datasets`: register a folder on disk.
    RegisterDataset {
        #[serde(default, skip_serializing_if = "Option::is_none")] pub name: Option<String> => "Display name; defaults to a unique name based on the folder.",
        pub path: String => "Root folder.",
        #[serde(default)] pub format: DatasetFormat => "Format; `auto` detects it.",
    }
    /// `POST /api/datasets/synthetic`: generate a synthetic shapes dataset.
    SyntheticDataset {
        pub name: String => "Display name.",
        #[serde(default = "default_synth_images")] pub images: u64 => "Number of images (split 80 / 20 into train / val).",
        #[serde(default = "default_synth_classes")] pub classes: Vec<String> =>
            "Class names (1 to 8, distinct); `circle`, `square`, `triangle`, `star`, `ring`, `cross`, `hexagon` and `heart` get those shapes, other names the next shape no name has claimed.",
        #[serde(default = "default_imgsz")] pub imgsz: u32 => "Square image side in pixels.",
        #[serde(default)] pub seed: u64 => "RNG seed.",
    }
    /// `GET /api/datasets/{id}/images`.
    ImagePage {
        pub total: u64 => "Images matching the filter (before `offset` / `limit`).",
        pub images: Vec<ImageInfo> => "This page.",
    }
    /// Issue counts by severity and by kind (only kinds that occur), as `folo dataset check --json` reports them.
    [Default]
    IssueCounts {
        pub error: u64 => "Errors (the loader skips those images).",
        pub warning: u64 => "Warnings (fixed up on load, or suspicious).",
        pub info: u64 => "Infos (background images).",
        pub by_kind: std::collections::BTreeMap<String, u64> => "Issues per kind.",
    }
    /// One problem in a dataset; the same object as an entry of `folo dataset check --fix-dry-run --json`'s `issues`.
    DatasetIssue {
        pub kind: String => "One of [`ISSUE_KINDS`].",
        pub severity: IssueSeverity => "Severity of the kind.",
        pub file: String =>
            "The file it is in, relative to the dataset root with `/` separators (absolute outside it): a label file for label problems, else the image or the annotation JSON.",
        pub line: Option<u32> => "1-based line in `file` for label-line problems, else `null`.",
        pub message: String => "Human-readable details.",
        #[serde(default, skip_serializing_if = "Option::is_none")] pub fix: Option<String> =>
            "What a cleanup would do about it, e.g. `delete line 3` (absent for infos). FOLO never applies it.",
    }
    /// One dataset image with its ground-truth boxes.
    ImageInfo {
        pub id: String => "Opaque id, unique within the dataset.",
        pub file: String => "Path relative to the dataset root, e.g. `images/train/000042.jpg`.",
        pub split: Split => "Split.",
        pub width: u32 => "Width in pixels.", pub height: u32 => "Height in pixels.",
        pub boxes: Vec<BBox> => "Ground truth.",
    }
    /// A labelled box, pixel `xyxy`.
    [Copy]
    BBox {
        pub class: u32 => "Class index.",
        pub x1: f32 => "Left.", pub y1: f32 => "Top.", pub x2: f32 => "Right.", pub y2: f32 => "Bottom.",
    }
    /// A predicted box, pixel `xyxy`, with class name and confidence.
    ScoredBox {
        pub class: u32 => "Class index.", pub name: String => "Class name.", pub score: f32 => "Confidence in `0..=1`.",
        pub x1: f32 => "Left.", pub y1: f32 => "Top.", pub x2: f32 => "Right.", pub y2: f32 => "Bottom.",
    }
}

/// `GET /api/datasets/{id}/issues`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IssuePage {
    /// Issues matching the filter (before `offset` / `limit`).
    pub total: u64,
    /// This page.
    pub issues: Vec<DatasetIssue>,
    /// Every issue of the dataset counted by severity and by kind, whatever the filter (servers before these
    /// counts existed omit them; they then read as zero).
    #[serde(default)]
    pub counts: IssueCounts,
}

impl IssueCounts {
    /// Counts `issues`.
    pub fn of<'a>(issues: impl IntoIterator<Item = &'a DatasetIssue>) -> IssueCounts {
        let mut c = IssueCounts::default();
        for i in issues {
            match i.severity {
                IssueSeverity::Error => c.error += 1,
                IssueSeverity::Warning => c.warning += 1,
                IssueSeverity::Info => c.info += 1,
            }
            *c.by_kind.entry(i.kind.clone()).or_default() += 1;
        }
        c
    }
}
