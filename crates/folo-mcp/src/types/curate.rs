//! MCP schemas for validation error diagnostics (`val`) and dataset curation/export tools (`audit_dataset`,
//! `merge_datasets`, `filter_dataset`, `dataset_export`).

use std::collections::BTreeMap;

use folo_api::{DatasetFormat, Split, Splits, ValReport};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

macro_rules! mode_enums {
    ($($(#[$meta:meta])* $name:ident ($case:literal) { #[default] $def:ident $(, $var:ident)* $(,)? })*) => {
        $(
            $(#[$meta])*
            #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize, JsonSchema)]
            #[serde(rename_all = $case)]
            pub enum $name { #[default] $def, $($var,)* }
        )*
    };
}

mode_enums! {
    /// Class-name normalization mode for `merge_datasets` and `filter_dataset`.
    ClassNormalizeMode ("kebab-case") { #[default] Exact, CaseAndWhitespace }
    /// Split assignment mode for `merge_datasets`.
    MergeSplitMode ("kebab-case") { #[default] Preserve, PoolToTrain, Stratified }
    /// Filename collision handling for `merge_datasets`.
    MergeCollisionMode ("kebab-case") { #[default] PrefixOnCollision, AlwaysPrefix }
    /// Output format for `dataset_export`.
    DatasetExportFormat ("lowercase") { #[default] Coco }
    /// How `dataset_export` handles image files in the exported COCO dataset.
    DatasetExportImageMode ("lowercase") { #[default] Copy, Link, Reference }
}

dto_structs! {
    /// Aggregated per-image detection error breakdown from `val` with `diagnostics: true` or `worst`.
    ValDiagnosticsSummaryOut {
        num_truths: u64, num_preds: u64, tp: u64, fp: u64, fn_count: u64, localization_errors: u64,
        class_confusions: u64, duplicate_errors: u64, background_fp: u64, mean_f1: f32, mean_tp_iou: f32,
    }
    /// Per-image detection error breakdown for one failing validation image.
    ImageDiagnosticsOut {
        image_index: u64, @opt image_id: Option<String>, num_truths: u32, num_preds: u32, tp: u32, fp: u32,
        fn_count: u32, localization_errors: u32, class_confusions: u32, duplicate_errors: u32,
        background_fp: u32, f1: f32, mean_tp_iou: f32,
    }
    /// Optional per-image error diagnosis payload attached to `val`.
    ValDiagnosticsOut {
        conf: f32, tp_iou: f32, bg_iou: f32, images_diagnosed: u64, failing_images: u64,
        summary: ValDiagnosticsSummaryOut, worst_images: Vec<ImageDiagnosticsOut>,
    }
    /// Calibrated global F1 operating point returned by `val`.
    OperatingPointOut { best_conf: f32, best_f1: f32, precision: f32, recall: f32 }
    /// Calibrated per-class F1 operating point returned by `val`.
    ClassThresholdOut { class: u32, best_conf: f32, best_f1: f32, precision: f32, recall: f32, truths: u64, preds: u64 }
    /// Calibrated global and per-class F1 thresholds returned by `val`.
    ThresholdCalibrationOut { global: OperatingPointOut, per_class: Vec<ClassThresholdOut>, macro_f1: f32 }
    /// `val` tool result: [`ValReport`] plus optional per-image `diagnostics` and calibrated `thresholds`.
    ValToolResult {
        #[serde(flatten)] report: ValReport, @opt diagnostics: Option<ValDiagnosticsOut>, @opt thresholds: Option<ThresholdCalibrationOut>,
    }
    /// `audit_dataset` result.
    AuditDatasetResult {
        dataset_id: String, images: usize, exact_duplicate_groups: usize, exact_leakage_groups: usize,
        perceptual_enabled: bool, @opt dhash_threshold: Option<u32>, near_duplicate_groups: usize,
        near_leakage_groups: usize, has_split_leakage: bool, exact_leakage_examples: Vec<Vec<String>>,
        near_leakage_examples: Vec<Vec<String>>, near_duplicate_examples: Vec<Vec<String>>,
    }
    /// `merge_datasets` result (bounded summary; call `get_dataset` for full statistics).
    MergeDatasetsResult {
        dataset_id: String, name: String, path: String, format: DatasetFormat, num_classes: usize,
        classes: Vec<String>, splits: Splits, boxes: usize, renamed_collisions: usize,
    }
    /// `filter_dataset` result (bounded summary; call `get_dataset` for full statistics).
    FilterDatasetResult {
        dataset_id: String, name: String, path: String, format: DatasetFormat, num_classes: usize,
        classes: Vec<String>, splits: Splits, source_images: usize, source_boxes: usize, kept_images: usize,
        kept_boxes: usize, dropped_images: usize, dropped_boxes: usize, @vec_def unmatched_classes: Vec<String>,
    }
    /// One exported split in `DatasetExportResult`.
    DatasetExportSplitSummary {
        split: Split, annotation_file: String, images: usize, annotations: usize,
        linked_images: usize, copied_images: usize, referenced_images: usize,
    }
    /// `dataset_export` result.
    DatasetExportResult {
        dataset_id: String, path: String, format: DatasetExportFormat, images: DatasetExportImageMode,
        categories: usize, splits: Splits, boxes: usize, exported_splits: Vec<DatasetExportSplitSummary>,
    }
}

use super::default_true;

mcp_args! {
    /// `audit_dataset`.
    AuditDatasetArgs {
        dataset_id: String => "Dataset id.",
        #[serde(default = "default_true")] perceptual: bool => "Enable 64-bit dHash perceptual near-duplicate and cross-split leakage detection (default true). Different images with the same background can match, so look at them before removing any.",
        #[serde(default)] #[schemars(range(min = 0, max = 64))] dhash_threshold: Option<u32> => "Maximum Hamming distance (0..=64) for perceptual near-duplicates (requires `perceptual: true`; default 6).",
        #[serde(default)] #[schemars(range(min = 1, max = 50))] max_groups: Option<usize> => "Maximum example groups returned per category (1..=50, default 20).",
    }
    /// `merge_datasets`.
    MergeDatasetsArgs {
        #[schemars(length(min = 2, max = 32))] dataset_ids: Vec<String> => "2 to 32 registered dataset ids to merge.",
        name: String => "Display name for the merged dataset.",
        #[serde(default)] normalize: ClassNormalizeMode => "Class-name normalization (`exact` or `case-and-whitespace`).",
        #[serde(default)] class_map: Option<BTreeMap<String, Option<String>>> => "Optional class map (`source -> target`, or `source -> null` to drop that class).",
        #[serde(default)] drop_unmapped: bool => "Drop boxes whose class is absent from `class_map`.",
        #[serde(default)] drop_empty_images: bool => "Drop images that become empty after dropping unmapped boxes.",
        #[serde(default)] splits: MergeSplitMode => "Split strategy (`preserve`, `pool-to-train`, or `stratified`).",
        #[serde(default)] val: Option<f64> => "Validation fraction for `splits: \"stratified\"` (0..=1, default 0.2).",
        #[serde(default)] test: Option<f64> => "Test fraction for `splits: \"stratified\"` (0..=1, default 0.0).",
        #[serde(default)] seed: Option<u64> => "Deterministic RNG seed for `splits: \"stratified\"`.",
        #[serde(default)] collisions: MergeCollisionMode => "Filename collision handling (`prefix-on-collision` or `always-prefix`).",
        #[serde(default)] source_prefixes: Option<Vec<String>> => "Optional per-source filename prefixes (same length as `dataset_ids`).",
    }
    /// `filter_dataset`.
    FilterDatasetArgs {
        dataset_id: String => "Source dataset id.",
        name: String => "Display name for the filtered dataset.",
        #[serde(default)] format: Option<DatasetFormat> => "Output format (`yolo` or `coco`; default `yolo`).",
        #[serde(default)] include_classes: Option<Vec<String>> => "Keep only boxes of these class names.",
        #[serde(default)] exclude_classes: Option<Vec<String>> => "Drop boxes of these class names.",
        #[serde(default)] normalize: ClassNormalizeMode => "Class-name normalization for matching (`exact` or `case-and-whitespace`).",
        #[serde(default = "default_true")] compact_classes: bool => "Compact surviving class ids to `0..K` (default true).",
        #[serde(default)] splits: Option<Vec<Split>> => "Keep only these splits (default: all).",
        #[serde(default)] min_box_area: Option<f32> => "Minimum normalized box area (`w * h` in `0..=1`).",
        #[serde(default)] max_box_area: Option<f32> => "Maximum normalized box area (`w * h` in `0..=1`).",
        #[serde(default)] min_box_width_px: Option<f32> => "Minimum box pixel width (`>= 0`).",
        #[serde(default)] min_box_height_px: Option<f32> => "Minimum box pixel height (`>= 0`).",
        #[serde(default)] max_box_width_px: Option<f32> => "Maximum box pixel width (`>= 0`).",
        #[serde(default)] max_box_height_px: Option<f32> => "Maximum box pixel height (`>= 0`).",
        #[serde(default)] #[schemars(range(min = 1))] min_width: Option<u32> => "Minimum image width in pixels (`>= 1`).",
        #[serde(default)] #[schemars(range(min = 1))] min_height: Option<u32> => "Minimum image height in pixels (`>= 1`).",
        #[serde(default)] #[schemars(range(min = 1))] max_width: Option<u32> => "Maximum image width in pixels (`>= 1`).",
        #[serde(default)] #[schemars(range(min = 1))] max_height: Option<u32> => "Maximum image height in pixels (`>= 1`).",
        #[serde(default)] drop_empty_images: bool => "Drop images that have zero surviving boxes.",
    }
    /// `dataset_export` arguments.
    #[derive(Clone)]
    #[serde(deny_unknown_fields)]
    DatasetExportArgs {
        dataset_id: String => "Registered source dataset id (`list_datasets`).",
        #[serde(default)] format: DatasetExportFormat => "Target export format (default `\"coco\"`).",
        #[serde(default)] out: Option<String> => "Optional destination folder (defaults to `<data_dir>/exports/<dataset>-coco`). Must not exist or be empty.",
        #[serde(default)] splits: Option<Vec<Split>> => "Optional subset of splits to export (`train`, `val`, `test`; omitted exports all present splits).",
        #[serde(default)] images: DatasetExportImageMode => "How images are materialized: `\"copy\"` (default), `\"link\"`, or `\"reference\"`.",
        #[serde(default)] pretty: bool => "Pretty-print COCO JSON files (default false, compact).",
        #[serde(default)] description: Option<String> => "Optional description stored in the COCO `info.description` field.",
    }
}
