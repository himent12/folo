//! `folo dataset` subcommands and arguments (`check`, `stats`, `synth`, `convert`, `split`, `merge`, `filter`,
//! `export`).

use std::path::PathBuf;

use super::SplitArg;
use super::bounds::{define_args, define_subcommands, define_value_enums};

define_subcommands! {
    /// `folo dataset`.
    pub enum DatasetCommand {
        Check(CheckArgs) => "Validate a dataset: broken labels, class-id overflow, out-of-range boxes, corrupt or missing images,\nduplicate images, train/val split leakage (plus optional perceptual `dHash` near-duplicates) and empty\nimages. Exits 1 when there are errors or warnings.",
        Stats(StatsArgs) => "Print dataset statistics (class counts, box sizes, boxes per image).",
        Synth(SynthArgs) => "Generate a synthetic shapes dataset (YOLO layout).",
        Convert(ConvertArgs) => "Convert a dataset between YOLO, COCO and Pascal VOC (images are copied unchanged).",
        Split(SplitArgs) => "Split a dataset into deterministic multi-label stratified train / val / optional test splits.",
        Merge(MergeArgs) => "Merge one or more datasets (any mix of YOLO, COCO, Pascal VOC) into a unified YOLO dataset with class\nunification/remapping, split policies, and collision-safe filenames.",
        Filter(FilterArgs) => "Filter a dataset by class whitelist/blacklist, split selection, box area/pixel size, image dimensions, and\noptional empty-image dropping.",
        Export(ExportDatasetArgs) => "Export a dataset (YOLO, COCO or Pascal VOC) to spec-compliant COCO instances JSON with selectable splits\nand copy / hard-link / reference image handling.",
    }
}

define_value_enums! {
    /// Dataset format on disk.
    pub enum FormatArg {
        Auto => "Detect from the files present.",
        Yolo => "YOLO txt labels (data.yaml, images/ + labels/).",
        Coco => "COCO instances JSON.",
        Voc => "Pascal VOC XML (Annotations/*.xml, JPEGImages/, optional ImageSets/Main/*.txt).",
    }
    /// Target format of `folo dataset convert`, `folo dataset split`, and `folo dataset filter`.
    pub enum TargetFormatArg {
        Yolo => "YOLO: images/<split>/, labels/<split>/*.txt and data.yaml.",
        Coco => "COCO: images/<split>/ and annotations/instances_<split>.json.",
        Voc => "Pascal VOC: JPEGImages/, Annotations/*.xml and ImageSets/Main/*.txt.",
    }
    /// How class names are matched during `folo dataset merge` and `folo dataset filter`.
    pub enum ClassNormalizeArg [Default] {
        #[default] Exact => "Exact string equality (case- and whitespace-sensitive).",
        #[value(name = "case-and-whitespace")] CaseAndWhitespace => "Trim outer whitespace, collapse internal whitespace runs, and compare lowercase.",
    }
    /// How splits from input datasets are combined during `folo dataset merge`.
    pub enum MergeSplitArg [Default] {
        #[default] Preserve => "Keep each image in its original split (`train` -> `train`, `val` -> `val`, `test` -> `test`).",
        #[value(name = "pool-to-train")] PoolToTrain => "Pool all images from every input split into `train`.",
        Stratified => "Pool all images and re-split them via deterministic multi-label stratification (`--val`, optional `--test`,\n`--seed`).",
    }
    /// How filename collisions are resolved during `folo dataset merge`.
    pub enum CollisionArg [Default] {
        #[default] #[value(name = "prefix-on-collision")] PrefixOnCollision => "Keep original filenames when unique within a split; prefix colliding stems with `<prefix>_`.",
        #[value(name = "always-prefix")] AlwaysPrefix => "Prefix every output image filename with its source dataset prefix (`<prefix>_<stem>.<ext>`).",
    }
    /// Issue severity, most serious first.
    pub enum SeverityArg [PartialOrd, Ord] {
        Error => "The loader skips the image.",
        #[value(alias = "warn")] Warning => "Fixed up on load, or suspicious.",
        Info => "Background images.",
    }
    /// Image encoding of `folo dataset synth`.
    pub enum SynthImageFormat { Jpeg => "JPEG, quality 90.", Png => "Lossless PNG." }
    /// Export format of `folo dataset export`.
    pub enum ExportDatasetFormatArg [Default] {
        #[default] Coco => "Spec-compliant COCO instances JSON (`annotations/instances_<split>.json`).",
    }
    /// How `folo dataset export --format coco` handles source images.
    pub enum CocoImageModeArg [Default] {
        #[default] Copy => "Copy images byte for byte into `<out>/images/<split>/` (default; self-contained).",
        Link => "Hard-link images into `<out>/images/<split>/`, falling back to a byte-for-byte copy across filesystems.",
        Reference => "Do not copy or link images; reference source images in place via relative paths from `<out>/annotations/`.",
    }
}
impl_enum_from!(FormatArg => folo_data::Format { Auto, Yolo, Coco, Voc });
impl_enum_from!(TargetFormatArg => folo_data::Format { Yolo, Coco, Voc });
impl_enum_from!(ClassNormalizeArg => folo_data::ClassNormalize { Exact, CaseAndWhitespace });
impl_enum_from!(CollisionArg => folo_data::CollisionPolicy { PrefixOnCollision, AlwaysPrefix });
impl_enum_from!(CocoImageModeArg => folo_data::convert::CocoImageMode { Copy, Link, Reference });

define_args! {
    /// `folo dataset check`.
    pub struct CheckArgs {
        @pos(path: PathBuf, "Dataset folder, data.yaml, COCO .json or Pascal VOC .xml."),
        @enum_def(format: FormatArg = FormatArg::Auto, "Format to read."),
        @flag(fix_dry_run, "Also show, for every issue, what a cleanup would change (nothing is modified)."),
        @arg(headers_only: bool, [long, conflicts_with_all = ["perceptual", "dhash_threshold"]], "Read only image headers instead of decoding every image (faster; misses truncated image data)."),
        @arg(perceptual: bool, [long, conflicts_with = "headers_only"], "Also run 64-bit perceptual difference-hash (`dHash`) near-duplicate and cross-split leakage detection\n(finds recompressed, resized and slightly brighter or darker copies; cropping can sharply reduce the matches).\nDifferent images with the same background can match too, so look before you remove any. Incompatible with\n--headers-only."),
        @arg(dhash_threshold: Option<u32>, [long, value_name = "BITS", conflicts_with = "headers_only"], "Maximum Hamming distance [0..=64] for perceptual `dHash` near-duplicate detection (implies `--perceptual`;\ndefault 6 with `--perceptual`). Incompatible with --headers-only."),
        @enum_opt(min_severity: SeverityArg, "List only issues at least this serious (`counts` always covers every issue) [default: warning in human\noutput, info in --json]."),
    }
    /// `folo dataset stats`.
    pub struct StatsArgs {
        @pos(path: PathBuf, "Dataset folder, data.yaml, COCO .json or Pascal VOC .xml."),
        @enum_def(format: FormatArg = FormatArg::Auto, "Format to read."),
    }
    /// `folo dataset synth`.
    pub struct SynthArgs {
        @pos(out_dir: PathBuf, "Output folder (created; must be empty if it exists)."),
        @def(images: u64 = 1000, "Number of images (train + val) [1..=1000000]."),
        @arg(classes: Vec<String>, [long, value_name = "NAMES", value_delimiter = ',', default_value = "circle,square,triangle"], "Comma-separated class names (at most 8). circle, square, triangle, star, ring, cross, hexagon and heart get\nthose shapes; other names take the next unused shape."),
        @def(imgsz: u32 = 640, "Image side in pixels [32..=8192] (the long side with --vary-aspect)."),
        @def(seed: u64 = 0, "RNG seed; the same seed gives the same dataset."),
        @def(val_frac: f32 = 0.2, "Fraction of images in the validation split [0..=1]."),
        @enum_def(image_format: SynthImageFormat = SynthImageFormat::Jpeg, "Image encoding."),
        @flag(vary_aspect, "Mix aspect ratios (1:1, 4:3, 3:4, 16:9, 3:2) instead of square images."),
    }
    /// `folo dataset convert`.
    pub struct ConvertArgs {
        @pos(input: PathBuf, "Dataset to read: a folder, data.yaml, COCO .json or Pascal VOC .xml."),
        @pos(output: PathBuf, "Output folder (created; must be empty if it exists)."),
        @arg(to: TargetFormatArg, [long, value_enum], "Target format."),
        @enum_def(from: FormatArg = FormatArg::Auto, "Format of the input."),
    }
    /// `folo dataset split`.
    pub struct SplitArgs {
        @pos(path: PathBuf, "Dataset to split: a folder (YOLO, COCO or Pascal VOC), data.yaml, COCO .json or Pascal VOC .xml."),
        @arg(out: PathBuf, [long, value_name = "DIR"], "Output folder (created; must be empty if it exists)."),
        @arg(val: f64, [long, value_name = "RATIO"], "Fraction of images assigned to `val` [0..=1] (train receives `1 - val - test`)."),
        @arg(test: f64, [long, value_name = "RATIO", default_value_t = 0.0], "Fraction of images assigned to `test` [0..=1]."),
        @def(seed: u64 = 0, "RNG seed for deterministic multi-label stratification."),
        @ds_from_to,
    }
    /// `folo dataset merge`.
    pub struct MergeArgs {
        @arg(inputs: Vec<PathBuf>, [required = true], "Input datasets to merge (one or more folders, data.yaml, COCO .json, or Pascal VOC .xml)."),
        @arg(out: PathBuf, [long, value_name = "DIR"], "Output YOLO dataset folder (created; must be empty if it exists)."),
        @enum_def(normalize: ClassNormalizeArg = ClassNormalizeArg::Exact, "How class names across datasets are matched and unified."),
        @arg(remap: Vec<String>, [long = "remap", value_name = "SRC=DST"], "Explicit class remap as `SOURCE=TARGET` (repeatable), e.g. `--remap automobile=car`."),
        @arg(drop_class: Vec<String>, [long = "drop-class", value_name = "NAME"], "Drop every box of this class name from all input datasets (repeatable)."),
        @flag(drop_unmapped, "Drop classes not listed in `--remap` instead of keeping them."),
        @flag(drop_empty_images, "Drop images that end up with zero boxes after class dropping."),
        @enum_def(splits: MergeSplitArg = MergeSplitArg::Preserve, "How splits from input datasets are combined."),
        @opt_vn(val: f64, "RATIO", "With --splits stratified: fraction of images assigned to `val` [0..=1]."),
        @opt_vn(test: f64, "RATIO", "With --splits stratified: fraction of images assigned to `test` [0..=1] [default: 0.0]."),
        @def(seed: u64 = 0, "With --splits stratified: RNG seed for deterministic stratification."),
        @enum_def(collisions: CollisionArg = CollisionArg::PrefixOnCollision, "How colliding image filenames are disambiguated."),
        @arg(prefix: Vec<String>, [long = "prefix", value_name = "TAG", value_delimiter = ','], "Optional per-dataset filename prefixes (comma-separated or repeatable; count must match inputs)."),
    }
    /// `folo dataset filter`.
    pub struct FilterArgs {
        @pos(path: PathBuf, "Dataset to filter: a folder (YOLO, COCO or Pascal VOC), data.yaml, COCO .json or Pascal VOC .xml."),
        @arg(out: PathBuf, [long, value_name = "DIR"], "Output dataset folder (created; must be empty if it exists)."),
        @ds_from_to,
        @arg(include_class: Vec<String>, [long = "include-class", value_name = "NAME", value_delimiter = ','], "Keep only boxes of these class names (whitelist; comma-separated or repeatable)."),
        @arg(exclude_class: Vec<String>, [long = "exclude-class", value_name = "NAME", value_delimiter = ','], "Drop boxes of these class names (blacklist, applied after --include-class; comma-separated or repeatable)."),
        @enum_def(normalize: ClassNormalizeArg = ClassNormalizeArg::Exact, "How class names in --include-class / --exclude-class are matched against the dataset's classes."),
        @flag(keep_all_classes, "Keep the full original class list and IDs instead of compacting to retained classes."),
        @arg(split: Vec<SplitArg>, [long = "split", value_enum, value_delimiter = ','], "Keep only these splits (`train`, `val`, `test`; comma-separated or repeatable)."),
        @minmax(min_box_area, max_box_area, "AREA", f32, "normalised box area `w * h` in [0..=1] (inclusive)"),
        @minmax(min_box_width, max_box_width, "PX", f32, "box width in pixels [>= 0] (inclusive)"),
        @minmax(min_box_height, max_box_height, "PX", f32, "box height in pixels [>= 0] (inclusive)"),
        @minmax(min_image_width, max_image_width, "PX", u32, "image width in pixels [>= 1] (inclusive)"),
        @minmax(min_image_height, max_image_height, "PX", u32, "image height in pixels [>= 1] (inclusive)"),
        @flag(drop_empty_images, "Remove images that have zero surviving boxes after filtering."),
    }
    /// `folo dataset export`.
    pub struct ExportDatasetArgs {
        @pos(path: PathBuf, "Dataset to export: a folder (YOLO, COCO or Pascal VOC), data.yaml, COCO .json or Pascal VOC .xml."),
        @arg(out: PathBuf, [long, value_name = "DIR"], "Output folder (created; must not exist or be empty)."),
        @enum_def(format: ExportDatasetFormatArg = ExportDatasetFormatArg::Coco, "Target export format (`coco`)."),
        @enum_def(from: FormatArg = FormatArg::Auto, "Format of the input dataset."),
        @arg(split: Vec<SplitArg>, [long = "split", value_enum, value_delimiter = ','], "Splits to export (`train`, `val`, `test`; comma-separated or repeatable; default: all non-empty splits)."),
        @enum_def(images: CocoImageModeArg = CocoImageModeArg::Copy, "How source images are materialized or referenced (`copy`, `link`, or `reference`)."),
        @flag(pretty, "Pretty-print the COCO instances JSON files instead of writing compact JSON."),
        @opt_vn(description: String, "TEXT", "Optional `info.description` written to each COCO JSON file."),
    }
}

#[cfg(test)]
mod tests {
    use clap::{CommandFactory, Parser};

    use crate::cli::{Cli, Command, DatasetCommand};

    #[test]
    fn dataset_synth_help_displays_comma_separated_classes_default() {
        let mut cmd = Cli::command();
        let synth = cmd.find_subcommand_mut("dataset").unwrap().find_subcommand_mut("synth").unwrap();
        let help = synth.render_long_help().to_string();
        assert!(
            help.contains("[default: circle,square,triangle]") && help.contains("Comma-separated"),
            "{help}"
        );

        for (argv, want) in [
            (&["folo", "dataset", "synth", "out"][..], &["circle", "square", "triangle"][..]),
            (&["folo", "dataset", "synth", "out", "--classes", "circle,square"], &["circle", "square"]),
        ] {
            let Command::Dataset(DatasetCommand::Synth(args)) = Cli::try_parse_from(argv).unwrap().command
            else {
                panic!("expected synth")
            };
            assert_eq!(args.classes, want);
        }
    }
}
