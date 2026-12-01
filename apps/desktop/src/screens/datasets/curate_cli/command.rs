//! Pure command builder for `folo dataset` subcommands (`convert`, `split`, `filter`, `check`,
//! and `export --format coco`), verified against `crates/folo-cli/src/cli/dataset.rs` with
//! shell-safe quoting via `folo_api::json::quote_path`.

use crate::api::{Dataset, DatasetFormat, Label, Split};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DatasetCliMode {
    #[default]
    Convert,
    Split,
    Filter,
    DedupCheck,
    ExportCoco,
}

impl DatasetCliMode {
    pub const ALL: [Self; 5] = [Self::Convert, Self::Split, Self::Filter, Self::DedupCheck, Self::ExportCoco];

    pub fn label(self) -> &'static str {
        match self {
            Self::Convert => "Convert",
            Self::Split => "Split",
            Self::Filter => "Filter",
            Self::DedupCheck => "Dedup check",
            Self::ExportCoco => "Export COCO",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DatasetTargetFormat {
    #[default]
    Yolo,
    Coco,
    Voc,
}

impl DatasetTargetFormat {
    pub const ALL: [Self; 3] = [Self::Yolo, Self::Coco, Self::Voc];

    fn meta(self) -> (&'static str, &'static str) {
        match self {
            Self::Yolo => ("YOLO", "yolo"),
            Self::Coco => ("COCO", "coco"),
            Self::Voc => ("VOC", "voc"),
        }
    }
    pub fn label(self) -> &'static str {
        self.meta().0
    }
    pub fn cli_value(self) -> &'static str {
        self.meta().1
    }
    fn default_convert_target(fmt: DatasetFormat) -> Self {
        if fmt == DatasetFormat::Coco { Self::Yolo } else { Self::Coco }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CocoImageMode {
    #[default]
    Copy,
    Link,
    Reference,
}

impl CocoImageMode {
    pub const ALL: [Self; 3] = [Self::Copy, Self::Link, Self::Reference];

    fn meta(self) -> (&'static str, &'static str) {
        match self {
            Self::Copy => ("Copy images", "copy"),
            Self::Link => ("Hardlink", "link"),
            Self::Reference => ("Reference only", "reference"),
        }
    }
    pub fn label(self) -> &'static str {
        self.meta().0
    }
    pub fn cli_value(self) -> &'static str {
        self.meta().1
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum FilterClassMode {
    #[default]
    Include,
    Exclude,
}

pub const SPLIT_VAL_PRESETS: [&str; 3] = ["0.1", "0.2", "0.3"];
pub const SPLIT_TEST_PRESETS: [&str; 3] = ["0.0", "0.1", "0.2"];
pub const DHASH_PRESETS: [u32; 3] = [4, 6, 10];
const TINY_BOX_MIN_AREA: &str = "0.0025";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetCliState {
    pub dataset_id: Option<String>,
    pub mode: DatasetCliMode,
    pub convert_to: DatasetTargetFormat,
    pub split_val_idx: usize,
    pub split_test_idx: usize,
    pub split_to: Option<DatasetTargetFormat>,
    pub filter_split: Option<Split>,
    pub filter_drop_empty: bool,
    pub filter_drop_tiny: bool,
    pub filter_class_mode: FilterClassMode,
    pub filter_class: Option<u32>,
    pub filter_to: Option<DatasetTargetFormat>,
    pub check_perceptual: bool,
    pub check_dhash_idx: usize,
    pub check_fix_dry_run: bool,
    pub export_coco_split: Option<Split>,
    pub export_coco_images: CocoImageMode,
    pub export_coco_pretty: bool,
}

impl Default for DatasetCliState {
    fn default() -> Self {
        Self {
            dataset_id: None,
            mode: DatasetCliMode::Convert,
            convert_to: DatasetTargetFormat::Coco,
            split_val_idx: 1,
            split_test_idx: 0,
            split_to: None,
            filter_split: None,
            filter_drop_empty: false,
            filter_drop_tiny: false,
            filter_class_mode: FilterClassMode::Include,
            filter_class: None,
            filter_to: None,
            check_perceptual: true,
            check_dhash_idx: 1,
            check_fix_dry_run: true,
            export_coco_split: None,
            export_coco_images: CocoImageMode::Copy,
            export_coco_pretty: false,
        }
    }
}

pub fn split_image_count(ds: &Dataset, sp: Split) -> u64 {
    match sp {
        Split::Train => ds.splits.train,
        Split::Val => ds.splits.val,
        Split::Test => ds.splits.test,
    }
}

impl DatasetCliState {
    pub fn sync_dataset(&mut self, ds: &Dataset) {
        if self.export_coco_split.is_some_and(|sp| split_image_count(ds, sp) == 0) {
            self.export_coco_split = None;
        }
        if self.dataset_id.as_deref() == Some(ds.id.as_str()) {
            if self.filter_class.is_some_and(|c| (c as usize) >= ds.classes.len()) {
                self.filter_class = None;
            }
            return;
        }
        self.dataset_id = Some(ds.id.clone());
        self.filter_class = None;
        self.convert_to = DatasetTargetFormat::default_convert_target(ds.format);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltDatasetCli {
    pub command: String,
    pub hint: String,
    pub quote_note: Option<String>,
    pub copy_blocked: Option<&'static str>,
}

fn derive_output_dir(path: &str, suffix: &str) -> Option<String> {
    let trimmed = path.trim().trim_end_matches(['/', '\\']);
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let is_manifest = [".yaml", ".yml", ".json", ".xml"].iter().any(|e| lower.ends_with(e));
    let mut base = if is_manifest {
        trimmed
            .rsplit_once(['/', '\\'])
            .map(|(parent, _)| parent.trim_end_matches(['/', '\\']))
            .filter(|p| !p.is_empty())?
    } else {
        trimmed
    };
    if (lower.ends_with(".json") || lower.ends_with(".xml"))
        && let Some((parent, tail)) = base.rsplit_once(['/', '\\'])
        && tail.eq_ignore_ascii_case("annotations")
    {
        let parent = parent.trim_end_matches(['/', '\\']);
        if parent.is_empty() {
            return None;
        }
        base = parent;
    }
    if base.len() == 2 && base.as_bytes()[0].is_ascii_alphabetic() && base.as_bytes()[1] == b':' {
        return None;
    }
    Some(format!("{base}-{suffix}"))
}

fn quote_or_placeholder(raw: &str, ph: &str, notes: &mut Vec<String>) -> (String, bool) {
    if raw.trim().is_empty() {
        notes.push(format!("Replace {ph} with the dataset path."));
        return (ph.into(), true);
    }
    folo_api::json::quote_path(raw).map_or_else(
        || {
            notes.push(format!("Replace {ph} with this value, quoted for your shell: {raw}"));
            (ph.into(), true)
        },
        |q| (q, false),
    )
}

fn resolve_output_arg(path: &str, suffix: &str, notes: &mut Vec<String>) -> (String, bool) {
    if let Some(raw_out) = derive_output_dir(path, suffix) {
        quote_or_placeholder(&raw_out, "<output>", notes)
    } else {
        notes.push(format!("Replace <output-{suffix}> with a new or empty output folder path."));
        (format!("<output-{suffix}>"), true)
    }
}

const BLOCKED_PLACEHOLDER_REASON: &str =
    "Replace placeholder arguments with shell-quoted paths before running";
const BLOCKED_COMMA_CLASS_REASON: &str =
    "Selected class contains a comma, which `folo dataset filter` splits into multiple names";

fn cli_source_format(fmt: DatasetFormat) -> Option<&'static str> {
    match fmt {
        DatasetFormat::Auto => None,
        DatasetFormat::Yolo => Some("yolo"),
        DatasetFormat::Coco => Some("coco"),
    }
}

fn split_cli_value(sp: Split) -> &'static str {
    match sp {
        Split::Train => "train",
        Split::Val => "val",
        Split::Test => "test",
    }
}

fn push_opt(parts: &mut Vec<String>, flag: &str, val: Option<&str>) {
    if let Some(v) = val {
        parts.extend([flag.into(), v.into()]);
    }
}

fn push_flag(parts: &mut Vec<String>, cond: bool, flag: &str) {
    if cond {
        parts.push(flag.into());
    }
}

/// Builds a verified, shell-safe `folo dataset` CLI command matching `crates/folo-cli/src/cli/dataset.rs`.
pub fn build_dataset_cli(ds: &Dataset, state: &DatasetCliState) -> BuiltDatasetCli {
    let mut notes = Vec::new();
    let (input_arg, mut needs_replace) = quote_or_placeholder(&ds.path, "<dataset>", &mut notes);
    let src_fmt = cli_source_format(ds.format);
    let mut has_comma = false;
    let mut parts: Vec<String> = Vec::new();
    let out_arg = |suffix: &str, notes: &mut Vec<String>, needs_replace: &mut bool| {
        let (arg, ph) = resolve_output_arg(&ds.path, suffix, notes);
        *needs_replace |= ph;
        arg
    };

    let hint = match state.mode {
        DatasetCliMode::Convert => {
            let out = out_arg(state.convert_to.cli_value(), &mut notes, &mut needs_replace);
            parts.extend(["folo dataset convert".into(), input_arg, out]);
            push_opt(&mut parts, "--from", src_fmt);
            push_opt(&mut parts, "--to", Some(state.convert_to.cli_value()));
            format!(
                "Converts {} to {} (images are copied unchanged; output folder must be new or empty).",
                ds.format.label(),
                state.convert_to.label()
            )
        }
        DatasetCliMode::Split => {
            let val = SPLIT_VAL_PRESETS[state.split_val_idx.min(SPLIT_VAL_PRESETS.len() - 1)];
            let test = SPLIT_TEST_PRESETS[state.split_test_idx.min(SPLIT_TEST_PRESETS.len() - 1)];
            let out = out_arg("split", &mut notes, &mut needs_replace);
            parts.extend(["folo dataset split".into(), input_arg, "--out".into(), out]);
            push_opt(&mut parts, "--from", src_fmt);
            push_opt(&mut parts, "--val", Some(val));
            push_opt(&mut parts, "--test", (test != "0.0").then_some(test));
            push_opt(&mut parts, "--to", state.split_to.map(DatasetTargetFormat::cli_value));
            "Deterministic multi-label stratified re-split (preserves rare-class balance across train / val / test).".into()
        }
        DatasetCliMode::Filter => {
            let out = out_arg("filtered", &mut notes, &mut needs_replace);
            parts.extend(["folo dataset filter".into(), input_arg, "--out".into(), out]);
            push_opt(&mut parts, "--from", src_fmt);
            push_opt(&mut parts, "--split", state.filter_split.map(split_cli_value));
            if let Some(ci) = state.filter_class
                && let Some(cname) = ds.classes.get(ci as usize)
            {
                let flag = match state.filter_class_mode {
                    FilterClassMode::Include => "--include-class",
                    FilterClassMode::Exclude => "--exclude-class",
                };
                if cname.contains(',') {
                    has_comma = true;
                    notes.insert(
                        0,
                        format!("Class `{cname}` contains a comma, which `folo dataset filter {flag}` splits as multiple names (`value_delimiter = ','`). Pick a different class."),
                    );
                    push_opt(&mut parts, flag, Some("<class>"));
                } else {
                    let (cls_arg, cls_ph) = quote_or_placeholder(cname, "<class>", &mut notes);
                    needs_replace |= cls_ph;
                    push_opt(&mut parts, flag, Some(&cls_arg));
                }
            }
            push_opt(&mut parts, "--min-box-area", state.filter_drop_tiny.then_some(TINY_BOX_MIN_AREA));
            push_flag(&mut parts, state.filter_drop_empty, "--drop-empty-images");
            push_opt(&mut parts, "--to", state.filter_to.map(DatasetTargetFormat::cli_value));
            "Writes a curated copy without modifying source files (`--min-box-area 0.0025` drops boxes smaller than 5% of the image side).".into()
        }
        DatasetCliMode::DedupCheck => {
            parts.extend(["folo dataset check".into(), input_arg]);
            push_opt(&mut parts, "--format", src_fmt);
            if state.check_perceptual {
                parts.push("--perceptual".into());
                let bits = DHASH_PRESETS[state.check_dhash_idx.min(DHASH_PRESETS.len() - 1)];
                if bits != 6 {
                    parts.extend(["--dhash-threshold".into(), bits.to_string()]);
                }
            }
            push_flag(&mut parts, state.check_fix_dry_run, "--fix-dry-run");
            if state.check_perceptual {
                "Checks exact duplicates, train/val split leakage, and 64-bit perceptual dHash near-duplicates (read-only)."
            } else {
                "Validates labels, corrupt images, exact duplicate files, and train/val split leakage (read-only)."
            }
            .into()
        }
        DatasetCliMode::ExportCoco => {
            let out = out_arg("coco-export", &mut notes, &mut needs_replace);
            parts.extend([
                "folo dataset export".into(),
                input_arg,
                "--out".into(),
                out,
                "--format".into(),
                "coco".into(),
            ]);
            push_opt(&mut parts, "--from", src_fmt);
            push_opt(
                &mut parts,
                "--split",
                state.export_coco_split.filter(|&sp| split_image_count(ds, sp) > 0).map(split_cli_value),
            );
            push_opt(&mut parts, "--images", Some(state.export_coco_images.cli_value()));
            push_flag(&mut parts, state.export_coco_pretty, "--pretty");
            match state.export_coco_images {
                CocoImageMode::Copy => "Exports COCO `annotations/instances_<split>.json` and copies images into a new or empty output folder.",
                CocoImageMode::Link => "Exports COCO `annotations/instances_<split>.json` and hardlinks images (falls back to copy across filesystems).",
                CocoImageMode::Reference => "Writes COCO `annotations/instances_<split>.json` referencing the original image paths without copying files.",
            }
            .into()
        }
    };

    let copy_blocked = has_comma
        .then_some(BLOCKED_COMMA_CLASS_REASON)
        .or_else(|| needs_replace.then_some(BLOCKED_PLACEHOLDER_REASON));
    BuiltDatasetCli {
        command: parts.join(" "),
        hint,
        quote_note: (!notes.is_empty()).then(|| notes.join(" ")),
        copy_blocked,
    }
}
