//! Dataset audit & curation tools: `audit_dataset` (exact + perceptual dHash leakage), `merge_datasets`, and
//! `filter_dataset`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use folo_api::{DatasetFormat, RegisterDataset, Split};
use folo_data::{
    AuditOptions, ClassNormalize, CollisionPolicy, DataError, FilterConfig, Format, IssueKind, LoadedDataset,
    MergeConfig, MergeSplitPolicy, OpenOptions, SplitConfig, convert, filter_dataset, open_with,
    write_merged,
};
use folo_server::Store as _;
use http::StatusCode;

use super::arguments::{check_name, check_unit};
use super::results::{MAX_NAME_CHARS, MAX_RESULT_BYTES, Output, out, short, summary_classes, trim_to_budget};
use crate::errors::{Error, invalid_arguments};
use crate::server::Inner;
use crate::types::*;

const MAX_AUDIT_GROUPS: usize = 50;
const DEFAULT_AUDIT_GROUPS: usize = 20;

pub(super) fn not_supported(msg: impl Into<String>, hint: impl Into<String>) -> Error {
    Error::new(StatusCode::NOT_IMPLEMENTED, "not_supported", msg).hint(hint)
}

fn to_class_normalize(m: ClassNormalizeMode) -> ClassNormalize {
    match m {
        ClassNormalizeMode::Exact => ClassNormalize::Exact,
        ClassNormalizeMode::CaseAndWhitespace => ClassNormalize::CaseAndWhitespace,
    }
}

pub(super) fn to_data_format(f: DatasetFormat) -> Format {
    match f {
        DatasetFormat::Auto => Format::Auto,
        DatasetFormat::Yolo => Format::Yolo,
        DatasetFormat::Coco => Format::Coco,
    }
}

pub(super) fn to_data_split(s: Split) -> folo_data::Split {
    match s {
        Split::Train => folo_data::Split::Train,
        Split::Val => folo_data::Split::Val,
        Split::Test => folo_data::Split::Test,
    }
}

fn normalize_key(name: &str, mode: ClassNormalize) -> String {
    match mode {
        ClassNormalize::Exact => name.to_string(),
        ClassNormalize::CaseAndWhitespace => {
            name.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
        }
    }
}

/// Validates `class_map` upfront under `normalize` before opening any input dataset.
fn validate_class_map(
    map: &BTreeMap<String, Option<String>>,
    normalize: ClassNormalize,
) -> Result<HashMap<String, Option<String>>, Error> {
    let mut seen: HashMap<String, Option<String>> = HashMap::with_capacity(map.len());
    let mut out_map: HashMap<String, Option<String>> = HashMap::with_capacity(map.len());
    for (src, dst) in map {
        if src.trim().is_empty() {
            return Err(invalid_arguments("class_map keys must not be empty"));
        }
        if dst.as_deref().is_some_and(|t| t.trim().is_empty()) {
            return Err(invalid_arguments(format!(
                "class_map target for `{src}` must not be empty (use null to drop a class)"
            )));
        }
        let norm_src = normalize_key(src, normalize);
        let norm_dst = dst.as_deref().map(|t| normalize_key(t, normalize));
        if let Some(prev) = seen.insert(norm_src, norm_dst.clone())
            && prev != norm_dst
        {
            return Err(invalid_arguments(format!(
                "class_map has conflicting targets for `{src}` under the selected normalization mode"
            )));
        }
        out_map.insert(src.clone(), dst.clone());
    }
    Ok(out_map)
}

/// Whether `path` is a confirmed COCO annotation location (explicitly passed input file, inside `annotations/` or
/// a split folder `train|val|valid|test/`, a split/annotations directory itself, or a root `instances*.json` /
/// `_annotations.coco.json`) as opposed to a root-level heuristic candidate like `coco_predictions.json` whose lack
/// of an `images` array is benign.
fn is_confirmed_coco_annotation(path: &Path, input: &Path, root: &Path) -> bool {
    let is_coco_dir =
        |p: &Path| ["annotations", "train", "val", "valid", "test"].iter().any(|s| p == root.join(s));
    if input.is_file() || is_coco_dir(path) || path.parent().is_some_and(is_coco_dir) {
        return true;
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    name.starts_with("instances") || name == "_annotations.coco.json"
}

/// Rejects datasets with corrupt or dangling COCO split manifests or unreadable/dangling VOC ImageSets split
/// files so curation never silently omits an entire split (mirroring `folo dataset convert/merge/filter`).
pub(super) fn check_unreadable_splits(ds: &LoadedDataset, input: &Path) -> Result<(), Error> {
    let mut bad: Vec<(PathBuf, String)> = ds
        .report
        .issues
        .iter()
        .filter(|i| match ds.format {
            Format::Coco => {
                i.kind == IssueKind::BrokenLabel
                    && (i.message.starts_with("invalid JSON:")
                        || (i.message == "no `images` array: not a COCO file"
                            && is_confirmed_coco_annotation(&i.path, input, &ds.root)))
            }
            Format::Voc => {
                i.kind == IssueKind::Other && i.message.starts_with("cannot read ImageSets split file:")
            }
            _ => false,
        })
        .map(|i| (i.path.clone(), i.message.clone()))
        .collect();
    match ds.format {
        Format::Coco if !input.is_file() => {
            bad.extend(
                folo_server::coco_dangling_annotation_links(&ds.root)
                    .into_iter()
                    .filter(|(p, _)| is_confirmed_coco_annotation(p, input, &ds.root)),
            );
        }
        Format::Voc => {
            if let Some(dir) = ["ImageSets/Main", "imagesets/main", "ImageSets/main", "imagesets/Main"]
                .iter()
                .map(|rel| ds.root.join(rel))
                .find(|d| d.is_dir())
            {
                for name in ["train.txt", "val.txt", "trainval.txt", "test.txt"] {
                    let p = dir.join(name);
                    if let Some(msg) = folo_server::dangling_link_message(&p) {
                        bad.push((p, msg));
                    }
                }
            }
        }
        _ => {}
    }
    if let Some((first_path, first_msg)) = bad.first() {
        let rel = folo_data::paths::relative_to(first_path, &ds.root);
        let mut msg = format!("{rel}: {first_msg}");
        if bad.len() > 1 {
            msg.push_str(&format!(" (+{} more unreadable split file(s))", bad.len() - 1));
        }
        return Err(Error::new(StatusCode::BAD_REQUEST, "invalid_dataset", msg).hint(
            "fix the corrupt annotation or split file and run `list_dataset_issues` to inspect all issues",
        ));
    }
    Ok(())
}

/// Opens a dataset with image verification and rejects corrupt/dangling COCO or VOC split files.
pub(super) fn open_checked(
    path: &Path,
    format: Format,
    map_err: fn(DataError) -> Error,
) -> Result<LoadedDataset, Error> {
    let ds = open_with(path, &OpenOptions { format, verify_images: true }).map_err(map_err)?;
    check_unreadable_splits(&ds, path)?;
    Ok(ds)
}

pub(super) fn slug(name: &str) -> String {
    let mut s = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c.to_ascii_lowercase());
        } else if !s.ends_with('-') && !s.is_empty() {
            s.push('-');
        }
        if s.len() >= 48 {
            break;
        }
    }
    let trimmed = s.trim_matches('-');
    if trimmed.is_empty() { "dataset".to_string() } else { trimmed.to_string() }
}

/// Picks and creates a fresh empty directory under `<root>/<stem>[-N]`, running `check_root` before and after
/// creating `root`.
pub(super) fn allocate_unique_dir(
    root: &Path,
    stem: &str,
    kind: &str,
    check_root: impl Fn(&Path) -> Result<(), Error>,
) -> Result<PathBuf, Error> {
    check_root(root)?;
    std::fs::create_dir_all(root)
        .map_err(|e| Error::internal(format!("creating {}: {e}", folo_api::json::path(root))))?;
    check_root(root)?;
    for n in 1u32..10_000 {
        let candidate = if n == 1 { root.join(stem) } else { root.join(format!("{stem}-{n}")) };
        match std::fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(Error::internal(format!("creating {}: {e}", folo_api::json::path(&candidate))));
            }
        }
    }
    Err(Error::internal(format!(
        "could not allocate a unique {kind}folder under {}",
        folo_api::json::path(root)
    )))
}

/// Allocates `<base>/datasets/<slug>[-N]`, runs `write` into it, and removes the folder if `write` fails.
fn write_to_new_dataset_dir<T>(
    base: &Path,
    name: &str,
    confine_policy: Option<&crate::paths::PathPolicy>,
    write: impl FnOnce(&Path) -> Result<T, DataError>,
) -> Result<(PathBuf, T), Error> {
    let out_dir = allocate_unique_dir(&base.join("datasets"), &slug(name), "", |r| {
        if let Some(paths) = confine_policy {
            paths.check_dir_inside(r)?;
        }
        Ok(())
    })?;
    let res = write(&out_dir).map_err(|e| {
        let _ = std::fs::remove_dir_all(&out_dir);
        data_error(e)
    })?;
    Ok((out_dir, res))
}

/// Maps a [`DataError`] to an MCP tool error.
pub(super) fn data_error(e: DataError) -> Error {
    match &e {
        DataError::Config(m) => {
            if m.contains("nothing to merge")
                || m.contains("only has test images")
                || m.contains("no readable images")
            {
                Error::new(StatusCode::BAD_REQUEST, "invalid_dataset", m.clone())
            } else {
                invalid_arguments(m.clone())
            }
        }
        DataError::Io { source, .. } if source.kind() == std::io::ErrorKind::PermissionDenied => {
            Error::new(StatusCode::FORBIDDEN, "path_outside_data_dir", e.to_string())
        }
        _ => Error::new(StatusCode::BAD_REQUEST, "invalid_dataset", e.to_string()),
    }
}

fn dataset_counts(ds: &LoadedDataset) -> (usize, usize) {
    [folo_data::Split::Train, folo_data::Split::Val, folo_data::Split::Test].into_iter().fold(
        (0, 0),
        |(imgs, boxes), split| {
            let e = ds.split(split).entries();
            (imgs + e.len(), boxes + e.iter().map(|x| x.boxes.len()).sum::<usize>())
        },
    )
}

fn remote_fs_err(msg: String) -> Error {
    not_supported(msg, "run `folo mcp` locally without --server, or run `folo dataset` on the server host")
}

/// Caps class-name list so curation summaries stay comfortably within [`MAX_RESULT_BYTES`].
fn bounded_classes(classes: &[String]) -> Vec<String> {
    summary_classes(classes).into_iter().map(|c| short(&c, MAX_NAME_CHARS)).collect()
}

impl Inner {
    /// Resolves a registered dataset's exact on-disk path (`ds.path`, matching `RealStore` and `models::eval`)
    /// for local disk tools (`audit_dataset`, `merge_datasets`, `filter_dataset`). Refuses mock procedural
    /// datasets and remote non-local proxies.
    pub(super) async fn resolve_local_dataset(
        &self,
        tool: &str,
        dataset_id: &str,
    ) -> Result<(folo_api::Dataset, PathBuf), Error> {
        if let Some(proxy) = &self.proxy
            && !crate::confine::is_local_url(proxy.base())
        {
            return Err(remote_fs_err(format!(
                "{tool} requires local filesystem access and is not available through remote server {}",
                proxy.base()
            )));
        }
        self.ensure_dataset(dataset_id).await?;
        let id = dataset_id.to_string();
        let ds = self.blocking(move |s| s.get_dataset(&id)).await?;
        if ds.path.starts_with("mock://") {
            return Err(not_supported(
                format!(
                    "{tool} requires on-disk files, but dataset '{}' is a procedural mock dataset",
                    ds.id
                ),
                "use a real dataset registered from disk (or `folo mcp` without --mock)",
            ));
        }
        let path = PathBuf::from(&ds.path);
        if self.confinement.active() {
            let (paths, check_path) = (self.paths.clone(), path.clone());
            tokio::task::spawn_blocking(move || paths.resolve(&check_path.to_string_lossy()))
                .await
                .map_err(super::join)??;
        }
        Ok((ds, path))
    }

    /// Resolves the root `data_dir` where local disk tools (`merge_datasets`, `filter_dataset`, `dataset_export`)
    /// write output. Refuses mock stores (embedded and proxied), remote non-local proxies, and (when
    /// `confine_subdir` is given) any `<root>/<subdir>` escaping `--confine`.
    pub(super) async fn local_write_root(
        &self,
        tool: &str,
        confine_subdir: Option<&'static str>,
    ) -> Result<PathBuf, Error> {
        let dir = match &self.proxy {
            None => {
                if self.blocking(|s| Ok(s.is_mock())).await? {
                    return Err(not_supported(
                        format!("{tool} writes dataset files and is not supported in --mock mode"),
                        "run `folo mcp` without --mock",
                    ));
                }
                self.opts.data_dir.clone()
            }
            Some(proxy) => {
                let (proxy, fallback, tool) = (proxy.clone(), self.paths.data_dir.clone(), tool.to_string());
                tokio::task::spawn_blocking(move || -> Result<PathBuf, Error> {
                    if !crate::confine::is_local_url(proxy.base()) {
                        return Err(remote_fs_err(format!(
                            "{tool} is not available through remote server {}",
                            proxy.base()
                        )));
                    }
                    if proxy.is_mock() {
                        return Err(not_supported(
                            format!(
                                "{tool} writes dataset files and is not supported against a --mock server"
                            ),
                            "run against a real `folo serve` (without --mock) or embedded `folo mcp`",
                        ));
                    }
                    Ok(proxy.remote_data_dir()?.map(PathBuf::from).unwrap_or(fallback))
                })
                .await
                .map_err(super::join)??
            }
        };
        if self.confinement.active()
            && let Some(sub) = confine_subdir
        {
            let (paths, target) = (self.paths.clone(), dir.join(sub));
            tokio::task::spawn_blocking(move || paths.check_dir_inside(&target))
                .await
                .map_err(super::join)??;
        }
        Ok(dir)
    }

    /// Registers a newly written dataset folder. Only removes `out_dir` when registration definitely did not
    /// commit (embedded error or definitive 4xx proxy rejection) or when rollback unregistration succeeded;
    /// uncertain proxy transport/5xx errors or failed rollbacks preserve the files on disk.
    async fn register_written_dataset(
        &self,
        name: String,
        out_dir: PathBuf,
        format: DatasetFormat,
    ) -> Result<folo_api::Dataset, Error> {
        let req = RegisterDataset { name: Some(name), path: folo_api::json::path(&out_dir), format };
        let (dataset, rollback) = match self.blocking(move |s| s.register_dataset_tracked(req)).await {
            Ok(pair) => pair,
            Err(e) => {
                if self.proxy.is_none() || (e.body.code != "server_unreachable" && e.status.is_client_error())
                {
                    let _ = std::fs::remove_dir_all(&out_dir);
                }
                return Err(e);
            }
        };
        if let Err(e) = self.ensure_dataset(&dataset.id).await {
            // Only roll back and remove files when we own a fresh registration token; if the store reused an
            // existing registration (`rollback == None`), never delete someone else's registration or files.
            if let Some(token) = rollback {
                let id = dataset.id.clone();
                if self.blocking(move |s| s.delete_dataset_if_unused(&id, &token)).await.is_ok() {
                    self.confinement.forget(&dataset.id);
                    let _ = std::fs::remove_dir_all(&out_dir);
                }
            }
            return Err(e);
        }
        Ok(dataset)
    }

    pub(super) async fn audit_dataset(&self, a: AuditDatasetArgs) -> Result<Output, Error> {
        if !a.perceptual && a.dhash_threshold.is_some() {
            return Err(invalid_arguments("dhash_threshold requires `perceptual: true`"));
        }
        if let Some(t) = a.dhash_threshold
            && t > 64
        {
            return Err(invalid_arguments(format!("dhash_threshold must be in 0..=64, got {t}")));
        }
        let max_groups = a.max_groups.unwrap_or(DEFAULT_AUDIT_GROUPS);
        if !(1..=MAX_AUDIT_GROUPS).contains(&max_groups) {
            return Err(invalid_arguments(format!(
                "max_groups must be in 1..={MAX_AUDIT_GROUPS}, got {max_groups}"
            )));
        }
        let (ds, path) = self.resolve_local_dataset("audit_dataset", &a.dataset_id).await?;
        let threshold = a.perceptual.then(|| a.dhash_threshold.unwrap_or(folo_data::DEFAULT_DHASH_THRESHOLD));
        let fmt = to_data_format(ds.format);
        let audit_res = tokio::task::spawn_blocking(move || -> Result<AuditDatasetResult, Error> {
            let loaded =
                open_with(&path, &OpenOptions { format: fmt, verify_images: false }).map_err(data_error)?;
            let images = dataset_counts(&loaded).0;
            let opts = match threshold {
                Some(t) => AuditOptions::perceptual(t),
                None => AuditOptions::default(),
            };
            let report = loaded.audit_with(&opts);
            let rel = |p: &Path| folo_data::paths::relative_to(p, &loaded.root);
            macro_rules! group_examples {
                ($groups:expr) => {
                    $groups
                        .iter()
                        .take(max_groups)
                        .map(|g| g.images.iter().map(|i| rel(&i.path)).collect())
                        .collect()
                };
            }
            Ok(AuditDatasetResult {
                dataset_id: ds.id,
                images,
                exact_duplicate_groups: report.duplicate_groups.len(),
                exact_leakage_groups: report.split_leakage.len(),
                perceptual_enabled: threshold.is_some(),
                dhash_threshold: threshold,
                near_duplicate_groups: report.near_duplicate_groups.len(),
                near_leakage_groups: report.near_duplicate_leakage.len(),
                has_split_leakage: !report.split_leakage.is_empty()
                    || !report.near_duplicate_leakage.is_empty(),
                exact_leakage_examples: group_examples!(report.split_leakage),
                near_leakage_examples: group_examples!(report.near_duplicate_leakage),
                near_duplicate_examples: group_examples!(report.near_duplicate_groups),
            })
        })
        .await
        .map_err(super::join)??;

        let mut res = audit_res;
        trim_to_budget(&mut res, MAX_RESULT_BYTES, |r| {
            r.near_duplicate_examples.pop().is_some()
                || r.near_leakage_examples.pop().is_some()
                || r.exact_leakage_examples.pop().is_some()
        });
        let summary = if res.perceptual_enabled {
            format!(
                "{}: {} images, {} exact leakage / {} near-duplicate leakage (dHash <= {}) / {} near-dup groups",
                res.dataset_id,
                res.images,
                res.exact_leakage_groups,
                res.near_leakage_groups,
                res.dhash_threshold.unwrap_or(0),
                res.near_duplicate_groups,
            )
        } else {
            format!(
                "{}: {} images, {} exact duplicate groups, {} exact leakage groups",
                res.dataset_id, res.images, res.exact_duplicate_groups, res.exact_leakage_groups
            )
        };
        out(&res, summary)
    }

    pub(super) async fn merge_datasets(&self, a: MergeDatasetsArgs) -> Result<Output, Error> {
        check_name("name", &a.name)?;
        if !(2..=32).contains(&a.dataset_ids.len()) {
            return Err(invalid_arguments("dataset_ids must contain 2 to 32 dataset ids"));
        }
        if a.drop_unmapped && a.class_map.as_ref().is_none_or(BTreeMap::is_empty) {
            return Err(invalid_arguments("drop_unmapped requires a non-empty class_map"));
        }
        if a.splits != MergeSplitMode::Stratified && (a.val.is_some() || a.test.is_some() || a.seed.is_some())
        {
            return Err(invalid_arguments("val, test and seed require `splits: \"stratified\"`"));
        }
        if let Some(prefixes) = &a.source_prefixes
            && prefixes.len() != a.dataset_ids.len()
        {
            return Err(invalid_arguments(format!(
                "source_prefixes length ({}) must match dataset_ids length ({})",
                prefixes.len(),
                a.dataset_ids.len()
            )));
        }
        let splits = match a.splits {
            MergeSplitMode::Preserve => MergeSplitPolicy::Preserve,
            MergeSplitMode::PoolToTrain => MergeSplitPolicy::PoolToTrain,
            MergeSplitMode::Stratified => {
                let val = a.val.unwrap_or(0.2);
                let test = a.test.unwrap_or(0.0);
                if !(0.0..=1.0).contains(&val) || !(0.0..=1.0).contains(&test) || val + test >= 1.0 {
                    return Err(invalid_arguments(format!(
                        "val ({val}) and test ({test}) must be in 0..=1 with val + test < 1"
                    )));
                }
                let sc = SplitConfig::train_val_test(1.0 - val - test, val, test, a.seed.unwrap_or(42));
                sc.validate().map_err(|e| invalid_arguments(e.to_string()))?;
                MergeSplitPolicy::Stratified(sc)
            }
        };
        let normalize = to_class_normalize(a.normalize);
        let class_map = match &a.class_map {
            Some(m) => validate_class_map(m, normalize)?,
            None => HashMap::new(),
        };

        let write_root = self.local_write_root("merge_datasets", Some("datasets")).await?;
        let mut sources = Vec::with_capacity(a.dataset_ids.len());
        for id in &a.dataset_ids {
            let (ds, path) = self.resolve_local_dataset("merge_datasets", id).await?;
            sources.push((path, to_data_format(ds.format)));
        }

        let cfg = MergeConfig {
            normalize,
            class_map,
            drop_unmapped: a.drop_unmapped,
            drop_empty_images: a.drop_empty_images,
            splits,
            collisions: match a.collisions {
                MergeCollisionMode::PrefixOnCollision => CollisionPolicy::PrefixOnCollision,
                MergeCollisionMode::AlwaysPrefix => CollisionPolicy::AlwaysPrefix,
            },
            source_prefixes: a.source_prefixes.unwrap_or_default(),
        };
        let out_name = a.name.clone();
        let confine_paths = self.confinement.active().then(|| self.paths.clone());
        let (out_dir, boxes, renamed_collisions) =
            tokio::task::spawn_blocking(move || -> Result<(PathBuf, usize, usize), Error> {
                let mut loaded = Vec::with_capacity(sources.len());
                for (path, fmt) in sources {
                    loaded.push(open_checked(&path, fmt, data_error)?);
                }
                let refs: Vec<&LoadedDataset> = loaded.iter().collect();
                let (out_dir, report) =
                    write_to_new_dataset_dir(&write_root, &out_name, confine_paths.as_ref(), |dir| {
                        write_merged(&refs, dir, &cfg)
                    })?;
                Ok((out_dir, report.boxes, report.renamed_collisions))
            })
            .await
            .map_err(super::join)??;

        let dataset = self.register_written_dataset(a.name, out_dir, DatasetFormat::Yolo).await?;
        let mut res = MergeDatasetsResult {
            dataset_id: dataset.id.clone(),
            name: short(&dataset.name, MAX_NAME_CHARS),
            path: dataset.path,
            format: dataset.format,
            num_classes: dataset.classes.len(),
            classes: bounded_classes(&dataset.classes),
            splits: dataset.splits,
            boxes,
            renamed_collisions,
        };
        trim_to_budget(&mut res, MAX_RESULT_BYTES, |r| r.classes.pop().is_some());
        let summary = format!(
            "merged {} datasets into {} ({}): {} classes, {} train / {} val / {} test images",
            a.dataset_ids.len(),
            res.name,
            res.dataset_id,
            res.num_classes,
            res.splits.train,
            res.splits.val,
            res.splits.test,
        );
        out(&res, summary)
    }

    pub(super) async fn filter_dataset(&self, a: FilterDatasetArgs) -> Result<Output, Error> {
        check_name("name", &a.name)?;
        let out_fmt = match a.format.unwrap_or(DatasetFormat::Yolo) {
            DatasetFormat::Yolo => (DatasetFormat::Yolo, Format::Yolo),
            DatasetFormat::Coco => (DatasetFormat::Coco, Format::Coco),
            DatasetFormat::Auto => {
                return Err(invalid_arguments(
                    "filter_dataset output format must be `yolo` or `coco`, not `auto`",
                ));
            }
        };
        for (name, val) in [("min_box_area", a.min_box_area), ("max_box_area", a.max_box_area)] {
            if let Some(v) = val {
                check_unit(name, v)?;
            }
        }
        for (name, val) in [
            ("min_box_width_px", a.min_box_width_px),
            ("min_box_height_px", a.min_box_height_px),
            ("max_box_width_px", a.max_box_width_px),
            ("max_box_height_px", a.max_box_height_px),
        ] {
            if let Some(v) = val
                && (!v.is_finite() || v < 0.0)
            {
                return Err(invalid_arguments(format!("{name} must be finite and >= 0, got {v}")));
            }
        }
        for (name, val) in [
            ("min_width", a.min_width),
            ("min_height", a.min_height),
            ("max_width", a.max_width),
            ("max_height", a.max_height),
        ] {
            if val == Some(0) {
                return Err(invalid_arguments(format!("{name} must be >= 1, got 0")));
            }
        }
        let cfg = FilterConfig {
            include_classes: a.include_classes,
            exclude_classes: a.exclude_classes.unwrap_or_default(),
            normalize: to_class_normalize(a.normalize),
            compact_classes: a.compact_classes,
            splits: a.splits.map(|v| v.into_iter().map(to_data_split).collect()),
            min_box_area: a.min_box_area,
            max_box_area: a.max_box_area,
            min_box_width_px: a.min_box_width_px,
            min_box_height_px: a.min_box_height_px,
            max_box_width_px: a.max_box_width_px,
            max_box_height_px: a.max_box_height_px,
            min_image_width: a.min_width,
            min_image_height: a.min_height,
            max_image_width: a.max_width,
            max_image_height: a.max_height,
            probe_image_sizes: false,
            drop_empty_images: a.drop_empty_images,
        };
        cfg.validate().map_err(|e| invalid_arguments(e.to_string()))?;

        let write_root = self.local_write_root("filter_dataset", Some("datasets")).await?;
        let (ds, path) = self.resolve_local_dataset("filter_dataset", &a.dataset_id).await?;
        let (src_fmt, out_name, target_fmt, src_id) =
            (to_data_format(ds.format), a.name.clone(), out_fmt.1, a.dataset_id.clone());
        let confine_paths = self.confinement.active().then(|| self.paths.clone());
        let (out_dir, src_images, src_boxes, kept_images, kept_boxes, unmatched_classes) =
            tokio::task::spawn_blocking(move || -> Result<_, Error> {
                let loaded = open_checked(&path, src_fmt, data_error)?;
                let known: HashSet<String> =
                    loaded.classes.iter().map(|c| normalize_key(c, cfg.normalize)).collect();
                let mut seen = HashSet::new();
                let mut unmatched = Vec::new();
                for name in cfg.include_classes.iter().flatten().chain(&cfg.exclude_classes) {
                    let key = normalize_key(name, cfg.normalize);
                    if !known.contains(&key) && seen.insert(key) {
                        unmatched.push(short(name, MAX_NAME_CHARS));
                    }
                }
                let (src_images, src_boxes) = dataset_counts(&loaded);
                let filtered = filter_dataset(&loaded, &cfg).map_err(data_error)?;
                let (kept_images, kept_boxes) = dataset_counts(&filtered);
                if kept_images == 0 {
                    let mut hint = "relax the split, class, box, or image dimension filters".to_string();
                    if !unmatched.is_empty() {
                        hint.push_str(&format!(" (unmatched class filter(s): {})", unmatched.join(", ")));
                    }
                    return Err(Error::new(
                        StatusCode::BAD_REQUEST,
                        "invalid_dataset",
                        format!("no images in '{src_id}' matched the filter (0 of {src_images} kept)"),
                    )
                    .hint(hint));
                }
                let (out_dir, ()) =
                    write_to_new_dataset_dir(&write_root, &out_name, confine_paths.as_ref(), |dir| {
                        convert::convert(&filtered, dir, target_fmt).map(|_| ())
                    })?;
                Ok((out_dir, src_images, src_boxes, kept_images, kept_boxes, unmatched))
            })
            .await
            .map_err(super::join)??;

        let dataset = self.register_written_dataset(a.name, out_dir, out_fmt.0).await?;
        let mut res = FilterDatasetResult {
            dataset_id: dataset.id.clone(),
            name: short(&dataset.name, MAX_NAME_CHARS),
            path: dataset.path,
            format: dataset.format,
            num_classes: dataset.classes.len(),
            classes: bounded_classes(&dataset.classes),
            splits: dataset.splits,
            source_images: src_images,
            source_boxes: src_boxes,
            kept_images,
            kept_boxes,
            dropped_images: src_images.saturating_sub(kept_images),
            dropped_boxes: src_boxes.saturating_sub(kept_boxes),
            unmatched_classes: unmatched_classes.clone(),
        };
        trim_to_budget(&mut res, MAX_RESULT_BYTES, |r| {
            r.unmatched_classes.pop().is_some() || r.classes.pop().is_some()
        });
        let mut summary = format!(
            "filtered {} into {} ({}): kept {kept_images}/{src_images} images, {kept_boxes}/{src_boxes} boxes, {} classes",
            a.dataset_id, res.name, res.dataset_id, res.num_classes,
        );
        if !unmatched_classes.is_empty() {
            let shown: Vec<&str> = unmatched_classes.iter().take(5).map(String::as_str).collect();
            summary.push_str(&format!("; warning: unmatched class filter(s): {}", shown.join(", ")));
        }
        out(&res, summary)
    }
}
