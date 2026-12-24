//! Playground multi-image / folder batch state, folder scanner, and QA filter logic.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use folo_ui::{Context, SharedString};

use super::thresholds::{effective_conf, filter_detections_with_per_class, thresholds_match};
use crate::api::{ApiError, ApiResult, PredictResponse};
use crate::app::FoloApp;

/// Maximum image files loaded from a single folder pick to keep UI responsive.
pub const MAX_BATCH_FILES: usize = 500;

/// Supported image file extensions matching `IMAGE_FORMATS` / `folo_data::IMAGE_EXTENSIONS`.
pub fn is_supported_image_ext(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|ext| {
        matches!(ext.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png" | "bmp" | "webp")
    })
}

/// Scans `dir` (top-level regular files) for supported images sorted deterministically by filename.
pub fn scan_image_folder(dir: &Path) -> ApiResult<(Vec<PathBuf>, usize)> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| ApiError::new("read_failed", format!("Could not read folder: {e}")))?;
    let mut found: Vec<(String, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            (path.is_file() && is_supported_image_ext(&path))
                .then(|| (e.file_name().to_string_lossy().to_ascii_lowercase(), path))
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let truncated = found.len().saturating_sub(MAX_BATCH_FILES);
    found.truncate(MAX_BATCH_FILES);
    Ok((found.into_iter().map(|(_, p)| p).collect(), truncated))
}

/// Where a Playground batch item's pixels come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlayBatchSource {
    File(PathBuf),
    Dataset { dataset_id: String, image_id: String },
}

/// Fast 64-bit FNV-1a fingerprint of raw file bytes so in-place file replacements invalidate caches.
pub fn bytes_fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3))
}

/// Active QA filter on the Playground batch filmstrip and Batch Summary CSV export.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BatchQaFilter {
    #[default]
    All,
    /// Completed fresh images with at least one detection above the active confidence/class filter.
    WithDetections,
    /// Completed fresh images with zero detections above the active confidence/class filter.
    Empty,
    /// Completed fresh images containing at least one detection of `class_id` above `conf`.
    ByClass(u32),
}

/// Live match counts for the Playground batch QA filter strip.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchQaCounts {
    pub all: usize,
    pub with_detections: usize,
    pub empty: usize,
    /// `(class_id, class_name, matching_image_count)` sorted by `matching_image_count DESC, class_id ASC`.
    pub by_class: Vec<(u32, String, usize)>,
}

/// Completed inference result for one batch item, tagged with its exact request parameters.
#[derive(Clone, Debug)]
pub struct BatchItemResult {
    pub pred: PredictResponse,
    pub width: u32,
    pub height: u32,
    pub model_id: String,
    pub iou: super::PlayIou,
    pub target: Option<crate::local::Target>,
    pub floor: f32,
    /// Lowest returned score if the enhanced candidate limit was reached.
    pub candidate_cutoff: Option<f32>,
    pub per_class_conf: BTreeMap<u32, f32>,
    /// Content hash of file bytes used for inference (`None` for server dataset images).
    pub content_hash: Option<u64>,
}

impl BatchItemResult {
    /// True when this cached result is valid for the current Playground parameters.
    pub fn matches_current(
        &self,
        model_id: &str,
        iou: super::PlayIou,
        target: Option<crate::local::Target>,
        conf: f32,
        per_class: &BTreeMap<u32, f32>,
        e2e: bool,
    ) -> bool {
        self.model_id == model_id
            && self.target == target
            && (e2e || self.iou.matches(iou))
            && thresholds_match(&self.per_class_conf, self.floor, conf, per_class)
    }
}

/// Lifecycle state of one item in the Playground batch filmstrip.
#[derive(Clone, Debug)]
pub enum BatchItemStatus {
    Pending,
    Running,
    Done(Box<BatchItemResult>),
    Failed(String),
}

/// One image queued in Playground batch mode.
#[derive(Clone, Debug)]
pub struct PlayBatchItem {
    pub name: SharedString,
    pub source: PlayBatchSource,
    pub status: BatchItemStatus,
}

/// Summary counters for the batch filmstrip header bar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchSummary {
    pub total: usize,
    pub done: usize,
    pub failed: usize,
    pub running: usize,
    pub total_detections: usize,
    pub truncated: usize,
}

/// Playground multi-image / folder batch state owned by `FoloApp`.
#[derive(Default)]
pub struct PlayBatchState {
    /// Monotonic id identifying the currently loaded batch; bumped on install and clear.
    pub batch_id: u64,
    pub items: Vec<PlayBatchItem>,
    pub active: usize,
    /// Active QA filter (`All` / `With detections` / `Empty` / `By class`) on the filmstrip and CSV.
    pub qa_filter: BatchQaFilter,
    /// True while sequential `Run All` is actively running.
    pub running: bool,
    /// Generation counter bumped on start, cancel, clear, or parameter/route/backend change.
    pub run_gen: u64,
    /// Generation counter for async folder scan / multi-file / demo-batch intake.
    pub load_gen: u64,
    /// Dedicated local-inference ticket line for batch runs (bumped on cancel).
    pub line: Arc<AtomicU64>,
}

/// Builds display/export names for local file paths, extending ancestor directory components until unique.
pub fn disambiguate_file_labels(paths: &[PathBuf]) -> Vec<SharedString> {
    let parts: Vec<Vec<String>> = paths
        .iter()
        .map(|p| {
            p.components()
                .filter_map(|c| match c {
                    std::path::Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
                    _ => None,
                })
                .collect()
        })
        .collect();
    let mut depths = vec![1usize; paths.len()];
    let label_at = |i: usize, d: usize| {
        let c = &parts[i];
        if c.is_empty() {
            paths[i].to_string_lossy().into_owned()
        } else {
            c[c.len() - d.min(c.len())..].join("/")
        }
    };
    loop {
        let mut counts: std::collections::HashMap<String, Vec<usize>> = Default::default();
        for (i, &d) in depths.iter().enumerate() {
            counts.entry(label_at(i, d)).or_default().push(i);
        }
        let mut expanded = false;
        for &i in counts.values().filter(|v| v.len() > 1).flatten() {
            if depths[i] < parts[i].len() {
                depths[i] += 1;
                expanded = true;
            }
        }
        if !expanded {
            break;
        }
    }
    (0..paths.len()).map(|i| label_at(i, depths[i]).into()).collect()
}

impl PlayBatchState {
    /// Batch filmstrip activates only when 2 or more images are loaded.
    pub fn is_active(&self) -> bool {
        self.items.len() >= 2
    }

    fn reset_where(&mut self, mut pred: impl FnMut(&BatchItemStatus) -> bool) {
        for item in &mut self.items {
            if pred(&item.status) {
                item.status = BatchItemStatus::Pending;
            }
        }
    }

    /// Cancels an active sequential Run All and resets any `Running` item back to `Pending`.
    pub fn cancel(&mut self) -> bool {
        let was_running = std::mem::replace(&mut self.running, false);
        self.run_gen += 1;
        let _ = crate::local::Ticket::take(&self.line);
        self.reset_where(|s| matches!(s, BatchItemStatus::Running));
        was_running
    }

    /// Clears the entire batch list and cancels any in-flight scan or Run All.
    pub fn clear(&mut self) {
        self.cancel();
        (self.batch_id, self.load_gen, self.active, self.qa_filter) =
            (self.batch_id + 1, self.load_gen + 1, 0, BatchQaFilter::All);
        self.items.clear();
    }

    /// Marks all completed/failed items back to `Pending` when model, device, or NMS IoU changes.
    pub fn invalidate_results(&mut self) {
        self.reset_where(|_| true);
    }

    /// Marks any completed item whose recorded NMS IoU differs from `iou` back to `Pending`.
    pub fn invalidate_mismatched_iou(&mut self, iou: super::PlayIou) {
        self.reset_where(|s| matches!(s, BatchItemStatus::Done(res) if !res.iou.matches(iou)));
    }

    /// Marks any completed item whose fetched confidence floor or per-class map no longer matches.
    pub fn invalidate_for_thresholds(&mut self, conf: f32, per_class: &BTreeMap<u32, f32>) {
        self.reset_where(|s| {
            matches!(s, BatchItemStatus::Done(res) if !thresholds_match(&res.per_class_conf, res.floor, conf, per_class))
        });
    }

    /// Unified effective class filter for batch matching, filmstrip counts, and Summary CSV.
    pub fn effective_class(&self, play_class: Option<u32>) -> Option<u32> {
        match self.qa_filter {
            BatchQaFilter::ByClass(cid) => Some(cid),
            _ => play_class,
        }
    }

    /// Returns the fresh `BatchItemResult` for item `idx` if it matches current Playground params.
    #[allow(clippy::too_many_arguments)]
    pub fn fresh_result(
        &self,
        idx: usize,
        model_id: &str,
        iou: super::PlayIou,
        target: Option<crate::local::Target>,
        conf: f32,
        per_class: &BTreeMap<u32, f32>,
        e2e: bool,
    ) -> Option<&BatchItemResult> {
        match &self.items.get(idx)?.status {
            BatchItemStatus::Done(res)
                if res.matches_current(model_id, iou, target, conf, per_class, e2e) =>
            {
                Some(res)
            }
            _ => None,
        }
    }

    /// Computes live done/failed/running/detection counts filtered at `(conf, per_class, class_filter)`.
    #[allow(clippy::too_many_arguments)]
    pub fn summary(
        &self,
        model_id: Option<&str>,
        iou: super::PlayIou,
        target: Option<crate::local::Target>,
        conf: f32,
        per_class: &BTreeMap<u32, f32>,
        class_filter: Option<u32>,
        e2e: bool,
    ) -> BatchSummary {
        let mut s = BatchSummary { total: self.items.len(), ..Default::default() };
        for item in &self.items {
            match &item.status {
                BatchItemStatus::Running => s.running += 1,
                BatchItemStatus::Failed(_) => s.failed += 1,
                BatchItemStatus::Done(res)
                    if model_id
                        .is_some_and(|m| res.matches_current(m, iou, target, conf, per_class, e2e)) =>
                {
                    s.done += 1;
                    if super::inference::possibly_truncated(res.candidate_cutoff, conf, per_class) {
                        s.truncated += 1;
                    }
                    s.total_detections +=
                        filter_detections_with_per_class(&res.pred.boxes, conf, per_class, class_filter)
                            .len();
                }
                _ => {}
            }
        }
        s
    }

    /// True when batch item `idx` matches `filter` under the current Playground settings.
    #[allow(clippy::too_many_arguments)]
    pub fn item_matches_qa(
        &self,
        idx: usize,
        filter: BatchQaFilter,
        model_id: Option<&str>,
        iou: super::PlayIou,
        target: Option<crate::local::Target>,
        conf: f32,
        per_class: &BTreeMap<u32, f32>,
        play_class: Option<u32>,
        e2e: bool,
    ) -> bool {
        if filter == BatchQaFilter::All {
            return idx < self.items.len();
        }
        let Some(res) =
            model_id.and_then(|mid| self.fresh_result(idx, mid, iou, target, conf, per_class, e2e))
        else {
            return false;
        };
        let has_det =
            |cls| !filter_detections_with_per_class(&res.pred.boxes, conf, per_class, cls).is_empty();
        match filter {
            BatchQaFilter::All => true,
            BatchQaFilter::WithDetections => has_det(play_class),
            BatchQaFilter::Empty => !has_det(play_class),
            BatchQaFilter::ByClass(cid) => has_det(Some(cid)),
        }
    }

    /// Indices into `self.items` matching `self.qa_filter` under the current Playground settings.
    #[allow(clippy::too_many_arguments)]
    pub fn filtered_indices(
        &self,
        model_id: Option<&str>,
        iou: super::PlayIou,
        target: Option<crate::local::Target>,
        conf: f32,
        per_class: &BTreeMap<u32, f32>,
        play_class: Option<u32>,
        e2e: bool,
    ) -> Vec<usize> {
        (0..self.items.len())
            .filter(|&i| {
                self.item_matches_qa(
                    i,
                    self.qa_filter,
                    model_id,
                    iou,
                    target,
                    conf,
                    per_class,
                    play_class,
                    e2e,
                )
            })
            .collect()
    }

    /// Computes live match counts for `All`, `With detections`, `Empty`, and each detected class
    /// across fresh completed batch items.
    #[allow(clippy::too_many_arguments)]
    pub fn qa_counts(
        &self,
        model_id: Option<&str>,
        iou: super::PlayIou,
        target: Option<crate::local::Target>,
        conf: f32,
        per_class: &BTreeMap<u32, f32>,
        play_class: Option<u32>,
        e2e: bool,
        model_classes: &[String],
    ) -> BatchQaCounts {
        let mut counts = BatchQaCounts { all: self.items.len(), ..Default::default() };
        let mut class_imgs: BTreeMap<u32, (String, usize)> = BTreeMap::new();
        let fallback =
            |cid: u32| model_classes.get(cid as usize).cloned().unwrap_or_else(|| format!("class {cid}"));
        for item in &self.items {
            let BatchItemStatus::Done(res) = &item.status else { continue };
            if !model_id.is_some_and(|m| res.matches_current(m, iou, target, conf, per_class, e2e)) {
                continue;
            }
            if filter_detections_with_per_class(&res.pred.boxes, conf, per_class, play_class).is_empty() {
                counts.empty += 1;
            } else {
                counts.with_detections += 1;
            }
            let mut seen = BTreeSet::new();
            for b in res.pred.boxes.iter().filter(|b| b.score >= effective_conf(conf, per_class, b.class)) {
                if seen.insert(b.class) {
                    let name = if b.name.trim().is_empty() { fallback(b.class) } else { b.name.clone() };
                    class_imgs.entry(b.class).and_modify(|(_, c)| *c += 1).or_insert((name, 1));
                }
            }
        }
        if let BatchQaFilter::ByClass(cid) = self.qa_filter {
            class_imgs.entry(cid).or_insert_with(|| (fallback(cid), 0));
        }
        counts.by_class = class_imgs.into_iter().map(|(cid, (name, n))| (cid, name, n)).collect();
        counts.by_class.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        counts
    }

    /// Computes the next item index in `filtered` when stepping by `delta` (`-1` or `+1`).
    pub fn next_filtered_index(&self, filtered: &[usize], delta: i32) -> Option<usize> {
        if filtered.is_empty() {
            return None;
        }
        if let Some(pos) = filtered.iter().position(|&i| i == self.active) {
            return (filtered.len() > 1)
                .then(|| filtered[((pos as i32 + delta).rem_euclid(filtered.len() as i32)) as usize]);
        }
        if delta >= 0 {
            filtered.iter().copied().find(|&i| i > self.active).or_else(|| filtered.first().copied())
        } else {
            filtered.iter().copied().rev().find(|&i| i < self.active).or_else(|| filtered.last().copied())
        }
    }
}

/// Computes how many compact 124 px batch tiles (with 6 px gaps) fit inside `stage_w` cleanly.
pub fn batch_filmstrip_max_tiles(stage_w: f32) -> usize {
    ((((stage_w - 24.).max(0.) + 6.) / 130.).floor() as usize).clamp(2, 10)
}

/// Short display filename for a batch tile (strips optional `"dataset / "` prefix).
pub fn batch_tile_label(name: &str) -> &str {
    name.rsplit_once(" / ").map_or(name, |(_, f)| f)
}

/// Labels for the Playground batch run and export buttons; Compare A/B explicitly names Model A.
pub(crate) fn batch_action_labels(
    compare_on: bool,
    all_fresh: bool,
) -> (&'static str, &'static str, &'static str) {
    if compare_on {
        (if all_fresh { "Re-run all (A)" } else { "Run all (A)" }, "Batch JSON (A)", "Batch CSV (A)")
    } else {
        (if all_fresh { "Re-run all" } else { "Run all" }, "Batch JSON", "Batch CSV")
    }
}

impl FoloApp {
    pub(super) fn play_res_is_fresh(&self, res: &BatchItemResult, e2e: bool) -> bool {
        self.play_model.as_deref().is_some_and(|m| {
            res.matches_current(
                m,
                self.play_iou_setting(),
                self.play_target,
                self.play_conf,
                &self.play_thresholds.per_class,
                e2e,
            )
        })
    }

    pub(super) fn play_batch_summary(&self, e2e: bool) -> BatchSummary {
        self.play_batch.summary(
            self.play_model.as_deref(),
            self.play_iou_setting(),
            self.play_target,
            self.play_conf,
            &self.play_thresholds.per_class,
            self.play_batch.effective_class(self.play_class),
            e2e,
        )
    }

    pub(super) fn play_batch_qa_counts(&self, e2e: bool) -> BatchQaCounts {
        let classes = self.play_shown_model().map(|m| m.classes.as_slice()).unwrap_or(&[]);
        self.play_batch.qa_counts(
            self.play_model.as_deref(),
            self.play_iou_setting(),
            self.play_target,
            self.play_conf,
            &self.play_thresholds.per_class,
            self.play_class,
            e2e,
            classes,
        )
    }

    /// Updates the Single-mode class filter (or clears both `play_class` and any active
    /// `BatchQaFilter::ByClass`), clears stale hover state, and reconciles the staged batch item.
    pub(crate) fn set_play_single_class(&mut self, class: Option<u32>, cx: &mut Context<Self>) {
        self.play_class = class;
        if matches!(self.play_batch.qa_filter, BatchQaFilter::ByClass(_)) {
            self.play_batch.qa_filter = BatchQaFilter::All;
        }
        self.clear_play_hover();
        self.play_compare.clear_hover();
        self.reconcile_play_batch_active(cx);
        cx.notify();
    }

    /// Returns the currently filtered Playground batch indices under `play_batch.qa_filter`.
    pub(crate) fn play_batch_filtered_indices(&self) -> Vec<usize> {
        self.play_batch.filtered_indices(
            self.play_model.as_deref(),
            self.play_iou_setting(),
            self.play_target,
            self.play_conf,
            &self.play_thresholds.per_class,
            self.play_class,
            self.play_e2e(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::{batch_done, batch_result, sbox, sbox_rect};
    use super::*;

    #[test]
    fn scan_freshness_summary_and_qa_filters() {
        let paths = [
            PathBuf::from("lot-a/images/frame.png"),
            PathBuf::from("lot-b/images/frame.png"),
            PathBuf::from("lot-a/other/unique.png"),
        ];
        assert_eq!(
            disambiguate_file_labels(&paths).iter().map(|s| s.as_ref()).collect::<Vec<_>>(),
            ["lot-a/images/frame.png", "lot-b/images/frame.png", "unique.png"]
        );

        let dir = folo_test_support::TestDir::new("desktop-play-batch-scan");
        for f in ["z_img.JPG", "a_img.png", "m_img.webp", "b_img.bmp", "notes.txt", "anim.gif", "c.jpeg"] {
            std::fs::write(dir.path().join(f), b"x").unwrap();
        }
        std::fs::create_dir(dir.path().join("subdir.png")).unwrap();
        let (found, truncated) = scan_image_folder(dir.path()).unwrap();
        assert_eq!(truncated, 0);
        assert_eq!(
            found.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect::<Vec<_>>(),
            ["a_img.png", "b_img.bmp", "c.jpeg", "m_img.webp", "z_img.JPG"]
        );

        let res = batch_result(
            "m_1",
            0.7,
            0.05,
            vec![sbox(0, "circle", 0.9), sbox_rect(1, "square", 0.2, [60., 10., 90., 40.])],
        );
        let (empty, ov) = (BTreeMap::new(), BTreeMap::from([(0u32, 0.8f32)]));
        for (model, iou, target, conf, pc, e2e, want) in [
            ("m_1", 0.7, None, 0.25, &empty, false, true),
            ("m_2", 0.7, None, 0.25, &empty, false, false),
            ("m_1", 0.5, None, 0.25, &empty, false, false),
            ("m_1", 0.5, None, 0.25, &empty, true, true),
            ("m_1", 0.7, Some(crate::local::Target::Cpu), 0.25, &empty, false, false),
            ("m_1", 0.7, None, 0.02, &empty, false, false),
            ("m_1", 0.7, None, 0.25, &ov, false, false),
        ] {
            assert_eq!(
                res.matches_current(
                    model,
                    crate::screens::playground::PlayIou::new(iou, false),
                    target,
                    conf,
                    pc,
                    e2e
                ),
                want
            );
        }

        let mut st = PlayBatchState {
            items: vec![
                PlayBatchItem {
                    name: "shapes / a.png".into(),
                    source: PlayBatchSource::Dataset { dataset_id: "ds".into(), image_id: "i1".into() },
                    status: BatchItemStatus::Done(Box::new(res)),
                },
                PlayBatchItem {
                    name: "b.png".into(),
                    source: PlayBatchSource::File(PathBuf::from("b.png")),
                    status: BatchItemStatus::Running,
                },
            ],
            running: true,
            ..Default::default()
        };
        assert!(st.is_active() && batch_tile_label("shapes / a.png") == "a.png");
        let default_iou = crate::screens::playground::PlayIou::new(0.7, false);
        let s = st.summary(Some("m_1"), default_iou, None, 0.25, &empty, None, false);
        assert_eq!((s.total, s.done, s.running, s.total_detections), (2, 1, 1, 1));
        assert!(st.cancel() && !st.running && matches!(st.items[1].status, BatchItemStatus::Pending));

        let mut qa = PlayBatchState {
            items: vec![
                batch_done("a.jpg", vec![sbox(0, "circle", 0.9)]),
                batch_done("b.jpg", vec![]),
                batch_done(
                    "c.jpg",
                    vec![sbox(0, "circle", 0.85), sbox_rect(1, "square", 0.75, [60., 10., 100., 50.])],
                ),
                PlayBatchItem {
                    name: "d.jpg".into(),
                    source: PlayBatchSource::Dataset { dataset_id: "ds".into(), image_id: "d".into() },
                    status: BatchItemStatus::Pending,
                },
            ],
            ..Default::default()
        };
        let filt = |q: &PlayBatchState| {
            q.filtered_indices(Some("m_1"), default_iou, None, 0.25, &empty, None, false)
        };
        let counts = qa.qa_counts(
            Some("m_1"),
            default_iou,
            None,
            0.25,
            &empty,
            None,
            false,
            &["circle".into(), "square".into()],
        );
        assert_eq!((counts.all, counts.with_detections, counts.empty), (4, 2, 1));
        assert_eq!(counts.by_class, [(0, "circle".into(), 2), (1, "square".into(), 1)]);
        qa.qa_filter = BatchQaFilter::WithDetections;
        let dets = filt(&qa);
        assert_eq!(
            (&dets, qa.next_filtered_index(&dets, 1), qa.next_filtered_index(&dets, -1)),
            (&vec![0, 2], Some(2), Some(2))
        );
        qa.active = 1;
        assert_eq!((qa.next_filtered_index(&dets, 1), qa.next_filtered_index(&dets, -1)), (Some(2), Some(0)));
        for (filter, want) in [(BatchQaFilter::Empty, vec![1]), (BatchQaFilter::ByClass(1), vec![2])] {
            qa.qa_filter = filter;
            assert_eq!(filt(&qa), want);
        }
    }
}
