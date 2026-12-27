//! Playground multi-image / folder batch state, folder scanner, and QA filter logic.

use crate::app::Cx;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use folo_ui::SharedString;

use super::thresholds::{matching_boxes, thresholds_match};
use crate::api::{ApiError, ApiResult, PredictResponse, ScoredBox};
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

impl BatchQaFilter {
    // All includes pending, failed and stale items. Only a fresh prediction can be empty.
    fn includes(self, detected: Option<bool>) -> bool {
        match self {
            Self::All => true,
            Self::WithDetections | Self::ByClass(_) => detected == Some(true),
            Self::Empty => detected == Some(false),
        }
    }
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
    /// Exports report truncation against the class thresholds stored with this prediction.
    pub(super) fn truncated(&self, conf: f32) -> bool {
        super::inference::possibly_truncated(self.candidate_cutoff, conf, &self.per_class_conf)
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

/// Counts and matching image indices for one rendering of the filmstrip.
#[derive(Default)]
pub(crate) struct BatchSummary {
    pub total: usize,
    pub done: usize,
    pub failed: usize,
    pub running: usize,
    pub first_running: Option<usize>,
    pub total_detections: usize,
    pub truncated: usize,
    pub with_detections: usize,
    pub empty: usize,
    /// Each image contributes once per class, even if it contains several boxes.
    pub by_class: Vec<(u32, String, usize)>,
    pub filtered: Vec<usize>,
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

/// Current Model A settings and results, borrowed together for a render, action or export.
pub(crate) struct BatchView<'a> {
    pub batch: &'a PlayBatchState,
    pub model_id: Option<&'a str>,
    pub iou: super::PlayIou,
    pub target: Option<crate::local::Target>,
    pub conf: f32,
    pub per_class: &'a BTreeMap<u32, f32>,
    pub class: Option<u32>,
    pub e2e: bool,
}

impl<'a> BatchView<'a> {
    /// A different IoU only invalidates results that needed NMS.
    pub(super) fn matches(&self, result: &BatchItemResult) -> bool {
        Some(result.model_id.as_str()) == self.model_id
            && result.target == self.target
            && (self.e2e || result.iou.matches(self.iou))
            && thresholds_match(&result.per_class_conf, result.floor, self.conf, self.per_class)
    }

    /// Cached prediction usable by the current model on this image.
    pub(crate) fn fresh(&self, index: usize) -> Option<&'a BatchItemResult> {
        match &self.batch.items.get(index)?.status {
            BatchItemStatus::Done(result) if self.matches(result) => Some(result),
            _ => None,
        }
    }

    /// Completed, current images in batch order, independent of the QA filter.
    pub(crate) fn fresh_items(&self) -> impl Iterator<Item = (&'a PlayBatchItem, &'a BatchItemResult)> {
        self.batch.items.iter().enumerate().filter_map(|(i, item)| Some((item, self.fresh(i)?)))
    }

    /// A Run All step skips every item that still has a usable prediction.
    pub(crate) fn next_pending(&self, from: usize) -> Option<usize> {
        (from..self.batch.items.len()).find(|&i| self.fresh(i).is_none())
    }

    /// Detections for the current single-image or QA class selection.
    pub(super) fn visible<'b>(&self, result: &'b BatchItemResult) -> impl Iterator<Item = &'b ScoredBox> {
        matching_boxes(&result.pred.boxes, self.conf, self.per_class, self.batch.effective_class(self.class))
    }

    /// Whether the filter includes the staged item, without visiting the rest of the batch.
    pub(super) fn includes(&self, index: usize) -> bool {
        let filter = self.batch.qa_filter;
        index < self.batch.items.len()
            && (filter == BatchQaFilter::All
                || filter.includes(self.fresh(index).map(|r| self.visible(r).next().is_some())))
    }

    /// QA matching for navigation and Summary CSV, including non-completed rows under All.
    pub(crate) fn indices(&self) -> impl Iterator<Item = usize> {
        (0..self.batch.items.len()).filter(|&i| self.includes(i))
    }

    /// Compute totals, QA badges and the filmstrip order in one pass over the detections.
    pub(crate) fn summary(&self, classes: &[String]) -> BatchSummary {
        let total = self.batch.items.len();
        let mut summary = BatchSummary { total, filtered: Vec::with_capacity(total), ..Default::default() };
        let fallback = |id: u32| classes.get(id as usize).cloned().unwrap_or_else(|| format!("class {id}"));
        let effective = self.batch.effective_class(self.class);
        // The last index counted for each class replaces a separate set per image.
        let mut counts = BTreeMap::new();
        for (index, item) in self.batch.items.iter().enumerate() {
            let mut detected = None;
            match &item.status {
                BatchItemStatus::Running => {
                    summary.running += 1;
                    summary.first_running.get_or_insert(index);
                }
                BatchItemStatus::Failed(_) => summary.failed += 1,
                BatchItemStatus::Done(result) if self.matches(result) => {
                    summary.done += 1;
                    if super::inference::possibly_truncated(
                        result.candidate_cutoff,
                        self.conf,
                        self.per_class,
                    ) {
                        summary.truncated += 1;
                    }
                    let mut any = false;
                    let mut visible = 0;
                    for b in matching_boxes(&result.pred.boxes, self.conf, self.per_class, None) {
                        // With detections and Empty ignore the QA class chip. The total follows it.
                        any |= self.class.is_none_or(|c| c == b.class);
                        visible += usize::from(effective.is_none_or(|c| c == b.class));
                        let (_, count, last) = counts.entry(b.class).or_insert_with(|| {
                            let name =
                                if b.name.trim().is_empty() { fallback(b.class) } else { b.name.clone() };
                            (name, 0, None)
                        });
                        if *last != Some(index) {
                            *last = Some(index);
                            *count += 1;
                        }
                    }
                    summary.with_detections += usize::from(any);
                    summary.empty += usize::from(!any);
                    summary.total_detections += visible;
                    detected = Some(visible != 0);
                }
                _ => {}
            }
            if self.batch.qa_filter.includes(detected) {
                summary.filtered.push(index);
            }
        }
        if let BatchQaFilter::ByClass(id) = self.batch.qa_filter {
            counts.entry(id).or_insert_with(|| (fallback(id), 0, None));
        }
        summary.by_class = counts.into_iter().map(|(id, (name, n, _))| (id, name, n)).collect();
        summary.by_class.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        summary
    }
}

impl FoloApp {
    /// Updates the Single-mode class filter (or clears both `play_class` and any active
    /// `BatchQaFilter::ByClass`), clears stale hover state, and reconciles the staged batch item.
    pub(crate) fn set_play_single_class(&mut self, class: Option<u32>, cx: &mut Cx<'_>) {
        self.play_class = class;
        if matches!(self.play_batch.qa_filter, BatchQaFilter::ByClass(_)) {
            self.play_batch.qa_filter = BatchQaFilter::All;
        }
        self.clear_play_hover();
        self.play_compare.clear_hover();
        self.reconcile_play_batch_active(cx);
        cx.notify();
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::{batch_done, batch_result, sbox, sbox_rect};
    use super::*;

    fn view<'a>(batch: &'a PlayBatchState, overrides: &'a BTreeMap<u32, f32>) -> BatchView<'a> {
        BatchView {
            batch,
            model_id: Some("m_1"),
            iou: crate::screens::playground::PlayIou::new(0.7, false),
            target: None,
            conf: 0.25,
            per_class: overrides,
            class: None,
            e2e: false,
        }
    }

    #[test]
    fn filmstrip_and_navigation_agree_on_duplicate_classes_and_incomplete_items() {
        let mut batch = PlayBatchState::default();
        batch.items.push(batch_done(
            "a.jpg",
            vec![sbox(2, "", 0.25), sbox(1, "square", 0.6), sbox(2, "other", 0.8)],
        ));
        batch.items.push(batch_done("b.jpg", vec![sbox(2, "second", 0.9)]));
        batch.items.push(batch_done("empty.jpg", vec![]));
        let mut stale = batch_done("stale.jpg", vec![sbox(1, "square", 0.9)]);
        if let BatchItemStatus::Done(res) = &mut stale.status {
            res.model_id = "previous".into();
        }
        batch.items.push(stale);
        for status in
            [BatchItemStatus::Failed("error".into()), BatchItemStatus::Pending, BatchItemStatus::Running]
        {
            let mut item = batch_done("other.jpg", vec![]);
            item.status = status;
            batch.items.push(item);
        }
        let empty = BTreeMap::new();
        for (filter, expected, detections) in [
            (BatchQaFilter::All, vec![0, 1, 2, 3, 4, 5, 6], 1),
            (BatchQaFilter::WithDetections, vec![0], 1),
            (BatchQaFilter::Empty, vec![1, 2], 1),
            (BatchQaFilter::ByClass(2), vec![0, 1], 3),
            (BatchQaFilter::ByClass(9), vec![], 0),
        ] {
            batch.qa_filter = filter;
            let current = BatchView { class: Some(1), ..view(&batch, &empty) };
            let summary = current.summary(&["zero".into(), "one".into(), "two".into()]);
            assert_eq!(summary.filtered, expected, "{filter:?}");
            assert_eq!(current.indices().collect::<Vec<_>>(), expected, "{filter:?}");
            assert_eq!((summary.done, summary.failed, summary.first_running), (3, 1, Some(6)));
            assert!(!current.includes(batch.items.len()));
            assert_eq!((summary.with_detections, summary.empty), (1, 2));
            assert_eq!(summary.total_detections, detections);
            assert_eq!(&summary.by_class[..2], &[(2, "two".into(), 2), (1, "square".into(), 1)]);
            if filter == BatchQaFilter::ByClass(9) {
                assert_eq!(summary.by_class[2], (9, "class 9".into(), 0));
            }
        }
    }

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
            let batch = PlayBatchState::default();
            let current = BatchView {
                model_id: Some(model),
                iou: crate::screens::playground::PlayIou::new(iou, false),
                target,
                conf,
                e2e,
                ..view(&batch, pc)
            };
            assert_eq!(current.matches(&res), want);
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
        let s = view(&st, &empty).summary(&[]);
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
        let filt = |q: &PlayBatchState| view(q, &empty).indices().collect::<Vec<_>>();
        let counts = view(&qa, &empty).summary(&["circle".into(), "square".into()]);
        assert_eq!((counts.total, counts.with_detections, counts.empty), (4, 2, 1));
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
