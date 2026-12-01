//! Playground multi-image / folder batch state, folder scanner, and compact filmstrip UI.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use folo_ui::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::thresholds::{filter_detections_with_per_class, thresholds_match};
use super::{BtnState, between, col, opt_tip, row, surface};
use crate::api::{ApiError, ApiResult, PredictResponse};
use crate::app::{FoloApp, act};
use crate::controls::Btn;
use crate::theme::{Theme, alpha, radius, ty};
use crate::ui::*;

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

/// Completed inference result for one batch item, tagged with its exact request parameters.
#[derive(Clone, Debug)]
pub struct BatchItemResult {
    pub pred: PredictResponse,
    pub width: u32,
    pub height: u32,
    pub model_id: String,
    pub iou_bits: u32,
    pub target: Option<crate::local::Target>,
    pub floor: f32,
    pub per_class_conf: BTreeMap<u32, f32>,
    /// Content hash of file bytes used for inference (`None` for server dataset images).
    pub content_hash: Option<u64>,
}

impl BatchItemResult {
    /// True when this cached result is valid for the current Playground parameters.
    pub fn matches_current(
        &self,
        model_id: &str,
        iou: f32,
        target: Option<crate::local::Target>,
        conf: f32,
        per_class: &BTreeMap<u32, f32>,
        e2e: bool,
    ) -> bool {
        self.model_id == model_id
            && self.target == target
            && (e2e || self.iou_bits == iou.to_bits())
            && thresholds_match(&self.per_class_conf, self.floor, conf, per_class)
    }
}

/// Lifecycle state of one item in the Playground batch filmstrip.
#[derive(Clone, Debug)]
pub enum BatchItemStatus {
    Pending,
    Running,
    Done(BatchItemResult),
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
}

/// Playground multi-image / folder batch state owned by `FoloApp`.
#[derive(Default)]
pub struct PlayBatchState {
    /// Monotonic id identifying the currently loaded batch; bumped on install and clear.
    pub batch_id: u64,
    pub items: Vec<PlayBatchItem>,
    pub active: usize,
    /// Active QA filter (`All` / `With detections` / `Empty` / `By class`) on the filmstrip and CSV.
    pub qa_filter: super::batch_qa::BatchQaFilter,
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

    /// Cancels an active sequential Run All and resets any `Running` item back to `Pending`.
    pub fn cancel(&mut self) -> bool {
        let was_running = std::mem::replace(&mut self.running, false);
        self.run_gen += 1;
        let _ = crate::local::Ticket::take(&self.line);
        for item in &mut self.items {
            if matches!(item.status, BatchItemStatus::Running) {
                item.status = BatchItemStatus::Pending;
            }
        }
        was_running
    }

    /// Clears the entire batch list and cancels any in-flight scan or Run All.
    pub fn clear(&mut self) {
        self.cancel();
        (self.batch_id, self.load_gen, self.active, self.qa_filter) =
            (self.batch_id + 1, self.load_gen + 1, 0, super::batch_qa::BatchQaFilter::All);
        self.items.clear();
    }

    /// Marks all completed/failed items back to `Pending` when model, device, or NMS IoU changes.
    pub fn invalidate_results(&mut self) {
        for item in &mut self.items {
            item.status = BatchItemStatus::Pending;
        }
    }

    /// Marks any completed item whose recorded NMS IoU differs from `iou` back to `Pending`.
    pub fn invalidate_mismatched_iou(&mut self, iou: f32) {
        let bits = iou.to_bits();
        for item in &mut self.items {
            if matches!(&item.status, BatchItemStatus::Done(res) if res.iou_bits != bits) {
                item.status = BatchItemStatus::Pending;
            }
        }
    }

    /// Marks any completed item whose fetched confidence floor or per-class map no longer matches.
    pub fn invalidate_for_thresholds(&mut self, conf: f32, per_class: &BTreeMap<u32, f32>) {
        for item in &mut self.items {
            if matches!(&item.status, BatchItemStatus::Done(res) if !thresholds_match(&res.per_class_conf, res.floor, conf, per_class))
            {
                item.status = BatchItemStatus::Pending;
            }
        }
    }

    /// Returns the fresh `BatchItemResult` for item `idx` if it matches current Playground params.
    #[allow(clippy::too_many_arguments)]
    pub fn fresh_result(
        &self,
        idx: usize,
        model_id: &str,
        iou: f32,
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
        iou: f32,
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
                    s.total_detections +=
                        filter_detections_with_per_class(&res.pred.boxes, conf, per_class, class_filter)
                            .len();
                }
                _ => {}
            }
        }
        s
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
    /// Persistent failure banner shown whenever the active batch item failed to load or decode.
    pub(super) fn play_batch_failed_banner(
        &self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if !self.play_batch.is_active() {
            return None;
        }
        let idx = self.play_batch.active;
        let item = self.play_batch.items.get(idx)?;
        let BatchItemStatus::Failed(msg) = &item.status else { return None };
        if self.play_image.as_ref().and_then(|i| i.batch_ref) == Some((self.play_batch.batch_id, idx)) {
            return None;
        }
        let detail = match self.play_image.as_ref() {
            Some(prev) => format!(
                "{msg} · Showing previous image ({}) until you retry or switch.",
                batch_tile_label(prev.name.as_ref())
            ),
            None => msg.clone(),
        };
        let retry = self.sec_btn(
            "play-batch-retry-active",
            "Retry",
            "icons/refresh-cw.svg",
            BtnState::Plain,
            window,
            cx,
            act(move |this, _, cx| this.select_play_batch_item(idx, cx)),
        );
        let next = self.sec_btn(
            "play-batch-skip-next",
            "Next image",
            "icons/chevron-right.svg",
            BtnState::Plain,
            window,
            cx,
            act(|this, _, cx| this.step_play_batch(1, cx)),
        );
        Some(
            surface(t.danger_muted, alpha(t.danger_fill, 0.35), radius::MD)
                .flex_none()
                .px(px(12.))
                .py(px(8.))
                .child(
                    between(10.)
                        .child(
                            col(2.)
                                .min_w_0()
                                .flex_1()
                                .child(
                                    text(ty::SM, t.danger_text)
                                        .child(format!("Could not load {}", item.name)),
                                )
                                .child(text(ty::XS, t.text_secondary).whitespace_normal().child(detail)),
                        )
                        .child(row(6.).flex_none().child(retry).child(next)),
                )
                .into_any_element(),
        )
    }

    /// Compact batch filmstrip rendered below the Playground stage when 2+ images are loaded.
    pub(super) fn play_batch_filmstrip(
        &mut self,
        t: &Theme,
        stage_w: f32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let total = self.play_batch.items.len();
        let active = self.play_batch.active.min(total.saturating_sub(1));
        let running = self.play_batch.running;
        let has_model = self.play_model.is_some();
        let eff_class = self.play_batch.effective_class(self.play_class);
        let summary = self.play_batch_summary();

        let prev_btn = self.icon_button(
            "play-batch-prev",
            "icons/chevron-left.svg",
            "Previous image (← or [)",
            window,
            cx,
            act(|this, _, cx| this.step_play_batch(-1, cx)),
        );
        let next_btn = self.icon_button(
            "play-batch-next",
            "icons/chevron-right.svg",
            "Next image (→ or ])",
            window,
            cx,
            act(|this, _, cx| this.step_play_batch(1, cx)),
        );
        let clear_btn = self.icon_button(
            "play-batch-clear",
            "icons/x.svg",
            "Close batch strip",
            window,
            cx,
            act(|this, _, cx| {
                this.clear_play_batch();
                cx.notify();
            }),
        );

        let run_disabled = !running && !has_model;
        if running && self.fh("play-batch-run-all", cx).is_focused(window) {
            window.focus(&self.fh("play-batch-cancel", cx));
        } else if !running && self.fh("play-batch-cancel", cx).is_focused(window) {
            window.focus(
                &self.fh(if run_disabled { "play-batch-run-all-disabled" } else { "play-batch-run-all" }, cx),
            );
        } else if !running {
            self.sync_disabled_focus("play-batch-run-all", !run_disabled, window, cx);
        }

        let compare_on = self.play_compare_on();
        let run_action = if running {
            self.play_btn(
                "play-batch-cancel",
                "Cancel",
                Btn::Danger,
                "icons/square.svg",
                BtnState::Tip("Cancel remaining batch inference".into(), Some("Esc")),
                window,
                cx,
                act(|this, _, cx| {
                    this.cancel_play_batch();
                    this.toast(Tone::Neutral, "Batch run cancelled", None, cx);
                    cx.notify();
                }),
            )
        } else {
            let all_fresh = has_model && summary.done == total && summary.failed == 0;
            let (label, _, _) = batch_action_labels(compare_on, all_fresh);
            let tip = if compare_on {
                "Run Model A sequentially across every batch image"
            } else {
                "Run the active model sequentially across every batch image"
            };
            let kind = if all_fresh || !has_model { Btn::Secondary } else { Btn::Primary };
            self.play_btn(
                "play-batch-run-all",
                label,
                kind,
                "icons/play.svg",
                opt_tip(has_model, tip, "Select a model first"),
                window,
                cx,
                act(move |this, _, cx| this.start_play_batch(all_fresh, cx)),
            )
        };

        let model_prefix = if compare_on { "Model A · " } else { "" };
        let status_label = if running {
            let cur = self
                .play_batch
                .items
                .iter()
                .position(|it| matches!(it.status, BatchItemStatus::Running))
                .map_or(summary.done + 1, |i| i + 1);
            format!("{model_prefix}Running {cur} / {total}…")
        } else if summary.failed > 0 {
            format!("{model_prefix}{} / {total} run · {} failed", summary.done, summary.failed)
        } else if summary.done > 0 {
            format!(
                "{model_prefix}{} / {total} run · {}",
                summary.done,
                plural(summary.total_detections, "det")
            )
        } else {
            format!("{total} images ready")
        };

        let qa_counts = self.play_batch_qa_counts();
        let filtered = self.play_batch_filtered_indices();
        let qa_filter_row = self.play_batch_qa_filter_row(t, &qa_counts, window, cx);
        let counter_label = if self.play_batch.qa_filter != super::batch_qa::BatchQaFilter::All {
            if filtered.is_empty() {
                format!("0 / 0 ({total} total)")
            } else if let Some(pos) = filtered.iter().position(|&i| i == active) {
                format!("{} / {} ({total} total)", pos + 1, filtered.len())
            } else {
                format!("{} / {total} · {} match", active + 1, filtered.len())
            }
        } else {
            format!("{} / {total}", active + 1)
        };
        if !filtered.is_empty() && self.fh("play-batch-qa-reset", cx).is_focused(window) {
            window.focus(&self.fh("play-batch-qa-all", cx));
        }

        let max_tiles = batch_filmstrip_max_tiles(stage_w);
        let tile_row = if filtered.is_empty() {
            let show_all = self.sec_btn(
                "play-batch-qa-reset",
                "Show all",
                "",
                BtnState::Plain,
                window,
                cx,
                act(|this, w, cx| {
                    this.set_play_batch_qa_filter(super::batch_qa::BatchQaFilter::All, cx);
                    this.focus_key("play-batch-qa-all", w, cx);
                }),
            );
            row(8.)
                .h(px(32.))
                .child(text(ty::XS, t.text_tertiary).child("No batch images match this QA filter."))
                .child(show_all)
                .into_any_element()
        } else {
            let active_pos = filtered.iter().position(|&i| i == active).unwrap_or(0);
            let start =
                active_pos.saturating_sub(max_tiles / 2).min(filtered.len().saturating_sub(max_tiles));
            let tiles: Vec<AnyElement> = filtered[start..(start + max_tiles).min(filtered.len())]
                .iter()
                .map(|&idx| {
                    let item = &self.play_batch.items[idx];
                    let (is_cur, is_failed) =
                        (idx == active, matches!(item.status, BatchItemStatus::Failed(_)));
                    let (dot_color, count_str, tip_detail) = match &item.status {
                        BatchItemStatus::Pending => (t.text_disabled, "—".into(), "Not run yet".into()),
                        BatchItemStatus::Running => (t.accent_solid, "…".into(), "Detecting…".into()),
                        BatchItemStatus::Failed(err) => {
                            (t.danger_solid, "!".into(), format!("Failed: {err}"))
                        }
                        BatchItemStatus::Done(res) if self.play_res_is_fresh(res) => {
                            let n = self.play_filter_a(&res.pred.boxes, eff_class).len();
                            (t.success_solid, n.to_string(), plural(n, "detection"))
                        }
                        BatchItemStatus::Done(_) => {
                            (t.text_disabled, "—".into(), "Needs re-run for current settings".into())
                        }
                    };
                    let key = format!("play-batch-item-{idx}");
                    let el = surface(
                        if is_cur { t.bg_active } else { t.bg_raised },
                        if is_cur { t.accent_solid } else { alpha(t.line_default, 0.8) },
                        radius::SM,
                    )
                    .id(SharedString::from(key.clone()))
                    .tooltip(crate::controls::tip(format!("{} · {tip_detail}", item.name.as_ref()), None))
                    .w(px(124.))
                    .h(px(32.))
                    .flex_none()
                    .px(px(8.))
                    .cursor_pointer()
                    .hover(|s| s.border_color(if is_cur { t.accent_solid } else { t.line_strong }))
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(div().size(px(6.)).rounded_full().flex_none().bg(dot_color))
                    .child(
                        text(ty::XS, if is_cur { t.text_primary } else { t.text_secondary })
                            .font_family(crate::theme::MONO)
                            .font_weight(if is_cur { FontWeight::MEDIUM } else { FontWeight::NORMAL })
                            .flex_1()
                            .min_w_0()
                            .ellipsis()
                            .child(batch_tile_label(item.name.as_ref()).to_string()),
                    )
                    .child(
                        text(ty::XS, if is_failed { t.danger_text } else { t.text_tertiary })
                            .tnum()
                            .flex_none()
                            .child(count_str),
                    );
                    self.bind(
                        el,
                        &key,
                        radius::SM,
                        window,
                        cx,
                        act(move |this, _, cx| this.select_play_batch_item(idx, cx)),
                    )
                    .into_any_element()
                })
                .collect();
            row(6.).overflow_hidden().children(tiles).into_any_element()
        };

        col(6.)
            .id("play-batch-strip")
            .flex_none()
            .bg(t.bg_panel)
            .border_t_1()
            .border_color(t.line_subtle)
            .px(px(12.))
            .py(px(8.))
            .child(
                between(8.)
                    .child(
                        row(6.)
                            .min_w_0()
                            .child(prev_btn)
                            .child(
                                text(ty::SM, t.text_primary)
                                    .font_weight(FontWeight::MEDIUM)
                                    .tnum()
                                    .flex_none()
                                    .child(counter_label),
                            )
                            .child(next_btn)
                            .child(
                                text(
                                    ty::XS,
                                    if summary.failed > 0 && !running {
                                        t.danger_text
                                    } else {
                                        t.text_tertiary
                                    },
                                )
                                .tnum()
                                .min_w_0()
                                .ellipsis()
                                .child(status_label),
                            ),
                    )
                    .child(row(6.).flex_none().child(run_action).child(clear_btn)),
            )
            .child(qa_filter_row)
            .child(tile_row)
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::{batch_result, sbox, sbox_rect};
    use super::*;

    #[test]
    fn disambiguate_file_labels_expands_multi_level_collisions() {
        let paths = [
            PathBuf::from("lot-a/images/frame.png"),
            PathBuf::from("lot-b/images/frame.png"),
            PathBuf::from("lot-a/other/unique.png"),
        ];
        assert_eq!(
            disambiguate_file_labels(&paths).iter().map(|s| s.as_ref()).collect::<Vec<_>>(),
            vec!["lot-a/images/frame.png", "lot-b/images/frame.png", "unique.png"]
        );
    }

    #[test]
    fn folder_scanner_filters_supported_extensions_and_sorts_deterministically() {
        let dir = folo_test_support::TestDir::new("desktop-play-batch-scan");
        for f in ["z_img.JPG", "a_img.png", "m_img.webp", "b_img.bmp", "notes.txt", "anim.gif", "c.jpeg"] {
            std::fs::write(dir.path().join(f), b"x").unwrap();
        }
        std::fs::create_dir(dir.path().join("subdir.png")).unwrap();
        let (paths, truncated) = scan_image_folder(dir.path()).unwrap();
        assert_eq!(truncated, 0);
        assert_eq!(
            paths.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect::<Vec<_>>(),
            vec!["a_img.png", "b_img.bmp", "c.jpeg", "m_img.webp", "z_img.JPG"]
        );
    }

    #[test]
    fn batch_result_freshness_respects_model_iou_target_and_floor() {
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
            assert_eq!(res.matches_current(model, iou, target, conf, pc, e2e), want);
        }
    }

    #[test]
    fn batch_state_cancel_and_summary_filter_by_conf() {
        let mut st = PlayBatchState {
            items: vec![
                PlayBatchItem {
                    name: "shapes / a.png".into(),
                    source: PlayBatchSource::Dataset { dataset_id: "ds".into(), image_id: "i1".into() },
                    status: BatchItemStatus::Done(batch_result(
                        "m_1",
                        0.7,
                        0.05,
                        vec![sbox(0, "circle", 0.9), sbox_rect(1, "square", 0.2, [60., 10., 90., 40.])],
                    )),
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
        let s = st.summary(Some("m_1"), 0.7, None, 0.25, &BTreeMap::new(), None, false);
        assert_eq!((s.total, s.done, s.running, s.total_detections), (2, 1, 1, 1));
        assert!(st.cancel() && !st.running && matches!(st.items[1].status, BatchItemStatus::Pending));
    }
}
