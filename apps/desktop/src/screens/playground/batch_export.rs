//! Playground batch export serializers and export action bar: structured Batch JSON, RFC 4180
//! Batch Detections CSV (`filename,class,confidence,x1,y1,x2,y2,width,height`), and per-image
//! Batch Summary CSV (`filename,status,detection_count,classes,top_confidence,total_ms,width,height,error`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Window};

use super::batch::{BatchItemResult, BatchItemStatus, batch_tile_label};
use super::{box_class_name, opt_tip, safe_score, slugify, wrap_row};
use crate::api::{PredictResponse, ScoredBox, Timing};
use crate::app::{FoloApp, act};
use crate::ui::{counted, plural, push_csv_safe_text};

type BatchExportRows<'a> = (&'a str, &'a str, bool, Vec<(String, &'a BatchItemResult, Vec<&'a ScoredBox>)>);

/// One completed image entry included in a Playground batch export.
pub struct BatchImageExport<'a> {
    pub filename: &'a str,
    pub width: u32,
    pub height: u32,
    pub pred: &'a PredictResponse,
    pub boxes: &'a [&'a ScoredBox],
}

/// Suggested filename for a Playground batch export (`.json` or `.csv`).
pub fn batch_export_filename(model_name: &str, count: usize, ext: &str) -> String {
    format!("playground-batch-{count}-{}.{ext}", slugify(model_name, 48, "model"))
}

/// Formats completed Playground batch predictions as pretty-printed JSON.
#[allow(clippy::too_many_arguments)]
pub fn batch_detections_json(
    model: &str,
    model_id: &str,
    conf: f32,
    per_class_conf: Option<&BTreeMap<u32, f32>>,
    iou: Option<f32>,
    class_filter: Option<u32>,
    total_images: usize,
    entries: &[BatchImageExport<'_>],
) -> anyhow::Result<String> {
    #[derive(serde::Serialize)]
    struct ImageEntry<'a> {
        filename: &'a str,
        width: u32,
        height: u32,
        device: &'a str,
        cold: bool,
        timing: &'a Timing,
        detection_count: usize,
        detections: &'a [&'a ScoredBox],
    }
    #[derive(serde::Serialize)]
    struct BatchExport<'a> {
        mode: &'static str,
        model: &'a str,
        model_id: &'a str,
        conf: f32,
        #[serde(skip_serializing_if = "Option::is_none")]
        per_class_conf: Option<&'a BTreeMap<u32, f32>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        iou: Option<f32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        class_filter: Option<u32>,
        total_images: usize,
        exported_images: usize,
        total_detections: usize,
        images: Vec<ImageEntry<'a>>,
    }

    let images = entries
        .iter()
        .map(|e| ImageEntry {
            filename: e.filename,
            width: e.width,
            height: e.height,
            device: &e.pred.device,
            cold: e.pred.cold,
            timing: &e.pred.timing,
            detection_count: e.boxes.len(),
            detections: e.boxes,
        })
        .collect();
    Ok(serde_json::to_string_pretty(&BatchExport {
        mode: "batch",
        model,
        model_id,
        conf,
        per_class_conf: per_class_conf.filter(|m| !m.is_empty()),
        iou,
        class_filter,
        total_images,
        exported_images: entries.len(),
        total_detections: entries.iter().map(|e| e.boxes.len()).sum(),
        images,
    })?)
}

/// Formats completed Playground batch detections as RFC 4180 CSV with LF (`\n`) record endings.
pub fn batch_detections_csv(entries: &[BatchImageExport<'_>]) -> String {
    let mut out = String::from("filename,class,confidence,x1,y1,x2,y2,width,height\n");
    let fin = |v: f32| if v.is_finite() { v } else { 0.0 };
    for entry in entries {
        for b in entry.boxes {
            let (score, x1, y1, x2, y2) = (safe_score(b.score), fin(b.x1), fin(b.y1), fin(b.x2), fin(b.y2));
            push_csv_safe_text(&mut out, entry.filename);
            out.push(',');
            push_csv_safe_text(&mut out, &box_class_name(b));
            let _ = writeln!(
                out,
                ",{score:.4},{x1:.2},{y1:.2},{x2:.2},{y2:.2},{:.2},{:.2}",
                (x2 - x1).max(0.0),
                (y2 - y1).max(0.0)
            );
        }
    }
    out
}

/// One per-image row in the Playground Batch Summary CSV export.
#[derive(Clone, Debug, PartialEq)]
pub struct BatchSummaryRow {
    pub filename: String,
    pub status: &'static str,
    pub detection_count: Option<usize>,
    pub classes: String,
    pub top_confidence: Option<f32>,
    pub total_ms: Option<f64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub error: String,
}

impl BatchSummaryRow {
    fn empty(filename: String, status: &'static str) -> Self {
        Self {
            filename,
            status,
            detection_count: None,
            classes: String::new(),
            top_confidence: None,
            total_ms: None,
            width: None,
            height: None,
            error: String::new(),
        }
    }
}

/// Suggested filename for a Playground Batch Summary CSV export.
pub fn batch_summary_export_filename(model_name: &str, count: usize) -> String {
    batch_export_filename(model_name, count, "csv").replacen(
        "playground-batch-",
        "playground-batch-summary-",
        1,
    )
}

/// Formats per-image Playground batch summary rows as RFC 4180 CSV (CRLF record separators).
pub fn batch_summary_csv(rows: &[BatchSummaryRow]) -> String {
    let mut out = String::from(
        "filename,status,detection_count,classes,top_confidence,total_ms,width,height,error\r\n",
    );
    for r in rows {
        push_csv_safe_text(&mut out, &r.filename);
        out.push(',');
        push_csv_safe_text(&mut out, r.status);
        out.push(',');
        if let Some(n) = r.detection_count {
            let _ = write!(out, "{n}");
        }
        out.push(',');
        push_csv_safe_text(&mut out, &r.classes);
        out.push(',');
        if let Some(c) = r.top_confidence.filter(|v| v.is_finite()) {
            let _ = write!(out, "{:.4}", c.clamp(0.0, 1.0));
        }
        out.push(',');
        if let Some(ms) = r.total_ms.filter(|v| v.is_finite()) {
            let _ = write!(out, "{ms:.2}");
        }
        out.push(',');
        if let Some(w) = r.width {
            let _ = write!(out, "{w}");
        }
        out.push(',');
        if let Some(h) = r.height {
            let _ = write!(out, "{h}");
        }
        out.push(',');
        push_csv_safe_text(&mut out, &r.error);
        out.push_str("\r\n");
    }
    out
}

impl FoloApp {
    /// True when at least one fresh completed batch image is ready for Batch JSON / Batch CSV export.
    pub(crate) fn has_play_batch_export(&self) -> bool {
        if !self.play_batch.is_active() {
            return false;
        }
        let e2e = self.play_e2e();
        self.play_batch
            .items
            .iter()
            .any(|it| matches!(&it.status, BatchItemStatus::Done(res) if self.play_res_is_fresh(res, e2e)))
    }

    fn collect_batch_export_rows(&self) -> Option<BatchExportRows<'_>> {
        if !self.play_batch.is_active() {
            return None;
        }
        let model_id = self.play_model.as_deref()?;
        let model_name = self.play_shown_model().map(|m| m.name.as_str()).unwrap_or(model_id);
        let eff_class = self.play_batch.effective_class(self.play_class);
        let e2e = self.play_e2e();
        let owned: Vec<_> = self
            .play_batch
            .items
            .iter()
            .filter_map(|item| match &item.status {
                BatchItemStatus::Done(res) if self.play_res_is_fresh(res, e2e) => Some((
                    batch_tile_label(item.name.as_ref()).to_string(),
                    res,
                    self.play_filter_a(&res.pred.boxes, eff_class),
                )),
                _ => None,
            })
            .collect();
        (!owned.is_empty()).then_some((model_name, model_id, e2e, owned))
    }

    fn with_batch_entries<T>(
        &self,
        ext: &str,
        f: impl FnOnce(&str, &str, bool, &[BatchImageExport<'_>]) -> T,
    ) -> Option<(T, String, String)> {
        let (model_name, model_id, e2e, owned) = self.collect_batch_export_rows()?;
        let entries: Vec<_> = owned
            .iter()
            .map(|(fname, res, boxes)| BatchImageExport {
                filename: fname,
                width: res.width,
                height: res.height,
                pred: &res.pred,
                boxes,
            })
            .collect();
        let total_dets: usize = entries.iter().map(|e| e.boxes.len()).sum();
        let out = f(model_name, model_id, e2e, &entries);
        Some((
            out,
            batch_export_filename(model_name, entries.len(), ext),
            format!(
                "{} · {}",
                counted(entries.len() as u64, "image", "images"),
                plural(total_dets, "detection")
            ),
        ))
    }

    /// Builds the Batch JSON payload, suggested filename, and summary string from fresh batch results.
    pub(crate) fn build_play_batch_export_json(&self) -> Option<anyhow::Result<(String, String, String)>> {
        let (res, fname, summary) =
            self.with_batch_entries("json", |model_name, model_id, e2e, entries| {
                batch_detections_json(
                    model_name,
                    model_id,
                    self.play_conf,
                    Some(&self.play_thresholds.per_class),
                    (!e2e).then_some(self.play_iou),
                    self.play_batch.effective_class(self.play_class),
                    self.play_batch.items.len(),
                    entries,
                )
            })?;
        Some(res.map(|s| (s, fname, summary)))
    }

    /// Builds the Batch CSV payload, suggested filename, and summary string from fresh batch results.
    pub(crate) fn build_play_batch_export_csv(&self) -> Option<(String, String, String)> {
        self.with_batch_entries("csv", |_, _, _, entries| batch_detections_csv(entries))
    }

    /// Builds the per-image Batch Summary CSV payload respecting the active Batch QA filter.
    pub(crate) fn build_play_batch_summary_csv(&self) -> Option<(String, String, String)> {
        if !self.play_batch.is_active() {
            return None;
        }
        let filtered = self.play_batch_filtered_indices();
        if filtered.is_empty() {
            return None;
        }
        let model_name = self
            .play_shown_model()
            .map(|m| m.name.as_str())
            .or(self.play_model.as_deref())
            .unwrap_or("model");
        let eff_class = self.play_batch.effective_class(self.play_class);
        let e2e = self.play_e2e();
        let rows: Vec<BatchSummaryRow> = filtered
            .into_iter()
            .map(|idx| {
                let item = &self.play_batch.items[idx];
                let filename = batch_tile_label(item.name.as_ref()).to_string();
                match &item.status {
                    BatchItemStatus::Done(res) if self.play_res_is_fresh(res, e2e) => {
                        let vis = self.play_filter_a(&res.pred.boxes, eff_class);
                        let (mut names, mut top) = (BTreeSet::new(), None::<f32>);
                        for b in &vis {
                            names.insert(box_class_name(b).into_owned());
                            if b.score.is_finite() {
                                top = Some(top.map_or(b.score, |p| p.max(b.score)));
                            }
                        }
                        BatchSummaryRow {
                            filename,
                            status: "done",
                            detection_count: Some(vis.len()),
                            classes: names.into_iter().collect::<Vec<_>>().join("; "),
                            top_confidence: top,
                            total_ms: Some(res.pred.timing.total_ms),
                            width: Some(res.width),
                            height: Some(res.height),
                            error: String::new(),
                        }
                    }
                    BatchItemStatus::Done(res) => BatchSummaryRow {
                        width: Some(res.width),
                        height: Some(res.height),
                        ..BatchSummaryRow::empty(filename, "stale")
                    },
                    BatchItemStatus::Pending => BatchSummaryRow::empty(filename, "pending"),
                    BatchItemStatus::Running => BatchSummaryRow::empty(filename, "running"),
                    BatchItemStatus::Failed(msg) => {
                        BatchSummaryRow { error: msg.clone(), ..BatchSummaryRow::empty(filename, "failed") }
                    }
                }
            })
            .collect();
        Some((
            batch_summary_csv(&rows),
            batch_summary_export_filename(model_name, rows.len()),
            counted(rows.len() as u64, "image", "images"),
        ))
    }

    /// Renders the **Batch JSON**, **Batch CSV**, and **Summary CSV** export buttons with focus continuity.
    pub(super) fn play_batch_export_row(&self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let has_batch = self.has_play_batch_export();
        let filtered_n = self.play_batch_filtered_indices().len();
        let has_summary = self.play_batch.is_active() && filtered_n > 0;
        let compare_on = self.play_compare_on();
        let (_, json_lbl, csv_lbl) = super::batch::batch_action_labels(compare_on, false);
        let (summary_lbl, json_tip, csv_tip, dis_tip, tag) = if compare_on {
            (
                "Summary CSV (A)",
                "Save completed Model A batch detections as JSON",
                "Save completed Model A batch detections as CSV",
                "Run Model A on at least one batch image first",
                "Model A ",
            )
        } else {
            (
                "Summary CSV",
                "Save completed batch detections as JSON",
                "Save completed batch detections as CSV",
                "Run at least one batch image first",
                "",
            )
        };
        let summary_tip = if self.play_batch.qa_filter == super::batch_qa::BatchQaFilter::All {
            format!(
                "Save per-image {tag}batch summary CSV ({})",
                counted(filtered_n as u64, "image", "images")
            )
        } else {
            format!(
                "Save filtered per-image {tag}batch summary CSV ({} matching QA filter)",
                counted(filtered_n as u64, "image", "images")
            )
        };
        for (key, enabled) in [
            ("play-export-batch-json", has_batch),
            ("play-export-batch-csv", has_batch),
            ("play-export-batch-summary-csv", has_summary),
        ] {
            self.sync_disabled_focus(key, enabled, window, cx);
        }
        wrap_row(6.)
            .child(self.sec_btn(
                "play-export-batch-json",
                json_lbl,
                "icons/file-text.svg",
                opt_tip(has_batch, json_tip, dis_tip),
                window,
                cx,
                act(|this, _, cx| this.export_play_batch_json(cx)),
            ))
            .child(self.sec_btn(
                "play-export-batch-csv",
                csv_lbl,
                "icons/download.svg",
                opt_tip(has_batch, csv_tip, dis_tip),
                window,
                cx,
                act(|this, _, cx| this.export_play_batch_csv(cx)),
            ))
            .child(self.sec_btn(
                "play-export-batch-summary-csv",
                summary_lbl,
                "icons/download.svg",
                opt_tip(has_summary, summary_tip, "No batch images match the active QA filter"),
                window,
                cx,
                act(|this, _, cx| this.export_play_batch_summary_csv(cx)),
            ))
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::{fake_pred, sbox_rect};
    use super::*;

    #[test]
    fn batch_csv_formats_required_columns_and_escapes_special_characters() {
        let b1 = sbox_rect(0, "stop, \"sign\"", 0.91234, [10.5, 20.0, 110.25, 70.5]);
        let b2 = sbox_rect(2, "", f32::NAN, [50.0, 40.0, 30.0, 60.0]);
        let (p1, p2) = (fake_pred("m_1", 9.5, vec![b1.clone(), b2.clone()]), fake_pred("m_1", 9.5, vec![]));
        let (r1, r2): (Vec<_>, Vec<&ScoredBox>) = (vec![&b1, &b2], vec![]);
        let entries = [
            BatchImageExport { filename: "dir/img, 01.jpg", width: 640, height: 480, pred: &p1, boxes: &r1 },
            BatchImageExport { filename: "empty.png", width: 320, height: 240, pred: &p2, boxes: &r2 },
        ];
        assert_eq!(
            batch_detections_csv(&entries).lines().collect::<Vec<_>>(),
            vec![
                "filename,class,confidence,x1,y1,x2,y2,width,height",
                "\"dir/img, 01.jpg\",\"stop, \"\"sign\"\"\",0.9123,10.50,20.00,110.25,70.50,99.75,50.50",
                "\"dir/img, 01.jpg\",class 2,0.0000,50.00,40.00,30.00,60.00,0.00,20.00",
            ]
        );
    }

    #[test]
    fn batch_json_serializes_summary_and_per_image_entries() {
        let b1 = sbox_rect(0, "circle", 0.88, [12.0, 14.0, 64.0, 80.0]);
        let (p1, p2) = (fake_pred("m_1", 9.5, vec![b1.clone()]), fake_pred("m_1", 9.5, vec![]));
        let (r1, r2): (Vec<_>, Vec<&ScoredBox>) = (vec![&b1], vec![]);
        let entries = [
            BatchImageExport { filename: "a.jpg", width: 640, height: 480, pred: &p1, boxes: &r1 },
            BatchImageExport { filename: "b.jpg", width: 640, height: 480, pred: &p2, boxes: &r2 },
        ];
        let v: serde_json::Value = serde_json::from_str(
            &batch_detections_json("folo-n", "m_1", 0.25, None, Some(0.7), None, 3, &entries).unwrap(),
        )
        .unwrap();
        assert!(
            v["mode"] == "batch"
                && v["model"] == "folo-n"
                && v["total_images"] == 3
                && v["exported_images"] == 2
                && v["total_detections"] == 1
        );
        assert!(v["images"][0]["filename"] == "a.jpg" && v["images"][0]["detection_count"] == 1);
        assert!(v["images"][1]["filename"] == "b.jpg" && v["images"][1]["detection_count"] == 0);
        assert_eq!(batch_export_filename("folo-n v1.2", 6, "csv"), "playground-batch-6-folo-n-v1-2.csv");
        assert_eq!(
            batch_summary_export_filename("folo-n v1.2", 4),
            "playground-batch-summary-4-folo-n-v1-2.csv"
        );
    }

    #[test]
    fn batch_summary_csv_formats_all_columns_and_protects_against_formulas() {
        let rows = [
            BatchSummaryRow {
                filename: "=cmd.png".into(),
                status: "done",
                detection_count: Some(2),
                classes: "circle; square".into(),
                top_confidence: Some(0.94218),
                total_ms: Some(12.345),
                width: Some(640),
                height: Some(480),
                error: String::new(),
            },
            BatchSummaryRow {
                error: "+decode failed".into(),
                ..BatchSummaryRow::empty("broken, file.jpg".into(), "failed")
            },
        ];
        let csv = batch_summary_csv(&rows);
        let hdr = "filename,status,detection_count,classes,top_confidence,total_ms,width,height,error";
        assert!(csv.starts_with(&format!("{hdr}\r\n")) && csv.ends_with("\r\n"));
        assert_eq!(
            csv.split("\r\n").filter(|l| !l.is_empty()).collect::<Vec<_>>(),
            vec![
                hdr,
                "'=cmd.png,done,2,circle; square,0.9422,12.35,640,480,",
                "\"broken, file.jpg\",failed,,,,,,,'+decode failed"
            ]
        );
        let ml = batch_summary_csv(&[BatchSummaryRow {
            error: "line1\nline2".into(),
            ..BatchSummaryRow::empty("a.png".into(), "failed")
        }]);
        assert_eq!(ml, format!("{hdr}\r\na.png,failed,,,,,,,\"line1\nline2\"\r\n"));
    }
}
