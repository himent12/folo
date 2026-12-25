//! Playground batch export serializers: structured Batch JSON, RFC 4180 Batch Detections CSV,
//! and per-image Batch Summary CSV.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use super::batch::{BatchItemResult, BatchItemStatus, batch_tile_label};
use super::{box_class_name, safe_score, slugify};
use crate::api::{PredictResponse, ScoredBox, Timing};
use crate::app::FoloApp;
use crate::ui::{counted, plural, push_csv_safe_text};

type BatchExportRows<'a> = (&'a str, &'a str, bool, Vec<(String, &'a BatchItemResult, Vec<&'a ScoredBox>)>);

/// One completed image entry included in a Playground batch export.
pub struct BatchImageExport<'a> {
    pub truncated: bool,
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

/// Suggested filename for a Playground Batch Summary CSV export.
pub fn batch_summary_export_filename(model_name: &str, count: usize) -> String {
    batch_export_filename(model_name, count, "csv").replacen(
        "playground-batch-",
        "playground-batch-summary-",
        1,
    )
}

/// Formats completed Playground batch predictions as pretty-printed JSON.
#[allow(clippy::too_many_arguments)]
pub fn batch_detections_json(
    inference: Option<super::inference::Enhancement>,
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
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        truncated: bool,
        detections: &'a [&'a ScoredBox],
    }
    #[derive(serde::Serialize)]
    struct BatchExport<'a> {
        #[serde(skip_serializing_if = "Option::is_none")]
        inference: Option<super::inference::Enhancement>,
        #[serde(skip_serializing_if = "Option::is_none")]
        effective: Option<&'a crate::api::EffectiveInference>,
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
        #[serde(skip_serializing_if = "Option::is_none")]
        truncated_images: Option<usize>,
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
            truncated: e.truncated,
            detections: e.boxes,
        })
        .collect();
    let truncated = entries.iter().filter(|e| e.truncated).count();
    let effective = entries.first().and_then(|e| e.pred.effective.as_deref());
    Ok(serde_json::to_string_pretty(&BatchExport {
        truncated_images: (truncated > 0).then_some(truncated),
        inference,
        effective,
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
    let include_flag = entries.iter().any(|e| e.truncated);
    let mut out = String::from("filename,class,confidence,x1,y1,x2,y2,width,height");
    out.push_str(if include_flag { ",truncated\n" } else { "\n" });
    let fin = |v: f32| if v.is_finite() { v } else { 0.0 };
    for entry in entries {
        if entry.truncated && entry.boxes.is_empty() {
            push_csv_safe_text(&mut out, entry.filename);
            out.push_str(",,,,,,,,,true\n");
        }
        for b in entry.boxes {
            let (s, x1, y1, x2, y2) = (safe_score(b.score), fin(b.x1), fin(b.y1), fin(b.x2), fin(b.y2));
            push_csv_safe_text(&mut out, entry.filename);
            out.push(',');
            push_csv_safe_text(&mut out, &box_class_name(b));
            let _ = writeln!(
                out,
                ",{s:.4},{x1:.2},{y1:.2},{x2:.2},{y2:.2},{:.2},{:.2}{}",
                (x2 - x1).max(0.0),
                (y2 - y1).max(0.0),
                if !include_flag {
                    ""
                } else if entry.truncated {
                    ",true"
                } else {
                    ",false"
                }
            );
        }
    }
    out
}

/// One per-image row in the Playground Batch Summary CSV export.
#[derive(Clone, Debug, Default, PartialEq)]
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
        Self { filename, status, ..Default::default() }
    }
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
        let _ = write!(out, ",{},", r.detection_count.map_or(String::new(), |n| n.to_string()));
        push_csv_safe_text(&mut out, &r.classes);
        let top = r
            .top_confidence
            .filter(|v| v.is_finite())
            .map_or(String::new(), |c| format!("{:.4}", c.clamp(0., 1.)));
        let ms = r.total_ms.filter(|v| v.is_finite()).map_or(String::new(), |v| format!("{v:.2}"));
        let [w, h] = [r.width, r.height].map(|v| v.map_or(String::new(), |n| n.to_string()));
        let _ = write!(out, ",{top},{ms},{w},{h},");
        push_csv_safe_text(&mut out, &r.error);
        out.push_str("\r\n");
    }
    out
}

impl FoloApp {
    /// True when at least one fresh completed batch image is ready for Batch JSON / Batch CSV export.
    pub(crate) fn has_play_batch_export(&self) -> bool {
        self.play_batch.is_active() && {
            let e2e = self.play_e2e();
            self.play_batch.items.iter().any(
                |it| matches!(&it.status, BatchItemStatus::Done(res) if self.play_res_is_fresh(res, e2e)),
            )
        }
    }

    fn collect_batch_export_rows(&self) -> Option<BatchExportRows<'_>> {
        if !self.play_batch.is_active() {
            return None;
        }
        let model_id = self.play_model.as_deref()?;
        let model_name = self.play_shown_model().map(|m| m.name.as_str()).unwrap_or(model_id);
        let (eff_class, e2e) = (self.play_batch.effective_class(self.play_class), self.play_e2e());
        let owned: Vec<_> = self
            .play_batch
            .items
            .iter()
            .filter_map(|item| match &item.status {
                BatchItemStatus::Done(res) if self.play_res_is_fresh(res, e2e) => Some((
                    batch_tile_label(item.name.as_ref()).to_string(),
                    res.as_ref(),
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
                truncated: super::inference::possibly_truncated(
                    res.candidate_cutoff,
                    self.play_conf,
                    &res.per_class_conf,
                ),
                width: res.width,
                height: res.height,
                pred: &res.pred,
                boxes,
            })
            .collect();
        let total_dets: usize = entries.iter().map(|e| e.boxes.len()).sum();
        let note = if entries.iter().any(|e| e.truncated) { " · Candidate limit reached" } else { "" };
        Some((
            f(model_name, model_id, e2e, &entries),
            batch_export_filename(model_name, entries.len(), ext),
            format!(
                "{} · {}{note}",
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
                    self.play_inference.active(),
                    model_name,
                    model_id,
                    self.play_conf,
                    Some(&self.play_thresholds.per_class),
                    (!e2e).then(|| {
                        entries
                            .first()
                            .and_then(|e| e.pred.effective.as_ref())
                            .map_or(self.play_iou, |e| e.iou)
                    }),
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
        let (eff_class, e2e) = (self.play_batch.effective_class(self.play_class), self.play_e2e());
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
                            status: if super::inference::possibly_truncated(
                                res.candidate_cutoff,
                                self.play_conf,
                                &res.per_class_conf,
                            ) {
                                "truncated"
                            } else {
                                "done"
                            },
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
}

#[cfg(test)]
mod tests {
    use super::super::test_util::{fake_pred, sbox_rect};
    use super::*;

    fn exp<'a>(
        filename: &'a str,
        width: u32,
        height: u32,
        pred: &'a PredictResponse,
        boxes: &'a [&'a ScoredBox],
    ) -> BatchImageExport<'a> {
        BatchImageExport { filename, width, height, pred, boxes, truncated: false }
    }

    #[test]
    fn batch_csv_json_and_summary_csv_exports() {
        let (b1, b2, b3) = (
            sbox_rect(0, "stop, \"sign\"", 0.91234, [10.5, 20.0, 110.25, 70.5]),
            sbox_rect(2, "", f32::NAN, [50.0, 40.0, 30.0, 60.0]),
            sbox_rect(0, "circle", 0.88, [12.0, 14.0, 64.0, 80.0]),
        );
        let (p1, p2, p3) = (
            fake_pred("m_1", 9.5, vec![b1.clone(), b2.clone()]),
            fake_pred("m_1", 9.5, vec![]),
            fake_pred("m_1", 9.5, vec![b3.clone()]),
        );
        let (r1, r2, r3): (Vec<_>, Vec<&ScoredBox>, Vec<_>) = (vec![&b1, &b2], vec![], vec![&b3]);
        assert_eq!(
            batch_detections_csv(&[
                exp("dir/img, 01.jpg", 640, 480, &p1, &r1),
                exp("empty.png", 320, 240, &p2, &r2)
            ])
            .lines()
            .collect::<Vec<_>>(),
            [
                "filename,class,confidence,x1,y1,x2,y2,width,height",
                "\"dir/img, 01.jpg\",\"stop, \"\"sign\"\"\",0.9123,10.50,20.00,110.25,70.50,99.75,50.50",
                "\"dir/img, 01.jpg\",class 2,0.0000,50.00,40.00,30.00,60.00,0.00,20.00",
            ]
        );
        let mut capped = exp("dense.jpg", 640, 480, &p3, &r3);
        capped.truncated = true;
        let mut empty = exp("empty.jpg", 640, 480, &p3, &[]);
        empty.truncated = true;
        let csv = batch_detections_csv(&[capped, empty]);
        assert!(csv.starts_with("filename,class,confidence,x1,y1,x2,y2,width,height,truncated\n"));
        assert!(csv.ends_with("empty.jpg,,,,,,,,,true\n"));
        assert!(csv.lines().skip(1).all(|row| row.ends_with(",true")));
        let mut capped = exp("dense.jpg", 640, 480, &p3, &r3);
        capped.truncated = true;
        let json = batch_detections_json(None, "model", "id", 0.25, None, None, None, 1, &[capped]).unwrap();
        let output: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(output["truncated_images"], 1);
        assert_eq!(output["images"][0]["truncated"], true);
        let raw = batch_detections_json(
            None,
            "folo-n",
            "m_1",
            0.3,
            None,
            Some(0.7),
            None,
            3,
            &[exp("a.jpg", 640, 480, &p3, &r3), exp("b.jpg", 640, 480, &p2, &r2)],
        )
        .unwrap();
        assert!(raw.contains("\"conf\": 0.3,") && raw.contains("\"iou\": 0.7,"));
        assert!(!raw.contains("\"per_class_conf\"") && !raw.contains("\"class_filter\""));
        assert!(raw.find("\"mode\"").unwrap() < raw.find("\"conf\"").unwrap());
        assert!(raw.find("\"conf\"").unwrap() < raw.find("\"images\"").unwrap());
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert!(
            v["mode"] == "batch"
                && v["model"] == "folo-n"
                && v["total_images"] == 3
                && v["exported_images"] == 2
                && v["total_detections"] == 1
                && v["images"][0]["filename"] == "a.jpg"
                && v["images"][0]["detection_count"] == 1
                && v["images"][1]["filename"] == "b.jpg"
                && v["images"][1]["detection_count"] == 0
        );
        assert_eq!(batch_export_filename("folo-n v1.2", 6, "csv"), "playground-batch-6-folo-n-v1-2.csv");
        assert_eq!(
            batch_summary_export_filename("folo-n v1.2", 4),
            "playground-batch-summary-4-folo-n-v1-2.csv"
        );

        let rows = [
            BatchSummaryRow {
                detection_count: Some(2),
                classes: "circle; square".into(),
                top_confidence: Some(0.94218),
                total_ms: Some(12.345),
                width: Some(640),
                height: Some(480),
                ..BatchSummaryRow::empty("=cmd.png".into(), "done")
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
            [
                hdr,
                "'=cmd.png,done,2,circle; square,0.9422,12.35,640,480,",
                "\"broken, file.jpg\",failed,,,,,,,'+decode failed"
            ]
        );
        assert_eq!(
            batch_summary_csv(&[BatchSummaryRow {
                error: "line1\nline2".into(),
                ..BatchSummaryRow::empty("a.png".into(), "failed")
            }]),
            format!("{hdr}\r\na.png,failed,,,,,,,\"line1\nline2\"\r\n")
        );
    }
}
