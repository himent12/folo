//! Dataset Health & Class-Balance Report Export (RFC 4180 CSV with formula-injection protection
//! and structured JSON), reusing `ClassBalanceSummary` and `health_checks`.

use std::collections::BTreeMap;

use folo_ui::{AnyElement, Context, IntoElement, ParentElement, StatefulInteractiveElement, Styled, Window};

use super::balance::{BalanceSeverity, ClassBalanceSummary};
use super::health::{Severity, health_checks};
use super::{ScreenDivExt, UNDERREPRESENTED_BOXES, hwrap, tip0, xs};
use crate::api::{Dataset, DatasetStats, IssueCounts, Label, SplitsExt};
use crate::app::{FoloApp, act, export_default_dir, picked_save};
use crate::screens::playground::write_export_bytes;
use crate::theme::theme;
use crate::ui::*;

/// One row of the sorted per-class distribution in a dataset health report.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct DatasetClassReportRow {
    pub class_id: u32,
    pub name: String,
    pub boxes: u64,
    pub share_pct: f64,
    pub status: &'static str,
}

fn severity_str(s: Severity) -> &'static str {
    match s {
        Severity::Danger => "danger",
        Severity::Warning => "warning",
        Severity::Ok => "ok",
        Severity::Info => "info",
    }
}

fn balance_severity_str(s: BalanceSeverity) -> &'static str {
    match s {
        BalanceSeverity::SingleOrEmpty => "single_or_empty",
        BalanceSeverity::Balanced => "balanced",
        BalanceSeverity::Skewed => "skewed",
        BalanceSeverity::Severe => "severe",
    }
}

/// Builds the per-class distribution sorted by `boxes DESC, class_id ASC`.
pub fn sorted_class_distribution(ds: &Dataset, s: &DatasetStats) -> Vec<DatasetClassReportRow> {
    let total_boxes: u64 = (0..ds.classes.len()).map(|i| s.class_counts.get(i).copied().unwrap_or(0)).sum();
    let denom = total_boxes.max(1) as f64;
    let mut rows: Vec<DatasetClassReportRow> = ds
        .classes
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let boxes = s.class_counts.get(i).copied().unwrap_or(0);
            let share_pct = if total_boxes > 0 { (boxes as f64 / denom) * 100.0 } else { 0.0 };
            let status = match boxes {
                0 => "zero_boxes",
                b if b < UNDERREPRESENTED_BOXES => "underrepresented",
                _ => "ok",
            };
            DatasetClassReportRow { class_id: i as u32, name: name.clone(), boxes, share_pct, status }
        })
        .collect();
    rows.sort_by(|a, b| b.boxes.cmp(&a.boxes).then_with(|| a.class_id.cmp(&b.class_id)));
    rows
}

/// Suggested filename for a dataset health report (`<slug>-health-report.csv` / `.json`).
pub fn dataset_report_filename(ds: &Dataset, ext: &str) -> String {
    let raw = if ds.name.trim().is_empty() { ds.id.as_str() } else { ds.name.as_str() };
    let slug: String = raw
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("-")
        .chars()
        .take(64)
        .collect();
    let slug = slug.trim_end_matches('-');
    let slug = if slug.is_empty() { "dataset" } else { slug };
    format!("{slug}-health-report.{ext}")
}

#[allow(clippy::too_many_arguments)]
fn push_report_row(
    out: &mut String,
    section: &str,
    key: &str,
    value: &str,
    count: Option<u64>,
    share_pct: Option<f64>,
    severity: &str,
    detail: &str,
) {
    use std::fmt::Write;
    for s in [section, key, value] {
        push_csv_safe_text(out, s);
        out.push(',');
    }
    if let Some(c) = count {
        let _ = write!(out, "{c}");
    }
    out.push(',');
    if let Some(p) = share_pct.filter(|v| v.is_finite()) {
        let _ = write!(out, "{p:.2}");
    }
    out.push(',');
    push_csv_safe_text(out, severity);
    out.push(',');
    push_csv_safe_text(out, detail);
    out.push_str("\r\n");
}

/// Builds a unified RFC 4180 CSV dataset health & class-balance report with formula-injection protection.
pub fn build_dataset_health_csv(ds: &Dataset, stats: &DatasetStats, issues: Option<&IssueCounts>) -> String {
    let summary = ClassBalanceSummary::compute(ds, stats);
    let findings = health_checks(ds, stats, issues);
    let classes = sorted_class_distribution(ds, stats);

    let mut out = String::from("section,key,value,count,share_pct,severity,detail\r\n");
    let mut row = |sec: &str, k: &str, v: &str, cnt, pct, sev: &str, det: &str| {
        push_report_row(&mut out, sec, k, v, cnt, pct, sev, det);
    };
    let ratio_str = summary.imbalance_ratio.map(|r| format!("{r:.1}x")).unwrap_or_default();
    let empty_sev = if summary.empty_share > 0.10 { "warning" } else { "ok" };
    let broken_sev = if stats.broken_labels > 0 { "danger" } else { "ok" };
    for (k, v, cnt, pct, sev) in [
        ("dataset_id", ds.id.as_str(), None, None, ""),
        ("dataset_name", ds.name.as_str(), None, None, ""),
        ("format", ds.format.label(), None, None, ""),
        ("total_images", "", Some(summary.total_images), None, ""),
        ("total_boxes", "", Some(summary.total_boxes), None, ""),
        ("class_count", "", Some(ds.classes.len() as u64), None, ""),
        ("empty_images", "", Some(summary.empty_images), Some(summary.empty_share * 100.0), empty_sev),
        ("broken_labels", "", Some(stats.broken_labels), None, broken_sev),
        ("imbalance_ratio", ratio_str.as_str(), None, None, balance_severity_str(summary.severity)),
    ] {
        row("summary", k, v, cnt, pct, sev, "");
    }
    let img_denom = summary.total_images.max(1) as f64;
    for (split_name, n) in [("train", ds.splits.train), ("val", ds.splits.val), ("test", ds.splits.test)] {
        let pct = if summary.total_images > 0 { (n as f64 / img_denom) * 100.0 } else { 0.0 };
        row("split", split_name, "", Some(n), Some(pct), "", "");
    }
    for r in &classes {
        let det = if r.boxes == 0 {
            "No boxes in dataset"
        } else if r.boxes < UNDERREPRESENTED_BOXES {
            "Under 100 boxes"
        } else {
            ""
        };
        row("class", &r.class_id.to_string(), &r.name, Some(r.boxes), Some(r.share_pct), r.status, det);
    }
    for f in &findings {
        row("finding", &f.short, "", None, None, severity_str(f.severity), f.detail);
    }
    if let Some(c) = issues {
        for (k, v, sev) in
            [("errors", c.error, "error"), ("warnings", c.warning, "warning"), ("info", c.info, "info")]
        {
            row("check_issues", k, "", Some(v), None, sev, "");
        }
        let sorted_kinds: BTreeMap<&str, u64> = c.by_kind.iter().map(|(k, &v)| (k.as_str(), v)).collect();
        for (kind, count) in sorted_kinds {
            row("check_issue_kind", kind, "", Some(count), None, "", "");
        }
    }
    out
}

/// Builds a structured JSON dataset health & class-balance report.
pub fn build_dataset_health_json(
    ds: &Dataset,
    stats: &DatasetStats,
    issues: Option<&IssueCounts>,
) -> anyhow::Result<String> {
    #[derive(serde::Serialize)]
    struct DatasetMeta<'a> {
        id: &'a str,
        name: &'a str,
        path: &'a str,
        format: &'a str,
        created: &'a str,
    }
    #[derive(serde::Serialize)]
    struct SplitBreakdown {
        train: u64,
        val: u64,
        test: u64,
        total: u64,
    }
    #[derive(serde::Serialize)]
    struct SummaryExport {
        total_images: u64,
        total_boxes: u64,
        class_count: usize,
        empty_images: u64,
        empty_share_pct: f64,
        broken_labels: u64,
        imbalance_ratio: Option<f64>,
        balance_severity: &'static str,
        dominant_class: Option<String>,
        rarest_class: Option<String>,
        zero_box_classes: Vec<String>,
        underrepresented_class_count: usize,
    }
    #[derive(serde::Serialize)]
    struct FindingExport<'a> {
        severity: &'static str,
        summary: &'a str,
        detail: &'static str,
    }
    #[derive(serde::Serialize)]
    struct IssuesExport<'a> {
        error: u64,
        warning: u64,
        info: u64,
        by_kind: BTreeMap<&'a str, u64>,
    }
    #[derive(serde::Serialize)]
    struct Payload<'a> {
        dataset: DatasetMeta<'a>,
        summary: SummaryExport,
        splits: SplitBreakdown,
        classes: Vec<DatasetClassReportRow>,
        health_findings: Vec<FindingExport<'a>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        check_issues: Option<IssuesExport<'a>>,
    }

    let summary = ClassBalanceSummary::compute(ds, stats);
    let findings = health_checks(ds, stats, issues);
    let payload = Payload {
        dataset: DatasetMeta {
            id: &ds.id,
            name: &ds.name,
            path: &ds.path,
            format: ds.format.label(),
            created: &ds.created,
        },
        summary: SummaryExport {
            total_images: summary.total_images,
            total_boxes: summary.total_boxes,
            class_count: ds.classes.len(),
            empty_images: summary.empty_images,
            empty_share_pct: (summary.empty_share * 10_000.0).round() / 100.0,
            broken_labels: stats.broken_labels,
            imbalance_ratio: summary.imbalance_ratio,
            balance_severity: balance_severity_str(summary.severity),
            dominant_class: summary.dominant.map(|c| c.name),
            rarest_class: summary.rarest_present.map(|c| c.name),
            zero_box_classes: summary.zero_classes.into_iter().map(|(_, n)| n).collect(),
            underrepresented_class_count: summary.underrepresented_count,
        },
        splits: SplitBreakdown {
            train: ds.splits.train,
            val: ds.splits.val,
            test: ds.splits.test,
            total: ds.splits.total(),
        },
        classes: sorted_class_distribution(ds, stats),
        health_findings: findings
            .iter()
            .map(|f| FindingExport {
                severity: severity_str(f.severity),
                summary: &f.short,
                detail: f.detail,
            })
            .collect(),
        check_issues: issues.map(|c| IssuesExport {
            error: c.error,
            warning: c.warning,
            info: c.info,
            by_kind: c.by_kind.iter().map(|(k, &v)| (k.as_str(), v)).collect(),
        }),
    };
    Ok(serde_json::to_string_pretty(&payload)?)
}

impl FoloApp {
    pub fn export_dataset_health_csv(&mut self, ds_id: &str, cx: &mut Context<Self>) {
        self.export_dataset_report(
            ds_id,
            "csv",
            "Exported health report CSV",
            "CSV report export failed",
            |ds, s, i| Ok(build_dataset_health_csv(ds, s, i)),
            cx,
        );
    }

    pub fn export_dataset_health_json(&mut self, ds_id: &str, cx: &mut Context<Self>) {
        self.export_dataset_report(
            ds_id,
            "json",
            "Exported health report JSON",
            "JSON report export failed",
            build_dataset_health_json,
            cx,
        );
    }

    fn export_dataset_report(
        &mut self,
        ds_id: &str,
        ext: &'static str,
        ok_title: &'static str,
        err_title: &'static str,
        build: impl FnOnce(&Dataset, &DatasetStats, Option<&IssueCounts>) -> anyhow::Result<String>,
        cx: &mut Context<Self>,
    ) {
        let Some(ds) = self.store.dataset.get(ds_id).and_then(|l| l.ready()).cloned() else { return };
        let Some(stats) = ds.stats.as_ref() else {
            self.toast(
                Tone::Neutral,
                "No statistics to export",
                Some("Wait for the dataset scan to finish first.".into()),
                cx,
            );
            return;
        };
        let content = match build(&ds, stats, self.store.issues.get(ds_id).and_then(|l| l.ready())) {
            Ok(s) => s,
            Err(e) => {
                self.toast(Tone::Danger, err_title, Some(e.to_string().into()), cx);
                return;
            }
        };
        let suggested = dataset_report_filename(&ds, ext);
        let summary = format!(
            "{} · {}",
            counted(ds.splits.total(), "image", "images"),
            counted(ds.classes.len() as u64, "class", "classes")
        );
        let rx = cx.prompt_for_new_path(&export_default_dir(), Some(&suggested));
        cx.spawn(async move |this, cx| {
            let Some(path) = picked_save(&this, rx.await, cx) else { return };
            let write_path = path.clone();
            let res = cx
                .background_executor()
                .spawn(async move { write_export_bytes(&write_path, content.as_bytes()) })
                .await;
            this.update(cx, |this, cx| match res {
                Ok(()) => {
                    let (reveal, shown) = (path.clone(), display_path(&path.to_string_lossy()));
                    this.toast_with(
                        Tone::Success,
                        ok_title,
                        Some(format!("{shown} · {summary}").into()),
                        Some(("Show in folder".into(), act(move |_, _, cx| cx.reveal_path(&reveal)))),
                        cx,
                    );
                }
                Err(e) => this.toast(Tone::Danger, "Export failed", Some(e.to_string().into()), cx),
            })
            .ok();
        })
        .detach();
    }

    pub(super) fn dataset_report_export_footer(
        &self,
        ds: &Dataset,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let (did_csv, did_json) = (ds.id.clone(), ds.id.clone());
        let mut ui = self.kit(window, cx);
        let csv_btn = ui
            .sec("ds-export-health-csv", "Health report CSV", Some("icons/download.svg"), move |this, _, cx| {
                this.export_dataset_health_csv(&did_csv, cx)
            })
            .tooltip(tip0("Save summary metrics, split breakdown, sorted class distribution, and health findings as CSV"));
        let json_btn = ui
            .sec(
                "ds-export-health-json",
                "Health report JSON",
                Some("icons/file-text.svg"),
                move |this, _, cx| this.export_dataset_health_json(&did_json, cx),
            )
            .tooltip(tip0("Save structured dataset health, class balance, and check issues as JSON"));
        hwrap(8.)
            .w_full()
            .flex_none()
            .rule_t(&t)
            .pad_xy(12., 8.)
            .justify_between()
            .child(xs(t.text_tertiary, "Export health & class-balance report"))
            .child(hwrap(6.).child(csv_btn).child(json_btn))
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, mock::MockBackend};

    #[test]
    fn health_report_csv_and_json_include_sorted_classes_splits_findings_and_formula_protection() {
        let api = MockBackend::new(4200, true);
        let mut ds = api.dataset("ds_3b91").unwrap();
        let mut s = ds.stats.clone().unwrap();
        ds.name = "=EVIL(1,2) \"Road\"".into();
        ds.classes = vec!["+car".into(), "person, ped".into(), "@bike".into()];
        (ds.splits.train, ds.splits.val, ds.splits.test) = (80, 20, 10);
        (s.class_counts, s.empty_images, s.broken_labels) = (vec![50, 400, 0], 12, 2);

        let mut by_kind = BTreeMap::new();
        by_kind.insert("duplicate_image".into(), 3);
        let issues = IssueCounts { error: 2, warning: 3, info: 12, by_kind };

        let csv = build_dataset_health_csv(&ds, &s, Some(&issues));
        assert!(
            csv.starts_with("section,key,value,count,share_pct,severity,detail\r\n") && csv.ends_with("\r\n")
        );
        let lines: Vec<&str> = csv.split("\r\n").filter(|l| !l.is_empty()).collect();
        assert_eq!(lines[0], "section,key,value,count,share_pct,severity,detail");
        assert!(
            lines.iter().any(|l| l.contains("\"'=EVIL(1,2) \"\"Road\"\"\"")),
            "expected neutralized dataset name in CSV:\n{csv}"
        );
        let class_lines: Vec<&&str> = lines.iter().filter(|l| l.starts_with("class,")).collect();
        assert_eq!(class_lines.len(), 3);
        assert!(class_lines[0].starts_with("class,1,\"person, ped\",400,"));
        assert!(class_lines[1].starts_with("class,0,'+car,50,"));
        assert!(class_lines[2].starts_with("class,2,'@bike,0,"));
        assert!(lines.iter().any(|l| l.starts_with("split,train,,80,")));
        assert!(lines.iter().any(|l| l.starts_with("finding,2 broken labels,")));
        assert!(lines.iter().any(|l| l.starts_with("check_issue_kind,duplicate_image,,3,")));

        let v: serde_json::Value =
            serde_json::from_str(&build_dataset_health_json(&ds, &s, Some(&issues)).unwrap()).unwrap();
        assert_eq!(
            (&v["dataset"]["name"], &v["splits"]["total"], &v["check_issues"]["by_kind"]["duplicate_image"]),
            (&serde_json::json!(ds.name), &serde_json::json!(110), &serde_json::json!(3))
        );
        assert_eq!(
            (
                &v["classes"][0]["name"],
                &v["classes"][0]["boxes"],
                &v["classes"][1]["name"],
                &v["classes"][2]["name"],
                &v["classes"][2]["status"]
            ),
            (
                &serde_json::json!("person, ped"),
                &serde_json::json!(400),
                &serde_json::json!("+car"),
                &serde_json::json!("@bike"),
                &serde_json::json!("zero_boxes")
            )
        );
        assert!(!v["health_findings"].as_array().unwrap().is_empty());
        assert_eq!(dataset_report_filename(&ds, "csv"), "evil-1-2-road-health-report.csv");
    }
}
