//! One snapshot of the current baseline, results and settings for both run comparison exports.

use folo_ui::Context;

use super::compare_data::{HyperparamRow, best_map_winners, hyperparam_rows_with_arch, same_dataset};
use super::duration_of;
use super::export::run_export_filename;
use crate::api::{Run, ValMetrics, time};
use crate::app::FoloApp;
use crate::ui::{Tone, escape_md_cell, push_csv_safe_text, status_label};

struct Report {
    columns: Vec<String>,
    results: Vec<(&'static str, Vec<String>)>,
    settings: Vec<HyperparamRow>,
    same_data: bool,
    winners: Vec<bool>,
}

fn metric(value: Option<f32>) -> String {
    value.filter(|v| v.is_finite()).map(|v| v.to_string()).unwrap_or_default()
}

fn column_names(runs: &[Run]) -> Vec<String> {
    runs.iter()
        .enumerate()
        .map(|(i, r)| {
            let mut name = if runs.iter().any(|other| other.id != r.id && other.name == r.name) {
                format!("{} ({})", r.name, r.id)
            } else if r.name.trim().is_empty() {
                r.id.clone()
            } else {
                r.name.clone()
            };
            if i == 0 {
                name.push_str(" (baseline)");
            }
            name
        })
        .collect()
}

impl FoloApp {
    pub(super) fn comparison_settings(&self, runs: &[Run]) -> Vec<HyperparamRow> {
        hyperparam_rows_with_arch(
            runs,
            |r| self.store.run_dataset_name(r),
            |w| self.model_name_or_id(w),
            |r| self.store.run_arch(r),
        )
    }

    pub(super) fn comparison_best_val(&self, run: &Run) -> Option<&ValMetrics> {
        let best = run.best.as_ref()?;
        let epochs = &self.ready_run_data(&run.id)?.metrics.epochs;
        epochs.iter().find(|e| e.epoch == best.epoch).map(|e| &e.val)
    }

    fn run_report(&self, runs: &[Run]) -> Report {
        let now = self.store.api.now();
        let vals: Vec<_> = runs.iter().map(|r| self.comparison_best_val(r)).collect();
        let values = |f: &dyn Fn(&Run) -> String| runs.iter().map(f).collect();
        let scores =
            |f: &dyn Fn(&ValMetrics) -> Option<f32>| vals.iter().map(|v| metric(v.and_then(f))).collect();
        let results = vec![
            (
                "Status",
                values(&|r| {
                    if self.store.run_is_stale(r) {
                        "Last known".into()
                    } else {
                        status_label(r).to_lowercase()
                    }
                }),
            ),
            ("Best mAP50-95", values(&|r| metric(r.best.as_ref().map(|b| b.map50_95)))),
            ("Best epoch", values(&|r| r.best.as_ref().map(|b| b.epoch.to_string()).unwrap_or_default())),
            ("Precision (best-F1)", scores(&|v| Some(v.precision))),
            ("Recall (best-F1)", scores(&|v| Some(v.recall))),
            ("Best-F1 conf", scores(&|v| v.best_f1_conf.filter(|_| v.precision > 0. || v.recall > 0.))),
            ("Epochs", values(&|r| format!("{} / {}", r.epoch, r.epochs))),
            (
                "Duration",
                values(&|r| {
                    if self.store.run_is_stale(r) {
                        String::new()
                    } else {
                        duration_of(r, now).map(time::duration).unwrap_or_default()
                    }
                }),
            ),
        ];
        Report {
            columns: column_names(runs),
            results,
            settings: self.comparison_settings(runs),
            same_data: same_dataset(runs),
            winners: best_map_winners(runs),
        }
    }

    pub(super) fn export_run_comparison(&mut self, markdown: bool, cx: &mut Context<Self>) {
        // Resolve the current selection at click time. If a run vanished, never promote a
        // different baseline silently or write a report with fewer columns than expected.
        let selected: Option<Vec<_>> =
            self.run_compare.ids.iter().map(|id| self.store.run(id).cloned()).collect();
        let Some(runs) = selected.filter(|runs| runs.len() >= 2) else {
            return self.toast(Tone::Neutral, "Select at least two available runs", None, cx);
        };
        let report = self.run_report(&runs);
        let summary = format!("{} runs · {} as baseline", runs.len(), runs[0].name);
        if markdown {
            self.copy_toast(
                report.markdown(),
                Tone::Success,
                "Copied comparison Markdown",
                Some(summary.into()),
                cx,
            );
        } else {
            let name = run_export_filename(&runs[0], &format!("compare-{}", runs.len()), "csv");
            self.save_run_export_file(name, report.csv(), "Saved comparison CSV", summary, cx);
        }
    }
}

fn csv_row(out: &mut String, lead: [&str; 3], values: &[String]) {
    for s in lead {
        push_csv_safe_text(out, s);
        out.push(',');
    }
    for (i, v) in values.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        push_csv_safe_text(out, v);
    }
    out.push_str("\r\n");
}

fn report_cell(s: &str) -> String {
    // Brackets stay escaped, so parentheses in plain text and batch notes are safe.
    escape_md_cell(s).replace(r"\(", "(").replace(r"\)", ")")
}

fn md_row(out: &mut String, label: &str, values: &[String], highlight: &[bool]) {
    out.push_str("| ");
    out.push_str(label);
    out.push_str(" |");
    for (i, v) in values.iter().enumerate() {
        let bold = highlight.get(i) == Some(&true);
        let mark = if bold { "**" } else { "" };
        out.push(' ');
        out.push_str(mark);
        out.push_str(&if v.is_empty() { "—".to_string() } else { report_cell(v) });
        out.push_str(mark);
        out.push_str(" |");
    }
    out.push('\n');
}

impl Report {
    fn csv(&self) -> String {
        let mut out = String::new();
        csv_row(&mut out, ["section", "measure", "differs"], &self.columns);
        let flag = |diff| if diff { "yes" } else { "no" };
        for (name, values) in &self.results {
            let differs = values.windows(2).any(|v| v[0] != v[1]);
            csv_row(&mut out, ["result", name, flag(differs)], values);
        }
        for row in &self.settings {
            csv_row(&mut out, ["setting", row.label, flag(row.differs)], &row.values);
        }
        out
    }

    fn markdown(&self) -> String {
        let mut out = String::from("# Run comparison\n");
        if let Some(first) = self.columns.first() {
            let name = first.strip_suffix(" (baseline)").unwrap_or(first);
            out.push_str(&format!(
                "\n{} runs · **{}** is the baseline.\n",
                self.columns.len(),
                report_cell(name)
            ));
        }
        if !self.same_data {
            out.push_str(
                "\n> These runs use different datasets. Compare mAP and loss only within the same dataset.\n",
            );
        }
        let header = |out: &mut String, title: &str, lead: &str| {
            out.push_str(&format!("\n## {title}\n\n"));
            md_row(out, lead, &self.columns, &[]);
            out.push_str(&format!("|{}\n", " --- |".repeat(self.columns.len() + 1)));
        };
        header(&mut out, "Results", "Measure");
        for (name, values) in &self.results {
            if matches!(*name, "Best mAP50-95" | "Precision (best-F1)" | "Recall (best-F1)" | "Best-F1 conf")
            {
                let scores: Vec<_> = values
                    .iter()
                    .map(|v| v.parse::<f32>().map_or_else(|_| v.clone(), |x| format!("{x:.3}")))
                    .collect();
                let highlights: &[bool] = if *name == "Best mAP50-95" { &self.winners } else { &[] };
                md_row(&mut out, name, &scores, highlights);
            } else {
                md_row(&mut out, name, values, &[]);
            }
        }
        for (changed, title) in [(true, "Configuration differences"), (false, "Identical settings")] {
            let mut rows = self.settings.iter().filter(|r| r.differs == changed).peekable();
            if rows.peek().is_none() {
                continue;
            }
            header(&mut out, title, "Setting");
            for row in rows {
                md_row(&mut out, row.label, &row.values, &row.off_base);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::test_helpers::AppHarness;

    /// Compare a mounted, reordered report against the metrics on a disposable server.
    #[test]
    #[ignore = "requires an isolated server with two completed runs and their validation histories"]
    fn live_run_comparison_report() {
        use std::sync::Arc;

        use crate::api::{Backend, http::HttpBackend};
        use crate::theme::Mode;

        let url = std::env::var("FOLO_RUN_COMPARE_TEST_SERVER").expect("set FOLO_RUN_COMPARE_TEST_SERVER");
        let api = Arc::new(HttpBackend::new(&url));
        let runs: Vec<_> = api.runs().unwrap().into_iter().filter(|r| r.best.is_some()).take(2).collect();
        assert_eq!(runs.len(), 2, "need two completed runs with best metrics");
        let mut h = AppHarness::open_live(api.clone(), 1440., 940., Mode::Dark);
        h.drive_settle(|app, w, cx| {
            app.run_compare.ids = runs.iter().map(|run| run.id.clone()).collect();
            app.open_run_compare(None, w, cx);
        });
        h.assert_keys(&["run-cmp-save-csv", "run-cmp-copy-md"]);
        h.act_settle(|app, cx| app.run_compare_make_baseline(&runs[1].id, cx));
        h.capture_live("runs-reordered");
        let selected = [runs[1].clone(), runs[0].clone()];
        let report = h.read(|app| {
            assert_eq!(app.run_compare.ids, [selected[0].id.clone(), selected[1].id.clone()]);
            app.run_report(&selected)
        });
        assert_eq!(report.columns, column_names(&selected));
        for (i, run) in selected.iter().enumerate() {
            let history = api.metrics(&run.id).unwrap();
            let best = run.best.as_ref().unwrap();
            let val = &history.epochs.iter().find(|e| e.epoch == best.epoch).unwrap().val;
            for (row, value) in [
                ("Best mAP50-95", best.map50_95),
                ("Precision (best-F1)", val.precision),
                ("Recall (best-F1)", val.recall),
            ] {
                let values = &report.results.iter().find(|(label, _)| *label == row).unwrap().1;
                assert_eq!(values[i], value.to_string());
            }
        }
        h.activate_settle("run-cmp-copy-md");
        let copied = h.act(|_, cx| cx.read_from_clipboard().and_then(|c| c.text()).unwrap());
        assert_eq!(copied, report.markdown());
        if let Some(dir) = std::env::var_os("FOLO_DESKTOP_QA_DIR") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::write(dir.join("comparison.md"), copied).unwrap();
            std::fs::write(dir.join("comparison.csv"), report.csv()).unwrap();
        }
    }

    #[test]
    fn comparison_snapshot_keeps_baseline_missing_scores_and_untrusted_names() {
        let mut h = AppHarness::open();
        h.drive_settle(|app, w, cx| app.open_run_compare(Some("run_52e8"), w, cx));
        h.assert_keys(&["run-cmp-save-csv", "run-cmp-copy-md"]);
        let second = h.read(|app| app.run_compare.ids[1].clone());
        h.activate_settle(&format!("run-cmp-base-{second}"));
        h.assert_focused(&format!("run-cmp-open-{second}"));
        h.act(|app, cx| {
            let mut runs: Vec<_> =
                app.run_compare.ids.iter().map(|id| app.store.run(id).unwrap().clone()).collect();
            app.export_run_comparison(true, cx);
            let md = cx.read_from_clipboard().and_then(|c| c.text()).unwrap();
            assert_eq!(md, app.run_report(&runs).markdown());
            assert!(md.contains(&format!("| Measure | {} |", report_cell(&column_names(&runs)[0]))));
            assert_eq!(runs[0].id, second);
            runs.truncate(2);
            for run in &mut runs {
                run.name = " =A1,\"new\"|[x]\n".into();
            }
            runs[0].best = None;
            runs[1].config.dataset_id = "different_dataset".into();
            let report = app.run_report(&runs);
            let csv = report.csv();
            assert!(csv.starts_with("section,measure,differs,\"' =A1,\"\"new\"\"|[x]\n"));
            assert!(csv.contains(&format!("({}) (baseline)", second)));
            assert!(csv.contains(&format!("({})", runs[1].id)));
            assert!(csv.contains("result,Best mAP50-95,yes,,"));
            assert!(csv.contains("setting,Dataset,yes,"));
            let md = report.markdown();
            assert!(md.contains("different datasets") && md.contains(r"\|\[x\]"));
            assert!(md.contains("## Configuration differences") && md.contains("## Identical settings"));
            assert!(md.contains("| Best mAP50-95 | — |"));
            assert_eq!((metric(Some(0.0)), metric(Some(f32::NAN))), ("0".into(), String::new()));
        });
    }
}
