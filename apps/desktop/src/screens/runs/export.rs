//! Run Detail metrics export (per-epoch CSV, per-class AP CSV, full JSON) and shell-safe
//! checkpoint CLI quick-copy (`folo val` / `folo predict`, matching `docs/CLI.md`).

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, div, px};

use super::{RunDivExt, hwrap, vstack};
use crate::api::{
    BestEpoch, ClassMetrics, Dataset, Epoch, Loss, Model, ModelSource, ResolvedTrain, Run, RunStatus,
    TrainConfig,
};
use crate::app::{FoloApp, act, export_default_dir, picked_save};
use crate::screens::playground::write_export_bytes;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

/// Active tab of the Run Detail Checkpoint CLI quick-copy block.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CheckpointCliMode {
    #[default]
    Val,
    Predict,
}

/// Shell-safe `folo val` and `folo predict` commands for a run's saved checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointCliBundle {
    pub val: String,
    pub predict: String,
    pub model_placeholder: Option<String>,
    pub data_placeholder: Option<String>,
    pub model_quote_note: Option<String>,
    pub data_quote_note: Option<String>,
}

impl CheckpointCliBundle {
    /// Returns the shell-quoting note applicable to `mode` (`Predict` never surfaces `<dataset>` notes).
    pub fn quote_note(&self, mode: CheckpointCliMode) -> Option<String> {
        match mode {
            CheckpointCliMode::Predict => self.model_quote_note.clone(),
            CheckpointCliMode::Val => match (&self.model_quote_note, &self.data_quote_note) {
                (Some(m), Some(d)) => Some(format!("{m} {d}")),
                (Some(m), None) | (None, Some(m)) => Some(m.clone()),
                (None, None) => None,
            },
        }
    }
}

/// One row of the latest epoch's per-class AP export, sorted best AP50-95 first.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct RunPerClassExportRow {
    pub class: u32,
    pub name: String,
    pub map50_95: f32,
    pub map50: f32,
    pub precision: f32,
    pub recall: f32,
    pub delta_prev: Option<f32>,
}

fn class_name(classes: &[String], id: u32) -> String {
    classes.get(id as usize).cloned().unwrap_or_else(|| format!("class {id}"))
}

/// Maps and ranks the latest epoch's per-class metrics by AP50-95 descending (ties by class id),
/// pairing each class with its AP50-95 delta against the previous epoch when present.
pub(super) fn latest_per_class_ranked<T>(
    epochs: &[Epoch],
    mut build: impl FnMut(&ClassMetrics, Option<f32>) -> T,
    mut key: impl FnMut(&T) -> (f32, u32),
) -> Vec<T> {
    let Some(last) = epochs.last().filter(|e| !e.val.per_class.is_empty()) else { return Vec::new() };
    let prev = epochs.len().checked_sub(2).map(|i| &epochs[i].val.per_class);
    let mut rows: Vec<T> = last
        .val
        .per_class
        .iter()
        .map(|c| {
            let delta =
                prev.and_then(|p| p.iter().find(|x| x.class == c.class)).map(|p| c.map50_95 - p.map50_95);
            build(c, delta)
        })
        .collect();
    rows.sort_by(|a, b| {
        let ((ap_a, cls_a), (ap_b, cls_b)) = (key(a), key(b));
        ap_b.total_cmp(&ap_a).then(cls_a.cmp(&cls_b))
    });
    rows
}

/// Computes the latest epoch's per-class AP table sorted by AP50-95 descending (ties by class id).
pub fn build_latest_per_class(epochs: &[Epoch], classes: &[String]) -> Vec<RunPerClassExportRow> {
    latest_per_class_ranked(
        epochs,
        |c, delta_prev| RunPerClassExportRow {
            class: c.class,
            name: class_name(classes, c.class),
            map50_95: c.map50_95,
            map50: c.map50,
            precision: c.precision,
            recall: c.recall,
            delta_prev,
        },
        |r| (r.map50_95, r.class),
    )
}

fn push_csv_f32s(out: &mut String, vals: &[Option<f32>]) {
    use std::fmt::Write;
    for v in vals {
        out.push(',');
        if let Some(x) = v.filter(|x| x.is_finite()) {
            let _ = write!(out, "{x}");
        }
    }
    out.push('\n');
}

/// Formats real loaded per-epoch training & validation metrics as RFC 4180 CSV with LF endings.
pub fn build_run_metrics_csv(epochs: &[Epoch]) -> String {
    use std::fmt::Write;
    let mut out = String::from(
        "epoch,duration_s,train_box_loss,train_cls_loss,train_dfl_loss,train_total_loss,val_map50,val_map50_95,val_precision,val_recall,val_best_f1_conf\n",
    );
    for e in epochs {
        let _ = write!(out, "{},", e.epoch);
        if e.duration_s.is_finite() {
            let _ = write!(out, "{}", e.duration_s);
        }
        let (tl, v) = (&e.train_loss, &e.val);
        push_csv_f32s(
            &mut out,
            &[
                Some(tl.box_),
                Some(tl.cls),
                Some(tl.dfl),
                Some(tl.total),
                Some(v.map50),
                Some(v.map50_95),
                Some(v.precision),
                Some(v.recall),
                v.best_f1_conf,
            ],
        );
    }
    out
}

/// Formats the latest epoch's per-class AP table as RFC 4180 CSV with LF endings.
pub fn build_run_per_class_csv(epochs: &[Epoch], classes: &[String]) -> String {
    use std::fmt::Write;
    let mut out = String::from("class_id,class_name,ap50_95,ap50,precision,recall,delta_prev\n");
    for r in build_latest_per_class(epochs, classes) {
        let _ = write!(out, "{},", r.class);
        push_csv_safe_text(&mut out, &r.name);
        push_csv_f32s(
            &mut out,
            &[Some(r.map50_95), Some(r.map50), Some(r.precision), Some(r.recall), r.delta_prev],
        );
    }
    out
}

/// Builds the structured JSON export payload combining run metadata, request config, resolved
/// settings, per-epoch metrics, and per-class AP.
pub fn build_run_metrics_json(
    r: &Run,
    epochs: &[Epoch],
    classes: &[String],
    dataset_name: Option<&str>,
) -> anyhow::Result<String> {
    #[derive(serde::Serialize)]
    struct RunMeta<'a> {
        id: &'a str,
        name: &'a str,
        status: RunStatus,
        device: &'a str,
        dataset_id: &'a str,
        dataset_name: Option<&'a str>,
        model_id: Option<&'a str>,
        created: &'a str,
        started: Option<&'a str>,
        finished: Option<&'a str>,
        epoch: u32,
        epochs: u32,
        best: Option<&'a BestEpoch>,
    }
    #[derive(serde::Serialize)]
    struct ValExport {
        map50: f32,
        map50_95: f32,
        precision: f32,
        recall: f32,
        #[serde(skip_serializing_if = "Option::is_none")]
        best_f1_conf: Option<f32>,
    }
    #[derive(serde::Serialize)]
    struct ClassExport {
        class: u32,
        name: String,
        map50: f32,
        map50_95: f32,
        precision: f32,
        recall: f32,
    }
    #[derive(serde::Serialize)]
    struct EpochExport<'a> {
        epoch: u32,
        duration_s: f64,
        train_loss: &'a Loss,
        val: ValExport,
        per_class: Vec<ClassExport>,
    }
    #[derive(serde::Serialize)]
    struct Payload<'a> {
        run: RunMeta<'a>,
        config: &'a TrainConfig,
        resolved: Option<&'a ResolvedTrain>,
        epochs: Vec<EpochExport<'a>>,
        latest_per_class: Vec<RunPerClassExportRow>,
    }

    let payload = Payload {
        run: RunMeta {
            id: &r.id,
            name: &r.name,
            status: r.status,
            device: &r.device,
            dataset_id: &r.config.dataset_id,
            dataset_name: dataset_name.or_else(|| r.dataset.as_ref().map(|d| d.name.as_str())),
            model_id: r.model_id.as_deref(),
            created: &r.created,
            started: r.started.as_deref(),
            finished: r.finished.as_deref(),
            epoch: r.epoch,
            epochs: r.epochs,
            best: r.best.as_ref(),
        },
        config: &r.config,
        resolved: r.resolved.as_ref(),
        epochs: epochs
            .iter()
            .map(|e| EpochExport {
                epoch: e.epoch,
                duration_s: e.duration_s,
                train_loss: &e.train_loss,
                val: ValExport {
                    map50: e.val.map50,
                    map50_95: e.val.map50_95,
                    precision: e.val.precision,
                    recall: e.val.recall,
                    best_f1_conf: e.val.best_f1_conf,
                },
                per_class: e
                    .val
                    .per_class
                    .iter()
                    .map(|c| ClassExport {
                        class: c.class,
                        name: class_name(classes, c.class),
                        map50: c.map50,
                        map50_95: c.map50_95,
                        precision: c.precision,
                        recall: c.recall,
                    })
                    .collect(),
            })
            .collect(),
        latest_per_class: build_latest_per_class(epochs, classes),
    };
    Ok(serde_json::to_string_pretty(&payload)?)
}

/// Suggested filename for a run export (`<slug>-metrics.csv`, `<slug>-per-class.csv`, `<slug>-metrics.json`).
pub fn run_export_filename(r: &Run, suffix: &str, ext: &str) -> String {
    let raw = if r.name.trim().is_empty() { r.id.as_str() } else { r.name.as_str() };
    let (mut slug, mut prev_dash) = (String::with_capacity(raw.len()), false);
    for ch in raw.chars().map(|c| c.to_ascii_lowercase()) {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    let trimmed: String = slug.chars().take(64).collect();
    let slug = trimmed.trim_end_matches('-');
    format!("{}-{suffix}.{ext}", if slug.is_empty() { "run" } else { slug })
}

fn quote_or_note(path: &str, tag: &str) -> (String, Option<String>) {
    match folo_api::json::quote_path(path) {
        Some(q) => (q, None),
        None => (tag.into(), Some(format!("Replace {tag} with this path, quoted for your shell: {path}"))),
    }
}

/// Builds shell-safe `folo val` and `folo predict` commands for a run's saved checkpoint.
pub fn build_checkpoint_cli(
    r: &Run,
    model: Option<&Model>,
    dataset: Option<&Dataset>,
    eval_split: &str,
) -> Option<CheckpointCliBundle> {
    let _mid = r.model_id.as_deref()?;
    let (mut model_placeholder, mut model_quote_note) = (None, None);
    let model_arg = if let Some(path) = model.and_then(|m| m.path.as_deref()).filter(|p| !p.trim().is_empty())
    {
        let (arg, note) = quote_or_note(path, "<model>");
        model_quote_note = note;
        arg
    } else if let Some(m) = model.filter(|m| m.source == Some(ModelSource::Published))
        && let Some(q) = folo_api::json::quote_path(&m.id)
    {
        q
    } else {
        let fallback = model
            .map(|m| m.name.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| if r.name.trim().is_empty() { r.id.as_str() } else { r.name.as_str() });
        model_placeholder = Some(format!("{fallback}.folo"));
        "<model>".into()
    };
    let (mut data_placeholder, mut data_quote_note) = (None, None);
    let data_arg = if let Some(path) = dataset.map(|d| d.path.as_str()).filter(|p| !p.trim().is_empty()) {
        let (arg, note) = quote_or_note(path, "<dataset>");
        data_quote_note = note;
        arg
    } else {
        let ds_label = r
            .dataset
            .as_ref()
            .map(|d| d.name.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&r.config.dataset_id);
        data_placeholder = Some(ds_label.into());
        "<dataset>".into()
    };
    let split = if eval_split == "train" { " --split train" } else { "" };
    Some(CheckpointCliBundle {
        val: format!("folo val --model {model_arg} --data {data_arg}{split}"),
        predict: format!("folo predict --model {model_arg} <images>"),
        model_placeholder,
        data_placeholder,
        model_quote_note,
        data_quote_note,
    })
}

impl FoloApp {
    pub(crate) fn run_classes(&self, r: &Run) -> Vec<String> {
        r.dataset
            .as_ref()
            .filter(|d| !d.classes.is_empty())
            .map(|d| d.classes.clone())
            .or_else(|| {
                r.model_id
                    .as_deref()
                    .and_then(|mid| self.store.model(mid))
                    .filter(|m| !m.classes.is_empty())
                    .map(|m| m.classes.clone())
            })
            .or_else(|| {
                self.store
                    .dataset_summary(&r.config.dataset_id)
                    .filter(|d| !d.classes.is_empty())
                    .map(|d| d.classes.clone())
            })
            .unwrap_or_default()
    }

    pub(crate) fn checkpoint_cli_for(&self, r: &Run) -> Option<CheckpointCliBundle> {
        let model = r.model_id.as_deref().and_then(|mid| self.store.model(mid));
        build_checkpoint_cli(r, model, self.store.dataset_summary(&r.config.dataset_id), self.eval_split(r))
    }

    fn export_run_epochs(&mut self, run_id: &str, cx: &mut Context<Self>) -> Option<(Run, Vec<Epoch>)> {
        let r = self.store.run(run_id)?.clone();
        let epochs = self.ready_run_data(run_id).map(|d| d.metrics.epochs.clone()).unwrap_or_default();
        if epochs.is_empty() {
            self.toast(
                Tone::Neutral,
                "Nothing to export yet",
                Some("Wait for at least one evaluated epoch first.".into()),
                cx,
            );
            return None;
        }
        Some((r, epochs))
    }

    pub fn export_run_metrics_csv(&mut self, run_id: &str, cx: &mut Context<Self>) {
        let Some((r, epochs)) = self.export_run_epochs(run_id, cx) else { return };
        self.save_run_export_file(
            run_export_filename(&r, "metrics", "csv"),
            build_run_metrics_csv(&epochs),
            "Exported run metrics CSV",
            counted(epochs.len() as u64, "epoch", "epochs"),
            cx,
        );
    }

    pub fn export_run_per_class_csv(&mut self, run_id: &str, cx: &mut Context<Self>) {
        let Some(r) = self.store.run(run_id).cloned() else { return };
        let epochs = self.ready_run_data(run_id).map(|d| d.metrics.epochs.clone()).unwrap_or_default();
        let classes = self.run_classes(&r);
        let rows = build_latest_per_class(&epochs, &classes);
        if rows.is_empty() {
            self.toast(
                Tone::Neutral,
                "No per-class metrics to export",
                Some("Wait for an evaluated epoch with per-class AP metrics.".into()),
                cx,
            );
            return;
        }
        self.save_run_export_file(
            run_export_filename(&r, "per-class", "csv"),
            build_run_per_class_csv(&epochs, &classes),
            "Exported per-class AP CSV",
            counted(rows.len() as u64, "class", "classes"),
            cx,
        );
    }

    pub fn export_run_metrics_json(&mut self, run_id: &str, cx: &mut Context<Self>) {
        let Some((r, epochs)) = self.export_run_epochs(run_id, cx) else { return };
        let (classes, ds_name) = (self.run_classes(&r), self.store.run_dataset_name(&r));
        match build_run_metrics_json(&r, &epochs, &classes, Some(&ds_name)) {
            Ok(json) => self.save_run_export_file(
                run_export_filename(&r, "metrics", "json"),
                json,
                "Exported run metrics JSON",
                counted(epochs.len() as u64, "epoch", "epochs"),
                cx,
            ),
            Err(e) => self.toast(Tone::Danger, "JSON export failed", Some(e.to_string().into()), cx),
        }
    }

    fn save_run_export_file(
        &mut self,
        suggested: String,
        content: String,
        ok_title: &'static str,
        summary: String,
        cx: &mut Context<Self>,
    ) {
        let rx = cx.prompt_for_new_path(&export_default_dir(), Some(&suggested));
        cx.spawn(async move |this, cx| {
            let Some(path) = picked_save(&this, rx.await, cx) else { return };
            let wp = path.clone();
            let res = cx
                .background_executor()
                .spawn(async move { write_export_bytes(&wp, content.as_bytes()) })
                .await;
            this.update(cx, |this, cx| match res {
                Ok(()) => {
                    let reveal = path.clone();
                    this.toast_with(
                        Tone::Success,
                        ok_title,
                        Some(format!("{} · {summary}", display_path(&path.to_string_lossy())).into()),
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

    pub fn copy_run_checkpoint_cli(&mut self, run_id: &str, mode: CheckpointCliMode, cx: &mut Context<Self>) {
        let Some(r) = self.store.run(run_id).cloned() else { return };
        let Some(bundle) = self.checkpoint_cli_for(&r) else {
            self.toast(
                Tone::Neutral,
                "No checkpoint saved yet",
                Some("A checkpoint command is ready once the run saves weights.".into()),
                cx,
            );
            return;
        };
        let note = bundle.quote_note(mode);
        let (cmd, title, fallback) = match mode {
            CheckpointCliMode::Val => {
                (bundle.val, "Copied val CLI command", "Run in a terminal to evaluate this checkpoint.")
            }
            CheckpointCliMode::Predict => (
                bundle.predict,
                "Copied predict CLI command",
                "Replace <images> with an image file or folder path.",
            ),
        };
        cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(cmd));
        self.toast(Tone::Success, title, Some(note.unwrap_or_else(|| fallback.into()).into()), cx);
    }

    pub(super) fn run_metrics_export_footer(
        &self,
        r: &Run,
        epoch_count: usize,
        has_per_class: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let (rid_csv, rid_pc, rid_json) = (r.id.clone(), r.id.clone(), r.id.clone());
        let mut ui = self.ui_ctx(window, cx);
        let csv_tip = format!(
            "Save {} of training & validation metrics as CSV",
            counted(epoch_count as u64, "epoch", "epochs")
        );
        let csv_btn = ui.sec_tip(
            "run-export-csv",
            "Metrics CSV",
            Some("icons/download.svg"),
            csv_tip,
            move |this, _, cx| this.export_run_metrics_csv(&rid_csv, cx),
        );
        let pc_btn = has_per_class.then(|| {
            ui.sec_tip(
                "run-export-per-class-csv",
                "Classes CSV",
                Some("icons/download.svg"),
                "Save latest epoch per-class AP table as CSV",
                move |this, _, cx| this.export_run_per_class_csv(&rid_pc, cx),
            )
        });
        let json_btn = ui.sec_tip(
            "run-export-json",
            "JSON",
            Some("icons/file-text.svg"),
            "Save full run config, epoch metrics, and per-class AP as JSON",
            move |this, _, cx| this.export_run_metrics_json(&rid_json, cx),
        );
        hwrap(6.)
            .w_full()
            .flex_none()
            .rule_t(&t)
            .pad_xy(12., 8.)
            .child(csv_btn)
            .children(pc_btn)
            .child(json_btn)
            .into_any_element()
    }

    pub(super) fn run_checkpoint_cli_panel(
        &self,
        r: &Run,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let bundle = self.checkpoint_cli_for(r)?;
        let t = theme(cx);
        let mode = self.run_chart_opts.ckpt_cli_mode;
        let rid = r.id.clone();
        let (copy_label, cmd) = match mode {
            CheckpointCliMode::Val => ("Copy val CLI", bundle.val.clone()),
            CheckpointCliMode::Predict => ("Copy predict CLI", bundle.predict.clone()),
        };
        let mut ui = self.ui_ctx(window, cx);
        let seg = ui.seg_bool(
            "run-ckpt-cli-mode",
            ["Validate", "Predict"],
            mode == CheckpointCliMode::Val,
            |this, val| {
                this.run_chart_opts.ckpt_cli_mode =
                    if val { CheckpointCliMode::Val } else { CheckpointCliMode::Predict };
            },
        );
        let copy_btn = ui.sec_tip(
            "run-ckpt-cli-copy",
            copy_label,
            Some("icons/copy.svg"),
            "Copy command to clipboard",
            move |this, _, cx| this.copy_run_checkpoint_cli(&rid, mode, cx),
        );
        let mut placeholders = Vec::new();
        if let Some(m) = &bundle.model_placeholder {
            placeholders.push(format!("<model> (path to {m})"));
        }
        if mode == CheckpointCliMode::Val
            && let Some(d) = &bundle.data_placeholder
        {
            placeholders.push(format!("<dataset> (path to {d})"));
        }
        if mode == CheckpointCliMode::Predict {
            placeholders.push("<images>".into());
        }
        let hint = (!placeholders.is_empty()).then(|| {
            format!(
                "Replace {} with {}.",
                placeholders.join(" and "),
                if placeholders.len() == 1 { "a local path" } else { "local paths" }
            )
        });
        Some(
            panel(&t)
                .flex_none()
                .col()
                .child(panel_header(&t, "Checkpoint CLI").child(seg))
                .child(
                    vstack(8.)
                        .pad(12.)
                        .child(
                            div()
                                .pad_xy(10., 8.)
                                .rounded(px(radius::MD))
                                .surface(t.bg_inset, t.line_subtle)
                                .child(
                                    text(ty::SM, t.text_primary)
                                        .font_family(crate::theme::MONO)
                                        .whitespace_normal()
                                        .child(cmd),
                                ),
                        )
                        .when_some(hint, |d, h| {
                            d.child(text(ty::XS, t.text_tertiary).whitespace_normal().child(h))
                        })
                        .when_some(bundle.quote_note(mode), |d, n| {
                            d.child(text(ty::XS, t.warning_text).whitespace_normal().child(n))
                        })
                        .child(div().flex().justify_end().child(copy_btn)),
                )
                .into_any_element(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, mock::MockBackend};

    #[test]
    fn run_metrics_csv_per_class_csv_and_json_export_real_loaded_epochs() {
        let api = MockBackend::new(4200, true);
        let run = api.runs().unwrap().into_iter().find(|r| r.id == "run_52e8").unwrap();
        let metrics = api.metrics(&run.id).unwrap();
        let ds = api.datasets().unwrap().into_iter().find(|d| d.id == run.config.dataset_id).unwrap();

        let csv = build_run_metrics_csv(&metrics.epochs);
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(
            lines[0],
            "epoch,duration_s,train_box_loss,train_cls_loss,train_dfl_loss,train_total_loss,val_map50,val_map50_95,val_precision,val_recall,val_best_f1_conf"
        );
        assert_eq!(lines.len(), metrics.epochs.len() + 1);

        let pc_csv = build_run_per_class_csv(&metrics.epochs, &ds.classes);
        let pc_lines: Vec<&str> = pc_csv.lines().collect();
        assert_eq!(pc_lines[0], "class_id,class_name,ap50_95,ap50,precision,recall,delta_prev");
        assert!(pc_lines.len() >= 2);

        let v: serde_json::Value = serde_json::from_str(
            &build_run_metrics_json(&run, &metrics.epochs, &ds.classes, Some(&ds.name)).unwrap(),
        )
        .unwrap();
        assert_eq!(
            (&v["run"]["id"], &v["run"]["dataset_name"], &v["config"]["epochs"]),
            (&serde_json::json!(run.id), &serde_json::json!(ds.name), &serde_json::json!(run.config.epochs))
        );
        assert_eq!(v["epochs"].as_array().unwrap().len(), metrics.epochs.len());
        assert!(!v["latest_per_class"].as_array().unwrap().is_empty());

        let formula =
            ["=HYPERLINK(\"http://example.com\")", "+1+2", " -3", "@SUM(A1:A2)"].map(str::to_string);
        let safe_csv = build_run_per_class_csv(&metrics.epochs, &formula);
        for needle in ["\"'=HYPERLINK(\"\"http://example.com\"\")\"", ",'+1+2,", ",' -3,"] {
            assert!(safe_csv.contains(needle), "{safe_csv}");
        }
        let raw_json: serde_json::Value = serde_json::from_str(
            &build_run_metrics_json(&run, &metrics.epochs, &formula, Some(&ds.name)).unwrap(),
        )
        .unwrap();
        let names: Vec<&str> = raw_json["latest_per_class"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|r| r["name"].as_str())
            .collect();
        assert!(names.contains(&"=HYPERLINK(\"http://example.com\")"), "{names:?}");

        let mut ep = metrics.epochs[0].clone();
        ep.val.map50 = 0.1_f32;
        ep.val.best_f1_conf = None;
        if let Some(c) = ep.val.per_class.first_mut() {
            c.map50 = 0.1_f32;
        }
        let compact = build_run_metrics_json(&run, &[ep], &ds.classes, Some(&ds.name)).unwrap();
        assert!(compact.contains("\"map50\": 0.1,") && !compact.contains("0.10000000149011612"), "{compact}");
        assert!(!compact.contains("\"best_f1_conf\""), "{compact}");
    }

    #[test]
    fn checkpoint_cli_quotes_paths_and_handles_train_split_and_unsafe_chars() {
        let api = MockBackend::new(4200, true);
        let mut run = api.runs().unwrap().into_iter().find(|r| r.model_id.is_some()).unwrap();
        let mut model =
            api.models().unwrap().into_iter().find(|m| Some(&m.id) == run.model_id.as_ref()).unwrap();
        let mut ds = api.datasets().unwrap().into_iter().find(|d| d.id == run.config.dataset_id).unwrap();
        model.path = Some("D:/my models/best.folo".into());
        ds.path = "D:/my data/shapes".into();

        let b = build_checkpoint_cli(&run, Some(&model), Some(&ds), "val").unwrap();
        assert_eq!(b.val, "folo val --model \"D:/my models/best.folo\" --data \"D:/my data/shapes\"");
        assert_eq!(b.predict, "folo predict --model \"D:/my models/best.folo\" <images>");
        assert!(
            b.quote_note(CheckpointCliMode::Val).is_none()
                && b.quote_note(CheckpointCliMode::Predict).is_none()
        );
        assert!(
            build_checkpoint_cli(&run, Some(&model), Some(&ds), "train")
                .unwrap()
                .val
                .ends_with(" --split train")
        );

        ds.path = "D:/bad$ds/shapes".into();
        let ds_u = build_checkpoint_cli(&run, Some(&model), Some(&ds), "val").unwrap();
        assert!(ds_u.val.contains("--data <dataset>"));
        assert!(ds_u.quote_note(CheckpointCliMode::Val).as_deref().is_some_and(|n| n.contains("bad$ds")));
        assert!(ds_u.quote_note(CheckpointCliMode::Predict).is_none());

        model.path = Some("D:/bad$dir/best.folo".into());
        let mod_u = build_checkpoint_cli(&run, Some(&model), Some(&ds), "val").unwrap();
        assert!(mod_u.val.contains("--model <model>") && mod_u.predict.contains("--model <model>"));
        for m in [CheckpointCliMode::Val, CheckpointCliMode::Predict] {
            assert!(mod_u.quote_note(m).as_deref().is_some_and(|n| n.contains("bad$dir")));
        }

        (model.path, model.source, model.name, ds.path) =
            (None, None, "run $(whoami); `id`".into(), String::new());
        if let Some(snap) = run.dataset.as_mut() {
            snap.name = "ds $(rm -rf /)".into();
        }
        let miss = build_checkpoint_cli(&run, Some(&model), Some(&ds), "val").unwrap();
        assert_eq!(
            (miss.val.as_str(), miss.predict.as_str()),
            ("folo val --model <model> --data <dataset>", "folo predict --model <model> <images>")
        );
        assert!(miss.model_placeholder.as_deref().is_some_and(|s| s.contains("whoami")));
        assert!(miss.data_placeholder.as_deref().is_some_and(|s| s.contains("rm -rf")));

        run.model_id = None;
        assert!(build_checkpoint_cli(&run, Some(&model), Some(&ds), "val").is_none());
    }

    #[test]
    fn run_detail_exports_csv_json_and_copies_checkpoint_cli_end_to_end() {
        use crate::app::Route;
        use crate::app::tests::{drive, open};

        let (mut app, window) = open();
        let dir = folo_test_support::TestDir::new("desktop-run-export-ui");
        let rid = "run_52e8";
        drive(&mut app, window, |this, w, cx| this.navigate(Route::Run(rid.into()), w, cx));
        for _ in 0..3 {
            app.frame(window.into());
            app.run_until_idle();
        }
        drive(&mut app, window, |this, _, _| {
            let keys: Vec<String> = this.focus.borrow().keys().map(|k| k.to_string()).collect();
            for k in [
                "run-export-csv",
                "run-export-per-class-csv",
                "run-export-json",
                "run-ckpt-cli-mode",
                "run-ckpt-cli-copy",
            ] {
                assert!(keys.iter().any(|x| x == k), "missing {k} in {keys:?}");
            }
        });
        drive(&mut app, window, |this, _, cx| {
            this.run_chart_opts.ckpt_cli_mode = CheckpointCliMode::Predict;
            cx.notify();
        });
        app.frame(window.into());

        let export =
            |app: &mut folo_ui::HeadlessApp, file: &str, f: fn(&mut FoloApp, &str, &mut Context<FoloApp>)| {
                let path = dir.path().join(file);
                app.platform().answer_prompts(Some(vec![path.clone()]));
                drive(app, window, |this, _, cx| f(this, rid, cx));
                app.run_until_idle();
                std::fs::read_to_string(&path).unwrap()
            };
        assert!(
            export(&mut app, "metrics.csv", FoloApp::export_run_metrics_csv)
                .starts_with("epoch,duration_s,train_box_loss,")
        );
        assert!(
            export(&mut app, "per-class.csv", FoloApp::export_run_per_class_csv)
                .starts_with("class_id,class_name,ap50_95,")
        );
        let v: serde_json::Value =
            serde_json::from_str(&export(&mut app, "metrics.json", FoloApp::export_run_metrics_json))
                .expect("valid JSON");
        assert_eq!(v["run"]["id"], rid);
        assert!(!v["epochs"].as_array().unwrap().is_empty());

        drive(&mut app, window, |this, _, cx| {
            for (mode, title) in [
                (CheckpointCliMode::Val, "Copied val CLI command"),
                (CheckpointCliMode::Predict, "Copied predict CLI command"),
            ] {
                this.copy_run_checkpoint_cli(rid, mode, cx);
                assert!(this.toasts.iter().any(|t| t.title == title));
            }
        });
    }
}
