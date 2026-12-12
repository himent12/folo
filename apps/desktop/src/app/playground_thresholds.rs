//! Playground per-class confidence thresholds, JSON import/export, and model calibration handoff.

use std::collections::BTreeMap;

use folo_ui::{Context, Window};

use crate::api::*;
use crate::screens::models::{recommended_conf, useful_calibration};
use crate::screens::playground::{
    MAX_THRESHOLDS_JSON_BYTES, calibrated_classes, calibration_to_overrides, export_calibration_json,
    export_filename, export_thresholds_json, fmt_threshold, map_per_class_to_classes, parse_thresholds_json,
    round_conf,
};
use crate::store::Load;
use crate::ui::*;

use super::playground_batch::picked_paths;
use super::{FoloApp, PLAY_CONF_FLOOR, Route};

impl FoloApp {
    pub(crate) fn play_predict_threshold_params(
        &self,
        per_class: &BTreeMap<u32, f32>,
    ) -> (f32, Option<BTreeMap<u32, f32>>, bool, f32) {
        if per_class.is_empty() {
            let floor = self.play_conf.min(PLAY_CONF_FLOOR);
            return (floor, None, false, floor);
        }
        if self.play_target.is_some() || self.store.supports_threshold_calibration() {
            (self.play_conf, Some(per_class.clone()), true, self.play_conf)
        } else {
            let raw_floor = per_class
                .values()
                .copied()
                .filter(|v| v.is_finite())
                .fold(self.play_conf, f32::min)
                .min(PLAY_CONF_FLOOR);
            (if raw_floor > 0.0 { (raw_floor - 1e-4).max(0.0) } else { 0.0 }, None, false, self.play_conf)
        }
    }

    pub(crate) fn play_per_class_b(&self) -> BTreeMap<u32, f32> {
        if self.play_thresholds.per_class.is_empty() {
            return BTreeMap::new();
        }
        let from = self.play_shown_model().map(|m| m.classes.as_slice()).unwrap_or(&[]);
        let to = self.play_shown_model_b().map(|m| m.classes.as_slice()).unwrap_or(&[]);
        map_per_class_to_classes(&self.play_thresholds.per_class, from, to)
    }

    pub(crate) fn remap_play_thresholds_for_model(
        &mut self,
        from_classes: Option<Vec<String>>,
        to_model_id: Option<&str>,
    ) {
        self.play_thresh_import_seq += 1;
        self.play_thresholds.clear_feedback();
        if self.play_thresholds.per_class.is_empty() {
            return;
        }
        let to_classes =
            to_model_id.and_then(|id| self.store.model(id)).map(|m| m.classes.clone()).unwrap_or_default();
        self.play_thresholds.per_class = match from_classes {
            Some(from) if !from.is_empty() && !to_classes.is_empty() => {
                map_per_class_to_classes(&self.play_thresholds.per_class, &from, &to_classes)
            }
            _ => BTreeMap::new(),
        };
    }

    fn invalidate_for_thresholds_change(&mut self) {
        self.cancel_play_batch();
        self.play_batch.invalidate_for_thresholds(self.play_conf, &self.play_thresholds.per_class);
        self.clear_play_hover();
        self.play_compare.clear_hover();
    }

    fn after_play_thresholds_changed(&mut self, cx: &mut Context<Self>) {
        self.invalidate_for_thresholds_change();
        if !self.reconcile_play_batch_active(cx) {
            self.rerun_stale_thresholds(cx);
        }
        cx.notify();
    }

    fn mutate_per_class(&mut self, cx: &mut Context<Self>, f: impl FnOnce(&mut BTreeMap<u32, f32>) -> bool) {
        self.play_thresholds.clear_feedback();
        if f(&mut self.play_thresholds.per_class) {
            self.after_play_thresholds_changed(cx);
        } else {
            cx.notify();
        }
    }

    fn note_thresholds_applied(&mut self, title: &'static str, note: String, cx: &mut Context<Self>) {
        (self.play_thresholds.import_error, self.play_thresholds.import_note) = (None, Some(note.clone()));
        self.toast(Tone::Success, title, Some(note.into()), cx);
    }

    fn set_threshold_import_error(&mut self, err: String, cx: &mut Context<Self>) {
        (self.play_thresholds.import_error, self.play_thresholds.import_note) = (Some(err), None);
        cx.notify();
    }

    pub fn set_play_class_conf(&mut self, class_id: u32, conf: f32, cx: &mut Context<Self>) {
        let val = round_conf(conf);
        self.mutate_per_class(cx, |map| {
            if map.get(&class_id).is_some_and(|&v| (v - val).abs() <= 1e-6) {
                return false;
            }
            map.insert(class_id, val);
            true
        });
    }

    pub fn clear_play_class_conf(&mut self, class_id: u32, cx: &mut Context<Self>) {
        self.mutate_per_class(cx, |map| map.remove(&class_id).is_some());
    }

    pub fn reset_all_play_class_conf(&mut self, cx: &mut Context<Self>) {
        self.mutate_per_class(cx, |map| {
            let had = !map.is_empty();
            map.clear();
            had
        });
    }

    pub fn apply_play_thresholds_json(&mut self, raw: &str, cx: &mut Context<Self>) -> bool {
        self.play_thresh_import_seq += 1;
        let classes: Vec<String> = self.play_shown_model().map(|m| m.classes.clone()).unwrap_or_default();
        match parse_thresholds_json(raw, &classes) {
            Ok(parsed) => {
                self.play_thresholds.import_open = false;
                let mut parts = Vec::new();
                if let Some(g) = parsed.global_conf {
                    self.play_conf = g;
                    parts.push(format!("global {}", fmt_threshold(g)));
                }
                self.play_thresholds.per_class = parsed.per_class;
                parts.push(counted(
                    self.play_thresholds.per_class.len() as u64,
                    "class override",
                    "class overrides",
                ));
                let summary = match parsed.warnings.first() {
                    Some(w) => format!("Applied {} ({w})", parts.join(", ")),
                    None => format!("Applied {}.", parts.join(", ")),
                };
                super::set_input(&self.play_thresh_json.clone(), "", cx);
                self.note_thresholds_applied("Thresholds imported", summary, cx);
                self.after_play_thresholds_changed(cx);
                true
            }
            Err(err) => {
                self.set_threshold_import_error(err, cx);
                false
            }
        }
    }

    pub fn pick_play_thresholds_file(&mut self, window: &Window, cx: &mut Context<Self>) {
        self.play_thresh_import_seq += 1;
        let (seq, backend_gen, active_model, handle) =
            (self.play_thresh_import_seq, self.backend_gen, self.play_model.clone(), window.window_handle());
        let rx = cx.prompt_for_paths(folo_ui::PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Load thresholds JSON".into()),
        });
        cx.spawn(async move |this, cx| {
            let Some(path) = picked_paths(&this, rx.await, cx).and_then(|v| v.into_iter().next()) else {
                return;
            };
            let read = cx
                .background_executor()
                .spawn(async move {
                    let meta = std::fs::metadata(&path)
                        .map_err(|e| format!("Could not read {}: {e}", path.display()))?;
                    if meta.len() > MAX_THRESHOLDS_JSON_BYTES {
                        return Err(format!(
                            "File is too large ({} bytes, max {MAX_THRESHOLDS_JSON_BYTES}).",
                            meta.len()
                        ));
                    }
                    std::fs::read_to_string(&path)
                        .map_err(|e| format!("Could not read {}: {e}", path.display()))
                })
                .await;
            handle
                .update(cx, |_, window, cx| {
                    this.update(cx, |this, cx| {
                        if this.play_thresh_import_seq != seq
                            || this.backend_gen != backend_gen
                            || this.play_model != active_model
                        {
                            return;
                        }
                        match read {
                            Ok(text) => {
                                if this.apply_play_thresholds_json(&text, cx) {
                                    this.focus_key("play-thr-import", window, cx);
                                }
                            }
                            Err(msg) => this.set_threshold_import_error(msg, cx),
                        }
                    })
                })
                .ok();
        })
        .detach();
    }

    pub(crate) fn build_play_thresholds_export(&self) -> anyhow::Result<(String, String, String)> {
        let shown = self.play_shown_model();
        let classes = shown.map(|m| m.classes.as_slice()).unwrap_or(&[]);
        let model_name =
            shown.map(|m| m.name.as_str()).or(self.play_model.as_deref()).unwrap_or("playground");
        let json = export_thresholds_json(self.play_conf, &self.play_thresholds.per_class, classes)?;
        let fname = export_filename("thresholds", model_name, None, "json");
        let summary = format!(
            "global {} · {}",
            fmt_threshold(self.play_conf),
            counted(self.play_thresholds.per_class.len() as u64, "class override", "class overrides"),
        );
        Ok((json, fname, summary))
    }

    fn copy_json_toast(
        &mut self,
        res: anyhow::Result<(String, String)>,
        ok_title: &'static str,
        err_title: &'static str,
        cx: &mut Context<Self>,
    ) {
        match res {
            Ok((json, summary)) => {
                cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(json));
                self.toast(Tone::Success, ok_title, Some(summary.into()), cx);
            }
            Err(e) => self.toast(Tone::Danger, err_title, Some(e.to_string().into()), cx),
        }
    }

    pub fn copy_play_thresholds_json(&mut self, cx: &mut Context<Self>) {
        let res = self.build_play_thresholds_export().map(|(json, _, summary)| (json, summary));
        self.copy_json_toast(res, "Copied thresholds JSON", "Threshold export failed", cx);
    }

    pub fn export_play_thresholds_json(&mut self, cx: &mut Context<Self>) {
        let built = self.build_play_thresholds_export();
        self.save_text_export(built, "Exported thresholds JSON", "Threshold export failed", cx);
    }

    pub fn open_model_in_playground(
        &mut self,
        model_id: String,
        apply_calibrated: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.play_pred = Load::Idle;
        self.navigate(Route::Playground, window, cx);
        self.select_play_model(model_id.clone());
        if apply_calibrated {
            let classes = self.store.model(&model_id).map(|m| m.classes.clone()).unwrap_or_default();
            if let Some(cal) = self
                .store
                .calibrations
                .get(&model_id)
                .and_then(|l| l.ready())
                .filter(|c| useful_calibration(c))
                .cloned()
            {
                let (global, per_class) = calibration_to_overrides(&cal, &classes);
                if let Some(g) = global {
                    self.play_conf = g;
                }
                self.play_thresholds.per_class = per_class;
                self.play_thresholds.expanded = !self.play_thresholds.per_class.is_empty();
                let note = format!(
                    "Loaded calibrated thresholds (global {}, {}).",
                    fmt_threshold(self.play_conf),
                    counted(self.play_thresholds.per_class.len() as u64, "class override", "class overrides"),
                );
                self.note_thresholds_applied("Opened with calibrated thresholds", note, cx);
            } else {
                let eval = self.store.evals.get(&model_id).and_then(|l| l.ready());
                if let Some(best) = self.store.model(&model_id).and_then(|m| recommended_conf(m, eval)) {
                    self.play_conf = round_conf(best);
                    self.play_thresholds.per_class.clear();
                    let note = format!("Applied optimal F1 threshold ({}).", fmt_threshold(self.play_conf));
                    self.note_thresholds_applied("Opened at best F1 threshold", note, cx);
                }
            }
            self.invalidate_for_thresholds_change();
        }
        if !self.reconcile_play_batch_active(cx) {
            self.run_predict(cx);
            if self.play_compare.enabled {
                self.run_predict_b(cx);
            }
        }
        cx.notify();
    }

    pub fn calibrate_model_thresholds(
        &mut self,
        model_id: String,
        dataset_id: String,
        split: Split,
        cx: &mut Context<Self>,
    ) {
        if self.hold_loading || matches!(self.store.calibrations.get(&model_id), Some(Load::Loading)) {
            return;
        }
        self.store.calibrations.insert(model_id.clone(), Load::Loading);
        let mid = model_id.clone();
        self.fetch(
            cx,
            move |api| api.val_thresholds(&mid, &dataset_id, split),
            move |this, r, cx| {
                if this.store.model(&model_id).is_none()
                    || !matches!(this.store.calibrations.get(&model_id), Some(Load::Loading))
                {
                    return;
                }
                let res = r.and_then(|opt| {
                    opt.ok_or_else(|| {
                        ApiError::new(
                            "not_supported",
                            "This server did not return calibrated thresholds from /api/val.",
                        )
                    })
                });
                match res {
                    Ok(cal) => {
                        let empty = cal.is_empty();
                        let useful = useful_calibration(&cal);
                        let summary = format!(
                            "Global {} · macro F1 {:.3} · {}",
                            fmt_threshold(cal.global.best_conf),
                            cal.macro_f1,
                            counted(
                                calibrated_classes(&cal).count() as u64,
                                "class override",
                                "class overrides"
                            ),
                        );
                        this.store.calibrations.insert(model_id, Load::Ready(cal));
                        if empty {
                            this.toast(
                                Tone::Neutral,
                                "No ground-truth boxes to calibrate",
                                Some(
                                    "This split has no labeled objects to derive per-class thresholds."
                                        .into(),
                                ),
                                cx,
                            );
                        } else if !useful {
                            this.toast(
                                Tone::Neutral,
                                "No useful confidence threshold",
                                Some("Validation found no correct detections on this split.".into()),
                                cx,
                            );
                        } else {
                            this.toast(Tone::Success, "Thresholds calibrated", Some(summary.into()), cx);
                        }
                    }
                    Err(err) => {
                        this.store.calibrations.insert(model_id, Load::Failed(err));
                    }
                }
            },
        );
        cx.notify();
    }

    pub fn copy_model_calibration_json(&mut self, model_id: &str, cx: &mut Context<Self>) {
        let Some(cal) = self
            .store
            .calibrations
            .get(model_id)
            .and_then(|l| l.ready())
            .filter(|c| useful_calibration(c))
            .cloned()
        else {
            return;
        };
        let classes = self.store.model(model_id).map(|m| m.classes.as_slice()).unwrap_or(&[]);
        let note = format!(
            "global {} · {}",
            fmt_threshold(cal.global.best_conf),
            counted(calibrated_classes(&cal).count() as u64, "class override", "class overrides")
        );
        let res = export_calibration_json(&cal, classes).map(|json| (json, note));
        self.copy_json_toast(res, "Copied calibrated thresholds JSON", "Threshold copy failed", cx);
    }
}
