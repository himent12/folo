//! Inline External Predictions import form on a benchmark's Leaderboard tab: browse or paste
//! a JSON/JSONL predictions file, validate against the benchmark before upload, toggle
//! confidences, and submit (single-shot or chunked pass-by-pass).

use folo_ui::{AnyElement, Context, Hsla, IntoElement, ParentElement, SharedString, Styled, Window, div, px};

use super::{field, form_body, form_row, hstack, hwrap, panel_sub, sm, vstack, with_form_error};
use crate::api::Bench;
use crate::app::FoloApp;
use crate::bench::BenchForm;
use crate::controls::Btn;
use crate::theme::{Theme, radius};
use crate::ui::*;

impl FoloApp {
    /// Renders the inline External Predictions import form when open for `b`.
    pub(super) fn external_entry_form(
        &mut self,
        t: &Theme,
        b: &Bench,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let Some(f) = self.bench.external.as_ref().filter(|f| f.bench == b.id) else {
            return div().into_any_element();
        };
        let (file_path, name_ent, scored, reading, submitting, show_how, file_name, file_bytes, error) = (
            f.file_path.clone(),
            f.name.clone(),
            f.scored,
            f.reading,
            f.submitting,
            f.show_how,
            f.file_name.clone(),
            f.file_bytes,
            f.error.clone(),
        );
        let cur_path = file_path.read(cx).text().trim().to_string();
        let path_matches = f.checked_path.as_deref().map(str::trim) == Some(cur_path.as_str())
            || (f.checked_path.is_none() && cur_path.is_empty());
        let path_changed = f.checked_path.is_some() && !path_matches;
        let checked_ok = path_matches.then(|| f.check.as_ref().and_then(|r| r.as_ref().ok())).flatten();
        let check_ok = checked_ok.map(|c| c.summary.clone());
        let check_err =
            path_matches.then(|| f.check.as_ref().and_then(|r| r.as_ref().err()).cloned()).flatten();
        let needs_scored_recheck = scored && checked_ok.is_some_and(|c| !c.checked_scored);
        let score_err = (scored && !needs_scored_recheck)
            .then(|| checked_ok.and_then(|c| crate::bench::validate_box_scores(&c.predictions).err()))
            .flatten();
        let name_val = name_ent.read(cx).text().trim().to_string();
        let raw_url = self.server_url.read(cx).text().trim().trim_end_matches('/').to_string();
        let server_url = if raw_url.is_empty() { "http://127.0.0.1:7878".into() } else { raw_url };
        let helper_cmd =
            format!("python bench_external.py --server {server_url} --bench {} --name my-detector", b.id);

        let busy = reading || submitting;
        let mut u = self.bui(t, w, cx);
        let path_field =
            u.text_field(&t, file_path, 220., check_err.is_some(), false).flex_1().min_w(px(220.));
        let name_field = u.text_field(&t, name_ent, 240., check_ok.is_some() && name_val.is_empty(), false);
        let pick_btn = u.opt(
            "bench-ext-pick",
            if !busy && file_name.is_some() { "Choose another…" } else { "Choose file…" },
            Btn::Secondary,
            Some("icons/folder-open.svg"),
            busy.then_some("Wait for the current file operation to finish"),
            |this, w, cx| this.pick_external_file(w, cx),
        );
        let check_btn = u.opt(
            "bench-ext-check",
            if busy { "Checking…" } else { "Check file" },
            Btn::Secondary,
            None,
            busy.then_some("Checking predictions file"),
            |this, _, cx| this.check_typed_external_file(cx),
        );
        fn alert(ic: &'static str, c: Hsla, msg: impl Into<SharedString>) -> AnyElement {
            div()
                .flex()
                .items_start()
                .gap(px(6.))
                .child(icon(ic, 14., c))
                .child(sm(c, msg).whitespace_normal())
                .into_any_element()
        }
        let status_el: AnyElement = if reading {
            sm(t.text_secondary, "Reading and validating predictions against this benchmark…")
                .into_any_element()
        } else if path_changed {
            alert(
                "icons/triangle-alert.svg",
                t.warning_text,
                "File path changed — click Check file to validate the new file before scoring.",
            )
        } else if needs_scored_recheck {
            alert(
                "icons/triangle-alert.svg",
                t.warning_text,
                "Confidences were enabled after checking — click Check file to re-validate.",
            )
        } else if let Some(ref msg) = score_err {
            alert("icons/circle-alert.svg", t.danger_text, msg.clone())
        } else if let Some(ref s) = check_ok {
            let cond_part = if s.conditions.is_empty() {
                "unchanged only".into()
            } else {
                format!("{} of {} conditions", s.conditions.len(), b.plan.conditions.len())
            };
            let score_part = if s.has_scores { "with confidences" } else { "no confidences" };
            let parts_note = if s.parts_count > 0 {
                format!(" · sent in {} parts", s.parts_count)
            } else {
                String::new()
            };
            let left_out = if !s.missing_conditions.is_empty() && !s.conditions.is_empty() {
                let names: Vec<_> =
                    s.missing_conditions.iter().map(|c| u.app.bench_condition_name(c)).collect();
                format!(" Left out: {} (partial).", names.join(", "))
            } else {
                String::new()
            };
            let size_tag = if file_bytes > 0 {
                let (v, unit) = bytes(file_bytes);
                format!(" ({v} {unit})")
            } else {
                String::new()
            };
            alert(
                "icons/circle-check.svg",
                t.success_text,
                format!(
                    "{} answered · {cond_part} · {} {score_part}{parts_note}{size_tag}.{left_out}",
                    counted(s.images as u64, "image", "images"),
                    counted(s.boxes as u64, "box", "boxes"),
                ),
            )
        } else if let Some(ref msg) = check_err {
            alert("icons/circle-alert.svg", t.danger_text, msg.clone())
        } else {
            sm(t.text_tertiary, "A JSON file of {\"predictions\": [...]}, a bare JSON array, or JSONL: one record per image and condition, boxes as corners (x1, y1, x2, y2) in pixels.").whitespace_normal().into_any_element()
        };

        let scored_ctl = u.seg(
            "bench-ext-scored",
            &["Uses confidences", "No confidences"],
            usize::from(!scored),
            |this, i, cx| this.set_external_scored(i == 0, cx),
        );
        let scored_hint = if scored {
            "Every box's score is read; boxes without one count as 1."
        } else {
            "Every score is treated as 1: calibration is not measured and self-labeling has one operating point."
        };
        let how_btn = u.plain(
            "bench-ext-how",
            if show_how { "Hide helper command" } else { "How to generate predictions" },
            |this, _, cx| {
                if let Some(f) = this.bench.external.as_mut() {
                    f.show_how = !f.show_how;
                }
                cx.notify();
            },
        );
        let how_box = show_how.then(|| {
            let copy = u.copy_btn("bench-ext-copy-cmd", "Copy", helper_cmd.clone(), "Copied command");
            vstack(8.)
                .p(px(12.))
                .rounded(px(radius::MD))
                .bg(t.bg_inset)
                .border_1()
                .border_color(t.line_subtle)
                .child(sm(t.text_secondary, "Wrap any model behind bench_external.py (from github.com/himent12/folo-examples) to fetch images under every condition and upload predictions in parts:").whitespace_normal())
                .child(hstack(8.).child(sm(t.text_primary, helper_cmd).font_family(crate::theme::MONO).flex_1().min_w_0().ellipsis()).child(copy))
        });

        let submit_why = if submitting {
            Some("Scoring and uploading predictions")
        } else if reading {
            Some("Checking predictions file")
        } else if path_changed {
            Some("File path changed — click Check file first")
        } else if needs_scored_recheck {
            Some("Confidences changed — click Check file to re-validate")
        } else if score_err.is_some() {
            Some("Fix box scores or switch to No confidences")
        } else if check_ok.is_none() {
            Some("Choose and validate a predictions file first")
        } else if name_val.is_empty() {
            Some("Enter a name for the leaderboard")
        } else {
            None
        };
        let submit = u.opt(
            "bench-ext-submit",
            if submitting { "Scoring…" } else { "Score and add" },
            Btn::Primary,
            Some("icons/plus.svg"),
            submit_why,
            |this, _, cx| this.submit_external_entry(cx),
        );
        let cancel = u.plain("bench-ext-cancel", "Cancel", |this, w, cx| {
            this.close_bench_form(BenchForm::External, w, cx)
        });
        let body = form_body()
            .child(hwrap(8.).child(pick_btn).child(path_field).child(check_btn))
            .child(status_el)
            .child(form_row().child(field(&t, "Name on the leaderboard", name_field)).child(field(
                &t,
                "Confidences",
                scored_ctl,
            )))
            .child(sm(t.text_tertiary, scored_hint).whitespace_normal())
            .child(div().flex().child(how_btn))
            .children(how_box);
        panel_sub(&t, "Import external predictions", "Any model run elsewhere, scored here")
            .child(
                with_form_error(body, &t, error, true)
                    .child(div().flex().gap(px(8.)).child(submit).child(cancel)),
            )
            .into_any_element()
    }
}
