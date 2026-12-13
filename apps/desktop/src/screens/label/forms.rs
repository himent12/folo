//! Inline forms for Agent Labeling: Create or edit a labeling job, Add folder, and Export/Register as Dataset.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, Div, IntoElement, ParentElement, Styled, Window, div, px};

use super::{AppFn, ScreenDivExt, class_pill, field_sm, hstack, panel_col, sm, text_box, vstack};
use crate::api::{ApiError, LabelJob};
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::label::{LABEL_VAL_FRACTIONS, parse_class_list};
use crate::theme::{Theme, radius};
use crate::ui::*;

fn inline_error(t: &Theme, e: &ApiError) -> Div {
    div()
        .flex()
        .items_start()
        .gap(px(8.))
        .p(px(10.))
        .rounded(px(radius::MD))
        .bg(t.danger_muted)
        .child(icon("icons/circle-alert.svg", 14., t.danger_solid))
        .child(
            vstack(2.)
                .min_w_0()
                .child(sm(t.danger_text, e.message.clone()).wrap())
                .when_some(e.hint.clone(), |d, h| d.child(sm(t.text_secondary, h).wrap())),
        )
}

impl FoloApp {
    fn folder_row(
        &self,
        t: &Theme,
        input: folo_ui::Entity<crate::input::TextInput>,
        browse_key: &'static str,
        on_browse: impl AppFn,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let path_el = text_box(t, self, input, true, 34., window, cx).w_full();
        let browse =
            self.kit(window, cx).sec(browse_key, "Browse…", Some("icons/folder-open.svg"), on_browse);
        hstack(8.).child(div().grow().child(path_el)).child(browse)
    }

    #[allow(clippy::too_many_arguments)]
    fn label_form_card(
        &self,
        t: &Theme,
        title: &'static str,
        body: Div,
        err: Option<&ApiError>,
        prefix: &'static str,
        submitting: bool,
        submit_spec: (&'static str, &'static str, &'static str, &'static str),
        actions_pt: f32,
        on_cancel: impl AppFn,
        on_submit: impl AppFn,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let compact = prefix == "label-edit" && window.viewport_size().height < px(700.);
        let mut ui = self.kit(window, cx);
        let cancel = ui.sec(&format!("{prefix}-cancel"), "Cancel", None, on_cancel);
        let submit = ui.opt(
            &format!("{prefix}-submit"),
            if submitting { submit_spec.0 } else { submit_spec.1 },
            Btn::Primary,
            (!submitting).then_some(submit_spec.2),
            submitting.then_some(submit_spec.3),
            on_submit,
        );
        let actions = div()
            .flex()
            .justify_end()
            .gap(px(8.))
            .when(!compact && actions_pt > 0., |d| d.items_center().pt(px(actions_pt)))
            .child(cancel)
            .child(submit);
        let header = panel_header(t, title);
        let fields = body.p(px(16.)).children(err.map(|e| inline_error(t, e)));
        if compact {
            panel_col(t).child(header.child(actions)).child(fields).into_any_element()
        } else {
            panel_col(t).child(header).child(fields.child(actions)).into_any_element()
        }
    }

    pub(super) fn new_label_job_form(
        &self,
        t: &Theme,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(form) = self.label.new_job.as_ref() else { return div().into_any_element() };
        let edit = form.editing.is_some();
        let compact = edit && window.viewport_size().height < px(700.);
        let classes_preview = parse_class_list(&form.classes.read(cx).text());
        let inp = |e| text_box(t, self, e, false, 34., window, cx).w_full();
        let (name_el, classes_el, instr_el) =
            (inp(form.name.clone()), inp(form.classes.clone()), inp(form.instructions.clone()));
        let (path_inp, err, sub) = (form.path.clone(), form.error.clone(), form.submitting);
        let folder = (!edit).then(|| {
            self.folder_row(
                t,
                path_inp,
                "label-new-browse",
                |this, _, cx| this.browse_new_label_folder(cx),
                window,
                cx,
            )
        });
        // Keep the review canvas in view on short windows. Fields wrap if space runs out.
        let instructions = field_sm(t, "Instructions for the agent (optional)", instr_el);
        let fields = div()
            .flex()
            .flex_wrap()
            .gap(px(12.))
            .child(field_sm(t, "Name", name_el).flex_1().min_w(px(200.)))
            .child(field_sm(t, "Classes (comma-separated)", classes_el).flex_1().min_w(px(260.)));
        let mut below = None;
        let fields = if compact {
            fields.child(instructions.flex_1().min_w(px(260.)))
        } else {
            below = Some(instructions);
            fields
        };
        let protected = form.editing.as_ref().is_some_and(|j| self.label_job_has_boxes(&j.id));
        let body = vstack(12.)
            .child(fields)
            .when(!classes_preview.is_empty() || protected, |d| {
                d.child(
                    div()
                        .flex()
                        .items_center()
                        .flex_wrap()
                        .gap(px(6.))
                        .children(
                            classes_preview.iter().enumerate().take(16).map(|(i, c)| class_pill(t, i, c)),
                        )
                        .when(protected, |d| {
                            d.child(
                                sm(
                                    t.text_secondary,
                                    "Keep class positions. Rename in place or append classes.",
                                )
                                .wrap(),
                            )
                        }),
                )
            })
            .when_some(folder, |d, folder| d.child(field_sm(t, "Source folder (optional)", folder)))
            .children(below);
        self.label_form_card(
            t,
            if edit { "Edit labeling job" } else { "New labeling job" },
            body,
            err.as_ref(),
            if edit { "label-edit" } else { "label-new" },
            sub,
            if edit {
                ("Saving…", "Save changes", "icons/check.svg", "Saving job changes")
            } else {
                ("Creating…", "Create job", "icons/plus.svg", "Creating labeling job")
            },
            4.,
            |this, w, cx| this.close_new_label_job(w, cx),
            |this, _, cx| this.submit_new_label_job(cx),
            window,
            cx,
        )
    }

    pub(super) fn add_label_folder_form(
        &self,
        t: &Theme,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(form) = self.label.add_folder.as_ref() else { return div().into_any_element() };
        let (path_inp, err, sub) = (form.path.clone(), form.error.clone(), form.submitting);
        let folder = self.folder_row(
            t,
            path_inp,
            "label-add-browse",
            |this, _, cx| this.browse_add_label_folder(cx),
            window,
            cx,
        );
        let body = vstack(10.)
            .child(
                sm(
                    t.text_tertiary,
                    "Images in the folder on the server's machine are read in place, not copied.",
                )
                .wrap(),
            )
            .child(folder);
        self.label_form_card(
            t,
            "Add images from folder",
            body,
            err.as_ref(),
            "label-add",
            sub,
            ("Adding…", "Add images", "icons/plus.svg", "Importing images"),
            0.,
            |this, w, cx| this.close_add_label_folder(w, cx),
            |this, _, cx| this.submit_add_label_folder(cx),
            window,
            cx,
        )
    }

    pub(super) fn export_label_dataset_form(
        &self,
        t: &Theme,
        job: &LabelJob,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(form) = self.label.export_ds.as_ref() else { return div().into_any_element() };
        let name_el = text_box(t, self, form.name.clone(), false, 34., window, cx).w_full();
        let val_idx = form.val_idx.min(LABEL_VAL_FRACTIONS.len() - 1);
        let labeled = job.counts.labeled;
        let val_n =
            ((labeled as f32 * LABEL_VAL_FRACTIONS[val_idx]).round() as u64).min(labeled.saturating_sub(1));
        let train_n = labeled.saturating_sub(val_n);
        let left = job.counts.pending + job.counts.failed;
        let tail = if left > 0 { format!(" {} unlabeled left out.", int(left)) } else { String::new() };
        let summary =
            format!("{} train · {} val ({} boxes).{tail}", int(train_n), int(val_n), int(job.counts.boxes));
        let (err, sub) = (form.error.clone(), form.submitting);
        let val_seg =
            self.kit(window, cx).seg("label-export-val", &["10%", "20%", "30%"], val_idx, |this, idx, cx| {
                if let Some(f) = this.label.export_ds.as_mut() {
                    f.val_idx = idx.min(LABEL_VAL_FRACTIONS.len() - 1);
                    cx.notify();
                }
            });
        let body = vstack(12.)
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_end()
                    .gap(px(16.))
                    .child(field_sm(t, "Dataset name", name_el).flex_1().min_w(px(220.)))
                    .child(field_sm(t, "Validation split", val_seg)),
            )
            .child(sm(t.text_secondary, summary).wrap());
        self.label_form_card(
            t,
            "Export as YOLO dataset",
            body,
            err.as_ref(),
            "label-export",
            sub,
            ("Exporting…", "Export & register dataset", "icons/database.svg", "Writing YOLO dataset"),
            0.,
            |this, w, cx| this.close_export_label_dataset(w, cx),
            |this, _, cx| this.submit_export_label_dataset(cx),
            window,
            cx,
        )
    }
}
