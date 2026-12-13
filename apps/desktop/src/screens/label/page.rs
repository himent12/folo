//! The Labeling job detail screen (`Route::LabelJob(id)`): header, inline forms, image review
//! workspace, and agent runner / logs rail.

use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, div};

use super::{ScreenDivExt, empty_panel, hstack, hwrap, job_status, row, sm, unlabeled_count, vstack, w_fix};
use crate::api::LabelImageStatus;
use crate::app::{FoloApp, Route};
use crate::controls::Btn;
use crate::screens::{detail_header, loading_rows, page_header};
use crate::theme::{theme, ty};
use crate::ui::*;

impl FoloApp {
    pub fn label_job_view(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        self.ensure_label_job(id, cx);

        if self.label_unsupported() {
            return self.label_unsupported_frame(&t, window, cx);
        }
        if let Some(e) = self.label_jobs_error() {
            let header = page_header(&t, "Labeling job", "Could not load job", vec![]);
            let body = self.error_panel(&e, "label-job-retry", window, cx);
            return self.page_frame(&t, header, body, cx);
        }
        let Some(jobs) = self.label.jobs.ready() else {
            let header = page_header(&t, "Labeling job", "Loading…", vec![]);
            let body = panel(&t).child(loading_rows(&t, "label-job", 4)).into_any_element();
            return self.page_frame(&t, header, body, cx);
        };
        let Some(job) = jobs.iter().find(|j| j.id == id).cloned() else {
            let back = self
                .kit(window, cx)
                .sec(
                    "label-not-found-back",
                    "All labeling jobs",
                    Some("icons/arrow-left.svg"),
                    |this, w, cx| this.navigate(Route::LabelJobs, w, cx),
                )
                .into_any_element();
            let header = page_header(&t, "Labeling job", "Not found", vec![back]);
            let body = empty_panel(
                &t,
                "icons/circle-alert.svg",
                "Labeling job not found",
                &format!("No labeling job `{id}` exists on this server."),
                Tone::Neutral,
                None,
            );
            return self.page_frame(&t, header, body, cx);
        };

        if std::mem::take(&mut self.label.focus_edit_after_save)
            && !self.any_overlay()
            && self.label.new_job.is_none()
        {
            self.focus_key_and_reveal("label-edit", window, cx);
        }
        let reviewed_n = self.label.images.get(id).and_then(|l| l.ready()).map(|imgs| {
            imgs.iter().filter(|i| i.status == LabelImageStatus::Labeled && i.reviewed).count() as u64
        });
        let (st_label, st_tone, st_kind) = job_status(&job);
        let title_row = hstack(8.)
            .min_w_0()
            .child(text(ty::X2XL, t.text_primary).ellipsis().child(job.name.clone()))
            .child(status_mark(st_kind, st_kind.hue(&t), format!("label-hd-{}", job.id)))
            .child(badge(&t, st_label, st_tone));

        let mut facts = vec![
            counted(job.counts.images, "image", "images"),
            format!("{} labeled", int(job.counts.labeled)),
        ];
        if job.counts.labeled > 0
            && let Some(rev) = reviewed_n
        {
            facts.push(format!("{} / {} reviewed", int(rev), int(job.counts.labeled)));
        }
        facts.push(counted(job.classes.len() as u64, "class", "classes"));
        let made_ds = job.dataset_id.as_ref().and_then(|ds_id| {
            let ds = self.store.dataset_summary(ds_id)?;
            Some((ds.id.clone(), format!("Dataset: {}", ds.name)))
        });

        let export_why = if job.status.is_active() {
            Some("Wait for the agent to finish before exporting")
        } else if job.counts.labeled == 0 {
            Some("Label at least one image first")
        } else {
            None
        };
        let export_variant = if export_why.is_none() && job.counts.images > 0 && unlabeled_count(&job) == 0 {
            Btn::Primary
        } else {
            Btn::Secondary
        };
        let confirming_del = self.label.confirm_delete_job.as_deref() == Some(job.id.as_str());
        let busy_del = self.label.busy.contains(&job.id);
        // Keep room for a full editor and its tools before adding a third column.
        let content_w = self.content_width(window);
        let rail_w = 304.;
        let stacked = content_w < 864. + rail_w + 16.;
        let editing =
            self.label.new_job.as_ref().and_then(|f| f.editing.as_ref()).is_some_and(|j| j.id == job.id);
        let edit_why = if job.status.is_active() {
            Some("Wait for the agent to finish before editing this job")
        } else if self.label.editor.is_dirty() {
            Some("Save or discard your box edits before editing this job")
        } else {
            None
        };
        let mut ui = self.kit(window, cx);
        let jid_edit = job.id.clone();
        let edit_btn = ui.opt(
            "label-edit",
            "Edit job",
            Btn::Secondary,
            Some("icons/pencil.svg"),
            edit_why,
            move |this, w, cx| this.edit_label_job(&jid_edit, w, cx),
        );
        let made_link = made_ds.map(|(target, label)| {
            ui.sec("label-open-ds", label, Some("icons/database.svg"), move |this, w, cx| {
                this.navigate(Route::Dataset(target.clone()), w, cx)
            })
        });
        let jid_add = job.id.clone();
        let add_btn =
            ui.sec("label-add-folder", "Add folder", Some("icons/folder-open.svg"), move |this, w, cx| {
                this.open_add_label_folder(&jid_add, w, cx)
            });
        let job_for_export = job.clone();
        let export_btn = ui.opt(
            "label-export-open",
            "Create dataset",
            export_variant,
            Some("icons/database.svg"),
            export_why,
            move |this, w, cx| this.open_export_label_dataset(&job_for_export, w, cx),
        );
        let (del_lbl, del_kind, del_ic, del_off) = if job.status.is_active() {
            (
                "Delete",
                Btn::Secondary,
                Some("icons/trash-2.svg"),
                Some("Stop the active agent run before deleting this job"),
            )
        } else if busy_del {
            ("Deleting…", Btn::Danger, None, Some("Deleting job"))
        } else if confirming_del {
            ("Confirm delete", Btn::Danger, Some("icons/trash-2.svg"), None)
        } else {
            ("Delete", Btn::Secondary, Some("icons/trash-2.svg"), None)
        };
        let jid_del = job.id.clone();
        let del_btn = ui.opt("label-del-job", del_lbl, del_kind, del_ic, del_off, move |this, _, cx| {
            if confirming_del {
                this.delete_label_job(&jid_del, cx);
            } else {
                this.label.confirm_delete_job = Some(jid_del.clone());
                cx.notify();
            }
        });
        let subtitle = hwrap(8.).child(sm(t.text_secondary, facts.join(" · "))).children(made_link);
        let mut actions = Vec::new();
        if stacked {
            actions.push(
                ui.sec("label-jump-agent", "Agent", Some("icons/chevron-down.svg"), |this, w, cx| {
                    // Show the controls below the header, even when the header already peeks
                    // into the viewport. Focus reveal also handles very long instructions.
                    this.page_scroll.scroll_to_bottom();
                    this.focus_key_and_reveal("label-jump-review", w, cx);
                })
                .into_any_element(),
            );
        }
        if !editing {
            actions.extend([
                edit_btn.into_any_element(),
                add_btn.into_any_element(),
                export_btn.into_any_element(),
                del_btn.into_any_element(),
            ]);
        }
        let header = detail_header(&t, title_row, subtitle, actions);

        let edit_form = editing.then(|| self.new_label_job_form(&t, window, cx));
        let add_form = self
            .label
            .add_folder
            .as_ref()
            .is_some_and(|f| f.job == job.id)
            .then(|| self.add_label_folder_form(&t, window, cx));
        let export_form = self
            .label
            .export_ds
            .as_ref()
            .is_some_and(|f| f.job == job.id)
            .then(|| self.export_label_dataset_form(&t, &job, window, cx));

        let review_w = if stacked { content_w } else { content_w - rail_w - 16. };
        let main = self.label_review_workspace(&t, &job, review_w, window, cx);
        let rail = self.label_agent_rail(&t, &job, stacked, window, cx);
        let workspace = if stacked {
            vstack(16.).child(main).child(rail)
        } else {
            row(16.).items_start().child(div().grow().child(main)).child(w_fix(rail_w).min_w_0().child(rail))
        };
        let body = vstack(16.).children(edit_form).children(add_form).children(export_form).child(workspace);
        self.page_frame(&t, header, body, cx)
    }
}
