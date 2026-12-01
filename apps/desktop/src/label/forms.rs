//! Inline form controllers for Agent Labeling: New job, Add folder, Export dataset, and Esc/Ctrl+Enter.

use folo_ui::{AppContext, Context, Entity, FocusHandle, Focusable, Window};

use super::actions::{LABEL_VAL_FRACTIONS, validate_new_job};
use super::state::{AddFolderForm, ExportDatasetForm, NewLabelJobForm};
use crate::api::*;
use crate::app::{FoloApp, Route, act};
use crate::input::TextInput;
use crate::ui::Tone;

enum LabelFormKind {
    NewJob,
    AddFolder,
    ExportDs,
}

impl FoloApp {
    fn capture_label_return_focus(
        &self,
        openers: &[&'static str],
        window: &Window,
        cx: &Context<Self>,
    ) -> Option<FocusHandle> {
        let fh = window.focused(cx)?;
        openers.iter().any(|k| self.focus.borrow().get(*k).is_some_and(|h| h.id == fh.id)).then_some(fh)
    }

    fn restore_label_focus(
        &mut self,
        target: Option<FocusHandle>,
        fallback_key: &'static str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let fh = target.unwrap_or_else(|| self.fh(fallback_key, cx));
        window.focus(&fh);
        self.verify_focus = Some(fh);
    }

    fn browse_label_folder(
        &mut self,
        path_input: Entity<TextInput>,
        seq: u64,
        is_new_job: bool,
        cx: &mut Context<Self>,
    ) {
        let rx = cx.prompt_for_paths(folo_ui::PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Select image folder".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await
                && let Some(p) = paths.into_iter().next()
            {
                let text = p.to_string_lossy().to_string();
                let _ = this.update(cx, |this, cx| {
                    let active = if is_new_job {
                        this.label.new_job.as_ref().is_some_and(|f| f.seq == seq)
                    } else {
                        this.label.add_folder.as_ref().is_some_and(|f| f.seq == seq)
                    };
                    if active {
                        path_input.update(cx, |i, cx| i.set_text(text, cx));
                        cx.notify();
                    }
                });
            }
        })
        .detach();
    }

    pub fn open_new_label_job(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.label_on() {
            return;
        }
        let return_focus = self.capture_label_return_focus(&["label-new", "label-empty-new"], window, cx);
        self.label.form_seq += 1;
        let seq = self.label.form_seq;
        let name = cx.new(|cx| TextInput::new("e.g. street-scenes", cx));
        let classes = cx.new(|cx| TextInput::new("car, person, bicycle", cx));
        let path = cx.new(|cx| TextInput::new("Optional folder path on the server", cx));
        let instructions =
            cx.new(|cx| TextInput::new("Optional instructions for the agent (what to include or skip)", cx));
        let fh = name.read(cx).focus_handle(cx);
        window.focus(&fh);
        self.label.new_job = Some(NewLabelJobForm {
            seq,
            name,
            classes,
            path,
            instructions,
            return_focus,
            submitting: false,
            touched: false,
            error: None,
        });
        cx.notify();
    }

    fn fail_label_form(&mut self, kind: LabelFormKind, seq: u64, err: ApiError, cx: &mut Context<Self>) {
        let slot = match kind {
            LabelFormKind::NewJob => self
                .label
                .new_job
                .as_mut()
                .filter(|f| f.seq == seq)
                .map(|f| (&mut f.submitting, &mut f.error)),
            LabelFormKind::AddFolder => self
                .label
                .add_folder
                .as_mut()
                .filter(|f| f.seq == seq)
                .map(|f| (&mut f.submitting, &mut f.error)),
            LabelFormKind::ExportDs => self
                .label
                .export_ds
                .as_mut()
                .filter(|f| f.seq == seq)
                .map(|f| (&mut f.submitting, &mut f.error)),
        };
        if let Some((submitting, error)) = slot {
            *submitting = false;
            *error = Some(err);
        } else {
            self.toast(Tone::Danger, err.message, err.hint.map(Into::into), cx);
        }
    }

    fn close_label_form(
        &mut self,
        ret: Option<FocusHandle>,
        fallback_key: &'static str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.restore_label_focus(ret, fallback_key, window, cx);
        cx.notify();
    }

    pub fn close_new_label_job(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let ret = self.label.new_job.take().and_then(|f| f.return_focus);
        self.close_label_form(ret, "label-new", window, cx);
    }

    pub fn close_add_label_folder(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let ret = self.label.add_folder.take().and_then(|f| f.return_focus);
        self.close_label_form(ret, "label-add-folder", window, cx);
    }

    pub fn close_export_label_dataset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let ret = self.label.export_ds.take().and_then(|f| f.return_focus);
        self.close_label_form(ret, "label-export-open", window, cx);
    }

    pub fn browse_new_label_folder(&mut self, cx: &mut Context<Self>) {
        if let Some((path, seq)) = self.label.new_job.as_ref().map(|f| (f.path.clone(), f.seq)) {
            self.browse_label_folder(path, seq, true, cx);
        }
    }

    pub fn submit_new_label_job(&mut self, cx: &mut Context<Self>) {
        let Some(form) = self.label.new_job.as_mut() else { return };
        if form.submitting {
            return;
        }
        form.touched = true;
        let name = form.name.read(cx).text().trim().to_string();
        let classes_raw = form.classes.read(cx).text().to_string();
        let path_raw = form.path.read(cx).text().trim().to_string();
        let instructions = form.instructions.read(cx).text().trim().to_string();
        let classes = match validate_new_job(&name, &classes_raw, &instructions) {
            Ok(c) => c,
            Err(msg) => {
                form.error = Some(ApiError::new("invalid_body", msg));
                cx.notify();
                return;
            }
        };
        form.submitting = true;
        form.error = None;
        let seq = form.seq;
        let req =
            CreateLabelJob { name, classes, instructions, path: (!path_raw.is_empty()).then_some(path_raw) };
        cx.notify();
        self.fetch_label(
            cx,
            move |api| api.create_label_job(&req),
            move |this, r, cx| {
                let mine = this.label.new_job.as_ref().is_some_and(|f| f.seq == seq);
                match r {
                    Ok(job) => {
                        let (id, title, n_cls) = (job.id.clone(), job.name.clone(), job.classes.len());
                        let had_list = this.label.jobs.ready().is_some();
                        this.upsert_label_job(job);
                        if !had_list {
                            this.refresh_label_jobs(cx);
                        }
                        if mine {
                            this.label.new_job = None;
                            this.route_pending = Some(Route::LabelJob(id));
                        }
                        this.toast(
                            Tone::Accent,
                            format!("Created {title}"),
                            Some(crate::ui::counted(n_cls as u64, "class", "classes").into()),
                            cx,
                        );
                    }
                    Err(e) => this.fail_label_form(LabelFormKind::NewJob, seq, e, cx),
                }
            },
        );
    }

    pub fn open_add_label_folder(&mut self, job_id: &str, window: &mut Window, cx: &mut Context<Self>) {
        let return_focus =
            self.capture_label_return_focus(&["label-add-folder", "label-imgs-empty-add"], window, cx);
        self.label.export_ds = None;
        self.label.form_seq += 1;
        let path = cx.new(|cx| TextInput::new("Folder or image path on the server", cx));
        let fh = path.read(cx).focus_handle(cx);
        window.focus(&fh);
        self.label.add_folder = Some(AddFolderForm {
            job: job_id.to_string(),
            seq: self.label.form_seq,
            path,
            return_focus,
            submitting: false,
            error: None,
        });
        cx.notify();
    }

    pub fn browse_add_label_folder(&mut self, cx: &mut Context<Self>) {
        if let Some((path, seq)) = self.label.add_folder.as_ref().map(|f| (f.path.clone(), f.seq)) {
            self.browse_label_folder(path, seq, false, cx);
        }
    }

    pub fn submit_add_label_folder(&mut self, cx: &mut Context<Self>) {
        let Some(form) = self.label.add_folder.as_mut() else { return };
        if form.submitting {
            return;
        }
        let path = form.path.read(cx).text().trim().to_string();
        if path.is_empty() {
            form.error = Some(ApiError::new("invalid_body", "Enter a folder path."));
            cx.notify();
            return;
        }
        form.submitting = true;
        form.error = None;
        let (job_id, seq) = (form.job.clone(), form.seq);
        let (seen_job_seq, req, jid) =
            (self.job_event_seq(&job_id), ImportLabelImages { path }, job_id.clone());
        cx.notify();
        self.fetch_label(
            cx,
            move |api| api.import_label_images(&jid, &req),
            move |this, r, cx| match r {
                Ok(res) => {
                    this.label.add_folder.take_if(|f| f.seq == seq);
                    let (added_n, skipped_n) = (res.added.len(), res.skipped.len());
                    this.upsert_label_job_if_fresh(res.job, seen_job_seq);
                    this.reload_label_images(&job_id, cx);
                    let body = (skipped_n > 0).then(|| format!("{skipped_n} skipped").into());
                    this.toast(
                        Tone::Success,
                        format!("Added {}", crate::ui::counted(added_n as u64, "image", "images")),
                        body,
                        cx,
                    );
                }
                Err(e) => this.fail_label_form(LabelFormKind::AddFolder, seq, e, cx),
            },
        );
    }

    pub fn open_export_label_dataset(&mut self, job: &LabelJob, window: &mut Window, cx: &mut Context<Self>) {
        let return_focus = self.capture_label_return_focus(&["label-export-open"], window, cx);
        self.label.add_folder = None;
        self.label.form_seq += 1;
        let default_name = job.name.clone();
        let name = cx.new(|cx| {
            let mut i = TextInput::new("Dataset name", cx);
            i.set_text(default_name, cx);
            i
        });
        let fh = name.read(cx).focus_handle(cx);
        window.focus(&fh);
        self.label.export_ds = Some(ExportDatasetForm {
            job: job.id.clone(),
            seq: self.label.form_seq,
            name,
            val_idx: 1,
            return_focus,
            submitting: false,
            error: None,
        });
        cx.notify();
    }

    pub fn submit_export_label_dataset(&mut self, cx: &mut Context<Self>) {
        let Some(form) = self.label.export_ds.as_mut() else { return };
        if form.submitting {
            return;
        }
        let job_id = form.job.clone();
        if self.label.editor.is_dirty() && self.label.editor.job_id.as_deref() == Some(job_id.as_str()) {
            form.error = Some(ApiError::new(
                "unsaved_edits",
                "Save or discard your unsaved box edits before creating a dataset.",
            ));
            cx.notify();
            return;
        }
        let name = form.name.read(cx).text().trim().to_string();
        if name.is_empty() {
            form.error = Some(ApiError::new("invalid_body", "Enter a dataset name."));
            cx.notify();
            return;
        }
        form.submitting = true;
        form.error = None;
        let seq = form.seq;
        let val_fraction = LABEL_VAL_FRACTIONS[form.val_idx.min(LABEL_VAL_FRACTIONS.len() - 1)];
        let (req, jid) = (LabelDatasetRequest { name: Some(name), val_fraction, seed: 0 }, job_id.clone());
        cx.notify();
        self.fetch_label(
            cx,
            move |api| api.create_label_dataset(&jid, &req),
            move |this, r, cx| match r {
                Ok(ds) => {
                    this.label.export_ds.take_if(|f| f.seq == seq);
                    let (ds_id, ds_name, total) = (ds.id.clone(), ds.name.clone(), ds.splits.total());
                    if let Some(list) = this.store.datasets.ready_mut() {
                        super::load::upsert_by_id(list, ds, |d| d.id.as_str(), false);
                    }
                    if let Some(job) =
                        this.label.jobs.ready_mut().and_then(|js| js.iter_mut().find(|j| j.id == job_id))
                    {
                        this.label.jobs_seq += 1;
                        job.dataset_id = Some(ds_id.clone());
                    }
                    this.refresh_label_jobs(cx);
                    this.toast_with(
                        Tone::Success,
                        format!("Exported dataset {ds_name}"),
                        Some(format!("{total} images registered and ready to train.").into()),
                        Some((
                            "Open dataset".into(),
                            act(move |this, w, cx| this.navigate(Route::Dataset(ds_id.clone()), w, cx)),
                        )),
                        cx,
                    );
                }
                Err(e) => this.fail_label_form(LabelFormKind::ExportDs, seq, e, cx),
            },
        );
    }

    /// Closes an inline labeling form or delete confirmation on `Esc`, restoring focus.
    pub fn dismiss_label_form(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if self.label.new_job.is_some() {
            self.close_new_label_job(window, cx);
        } else if self.label.add_folder.is_some() {
            self.close_add_label_folder(window, cx);
        } else if self.label.export_ds.is_some() {
            self.close_export_label_dataset(window, cx);
        } else if self.label.confirm_delete_job.take().is_some() {
            self.restore_label_focus(None, "label-del-job", window, cx);
            cx.notify();
        } else if self.label.confirm_delete_image.take().is_some() {
            self.restore_label_focus(None, "label-rm-img", window, cx);
            cx.notify();
        } else if self.label.editor.cancel_transform()
            || self.label.editor.cancel_draw()
            || self.label.editor.pending_switch.take().is_some()
            || self.label.selected_box.take().is_some()
        {
            self.label.editor.hover_handle = None;
            self.label.editor.hover_move = false;
            cx.notify();
        } else if self.label.editor.tool == super::editor::EditTool::Draw {
            self.label.editor.tool = super::editor::EditTool::Select;
            self.label.editor.hover_handle = None;
            self.label.editor.hover_move = false;
            cx.notify();
        } else {
            return false;
        }
        true
    }

    /// Submits the open inline labeling form on `Ctrl+Enter`.
    pub fn submit_label_form(&mut self, cx: &mut Context<Self>) -> bool {
        if self.label.new_job.is_some() {
            self.submit_new_label_job(cx);
        } else if self.label.add_folder.is_some() {
            self.submit_add_label_folder(cx);
        } else if self.label.export_ds.is_some() {
            self.submit_export_label_dataset(cx);
        } else {
            return false;
        }
        true
    }
}
