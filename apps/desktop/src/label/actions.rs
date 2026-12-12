//! Mutations, inline form controllers, and run actions for Agent Labeling.

use folo_ui::{AppContext, Context, Entity, FocusHandle, Focusable, Window};

use super::editor::{EditTool, PendingImageSwitch};
use super::sync::{route_label, upsert_by_id};
use super::{
    AddFolderForm, ExportDatasetForm, LABEL_VAL_FRACTIONS, NewLabelJobForm, SelectedBox, filter_label_images,
    validate_new_job,
};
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
    /// Returns the filtered images of `job_id` under the current status + class filters.
    pub fn current_filtered_label_images(&self, job_id: &str) -> Vec<LabelImage> {
        let Some(all) = self.label.images.get(job_id).and_then(|l| l.ready()) else { return Vec::new() };
        filter_label_images(all, self.label.img_filter, self.label.class_filter)
            .into_iter()
            .cloned()
            .collect()
    }

    pub(super) fn dirty_editor_image_id(&self, job_id: &str) -> Option<&str> {
        let dirty_id = self.label.editor.image_id.as_deref().filter(|_| {
            self.label.editor.is_dirty() && self.label.editor.job_id.as_deref() == Some(job_id)
        })?;
        self.label_image_by_id(job_id, dirty_id).map(|_| dirty_id)
    }

    /// Ensures `label.selected_image` points to a valid image in the current filtered set (keeping
    /// an image with unsaved local edits selected while it still exists in the job).
    pub fn reconcile_selected_label_image(&mut self, job_id: &str) {
        if let Some(dirty_id) = self.dirty_editor_image_id(job_id).map(str::to_string) {
            self.label.selected_image = Some(dirty_id);
            return;
        }
        let shown = self.current_filtered_label_images(job_id);
        if shown.is_empty() {
            (self.label.selected_image, self.label.selected_box) = (None, None);
            return;
        }
        if !self.label.selected_image.as_deref().is_some_and(|sel| shown.iter().any(|im| im.id == sel)) {
            self.label.selected_image = Some(shown[0].id.clone());
            self.clear_box_selection();
            (self.label.zoom, self.label.pan) = (1.0, (0., 0.));
        }
    }

    /// Selects a specific image in the review workspace, resetting box selection, draft, and zoom.
    pub fn select_label_image(&mut self, image_id: String, cx: &mut Context<Self>) {
        (self.label.pending_advance, self.label.editor.pending_switch) = (None, None);
        if self.label.selected_image.as_deref() != Some(image_id.as_str()) {
            self.label.selected_image = Some(image_id);
            self.clear_box_selection();
            (self.label.zoom, self.label.pan, self.label.review_error, self.label.confirm_delete_image) =
                (1.0, (0., 0.), None, None);
            self.label.editor.clear_drag();
            cx.notify();
        }
    }

    /// Steps through the filtered images (`delta = -1` prev, `+1` next).
    pub fn step_label_image(&mut self, job_id: &str, delta: i32, cx: &mut Context<Self>) {
        let shown = self.current_filtered_label_images(job_id);
        if shown.is_empty() {
            return;
        }
        let cur = self
            .label
            .selected_image
            .as_deref()
            .and_then(|id| shown.iter().position(|im| im.id == id))
            .unwrap_or(0);
        let next = (cur as i32 + delta).rem_euclid(shown.len() as i32) as usize;
        self.select_label_image(shown[next].id.clone(), cx);
    }

    /// Return a clean, reviewed frame to the review queue without rewriting its boxes or source.
    pub(crate) fn mark_label_not_reviewed(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        let Some(im) = self.label_image_by_id(job_id, image_id) else { return };
        if !im.reviewed
            || im.status != LabelImageStatus::Labeled
            || self.label_edit_blocked(job_id, im).is_some()
            || self.label.editor.is_dirty()
        {
            return;
        }
        let req = UpdateLabelImage {
            boxes: None,
            reviewed: Some(false),
            expect: Some(self.label.editor.expect_rev.clone()),
        };
        self.send_label_image_update(job_id, image_id, req, None, None, false, cx);
    }

    /// Save edits or approve an unreviewed image, then advance. Reviewed frames need no write.
    pub fn approve_label_image(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        let Some(im) = self.label_image_by_id(job_id, image_id) else { return };
        if self.label_edit_blocked(job_id, im).is_some() {
            return;
        }
        if self.label.editor.is_dirty_for(job_id, image_id) {
            return self.save_label_edits(job_id, image_id, true, cx);
        }
        if im.status == LabelImageStatus::Labeled && im.reviewed {
            return self.request_step_label_image(job_id, 1, cx);
        }
        let next_after = self.next_image_after(job_id, image_id);
        let expect = Some(label_box_revision(&im.boxes));
        let req = if im.status == LabelImageStatus::Labeled {
            UpdateLabelImage { boxes: None, reviewed: Some(true), expect }
        } else {
            UpdateLabelImage { boxes: Some(im.boxes.clone()), reviewed: Some(true), expect }
        };
        self.send_label_image_update(job_id, image_id, req, next_after, None, false, cx);
    }

    pub(super) fn next_image_after(&self, job_id: &str, current_id: &str) -> Option<String> {
        let shown = self.current_filtered_label_images(job_id);
        let pos = shown.iter().position(|im| im.id == current_id)?;
        shown.get(pos + 1).or_else(|| pos.checked_sub(1).and_then(|p| shown.get(p))).map(|im| im.id.clone())
    }

    fn begin_label_mutation(&mut self) -> u64 {
        self.label.mutating = true;
        self.label.mutating_seq += 1;
        self.label.review_error = None;
        self.label.mutating_seq
    }

    fn end_label_mutation(&mut self, seq: u64) {
        if self.label.mutating_seq == seq {
            self.label.mutating = false;
        }
    }

    pub(super) fn job_event_seq(&self, job_id: &str) -> u64 {
        self.label.job_event_seq.get(job_id).copied().unwrap_or(0)
    }

    fn upsert_label_job_if_fresh(&mut self, job: LabelJob, seen_seq: u64) {
        if self.job_event_seq(&job.id) == seen_seq {
            self.upsert_label_job(job, false);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn send_label_image_update(
        &mut self,
        job_id: &str,
        image_id: &str,
        req: UpdateLabelImage,
        advance_to: Option<String>,
        then_switch: Option<PendingImageSwitch>,
        clear_box: bool,
        cx: &mut Context<Self>,
    ) {
        let mseq = self.begin_label_mutation();
        let key = (job_id.to_string(), image_id.to_string());
        let seen_img_seq = self.label.image_event_seq.get(&key).copied().unwrap_or(0);
        self.label.pending_advance = advance_to.as_ref().map(|n| (key.0.clone(), key.1.clone(), n.clone()));
        let ((jid, iid), (jid2, iid2)) = (key.clone(), key);
        cx.notify();
        self.fetch_label(
            cx,
            move |api| api.update_label_image(&jid, &iid, &req),
            move |this, r, cx| {
                this.end_label_mutation(mseq);
                let on_job = route_label(&this.route) == Some(jid2.as_str());
                let still_adv = advance_to.as_ref().is_some_and(|n| {
                    this.label.pending_advance.as_ref() == Some(&(jid2.clone(), iid2.clone(), n.clone()))
                });
                if still_adv {
                    this.label.pending_advance = None;
                }
                match r {
                    Ok(updated) => {
                        let fresh = this
                            .label
                            .image_event_seq
                            .get(&(jid2.clone(), iid2.clone()))
                            .copied()
                            .unwrap_or(0)
                            == seen_img_seq;
                        let (new_rev, new_len, saved_boxes) =
                            (label_box_revision(&updated.boxes), updated.boxes.len(), updated.boxes.clone());
                        if fresh {
                            this.upsert_label_image(&jid2, updated);
                        }
                        this.refresh_label_jobs(cx);
                        if on_job {
                            if this.label.editor.is_for(&jid2, &iid2) {
                                this.label.editor.commit_saved(saved_boxes);
                                if !fresh {
                                    let _ = this.ensure_label_editor_synced(&jid2, &iid2);
                                }
                            }
                            if fresh {
                                if clear_box {
                                    if this.label.selected_box.as_ref().is_some_and(|s| s.image_id == iid2) {
                                        this.clear_box_selection();
                                    }
                                } else if let Some(sel) = this.label.selected_box.as_mut()
                                    && sel.image_id == iid2
                                {
                                    if sel.index < new_len {
                                        sel.revision = new_rev;
                                    } else {
                                        this.label.selected_box = None;
                                    }
                                }
                            }
                            if let Some(sw) = then_switch {
                                this.execute_pending_label_switch(&jid2, sw, cx);
                            } else if let Some(next_id) = advance_to
                                && (still_adv || this.label.selected_image.as_deref() == Some(iid2.as_str()))
                            {
                                this.select_label_image(next_id, cx);
                            }
                            this.reconcile_selected_label_image(&jid2);
                        }
                    }
                    Err(e) => {
                        this.label.editor.pending_switch = None;
                        if e.code == "label_boxes_changed" {
                            if on_job
                                && !this.label.editor.is_dirty_for(&jid2, &iid2)
                                && this.label.selected_box.as_ref().is_some_and(|s| s.image_id == iid2)
                            {
                                this.clear_box_selection();
                            }
                            this.reload_label_images(&jid2, cx);
                        }
                        if on_job {
                            this.label.review_error = Some(e);
                        }
                    }
                }
            },
        );
    }

    pub(super) fn on_label_image_removed(
        &mut self,
        job_id: &str,
        image_id: &str,
        next: Option<String>,
        on_job: bool,
    ) {
        if let Some(list) = self.label.images.get_mut(job_id).and_then(|l| l.ready_mut()) {
            list.retain(|i| i.id != image_id);
        }
        if self.label.editor.is_for(job_id, image_id) {
            self.label.editor.reset();
        }
        if on_job {
            if self.label.selected_image.as_deref() == Some(image_id) {
                self.label.selected_image = next;
                self.clear_box_selection();
            } else if self.label.selected_box.as_ref().is_some_and(|s| s.image_id == image_id) {
                self.clear_box_selection();
            }
            self.reconcile_selected_label_image(job_id);
        }
    }

    /// Removes an image from the labeling job (two-click confirmed).
    pub fn delete_label_image(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        if self.label.mutating {
            return;
        }
        self.label.confirm_delete_image = None;
        let (mseq, next) = (self.begin_label_mutation(), self.next_image_after(job_id, image_id));
        let ((jid, iid), (jid2, iid2)) =
            ((job_id.to_string(), image_id.to_string()), (job_id.to_string(), image_id.to_string()));
        cx.notify();
        self.fetch_label(
            cx,
            move |api| api.delete_label_image(&jid, &iid),
            move |this, r, cx| {
                this.end_label_mutation(mseq);
                let on_job = route_label(&this.route) == Some(jid2.as_str());
                match r {
                    Ok(()) => {
                        this.on_label_image_removed(&jid2, &iid2, next, on_job);
                        this.refresh_label_jobs(cx);
                        this.toast(Tone::Neutral, "Removed image from job", None, cx);
                    }
                    Err(e) if on_job => this.label.review_error = Some(e),
                    Err(_) => {}
                }
            },
        );
    }

    /// Selects or toggles box `index` on `image_id` bound to its current box-array revision.
    pub fn toggle_label_box(&mut self, image_id: String, index: usize, revision: String) {
        let already = self
            .label
            .selected_box
            .as_ref()
            .is_some_and(|s| s.image_id == image_id && s.index == index && s.revision == revision);
        self.label.selected_box = (!already).then_some(SelectedBox { image_id, index, revision });
    }

    /// Starts an agent labeling run on `job_id` for `scope`.
    pub fn start_label_run(&mut self, job_id: &str, scope: LabelScope, cx: &mut Context<Self>) {
        if self.label.starting {
            return;
        }
        let Some(agent_id) = self.label.agent_id else {
            self.label.start_error = Some(ApiError::new("not_supported", "Pick an installed agent first."));
            return cx.notify();
        };
        let agent = self.label.agents.ready().and_then(|l| l.iter().find(|a| a.id == agent_id)).cloned();
        let (model, fast_ok) = agent.as_ref().map_or((None, false), |a| {
            if self.label.model_idx == 0 {
                (a.default_model.clone(), a.fast)
            } else {
                a.models.get(self.label.model_idx - 1).map_or((None, false), |m| (Some(m.id.clone()), m.fast))
            }
        });
        let req = StartLabeling {
            agent: agent_id,
            model,
            effort: Some(self.label.effort),
            fast: self.label.fast && fast_ok,
            scope,
            image_ids: None,
            note: String::new(),
            batch: None,
            parallel: None,
        };
        self.label.starting = true;
        self.label.starting_seq += 1;
        self.label.start_error = None;
        let (sseq, seen_job_seq, jid, jid2) =
            (self.label.starting_seq, self.job_event_seq(job_id), job_id.to_string(), job_id.to_string());
        cx.notify();
        self.fetch_label(
            cx,
            move |api| api.start_labeling(&jid, &req),
            move |this, r, cx| {
                if this.label.starting_seq == sseq {
                    this.label.starting = false;
                }
                match r {
                    Ok(job) => {
                        let (name, active) = (job.name.clone(), job.status.is_active());
                        this.upsert_label_job_if_fresh(job, seen_job_seq);
                        this.reload_label_images(&jid2, cx);
                        let (tone, msg) = if active {
                            (Tone::Accent, format!("Started labeling {name}"))
                        } else {
                            (Tone::Success, format!("Labeled {name}"))
                        };
                        this.toast(tone, msg, None, cx);
                    }
                    Err(e) if route_label(&this.route) == Some(jid2.as_str()) => {
                        this.label.start_error = Some(e)
                    }
                    Err(_) => {}
                }
            },
        );
    }

    /// Stops an active agent labeling run on `job_id`.
    pub fn stop_label_run(&mut self, job_id: &str, cx: &mut Context<Self>) {
        if !self.label.busy.insert(job_id.to_string()) {
            return;
        }
        let (seen_job_seq, jid, jid2) = (self.job_event_seq(job_id), job_id.to_string(), job_id.to_string());
        cx.notify();
        self.fetch_label(
            cx,
            move |api| api.stop_labeling(&jid),
            move |this, r, cx| {
                this.label.busy.remove(&jid2);
                match r {
                    Ok(job) => {
                        this.upsert_label_job_if_fresh(job, seen_job_seq);
                        this.toast(Tone::Neutral, "Stopping labeling run", None, cx);
                    }
                    Err(e) if e.code == "label_job_not_active" => this.refresh_label_jobs(cx),
                    Err(e) => this.toast(Tone::Danger, "Couldn't stop labeling", Some(e.message.into()), cx),
                }
            },
        );
    }

    pub(super) fn drop_label_job_cache(&mut self, job_id: &str) {
        self.label.jobs_seq += 1;
        if let Some(list) = self.label.jobs.ready_mut() {
            list.retain(|j| j.id != job_id);
        }
        self.label.images.remove(job_id);
        self.label.logs.remove(job_id);
    }

    /// Deletes a labeling job (two-click confirmed).
    pub fn delete_label_job(&mut self, job_id: &str, cx: &mut Context<Self>) {
        if !self.label.busy.insert(job_id.to_string()) {
            return;
        }
        self.label.confirm_delete_job = None;
        let (name, jid, jid2) = (self.label_job_name(job_id), job_id.to_string(), job_id.to_string());
        cx.notify();
        self.fetch_label(
            cx,
            move |api| api.delete_label_job(&jid),
            move |this, r, cx| {
                this.label.busy.remove(&jid2);
                match r {
                    Ok(()) => {
                        this.label.removed.insert(jid2.clone());
                        this.drop_label_job_cache(&jid2);
                        if matches!(&this.route, Route::LabelJob(open) if open == &jid2) {
                            this.route_pending = Some(Route::LabelJobs);
                        }
                        this.toast(Tone::Info, format!("Deleted {name}"), None, cx);
                    }
                    Err(e) => this.toast(
                        Tone::Danger,
                        format!("Couldn't delete {name}"),
                        Some(e.message.into()),
                        cx,
                    ),
                }
            },
        );
    }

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
            (*submitting, *error) = (false, Some(err));
        } else {
            self.toast(Tone::Danger, err.message, err.hint.map(Into::into), cx);
        }
    }

    /// Opens the inline New labeling job form.
    pub fn open_new_label_job(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.label_on() {
            return;
        }
        let return_focus = self.capture_label_return_focus(&["label-new", "label-empty-new"], window, cx);
        self.label.form_seq += 1;
        let name = cx.new(|cx| TextInput::new("e.g. street-scenes", cx));
        window.focus(&name.read(cx).focus_handle(cx));
        self.label.new_job = Some(NewLabelJobForm {
            seq: self.label.form_seq,
            name,
            classes: cx.new(|cx| TextInput::new("car, person, bicycle", cx)),
            path: cx.new(|cx| TextInput::new("Optional folder path on the server", cx)),
            instructions: cx.new(|cx| {
                TextInput::new("Optional instructions for the agent (what to include or skip)", cx)
            }),
            return_focus,
            submitting: false,
            touched: false,
            error: None,
        });
        cx.notify();
    }

    /// Closes the New labeling job form and restores focus.
    pub fn close_new_label_job(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let ret = self.label.new_job.take().and_then(|f| f.return_focus);
        self.restore_label_focus(ret, "label-new", window, cx);
        cx.notify();
    }

    /// Closes the Add folder form and restores focus.
    pub fn close_add_label_folder(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let ret = self.label.add_folder.take().and_then(|f| f.return_focus);
        self.restore_label_focus(ret, "label-add-folder", window, cx);
        cx.notify();
    }

    /// Closes the Export dataset form and restores focus.
    pub fn close_export_label_dataset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let ret = self.label.export_ds.take().and_then(|f| f.return_focus);
        self.restore_label_focus(ret, "label-export-open", window, cx);
        cx.notify();
    }

    /// Opens the native folder picker for the New labeling job form.
    pub fn browse_new_label_folder(&mut self, cx: &mut Context<Self>) {
        if let Some((path, seq)) = self.label.new_job.as_ref().map(|f| (f.path.clone(), f.seq)) {
            self.browse_label_folder(path, seq, true, cx);
        }
    }

    /// Validates and submits the New labeling job form.
    pub fn submit_new_label_job(&mut self, cx: &mut Context<Self>) {
        let Some(form) = self.label.new_job.as_mut().filter(|f| !f.submitting) else { return };
        form.touched = true;
        let (name, classes_raw, path_raw, instructions) = (
            form.name.read(cx).text().trim().to_string(),
            form.classes.read(cx).text().to_string(),
            form.path.read(cx).text().trim().to_string(),
            form.instructions.read(cx).text().trim().to_string(),
        );
        let classes = match validate_new_job(&name, &classes_raw, &instructions) {
            Ok(c) => c,
            Err(msg) => {
                form.error = Some(ApiError::new("invalid_body", msg));
                return cx.notify();
            }
        };
        (form.submitting, form.error) = (true, None);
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
                        this.upsert_label_job(job, false);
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

    /// Opens the inline Add folder form for `job_id`.
    pub fn open_add_label_folder(&mut self, job_id: &str, window: &mut Window, cx: &mut Context<Self>) {
        let return_focus =
            self.capture_label_return_focus(&["label-add-folder", "label-imgs-empty-add"], window, cx);
        self.label.export_ds = None;
        self.label.form_seq += 1;
        let path = cx.new(|cx| TextInput::new("Folder or image path on the server", cx));
        window.focus(&path.read(cx).focus_handle(cx));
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

    /// Opens the native folder picker for the Add folder form.
    pub fn browse_add_label_folder(&mut self, cx: &mut Context<Self>) {
        if let Some((path, seq)) = self.label.add_folder.as_ref().map(|f| (f.path.clone(), f.seq)) {
            self.browse_label_folder(path, seq, false, cx);
        }
    }

    /// Submits the Add folder form.
    pub fn submit_add_label_folder(&mut self, cx: &mut Context<Self>) {
        let Some(form) = self.label.add_folder.as_mut().filter(|f| !f.submitting) else { return };
        let path = form.path.read(cx).text().trim().to_string();
        if path.is_empty() {
            form.error = Some(ApiError::new("invalid_body", "Enter a folder path."));
            return cx.notify();
        }
        (form.submitting, form.error) = (true, None);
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

    /// Opens the inline Export dataset form for `job`.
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
        window.focus(&name.read(cx).focus_handle(cx));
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

    /// Validates and submits the Export dataset form.
    pub fn submit_export_label_dataset(&mut self, cx: &mut Context<Self>) {
        let Some(form) = self.label.export_ds.as_mut().filter(|f| !f.submitting) else { return };
        let job_id = form.job.clone();
        if self.label.editor.is_dirty() && self.label.editor.job_id.as_deref() == Some(job_id.as_str()) {
            form.error = Some(ApiError::new(
                "unsaved_edits",
                "Save or discard your unsaved box edits before creating a dataset.",
            ));
            return cx.notify();
        }
        let name = form.name.read(cx).text().trim().to_string();
        if name.is_empty() {
            form.error = Some(ApiError::new("invalid_body", "Enter a dataset name."));
            return cx.notify();
        }
        (form.submitting, form.error) = (true, None);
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
                        upsert_by_id(list, ds, |d| d.id.as_str(), false);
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
            (self.label.editor.hover_handle, self.label.editor.hover_move) = (None, false);
            cx.notify();
        } else if self.label.editor.tool == EditTool::Draw {
            self.label.editor.tool = EditTool::Select;
            (self.label.editor.hover_handle, self.label.editor.hover_move) = (None, false);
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
