//! Mutations, inline form controllers, and run actions for Agent Labeling.

use folo_ui::{AppContext, Context, Entity, FocusHandle, Focusable, Window};

use super::editor::{EditTool, PendingImageSwitch};
use super::sync::{route_label, upsert_by_id};
use super::{
    AddFolderForm, ExportDatasetForm, LABEL_VAL_FRACTIONS, LabelJobForm, SelectedBox, filter_label_images,
    validate_new_job,
};
use crate::api::*;
use crate::app::{FoloApp, Route, act};
use crate::input::TextInput;
use crate::ui::Tone;

// The native text field is single-line. Keep the original line breaks on
// the server whenever the displayed instructions have not been edited.
fn inline_instructions(text: &str) -> String {
    text.lines().collect::<Vec<_>>().join(" ")
}

fn job_edits(
    before: &LabelJob,
    current: Option<&LabelJob>,
    name: String,
    classes: Vec<String>,
    instructions: String,
    dirty: bool,
    has_boxes: bool,
) -> Result<UpdateLabelJob, &'static str> {
    let current = current.ok_or("The job is no longer available.")?;
    if current.status.is_active() {
        return Err("Wait for the agent to finish before changing the job.");
    }
    let mut req = UpdateLabelJob {
        name: (name != before.name).then_some(name),
        classes: (classes != before.classes).then_some(classes),
        instructions: (instructions != inline_instructions(&before.instructions)).then_some(instructions),
        expect: None,
    };
    let expect = folo_api::LabelJobExpectation {
        name: req.name.as_ref().map(|_| before.name.clone()),
        classes: req.classes.as_ref().map(|_| before.classes.clone()),
        instructions: req.instructions.as_ref().map(|_| before.instructions.clone()),
    };
    if !expect.matches(&current.name, &current.classes, &current.instructions) {
        return Err("This field changed on the server. Reopen Edit job to see the latest value.");
    }
    req.expect = Some(expect);
    if let Some(next) = &req.classes {
        if dirty {
            return Err("Save or discard your box edits before changing classes.");
        }
        if has_boxes && !folo_api::label_classes_keep_indices(&current.classes, next) {
            return Err("Boxes use class positions. Rename in place or append classes at the end.");
        }
    }
    Ok(req)
}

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
        self.send_label_image_update(job_id, image_id, req, None, None, cx);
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
        let req = UpdateLabelImage {
            boxes: (im.status != LabelImageStatus::Labeled).then(|| im.boxes.clone()),
            reviewed: Some(true),
            expect: Some(label_box_revision(&im.boxes)),
        };
        self.send_label_image_update(job_id, image_id, req, next_after, None, cx);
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

    pub(super) fn selected_box_is(&self, image_id: &str) -> bool {
        self.label.selected_box.as_ref().is_some_and(|s| s.image_id == image_id)
    }

    pub(super) fn send_label_image_update(
        &mut self,
        job_id: &str,
        image_id: &str,
        req: UpdateLabelImage,
        advance_to: Option<String>,
        then_switch: Option<PendingImageSwitch>,
        cx: &mut Context<Self>,
    ) {
        let mseq = self.begin_label_mutation();
        let key = (job_id.to_string(), image_id.to_string());
        let seen_img_seq = self.label.image_event_seq.get(&key).copied().unwrap_or(0);
        self.label.pending_advance = advance_to.as_ref().map(|n| (key.0.clone(), key.1.clone(), n.clone()));
        let (jid, iid) = key.clone();
        cx.notify();
        self.fetch_label(
            cx,
            move |api| api.update_label_image(&jid, &iid, &req),
            move |this, r, cx| {
                this.end_label_mutation(mseq);
                let (jid, iid) = (&key.0, &key.1);
                let on_job = route_label(&this.route) == Some(jid.as_str());
                let still_adv = advance_to.as_ref().is_some_and(|n| {
                    this.label.pending_advance.as_ref() == Some(&(jid.clone(), iid.clone(), n.clone()))
                });
                if still_adv {
                    this.label.pending_advance = None;
                }
                match r {
                    Ok(updated) => {
                        let fresh =
                            this.label.image_event_seq.get(&key).copied().unwrap_or(0) == seen_img_seq;
                        let (new_rev, new_len, saved_boxes) =
                            (label_box_revision(&updated.boxes), updated.boxes.len(), updated.boxes.clone());
                        if fresh {
                            this.upsert_label_image(jid, updated);
                        }
                        this.refresh_label_jobs(cx);
                        if on_job {
                            if this.label.editor.is_for(jid, iid) {
                                this.label.editor.commit_saved(saved_boxes);
                                if !fresh {
                                    let _ = this.ensure_label_editor_synced(jid, iid);
                                }
                            }
                            if fresh
                                && let Some(sel) = this.label.selected_box.as_mut()
                                && sel.image_id == *iid
                            {
                                if sel.index < new_len {
                                    sel.revision = new_rev;
                                } else {
                                    this.label.selected_box = None;
                                }
                            }
                            if let Some(sw) = then_switch {
                                this.execute_pending_label_switch(jid, sw, cx);
                            } else if let Some(next_id) = advance_to
                                && (still_adv || this.label.selected_image.as_deref() == Some(iid.as_str()))
                            {
                                this.select_label_image(next_id, cx);
                            }
                            this.reconcile_selected_label_image(jid);
                        }
                    }
                    Err(e) => {
                        let keep_switch = on_job && this.label.editor.is_dirty_for(jid, iid);
                        if keep_switch && this.label.editor.pending_switch.is_none() {
                            this.label.editor.pending_switch = then_switch;
                        } else if !keep_switch {
                            this.label.editor.pending_switch = None;
                        }
                        if e.code == "label_boxes_changed" {
                            if keep_switch {
                                this.label.editor.changed_elsewhere = true;
                            } else if on_job && this.selected_box_is(iid) {
                                this.clear_box_selection();
                            }
                            this.reload_label_images(jid, cx);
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
            } else if self.selected_box_is(image_id) {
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
        let (jid, iid) = (job_id.to_string(), image_id.to_string());
        let (jid2, iid2) = (jid.clone(), iid.clone());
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
        let same = self
            .label
            .selected_box
            .as_ref()
            .is_some_and(|s| s.image_id == image_id && s.index == index && s.revision == revision);
        self.label.selected_box = (!same).then_some(SelectedBox { image_id, index, revision });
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
        let agent = self.label.agents.ready().and_then(|l| l.iter().find(|a| a.id == agent_id));
        let (model, fast_ok) = agent.map_or((None, false), |a| {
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
        (self.label.starting, self.label.starting_seq, self.label.start_error) =
            (true, self.label.starting_seq + 1, None);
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
                        let (tone, msg) = if job.status.is_active() {
                            (Tone::Accent, format!("Started labeling {}", job.name))
                        } else {
                            (Tone::Success, format!("Labeled {}", job.name))
                        };
                        this.upsert_label_job_if_fresh(job, seen_job_seq);
                        this.reload_label_images(&jid2, cx);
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

    fn run_busy_job_op<T: Send + 'static>(
        &mut self,
        job_id: &str,
        cx: &mut Context<Self>,
        req: impl FnOnce(&dyn Backend, &str) -> ApiResult<T> + Send + 'static,
        done: impl FnOnce(&mut Self, &str, ApiResult<T>, &mut Context<Self>) + 'static,
    ) {
        if !self.label.busy.insert(job_id.to_string()) {
            return;
        }
        let (jid, jid2) = (job_id.to_string(), job_id.to_string());
        cx.notify();
        self.fetch_label(
            cx,
            move |api| req(api, &jid),
            move |this, r, cx| {
                this.label.busy.remove(&jid2);
                done(this, &jid2, r, cx);
            },
        );
    }

    /// Stops an active agent labeling run on `job_id`.
    pub fn stop_label_run(&mut self, job_id: &str, cx: &mut Context<Self>) {
        let seen = self.job_event_seq(job_id);
        self.run_busy_job_op(job_id, cx, Backend::stop_labeling, move |this, _, r, cx| match r {
            Ok(job) => {
                this.upsert_label_job_if_fresh(job, seen);
                this.toast(Tone::Neutral, "Stopping labeling run", None, cx);
            }
            Err(e) if e.code == "label_job_not_active" => this.refresh_label_jobs(cx),
            Err(e) => this.toast(Tone::Danger, "Couldn't stop labeling", Some(e.message.into()), cx),
        });
    }

    pub(super) fn drop_label_job_cache(&mut self, job_id: &str) {
        self.label.jobs_seq += 1;
        if let Some(list) = self.label.jobs.ready_mut() {
            list.retain(|j| j.id != job_id);
        }
        self.label.images.remove(job_id);
        self.label.logs.remove(job_id);
        self.label.logs_reqs.remove(job_id);
        self.label.pending_log_events.remove(job_id);
    }

    /// Deletes a labeling job (two-click confirmed).
    pub fn delete_label_job(&mut self, job_id: &str, cx: &mut Context<Self>) {
        if self.label.busy.contains(job_id) {
            return;
        }
        self.label.confirm_delete_job = None;
        let name = self.label_job_name(job_id);
        self.run_busy_job_op(job_id, cx, Backend::delete_label_job, move |this, jid, r, cx| match r {
            Ok(()) => {
                this.label.removed.insert(jid.to_string());
                this.drop_label_job_cache(jid);
                if route_label(&this.route) == Some(jid) {
                    this.route_pending = Some(Route::LabelJobs);
                }
                this.toast(Tone::Info, format!("Deleted {name}"), None, cx);
            }
            Err(e) => this.toast(Tone::Danger, format!("Couldn't delete {name}"), Some(e.message.into()), cx),
        });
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
        cx.notify();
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

    fn begin_label_form(
        &mut self,
        openers: &[&'static str],
        placeholder: &'static str,
        initial: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> (u64, Entity<TextInput>, Option<FocusHandle>) {
        let ret = self.capture_label_return_focus(openers, window, cx);
        self.label.form_seq += 1;
        let input = cx.new(|cx| {
            let mut i = TextInput::new(placeholder, cx);
            if let Some(text) = initial {
                i.set_text(text, cx);
            }
            i
        });
        window.focus(&input.read(cx).focus_handle(cx));
        (self.label.form_seq, input, ret)
    }

    /// Open job details for an idle job. Keep the original values for a partial PUT.
    pub fn edit_label_job(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) {
        let Some(job) = self.label_job_by_id(id).cloned() else { return };
        if job.status.is_active() || self.label.editor.is_dirty() || self.label.new_job.is_some() {
            return;
        }
        self.label.add_folder = None;
        self.label.export_ds = None;
        self.label.confirm_delete_job = None;
        self.open_job_fields(Some(job), window, cx);
    }

    /// Opens the inline New labeling job form.
    pub fn open_new_label_job(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.label_on() {
            return;
        }
        self.open_job_fields(None, window, cx);
    }

    fn open_job_fields(&mut self, editing: Option<LabelJob>, window: &mut Window, cx: &mut Context<Self>) {
        let (seq, name, return_focus) = self.begin_label_form(
            &["label-new", "label-empty-new", "label-edit"],
            "e.g. street-scenes",
            editing.as_ref().map(|j| j.name.clone()),
            window,
            cx,
        );
        let form = LabelJobForm {
            editing,
            seq,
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
        };
        if let Some(job) = &form.editing {
            form.classes.update(cx, |i, cx| i.set_text(job.classes.join(", "), cx));
            form.instructions.update(cx, |i, cx| i.set_text(inline_instructions(&job.instructions), cx));
        }
        self.label.new_job = Some(form);
        cx.notify();
    }

    /// Closes the job form and restores focus.
    pub fn close_new_label_job(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(f) = self.label.new_job.take() else { return };
        let key = if f.editing.is_some() { "label-edit" } else { "label-new" };
        self.restore_label_focus(f.return_focus, key, window, cx);
    }

    /// Closes the Add folder form and restores focus.
    pub fn close_add_label_folder(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let ret = self.label.add_folder.take().and_then(|f| f.return_focus);
        self.restore_label_focus(ret, "label-add-folder", window, cx);
    }

    /// Closes the Export dataset form and restores focus.
    pub fn close_export_label_dataset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let ret = self.label.export_ds.take().and_then(|f| f.return_focus);
        self.restore_label_focus(ret, "label-export-open", window, cx);
    }

    /// Opens the native folder picker for the New labeling job form.
    pub fn browse_new_label_folder(&mut self, cx: &mut Context<Self>) {
        if let Some((path, seq)) = self.label.new_job.as_ref().map(|f| (f.path.clone(), f.seq)) {
            self.browse_label_folder(path, seq, true, cx);
        }
    }

    /// Counts exclude some image statuses. Any stored box still references a class index.
    pub(crate) fn label_job_has_boxes(&self, id: &str) -> bool {
        self.label_job_by_id(id).is_some_and(|job| job.counts.boxes > 0)
            || self
                .label
                .images
                .get(id)
                .and_then(|load| load.ready())
                .is_some_and(|images| images.iter().any(|image| !image.boxes.is_empty()))
    }

    fn finish_job_edit(&mut self, seq: u64, cx: &mut Context<Self>) {
        if self.label.new_job.take_if(|f| f.seq == seq).is_some() {
            self.label.focus_edit_after_save = true;
            cx.notify();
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
        if let Some(original) = form.editing.clone() {
            let result = job_edits(
                &original,
                self.label_job_by_id(&original.id),
                name,
                classes,
                instructions,
                self.label.editor.is_dirty(),
                self.label_job_has_boxes(&original.id),
            );
            let req = match result {
                Ok(req) => req,
                Err(msg) => {
                    self.fail_label_form(LabelFormKind::NewJob, seq, ApiError::new("invalid_body", msg), cx);
                    return cx.notify();
                }
            };
            if req.name.is_none() && req.classes.is_none() && req.instructions.is_none() {
                self.finish_job_edit(seq, cx);
                return;
            }
            let id = original.id;
            let seen = self.job_event_seq(&id);
            cx.notify();
            self.fetch_label(
                cx,
                move |api| api.update_label_job(&id, &req),
                move |this, r, cx| match r {
                    Ok(job) => {
                        this.finish_job_edit(seq, cx);
                        this.upsert_label_job_if_fresh(job, seen);
                        this.toast(Tone::Accent, "Labeling job updated", None, cx);
                    }
                    Err(e) => {
                        if e.code == "label_job_changed" {
                            this.refresh_label_jobs(cx);
                        }
                        this.fail_label_form(LabelFormKind::NewJob, seq, e, cx);
                    }
                },
            );
            return;
        }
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
        if self.label.new_job.is_some() {
            return;
        }
        self.label.export_ds = None;
        let (seq, path, return_focus) = self.begin_label_form(
            &["label-add-folder", "label-imgs-empty-add"],
            "Folder or image path on the server",
            None,
            window,
            cx,
        );
        self.label.add_folder = Some(AddFolderForm {
            job: job_id.to_string(),
            seq,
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
        if self.label.new_job.is_some() {
            return;
        }
        self.label.add_folder = None;
        let (seq, name, return_focus) =
            self.begin_label_form(&["label-export-open"], "Dataset name", Some(job.name.clone()), window, cx);
        self.label.export_ds = Some(ExportDatasetForm {
            job: job.id.clone(),
            seq,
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
        let (req, jid) = (
            LabelDatasetRequest { name: Some(name), val_fraction, seed: 0, ..Default::default() },
            job_id.clone(),
        );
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
        } else if self.label.confirm_delete_image.take().is_some() {
            self.restore_label_focus(None, "label-rm-img", window, cx);
        } else if self.label.editor.cancel_transform()
            || self.label.editor.cancel_draw()
            || self.label.editor.pending_switch.take().is_some()
            || self.label.selected_box.take().is_some()
            || std::mem::replace(&mut self.label.editor.tool, EditTool::Select) == EditTool::Draw
        {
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
