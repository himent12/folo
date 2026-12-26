//! Loading, pixel caching, live SSE event streaming, and route reset for Agent Labeling.

use std::sync::Arc;
use std::sync::mpsc::TryRecvError;

use folo_ui::{Context, RenderImage};

use super::{LabelImageFilter, LabelState, PendingImageEvent};
use crate::api::*;
use crate::app::{FoloApp, Route};
use crate::store::{ImgKey, ImgKind, ImgSlot, Load};
use crate::ui::Tone;

/// The job id of a labeling route, if the route is a job detail page.
pub fn route_label(route: &Route) -> Option<&str> {
    match route {
        Route::LabelJob(id) => Some(id),
        _ => None,
    }
}

fn cap_log_lines(lines: &mut Vec<LogLine>) {
    if let Some(drop_n) = lines.len().checked_sub(500).filter(|&n| n > 0) {
        lines.drain(..drop_n);
    }
}

/// Merges `buffered` live SSE log lines onto `snapshot` without duplicating tail lines.
pub(crate) fn merge_log_lines(snapshot: &mut Vec<LogLine>, buffered: Vec<LogLine>) {
    if buffered.is_empty() {
        return;
    }
    let eq = |a: &LogLine, b: &LogLine| a.t == b.t && a.level == b.level && a.message == b.message;
    let tail = &snapshot[snapshot.len().saturating_sub(buffered.len().saturating_add(64))..];
    if buffered.len() <= tail.len()
        && tail.windows(buffered.len()).any(|w| w.iter().zip(&buffered).all(|(a, b)| eq(a, b)))
    {
        return;
    }
    let overlap = (1..=snapshot.len().min(buffered.len()))
        .rev()
        .find(|&k| snapshot[snapshot.len() - k..].iter().zip(&buffered[..k]).all(|(a, b)| eq(a, b)))
        .unwrap_or(0);
    snapshot.extend(buffered.into_iter().skip(overlap));
}

pub(crate) fn label_img_key(job_id: &str, image_id: &str, kind: ImgKind) -> ImgKey {
    ImgKey { dataset: format!("label:{job_id}"), image: image_id.to_string(), kind }
}

pub(super) fn upsert_by_id<T>(list: &mut Vec<T>, item: T, id: impl Fn(&T) -> &str, front: bool) {
    match list.iter_mut().find(|x| id(x) == id(&item)) {
        Some(slot) => *slot = item,
        None if front => list.insert(0, item),
        None => list.push(item),
    }
}

impl FoloApp {
    pub(super) fn fetch_label<T: Send + 'static>(
        &mut self,
        cx: &mut Context<Self>,
        req: impl FnOnce(&dyn Backend) -> ApiResult<T> + Send + 'static,
        done: impl FnOnce(&mut Self, ApiResult<T>, &mut Context<Self>) + 'static,
    ) {
        let epoch = self.label.epoch;
        self.fetch(cx, req, move |this, r, cx| {
            if this.label.epoch == epoch {
                done(this, r, cx);
            }
        });
    }

    /// Whether the connected server advertises `agent_labeling`.
    pub fn label_on(&self) -> bool {
        self.store.features.iter().any(|f| f == FEATURE_AGENT_LABELING)
    }

    /// True once `/api/system` has answered without `agent_labeling`.
    pub fn label_unsupported(&self) -> bool {
        self.store.system.ready().is_some() && !self.label_on()
    }

    /// Surfacing `/api/system` failure while waiting to discover `agent_labeling`.
    pub fn label_blocked_error(&self) -> Option<&ApiError> {
        (!self.label_on() && !self.label_unsupported()).then(|| self.store.system.error()).flatten()
    }

    /// Look up a labeling job by id from the loaded list.
    pub fn label_job_by_id(&self, id: &str) -> Option<&LabelJob> {
        self.label.jobs.ready()?.iter().find(|j| j.id == id)
    }

    /// Display name of a labeling job (for breadcrumbs and confirmations).
    pub fn label_job_name(&self, id: &str) -> String {
        self.label_job_by_id(id).map_or_else(|| id.to_string(), |j| j.name.clone())
    }

    /// Loads the labeling jobs list and available coding agents once each.
    pub fn ensure_label_jobs(&mut self, cx: &mut Context<Self>) {
        if !self.label_on() {
            return;
        }
        if self.label.jobs.needs_fetch() {
            self.label.jobs = Load::Loading;
            self.refresh_label_jobs(cx);
        }
        if self.label.agents.needs_fetch() {
            self.label.agents = Load::Loading;
            self.fetch_label(
                cx,
                |api| api.label_agents(),
                |this, r, _| {
                    if let Ok(agents) = &r {
                        this.sync_default_label_agent(agents);
                    }
                    this.label.agents = r.into();
                },
            );
        }
    }

    /// Picks the first available agent if none is selected yet (or the selected one is unavailable).
    pub(crate) fn sync_default_label_agent(&mut self, agents: &[LabelAgent]) {
        let valid = self.label.agent_id.is_some_and(|id| agents.iter().any(|a| a.id == id && a.available));
        if !valid && let Some(first) = agents.iter().find(|a| a.available).or_else(|| agents.first()) {
            self.label.agent_id = Some(first.id);
            self.label.model_idx = 0;
            self.label.effort = first.default_effort;
            self.label.fast = false;
        }
    }

    /// Reloads the labeling jobs list in place without dropping newer SSE updates.
    pub fn refresh_label_jobs(&mut self, cx: &mut Context<Self>) {
        if !self.label_on() {
            return;
        }
        self.label.jobs_seq += 1;
        self.label.jobs_refreshing = Some(self.label.jobs_seq);
        let (seq, seen_seqs) = (self.label.jobs_seq, self.label.job_event_seq.clone());
        self.fetch_label(
            cx,
            |api| api.label_jobs(),
            move |this, r, _| {
                // Edits invalidate an old result without starting a replacement request.
                // Only the latest in-flight request owns the refresh indicator.
                if this.label.jobs_refreshing == Some(seq) {
                    this.label.jobs_refreshing = None;
                }
                if this.label.jobs_seq != seq {
                    return;
                }
                this.label.jobs_refresh_failed = r.is_err();
                match r {
                    Ok(mut list) => {
                        list.retain(|j| !this.label.removed.contains(&j.id));
                        if let Some(prev) = this.label.jobs.ready() {
                            for job in &mut list {
                                let before = seen_seqs.get(&job.id).copied().unwrap_or(0);
                                if this.job_event_seq(&job.id) > before
                                    && let Some(newer) = prev.iter().find(|p| p.id == job.id)
                                {
                                    *job = newer.clone();
                                }
                            }
                        }
                        if let Some(id) = route_label(&this.route)
                            && let Some(next) = list.iter().find(|j| j.id == id)
                        {
                            this.prepare_label_class_update(next);
                        }
                        this.label.jobs = Load::Ready(list);
                        this.reconcile_label_class_filter();
                    }
                    Err(e) if this.label.jobs.ready().is_none() => this.label.jobs = Load::Failed(e),
                    Err(_) => {}
                }
            },
        );
    }

    /// Loads a job's images, logs, and agents.
    pub fn ensure_label_job(&mut self, id: &str, cx: &mut Context<Self>) {
        self.ensure_label_jobs(cx);
        if !self.label_on() {
            return;
        }
        if self.label.images.get(id).is_none_or(|l| l.needs_fetch()) {
            self.label.images.insert(id.to_string(), Load::Loading);
            self.reload_label_images(id, cx);
        }
        if self.label.logs.get(id).is_none_or(|l| l.needs_fetch()) {
            self.label.logs.insert(id.to_string(), Load::Loading);
            self.reload_label_logs(id, cx);
        }
    }

    /// Reloads a job's log history in place, replaying any live log lines received while in flight.
    pub fn reload_label_logs(&mut self, id: &str, cx: &mut Context<Self>) {
        if !self.label_on() || self.label.removed.contains(id) {
            return;
        }
        self.label.logs_seq += 1;
        let (seq, jid, key) = (self.label.logs_seq, id.to_string(), id.to_string());
        self.label.logs_reqs.insert(key.clone(), seq);
        self.label.pending_log_events.insert(key.clone(), Vec::new());
        self.fetch_label(
            cx,
            move |api| api.label_logs(&jid),
            move |this, r, _| {
                if this.label.logs_reqs.get(&key) != Some(&seq) {
                    return;
                }
                this.label.logs_reqs.remove(&key);
                let buffered = this.label.pending_log_events.remove(&key).unwrap_or_default();
                if this.label.removed.contains(&key) {
                    return;
                }
                match r {
                    Ok(mut res) => {
                        merge_log_lines(&mut res.lines, buffered);
                        cap_log_lines(&mut res.lines);
                        this.label.logs.insert(key, Load::Ready(res.lines));
                    }
                    Err(e) if this.label.logs.get(&key).is_none_or(|l| l.ready().is_none()) => {
                        this.label.logs.insert(key, Load::Failed(e));
                    }
                    Err(_) => {}
                }
            },
        );
    }

    /// Loads every image of a labeling job (paging in chunks of 1,000, replaying live SSE events).
    pub fn reload_label_images(&mut self, id: &str, cx: &mut Context<Self>) {
        if !self.label_on() {
            return;
        }
        self.label.images_seq += 1;
        let (seq, jid, key) = (self.label.images_seq, id.to_string(), id.to_string());
        self.label.images_reqs.insert(key.clone(), seq);
        self.label.pending_image_events.insert(key.clone(), Vec::new());
        self.fetch_label(
            cx,
            move |api| {
                for attempt in 0..2 {
                    let (mut all, mut offset, mut expected_total, mut pages, mut shifted) =
                        (Vec::new(), 0u32, None, 0u32, false);
                    loop {
                        let page = api.label_images(&jid, offset, 1000)?;
                        pages += 1;
                        if expected_total.is_some_and(|prev| prev != page.total) && attempt == 0 {
                            shifted = true;
                            break;
                        }
                        expected_total.get_or_insert(page.total);
                        let n = page.images.len();
                        all.extend(page.images);
                        offset = offset.saturating_add(n as u32);
                        if n == 0 || (all.len() as u64) >= page.total || offset >= 10_000 {
                            break;
                        }
                    }
                    if !shifted {
                        return Ok((all, pages));
                    }
                }
                Ok((Vec::new(), 0))
            },
            move |this, r, cx| {
                if this.label.images_reqs.get(&key) != Some(&seq) {
                    return;
                }
                this.label.images_reqs.remove(&key);
                let buffered = this.label.pending_image_events.remove(&key).unwrap_or_default();
                let saw_removed = buffered.iter().any(|e| matches!(e, PendingImageEvent::Removed(_)));
                match r {
                    Ok((mut imgs, pages)) => {
                        for ev in buffered {
                            match ev {
                                PendingImageEvent::Updated(im) => {
                                    upsert_by_id(&mut imgs, im, |x| x.id.as_str(), false)
                                }
                                PendingImageEvent::Removed(rid) => imgs.retain(|x| x.id != rid),
                            }
                        }
                        let on_this_job = route_label(&this.route) == Some(key.as_str());
                        if on_this_job {
                            if let Some(active_id) = this.label.editor.image_id.clone()
                                && this.label.editor.job_id.as_deref() == Some(key.as_str())
                            {
                                if let Some(im) = imgs.iter().find(|im| im.id == active_id) {
                                    this.sync_editor_for_image(&key, im);
                                } else {
                                    this.label.editor.reset();
                                }
                            }
                            let sel_img = this
                                .label
                                .selected_box
                                .as_ref()
                                .and_then(|sel| imgs.iter().find(|im| im.id == sel.image_id));
                            this.validate_selected_box(&key, sel_img);
                        }
                        this.label.images.insert(key.clone(), Load::Ready(imgs));
                        if on_this_job {
                            this.reconcile_selected_label_image(&key);
                        }
                        if pages > 1 && saw_removed {
                            this.reload_label_images(&key, cx);
                        }
                    }
                    Err(e) if this.label.images.get(&key).is_none_or(|l| l.ready().is_none()) => {
                        this.label.images.insert(key, Load::Failed(e));
                    }
                    Err(_) => {}
                }
            },
        );
    }

    /// Retries a failed job images fetch.
    pub fn retry_label_job(&mut self, id: &str, cx: &mut Context<Self>) {
        self.label.images.remove(id);
        self.label.logs.remove(id);
        self.ensure_label_job(id, cx);
        self.refresh_label_jobs(cx);
        cx.notify();
    }

    /// Retries a failed activity log fetch without reloading images or clearing editor state.
    pub fn retry_label_logs(&mut self, id: &str, cx: &mut Context<Self>) {
        if !self.label_on()
            || self.label.removed.contains(id)
            || route_label(&self.route) != Some(id)
            || !self.label.logs.get(id).is_some_and(|l| l.error().is_some())
        {
            return;
        }
        self.label.logs.insert(id.to_string(), Load::Loading);
        self.reload_label_logs(id, cx);
        cx.notify();
    }

    /// Fetches and caches a labeling image's decoded pixels using `store.images_px`.
    pub fn label_image_px(
        &mut self,
        job_id: &str,
        image_id: &str,
        kind: ImgKind,
        cx: &mut Context<Self>,
    ) -> Option<Arc<RenderImage>> {
        let key = label_img_key(job_id, image_id, kind);
        match self.store.images_px.get(&key) {
            Some(ImgSlot::Ready(img)) => return Some(img.clone()),
            Some(_) => {
                self.store.image_queue.touch(&key);
                return None;
            }
            None => {}
        }
        if self.hold_loading || !self.store.images_px.begin(&key) {
            return None;
        }
        let (thumb, jid, iid) =
            ((kind == ImgKind::Thumb).then_some(256), job_id.to_string(), image_id.to_string());
        self.load_cached_image(key, move |api| api.label_image(&jid, &iid, thumb), cx);
        None
    }

    /// Whether a labeling image failed to decode or fetch.
    pub fn label_image_failed(&self, job_id: &str, image_id: &str, kind: ImgKind) -> bool {
        self.store.images_px.failed(&label_img_key(job_id, image_id, kind))
    }

    /// The editor can show either the full image or its decoded preview.
    pub(crate) fn label_pixels_ready(&self, job_id: &str, image_id: &str) -> bool {
        [ImgKind::Full, ImgKind::Thumb].into_iter().any(|kind| {
            matches!(
                self.store.images_px.get(&label_img_key(job_id, image_id, kind)),
                Some(ImgSlot::Ready(_))
            )
        })
    }

    /// Reset exhausted retries for this frame without replacing the editor or its draft.
    pub(crate) fn retry_label_pixels(&mut self, job_id: &str, image_id: &str, cx: &mut Context<Self>) {
        if !self.label.editor.is_for(job_id, image_id)
            || self.label.selected_image.as_deref() != Some(image_id)
        {
            return;
        }
        for kind in [ImgKind::Full, ImgKind::Thumb] {
            self.store.images_px.retry(&label_img_key(job_id, image_id, kind));
        }
        cx.notify();
    }

    /// Clears all labeling state (advancing `epoch` so in-flight callbacks cannot write stale state).
    pub fn clear_label(&mut self) {
        let s = &self.label;
        self.label = LabelState {
            epoch: s.epoch + 1,
            jobs_seq: s.jobs_seq,
            form_seq: s.form_seq,
            images_seq: s.images_seq,
            logs_seq: s.logs_seq,
            mutating_seq: s.mutating_seq,
            starting_seq: s.starting_seq,
            ..LabelState::default()
        };
    }

    /// Resets transient per-job UI state when navigating between routes.
    pub fn after_label_navigate(&mut self) {
        let open_job = route_label(&self.route).map(str::to_string);
        self.clear_box_selection();
        let l = &mut self.label;
        l.events.take_if(|(id, _)| Some(id.as_str()) != open_job.as_deref());
        if open_job.is_none() {
            l.sub_for = None;
        }
        (l.confirm_delete_job, l.confirm_delete_image, l.review_error, l.start_error) =
            (None, None, None, None);
        (l.selected_image, l.pending_advance, l.zoom, l.pan, l.scope) =
            (None, None, 1.0, (0., 0.), LabelScope::Unlabeled);
        l.editor.reset();
        l.focus_edit_after_save = false;
        l.new_job.take_if(|f| match &f.editing {
            None => !matches!(self.route, Route::LabelJobs),
            Some(job) => open_job.as_deref() != Some(&job.id),
        });
        l.add_folder.take_if(|f| open_job.as_deref() != Some(f.job.as_str()));
        l.export_ds.take_if(|f| open_job.as_deref() != Some(f.job.as_str()));
        match &self.route {
            Route::LabelJobs => l.list_stale = true,
            Route::LabelJob(id) => {
                let jid = id.clone();
                (l.img_filter, l.class_filter) = (LabelImageFilter::All, None);
                self.reconcile_selected_label_image(&jid);
            }
            _ => {}
        }
    }

    pub(super) fn upsert_label_job(&mut self, job: LabelJob, from_event: bool) {
        if self.label.removed.contains(&job.id) {
            return;
        }
        if from_event {
            *self.label.job_event_seq.entry(job.id.clone()).or_insert(0) += 1;
        }
        self.prepare_label_class_update(&job);
        if let Some(list) = self.label.jobs.ready_mut() {
            if !from_event {
                self.label.jobs_seq += 1;
            }
            upsert_by_id(list, job, |j| j.id.as_str(), true);
            self.reconcile_label_class_filter();
        }
    }

    // A clean image can still have undo or redo snapshots with class indices that
    // no longer exist or have a new meaning. Appends preserve all previous indices.
    fn prepare_label_class_update(&mut self, next: &LabelJob) {
        if self.label.editor.job_id.as_ref() != Some(&next.id)
            || self.label_job_by_id(&next.id).is_none_or(|old| next.classes.starts_with(&old.classes))
        {
            return;
        }
        let editor = &mut self.label.editor;
        editor.clear_drag();
        editor.undo.clear();
        editor.redo.clear();
        editor.draw_class = editor.clamped_draw_class(next.classes.len());
        if editor.is_dirty() {
            editor.changed_elsewhere = true;
            self.label.review_error = Some(ApiError::new(
                "label_classes_changed",
                "Classes changed on the server. Check the class of each box before saving.",
            ));
        }
    }

    // Both a local save and a remote update can remove a class on an empty job.
    fn reconcile_label_class_filter(&mut self) {
        let Some(class) = self.label.class_filter else { return };
        let Some(id) = route_label(&self.route) else { return };
        if self.label_job_by_id(id).is_some_and(|j| class as usize >= j.classes.len()) {
            let id = id.to_string();
            self.label.class_filter = None;
            self.reconcile_selected_label_image(&id);
        }
    }

    fn validate_selected_box(&mut self, job_id: &str, image: Option<&LabelImage>) {
        let Some(sel) = self.label.selected_box.as_ref() else { return };
        let valid = if self.label.editor.is_for(job_id, &sel.image_id) {
            sel.index < self.label.editor.draft.len() && self.label.editor.draft_revision() == sel.revision
        } else {
            image
                .is_some_and(|im| sel.index < im.boxes.len() && label_box_revision(&im.boxes) == sel.revision)
        };
        if !valid {
            self.clear_box_selection();
        }
    }

    fn sync_editor_for_image(&mut self, job_id: &str, image: &LabelImage) {
        let n_cls = self.label_job_by_id(job_id).map_or(0, |j| j.classes.len());
        self.label.editor.sync_image(job_id, image, n_cls, self.label.mutating);
    }

    fn reload_label_job_data(&mut self, id: &str, cx: &mut Context<Self>) {
        self.reload_label_images(id, cx);
        self.reload_label_logs(id, cx);
        self.refresh_label_jobs(cx);
    }

    fn buffer_image_event(&mut self, id: &str, ev: impl FnOnce() -> PendingImageEvent) {
        if self.label.images_reqs.contains_key(id) {
            self.label.pending_image_events.entry(id.to_string()).or_default().push(ev());
        }
    }

    pub(super) fn invalidate_stale_box_selection(&mut self, job_id: &str, image: &LabelImage) {
        if route_label(&self.route) != Some(job_id) {
            return;
        }
        if self.label.editor.is_for(job_id, &image.id) {
            self.sync_editor_for_image(job_id, image);
        }
        if self.selected_box_is(&image.id) {
            self.validate_selected_box(job_id, Some(image));
        }
    }

    pub(super) fn upsert_label_image(&mut self, job_id: &str, image: LabelImage) {
        if let Some(list) = self.label.images.get_mut(job_id).and_then(|l| l.ready_mut()) {
            upsert_by_id(list, image, |i| i.id.as_str(), false);
        }
    }

    /// Called from the app's 100 ms pump: applies live events for the open labeling job, keeps its
    /// SSE stream connected, and polls the jobs list every 5 s while on `Route::LabelJobs`.
    pub fn label_pump(&mut self, tick: u64, cx: &mut Context<Self>) -> bool {
        if !self.label_on() {
            self.label.events = None;
            self.label.sub_for = None;
            return false;
        }
        if matches!(self.route, Route::LabelJobs)
            && tick.is_multiple_of(50)
            && self.label.jobs.ready().is_some()
        {
            self.refresh_label_jobs(cx);
        }
        let open = route_label(&self.route).map(str::to_string);
        self.label.events.take_if(|(id, _)| Some(id.as_str()) != open.as_deref());
        let Some(id) = open else {
            self.label.sub_for = None;
            return false;
        };
        let (mut changed, mut ended, mut reload) = (false, false, false);
        loop {
            let ev = match self.label.events.as_ref().map(|(_, rx)| rx.try_recv()) {
                Some(Ok(ev)) => ev,
                Some(Err(TryRecvError::Empty)) | None => break,
                Some(Err(TryRecvError::Disconnected)) => {
                    ended = true;
                    break;
                }
            };
            changed = true;
            match ev {
                LabelEvent::Job(job) => {
                    if self.label_job_by_id(&job.id).is_some_and(|p| p.status.is_active())
                        && !job.status.is_active()
                        && let Some(run) = &job.run
                    {
                        let notice = match run.outcome {
                            Some(LabelOutcome::Completed) => Some((
                                Tone::Success,
                                format!("{} finished labeling", job.name),
                                Some(format!("{} of {} labeled", run.done, run.total).into()),
                            )),
                            Some(LabelOutcome::Failed) => Some((
                                Tone::Danger,
                                format!("{} stopped on error", job.name),
                                run.error.clone().map(Into::into),
                            )),
                            Some(LabelOutcome::Stopped) => {
                                Some((Tone::Neutral, format!("Stopped {}", job.name), None))
                            }
                            None => None,
                        };
                        if let Some((tone, title, body)) = notice {
                            self.toast(tone, title, body, cx);
                        }
                    }
                    self.upsert_label_job(*job, true);
                }
                LabelEvent::Image(img) => {
                    *self.label.image_event_seq.entry((id.clone(), img.id.clone())).or_insert(0) += 1;
                    self.buffer_image_event(&id, || PendingImageEvent::Updated(img.clone()));
                    self.invalidate_stale_box_selection(&id, &img);
                    self.upsert_label_image(&id, img);
                    self.reconcile_selected_label_image(&id);
                }
                LabelEvent::Removed(r) => {
                    self.buffer_image_event(&id, || PendingImageEvent::Removed(r.id.clone()));
                    self.on_label_image_removed(&id, &r.id, None, true);
                }
                LabelEvent::Reload => reload = true,
                LabelEvent::Log(line) => {
                    if self.label.logs_reqs.contains_key(&id) {
                        self.label.pending_log_events.entry(id.clone()).or_default().push(line.clone());
                    }
                    if let Some(Load::Ready(lines)) = self.label.logs.get_mut(&id) {
                        lines.push(line);
                        cap_log_lines(lines);
                    }
                }
            }
        }
        if ended {
            self.label.events = None;
            self.refresh_label_jobs(cx);
        }
        if reload {
            self.reload_label_job_data(&id, cx);
        }
        let job_exists = !self.label.removed.contains(&id)
            && self.label.jobs.ready().is_none_or(|l| l.iter().any(|j| j.id == id));
        let first = self.label.sub_for.as_deref() != Some(id.as_str());
        if job_exists
            && self.label.events.is_none()
            && self.label.subscribing.is_none()
            && (first || tick.is_multiple_of(20))
        {
            self.subscribe_label(id, cx);
        }
        changed
    }

    fn subscribe_label(&mut self, id: String, cx: &mut Context<Self>) {
        self.label.subscribing = Some(id.clone());
        self.label.sub_for = Some(id.clone());
        let jid = id.clone();
        self.fetch_label(
            cx,
            move |api| api.label_events(&jid),
            move |this, r, cx| {
                this.label.subscribing.take_if(|s| s == &id);
                match r {
                    Ok(sub) if route_label(&this.route) == Some(id.as_str()) => {
                        this.label.events = Some((id.clone(), sub));
                        this.reload_label_job_data(&id, cx);
                    }
                    Err(e) if e.code == "label_job_not_found" || e.status == Some(404) => {
                        this.drop_label_job_cache(&id);
                        if this.label.editor.job_id.as_deref() == Some(id.as_str()) {
                            this.label.editor.reset();
                        }
                        this.refresh_label_jobs(cx);
                    }
                    _ => {}
                }
            },
        );
    }
}
