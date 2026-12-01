//! Loading and caching for Agent Labeling: jobs, agents, paginated images, logs, and decoded pixels.

use std::sync::Arc;

use folo_ui::{Context, RenderImage};

use super::state::{LabelImageFilter, LabelState, PendingImageEvent};
use crate::api::*;
use crate::app::{FoloApp, Route};
use crate::store::{ImgKey, ImgKind, ImgSlot, Load};

/// The job id of a labeling route, if the route is a job detail page.
pub fn route_label(route: &Route) -> Option<&str> {
    match route {
        Route::LabelJob(id) => Some(id),
        _ => None,
    }
}

pub(super) fn cap_log_lines(lines: &mut Vec<LogLine>) {
    if lines.len() > 500 {
        let drop_n = lines.len() - 500;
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

fn label_img_key(job_id: &str, image_id: &str, kind: ImgKind) -> ImgKey {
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
        let (seq, seen_seqs) = (self.label.jobs_seq, self.label.job_event_seq.clone());
        self.fetch_label(
            cx,
            |api| api.label_jobs(),
            move |this, r, _| {
                if this.label.jobs_seq != seq {
                    return;
                }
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
                        this.label.jobs = Load::Ready(list);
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
        if !self.label_on() {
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
                                    upsert_by_id(&mut imgs, im, |x| x.id.as_str(), false);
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
                                    let n_cls = this.label_job_by_id(&key).map_or(0, |j| j.classes.len());
                                    this.label.editor.sync_image(&key, im, n_cls, this.label.mutating);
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
        let thumb = (kind == ImgKind::Thumb).then_some(256);
        let (jid, iid) = (job_id.to_string(), image_id.to_string());
        self.load_cached_image(key, move |api| api.label_image(&jid, &iid, thumb), cx);
        None
    }

    /// Whether a labeling image failed to decode or fetch.
    pub fn label_image_failed(&self, job_id: &str, image_id: &str, kind: ImgKind) -> bool {
        self.store.images_px.failed(&label_img_key(job_id, image_id, kind))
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
        self.label.events.take_if(|(id, _)| Some(id.as_str()) != open_job.as_deref());
        if open_job.is_none() {
            self.label.sub_for = None;
        }
        self.label.confirm_delete_job = None;
        self.label.confirm_delete_image = None;
        self.label.review_error = None;
        self.label.start_error = None;
        self.label.selected_image = None;
        self.label.pending_advance = None;
        self.clear_box_selection();
        self.label.zoom = 1.0;
        self.label.pan = (0., 0.);
        self.label.editor.reset();
        self.label.scope = LabelScope::Unlabeled;
        if !matches!(&self.route, Route::LabelJobs) {
            self.label.new_job = None;
        }
        self.label.add_folder.take_if(|f| open_job.as_deref() != Some(f.job.as_str()));
        self.label.export_ds.take_if(|f| open_job.as_deref() != Some(f.job.as_str()));
        match &self.route {
            Route::LabelJobs => self.label.list_stale = true,
            Route::LabelJob(id) => {
                let jid = id.clone();
                self.label.img_filter = LabelImageFilter::All;
                self.label.class_filter = None;
                self.reconcile_selected_label_image(&jid);
            }
            _ => {}
        }
    }

    fn upsert_label_job_inner(&mut self, job: LabelJob, from_event: bool) {
        if self.label.removed.contains(&job.id) {
            return;
        }
        if from_event {
            *self.label.job_event_seq.entry(job.id.clone()).or_insert(0) += 1;
        }
        if let Some(list) = self.label.jobs.ready_mut() {
            if !from_event {
                self.label.jobs_seq += 1;
            }
            upsert_by_id(list, job, |j| j.id.as_str(), true);
        }
    }

    pub(super) fn upsert_label_job(&mut self, job: LabelJob) {
        self.upsert_label_job_inner(job, false);
    }

    pub(super) fn upsert_label_job_from_event(&mut self, job: LabelJob) {
        self.upsert_label_job_inner(job, true);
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

    /// Syncs the active editor with a fresh server `LabelImage` and clears stale `selected_box`.
    pub(super) fn invalidate_stale_box_selection(&mut self, job_id: &str, image: &LabelImage) {
        if route_label(&self.route) != Some(job_id) {
            return;
        }
        if self.label.editor.is_for(job_id, &image.id) {
            let n_cls = self.label_job_by_id(job_id).map_or(0, |j| j.classes.len());
            self.label.editor.sync_image(job_id, image, n_cls, self.label.mutating);
        }
        if self.label.selected_box.as_ref().is_some_and(|s| s.image_id == image.id) {
            self.validate_selected_box(job_id, Some(image));
        }
    }

    /// Upserts an image snapshot into `self.label.images[job_id]`.
    pub(super) fn upsert_label_image(&mut self, job_id: &str, image: LabelImage) {
        if let Some(list) = self.label.images.get_mut(job_id).and_then(|l| l.ready_mut()) {
            upsert_by_id(list, image, |i| i.id.as_str(), false);
        }
    }
}
