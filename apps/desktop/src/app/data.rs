//! Backend data loading: background fetch helper, core list/system/run fetches, decoded image
//! queuing, and live run event streams / periodic pump.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

use folo_ui::Context;

use crate::api::*;
use crate::store::*;
use crate::ui::*;

#[cfg(test)]
pub(crate) use super::datasets::{DatasetScrollAnchor, IMAGE_PAGE};
use super::lists::List;
use super::{Cx, FoloApp, Route};

#[derive(Debug, PartialEq, Eq)]
struct StepVisibleSig {
    epoch: u32,
    epochs: u32,
    spe: u64,
    pct: u32,
    sidebar_bar_px: u32,
    sidebar_eta: Option<u64>,
    table_bar_px: u32,
    ahead_eta: Option<String>,
    stop_epoch_done: bool,
}

impl FoloApp {
    /// Runs a backend call on the background executor and applies its result on the main thread.
    pub fn fetch<T: Send + 'static>(
        &mut self,
        cx: &mut Context<Self>,
        call: impl FnOnce(&dyn Backend) -> ApiResult<T> + Send + 'static,
        apply: impl FnOnce(&mut Self, ApiResult<T>, &mut Context<Self>) + 'static,
    ) {
        if self.hold_loading {
            return;
        }
        let (api, generation, reconnects) = (self.store.api.clone(), self.backend_gen, self.reconnects);
        cx.spawn(async move |this, cx| {
            let r = cx.background_executor().spawn(async move { call(&*api) }).await;
            this.update(cx, |this, cx| {
                if this.backend_gen != generation {
                    return;
                }
                let late =
                    this.reconnects != reconnects && matches!(&r, Err(e) if e.code == "server_unreachable");
                apply(this, r, cx);
                this.trace_first_data();
                if late && !this.store.unreachable() {
                    this.clear_unreachable_dialogs();
                    this.forget_unreachable_loads(cx);
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Runs a backend call on the background executor and applies its result on the main thread
    /// only if `epoch(self)` is unchanged when the call returns.
    pub(crate) fn fetch_epoch<T: Send + 'static>(
        &mut self,
        epoch: fn(&Self) -> u64,
        cx: &mut Context<Self>,
        call: impl FnOnce(&dyn Backend) -> ApiResult<T> + Send + 'static,
        apply: impl FnOnce(&mut Self, ApiResult<T>, &mut Context<Self>) + 'static,
    ) {
        let snap = epoch(self);
        self.fetch(cx, call, move |this, r, cx| {
            if epoch(this) == snap {
                apply(this, r, cx);
            }
        });
    }

    /// Transitions `slot(self)` to `Load::Loading` and starts an epoch-guarded fetch if needed.
    pub(crate) fn fetch_slot_epoch<T: Send + 'static>(
        &mut self,
        epoch: fn(&Self) -> u64,
        slot: fn(&mut Self) -> &mut Load<T>,
        call: fn(&dyn Backend) -> ApiResult<T>,
        apply: impl FnOnce(&mut Self, ApiResult<T>, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) {
        if slot(self).needs_fetch() {
            *slot(self) = Load::Loading;
            self.fetch_epoch(epoch, cx, call, apply);
        }
    }

    fn trace_first_data(&self) {
        static LISTS: AtomicBool = AtomicBool::new(false);
        static SYSTEM: AtomicBool = AtomicBool::new(false);
        let s = &self.store;
        if s.runs.ready().is_some()
            && s.datasets.ready().is_some()
            && s.models.ready().is_some()
            && !LISTS.swap(true, Ordering::Relaxed)
        {
            folo_ui::trace_point("first-lists");
            folo_ui::trace_at_next_frame("first-lists-frame");
        }
        if s.system.ready().is_some() && !SYSTEM.swap(true, Ordering::Relaxed) {
            folo_ui::trace_point("system");
            folo_ui::trace_at_next_frame("system-frame");
        }
    }

    fn retry_list_reset(&mut self, list: List, cx: &mut Cx<'_>) {
        self.list_tickets.restart(list);
        match list {
            List::Models => self.store.probing_model_archs.clear(),
            List::Runs => self.store.probing_run_archs.clear(),
            List::Datasets => {}
        }
        self.set_list_idle(list);
        self.ensure_core(cx);
        cx.notify();
    }

    crate::impl_fns! {
        /// Retries a failed model list from scratch.
        pub fn retry_models(&mut self, cx: &mut Cx<'_>) => self.retry_list_reset(List::Models, cx);
        /// Retries a failed dataset list from scratch.
        pub fn retry_datasets(&mut self, cx: &mut Cx<'_>) => self.retry_list_reset(List::Datasets, cx);
        /// Refreshes `/system` in place (at most one request in flight at a time).
        pub(crate) fn refresh_system(&mut self, cx: &mut Cx<'_>) => if !self.system_out { if self.store.system.needs_fetch() { self.store.system = Load::Loading; } self.fetch_system(cx); };
        /// Invalidates any in-flight history tickets and sample refresh state for `id`.
        pub(super) fn forget_history(&mut self, id: &str) => { self.history_tickets.retain(|(run, _), _| run != id); self.store.samples_stale.remove(id); self.store.samples_refreshing.remove(id); self.store.samples_refresh_error.remove(id); };
        /// Allocates a fresh ticket for one history request of a run, superseding earlier ones.
        pub(super) fn history_ticket(&mut self, id: &str, what: &'static str) -> u64 => { self.history_seq += 1; self.history_tickets.insert((id.to_string(), what), self.history_seq); self.history_seq };
        /// Retries a run's logs after a failed load.
        pub fn retry_logs(&mut self, id: &str, cx: &mut Cx<'_>) => { self.store.logs.remove(id); self.ensure_logs(id, cx); cx.notify(); };
        /// Reloads the dataset, model, and run lists in place (retrying failed lists in place).
        pub fn refresh_lists(&mut self, cx: &mut Cx<'_>) => self.refresh_all_lists(false, cx);
        /// Periodic 5 s background poll of the lists, deduplicated against in-flight fetches.
        pub(super) fn poll_lists(&mut self, cx: &mut Cx<'_>) => self.refresh_all_lists(true, cx);
        /// Reloads full metric history for `id` in place over the live thinned history.
        pub(super) fn reload_run_history(&mut self, id: &str, cx: &mut Cx<'_>) => self.fetch_run_metrics(id, true, cx);
        /// Reloads the run list in place and subscribes to any active runs.
        pub fn refresh_runs(&mut self, cx: &mut Cx<'_>) => self.fetch_list(List::Runs, cx);
        /// True when `dataset`/`image` failed to load at `kind`.
        pub fn image_failed(&self, dataset: &str, image: &str, kind: ImgKind) -> bool => self.store.images_px.failed(&ImgKey { dataset: dataset.to_string(), image: image.to_string(), kind });
        /// Retries both full and thumbnail sizes of a failed image.
        pub fn retry_failed_image(&mut self, dataset: &str, image: &str, cx: &mut Cx<'_>) => { for kind in [ImgKind::Full, ImgKind::Thumb] { self.store.images_px.retry(&ImgKey { dataset: dataset.to_string(), image: image.to_string(), kind }); } cx.notify(); };
        /// Queues an off-UI-thread image fetch and decode into `key` (already marked loading).
        pub fn load_cached_image(&mut self, key: ImgKey, call: impl FnOnce(&dyn Backend) -> ApiResult<ImageData> + Send + 'static, cx: &mut Cx<'_>) => { self.store.image_queue.push(key, Box::new(call)); self.start_queued_images(cx); };
        fn step_needs_every_tick(&self, run_id: &str) -> bool => match &self.route { Route::Run(open) => open == run_id, Route::RunCompare => self.run_compare.ids.iter().any(|id| id == run_id), Route::Overview => self.store.live_run().is_some_and(|r| r.id == run_id), _ => false };
    }

    pub fn ensure_core(&mut self, cx: &mut Cx<'_>) {
        for list in [List::Runs, List::Datasets, List::Models] {
            if self.list_state(list).0 {
                self.set_list_loading(list);
                self.fetch_list(list, cx);
            }
        }
        if self.store.system.needs_fetch() && !self.system_out {
            self.store.system = Load::Loading;
            self.fetch_system(cx);
        }
        if self.store.health.needs_fetch() {
            self.store.health = Load::Loading;
            self.fetch(
                cx,
                |api| api.health(),
                |this, r, cx| {
                    this.reached |= r.is_ok();
                    if this.store.health.is_loading() {
                        this.store.health = r.into();
                        this.reconcile_play_capabilities(cx);
                    }
                },
            );
        }
    }

    fn fetch_system(&mut self, cx: &mut Cx<'_>) {
        self.system_out = true;
        self.system_seq += 1;
        let seq = self.system_seq;
        self.fetch(
            cx,
            |api| {
                let start = std::time::Instant::now();
                api.system().map(|system| (system, start.elapsed()))
            },
            move |this, r, cx| {
                if this.system_seq != seq {
                    return;
                }
                this.system_out = false;
                this.store.system_latency = r.as_ref().ok().map(|(_, elapsed)| *elapsed);
                let r = r.map(|(system, _)| system);
                if std::mem::take(&mut this.store.system_check_requested) && this.connecting.is_none() {
                    let (tone, title) = if r.is_ok() && this.server_mode == crate::app::ServerMode::Mock {
                        (Tone::Neutral, "Demo details refreshed")
                    } else if r.is_ok() {
                        (Tone::Success, "Diagnostics refreshed")
                    } else {
                        (Tone::Danger, "Could not refresh diagnostics")
                    };
                    this.toast(tone, title, None, cx);
                }
                if let Ok(s) = &r
                    && let Some(g) = s.system.gpus.first().and_then(|g| g.util)
                {
                    this.store.gpu_util.push_back(g);
                }
                let was_down = this.store.unreachable();
                this.store.note_reachability(r.as_ref().err());
                if was_down && !this.store.unreachable() {
                    this.reconnected(cx);
                } else if this.store.unreachable() {
                    this.connection_lost(cx);
                }
                if this.store.health.needs_fetch() {
                    this.ensure_core(cx);
                }
                if let Ok(s) = &r {
                    this.recovered();
                    this.note_data_dir(s.data_dir.as_deref());
                    this.store.last_gpu_count = Some(s.system.gpus.len());
                }
                this.store.system = r
                    .map(|s| {
                        this.store.capabilities = s.capabilities;
                        this.store.data_dir = s.data_dir;
                        this.store.features = s.features;
                        s.system
                    })
                    .into();
                this.reconcile_play_capabilities(cx);
                this.probe_missing_model_archs(cx);
                this.probe_missing_run_archs(cx);
            },
        );
    }

    fn fetch_run_metrics(&mut self, id: &str, in_place: bool, cx: &mut Cx<'_>) {
        let spe = self.store.run(id).map_or(1, |r| r.steps_per_epoch);
        let ticket = self.history_ticket(id, "metrics");
        let (rid, key) = (id.to_string(), id.to_string());
        self.fetch(
            cx,
            move |api| api.metrics(&rid),
            move |this, r, cx| {
                if this.history_tickets.get(&(key.clone(), "metrics")) != Some(&ticket) {
                    return;
                }
                if !in_place {
                    this.store.install_run_data(&key, r.map(|m| RunData::new(m, spe)));
                    this.drop_lost_pick(&key);
                    return;
                }
                match (r, this.store.run_data.get(&key)) {
                    (Ok(m), Some(Load::Ready(_) | Load::Loading)) => {
                        this.store.install_run_data(&key, Ok(RunData::new(m, spe)));
                        this.drop_lost_pick(&key);
                        cx.notify();
                    }
                    (Err(e), Some(Load::Loading)) => {
                        this.store.install_run_data(&key, Err(e));
                        cx.notify();
                    }
                    (Err(_), Some(Load::Ready(_)))
                        if this.store.run(&key).is_some_and(|r| !r.status.is_active()) =>
                    {
                        this.history_retry.insert(key);
                    }
                    _ => {}
                }
            },
        );
    }

    pub fn ensure_run_data(&mut self, id: &str, cx: &mut Cx<'_>) {
        self.probe_run_arch(id, cx);
        if self.store.run_data.get(id).is_none_or(|l| l.needs_fetch()) {
            self.store.run_data.insert(id.to_string(), Load::Loading);
            self.fetch_run_metrics(id, false, cx);
        }
    }

    pub fn ensure_samples(&mut self, id: &str, cx: &mut Cx<'_>) {
        let stale_failed = self.sample_epoch.is_none()
            && matches!(self.store.samples.get(id), Some(Load::Failed(_)))
            && self.store.samples_stale.remove(id);
        let needs = stale_failed || self.store.samples.get(id).is_none_or(|l| l.needs_fetch());
        let refresh_ready = !needs
            && self.sample_epoch.is_none()
            && matches!(self.store.samples.get(id), Some(Load::Ready(_)))
            && self.store.samples_stale.remove(id);
        if !needs && !refresh_ready {
            return;
        }
        self.store.samples_refresh_error.remove(id);
        if needs {
            self.store.samples_stale.remove(id);
            self.store.samples_refreshing.remove(id);
            self.store.samples.insert(id.to_string(), Load::Loading);
        } else {
            self.store.samples_refreshing.insert(id.to_string());
        }
        let ticket = self.history_ticket(id, "samples");
        let (rid, key, epoch) = (id.to_string(), id.to_string(), self.sample_epoch);
        self.fetch(
            cx,
            move |api| api.samples(&rid, epoch),
            move |this, r, _| {
                if this.history_tickets.get(&(key.clone(), "samples")) != Some(&ticket) {
                    return;
                }
                this.store.samples_refreshing.remove(&key);
                match r {
                    Ok(v) => {
                        this.store.samples_refresh_error.remove(&key);
                        this.store.samples.insert(key, Load::Ready(v));
                    }
                    Err(e) if refresh_ready => {
                        if !this.store.samples_stale.contains(&key) {
                            this.store.samples_refresh_error.insert(key, e);
                        }
                    }
                    Err(e) => {
                        this.store.samples_refresh_error.remove(&key);
                        this.store.samples.insert(key, Load::Failed(e));
                    }
                }
            },
        );
    }

    /// Retries a run's validation samples after a failed load or background refresh.
    pub fn retry_samples(&mut self, id: &str, cx: &mut Cx<'_>) {
        self.store.samples_refresh_error.remove(id);
        if self.sample_epoch.is_none() && matches!(self.store.samples.get(id), Some(Load::Ready(_))) {
            self.store.samples_stale.insert(id.to_string());
        } else {
            self.store.samples.remove(id);
            self.store.samples_stale.remove(id);
        }
        self.ensure_samples(id, cx);
        cx.notify();
    }

    pub fn ensure_logs(&mut self, id: &str, cx: &mut Cx<'_>) {
        if !self.store.logs.get(id).is_none_or(|l| l.needs_fetch()) {
            return;
        }
        self.store.logs.insert(id.to_string(), Load::Loading);
        let ticket = self.history_ticket(id, "logs");
        let (rid, key) = (id.to_string(), id.to_string());
        self.fetch(
            cx,
            move |api| api.logs(&rid),
            move |this, r, _| {
                if this.history_tickets.get(&(key.clone(), "logs")) != Some(&ticket) {
                    return;
                }
                this.store.install_logs(&key, r);
                if matches!(&this.route, Route::Run(id) if *id == key) && this.log_follow {
                    this.log_scroll.scroll_to_bottom();
                }
            },
        );
    }

    pub fn ensure_eval(&mut self, id: &str, cx: &mut Cx<'_>) {
        if !self.store.evals.get(id).is_none_or(|l| l.needs_fetch()) {
            return;
        }
        let ticket = self.list_tickets.model_report_ticket(id);
        self.store.evals.insert(id.to_string(), Load::Loading);
        let (a, b) = (id.to_string(), id.to_string());
        self.fetch(
            cx,
            move |api| api.model_eval(&a),
            move |this, r, _| {
                if this.list_tickets.model_report_current(&b, ticket) {
                    this.store.evals.insert(b, r.map(Arc::new).into());
                }
            },
        );
    }

    fn refresh_all_lists(&mut self, dedup: bool, cx: &mut Cx<'_>) {
        for list in [List::Datasets, List::Models, List::Runs] {
            let (_, ready, failed) = self.list_state(list);
            if failed {
                self.retry_list(list, cx);
            } else if ready {
                if dedup { self.refresh_list_if_idle(list, cx) } else { self.fetch_list(list, cx) }
            }
        }
        self.ensure_core(cx);
    }

    /// Handles a terminal status on a run's stream: toasts, refreshes runs/models, reloads full history.
    pub(super) fn run_ended(&mut self, id: &str, status: RunStatus, cx: &mut Cx<'_>) {
        let name = self.store.run(id).map_or(id.to_string(), |r| r.name.clone());
        match status {
            RunStatus::Completed => {
                self.toast_detail(
                    Tone::Success,
                    format!("{name} finished"),
                    "Best weights saved to Models.",
                    cx,
                );
                if self.store.models.ready().is_some() {
                    self.fetch_list(List::Models, cx);
                } else {
                    self.ensure_core(cx);
                }
            }
            RunStatus::Failed => self.toast(Tone::Danger, format!("{name} failed"), None, cx),
            _ => {}
        }
        if self.store.runs.ready().is_some() {
            self.list_tickets.changed(List::Runs);
            self.refresh_runs(cx);
        }
        if matches!(self.store.run_data.get(id), Some(Load::Ready(_) | Load::Loading)) {
            self.reload_run_history(id, cx);
        }
    }

    // ---- Decoded image fetching, queue scheduling, and bounded per-image retry timers ----

    /// Returns a decoded image from the cache if ready, else queues `call` off the UI thread.
    pub(crate) fn cached_image(
        &mut self,
        key: ImgKey,
        call: impl FnOnce(&dyn Backend) -> ApiResult<ImageData> + Send + 'static,
        cx: &mut Cx<'_>,
    ) -> Option<Arc<folo_ui::RenderImage>> {
        match self.store.images_px.get(&key) {
            Some(ImgSlot::Ready(img)) => return Some(img.clone()),
            Some(_) => {
                self.store.image_queue.touch(&key);
                return None;
            }
            None => {}
        }
        if !self.hold_loading && self.store.images_px.begin(&key) {
            self.load_cached_image(key, call, cx);
        }
        None
    }

    /// Returns a decoded image if cached, or queues its background fetch.
    pub fn image(
        &mut self,
        dataset: &str,
        image: &str,
        kind: ImgKind,
        cx: &mut Cx<'_>,
    ) -> Option<Arc<folo_ui::RenderImage>> {
        let key = ImgKey { dataset: dataset.to_string(), image: image.to_string(), kind };
        let (thumb, ds, im) =
            ((kind == ImgKind::Thumb).then_some(320), key.dataset.clone(), key.image.clone());
        self.cached_image(key, move |api| api.image(&ds, &im, thumb), cx)
    }

    fn start_queued_images(&mut self, cx: &mut Cx<'_>) {
        loop {
            let store = &mut self.store;
            let Some((key, call)) =
                store.image_queue.start_next(|k| matches!(store.images_px.get(k), Some(ImgSlot::Loading)))
            else {
                return;
            };
            let (api, generation) = (self.store.api.clone(), self.backend_gen);
            let attempt = self.store.images_px.attempt(&key);
            let max_side = (key.kind == ImgKind::Full).then_some(ImageCache::FULL_MAX_SIDE);
            cx.spawn(async move |this, cx| {
                let (img, err) = cx
                    .background_executor()
                    .spawn(async move {
                        match call(&*api) {
                            Ok(d) => (to_render_image_within(d, max_side), None),
                            Err(e) => (None, Some(e)),
                        }
                    })
                    .await;
                this.update(cx, |this, cx| {
                    if this.backend_gen != generation {
                        if let Some(img) = img {
                            cx.drop_image(img, None);
                        }
                        return;
                    }
                    this.store.image_queue.done();
                    if err.is_some_and(|e| e.code == "server_unreachable") && !this.store.unreachable() {
                        this.refresh_system(cx);
                        this.ensure_core(cx);
                    }
                    if attempt.is_some() && this.store.images_px.attempt(&key) == attempt {
                        let failed = img.is_none();
                        for e in this.store.images_px.finish(key.clone(), img) {
                            cx.drop_image(e, None);
                        }
                        if failed && let Some((wait, token)) = this.store.images_px.retry_delay(&key) {
                            this.retry_image(key, wait, token, cx);
                        }
                    } else if let Some(img) = img {
                        cx.drop_image(img, None);
                    }
                    this.start_queued_images(cx);
                    if this.store.image_queue.in_flight() == 0 {
                        static DONE: AtomicBool = AtomicBool::new(false);
                        if !DONE.swap(true, Ordering::Relaxed) {
                            folo_ui::trace_point("images-drained");
                            folo_ui::trace_at_next_frame("images-drained-frame");
                        }
                    }
                    cx.notify();
                })
                .ok();
            })
            .detach();
        }
    }

    fn retry_image(&mut self, key: ImgKey, wait: Duration, token: u64, cx: &mut Cx<'_>) {
        let generation = self.backend_gen;
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(wait).await;
            this.update(cx, |this, cx| {
                if this.backend_gen == generation {
                    this.store.images_px.forget(&key, token);
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }

    // ---- Live run event subscriptions, stream draining, lost-stream recovery, and pump ----

    /// Subscribes to live events of every active run.
    pub fn subscribe_active(&mut self, cx: &mut Cx<'_>) {
        if self.frozen {
            return;
        }
        let ids: Vec<String> = self
            .store
            .runs
            .ready()
            .map(|runs| runs.iter().filter(|r| r.status.is_active()).map(|r| r.id.clone()).collect())
            .unwrap_or_default();
        for id in ids {
            if !self.subscriptions.contains_key(&id) {
                self.resubscribe(id, cx);
            }
        }
    }

    /// Opens a run's live event stream off the UI thread and reloads already-loaded history on arrival.
    pub(crate) fn resubscribe(&mut self, id: String, cx: &mut Cx<'_>) {
        if !self.subscribing.insert(id.clone()) {
            return;
        }
        let (api, generation) = (self.store.api.clone(), self.backend_gen);
        let attempt = self.sub_attempt.get(&id).copied().unwrap_or(0);
        cx.spawn(async move |this, cx| {
            let rid = id.clone();
            let sub = cx.background_executor().spawn(async move { api.events(&rid) }).await;
            this.update(cx, |this, cx| {
                if this.backend_gen != generation
                    || this.sub_attempt.get(&id).copied().unwrap_or(0) != attempt
                {
                    return;
                }
                this.subscribing.remove(&id);
                let Ok(sub) = sub else { return };
                if this.stream_lost.remove(&id) {
                    this.invalidate_shown_samples(&id);
                }
                this.provisioning.remove(&id);
                this.subscriptions.insert(id.clone(), sub);
                this.load_run_data_again(&id, cx);
                if this.store.logs.remove(&id).is_some() {
                    this.ensure_logs(&id, cx);
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn load_run_data_again(&mut self, id: &str, cx: &mut Cx<'_>) {
        if self.store.forget_run_data(id) {
            self.ensure_run_data(id, cx);
        }
    }

    /// Drains buffered run events into the store; returns `true` if visible UI state changed.
    pub(crate) fn drain_streams(&mut self, cx: &mut Cx<'_>) -> bool {
        let (mut changed, mut ended, mut finished) = (false, Vec::new(), Vec::new());
        let mut went_back = Vec::new();
        let ids: Vec<String> = self.subscriptions.keys().cloned().collect();
        for id in ids {
            let before = self.step_visible_sig(&id);
            let (mut saw_step, mut machine_lost) = (false, false);
            let mut batch = Vec::new();
            let disconnected =
                self.subscriptions.get(&id).is_some_and(|rx| drain_rx(rx, |ev| batch.push(ev)).1);
            if disconnected {
                ended.push(id.clone());
            }
            for ev in batch {
                let is_step = matches!(&ev, RunEvent::Step(_));
                if let RunEvent::Status(s) = &ev
                    && !s.status.is_active()
                {
                    finished.push((id.clone(), s.status));
                }
                // Waiting for a machine again: the last one was lost, and the server has gone back to the checkpoint.
                // Every cost update repeats the phase.
                if let RunEvent::Cloud(c) = &ev {
                    if c.phase != CloudPhase::Provisioning {
                        self.provisioning.remove(&id);
                    } else if self.provisioning.insert(id.clone()) {
                        machine_lost = true;
                    }
                }
                self.store.apply(&id, ev);
                if is_step { saw_step = true } else { changed = true }
            }
            if saw_step && (self.step_needs_every_tick(&id) || self.step_visible_sig(&id) != before) {
                changed = true;
            }
            if machine_lost {
                went_back.push(id);
            }
        }
        for id in went_back {
            self.load_run_data_again(&id, cx);
            self.invalidate_shown_samples(&id);
        }
        let (mut dropped, mut silent) = (Vec::new(), Vec::new());
        for id in ended.iter().filter(|id| !finished.iter().any(|(f, _)| f == *id)) {
            match self.store.run(id).map(|r| r.status) {
                Some(s) if s.is_active() => dropped.push(id.clone()),
                Some(s) => silent.push((id.clone(), s)),
                None => {}
            }
        }
        for id in ended.iter().chain(finished.iter().map(|(id, _)| id)) {
            self.subscriptions.remove(id);
        }
        for id in dropped {
            self.stream_lost.insert(id.clone());
            self.resubscribe(id, cx);
        }
        for (id, status) in finished {
            self.run_ended(&id, status, cx);
        }
        for (id, status) in silent {
            self.end_unseen(&id, status, cx);
        }
        changed
    }

    fn end_unseen(&mut self, id: &str, status: RunStatus, cx: &mut Cx<'_>) {
        self.stream_lost.remove(id);
        self.run_ended(id, status, cx);
        if matches!(self.store.logs.get(id), Some(Load::Ready(_) | Load::Loading)) {
            self.store.logs.remove(id);
            self.ensure_logs(id, cx);
        }
        self.invalidate_shown_samples(id);
    }

    /// The epoch picked for the sample pictures, if this run's page is open.
    fn picked_epoch(&self, id: &str) -> Option<u32> {
        self.sample_epoch.filter(|_| matches!(&self.route, Route::Run(r) if r == id))
    }

    /// Shows the newest sample pictures again if the run went back to before the picked epoch.
    fn drop_lost_pick(&mut self, id: &str) {
        let Some(Load::Ready(data)) = self.store.run_data.get(id) else { return };
        let last = data.last_epoch().map_or(0, |e| e.epoch);
        if self.picked_epoch(id).is_some_and(|e| e > last) {
            self.sample_epoch = None;
            self.store.samples.remove(id);
            self.history_tickets.remove(&(id.to_string(), "samples"));
        }
    }

    /// Loads the sample pictures again: their epoch may have been trained anew. Only the newest stay until then.
    fn invalidate_shown_samples(&mut self, id: &str) {
        self.store.samples_refreshing.remove(id);
        self.store.samples_refresh_error.remove(id);
        match self.store.samples.get(id) {
            Some(Load::Ready(_)) if self.picked_epoch(id).is_none() => {
                self.store.samples_stale.insert(id.to_string());
                self.history_tickets.remove(&(id.to_string(), "samples"));
            }
            Some(_) => {
                self.store.samples.insert(id.to_string(), Load::Idle);
                self.store.samples_stale.remove(id);
                self.history_tickets.remove(&(id.to_string(), "samples"));
            }
            None => {}
        }
    }

    /// Retries failed final-history fetches and settles lost streams whose runs have since ended.
    pub(crate) fn settle_lost_streams(&mut self, cx: &mut Cx<'_>) {
        for id in std::mem::take(&mut self.history_retry) {
            if matches!(self.store.run_data.get(&id), Some(Load::Ready(_))) {
                self.reload_run_history(&id, cx);
            }
        }
        let lost: Vec<String> = self
            .stream_lost
            .iter()
            .filter(|id| !self.subscribing.contains(*id) && !self.subscriptions.contains_key(*id))
            .cloned()
            .collect();
        for id in lost {
            match self.store.run(&id).map(|r| r.status) {
                Some(s) if s.is_active() => {}
                Some(s) => self.end_unseen(&id, s, cx),
                None => {
                    self.stream_lost.remove(&id);
                }
            }
        }
    }

    /// Periodic 10 Hz event pump and 2 s / 5 s / 30 s background refreshes.
    pub(crate) fn start_pump(&mut self, cx: &mut Cx<'_>) {
        let task = cx.spawn(async move |this, cx| {
            let mut tick: u64 = 0;
            loop {
                cx.background_executor().timer(Duration::from_millis(100)).await;
                tick += 1;
                let alive = this
                    .update(cx, |this, cx| {
                        let changed = this.drain_streams(cx)
                            | this.bench_pump(tick, cx)
                            | this.label_pump(tick, cx)
                            | this.world_pump(tick, cx)
                            | this.rl_pump(tick, cx);
                        if tick.is_multiple_of(20) {
                            this.refresh_system(cx);
                            this.ensure_core(cx);
                        }
                        if tick.is_multiple_of(50) {
                            this.poll_lists(cx);
                            this.ensure_overview_work(true, cx);
                            this.poll_cloud_status(tick.is_multiple_of(300), cx);
                        }
                        if changed {
                            cx.notify();
                        }
                    })
                    .is_ok();
                if !alive {
                    break;
                }
            }
        });
        self._tasks.push(task);
    }

    fn step_visible_sig(&self, run_id: &str) -> Option<StepVisibleSig> {
        let r = self.store.run(run_id)?;
        let is_sidebar_live = self.store.live_run().is_some_and(|live| live.id == run_id);
        let sidebar_w = if !is_sidebar_live {
            0.0
        } else if self.narrow || self.sidebar_collapsed {
            24.0
        } else {
            crate::theme::size::SIDEBAR - 38.0
        };
        let table_w = if matches!(self.route, Route::Runs | Route::Overview) { 56.0 } else { 0.0 };
        let scale = self.last_scale_factor.max(1.0);
        let progress = r.progress().clamp(0.0, 1.0);
        let bar_px = |w: f32| if w > 0.0 { (progress * w * scale).round() as u32 } else { 0 };
        let pct = if is_sidebar_live { r.progress_percent() } else { 0 };
        let sidebar_eta = if is_sidebar_live && !self.narrow && !self.sidebar_collapsed {
            super::chrome::sidebar_eta(r, self.store.run_is_stale(r))
        } else {
            None
        };
        let ahead_eta = if let Route::Run(open) = &self.route
            && open != run_id
            && let Some(runs) = self.store.runs.ready()
            && self.store.run(open).is_some_and(|o| o.status == RunStatus::Queued)
            && crate::api::training_now(runs, open).is_some_and(|a| a.id == run_id)
        {
            r.eta_s.map(crate::api::time::duration)
        } else {
            None
        };
        let stop_epoch_done = self.confirm_stop.as_deref() == Some(run_id)
            && r.epoch > 0
            && r.steps_per_epoch > 0
            && r.step >= r.epoch as u64 * r.steps_per_epoch;
        Some(StepVisibleSig {
            epoch: r.epoch,
            epochs: r.epochs,
            spe: r.steps_per_epoch,
            pct,
            sidebar_bar_px: bar_px(sidebar_w),
            sidebar_eta,
            table_bar_px: bar_px(table_w),
            ahead_eta,
            stop_epoch_done,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;

    use crate::api::{Loss, RunEvent, RunStatus, Step, Subscription};
    use crate::app::{Route, test_helpers::AppHarness};

    fn make_step(step: u64, spe: u64, epochs: u32) -> RunEvent {
        RunEvent::Step(Step {
            epoch: ((step.max(1) - 1) / spe + 1) as u32,
            step,
            lr: 0.01,
            loss: Loss { box_: 1.0, cls: 0.8, dfl: 0.5, total: 2.3 },
            imgs_per_s: 120.0,
            eta_s: ((epochs as u64 * spe).saturating_sub(step)) as f64 * 0.12,
            steps_per_epoch: spe,
            epochs,
        })
    }

    #[test]
    fn sidebar_only_redraws_for_a_visible_eta_change() {
        let mut h = AppHarness::open_at(1440., 900.);
        h.drive(|this, w, cx| {
            this.navigate(Route::Settings, w, cx);
            let id = this.store.live_run().unwrap().id.clone();
            let mut change = |seconds, compact| {
                this.sidebar_collapsed = compact;
                this.run_item_mut(&id).eta_s = Some(seconds);
                this.step_visible_sig(&id).unwrap()
            };
            assert_eq!(change(185., false), change(181., false));
            assert_ne!(change(181., false), change(180., false));
            assert_eq!(change(181., true), change(180., true));
        });
    }

    #[test]
    fn idle_pages_skip_noop_step_rebuilds_while_live_views_notify_every_step() {
        let mut h = AppHarness::open();
        let (tx, rx) = channel();
        let (sub, _cancel) = Subscription::new(rx);
        let (live_id, start_step, spe, epochs) = h.drive(|this, w, cx| {
            let live = this.store.live_run().unwrap().clone();
            this.subscriptions.insert(live.id.clone(), sub);
            this.last_scale_factor = 1.5;
            this.navigate(Route::Settings, w, cx);
            (live.id, live.step, live.steps_per_epoch, live.epochs)
        });
        let mut settings_notifies = 0usize;
        for delta in 1..=40 {
            tx.send(make_step(start_step + delta, spe, epochs)).unwrap();
            if h.act(|this, cx| this.drain_streams(cx)) {
                settings_notifies += 1;
            }
        }
        assert_eq!(h.read(|t| t.run_of(&live_id).step), start_step + 40);
        assert!((1..=3).contains(&settings_notifies), "got {settings_notifies}");

        for route in [Route::Run(live_id.clone()), Route::Overview] {
            h.drive(|this, w, cx| this.navigate(route.clone(), w, cx));
            for i in 1..=5 {
                let next = h.read(|t| t.run_of(&live_id).step + 1);
                tx.send(make_step(next, spe, epochs)).unwrap();
                assert!(h.drive(|this, _, cx| this.drain_streams(cx)), "{route:?} tick {i}");
            }
        }
        let set_prog = |this: &mut crate::app::FoloApp, id: &str, ep, spe, step, e| {
            let r = this.run_item_mut(id);
            (r.epochs, r.steps_per_epoch, r.step, r.epoch) = (ep, spe, step, e);
        };
        h.drive(|this, w, cx| {
            this.navigate(Route::Settings, w, cx);
            set_prog(this, &live_id, 5, 10, 10, 1);
        });
        for s in 11..=15 {
            tx.send(make_step(s, 10, 5)).unwrap();
            assert!(h.drive(|this, _, cx| this.drain_streams(cx)), "step {s}");
        }
        h.drive(|this, w, cx| {
            (this.last_scale_factor, this.sidebar_collapsed) = (1.0, true);
            this.navigate(Route::Runs, w, cx);
            set_prog(this, &live_id, 10, 100, 20, 1);
        });
        tx.send(make_step(22, 100, 10)).unwrap();
        assert!(h.drive(|this, _, cx| this.drain_streams(cx)));

        let (tx2, rx2) = channel();
        let (sub2, _cancel2) = Subscription::new(rx2);
        let other_id = h.drive(|this, w, cx| {
            let other = this.run_list_mut().iter_mut().find(|r| r.id != live_id).unwrap();
            (other.status, other.epochs, other.steps_per_epoch, other.step, other.epoch) =
                (RunStatus::Running, 10, 100, 20, 1);
            let id = other.id.clone();
            this.subscriptions.insert(id.clone(), sub2);
            this.navigate(Route::Overview, w, cx);
            id
        });
        tx2.send(make_step(30, 100, 10)).unwrap();
        assert!(h.drive(|this, _, cx| this.drain_streams(cx)));
        assert_eq!(h.read(|t| t.run_of(&other_id).step), 30);
    }
}
