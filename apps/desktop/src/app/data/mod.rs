//! Loading from the backend: the background fetch helper, core list/system/run fetches, and
//! submodules for dataset paging (`datasets.rs`), decoded image queuing (`images.rs`), and live
//! run streams (`streams.rs`).

mod datasets;
mod images;
mod streams;

#[cfg(test)]
pub(crate) use datasets::IMAGE_PAGE;
pub(crate) use datasets::{DatasetScrollAnchor, FailedImagePage};

use folo_ui::Context;

use crate::api::*;
use crate::store::*;
use crate::ui::*;

use super::lists::List;
use super::{FoloApp, Route};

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
        let api = self.store.api.clone();
        let generation = self.backend_gen;
        let reconnects = self.reconnects;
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

    fn trace_first_data(&self) {
        use std::sync::atomic::{AtomicBool, Ordering};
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

    fn retry_list_reset(&mut self, list: List, cx: &mut Context<Self>) {
        self.list_tickets.restart(list);
        self.set_list_idle(list);
        self.ensure_core(cx);
        cx.notify();
    }

    /// Retries a failed model list from scratch.
    pub fn retry_models(&mut self, cx: &mut Context<Self>) {
        self.retry_list_reset(List::Models, cx);
    }

    /// Retries a failed dataset list from scratch.
    pub fn retry_datasets(&mut self, cx: &mut Context<Self>) {
        self.retry_list_reset(List::Datasets, cx);
    }

    pub fn ensure_core(&mut self, cx: &mut Context<Self>) {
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
                |this, r, _| {
                    this.reached |= r.is_ok();
                    if this.store.health.is_loading() {
                        this.store.health = r.into();
                    }
                },
            );
        }
    }

    /// Refreshes `/system` in place (at most one request in flight at a time).
    pub(super) fn refresh_system(&mut self, cx: &mut Context<Self>) {
        if self.system_out {
            return;
        }
        if self.store.system.needs_fetch() {
            self.store.system = Load::Loading;
        }
        self.fetch_system(cx);
    }

    fn fetch_system(&mut self, cx: &mut Context<Self>) {
        self.system_out = true;
        self.system_seq += 1;
        let seq = self.system_seq;
        self.fetch(
            cx,
            |api| api.system(),
            move |this, r, cx| {
                if this.system_seq != seq {
                    return;
                }
                this.system_out = false;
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
                this.probe_missing_model_archs(cx);
                this.probe_missing_run_archs(cx);
            },
        );
    }

    fn fetch_run_metrics(&mut self, id: &str, in_place: bool, cx: &mut Context<Self>) {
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
                    return;
                }
                match (r, this.store.run_data.get(&key)) {
                    (Ok(m), Some(Load::Ready(_) | Load::Loading)) => {
                        this.store.install_run_data(&key, Ok(RunData::new(m, spe)));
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

    pub fn ensure_run_data(&mut self, id: &str, cx: &mut Context<Self>) {
        self.probe_run_arch(id, cx);
        if self.store.run_data.get(id).is_none_or(|l| l.needs_fetch()) {
            self.store.run_data.insert(id.to_string(), Load::Loading);
            self.fetch_run_metrics(id, false, cx);
        }
    }

    /// Invalidates any in-flight history tickets and sample refresh state for `id`.
    pub(super) fn forget_history(&mut self, id: &str) {
        self.history_tickets.retain(|(run, _), _| run != id);
        self.store.samples_stale.remove(id);
        self.store.samples_refreshing.remove(id);
        self.store.samples_refresh_error.remove(id);
    }

    /// Allocates a fresh ticket for one history request of a run, superseding earlier ones.
    pub(super) fn history_ticket(&mut self, id: &str, what: &'static str) -> u64 {
        self.history_seq += 1;
        self.history_tickets.insert((id.to_string(), what), self.history_seq);
        self.history_seq
    }

    pub fn ensure_samples(&mut self, id: &str, cx: &mut Context<Self>) {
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
    pub fn retry_samples(&mut self, id: &str, cx: &mut Context<Self>) {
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

    pub fn ensure_logs(&mut self, id: &str, cx: &mut Context<Self>) {
        if self.store.logs.get(id).is_none_or(|l| l.needs_fetch()) {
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
    }

    /// Retries a run's logs after a failed load.
    pub fn retry_logs(&mut self, id: &str, cx: &mut Context<Self>) {
        self.store.logs.remove(id);
        self.ensure_logs(id, cx);
        cx.notify();
    }

    pub fn ensure_eval(&mut self, id: &str, cx: &mut Context<Self>) {
        if self.store.evals.get(id).is_none_or(|l| l.needs_fetch()) {
            self.store.evals.insert(id.to_string(), Load::Loading);
            let (a, b) = (id.to_string(), id.to_string());
            self.fetch(
                cx,
                move |api| api.model_eval(&a),
                move |this, r, _| {
                    this.store.evals.insert(b, r.into());
                },
            );
        }
    }

    fn refresh_all_lists(&mut self, dedup: bool, cx: &mut Context<Self>) {
        for list in [List::Datasets, List::Models, List::Runs] {
            let (_, ready, failed) = self.list_state(list);
            if failed {
                self.retry_list(list, cx);
            } else if ready {
                if dedup {
                    self.refresh_list_if_idle(list, cx);
                } else {
                    self.fetch_list(list, cx);
                }
            }
        }
        self.ensure_core(cx);
    }

    /// Reloads the dataset, model, and run lists in place (retrying failed lists in place).
    pub fn refresh_lists(&mut self, cx: &mut Context<Self>) {
        self.refresh_all_lists(false, cx);
    }

    /// Periodic 5 s background poll of the lists, deduplicated against in-flight fetches.
    pub(super) fn poll_lists(&mut self, cx: &mut Context<Self>) {
        self.refresh_all_lists(true, cx);
    }

    /// Handles a terminal status on a run's stream: toasts, refreshes runs/models, reloads full history.
    pub(super) fn run_ended(&mut self, id: &str, status: RunStatus, cx: &mut Context<Self>) {
        let name = self.store.run(id).map_or(id.to_string(), |r| r.name.clone());
        match status {
            RunStatus::Completed => {
                self.toast(
                    Tone::Success,
                    format!("{name} finished"),
                    Some("Best weights saved to Models.".into()),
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

    /// Reloads full metric history for `id` in place over the live thinned history.
    pub(super) fn reload_run_history(&mut self, id: &str, cx: &mut Context<Self>) {
        self.fetch_run_metrics(id, true, cx);
    }

    /// Reloads the run list in place and subscribes to any active runs.
    pub fn refresh_runs(&mut self, cx: &mut Context<Self>) {
        self.fetch_list(List::Runs, cx);
    }
}
