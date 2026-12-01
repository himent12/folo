//! Live run event subscriptions, stream draining, lost-stream recovery, and the periodic pump.

use std::sync::mpsc::TryRecvError;
use std::time::Duration;

use folo_ui::Context;

use crate::api::*;
use crate::store::*;

use super::super::{FoloApp, Route};

impl FoloApp {
    /// Subscribes to live events of every active run.
    pub fn subscribe_active(&mut self, cx: &mut Context<Self>) {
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
    pub(crate) fn resubscribe(&mut self, id: String, cx: &mut Context<Self>) {
        if !self.subscribing.insert(id.clone()) {
            return;
        }
        let api = self.store.api.clone();
        let generation = self.backend_gen;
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
                let was_lost = this.stream_lost.remove(&id);
                this.subscriptions.insert(id.clone(), sub);
                if was_lost {
                    this.invalidate_latest_samples(&id);
                }
                if this.store.run_data.remove(&id).is_some() {
                    this.ensure_run_data(&id, cx);
                }
                if this.store.logs.remove(&id).is_some() {
                    this.ensure_logs(&id, cx);
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Drains buffered run events into the store; returns `true` if visible UI state changed.
    pub(crate) fn drain_streams(&mut self, cx: &mut Context<Self>) -> bool {
        let mut changed = false;
        let mut ended = Vec::new();
        let mut finished = Vec::new();
        let ids: Vec<String> = self.subscriptions.keys().cloned().collect();
        for id in ids {
            let before = self.step_visible_sig(&id);
            let mut saw_step = false;
            loop {
                let ev = match self.subscriptions.get(&id).map(|rx| rx.try_recv()) {
                    Some(Ok(ev)) => ev,
                    Some(Err(TryRecvError::Empty)) | None => break,
                    Some(Err(TryRecvError::Disconnected)) => {
                        ended.push(id.clone());
                        break;
                    }
                };
                let is_step = matches!(&ev, RunEvent::Step(_));
                if let RunEvent::Status(s) = &ev
                    && !s.status.is_active()
                {
                    finished.push((id.clone(), s.status));
                }
                self.store.apply(&id, ev);
                if is_step {
                    saw_step = true;
                } else {
                    changed = true;
                }
            }
            if saw_step && (self.step_needs_every_tick(&id) || self.step_visible_sig(&id) != before) {
                changed = true;
            }
        }
        let mut dropped = Vec::new();
        let mut silent = Vec::new();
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

    fn end_unseen(&mut self, id: &str, status: RunStatus, cx: &mut Context<Self>) {
        self.stream_lost.remove(id);
        self.run_ended(id, status, cx);
        if matches!(self.store.logs.get(id), Some(Load::Ready(_) | Load::Loading)) {
            self.store.logs.remove(id);
            self.ensure_logs(id, cx);
        }
        self.invalidate_latest_samples(id);
    }

    fn invalidate_latest_samples(&mut self, id: &str) {
        let picked = matches!(&self.route, Route::Run(r) if r == id) && self.sample_epoch.is_some();
        if picked {
            return;
        }
        self.store.samples_refreshing.remove(id);
        self.store.samples_refresh_error.remove(id);
        match self.store.samples.get(id) {
            Some(Load::Ready(_)) => {
                self.store.samples_stale.insert(id.to_string());
                self.history_tickets.remove(&(id.to_string(), "samples"));
            }
            Some(Load::Loading | Load::Failed(_)) => {
                self.store.samples.insert(id.to_string(), Load::Idle);
                self.store.samples_stale.remove(id);
                self.history_tickets.remove(&(id.to_string(), "samples"));
            }
            _ => {}
        }
    }

    /// Retries failed final-history fetches and settles lost streams whose runs have since ended.
    pub(crate) fn settle_lost_streams(&mut self, cx: &mut Context<Self>) {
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
    pub(crate) fn start_pump(&mut self, cx: &mut Context<Self>) {
        let task = cx.spawn(async move |this, cx| {
            let mut tick: u64 = 0;
            loop {
                cx.background_executor().timer(Duration::from_millis(100)).await;
                tick += 1;
                let alive = this
                    .update(cx, |this, cx| {
                        let changed =
                            this.drain_streams(cx) | this.bench_pump(tick, cx) | this.label_pump(tick, cx);
                        if tick.is_multiple_of(20) {
                            this.refresh_system(cx);
                            this.ensure_core(cx);
                        }
                        if tick.is_multiple_of(50) {
                            this.poll_lists(cx);
                            if this.instance_alive() || this.instances_missing() {
                                this.refresh_instances(cx);
                            }
                        }
                        if tick.is_multiple_of(300) && this.cloud.instances.error().is_some() {
                            this.refresh_instances(cx);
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

    fn step_needs_every_tick(&self, run_id: &str) -> bool {
        match &self.route {
            Route::Run(open) => open == run_id,
            Route::RunCompare => self.run_compare.ids.iter().any(|id| id == run_id),
            Route::Overview => self.store.live_run().is_some_and(|r| r.id == run_id),
            _ => false,
        }
    }

    fn step_visible_sig(&self, run_id: &str) -> Option<StepVisibleSig> {
        let r = self.store.run(run_id)?;
        let is_sidebar_live = self.store.live_run().is_some_and(|live| live.id == run_id);
        let sidebar_w = if !is_sidebar_live {
            0.0
        } else if self.narrow || self.sidebar_collapsed {
            24.0
        } else {
            crate::theme::size::SIDEBAR - 36.0
        };
        let table_w = if matches!(self.route, Route::Runs | Route::Overview) { 56.0 } else { 0.0 };
        let scale = self.last_scale_factor.max(1.0);
        let progress = r.progress().clamp(0.0, 1.0);
        let bar_px = |w: f32| if w > 0.0 { (progress * w * scale).round() as u32 } else { 0 };
        let pct = if is_sidebar_live { (progress * 100.0).round_ties_even() as u32 } else { 0 };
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
            table_bar_px: bar_px(table_w),
            ahead_eta,
            stop_epoch_done,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
struct StepVisibleSig {
    epoch: u32,
    epochs: u32,
    spe: u64,
    pct: u32,
    sidebar_bar_px: u32,
    table_bar_px: u32,
    ahead_eta: Option<String>,
    stop_epoch_done: bool,
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;

    use crate::api::{Loss, RunEvent, RunStatus, Step, Subscription};
    use crate::app::Route;
    use crate::app::tests::{drive, open};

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
    fn idle_pages_skip_noop_step_rebuilds_while_live_views_notify_every_step() {
        let (mut app, window) = open();
        let (tx, rx) = channel();
        let (sub, _cancel) = Subscription::new(rx);
        let (live_id, start_step, spe, epochs) = drive(&mut app, window, |this, w, cx| {
            let live = this.store.live_run().expect("mock has a live run").clone();
            this.subscriptions.insert(live.id.clone(), sub);
            this.last_scale_factor = 1.5;
            this.navigate(Route::Settings, w, cx);
            (live.id, live.step, live.steps_per_epoch, live.epochs)
        });
        assert_eq!((spe, epochs), (100, 100));

        let mut settings_notifies = 0usize;
        for delta in 1..=40 {
            tx.send(make_step(start_step + delta, spe, epochs)).unwrap();
            if drive(&mut app, window, |this, _, cx| this.drain_streams(cx)) {
                settings_notifies += 1;
            }
        }
        assert_eq!(
            drive(&mut app, window, |this, _, _| this.store.run(&live_id).unwrap().step),
            start_step + 40
        );
        assert!((1..=3).contains(&settings_notifies), "got {settings_notifies}");

        for route in [Route::Run(live_id.clone()), Route::Overview] {
            drive(&mut app, window, |this, w, cx| this.navigate(route.clone(), w, cx));
            for i in 1..=5 {
                let next = drive(&mut app, window, |this, _, _| this.store.run(&live_id).unwrap().step + 1);
                tx.send(make_step(next, spe, epochs)).unwrap();
                assert!(drive(&mut app, window, |this, _, cx| this.drain_streams(cx)), "{route:?} tick {i}");
            }
        }

        let set_progress = |this: &mut crate::app::FoloApp, id: &str, epochs, spe, step, epoch| {
            let r = this.store.runs.ready_mut().unwrap().iter_mut().find(|r| r.id == id).unwrap();
            (r.epochs, r.steps_per_epoch, r.step, r.epoch) = (epochs, spe, step, epoch);
        };

        drive(&mut app, window, |this, w, cx| {
            this.navigate(Route::Settings, w, cx);
            set_progress(this, &live_id, 5, 10, 10, 1);
        });
        for s in 11..=15 {
            tx.send(make_step(s, 10, 5)).unwrap();
            assert!(drive(&mut app, window, |this, _, cx| this.drain_streams(cx)), "step {s}");
        }

        drive(&mut app, window, |this, w, cx| {
            this.last_scale_factor = 1.0;
            this.sidebar_collapsed = true;
            this.navigate(Route::Runs, w, cx);
            set_progress(this, &live_id, 10, 100, 20, 1);
        });
        tx.send(make_step(22, 100, 10)).unwrap();
        assert!(drive(&mut app, window, |this, _, cx| this.drain_streams(cx)));

        let (tx2, rx2) = channel();
        let (sub2, _cancel2) = Subscription::new(rx2);
        let other_id = drive(&mut app, window, |this, w, cx| {
            let other = this.store.runs.ready_mut().unwrap().iter_mut().find(|r| r.id != live_id).unwrap();
            (other.status, other.epochs, other.steps_per_epoch, other.step, other.epoch) =
                (RunStatus::Running, 10, 100, 20, 1);
            let id = other.id.clone();
            this.subscriptions.insert(id.clone(), sub2);
            this.navigate(Route::Overview, w, cx);
            id
        });
        tx2.send(make_step(30, 100, 10)).unwrap();
        assert!(drive(&mut app, window, |this, _, cx| this.drain_streams(cx)));
        assert_eq!(drive(&mut app, window, |this, _, _| this.store.run(&other_id).unwrap().step), 30);
    }
}
