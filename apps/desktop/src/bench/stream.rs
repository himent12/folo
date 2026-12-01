//! The open benchmark's event stream: opening it, and applying its events from the app's pump.

use std::sync::mpsc::TryRecvError;

use folo_ui::Context;

use super::load::route_bench;
use super::merge::{upsert_entry, upsert_loop};
use crate::api::*;
use crate::app::FoloApp;
use crate::ui::Tone;

impl FoloApp {
    /// Called from the app's 100 ms pump: applies the open benchmark's events, keeps its stream open
    /// while a benchmark page shows and closes it when none does.
    pub fn bench_pump(&mut self, tick: u64, cx: &mut Context<Self>) -> bool {
        if !self.bench_on() {
            self.bench.events = None;
            self.bench.sub_for = None;
            return false;
        }
        let open = route_bench(&self.route).map(str::to_string);
        self.bench.events.take_if(|(id, _)| Some(id.as_str()) != open.as_deref());
        let Some(id) = open else {
            self.bench.sub_for = None;
            return false;
        };
        let (mut changed, mut ended, mut reload) = (false, false, false);
        loop {
            let ev = match self.bench.events.as_ref().map(|(_, rx)| rx.try_recv()) {
                Some(Ok(ev)) => ev,
                Some(Err(TryRecvError::Empty)) | None => break,
                Some(Err(TryRecvError::Disconnected)) => {
                    ended = true;
                    break;
                }
            };
            changed = true;
            match ev {
                BenchEvent::Bench(b) => {
                    self.touch(&b.id);
                    let list = self.bench.list.ready_mut().unwrap_or(&mut self.bench.early_list);
                    match list.iter_mut().find(|x| x.id == b.id) {
                        Some(old) => *old = *b,
                        None => list.insert(0, *b),
                    }
                    reload = true;
                }
                BenchEvent::Entry(e) => {
                    self.touch(&e.id);
                    let finished = !e.status.is_active();
                    let known = self
                        .bench
                        .entries
                        .get(&id)
                        .and_then(|l| l.ready())
                        .and_then(|l| l.iter().find(|x| x.id == e.id))
                        .map(|x| x.status.is_active());
                    if finished && known != Some(false) {
                        reload = true;
                    }
                    if finished && known == Some(true) {
                        match e.status {
                            BenchEntryStatus::Done => self.toast(
                                Tone::Success,
                                format!("{} finished", e.name),
                                e.score.as_ref().map(|s| format!("Score {:.1}", s.total).into()),
                                cx,
                            ),
                            BenchEntryStatus::Failed => self.toast(
                                Tone::Danger,
                                format!("{} failed", e.name),
                                e.error.clone().map(Into::into),
                                cx,
                            ),
                            _ => {}
                        }
                        self.bench.results.remove(&(id.clone(), e.id.clone()));
                    }
                    let list = self
                        .bench
                        .entries
                        .get_mut(&id)
                        .and_then(|l| l.ready_mut())
                        .unwrap_or_else(|| self.bench.early_entries.entry(id.clone()).or_default());
                    upsert_entry(list, *e);
                }
                BenchEvent::Loop(l) => {
                    self.touch(&l.id);
                    let list = self
                        .bench
                        .loops
                        .get_mut(&id)
                        .and_then(|x| x.ready_mut())
                        .unwrap_or_else(|| self.bench.early_loops.entry(id.clone()).or_default());
                    upsert_loop(list, *l);
                }
                BenchEvent::Removed(r) => {
                    self.forget(&r.id);
                    self.remove_bench_item(&id, &r.id);
                }
            }
        }
        if ended {
            self.bench.events = None;
            reload = true;
        }
        if reload {
            self.load_bench_entries(&id, cx);
            self.load_bench_loops(&id, cx);
            self.refresh_benches(cx);
        }
        let first = self.bench.sub_for.as_deref() != Some(id.as_str());
        if self.bench.events.is_none()
            && self.bench.subscribing.is_none()
            && (first || tick.is_multiple_of(20))
        {
            self.subscribe_bench(id, cx);
        }
        changed
    }

    fn subscribe_bench(&mut self, id: String, cx: &mut Context<Self>) {
        self.bench.subscribing = Some(id.clone());
        self.bench.sub_for = Some(id.clone());
        let a = id.clone();
        self.fetch(
            cx,
            move |api| api.bench_events(&a),
            move |this, r, _| {
                this.bench.subscribing.take_if(|s| s == &id);
                if let Ok(sub) = r
                    && route_bench(&this.route) == Some(id.as_str())
                {
                    this.bench.events = Some((id, sub));
                }
            },
        );
    }
}
