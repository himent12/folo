//! Loading: the list, the catalog, a benchmark's entries and loops, one reload at a time, and results.

use std::collections::HashMap;

use folo_ui::Context;

use super::merge::{merge_snapshot, upsert_entry, upsert_loop};
use super::state::{BenchState, BenchTab, Reload};
use crate::api::*;
use crate::app::{FoloApp, Route};
use crate::store::Load;

/// A benchmark route's benchmark id, if the route is one.
pub fn route_bench(route: &Route) -> Option<&str> {
    match route {
        Route::Bench(id) | Route::BenchEntry(id, _) | Route::BenchCompare(id) => Some(id),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_map_reload<T: Clone>(
    map: &mut HashMap<String, Load<Vec<T>>>,
    early: &mut HashMap<String, Vec<T>>,
    bench: String,
    result: ApiResult<Vec<T>>,
    since: u64,
    touched: &HashMap<String, u64>,
    removed: &HashMap<String, u64>,
    id: impl Fn(&T) -> &str,
    ended: impl Fn(&T) -> bool,
    place: impl Fn(&mut Vec<T>, T),
) -> bool {
    match result {
        Ok(fresh) => {
            let current =
                map.get(&bench).and_then(|l| l.ready()).or_else(|| early.get(&bench)).map(Vec::as_slice);
            let (list, differs) = merge_snapshot(current, fresh, since, touched, removed, id, ended, place);
            early.remove(&bench);
            map.insert(bench, Load::Ready(list));
            differs
        }
        Err(e) => {
            if map.get(&bench).is_none_or(|l| l.ready().is_none()) {
                map.insert(bench, Load::Failed(e));
            }
            false
        }
    }
}

impl FoloApp {
    pub(super) fn bench_by_id(&self, id: &str) -> Option<&Bench> {
        self.bench.list.ready()?.iter().find(|b| b.id == id)
    }

    pub(super) fn has_bench_entry(&self, bench: &str, id: &str) -> bool {
        self.bench.entries.get(bench).and_then(|l| l.ready()).is_some_and(|l| l.iter().any(|x| x.id == id))
    }

    pub(super) fn has_bench_loop(&self, bench: &str, id: &str) -> bool {
        self.bench.loops.get(bench).and_then(|l| l.ready()).is_some_and(|l| l.iter().any(|x| x.id == id))
    }

    /// The server has the `/api/bench` endpoints.
    pub fn bench_on(&self) -> bool {
        self.store.features.iter().any(|f| f == FEATURE_VISION_BENCH)
    }

    /// The server is known not to have them (its system info is in and doesn't list the feature).
    pub fn bench_unsupported(&self) -> bool {
        self.store.system.ready().is_some() && !self.bench_on()
    }

    /// Why benchmark capability discovery failed before `/api/bench` could be requested.
    pub fn bench_blocked_error(&self) -> Option<&ApiError> {
        (!self.bench_on() && !self.bench_unsupported()).then(|| self.store.system.error()).flatten()
    }

    /// True while benchmark capability discovery (`/api/system`) has not settled yet.
    pub fn bench_discovering(&self) -> bool {
        !self.bench_on() && !self.bench_unsupported() && self.store.system.error().is_none()
    }

    /// Loads the benchmark list and the catalog, once each.
    pub fn ensure_benches(&mut self, cx: &mut Context<Self>) {
        if !self.bench_on() {
            return;
        }
        if self.bench.list.needs_fetch() {
            self.bench.list = Load::Loading;
            self.refresh_benches(cx);
        }
        if self.bench.catalog.needs_fetch() {
            self.bench.catalog = Load::Loading;
            self.fetch(cx, |api| api.bench_catalog(), |this, r, _| this.bench.catalog = r.into());
        }
        self.ensure_agents(cx);
    }

    /// Loads a benchmark's entries and loops, once each.
    pub fn ensure_bench(&mut self, id: &str, cx: &mut Context<Self>) {
        self.ensure_benches(cx);
        if !self.bench_on() {
            return;
        }
        if self.bench.entries.get(id).is_none_or(|l| l.needs_fetch()) {
            self.bench.entries.insert(id.to_string(), Load::Loading);
            self.load_bench_entries(id, cx);
        }
        if self.bench.loops.get(id).is_none_or(|l| l.needs_fetch()) {
            self.bench.loops.insert(id.to_string(), Load::Loading);
            self.load_bench_loops(id, cx);
        }
    }

    fn retry_bench_map(&mut self, id: &str, what: Reload, cx: &mut Context<Self>) {
        if !self.bench_on() {
            return;
        }
        match what {
            Reload::Entries => {
                self.bench.entries.insert(id.to_string(), Load::Loading);
            }
            Reload::Loops => {
                self.bench.loops.insert(id.to_string(), Load::Loading);
            }
            Reload::List => {}
        }
        self.reload(id, what, cx);
        cx.notify();
    }

    /// (Re)loads a benchmark's leaderboard, merged with what the stream said meanwhile.
    pub fn load_bench_entries(&mut self, id: &str, cx: &mut Context<Self>) {
        self.reload(id, Reload::Entries, cx);
    }

    /// Retries a failed benchmark leaderboard load.
    pub fn retry_bench_entries(&mut self, id: &str, cx: &mut Context<Self>) {
        self.retry_bench_map(id, Reload::Entries, cx);
    }

    /// (Re)loads a benchmark's loops, merged with what the stream said meanwhile.
    pub fn load_bench_loops(&mut self, id: &str, cx: &mut Context<Self>) {
        self.reload(id, Reload::Loops, cx);
    }

    /// Retries a failed benchmark loops load.
    pub fn retry_bench_loops(&mut self, id: &str, cx: &mut Context<Self>) {
        self.retry_bench_map(id, Reload::Loops, cx);
    }

    /// Reloads the benchmark list in place (no loading state once it has one).
    pub fn refresh_benches(&mut self, cx: &mut Context<Self>) {
        self.reload("", Reload::List, cx);
    }

    fn reload(&mut self, bench: &str, what: Reload, cx: &mut Context<Self>) {
        let key = (bench.to_string(), what);
        if let Some(again) = self.bench.reloading.get_mut(&key) {
            *again = true;
            return;
        }
        self.bench.reloading.insert(key.clone(), false);
        let since = self.bench.ev_seq;
        let b = bench.to_string();
        let finish = move |this: &mut Self, differs: bool, cx: &mut Context<Self>| {
            if this.bench.reloading.remove(&key).unwrap_or(false) || differs {
                this.reload(&key.0, key.1, cx);
            }
        };
        match what {
            Reload::Entries => {
                let b_req = b.clone();
                self.fetch(
                    cx,
                    move |api| api.bench_entries(&b_req),
                    move |this, r, cx| {
                        let s = &mut this.bench;
                        let differs = apply_map_reload(
                            &mut s.entries,
                            &mut s.early_entries,
                            b,
                            r,
                            since,
                            &s.touched,
                            &s.removed,
                            |e: &BenchEntry| e.id.as_str(),
                            |e| !e.status.is_active(),
                            upsert_entry,
                        );
                        finish(this, differs, cx);
                    },
                );
            }
            Reload::Loops => {
                let b_req = b.clone();
                self.fetch(
                    cx,
                    move |api| api.bench_loops(&b_req),
                    move |this, r, cx| {
                        let s = &mut this.bench;
                        apply_map_reload(
                            &mut s.loops,
                            &mut s.early_loops,
                            b,
                            r,
                            since,
                            &s.touched,
                            &s.removed,
                            |l: &BenchLoop| l.id.as_str(),
                            |l| !l.status.is_active(),
                            upsert_loop,
                        );
                        finish(this, false, cx);
                    },
                );
            }
            Reload::List => self.fetch(
                cx,
                |api| api.benches(),
                move |this, r, cx| {
                    match r {
                        Ok(fresh) => {
                            let s = &this.bench;
                            let (list, _) = merge_snapshot(
                                s.list.ready().map(Vec::as_slice).or(Some(s.early_list.as_slice())),
                                fresh,
                                since,
                                &s.touched,
                                &s.removed,
                                |b: &Bench| b.id.as_str(),
                                |_| false,
                                |l, b| l.insert(0, b),
                            );
                            this.bench.early_list.clear();
                            this.bench.list = Load::Ready(list);
                        }
                        Err(e) if this.bench.list.ready().is_none() => this.bench.list = Load::Failed(e),
                        Err(_) => {}
                    }
                    finish(this, false, cx);
                },
            ),
        }
    }

    pub(super) fn forget(&mut self, id: &str) {
        self.touch(id);
        self.bench.removed.insert(id.to_string(), self.bench.ev_seq);
    }

    pub(super) fn touch(&mut self, id: &str) {
        self.bench.ev_seq += 1;
        self.bench.touched.insert(id.to_string(), self.bench.ev_seq);
    }

    pub(super) fn remove_bench_item(&mut self, bench: &str, item_id: &str) {
        if let Some(list) = self.bench.entries.get_mut(bench).and_then(|l| l.ready_mut()) {
            list.retain(|x| x.id != item_id);
        }
        if let Some(list) = self.bench.loops.get_mut(bench).and_then(|l| l.ready_mut()) {
            list.retain(|x| x.id != item_id);
        }
        if let Some(cmp) = self.bench.compare.get_mut(bench) {
            cmp.retain(|x| x != item_id);
        }
    }

    /// Loads a finished entry's full result, once.
    pub fn ensure_bench_result(&mut self, bench: &str, entry: &str, cx: &mut Context<Self>) {
        let key = (bench.to_string(), entry.to_string());
        if self.bench.results.get(&key).is_some_and(|l| !l.needs_fetch()) {
            return;
        }
        self.bench.results.insert(key.clone(), Load::Loading);
        let (b, e) = key.clone();
        self.fetch(
            cx,
            move |api| api.bench_result(&b, &e),
            move |this, r, _| {
                this.bench.results.insert(key, r.into());
            },
        );
    }

    /// Retries a failed benchmark entry result load.
    pub fn retry_bench_result(&mut self, bench: &str, entry: &str, cx: &mut Context<Self>) {
        self.bench.results.remove(&(bench.to_string(), entry.to_string()));
        self.ensure_bench_result(bench, entry, cx);
        cx.notify();
    }

    /// Forgets everything benchmark (a new data source, or Retry).
    pub fn clear_bench(&mut self) {
        let (tab, form_seq, entry_image_order) =
            (self.bench.tab, self.bench.form_seq, self.bench.entry_image_order);
        let image_sort = entry_image_order.server_sort();
        self.bench = BenchState { tab, form_seq, image_sort, entry_image_order, ..BenchState::default() };
    }

    /// Resets page-scoped benchmark state when navigating between routes.
    pub fn after_bench_navigate(&mut self) {
        self.bench.confirm_delete = None;
        let open_bench = route_bench(&self.route).map(str::to_string);
        self.bench.events.take_if(|(id, _)| Some(id.as_str()) != open_bench.as_deref());
        if open_bench.is_none() {
            self.bench.sub_for = None;
        }
        self.bench.design.take_if(|f| open_bench.as_deref() != Some(f.bench.as_str()));
        if !matches!(self.route, Route::Bench(_)) {
            self.bench.new_loop = None;
        }
        self.bench.external.take_if(|f| !matches!(&self.route, Route::Bench(id) if id == &f.bench));
        if !matches!(self.route, Route::BenchCompare(_)) {
            self.bench.compare_all_classes = false;
        }
        self.bench
            .selected_entry_image
            .take_if(|(b, e, _)| self.route != Route::BenchEntry(b.clone(), e.clone()));
        self.bench.entry_image_reveal = None;
        self.bench.entry_grid_min_h = None;
        match &self.route {
            Route::Benches => self.bench.list_stale = true,
            Route::Bench(_) => self.bench.tab = BenchTab::Leaderboard,
            _ => {}
        }
        match open_bench {
            Some(id) if self.bench.sort_bench.as_deref() != Some(id.as_str()) => {
                self.bench.leaderboard_sort = None;
                self.bench.sort_bench = Some(id);
            }
            None => {
                self.bench.leaderboard_sort = None;
                self.bench.sort_bench = None;
            }
            _ => {}
        }
    }
}
