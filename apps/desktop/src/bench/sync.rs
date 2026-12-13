//! Benchmark loading, snapshot merging, SSE event streaming, paged images, and thumbnail caching.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::TryRecvError;

use folo_ui::Context;

use super::{BenchState, BenchTab, ENTRY_IMAGES_PAGE, EntryImages, Reload};
use crate::api::*;
use crate::app::{FoloApp, Route};
use crate::store::{ImgKey, ImgKind, ImgSlot, Load};
use crate::ui::Tone;

/// A benchmark route's benchmark id, if the route is one.
pub fn route_bench(route: &Route) -> Option<&str> {
    match route {
        Route::Bench(id) | Route::BenchEntry(id, _) | Route::BenchCompare(id) => Some(id),
        _ => None,
    }
}

/// The severity a condition is previewed at: the middle of the ones the plan runs.
pub fn preview_severity(severities: &[u8]) -> u8 {
    let mut s = severities.to_vec();
    s.sort_unstable();
    s.get(s.len() / 2).copied().unwrap_or(3)
}

/// Image cache key for a benchmark image: one "dataset" per benchmark, condition in the image key.
pub fn bench_img_key(bench: &str, image: &str, condition: Option<(&str, u8)>) -> (String, String) {
    let img = condition.map_or_else(|| image.to_string(), |(c, s)| format!("{image}@{c}:{s}"));
    (format!("bench:{bench}"), img)
}

fn bench_thumb_key(bench: &str, image: &str, condition: Option<(&str, u8)>) -> ImgKey {
    let (dataset, image) = bench_img_key(bench, image, condition);
    ImgKey { dataset, image, kind: ImgKind::Thumb }
}

/// Installs a reloaded list over the one on screen, preserving newer stream updates/removals while
/// letting final end-states win. Returns `(list, differs_in_order)`.
#[allow(clippy::too_many_arguments)]
pub fn merge_snapshot<T: Clone>(
    current: Option<&[T]>,
    fresh: Vec<T>,
    since: u64,
    touched: &HashMap<String, u64>,
    removed: &HashMap<String, u64>,
    id: impl Fn(&T) -> &str,
    ended: impl Fn(&T) -> bool,
    place: impl Fn(&mut Vec<T>, T),
) -> (Vec<T>, bool) {
    let newer = |i: &str| touched.get(i).is_some_and(|&s| s > since);
    let gone = |i: &str| removed.get(i).is_some_and(|&s| s > since);
    let (mut differs, mut out) = (false, Vec::with_capacity(fresh.len()));
    for f in fresh {
        if gone(id(&f)) {
            continue;
        }
        match current.and_then(|c| c.iter().find(|x| id(x) == id(&f))) {
            Some(c) if newer(id(&f)) && !(ended(&f) && !ended(c)) => {
                differs |= ended(c) != ended(&f);
                out.push(c.clone());
            }
            _ => out.push(f),
        }
    }
    for c in current.into_iter().flatten() {
        if newer(id(c)) && !gone(id(c)) && !out.iter().any(|o| id(o) == id(c)) {
            differs |= ended(c);
            place(&mut out, c.clone());
        }
    }
    (out, differs)
}

fn upsert_active<T>(
    list: &mut Vec<T>,
    item: T,
    id: impl Fn(&T) -> &str,
    active: impl Fn(&T) -> bool,
    insert_at: impl Fn(&[T]) -> usize,
) {
    match list.iter_mut().find(|x| id(x) == id(&item)) {
        Some(old) if !active(old) && active(&item) => {}
        Some(old) => *old = item,
        None => list.insert(insert_at(list), item),
    }
}

/// Inserts `e` first among unfinished entries, or replaces its old version in place.
pub fn upsert_entry(list: &mut Vec<BenchEntry>, e: BenchEntry) {
    upsert_active(
        list,
        e,
        |x| x.id.as_str(),
        |x| x.status.is_active(),
        |l| l.iter().position(|x| x.status != BenchEntryStatus::Done).unwrap_or(l.len()),
    );
}

/// Inserts `l` first (newest first), or replaces its old version in place.
pub fn upsert_loop(list: &mut Vec<BenchLoop>, l: BenchLoop) {
    upsert_active(list, l, |x| x.id.as_str(), |x| x.status.is_active(), |_| 0);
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

fn ready_or_early<'a, T>(
    map: &'a mut HashMap<String, Load<Vec<T>>>,
    early: &'a mut HashMap<String, Vec<T>>,
    id: &str,
) -> &'a mut Vec<T> {
    map.get_mut(id).and_then(|l| l.ready_mut()).unwrap_or_else(|| early.entry(id.to_string()).or_default())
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
            Reload::Entries => _ = self.bench.entries.insert(id.to_string(), Load::Loading),
            Reload::Loops => _ = self.bench.loops.insert(id.to_string(), Load::Loading),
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
        let (since, b, b_req) = (self.bench.ev_seq, bench.to_string(), bench.to_string());
        let finish = move |this: &mut Self, differs: bool, failed: bool, cx: &mut Context<Self>| {
            if failed {
                this.bench.refresh_failures.insert(key.clone());
            } else {
                this.bench.refresh_failures.remove(&key);
            }
            if this.bench.reloading.remove(&key).unwrap_or(false) || differs {
                this.reload(&key.0, key.1, cx);
            }
        };
        match what {
            Reload::Entries => self.fetch(
                cx,
                move |api| api.bench_entries(&b_req),
                move |this, r, cx| {
                    let failed = r.is_err();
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
                    finish(this, differs, failed, cx);
                },
            ),
            Reload::Loops => self.fetch(
                cx,
                move |api| api.bench_loops(&b_req),
                move |this, r, cx| {
                    let failed = r.is_err();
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
                    finish(this, false, failed, cx);
                },
            ),
            Reload::List => self.fetch(
                cx,
                |api| api.benches(),
                move |this, r, cx| {
                    let failed = r.is_err();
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
                    finish(this, false, failed, cx);
                },
            ),
        }
    }

    pub(super) fn forget(&mut self, id: &str) {
        self.touch(id);
        self.bench.removed.insert(id.to_string(), self.bench.ev_seq);
        self.bench.refresh_failures.retain(|(b, _)| b != id);
    }

    pub(super) fn touch(&mut self, id: &str) {
        self.bench.ev_seq += 1;
        self.bench.touched.insert(id.to_string(), self.bench.ev_seq);
    }

    pub(super) fn remove_bench_item(&mut self, bench: &str, item_id: &str) {
        if let Some(l) = self.bench.entries.get_mut(bench).and_then(|l| l.ready_mut()) {
            l.retain(|x| x.id != item_id);
        }
        if let Some(l) = self.bench.loops.get_mut(bench).and_then(|l| l.ready_mut()) {
            l.retain(|x| x.id != item_id);
        }
        if let Some(c) = self.bench.compare.get_mut(bench) {
            c.retain(|x| x != item_id);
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
            move |this, r, _| _ = this.bench.results.insert(key, r.into()),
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
        self.bench = BenchState {
            tab,
            form_seq,
            image_sort: entry_image_order.server_sort(),
            entry_image_order,
            ..BenchState::default()
        };
    }

    /// Resets page-scoped benchmark state when navigating between routes.
    pub fn after_bench_navigate(&mut self) {
        let open = route_bench(&self.route).map(str::to_string);
        let b = &mut self.bench;
        b.confirm_delete = None;
        b.events.take_if(|(id, _)| Some(id.as_str()) != open.as_deref());
        b.design.take_if(|f| open.as_deref() != Some(f.bench.as_str()));
        b.external.take_if(|f| !matches!(&self.route, Route::Bench(id) if id == &f.bench));
        b.selected_entry_image.take_if(|(bi, ei, _)| self.route != Route::BenchEntry(bi.clone(), ei.clone()));
        b.entry_image_reveal = None;
        b.entry_grid_min_h = None;
        if open.is_none() {
            b.sub_for = None;
        }
        if !matches!(self.route, Route::Bench(_)) {
            b.new_loop = None;
        }
        if !matches!(self.route, Route::BenchCompare(_)) {
            b.compare_all_classes = false;
        }
        match &self.route {
            Route::Benches => b.list_stale = true,
            Route::Bench(_) => b.tab = BenchTab::Leaderboard,
            _ => {}
        }
        if open.is_none() || b.sort_bench != open {
            b.leaderboard_sort = None;
            b.sort_bench = open;
        }
    }

    /// Called from the app's 100 ms pump: applies the open benchmark's events, keeps its stream open
    /// while a benchmark page shows and closes it when none does.
    pub fn bench_pump(&mut self, tick: u64, cx: &mut Context<Self>) -> bool {
        let open = self.bench_on().then(|| route_bench(&self.route).map(str::to_string)).flatten();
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
                    reload |= finished && known != Some(false);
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
                    upsert_entry(
                        ready_or_early(&mut self.bench.entries, &mut self.bench.early_entries, &id),
                        *e,
                    );
                }
                BenchEvent::Loop(l) => {
                    self.touch(&l.id);
                    upsert_loop(ready_or_early(&mut self.bench.loops, &mut self.bench.early_loops, &id), *l);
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

    /// An entry's first page of images in the chosen order (again when the order changes).
    pub fn ensure_entry_images(&mut self, bench: &str, entry: &str, cx: &mut Context<Self>) {
        let (key, sort) = ((bench.to_string(), entry.to_string()), self.bench.image_sort);
        if self.bench.entry_images.get(&key).is_some_and(|x| x.sort == sort && !x.page.needs_fetch()) {
            return;
        }
        self.bench.form_seq += 1;
        let seq = self.bench.form_seq;
        self.bench.entry_images.insert(
            key.clone(),
            EntryImages { sort, page: Load::Loading, more: false, more_error: None, seq },
        );
        let (b, e) = key.clone();
        self.fetch(
            cx,
            move |api| api.bench_entry_images(&b, &e, sort.as_str(), 0, ENTRY_IMAGES_PAGE),
            move |this, r, _| {
                if let Some(x) = this.bench.entry_images.get_mut(&key).filter(|x| x.seq == seq) {
                    x.page = r.into();
                }
            },
        );
    }

    /// Retries a failed entry images page load.
    pub fn retry_entry_images(&mut self, bench: &str, entry: &str, cx: &mut Context<Self>) {
        self.bench.entry_images.remove(&(bench.to_string(), entry.to_string()));
        self.ensure_entry_images(bench, entry, cx);
        cx.notify();
    }

    /// The next page of an entry's images, after the ones there are.
    pub fn more_entry_images(&mut self, bench: &str, entry: &str, cx: &mut Context<Self>) {
        let key = (bench.to_string(), entry.to_string());
        let Some(x) = self.bench.entry_images.get_mut(&key) else { return };
        let Some(page) = x.page.ready() else { return };
        let offset = page.images.len() as u32;
        if x.more || u64::from(offset) >= page.total {
            return;
        }
        x.more = true;
        x.more_error = None;
        let ((sort, seq), (b, e)) = ((x.sort, x.seq), key.clone());
        self.fetch(
            cx,
            move |api| api.bench_entry_images(&b, &e, sort.as_str(), offset, ENTRY_IMAGES_PAGE),
            move |this, r, _| {
                let Some(x) = this.bench.entry_images.get_mut(&key).filter(|x| x.seq == seq) else { return };
                x.more = false;
                match (r, x.page.ready_mut()) {
                    (Ok(next), Some(page)) if page.images.len() as u32 == offset => {
                        page.images.extend(next.images);
                        page.total = next.total;
                    }
                    (Err(e), _) => x.more_error = Some(e),
                    _ => {}
                }
            },
        );
    }

    /// A benchmark's first image, the one the Plan tab shows under each condition.
    pub fn ensure_previews(&mut self, bench: &str, cx: &mut Context<Self>) {
        if self.bench.previews.get(bench).is_some_and(|l| !l.needs_fetch()) {
            return;
        }
        self.bench.previews.insert(bench.to_string(), Load::Loading);
        let (a, b) = (bench.to_string(), bench.to_string());
        self.fetch(
            cx,
            move |api| api.bench_images(&a, 0, 1, None),
            move |this, r, _| _ = this.bench.previews.insert(b, r.into()),
        );
    }

    /// A benchmark image thumbnail, decoded and cached with the app's other images; `None` until ready.
    pub fn bench_image(
        &mut self,
        bench: &str,
        image: &str,
        condition: Option<(&str, u8)>,
        cx: &mut Context<Self>,
    ) -> Option<Arc<folo_ui::RenderImage>> {
        let key = bench_thumb_key(bench, image, condition);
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
        let (b, i, c) = (bench.to_string(), image.to_string(), condition.map(|(c, s)| (c.to_string(), s)));
        self.load_cached_image(
            key,
            move |api| api.bench_image(&b, &i, c.as_ref().map(|(c, s)| (c.as_str(), *s)), Some(320)),
            cx,
        );
        None
    }

    /// Whether a benchmark image's thumbnail failed to load.
    pub fn bench_image_failed(&self, bench: &str, image: &str, condition: Option<(&str, u8)>) -> bool {
        self.store.images_px.failed(&bench_thumb_key(bench, image, condition))
    }

    /// Retry by hand: the benchmark image's thumbnail is asked for again.
    pub fn retry_bench_image(
        &mut self,
        bench: &str,
        image: &str,
        condition: Option<(&str, u8)>,
        cx: &mut Context<Self>,
    ) {
        self.store.images_px.retry(&bench_thumb_key(bench, image, condition));
        cx.notify();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &str, status: BenchEntryStatus) -> BenchEntry {
        BenchEntry {
            id: id.into(),
            bench_id: "bn_1".into(),
            name: id.into(),
            contestant: BenchContestant::External,
            status,
            created: "2026-11-10T00:00:00.000Z".into(),
            finished: None,
            progress: BenchProgress::default(),
            images: 10,
            conditions: true,
            scored: true,
            fingerprint: "f".into(),
            missing_classes: vec![],
            score: None,
            map50_95: None,
            ci95: None,
            conditions_run: 0,
            speed: None,
            usage: None,
            error: None,
            hint: None,
        }
    }

    #[test]
    fn snapshot_merge_upserts_and_previews() {
        use BenchEntryStatus::*;
        let merge = |cur: &[BenchEntry], fresh, since, touched: &[(&str, u64)], removed: &[(&str, u64)]| {
            let map =
                |v: &[(&str, u64)]| v.iter().map(|(k, s)| (k.to_string(), *s)).collect::<HashMap<_, _>>();
            merge_snapshot(
                Some(cur),
                fresh,
                since,
                &map(touched),
                &map(removed),
                |e: &BenchEntry| e.id.as_str(),
                |e| !e.status.is_active(),
                upsert_entry,
            )
        };
        let (l, ag) = merge(
            &[entry("a", Done), entry("b", Done)],
            vec![entry("a", Done), entry("b", Running)],
            3,
            &[("b", 4)],
            &[],
        );
        assert_eq!((l[1].status, ag), (Done, true));
        let mut ahead = entry("c", Running);
        ahead.progress.done = 9;
        let (l, ag) = merge(&[ahead], vec![entry("c", Running)], 3, &[("c", 5)], &[]);
        assert_eq!((l[0].progress.done, ag), (9, false));
        let (l, _) = merge(&[entry("d", Running)], vec![entry("d", Failed)], 3, &[("d", 4)], &[]);
        assert_eq!(l[0].status, Failed);
        let (l, _) = merge(
            &[entry("e", Queued)],
            vec![entry("a", Done), entry("gone", Done)],
            3,
            &[("e", 6), ("gone", 5)],
            &[("gone", 5)],
        );
        assert_eq!(l.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(), ["a", "e"]);
        let (l, ag) = merge(&[entry("x", Running)], vec![entry("y", Done)], 9, &[("x", 4)], &[]);
        assert_eq!((l.len(), l[0].id.as_str(), ag), (1, "y", false));

        let mut list = vec![entry("a", Done)];
        upsert_entry(&mut list, entry("a", Running));
        assert_eq!(list[0].status, Done);
        let mut list = vec![entry("a", Done), entry("b", Done), entry("c", Failed)];
        upsert_entry(&mut list, entry("d", Queued));
        assert_eq!(list.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(), ["a", "b", "d", "c"]);
        upsert_entry(&mut list, entry("d", Running));
        assert_eq!((list[2].status, list.len()), (Running, 4));

        assert_eq!(
            (preview_severity(&[5, 1, 3]), preview_severity(&[2, 4]), preview_severity(&[])),
            (3, 4, 3)
        );
        let (plain, hazy) =
            (bench_img_key("bn_1", "img_7", None), bench_img_key("bn_1", "img_7", Some(("haze", 3))));
        assert_eq!(plain, ("bench:bn_1".to_string(), "img_7".to_string()));
        assert_ne!(plain, hazy);
        assert_ne!(hazy, bench_img_key("bn_1", "img_7", Some(("haze", 4))));
    }
}
