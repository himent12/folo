//! Page navigation: `navigate`, `back`, `forward`, parent route resolution, and modal guards.

use folo_ui::{Context, Window, px};

use crate::store::*;
use crate::ui::Tone;

use super::{FoloApp, RunFilter, set_input};

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Route {
    Overview,
    Datasets,
    Dataset(String),
    Runs,
    Run(String),
    RunCompare,
    Models,
    Model(String),
    ModelCompare,
    Benches,
    Bench(String),
    BenchEntry(String, String),
    BenchCompare(String),
    Playground,
    LabelJobs,
    LabelJob(String),
    Settings,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Section {
    Overview,
    Datasets,
    Runs,
    Models,
    Benchmarks,
    Playground,
    Labeling,
    Settings,
}

impl Section {
    /// Focus handle / element id of this section's sidebar navigation item.
    pub(super) fn nav_id(self) -> &'static str {
        match self {
            Section::Overview => "nav-Overview",
            Section::Datasets => "nav-Datasets",
            Section::Runs => "nav-Runs",
            Section::Models => "nav-Models",
            Section::Benchmarks => "nav-Benchmarks",
            Section::Playground => "nav-Playground",
            Section::Labeling => "nav-Labeling",
            Section::Settings => "nav-Settings",
        }
    }
}

impl Route {
    /// Parses a CLI/URL route string (`overview`, `dataset:ID`, `bench-entry:ID/ENTRY`, etc.).
    pub fn parse(s: &str) -> Option<Route> {
        let ok = |v: &str| !v.trim().is_empty();
        let (kind, id) = s.split_once(':').map_or((s, None), |(k, i)| (k, Some(i)));
        Some(match (kind, id) {
            ("overview", None) => Route::Overview,
            ("datasets", None) => Route::Datasets,
            ("dataset", Some(id)) if ok(id) => Route::Dataset(id.to_string()),
            ("runs", None) => Route::Runs,
            ("run", Some(id)) if ok(id) => Route::Run(id.to_string()),
            ("runs-compare" | "run-compare", None) => Route::RunCompare,
            ("models", None) => Route::Models,
            ("model", Some(id)) if ok(id) => Route::Model(id.to_string()),
            ("models-compare" | "model-compare", None) => Route::ModelCompare,
            ("benchmarks" | "benches", None) => Route::Benches,
            ("bench", Some(id)) if ok(id) => Route::Bench(id.to_string()),
            ("bench-entry", Some(id)) => {
                let (b, e) = id.split_once('/')?;
                if !ok(b) || !ok(e) || e.contains('/') {
                    return None;
                }
                Route::BenchEntry(b.to_string(), e.to_string())
            }
            ("bench-compare", Some(id)) if ok(id) => Route::BenchCompare(id.to_string()),
            ("playground", None) => Route::Playground,
            ("labeling" | "label", None) => Route::LabelJobs,
            ("label", Some(id)) if ok(id) => Route::LabelJob(id.to_string()),
            ("settings", None) => Route::Settings,
            _ => return None,
        })
    }

    pub fn section(&self) -> Section {
        match self {
            Route::Overview => Section::Overview,
            Route::Datasets | Route::Dataset(_) => Section::Datasets,
            Route::Runs | Route::Run(_) | Route::RunCompare => Section::Runs,
            Route::Models | Route::Model(_) | Route::ModelCompare => Section::Models,
            Route::Benches | Route::Bench(_) | Route::BenchEntry(..) | Route::BenchCompare(_) => {
                Section::Benchmarks
            }
            Route::Playground => Section::Playground,
            Route::LabelJobs | Route::LabelJob(_) => Section::Labeling,
            Route::Settings => Section::Settings,
        }
    }
}

/// Returns `(name, list_route)` if `route` targets an item recorded in `deleted`.
pub(super) fn deleted_route(deleted: &super::deleted::Deleted, route: &Route) -> Option<(String, Route)> {
    let (id, list) = match route {
        Route::Run(id) => (id, Route::Runs),
        Route::Model(id) => (id, Route::Models),
        Route::Dataset(id) => (id, Route::Datasets),
        _ => return None,
    };
    deleted.get(id).map(|name| (name.clone(), list))
}

pub(super) fn gone_title(name: &str, route: &Route) -> String {
    match route {
        Route::Dataset(_) => format!("{name} was removed"),
        _ => format!("{name} was deleted"),
    }
}

fn push_history(stack: &mut Vec<Route>, route: Route) {
    stack.push(route);
    if stack.len() > 50 {
        stack.remove(0);
    }
}

impl FoloApp {
    /// Resets the Runs list filters and search query to `filter`.
    pub(super) fn reset_run_filters(&mut self, filter: RunFilter, cx: &mut Context<Self>) {
        self.run_filter = filter;
        self.run_family_filter = None;
        self.run_arch_filter = None;
        let search = self.run_search.clone();
        set_input(&search, "", cx);
    }

    pub fn navigate(&mut self, route: Route, window: &mut Window, cx: &mut Context<Self>) {
        let route = match deleted_route(&self.deleted, &route) {
            Some((name, list)) => {
                self.toast(Tone::Neutral, gone_title(&name, &route), None, cx);
                list
            }
            None => route,
        };
        if matches!(route, Route::Model(_)) {
            self.cm_cell = None;
        }
        if route == self.route {
            return;
        }
        if self.label_route_has_renderable_dirty_draft() {
            self.label.editor.pending_switch = Some(crate::label::PendingImageSwitch::Navigate(route));
            return cx.notify();
        }
        let prev = std::mem::replace(&mut self.route, route);
        if self.route == Route::Runs && !matches!(prev, Route::Run(_) | Route::RunCompare) {
            self.reset_run_filters(RunFilter::All, cx);
        }
        push_history(&mut self.history, prev);
        self.forward_history.clear();
        self.after_navigate(window, cx);
    }

    fn route_gone(&self, route: &Route) -> bool {
        if deleted_route(&self.deleted, route).is_some() {
            return true;
        }
        match route {
            Route::Bench(id) | Route::BenchCompare(id) => self.bench.removed.contains_key(id),
            Route::BenchEntry(b, e) => {
                self.bench.removed.contains_key(b) || self.bench.removed.contains_key(e)
            }
            Route::LabelJob(id) => self.label.removed.contains(id),
            _ => false,
        }
    }

    fn step_history(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) -> bool {
        while let Some(r) = if forward { self.forward_history.pop() } else { self.history.pop() } {
            if r != self.route && !self.route_gone(&r) {
                let prev = std::mem::replace(&mut self.route, r);
                push_history(if forward { &mut self.history } else { &mut self.forward_history }, prev);
                self.after_navigate(window, cx);
                return true;
            }
        }
        false
    }

    pub fn back(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.label_route_has_renderable_dirty_draft() {
            self.label.editor.pending_switch = Some(crate::label::PendingImageSwitch::Back);
            return cx.notify();
        }
        if self.step_history(false, window, cx) {
            return;
        }
        if let Some(parent) = self.parent_route() {
            let target = if self.route_gone(&parent) { Route::Benches } else { parent };
            let prev = std::mem::replace(&mut self.route, target);
            push_history(&mut self.forward_history, prev);
            self.after_navigate(window, cx);
        }
    }

    /// Re-opens the page most recently left with [`Self::back`] (`Alt+→`).
    pub fn forward(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.label_route_has_renderable_dirty_draft()
            && self.forward_history.iter().any(|r| r != &self.route && !self.route_gone(r))
        {
            self.label.editor.pending_switch = Some(crate::label::PendingImageSwitch::Forward);
            return cx.notify();
        }
        self.step_history(true, window, cx);
    }

    pub fn parent_route(&self) -> Option<Route> {
        match &self.route {
            Route::Dataset(_) => Some(Route::Datasets),
            Route::Run(_) | Route::RunCompare => Some(Route::Runs),
            Route::Model(_) | Route::ModelCompare => Some(Route::Models),
            Route::Bench(_) => Some(Route::Benches),
            Route::BenchEntry(b, _) | Route::BenchCompare(b) => Some(Route::Bench(b.clone())),
            Route::LabelJob(_) => Some(Route::LabelJobs),
            _ => None,
        }
    }

    fn after_navigate(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.route == Route::Settings {
            if !self.throughput.is_loading() {
                self.throughput = Load::Idle;
            }
            self.reload_cloud();
        }
        self.after_bench_navigate();
        self.after_label_navigate();
        if self.route != Route::Playground {
            self.cancel_play_batch();
            self.play_batch.load_gen += 1;
        }
        if let Route::Dataset(id) = &self.route
            && self.ds_img_dataset.as_deref() != Some(id.as_str())
        {
            self.ds_img_dataset = Some(id.clone());
            self.ds_img_query.clear();
            set_input(&self.ds_img_search.clone(), "", cx);
            self.ds_img_sort = crate::screens::datasets::ImageSort::Default;
        }
        if matches!(self.route, Route::Overview | Route::Datasets | Route::Dataset(_)) {
            self.ds_recheck = self
                .store
                .dataset
                .iter()
                .filter(|(_, l)| !l.is_loading())
                .map(|(id, _)| id.clone())
                .collect();
        }
        self.page_scroll.set_offset(folo_ui::point(px(0.), px(0.)));
        self.ds_scroll_anchor = None;
        self.chart_hover = None;
        self.chart_hover_on = None;
        self.run_compare.hover = None;
        self.run_compare.hover_on = None;
        if self.route != Route::Runs {
            self.run_compare.select_mode = false;
        }
        self.close_menus();
        self.model_cli.onnx_head_o2m = false;
        self.model_cli.predict_int8_target = None;
        self.pr_pin = None;
        self.pr_focus = None;
        self.class_table_sort = None;
        self.palette = None;
        self.overlay_return = None;
        self.verify_focus = None;
        self.run_x_fit = None;
        self.sample_error_filter = crate::screens::runs::SampleErrorFilter::All;
        self.sample_sort = crate::screens::runs::SampleSort::Default;
        self.log_filter = super::LogFilter::All;
        set_input(&self.log_search.clone(), "", cx);
        if self.sample_epoch.take().is_some() {
            self.store.samples.clear();
            self.store.samples_stale.clear();
            self.store.samples_refreshing.clear();
            self.store.samples_refresh_error.clear();
            self.history_tickets.retain(|(_, what), _| *what != "samples");
        }
        window.focus(&self.root_focus);
        cx.notify();
    }

    /// True when any modal dialog or confirmation (excluding the image inspector) is open.
    pub(super) fn dialog_open(&self) -> bool {
        self.new_run.is_some()
            || self.synth.is_some()
            || self.confirm_stop.is_some()
            || self.confirm_delete.is_some()
            || self.confirm_close.is_some()
            || self.cloud.connect.is_some()
            || self.cloud.disconnect.is_some()
            || self.cloud.terminate.is_some()
    }

    /// True when a modal dialog, confirmation, or inspector blocks the page behind it.
    pub fn modal_open(&self) -> bool {
        self.dialog_open() || self.inspector.is_some()
    }

    pub(super) fn nav_shortcut(&mut self, route: Route, window: &mut Window, cx: &mut Context<Self>) {
        if !self.modal_open() {
            self.palette = None;
            self.navigate(route, window, cx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::tests::{drive, open};

    #[test]
    fn back_and_forward_round_trip_and_clear_on_new_navigation() {
        let (mut app, window) = open();
        drive(&mut app, window, |this, w, cx| {
            this.navigate(Route::Datasets, w, cx);
            this.navigate(Route::Runs, w, cx);
            this.navigate(Route::Models, w, cx);
            assert_eq!(this.route, Route::Models);
            assert!(this.forward_history.is_empty());

            this.back(w, cx);
            assert_eq!(this.route, Route::Runs);
            this.back(w, cx);
            assert_eq!(this.route, Route::Datasets);
            assert_eq!(this.forward_history, vec![Route::Models, Route::Runs]);

            this.forward(w, cx);
            assert_eq!(this.route, Route::Runs);
            this.forward(w, cx);
            assert_eq!(this.route, Route::Models);
            assert!(this.forward_history.is_empty());

            this.back(w, cx);
            assert_eq!(this.route, Route::Runs);
            assert_eq!(this.forward_history, vec![Route::Models]);
            this.navigate(Route::Settings, w, cx);
            assert_eq!(this.route, Route::Settings);
            assert!(this.forward_history.is_empty());

            this.forward(w, cx);
            assert_eq!(this.route, Route::Settings);

            this.navigate(Route::Bench("bn_gone".into()), w, cx);
            this.navigate(Route::BenchEntry("bn_ok".into(), "ent_gone".into()), w, cx);
            this.back(w, cx);
            this.back(w, cx);
            assert_eq!(this.route, Route::Settings);
            this.bench.removed.insert("bn_gone".into(), 1);
            this.bench.removed.insert("ent_gone".into(), 2);
            this.forward(w, cx);
            assert_eq!(this.route, Route::Settings);
            assert!(this.forward_history.is_empty());
        });
    }
}
