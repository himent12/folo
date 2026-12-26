//! Navigation, history, recently-deleted ring, keyboard focus management, and scroll-into-view reveals.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    App, Bounds, Context, Entity, FocusHandle, Focusable, InteractiveElement, ParentElement, Pixels,
    ScrollHandle, SharedString, StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::input::TextInput;
use crate::store::*;
use crate::theme::{Theme, size as tsize};
use crate::ui::Tone;

use super::{Action, FoloApp, RunFilter, set_input};

/// Maximum deletions retained in memory.
pub const KEEP: usize = 256;

/// Bounded FIFO map of recently deleted item ids to display names.
#[derive(Default)]
pub struct Deleted {
    names: HashMap<String, String>,
    order: VecDeque<String>,
}

impl Deleted {
    pub fn insert(&mut self, id: String, name: String) {
        if self.names.insert(id.clone(), name).is_some() {
            self.order.retain(|i| *i != id);
        }
        self.order.push_back(id);
        while self.order.len() > KEEP {
            if let Some(old) = self.order.pop_front() {
                self.names.remove(&old);
            }
        }
    }

    pub fn remove(&mut self, id: &str) {
        if self.names.remove(id).is_some() {
            self.order.retain(|i| i != id);
        }
    }

    pub fn get(&self, id: &str) -> Option<&String> {
        self.names.get(id)
    }
    pub fn clear(&mut self) {
        self.names.clear();
        self.order.clear();
    }
    #[cfg(test)]
    fn len(&self) -> usize {
        self.order.len()
    }
}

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
    World,
    Rl,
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
    World,
    Rl,
    Settings,
}

impl Section {
    pub(super) fn nav_id(self) -> &'static str {
        match self {
            Section::Overview => "nav-Overview",
            Section::Datasets => "nav-Datasets",
            Section::Runs => "nav-Runs",
            Section::Models => "nav-Models",
            Section::Benchmarks => "nav-Benchmarks",
            Section::Playground => "nav-Playground",
            Section::Labeling => "nav-Labeling",
            Section::World => "nav-World",
            Section::Rl => "nav-Rl",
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
            ("world", None) => Route::World,
            ("rl" | "/rl", None) => Route::Rl,
            ("settings", None) => Route::Settings,
            _ => return None,
        })
    }

    /// Canonical URL path for this route.
    #[cfg(test)]
    pub fn path(&self) -> String {
        match self {
            Route::Overview => "/".into(),
            Route::Datasets => "/datasets".into(),
            Route::Dataset(id) => format!("/datasets/{id}"),
            Route::Runs => "/runs".into(),
            Route::Run(id) => format!("/runs/{id}"),
            Route::RunCompare => "/runs/compare".into(),
            Route::Models => "/models".into(),
            Route::Model(id) => format!("/models/{id}"),
            Route::ModelCompare => "/models/compare".into(),
            Route::Benches => "/benchmarks".into(),
            Route::Bench(id) => format!("/benchmarks/{id}"),
            Route::BenchEntry(b, e) => format!("/benchmarks/{b}/entries/{e}"),
            Route::BenchCompare(b) => format!("/benchmarks/{b}/compare"),
            Route::Playground => "/playground".into(),
            Route::LabelJobs => "/labeling".into(),
            Route::LabelJob(id) => format!("/labeling/{id}"),
            Route::World => "/world".into(),
            Route::Rl => "/rl".into(),
            Route::Settings => "/settings".into(),
        }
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
            Route::World => Section::World,
            Route::Rl => Section::Rl,
            Route::Settings => Section::Settings,
        }
    }
}

pub(super) fn deleted_route(deleted: &Deleted, route: &Route) -> Option<(String, Route)> {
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

fn input_focused(input: &Entity<TextInput>, window: &Window, cx: &App) -> bool {
    input.read(cx).focus_handle(cx).is_focused(window)
}

type PressListener = Box<dyn Fn(&folo_ui::MouseDownEvent, &mut Window, &mut App)>;

impl FoloApp {
    pub(super) fn reset_run_filters(&mut self, filter: RunFilter, cx: &mut Context<Self>) {
        self.run_filter = filter;
        self.run_family_filter = None;
        self.run_arch_filter = None;
        set_input(&self.run_search.clone(), "", cx);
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
            self.cm_anchor = (0, 0);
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
        self.cloud.reveal_instance = None;
        if matches!(self.route, Route::Run(_)) && self.cloud.preemption.error().is_some() {
            self.cloud.preemption = Load::Idle;
        }
        self.reveal_shortcuts = false;
        if self.route == Route::Settings {
            if !self.throughput.is_loading() {
                self.throughput = Load::Idle;
            }
            self.reload_cloud();
        }
        self.model_compare.clear_reports();
        self.after_bench_navigate();
        self.after_label_navigate();
        self.after_world_navigate();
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
        (self.ds_scroll_anchor, self.chart_hover, self.chart_hover_on) = (None, None, None);
        (self.run_compare.hover, self.run_compare.hover_on) = (None, None);
        if self.route != Route::Runs {
            self.run_compare.select_mode = false;
        }
        self.close_menus();
        (self.model_cli.onnx_head_o2m, self.model_cli.predict_int8_target) = (false, None);
        (self.pr_pin, self.pr_focus, self.class_table_sort) = (None, None, None);
        (self.palette, self.overlay_return, self.verify_focus, self.run_x_fit) = (None, None, None, None);
        self.sample_error_filter = crate::screens::runs::SampleErrorFilter::All;
        self.sample_sort = crate::screens::runs::SampleSort::Default;
        self.sample_show_all = false;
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

    pub(super) fn dialog_open(&self) -> bool {
        self.new_run.is_some()
            || self.register.is_some()
            || self.synth.is_some()
            || self.confirm_stop.is_some()
            || self.confirm_delete.is_some()
            || self.confirm_close.is_some()
            || self.cloud.connect.is_some()
            || self.cloud.disconnect.is_some()
            || self.cloud.terminate.is_some()
    }

    pub fn modal_open(&self) -> bool {
        self.dialog_open() || self.inspector.is_some()
    }

    pub(super) fn nav_shortcut(&mut self, route: Route, window: &mut Window, cx: &mut Context<Self>) {
        if !self.modal_open() {
            self.palette = None;
            self.navigate(route, window, cx);
        }
    }

    /// Returns a stable focus handle for `key`; tab order follows paint order.
    pub fn fh(&self, key: impl Into<SharedString>, cx: &mut Context<Self>) -> FocusHandle {
        self.focus.borrow_mut().entry(key.into()).or_insert_with(|| cx.focus_handle().tab_stop(true)).clone()
    }

    pub fn passing_stop(&self, key: &str, shown: bool, cx: &mut Context<Self>) -> Option<FocusHandle> {
        if !shown && !self.focus.borrow().contains_key(key) {
            return None;
        }
        Some(self.fh(key.to_string(), cx).tab_stop(shown))
    }

    pub fn hint_keys(&self, keys: impl Into<SharedString>) {
        *self.key_hint.borrow_mut() = Some(keys.into());
    }
    pub fn ring(&self, fh: &FocusHandle, window: &Window) -> bool {
        self.kb && fh.is_focused(window)
    }
    pub fn focus_key(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.fh(key.to_string(), cx));
    }

    pub fn focus_key_and_reveal(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.kb = true;
        self.focus_key(key, window, cx);
        REVEAL
            .with(|r| *r.borrow_mut() = Some(vec![self.play_side_scroll.clone(), self.page_scroll.clone()]));
        cx.notify();
    }

    pub(super) fn bind_activate(
        &self,
        el: folo_ui::Stateful<folo_ui::Div>,
        key: impl Into<SharedString>,
        radius: f32,
        window: &Window,
        cx: &mut Context<Self>,
        action: Action,
    ) -> folo_ui::Stateful<folo_ui::Div> {
        let t = crate::theme::theme(cx);
        let fh = self.fh(key, cx);
        let ring = self.ring(&fh, window);
        let a2 = action.clone();
        el.track_focus(&fh)
            .on_click(cx.listener(move |this, ev: &folo_ui::ClickEvent, w, cx| {
                if !ev.is_keyboard() {
                    action(this, w, cx);
                }
            }))
            .on_key_down(cx.listener(move |this, ev: &folo_ui::KeyDownEvent, w, cx| {
                if matches!(ev.keystroke.key.as_str(), "enter" | "space") {
                    a2(this, w, cx);
                    cx.stop_propagation();
                }
            }))
            .when(ring, |d| d.child(focus_ring(&t, radius)))
    }

    pub(super) fn leave_kb(&self, cx: &mut Context<Self>) -> PressListener {
        Box::new(cx.listener(|this, _: &folo_ui::MouseDownEvent, _, cx| {
            if this.kb {
                this.kb = false;
                cx.notify();
            }
        }))
    }

    pub(crate) fn any_text_input_focused(&self, window: &Window, cx: &App) -> bool {
        let check = |i: &Entity<TextInput>| input_focused(i, window, cx);
        [
            &self.server_url,
            &self.ds_search,
            &self.ds_img_search,
            &self.run_search,
            &self.model_search,
            &self.bench_search,
            &self.label_search,
            &self.log_search,
            &self.play_profile_budget,
            &self.play_thresh_json,
            &self.play_thresh_filter,
            &self.rl_goal_input,
        ]
        .into_iter()
        .any(check)
            || self.palette.as_ref().is_some_and(|p| check(&p.input))
            || self.new_run.as_ref().is_some_and(|f| {
                [&f.name, &f.epochs_input, &f.lr_input, &f.close_input, &f.hours_input].into_iter().any(check)
            })
            || self.register.as_ref().is_some_and(|f| [&f.path, &f.name].into_iter().any(check))
            || self.synth.as_ref().is_some_and(|f| [&f.name, &f.images].into_iter().any(check))
            || self.cloud.connect.as_ref().is_some_and(|f| f.fields.iter().chain([&f.name]).any(check))
            || self
                .label
                .new_job
                .as_ref()
                .is_some_and(|f| [&f.name, &f.classes, &f.path, &f.instructions].into_iter().any(check))
            || self.label.add_folder.as_ref().is_some_and(|f| check(&f.path))
            || self.label.export_ds.as_ref().is_some_and(|f| check(&f.name))
            || self
                .bench
                .new_bench
                .as_ref()
                .is_some_and(|f| [&f.name, &f.gen_images, &f.gen_classes, &f.gen_seed].into_iter().any(check))
            || self.bench.design.as_ref().is_some_and(|f| check(&f.note))
            || self.bench.external.as_ref().is_some_and(|f| check(&f.name) || check(&f.file_path))
            || self.world.any_input_focused(window, cx)
    }

    fn focus_in_scope(&self, window: &Window, cx: &App) -> bool {
        let has_prefix = |prefixes: &[&str]| {
            self.focus
                .borrow()
                .iter()
                .any(|(k, fh)| prefixes.iter().any(|p| k.starts_with(p)) && fh.is_focused(window))
        };
        let any_input = |inputs: &[&Entity<TextInput>]| inputs.iter().any(|i| input_focused(i, window, cx));
        if self.confirm_close.is_some() {
            has_prefix(&["close-", "dialog-close"])
        } else if let Some(p) = &self.palette {
            input_focused(&p.input, window, cx)
        } else if self.confirm_delete.is_some() {
            has_prefix(&["del-", "dialog-close"])
        } else if self.confirm_stop.is_some() {
            has_prefix(&["stop-", "dialog-close"])
        } else if self.cloud.disconnect.is_some() {
            has_prefix(&["cd-", "dialog-close"])
        } else if self.cloud.terminate.is_some() {
            has_prefix(&["ct-", "dialog-close"])
        } else if let Some(f) = &self.cloud.connect {
            has_prefix(&["cc-", "dialog-close"])
                || f.fields.iter().chain([&f.name]).any(|i| input_focused(i, window, cx))
        } else if let Some(f) = &self.new_run {
            has_prefix(&["nr-", "dialog-close"])
                || any_input(&[&f.name, &f.epochs_input, &f.lr_input, &f.close_input, &f.hours_input])
        } else if let Some(f) = &self.register {
            has_prefix(&["reg-", "dialog-close"]) || any_input(&[&f.path, &f.name])
        } else if let Some(f) = &self.synth {
            has_prefix(&["syn-", "dialog-close"]) || any_input(&[&f.name, &f.images])
        } else if self.inspector.is_some() {
            has_prefix(&["insp-"]) || self.inspector_focus.is_focused(window)
        } else {
            true
        }
    }

    pub(super) fn cycle_region(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.modal_open() || self.palette.is_some() {
            return;
        }
        self.close_menus();
        let nav = self.route.section().nav_id();
        let in_nav = self
            .focus
            .borrow()
            .iter()
            .any(|(k, f)| (k.starts_with("nav-") || k.as_ref() == "connection") && f.is_focused(window));
        let at = if in_nav {
            0
        } else if self.focus.borrow().iter().any(|(k, f)| k.starts_with("titlebar-") && f.is_focused(window))
        {
            1
        } else {
            2
        };
        self.kb = true;
        match (at + if forward { 1 } else { 2 }) % 3 {
            0 => window.focus(&self.fh(nav, cx)),
            1 => window.focus(&self.fh("titlebar-search", cx)),
            _ => {
                window.focus(&self.fh("page-region", cx));
                self.cycle_focus(true, window, cx);
            }
        }
        cx.notify();
    }

    pub(super) fn cycle_focus(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) {
        let containers = if self.inspector.is_some() {
            vec![self.insp_list_scroll.clone()]
        } else if self.new_run.is_some()
            || self.register.is_some()
            || self.synth.is_some()
            || self.cloud.connect.is_some()
        {
            vec![self.dialog_scroll.clone()]
        } else if matches!(self.route, Route::Playground) {
            vec![self.play_side_scroll.clone(), self.page_scroll.clone()]
        } else if matches!(self.route, Route::Model(_)) {
            vec![self.pc_scroll.clone(), self.page_scroll.clone()]
        } else {
            vec![self.page_scroll.clone()]
        };
        REVEAL.with(|r| *r.borrow_mut() = Some(containers));
        cx.notify();
        for _ in 0..512 {
            if forward {
                window.focus_next();
            } else {
                window.focus_prev();
            }
            if self.focus_in_scope(window, cx) {
                return;
            }
        }
        if let Some(p) = &self.palette
            && self.confirm_close.is_none()
        {
            window.focus(&p.input.read(cx).focus_handle(cx));
        } else if self.dialog_open() {
            window.focus(&self.root_focus);
        } else if self.inspector.is_some() {
            window.focus(&self.inspector_focus);
        }
    }
}

thread_local! {
    pub(super) static REVEAL: RefCell<Option<Vec<ScrollHandle>>> = const { RefCell::new(None) };
}

fn scroll_bounds_into_view(
    b: Bounds<Pixels>,
    h: &ScrollHandle,
    top_m: Pixels,
    bottom_m: Pixels,
    tall_top_uses_margin: bool,
    window: &mut Window,
) -> Option<Pixels> {
    let (vp, margin) = (h.bounds(), px(8.));
    let tall = b.size.height + top_m + bottom_m > vp.size.height;
    let dy = if b.top() - top_m < vp.top() && !tall {
        b.top() - top_m - vp.top()
    } else if tall {
        let top_above = if tall_top_uses_margin { b.top() - top_m < vp.top() } else { b.top() < vp.top() };
        if top_above || b.top() + margin > vp.bottom() - margin * 4. {
            b.top() - top_m - vp.top()
        } else {
            px(0.)
        }
    } else if b.bottom() + bottom_m > vp.bottom() {
        b.bottom() + bottom_m - vp.bottom()
    } else {
        px(0.)
    };
    if dy != px(0.) {
        let off = h.offset();
        let y = (off.y - dy).clamp(-h.max_offset().height, px(0.));
        if (f32::from(y) - f32::from(off.y)).abs() > 0.5 {
            h.set_offset(folo_ui::point(off.x, y));
            window.request_animation_frame();
            return Some(off.y - y);
        }
    }
    None
}

fn reveal(mut b: Bounds<Pixels>, window: &mut Window) {
    let Some(handles) = REVEAL.with(|r| r.borrow_mut().take()) else { return };
    let (mask, tol) = (window.content_mask().bounds, px(1.));
    for h in handles {
        let vp = h.bounds();
        let inside = mask.left() >= vp.left() - tol
            && mask.right() <= vp.right() + tol
            && mask.top() >= vp.top() - tol
            && mask.bottom() <= vp.bottom() + tol;
        if vp.size.width <= px(0.) || !inside {
            continue;
        }
        if let Some(delta) = scroll_bounds_into_view(b, &h, px(32.), px(40.), false, window) {
            b.origin.y -= delta;
        }
    }
}

pub(crate) fn reveal_pending() -> bool {
    REVEAL.with(|r| r.borrow().is_some())
}

pub(crate) fn reveal_bounds_in_scroll(b: Bounds<Pixels>, h: &ScrollHandle, window: &mut Window) -> bool {
    let vp = h.bounds();
    vp.size.width > px(0.)
        && vp.size.height > px(0.)
        && scroll_bounds_into_view(b, h, px(16.), px(40.), true, window).is_some()
}

/// Keyboard focus ring: 2 px in the focus colour, 2 px outside the control.
pub fn focus_ring(t: &Theme, radius: f32) -> folo_ui::Div {
    let off = tsize::FOCUS_OFFSET + tsize::FOCUS_RING;
    div()
        .absolute()
        .top(px(-off))
        .left(px(-off))
        .right(px(-off))
        .bottom(px(-off))
        .rounded(px(radius + off))
        .border_2()
        .border_color(t.focus)
        .child(folo_ui::canvas(|b, window, _| reveal(b, window), |_, _, _, _| {}).size_full())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::test_helpers::AppHarness;

    #[test]
    fn deleted_lru_and_navigation_history() {
        let mut d = Deleted::default();
        for i in 0..KEEP + 44 {
            d.insert(format!("run_{i}"), format!("run {i}"));
        }
        assert!(
            d.len() == KEEP
                && d.get("run_0").is_none()
                && d.get("run_44").map(String::as_str) == Some("run 44")
        );
        d.insert("run_44".into(), "run 44".into());
        d.insert("one more".into(), "x".into());
        assert!(d.get("run_44").is_some() && d.get("run_45").is_none());
        d.remove("run_44");
        assert!(d.get("run_44").is_none() && d.len() == KEEP - 1);

        let mut h = AppHarness::open();
        h.drive(|this, w, cx| {
            for r in [Route::Datasets, Route::Runs, Route::Models] {
                this.navigate(r, w, cx);
            }
            this.back(w, cx);
            this.back(w, cx);
            assert_eq!(
                (this.route.clone(), this.forward_history.clone()),
                (Route::Datasets, vec![Route::Models, Route::Runs])
            );
            this.forward(w, cx);
            this.forward(w, cx);
            assert!(this.route == Route::Models && this.forward_history.is_empty());
            this.back(w, cx);
            this.navigate(Route::Settings, w, cx);
            this.forward(w, cx);
            assert!(this.route == Route::Settings && this.forward_history.is_empty());
            this.navigate(Route::Bench("bn_gone".into()), w, cx);
            this.navigate(Route::BenchEntry("bn_ok".into(), "ent_gone".into()), w, cx);
            this.back(w, cx);
            this.back(w, cx);
            this.bench.removed.extend([("bn_gone".into(), 1), ("ent_gone".into(), 2)]);
            this.forward(w, cx);
            assert!(this.route == Route::Settings && this.forward_history.is_empty());
        });
    }
}
