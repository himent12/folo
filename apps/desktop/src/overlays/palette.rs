//! The command palette: its items (pages, actions, datasets, runs, models) and fuzzy matching.

use std::rc::Rc;

use crate::api::{Label, RunStatus, SplitsExt};
use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, KeyDownEvent, MouseMoveEvent, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::app::{Action, FoloApp, PaletteRow, PaletteTarget, Route, act};
use crate::theme::{radius, theme, ty};
use crate::ui::*;

use super::{fill_layer, hstack, overlay_panel};

enum Target {
    Command(Action),
    Navigate(Route),
    StopRun(String),
    Theme(String),
}

impl Target {
    // Build navigation and entity callbacks only for the rows that made the result list.
    fn into_action(self) -> Action {
        match self {
            Self::Command(f) => f,
            Self::Navigate(route) => act(move |app, w, cx| app.navigate(route.clone(), w, cx)),
            Self::StopRun(id) => act(move |app, w, cx| {
                app.ask_stop(id.clone(), w, cx);
                cx.notify();
            }),
            Self::Theme(id) => act(move |app, _, cx| app.pick_theme(&id, cx)),
        }
    }

    fn matches(&self, target: &PaletteTarget) -> bool {
        match (self, target) {
            (Self::Navigate(a), PaletteTarget::Route(b)) => a == b,
            (Self::StopRun(a), PaletteTarget::StopRun(b)) => a == b,
            (Self::Theme(a), PaletteTarget::Theme(b)) => a == b,
            (Self::Command(_), PaletteTarget::Command) => true,
            _ => false,
        }
    }
}

/// One selectable command or destination in the command palette.
pub struct PaletteItem {
    pub group: &'static str,
    pub icon: &'static str,
    pub title: String,
    pub detail: String,
    pub keys: &'static [&'static str],
    target: Target,
}

impl PaletteItem {
    fn new(
        group: &'static str,
        icon: &'static str,
        title: impl Into<String>,
        detail: impl Into<String>,
        keys: &'static [&'static str],
        target: Target,
    ) -> Self {
        Self { group, icon, title: title.into(), detail: detail.into(), keys, target }
    }

    fn matches_row(&self, row: &PaletteRow) -> bool {
        self.group == row.group && self.title == row.title && self.target.matches(&row.target)
    }

    fn row(&self) -> PaletteRow {
        let target = match &self.target {
            Target::Command(_) => PaletteTarget::Command,
            Target::Navigate(route) => PaletteTarget::Route(route.clone()),
            Target::StopRun(id) => PaletteTarget::StopRun(id.clone()),
            Target::Theme(id) => PaletteTarget::Theme(id.clone()),
        };
        PaletteRow { group: self.group, title: self.title.clone(), target }
    }
}

const BROWSE_LIMIT: usize = 48;
const SEARCH_LIMIT: usize = 40;

/// Subsequence score for an already lowercased query. Adjacent characters score higher.
fn fuzzy(q: &str, s: &str) -> Option<i32> {
    if q.is_empty() {
        return Some(0);
    }
    let s = s.to_lowercase();
    if let Some(pos) = s.find(q) {
        return Some(if pos == 0 { 1200 } else { 1000 - s[..pos].chars().count() as i32 * 2 });
    }
    let (mut score, mut previous_end, mut it) = (0, None, s.char_indices());
    for qc in q.chars() {
        let (i, c) = it.find(|&(_, c)| c == qc)?;
        score += if previous_end == Some(i) { 8 } else { 1 };
        previous_end = Some(i + c.len_utf8());
    }
    Some(score)
}

/// Keep the strongest matches in each search, with title/group matches before detail-only hits.
fn rank(q: &str, items: Vec<PaletteItem>) -> Vec<PaletteItem> {
    let q = q.to_lowercase();
    let mut label = String::new();
    type Scored = (bool, i32, usize, PaletteItem);
    let mut scored: Vec<Scored> = items
        .into_iter()
        .enumerate()
        .filter_map(|(i, it)| {
            label.clear();
            label.push_str(&it.title);
            label.push(' ');
            label.push_str(it.group);
            if let Some(s) = fuzzy(&q, &label) {
                Some((true, s, i, it))
            } else if !it.detail.is_empty() {
                fuzzy(&q, &it.detail).map(|s| (false, s, i, it))
            } else {
                None
            }
        })
        .collect();
    // Include the listing index so even a tie across the cutoff keeps the original order.
    let order = |a: &Scored, b: &Scored| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2));
    if scored.len() > SEARCH_LIMIT {
        scored.select_nth_unstable_by(SEARCH_LIMIT, order);
        scored.truncate(SEARCH_LIMIT);
    }
    scored.sort_unstable_by(order);
    let mut primary_groups: Vec<&'static str> = Vec::new();
    for (primary, _, _, it) in &scored {
        if *primary && !primary_groups.contains(&it.group) {
            primary_groups.push(it.group);
        }
    }
    let mut groups = primary_groups.clone();
    for (primary, _, _, it) in &mut scored {
        if !*primary && primary_groups.contains(&it.group) {
            it.group = "Details";
        }
        if !groups.contains(&it.group) {
            groups.push(it.group);
        }
    }
    scored.sort_by_key(|(_, _, _, it)| groups.iter().position(|g| *g == it.group));
    scored.into_iter().map(|(_, _, _, it)| it).collect()
}

const PALETTE_PAGE_STEP: usize = 8;

fn jump_palette(p: &mut crate::app::Palette, row_child: &[usize], n: usize, target: usize) {
    if n == 0 {
        return;
    }
    let prev = p.selected.min(n - 1);
    p.selected = target.min(n - 1);
    if let Some(&ix) = row_child.get(p.selected) {
        let first_in_group = ix > 0 && (p.selected == 0 || row_child[p.selected - 1] + 1 != ix);
        p.scroll.scroll_to_item(if p.selected <= prev && first_in_group { ix - 1 } else { ix });
    }
}

impl FoloApp {
    fn palette_items(&self, shown: crate::theme::ThemeId, query: &str) -> Vec<PaletteItem> {
        // With no search, the palette only shows the first page in listing order. Stop before
        // formatting details and building action closures for the rest of the store.
        let browsing = query.is_empty();
        let mut items = Vec::new();
        macro_rules! push {
            ($g:expr, $ic:expr, $t:expr, $d:expr, $k:expr, $a:expr) => {
                items.push(PaletteItem::new($g, $ic, $t, $d, $k, $a));
                if browsing && items.len() == BROWSE_LIMIT {
                    return items;
                }
            };
        }
        macro_rules! push_act {
            ($ic:expr, $t:expr, $d:expr, $k:expr, $a:expr) => {
                push!("Actions", $ic, $t, $d, $k, Target::Command(act($a)));
            };
            ($ic:expr, $t:expr, $d:expr, $a:expr) => {
                push!("Actions", $ic, $t, $d, &[], Target::Command(act($a)));
            };
        }
        macro_rules! push_nav {
            ($g:expr, $ic:expr, $t:expr, $d:expr, $k:expr, $route:expr) => {{
                push!($g, $ic, $t, $d, $k, Target::Navigate($route));
            }};
        }

        push_act!("icons/plus.svg", "New training run", "", &["Ctrl", "N"], |t, w, cx| t
            .open_new_run(None, w, cx));
        if self.store.runs.ready().is_some_and(|l| l.len() >= 2) {
            push_act!(
                "icons/git-compare-arrows.svg",
                "Compare runs",
                "Overlay loss & mAP curves",
                |t, w, cx| t.open_run_compare(None, w, cx)
            );
        }
        if self.store.models.ready().is_some_and(|l| l.len() >= 2) {
            push_act!(
                "icons/git-compare-arrows.svg",
                "Compare models",
                "Side-by-side metrics, per-class AP & export",
                |t, w, cx| t.open_model_compare(None, w, cx)
            );
        }
        if self.world_on() {
            push_act!(
                "icons/chart-line.svg",
                "Open RL Lab",
                "Reinforcement learning · Policy replay",
                Self::open_rl_lab
            );
        }
        if self.label_on() {
            push_act!("icons/sparkles.svg", "New labeling job", "Agent labeling", |t, w, cx| {
                t.navigate(Route::LabelJobs, w, cx);
                t.open_new_label_job(w, cx);
            });
        }
        push_act!(
            "icons/image-up.svg",
            "Open images in Playground",
            "Single image or multi-file batch",
            &["Ctrl", "O"],
            |t, w, cx| t.pick_image(w, cx)
        );
        push_act!(
            "icons/folder-open.svg",
            "Open folder in Playground",
            "Run a model across a folder of images",
            |t, w, cx| t.pick_play_folder(w, cx)
        );
        if self.play_sample_dataset().is_some() {
            let title = if self.server_mode == crate::app::ServerMode::Mock {
                "Load demo batch in Playground"
            } else {
                "Load validation batch in Playground"
            };
            push_act!("icons/images.svg", title, "Sample images for batch filmstrip & export", |t, w, cx| t
                .load_play_demo_batch(w, cx));
        }
        let dark = self.mode == crate::theme::Mode::Dark;
        push_act!(
            if dark { "icons/sun.svg" } else { "icons/moon.svg" },
            if dark { "Switch to light theme" } else { "Switch to dark theme" },
            "",
            &["Ctrl", "Shift", "L"],
            |t, _, cx| t.toggle_theme(cx)
        );
        push_act!("icons/maximize.svg", "Toggle full screen", "", &["F11"], |_, w, _| w.toggle_fullscreen());
        if !self.narrow {
            let c = self.sidebar_collapsed;
            push_act!(
                if c { "icons/sidebar-open.svg" } else { "icons/sidebar-close.svg" },
                if c { "Expand sidebar" } else { "Collapse sidebar" },
                "",
                &["Ctrl", "B"],
                |t, w, cx| {
                    if w.viewport_size().width >= px(1120.) {
                        t.sidebar_collapsed = !t.sidebar_collapsed;
                        cx.notify();
                    }
                }
            );
        }
        if let Some(live) = self.store.live_run() {
            push!(
                "Actions",
                "icons/stop.svg",
                format!("Stop {}", live.name),
                format!("epoch {} / {}", live.epoch, live.epochs),
                &[],
                Target::StopRun(live.id.clone())
            );
        }
        if let Route::Run(id) = &self.route
            && let Some(r) = self.store.run(id)
        {
            if let Some(d) = self.store.run_data.get(id).and_then(|l| l.ready())
                && !d.metrics.epochs.is_empty()
            {
                let (rid_csv, rid_json) = (id.clone(), id.clone());
                push_act!(
                    "icons/download.svg",
                    "Export run metrics (CSV)",
                    format!("{} · {} epochs", r.name, d.metrics.epochs.len()),
                    move |t, _, cx| t.export_run_metrics_csv(&rid_csv, cx)
                );
                if d.metrics.epochs.last().is_some_and(|e| !e.val.per_class.is_empty()) {
                    let rid_pc = id.clone();
                    push_act!(
                        "icons/download.svg",
                        "Export run per-class AP (CSV)",
                        r.name.clone(),
                        move |t, _, cx| t.export_run_per_class_csv(&rid_pc, cx)
                    );
                }
                push_act!(
                    "icons/file-text.svg",
                    "Export run metrics (JSON)",
                    format!("{} · config & epochs", r.name),
                    move |t, _, cx| t.export_run_metrics_json(&rid_json, cx)
                );
            }
            if r.model_id.is_some() {
                for (title, detail, mode) in [
                    (
                        "Copy checkpoint val CLI",
                        "folo val for this run's checkpoint",
                        crate::screens::runs::CheckpointCliMode::Val,
                    ),
                    (
                        "Copy checkpoint predict CLI",
                        "folo predict for this run's checkpoint",
                        crate::screens::runs::CheckpointCliMode::Predict,
                    ),
                ] {
                    let rid = id.clone();
                    push_act!("icons/copy.svg", title, detail, move |t, _, cx| t
                        .copy_run_checkpoint_cli(&rid, mode, cx));
                }
            }
        }
        if matches!(self.route, Route::Playground) && self.play_compare.enabled && self.has_play_export_json()
        {
            push_act!(
                "icons/file-text.svg",
                "Export A/B compare JSON",
                "Per-class diff (Both / Only A / Only B) and detections",
                |t, _, cx| t.export_play_json(cx)
            );
        }
        let page_delete = match &self.route {
            Route::Run(id) => self.store.run(id).filter(|r| !r.status.is_active()).map(|r| {
                (
                    format!("Delete {}", r.name),
                    crate::app::DeleteTarget::Run(id.clone()),
                    "run and its models",
                )
            }),
            Route::Dataset(id) => self.store.dataset_summary(id).map(|d| {
                (
                    format!("Remove {} from FOLO", d.name),
                    crate::app::DeleteTarget::Dataset(id.clone()),
                    "dataset; its files stay",
                )
            }),
            _ => None,
        };
        if let Some((title, target, detail)) = page_delete {
            push_act!("icons/trash-2.svg", title, detail, move |t, w, cx| t.ask_delete(
                target.clone(),
                w,
                cx
            ));
        }
        for item in crate::app::MAIN_NAV.into_iter().chain([crate::app::SETTINGS_NAV]) {
            push_nav!("Go to", item.icon, item.label, "", item.keys, item.route);
        }
        for r in self.store.runs.ready().into_iter().flatten() {
            let detail = match r.status {
                RunStatus::Running => format!("running · epoch {} / {}", r.epoch, r.epochs),
                _ => format!("{} · {}", status_label(r).to_lowercase(), self.store.run_arch(r).as_str()),
            };
            push_nav!("Runs", "icons/activity.svg", r.name.clone(), detail, &[], Route::Run(r.id.clone()));
        }
        for m in self.store.models.ready().into_iter().flatten() {
            let arch = self.store.model_arch(m);
            let detail = m.metrics.as_ref().map_or_else(
                || arch.as_str().to_string(),
                |x| format!("{} · mAP50-95 {:.3}", arch.as_str(), x.map50_95),
            );
            push_nav!("Models", "icons/box.svg", m.name.clone(), detail, &[], Route::Model(m.id.clone()));
        }
        for d in self.store.datasets.ready().into_iter().flatten() {
            let detail = format!("{} · {}", counted(d.splits.total(), "image", "images"), d.format.label());
            push_nav!(
                "Datasets",
                "icons/images.svg",
                d.name.clone(),
                detail,
                &[],
                Route::Dataset(d.id.clone())
            );
        }
        for b in self.bench.list.ready().into_iter().flatten() {
            let mut detail = counted(b.images, "image", "images");
            if let Some(best) = b.best.as_ref().filter(|x| x.score.is_finite()) {
                detail.push_str(&format!(" · {} {:.1}", best.name, best.score));
            }
            push_nav!(
                "Benchmarks",
                "icons/target.svg",
                b.name.clone(),
                detail,
                &[],
                Route::Bench(b.id.clone())
            );
        }
        for j in self.label.jobs.ready().into_iter().flatten() {
            let detail = format!(
                "{} / {} labeled · {}",
                int(j.counts.labeled),
                int(j.counts.images),
                j.classes.join(", ")
            );
            push_nav!(
                "Labeling",
                "icons/sparkles.svg",
                j.name.clone(),
                detail,
                &[],
                Route::LabelJob(j.id.clone())
            );
        }
        if browsing {
            return items;
        }
        for e in self.themes.entries() {
            let dark = e.mode == crate::theme::Mode::Dark;
            let mut detail = if dark { "dark theme" } else { "light theme" }.to_string();
            if e.custom {
                detail.insert_str(0, "custom ");
            }
            if shown.as_str() == e.id {
                detail.push_str(" · current");
            }
            push!(
                "Themes",
                if dark { "icons/moon.svg" } else { "icons/sun.svg" },
                format!("Theme: {}", e.name),
                detail,
                &[],
                Target::Theme(e.id.clone())
            );
        }
        rank(query, items)
    }

    fn filtered_palette(&self, shown: crate::theme::ThemeId) -> Vec<PaletteItem> {
        let q = self.palette.as_ref().map_or("", |p| p.query.trim());
        self.palette_items(shown, q)
    }

    pub(super) fn palette_view(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        self.ensure_benches(cx);
        self.ensure_label_jobs(cx);
        let t = theme(cx);
        let items = self.filtered_palette(t.id);
        let n = items.len();
        let mut selection_moved: Option<usize> = None;
        if let Some(p) = self.palette.as_mut()
            && (p.shown.len() != n || p.shown.iter().zip(&items).any(|(r, it)| !it.matches_row(r)))
        {
            let rows: Vec<_> = items.iter().map(PaletteItem::row).collect();
            let prev = p.selected;
            if let Some(was) = p.shown.get(p.selected)
                && let Some(now) = rows.iter().position(|r| r.same_target(was))
            {
                if now != prev {
                    selection_moved = Some(prev);
                }
                p.selected = now;
            } else {
                p.selected = p.selected.min(n.saturating_sub(1));
            }
            p.shown = rows;
        }
        let p = self.palette.as_ref().unwrap();
        let (searching, selected) = (!p.query.trim().is_empty(), p.selected.min(n.saturating_sub(1)));
        let (input, scroll, scroll_bar) = (p.input.clone(), p.scroll.clone(), p.scroll.clone());
        let mut actions = Vec::with_capacity(n);
        let mut list = div()
            .id("palette-list")
            .max_h(px(400.))
            .overflow_y_scroll()
            .track_scroll(&scroll)
            .col()
            .p(px(6.));
        let (mut row_child, mut children, mut last_group) = (Vec::with_capacity(n), 0usize, "");
        for (i, it) in items.into_iter().enumerate() {
            if it.group != last_group {
                last_group = it.group;
                children += 1;
                list = list.child(
                    div()
                        .flex_none()
                        .px(px(10.))
                        .pt(px(if i == 0 { 4. } else { 10. }))
                        .pb(px(4.))
                        .child(overline(&t, it.group)),
                );
            }
            let (on, danger, action) = (i == selected, it.icon == "icons/stop.svg", it.target.into_action());
            actions.push(action.clone());
            row_child.push(children);
            children += 1;
            list = list.child(
                hstack(10.)
                    .id(("pal", i))
                    .flex_none()
                    .h(px(36.))
                    .px(px(10.))
                    .rounded(px(radius::MD))
                    .cursor_pointer()
                    .when(on, |d| d.bg(t.accent_muted))
                    .active(|s| s.bg(crate::theme::over(t.bg_active, t.bg_hover)))
                    .on_mouse_move(cx.listener(move |this, _: &MouseMoveEvent, _, cx| {
                        if let Some(p) = this.palette.as_mut()
                            && p.selected != i
                        {
                            p.selected = i;
                            cx.notify();
                        }
                    }))
                    .on_click(cx.listener(move |this, _, w, cx| {
                        this.close_palette(w, cx);
                        action(this, w, cx);
                    }))
                    .child(icon(
                        it.icon,
                        16.,
                        if danger {
                            t.danger_text
                        } else if on {
                            t.accent_text
                        } else {
                            t.text_tertiary
                        },
                    ))
                    .child(
                        text(ty::BASE, if danger { t.danger_text } else { t.text_primary })
                            .flex_shrink()
                            .min_w(px(80.))
                            .max_w(px(360.))
                            .ellipsis()
                            .child(it.title),
                    )
                    .child(
                        text(ty::SM, if on { t.text_secondary } else { t.text_tertiary })
                            .grow()
                            .ellipsis()
                            .child(it.detail),
                    )
                    .child_if(!it.keys.is_empty(), || shortcut(&t, it.keys))
                    .child_if(on && it.keys.is_empty(), || {
                        icon("icons/arrow-right.svg", 14., t.text_tertiary)
                    }),
            );
        }
        if n == 0 {
            list = list.child(div().p(px(24.)).flex().justify_center().child(
                text(ty::SM, t.text_tertiary).child("No matches. Try a run, model, dataset or benchmark."),
            ));
        }
        if let Some(prev) = selection_moved
            && let Some(&ix) = row_child.get(selected)
        {
            let first_in_group = ix > 0 && (selected == 0 || row_child[selected - 1] + 1 != ix);
            scroll.scroll_to_item(if selected < prev && first_in_group { ix - 1 } else { ix });
        }
        let row_child = Rc::new(row_child);
        let (rc_home, rc_end) = (row_child.clone(), row_child.clone());
        let hint = |keys: AnyElement, what: &'static str| {
            hstack(6.).pair(keys, text(ty::SM, t.text_tertiary).child(what))
        };
        let panel_el =
            div().id("palette").absolute().top(px(88.)).left_0().right_0().flex().justify_center().child(
                overlay_panel(&t, "palette-box")
                    .w(px(640.))
                    .max_w(folo_ui::relative(0.94))
                    .capture_any_mouse_down(Self::guard_presses(cx))
                    .on_action(cx.listener(move |this, _: &crate::input::Home, _, cx| {
                        if let Some(p) = this.palette.as_mut() {
                            jump_palette(p, &rc_home, n, 0);
                            cx.notify();
                        }
                    }))
                    .on_action(cx.listener(move |this, _: &crate::input::End, _, cx| {
                        if let Some(p) = this.palette.as_mut() {
                            jump_palette(p, &rc_end, n, n.saturating_sub(1));
                            cx.notify();
                        }
                    }))
                    .overflow_hidden()
                    .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, w, cx| {
                        let Some(p) = this.palette.as_mut() else { return };
                        let m = ev.keystroke.modifiers;
                        let no_extra = !m.alt && !m.platform;
                        match ev.keystroke.key.as_str() {
                            "down" | "up" | "pagedown" | "pageup" if no_extra => {
                                if n == 0 {
                                    return;
                                }
                                let (max_ix, cur) = (n - 1, p.selected.min(n - 1));
                                let target = match ev.keystroke.key.as_str() {
                                    "down" => (cur + 1).min(max_ix),
                                    "up" => cur.saturating_sub(1),
                                    "pagedown" => cur.saturating_add(PALETTE_PAGE_STEP).min(max_ix),
                                    _ => cur.saturating_sub(PALETTE_PAGE_STEP),
                                };
                                jump_palette(p, &row_child, n, target);
                            }
                            "home" | "end" if no_extra && !m.shift && (m.control || p.query.is_empty()) => {
                                jump_palette(
                                    p,
                                    &row_child,
                                    n,
                                    if ev.keystroke.key == "home" { 0 } else { n.saturating_sub(1) },
                                );
                            }
                            "enter" => {
                                if let Some(a) = actions.get(p.selected.min(n.saturating_sub(1))).cloned() {
                                    this.close_palette(w, cx);
                                    a(this, w, cx);
                                }
                            }
                            _ => return,
                        }
                        cx.stop_propagation();
                        cx.notify();
                    }))
                    .child(
                        hstack(12.)
                            .h(px(52.))
                            .px(px(16.))
                            .rule_b(&t)
                            .text_size(px(ty::MD.size))
                            .child(icon("icons/search.svg", 16., t.text_tertiary))
                            .child(input)
                            .child(kbd(&t, "Esc")),
                    )
                    .child(div().relative().child(list).children(self.scroll_chrome(
                        scroll_bar,
                        t.bg_overlay,
                        0.,
                        0.,
                        cx,
                    )))
                    .child(
                        hstack(14.)
                            .h(px(36.))
                            .px(px(14.))
                            .rule_t(&t)
                            .bg(t.bg_raised)
                            .rounded_b(px(radius::XL - 1.))
                            .child(hint(shortcut(&t, &["↑", "↓"]).into_any_element(), "navigate"))
                            .child(hint(kbd(&t, "Enter").into_any_element(), "open"))
                            .child(div().flex_1())
                            .child(text(ty::SM, t.text_tertiary).tnum().child(if searching {
                                counted(n as u64, "result", "results")
                            } else {
                                counted(n as u64, "item", "items")
                            })),
                    ),
            );
        fill_layer()
            .child(self.scrim(&t, "palette-scrim", window, cx, act(|this, w, cx| this.close_palette(w, cx))))
            .child(crate::ui::appear(panel_el, "palette-in"))
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::FEATURE_VISION_BENCH;
    use crate::app::test_helpers::AppHarness;
    use crate::store::Load;
    use crate::theme::{Mode, ModePref};

    fn item(group: &'static str, title: &str) -> PaletteItem {
        PaletteItem::new(group, "", title, "", &[], Target::Command(act(|_, _, _| {})))
    }

    #[test]
    fn mixed_width_search_rewards_adjacent_characters_instead_of_byte_offsets() {
        let hits = rank("A你B", vec![item("Models", "axy你-b"), item("Models", "a你-b")]);
        assert_eq!(hits[0].title, "a你-b");
        assert_eq!(fuzzy("cat", "猫cat"), fuzzy("cat", "xcat"));
    }

    #[test]
    fn search_preserves_listing_order_at_the_cutoff_and_finds_late_matches() {
        let mut entries: Vec<_> = (0..100).map(|i| item("Models", &format!("x-net-{i}"))).collect();
        entries.push(item("Models", "net-latest"));
        let hits = rank("NET", entries);
        assert_eq!(hits.len(), 40);
        assert_eq!(hits[0].title, "net-latest");
        for (i, it) in hits[1..].iter().enumerate() {
            assert_eq!(it.title, format!("x-net-{i}"));
        }
    }

    #[test]
    fn fuzzy_and_rank_group_order_cut_and_detail_matching() {
        assert!(fuzzy("run", "Runs").unwrap() > fuzzy("run", "shapes-n-run").unwrap());
        assert!(
            fuzzy("shn", "shapes-n").is_some()
                && fuzzy("zzz", "shapes").is_none()
                && fuzzy("", "x") == Some(0)
        );
        let mut items = vec![item("Actions", "New training run"), item("Go to", "Runs"), item("Runs", "a")];
        items.extend((0..39).map(|n| item("Runs", &format!("experiment-with-a-very-long-name-{n:03}"))));
        let ranked = rank("run", items);
        assert!(ranked.len() == 40 && ranked.iter().any(|i| i.title == "New training run"));
        let groups: Vec<&str> = ranked.iter().map(|i| i.group).collect();
        assert_eq!((&groups[..3], groups.last()), (&["Go to", "Runs", "Runs"][..], Some(&"Actions")));

        let (mut by_title, mut by_detail) =
            (item("Models", "folo-s-demo"), item("Models", "street-detector"));
        (by_title.detail, by_detail.detail) =
            ("folo-n · mAP50-95 0.500".into(), "folo-s · mAP50-95 0.720".into());
        let ranked = rank(
            "folo-s",
            vec![by_detail, item("Models", "other-model"), item("Runs", "exp-folo-s-baseline"), by_title],
        );
        assert_eq!(
            ranked.iter().map(|i| (i.group, i.title.as_str())).collect::<Vec<_>>(),
            [("Models", "folo-s-demo"), ("Runs", "exp-folo-s-baseline"), ("Details", "street-detector")]
        );
    }

    #[test]
    fn theme_commands_benchmarks_and_palette_navigation() {
        let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
        let titles = h.act(|this, cx| {
            let custom = crate::theme::custom::parse(
                r#"{"folo_theme": 1, "id": "sepia-2", "name": "Sepia", "mode": "light", "base": "paper"}"#,
            )
            .unwrap();
            this.themes = crate::theme::Catalog::with_custom(vec![custom]);
            assert_eq!(this.filtered_palette(theme(cx).id).iter().filter(|i| i.group == "Themes").count(), 0);
            this.palette_items(theme(cx).id, "theme")
                .into_iter()
                .map(|i| (i.title, i.detail))
                .collect::<Vec<_>>()
        });
        assert_eq!(
            titles.iter().filter_map(|(t, _)| t.strip_prefix("Theme: ")).collect::<Vec<_>>(),
            [
                "Dark",
                "Midnight",
                "Dim",
                "High contrast dark",
                "Light",
                "Paper",
                "High contrast light",
                "Sepia"
            ]
        );
        assert!(titles.iter().any(|(t, d)| t == "Theme: Dark" && d.ends_with("· current")));
        assert!(titles.iter().any(|(t, d)| t == "Theme: Sepia" && d == "custom light theme"));
        h.drive(|this, w, cx| {
            let sepia = this
                .palette_items(theme(cx).id, "sepia")
                .into_iter()
                .find(|i| i.title == "Theme: Sepia")
                .unwrap();
            (sepia.target.into_action())(this, w, cx);
            assert_eq!(
                (theme(cx).id.as_str(), this.theme_prefs.mode, this.theme_prefs.light.as_str()),
                ("sepia-2", ModePref::Light, "sepia-2")
            );
        });

        h.drive_frame(|this, w, cx| {
            this.store.features.retain(|f| f != FEATURE_VISION_BENCH);
            this.bench.list = Load::Idle;
            this.open_palette(w, cx);
            assert!(this.bench.list.needs_fetch());
        });
        h.notify_settle(|this, _| this.store.features.push(FEATURE_VISION_BENCH.into()));
        let (total, first_bench_id, first_bench_name) = h.act(|this, cx| {
            let benches = this.bench.list.ready().expect("benchmarks loaded while palette stayed open");
            (this.filtered_palette(theme(cx).id).len(), benches[0].id.clone(), benches[0].name.clone())
        });
        assert!(total > PALETTE_PAGE_STEP + 2);
        for (key, want) in [("pagedown", PALETTE_PAGE_STEP), ("pageup", 0), ("end", total - 1), ("home", 0)] {
            h.press(key);
            h.check_eq(|t| t.pal().selected, want);
        }
        let bench_items = h.act_frame(|this, cx| {
            let p = this.pal_mut();
            p.query = "a".into();
            p.input.update(cx, |i, cx| i.set_text("a", cx));
            p.selected = 0;
            this.filtered_palette(theme(cx).id).len()
        });
        h.press("end");
        h.check_eq(|t| t.pal().selected, 0);
        h.press("ctrl-end");
        h.check_eq(|t| t.pal().selected, bench_items - 1);

        let route_before = h.act(|t, _| {
            t.forward_history.push(Route::Runs);
            t.route.clone()
        });
        h.press("alt-right");
        h.check(|t| t.route == route_before && t.palette.is_some());
        h.drive(|this, w, cx| {
            let b = this
                .palette_items(theme(cx).id, &first_bench_name)
                .into_iter()
                .find(|i| i.group == "Benchmarks" && i.title == first_bench_name)
                .unwrap();
            this.close_palette(w, cx);
            (b.target.into_action())(this, w, cx);
        });
        h.check_eq(|t| t.route.clone(), Route::Bench(first_bench_id));
    }

    #[test]
    fn palette_tracks_the_same_run_when_matching_names_reorder() {
        let mut h = AppHarness::keys_on(960., 620., Mode::Dark, Route::Settings);
        h.settle();
        let wanted = h.upd(|app| {
            let mut runs = app.store.api.runs().unwrap();
            runs.retain(|r| r.status != RunStatus::Running);
            runs.truncate(2);
            for run in &mut runs {
                run.name = "evening-orchard".into();
            }
            let id = runs[1].id.clone();
            app.store.runs = Load::Ready(runs);
            id
        });
        h.press_settle("ctrl-k");
        h.set_input(|app| app.pal().input.clone(), "evening-orchard");
        h.settle();
        h.press_settle("down");
        h.check_eq(|app| (app.pal().shown.len(), app.pal().selected), (2, 1));
        h.notify_settle(|app, _| app.run_list_mut().swap(0, 1));
        h.check_eq(|app| app.pal().selected, 0);
        h.press("enter");
        h.check_eq(|app| app.route.clone(), Route::Run(wanted));
    }

    #[test]
    fn palette_clamps_after_shrink_and_empty_and_tracks_renames_and_targets() {
        let row = |group, title: &str, target| PaletteRow { group, title: title.into(), target };
        assert!(row("Runs", "old", PaletteTarget::Route(Route::Run("r1".into()))).same_target(&row(
            "Details",
            "new",
            PaletteTarget::Route(Route::Run("r1".into()))
        )));
        assert!(!row("Actions", "Stop r1", PaletteTarget::StopRun("r1".into())).same_target(&row(
            "Runs",
            "r1",
            PaletteTarget::Route(Route::Run("r1".into()))
        )));
        assert!(!row("Themes", "Theme: Dark", PaletteTarget::Theme("dark".into())).same_target(&row(
            "Themes",
            "Theme: Dark",
            PaletteTarget::Theme("custom-dark".into())
        )));
        assert!(row("Actions", "Compare runs", PaletteTarget::Command).same_target(&row(
            "Details",
            "Compare runs",
            PaletteTarget::Command
        )));

        let mut h = AppHarness::keys_on(960., 620., Mode::Dark, Route::Settings);
        h.settle();
        let (b_id, runs_orig) = h.upd(|app| {
            let mut runs = app.store.api.runs().unwrap();
            runs.retain(|r| r.status != RunStatus::Running);
            runs.truncate(3);
            for run in &mut runs {
                run.name = "evening-orchard".into();
            }
            let b_id = runs[1].id.clone();
            let orig = runs.clone();
            app.store.runs = Load::Ready(runs);
            (b_id, orig)
        });
        h.press_settle("ctrl-k");
        h.set_input(|app| app.pal().input.clone(), "evening-orchard");
        h.settle();
        h.press_settle("down");
        h.press_settle("down");
        h.check_eq(|app| (app.pal().shown.len(), app.pal().selected), (3, 2));
        // Tail item removed: p.selected must clamp to 1 (run B), then still track run B across a swap.
        h.notify_settle(|app, _| {
            app.run_list_mut().pop();
        });
        h.check_eq(|app| (app.pal().shown.len(), app.pal().selected), (2, 1));
        h.notify_settle(|app, _| app.run_list_mut().swap(0, 1));
        h.check_eq(|app| app.pal().selected, 0);
        // Renaming in place keeps selection on run B.
        h.notify_settle(|app, _| app.run_list_mut()[0].name = "evening-orchard-renamed".into());
        h.check_eq(|app| app.pal().selected, 0);
        // Emptying matches clamps p.selected to 0 so repopulation does not jump to an old index.
        h.notify_settle(|app, _| app.run_list_mut().clear());
        h.check_eq(|app| (app.pal().shown.len(), app.pal().selected), (0, 0));
        h.notify_settle(|app, _| app.store.runs = Load::Ready(runs_orig.clone()));
        h.check_eq(|app| (app.pal().shown.len(), app.pal().selected), (3, 0));
        h.press_settle("down");
        h.press("enter");
        h.check_eq(|app| app.route.clone(), Route::Run(b_id));
    }

    #[test]
    fn keyboard_search_opens_a_run_beyond_the_browse_limit() {
        let mut h = AppHarness::keys_on(960., 620., Mode::Dark, Route::Settings);
        h.settle();
        let id = h.drive(|app, _, _| {
            let mut last = app.store.api.runs().unwrap().remove(0);
            last.name = "orchard-canopy".into();
            let mut rows = (0..60)
                .map(|i| {
                    let mut r = last.clone();
                    r.id = format!("run-test-{i}");
                    r.name = format!("trial-{i}");
                    r
                })
                .collect::<Vec<_>>();
            let id = last.id.clone();
            rows.push(last);
            app.store.runs = Load::Ready(rows);
            id
        });
        h.press_settle("ctrl-k");
        h.check(|app| {
            let rows = &app.palette.as_ref().unwrap().shown;
            rows.len() == 48 && !rows.iter().any(|row| row.title == "orchard-canopy")
        });
        h.set_input(|app| app.palette.as_ref().unwrap().input.clone(), "  ORCHARD  ");
        h.settle();
        h.check(|app| app.palette.as_ref().unwrap().shown[0].title == "orchard-canopy");
        h.press("enter");
        h.check_eq(|app| app.route.clone(), Route::Run(id));
    }
}
