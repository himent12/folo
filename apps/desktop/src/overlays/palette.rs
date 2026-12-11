//! The command palette: its items (pages, actions, datasets, runs, models) and fuzzy matching.

use std::rc::Rc;

use crate::api::{Label, RunStatus, SplitsExt};
use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, KeyDownEvent, MouseMoveEvent, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::app::{Action, FoloApp, Route, act};
use crate::theme::{radius, theme, ty};
use crate::ui::*;

use super::{fill_layer, hstack, overlay_panel};

/// One selectable command or destination in the command palette.
pub struct PaletteItem {
    pub group: &'static str,
    pub icon: &'static str,
    pub title: String,
    pub detail: String,
    pub keys: &'static [&'static str],
    pub action: Action,
}

impl PaletteItem {
    fn new(
        group: &'static str,
        icon: &'static str,
        title: impl Into<String>,
        detail: impl Into<String>,
        keys: &'static [&'static str],
        action: Action,
    ) -> Self {
        Self { group, icon, title: title.into(), detail: detail.into(), keys, action }
    }
}

/// Subsequence match score: higher is better; None if `q` is not a subsequence of `s`.
pub fn fuzzy(q: &str, s: &str) -> Option<i32> {
    if q.is_empty() {
        return Some(0);
    }
    let (s_l, q_l) = (s.to_lowercase(), q.to_lowercase());
    if let Some(pos) = s_l.find(&q_l) {
        return Some(1000 - pos as i32 * 2 + if pos == 0 { 200 } else { 0 });
    }
    let (mut score, mut last, mut it) = (0, None, s_l.char_indices());
    for qc in q_l.chars() {
        loop {
            let (i, c) = it.next()?;
            if c == qc {
                score += if last.is_some_and(|l: usize| l + c.len_utf8() == i) { 8 } else { 1 };
                last = Some(i);
                break;
            }
        }
    }
    Some(score)
}

/// Returns up to 40 best matches grouped under single headings (primary title/group matches before
/// detail-only matches), or up to 48 items in listing order when `q` is empty.
pub fn rank(q: &str, items: Vec<PaletteItem>) -> Vec<PaletteItem> {
    let mut scored: Vec<(bool, i32, usize, PaletteItem)> = items
        .into_iter()
        .enumerate()
        .filter_map(|(i, it)| {
            if let Some(s) = fuzzy(q, &format!("{} {}", it.title, it.group)) {
                Some((true, s, i, it))
            } else if !it.detail.is_empty() {
                fuzzy(q, &it.detail).map(|s| (false, s, i, it))
            } else {
                None
            }
        })
        .collect();
    if !q.is_empty() {
        scored.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
        scored.truncate(40);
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
    }
    scored.into_iter().map(|(_, _, _, it)| it).take(if q.is_empty() { 48 } else { 40 }).collect()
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
    fn palette_items(&self, shown: crate::theme::ThemeId) -> Vec<PaletteItem> {
        let mut items = Vec::new();
        macro_rules! push {
            ($g:expr, $ic:expr, $t:expr, $d:expr, $k:expr, $a:expr) => {
                items.push(PaletteItem::new($g, $ic, $t, $d, $k, $a));
            };
        }
        macro_rules! push_act {
            ($ic:expr, $t:expr, $d:expr, $k:expr, $a:expr) => {
                push!("Actions", $ic, $t, $d, $k, act($a));
            };
            ($ic:expr, $t:expr, $d:expr, $a:expr) => {
                push!("Actions", $ic, $t, $d, &[], act($a));
            };
        }
        macro_rules! push_nav {
            ($g:expr, $ic:expr, $t:expr, $d:expr, $k:expr, $route:expr) => {{
                let r: Route = $route;
                push!($g, $ic, $t, $d, $k, act(move |this, w, cx| this.navigate(r.clone(), w, cx)));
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
                if c { "icons/chevron-right.svg" } else { "icons/chevron-left.svg" },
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
            let id = live.id.clone();
            push_act!(
                "icons/stop.svg",
                format!("Stop {}", live.name),
                format!("epoch {} / {}", live.epoch, live.epochs),
                move |t, w, cx| {
                    t.ask_stop(id.clone(), w, cx);
                    cx.notify();
                }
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
        for (name, ic, route, keys) in [
            ("Overview", "icons/layout-dashboard.svg", Route::Overview, &["Ctrl", "1"][..]),
            ("Datasets", "icons/images.svg", Route::Datasets, &["Ctrl", "2"]),
            ("Runs", "icons/activity.svg", Route::Runs, &["Ctrl", "3"]),
            ("Models", "icons/box.svg", Route::Models, &["Ctrl", "4"]),
            ("Benchmarks", "icons/target.svg", Route::Benches, &["Ctrl", "5"]),
            ("Playground", "icons/scan-eye.svg", Route::Playground, &["Ctrl", "6"]),
            ("Labeling", "icons/sparkles.svg", Route::LabelJobs, &["Ctrl", "7"]),
            ("World Models", "icons/layers.svg", Route::World, &["Ctrl", "8"]),
            ("Settings", "icons/settings.svg", Route::Settings, &["Ctrl", ","]),
        ] {
            push_nav!("Go to", ic, name, "", keys, route);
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
        for e in self.themes.entries() {
            let (id, dark) = (e.id.clone(), e.mode == crate::theme::Mode::Dark);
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
                act(move |this, _, cx| this.pick_theme(&id, cx))
            );
        }
        items
    }

    fn filtered_palette(&self, shown: crate::theme::ThemeId) -> Vec<PaletteItem> {
        let q = self.palette.as_ref().map(|p| p.query.trim().to_string()).unwrap_or_default();
        let mut items = self.palette_items(shown);
        if q.is_empty() {
            items.retain(|it| it.group != "Themes");
        }
        rank(&q, items)
    }

    pub(super) fn palette_view(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        self.ensure_benches(cx);
        self.ensure_label_jobs(cx);
        let t = theme(cx);
        let items = self.filtered_palette(t.id);
        let n = items.len();
        let rows: Vec<(&'static str, String)> = items.iter().map(|it| (it.group, it.title.clone())).collect();
        if let Some(p) = self.palette.as_mut()
            && p.shown != rows
        {
            if let Some(was) = p.shown.get(p.selected)
                && let Some(now) = rows.iter().position(|r| r == was)
            {
                p.selected = now;
            }
            p.shown = rows;
        }
        let p = self.palette.as_ref().unwrap();
        let (searching, selected) = (!p.query.trim().is_empty(), p.selected.min(n.saturating_sub(1)));
        let (input, scroll, scroll_bar) = (p.input.clone(), p.scroll.clone(), p.scroll.clone());
        let actions: Vec<Action> = items.iter().map(|i| i.action.clone()).collect();
        let mut list = div()
            .id("palette-list")
            .max_h(px(400.))
            .overflow_y_scroll()
            .track_scroll(&scroll)
            .flex()
            .flex_col()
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
            let (on, danger, action) = (i == selected, it.icon == "icons/stop.svg", it.action.clone());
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
                            .flex_1()
                            .min_w_0()
                            .ellipsis()
                            .child(it.detail),
                    )
                    .when(!it.keys.is_empty(), |d| d.child(shortcut(&t, it.keys)))
                    .when(on && it.keys.is_empty(), |d| {
                        d.child(icon("icons/arrow-right.svg", 14., t.text_tertiary))
                    }),
            );
        }
        if n == 0 {
            list = list.child(div().p(px(24.)).flex().justify_center().child(
                text(ty::SM, t.text_tertiary).child("No matches. Try a run, model, dataset or benchmark."),
            ));
        }
        let row_child = Rc::new(row_child);
        let (rc_home, rc_end) = (row_child.clone(), row_child.clone());
        let hint = |keys: AnyElement, what: &'static str| {
            hstack(6.).child(keys).child(text(ty::SM, t.text_tertiary).child(what))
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
                            .border_b_1()
                            .border_color(t.line_subtle)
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
                            .border_t_1()
                            .border_color(t.line_subtle)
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
    use crate::app::tests::{drive, open};
    use crate::store::Load;
    use crate::theme::ModePref;
    use folo_ui::{KeyUpEvent, Keystroke, PlatformInput};

    fn item(group: &'static str, title: &str) -> PaletteItem {
        PaletteItem::new(group, "", title, "", &[], act(|_, _, _| {}))
    }

    #[test]
    fn fuzzy_and_rank_group_order_cut_and_detail_matching() {
        assert!(fuzzy("run", "Runs").unwrap() > fuzzy("run", "shapes-n-run").unwrap());
        assert!(
            fuzzy("shn", "shapes-n").is_some()
                && fuzzy("zzz", "shapes").is_none()
                && fuzzy("", "anything") == Some(0)
        );

        let ranked: Vec<(&str, String)> = rank(
            "run",
            vec![
                item("Actions", "New training run"),
                item("Go to", "Runs"),
                item("Runs", "shapes-n"),
                item("Runs", "shapes-mini-s"),
            ],
        )
        .into_iter()
        .map(|i| (i.group, i.title))
        .collect();
        assert_eq!(ranked.iter().map(|r| r.0).collect::<Vec<_>>(), ["Go to", "Runs", "Runs", "Actions"]);
        assert_eq!(ranked[1].1, "shapes-n");
        let all = rank("", vec![item("Actions", "a"), item("Runs", "b"), item("Actions", "c")]);
        assert_eq!(all.iter().map(|i| i.title.as_str()).collect::<Vec<_>>(), ["a", "b", "c"]);

        let mut items = vec![item("Actions", "New training run"), item("Go to", "Runs"), item("Runs", "a")];
        items.extend((0..39).map(|n| item("Runs", &format!("experiment-with-a-very-long-name-{n:03}"))));
        assert!(fuzzy("run", "a Runs") > fuzzy("run", "New training run Actions"));
        assert!(
            fuzzy("run", "New training run Actions")
                > fuzzy("run", "experiment-with-a-very-long-name-000 Runs")
        );
        let ranked = rank("run", items);
        assert_eq!(ranked.len(), 40);
        assert!(ranked.iter().any(|i| i.title == "New training run"));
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
        let press = |app: &mut folo_ui::HeadlessApp, w: folo_ui::WindowHandle<FoloApp>, key: &str| {
            let ks = Keystroke::parse(key).unwrap();
            for ev in [
                PlatformInput::KeyDown(KeyDownEvent { keystroke: ks.clone(), is_held: false }),
                PlatformInput::KeyUp(KeyUpEvent { keystroke: ks }),
            ] {
                app.simulate_input(w.into(), ev);
                app.run_until_idle();
                app.frame(w.into());
            }
        };

        let (mut app, window) = open();
        let titles = drive(&mut app, window, |this, _, cx| {
            let custom = crate::theme::custom::parse(
                r#"{"folo_theme": 1, "id": "sepia-2", "name": "Sepia", "mode": "light", "base": "paper"}"#,
            )
            .unwrap();
            this.themes = crate::theme::Catalog::with_custom(vec![custom]);
            rank("theme", this.palette_items(theme(cx).id))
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
        assert!(titles.iter().any(|(t, _)| t == "Switch to light theme"));
        assert!(titles.iter().any(|(t, d)| t == "Theme: Dark" && d.ends_with("· current")));
        assert!(titles.iter().any(|(t, d)| t == "Theme: Sepia" && d == "custom light theme"));
        let unqueried = drive(&mut app, window, |this, _, cx| {
            this.filtered_palette(theme(cx).id).iter().filter(|i| i.group == "Themes").count()
        });
        assert_eq!(unqueried, 0);
        drive(&mut app, window, |this, w, cx| {
            let sepia =
                this.palette_items(theme(cx).id).into_iter().find(|i| i.title == "Theme: Sepia").unwrap();
            (sepia.action)(this, w, cx);
        });
        assert_eq!(
            drive(&mut app, window, |this, _, cx| (
                theme(cx).id.as_str().to_string(),
                this.theme_prefs.mode,
                this.theme_prefs.light.clone()
            )),
            ("sepia-2".into(), ModePref::Light, "sepia-2".into())
        );

        let (mut app, window) = open();
        app.update(|cx| {
            crate::app::bind_keys(cx);
            crate::input::bind_keys(cx);
        });
        drive(&mut app, window, |this, w, cx| {
            this.store.features.retain(|f| f != FEATURE_VISION_BENCH);
            this.bench.list = Load::Idle;
            this.open_palette(w, cx);
            assert!(this.bench.list.needs_fetch());
        });
        app.frame(window.into());
        drive(&mut app, window, |this, _, cx| {
            this.store.features.push(FEATURE_VISION_BENCH.into());
            cx.notify();
        });
        app.frame(window.into());
        app.run_until_idle();
        app.frame(window.into());

        let (total, first_bench_id, first_bench_name) = drive(&mut app, window, |this, _, cx| {
            let benches = this.bench.list.ready().expect("benchmarks loaded while palette stayed open");
            (this.filtered_palette(theme(cx).id).len(), benches[0].id.clone(), benches[0].name.clone())
        });
        assert!(total > PALETTE_PAGE_STEP + 2);
        let sel = |app: &mut folo_ui::HeadlessApp| {
            drive(app, window, |this, _, _| this.palette.as_ref().unwrap().selected)
        };
        for (key, want) in [("pagedown", PALETTE_PAGE_STEP), ("pageup", 0), ("end", total - 1), ("home", 0)] {
            press(&mut app, window, key);
            assert_eq!(sel(&mut app), want);
        }
        let bench_items = drive(&mut app, window, |this, _, cx| {
            let p = this.palette.as_mut().unwrap();
            p.query = "a".into();
            p.input.update(cx, |i, cx| i.set_text("a", cx));
            p.selected = 0;
            this.filtered_palette(theme(cx).id).len()
        });
        assert!(bench_items > 1);
        app.frame(window.into());
        press(&mut app, window, "end");
        assert_eq!(sel(&mut app), 0);
        press(&mut app, window, "ctrl-end");
        assert_eq!(sel(&mut app), bench_items - 1);

        let route_before = drive(&mut app, window, |this, _, _| {
            this.forward_history.push(Route::Runs);
            this.route.clone()
        });
        press(&mut app, window, "alt-right");
        drive(&mut app, window, |this, _, _| assert!(this.route == route_before && this.palette.is_some()));

        drive(&mut app, window, |this, w, cx| {
            let b = this
                .palette_items(theme(cx).id)
                .into_iter()
                .find(|i| i.group == "Benchmarks" && i.title == first_bench_name)
                .unwrap();
            this.close_palette(w, cx);
            (b.action)(this, w, cx);
        });
        assert_eq!(drive(&mut app, window, |this, _, _| this.route.clone()), Route::Bench(first_bench_id));
    }
}
