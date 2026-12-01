//! Title bar: breadcrumbs, search trigger, window caption buttons, and overlay caption hit-areas.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, WindowControlArea, div, px,
};

use crate::theme::{size as tsize, theme, ty};
use crate::ui::*;

use super::{FoloApp, Route, act};

pub(super) const TITLEBAR: f32 = tsize::TOPBAR - 8.;

fn titlebar_row() -> folo_ui::Div {
    div().h(px(TITLEBAR)).flex_none().flex().items_center().border_b_1()
}

impl FoloApp {
    pub(super) fn titlebar(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = theme(cx);
        let crumbs = self.breadcrumbs();
        let (maximized, fullscreen) = (window.is_maximized(), window.is_fullscreen());
        let search = div()
            .id("titlebar-search")
            .relative()
            .w(px(280.))
            .h(px(28.))
            .mr(px(12.))
            .px(px(8.))
            .flex()
            .items_center()
            .gap(px(8.))
            .rounded(px(6.))
            .bg(t.bg_raised)
            .border_1()
            .border_color(t.line_default)
            .cursor_pointer()
            .hover(|s| s.border_color(t.line_strong))
            .active(|s| s.bg(t.bg_active));
        let search = self
            .bind_activate(
                search,
                "titlebar-search",
                6.,
                window,
                cx,
                act(|this, w, cx| this.open_palette(w, cx)),
            )
            .child(icon("icons/search.svg", 14., t.text_tertiary))
            .child(text(ty::SM, t.text_tertiary).flex_1().child("Search or jump to…"))
            .child(shortcut(&t, &["Ctrl", "K"]));
        let max_icon = if maximized || fullscreen { "icons/win-restore.svg" } else { "icons/win-max.svg" };
        let captions = [
            ("win-min", WindowControlArea::Min, "icons/win-min.svg", false),
            ("win-max", WindowControlArea::Max, max_icon, false),
            ("win-close", WindowControlArea::Close, "icons/win-close.svg", true),
        ]
        .map(|(id, area, icon_path, close)| {
            self.caption_button(id, area, fullscreen, cx)
                .group(id)
                .flex()
                .items_center()
                .justify_center()
                .hover(move |s| if close { s.bg(t.window_close) } else { s.bg(t.bg_hover) })
                .active(|s| s.opacity(0.8))
                .child(
                    folo_ui::svg()
                        .path(icon_path)
                        .size(px(10.))
                        .flex_none()
                        .text_color(t.text_secondary)
                        .group_hover(id, move |s| {
                            s.text_color(if close { t.window_close_text } else { t.text_primary })
                        }),
                )
        });
        titlebar_row()
            .border_color(t.line_subtle)
            .child(
                div()
                    .id("titlebar-drag")
                    .flex_1()
                    .h_full()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .pl(px(self.gutter() - 4.))
                    .window_control_area(WindowControlArea::Drag)
                    .occlude()
                    .capture_any_mouse_down(self.leave_kb(cx))
                    .children(crumbs.into_iter().enumerate().map(|(i, (label, route))| {
                        let last = route.is_none();
                        let shrinks = i > 0;
                        let crumb = div()
                            .id(("crumb", i))
                            .when(shrinks, |d| d.min_w_0())
                            .px(px(4.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .child(
                                text(ty::BASE, if last { t.text_primary } else { t.text_tertiary })
                                    .when(last, |d| d.font_weight(FontWeight::MEDIUM))
                                    .when(shrinks, |d| d.ellipsis())
                                    .when(!shrinks, |d| d.whitespace_nowrap())
                                    .child(label),
                            );
                        let crumb = match route {
                            Some(r) => self
                                .bind(
                                    crumb
                                        .occlude()
                                        .capture_any_mouse_down(self.leave_kb(cx))
                                        .cursor_pointer()
                                        .hover(|s| s.bg(t.bg_hover))
                                        .active(|s| s.bg(t.bg_active)),
                                    &format!("crumb-{i}"),
                                    4.,
                                    window,
                                    cx,
                                    act(move |this, w, cx| this.navigate(r.clone(), w, cx)),
                                )
                                .into_any_element(),
                            None => crumb.into_any_element(),
                        };
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .when(shrinks, |d| d.min_w_0())
                            .when(!shrinks, |d| d.flex_none())
                            .when(i > 0, |d| d.child(icon("icons/chevron-right.svg", 12., t.text_disabled)))
                            .child(crumb)
                    })),
            )
            .child(search)
            .children(captions)
    }

    fn caption_button(
        &self,
        id: &'static str,
        area: WindowControlArea,
        fullscreen: bool,
        cx: &mut Context<Self>,
    ) -> folo_ui::Stateful<folo_ui::Div> {
        div()
            .id(id)
            .w(px(crate::theme::layout::DESKTOP_CAPTION_BUTTON))
            .h_full()
            .window_control_area(area)
            .occlude()
            .capture_any_mouse_down(self.leave_kb(cx))
            .when(fullscreen, |d| match area {
                WindowControlArea::Min => d.on_click(|_, w, _| w.minimize_window()),
                WindowControlArea::Max => d.on_click(|_, w, _| w.toggle_fullscreen()),
                WindowControlArea::Close => d.on_click(cx.listener(|this, _, w, cx| {
                    if this.should_close(w, cx) {
                        w.remove_window();
                    }
                })),
                WindowControlArea::Drag => d,
            })
    }

    /// Bare window caption drag band and buttons placed over overlay scrims so window chrome stays usable.
    pub fn caption_controls(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> folo_ui::Stateful<folo_ui::Div> {
        let fullscreen = window.is_fullscreen();
        titlebar_row()
            .id("caption-controls")
            .absolute()
            .top_0()
            .left_0()
            .right_0()
            .child(
                div()
                    .id("caption-drag")
                    .flex_1()
                    .h_full()
                    .window_control_area(WindowControlArea::Drag)
                    .occlude()
                    .capture_any_mouse_down(self.leave_kb(cx)),
            )
            .children(
                [
                    ("caption-min", WindowControlArea::Min),
                    ("caption-max", WindowControlArea::Max),
                    ("caption-close", WindowControlArea::Close),
                ]
                .map(|(id, area)| self.caption_button(id, area, fullscreen, cx)),
            )
    }

    fn breadcrumbs(&self) -> Vec<(SharedString, Option<Route>)> {
        match &self.route {
            Route::Dataset(id) => {
                vec![("Datasets".into(), Some(Route::Datasets)), (self.store.dataset_name(id).into(), None)]
            }
            Route::Run(id) => vec![
                ("Runs".into(), Some(Route::Runs)),
                (self.store.run(id).map_or_else(|| id.clone(), |r| r.name.clone()).into(), None),
            ],
            Route::RunCompare => vec![("Runs".into(), Some(Route::Runs)), ("Compare".into(), None)],
            Route::Model(id) => vec![
                ("Models".into(), Some(Route::Models)),
                (self.store.model(id).map_or_else(|| id.clone(), |m| m.name.clone()).into(), None),
            ],
            Route::ModelCompare => vec![("Models".into(), Some(Route::Models)), ("Compare".into(), None)],
            Route::Bench(id) => {
                vec![("Benchmarks".into(), Some(Route::Benches)), (self.bench_name(id).into(), None)]
            }
            Route::BenchEntry(b, e) => vec![
                ("Benchmarks".into(), Some(Route::Benches)),
                (self.bench_name(b).into(), Some(Route::Bench(b.clone()))),
                (self.bench_entry_name(b, e).into(), None),
            ],
            Route::BenchCompare(b) => vec![
                ("Benchmarks".into(), Some(Route::Benches)),
                (self.bench_name(b).into(), Some(Route::Bench(b.clone()))),
                ("Compare".into(), None),
            ],
            Route::LabelJob(id) => {
                vec![("Labeling".into(), Some(Route::LabelJobs)), (self.label_job_name(id).into(), None)]
            }
            _ => vec![],
        }
    }
}
