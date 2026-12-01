//! Underline tabs for page sections with keyboard ←/→/Home/End navigation.

use folo_ui::{
    Context, Div, FontWeight, InteractiveElement, IntoElement, KeyDownEvent, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::focus::has_cmd_mods;
use super::select::OnSelect;
use crate::app::{FoloApp, act};
use crate::theme::{radius, size as tsize, theme, ty};
use crate::ui::ui_ext::LayoutExt;
use crate::ui::*;

pub struct Tab {
    pub label: SharedString,
    pub meta: Option<SharedString>,
}

impl Tab {
    pub fn new(label: impl Into<SharedString>, meta: Option<String>) -> Self {
        Tab { label: label.into(), meta: meta.map(Into::into) }
    }
}

impl FoloApp {
    pub fn tabs(
        &self,
        key: &str,
        tabs: Vec<Tab>,
        selected: usize,
        window: &Window,
        cx: &mut Context<Self>,
        on_select: OnSelect,
    ) -> Div {
        let (t, n) = (theme(cx), tabs.len().max(1));
        let items: Vec<_> = tabs
            .into_iter()
            .enumerate()
            .map(|(i, tab)| {
                let (on, id) = (i == selected, format!("{key}-{i}"));
                let (keys, f, tab_key) = (on_select.clone(), on_select.clone(), key.to_string());
                let el = div()
                    .id(SharedString::from(id.clone()))
                    .h(px(tsize::CONTROL_LG))
                    .row()
                    .border_b_2()
                    .border_color(if on { t.text_primary } else { folo_ui::transparent_black() })
                    .cursor_pointer()
                    .child(
                        div()
                            .id(SharedString::from(format!("{id}-in")))
                            .h(px(26.))
                            .px(px(6.))
                            .row()
                            .gap(px(6.))
                            .rounded(px(radius::SM))
                            .hover(|s| s.bg(t.bg_hover))
                            .active(|s| s.bg(t.bg_active))
                            .child(
                                text(ty::BASE, if on { t.text_primary } else { t.text_secondary })
                                    .font_weight(FontWeight::MEDIUM)
                                    .whitespace_nowrap()
                                    .child(tab.label),
                            )
                            .children(tab.meta.map(|m| {
                                text(ty::BASE, t.text_tertiary).tnum().whitespace_nowrap().child(m)
                            })),
                    )
                    .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, window, cx| {
                        if has_cmd_mods(ev) {
                            return;
                        }
                        let next = match ev.keystroke.key.as_str() {
                            "left" => (i + n - 1) % n,
                            "right" => (i + 1) % n,
                            "home" => 0,
                            "end" => n - 1,
                            _ => return,
                        };
                        cx.stop_propagation();
                        if next != i {
                            keys(this, next, window, cx);
                            window.focus(&this.fh(format!("{tab_key}-{next}"), cx));
                            cx.notify();
                        }
                    }));
                self.bind(
                    el,
                    &id,
                    radius::SM,
                    window,
                    cx,
                    act(move |this, w, cx| (f(this, i, w, cx), cx.notify()).0),
                )
                .into_any_element()
            })
            .collect();
        div().flex().gap(px(12.)).children(items)
    }
}

#[cfg(test)]
mod tests {
    use super::super::key_tests::{focus_and_frame, nav, press};
    use crate::app::Route;
    use crate::app::tests::{drive, open};
    use crate::bench::BenchTab;

    #[test]
    fn arrows_and_home_end_move_between_tabs_and_focus_follows() {
        let (mut app, window) = open();
        nav(&mut app, window, Route::Bench("bn_3c90".into()));
        app.run_until_idle();
        app.frame(window.into());
        focus_and_frame(&mut app, window, "bench-tab-0");
        press(&mut app, window, "right");
        drive(&mut app, window, |this, w, cx| {
            assert_eq!(this.bench.tab, BenchTab::Plan);
            assert!(this.fh("bench-tab-1", cx).is_focused(w));
        });
        for (key, want) in [
            ("end", BenchTab::Loops),
            ("right", BenchTab::Leaderboard),
            ("left", BenchTab::Loops),
            ("home", BenchTab::Leaderboard),
        ] {
            press(&mut app, window, key);
            assert_eq!(drive(&mut app, window, |this, _, _| this.bench.tab), want);
        }
    }
}
