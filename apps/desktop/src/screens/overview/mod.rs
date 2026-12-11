//! Overview: the live run, the machine, recent runs, best models and datasets at a glance.

mod datasets;
mod getting_started;
mod idle;
mod live;
mod page;
mod tables;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{Div, InteractiveElement, ParentElement, SharedString, Styled, px};

use crate::api::SystemInfo;
use crate::theme::{Theme, radius};
use crate::ui::bytes;

#[cfg(test)]
pub(crate) use datasets::card_facts;
pub(crate) use datasets::dataset_problem;

pub(in crate::screens) mod kit {
    use std::rc::Rc;

    use folo_ui::prelude::FluentBuilder;
    use folo_ui::{
        AnyElement, AnyView, Context, Div, Entity, Focusable, FontWeight, Hsla, IntoElement, ParentElement,
        SharedString, Stateful, StatefulInteractiveElement, Styled, Window, div, px,
    };

    use crate::app::{FoloApp, act};
    use crate::controls::Btn;
    use crate::theme::{Theme, radius, ty};
    use crate::ui::{StyledExt, Tone, empty_state, panel, text};

    pub trait Str: Into<SharedString> {}
    impl<T: Into<SharedString>> Str for T {}
    pub trait AppFn: Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static {}
    impl<F: Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static> AppFn for F {}
    pub trait IdxFn: Fn(&mut FoloApp, usize, &mut Context<FoloApp>) + 'static {}
    impl<F: Fn(&mut FoloApp, usize, &mut Context<FoloApp>) + 'static> IdxFn for F {}

    pub type S = Stateful<Div>;
    pub type Opt = Option<&'static str>;
    pub type SelOpts = Vec<(SharedString, Option<SharedString>)>;
    type Cx<'b> = Context<'b, FoloApp>;

    pub trait ScreenDivExt: Styled {
        fn pad_xy(self, x: f32, y: f32) -> Self {
            self.px(px(x)).py(px(y))
        }
        fn rule_b(self, t: &Theme) -> Self {
            self.border_b_1().border_color(t.line_subtle)
        }
        fn rule_t(self, t: &Theme) -> Self {
            self.border_t_1().border_color(t.line_subtle)
        }
        fn rule_l(self, t: &Theme) -> Self {
            self.border_l_1().border_color(t.line_subtle)
        }
        fn grow(self) -> Self {
            self.flex_1().min_w_0()
        }
        fn med(self) -> Self {
            self.font_weight(FontWeight::MEDIUM)
        }
        fn nw(self) -> Self {
            self.whitespace_nowrap()
        }
        fn wrap(self) -> Self {
            self.whitespace_normal()
        }
    }
    impl<T: Styled> ScreenDivExt for T {}

    pub trait ClickBgExt: StatefulInteractiveElement + Styled {
        fn click_bg(self, t: &Theme) -> Self {
            self.cursor_pointer().hover(|s| s.bg(t.bg_hover)).active(|s| s.bg(t.bg_active))
        }
    }
    impl<T: StatefulInteractiveElement + Styled> ClickBgExt for T {}

    pub fn col() -> Div {
        div().flex().flex_col()
    }
    pub fn row(g: f32) -> Div {
        div().flex().gap(px(g))
    }
    pub fn vstack(g: f32) -> Div {
        col().gap(px(g))
    }
    pub fn hstack(g: f32) -> Div {
        div().flex().items_center().gap(px(g))
    }
    pub fn hwrap(g: f32) -> Div {
        hstack(g).flex_wrap()
    }
    pub fn w_fix(w: f32) -> Div {
        div().w(px(w)).flex_none()
    }
    pub fn r_cell(w: f32, child: impl IntoElement) -> Div {
        w_fix(w).flex().justify_end().child(child)
    }
    pub fn panel_col(t: &Theme) -> Div {
        panel(t).flex().flex_col().overflow_hidden()
    }
    pub fn dot(c: Hsla) -> Div {
        div().size(px(6.)).flex_none().rounded_full().bg(c)
    }
    pub fn sm(c: Hsla, s: impl Str) -> Div {
        text(ty::SM, c).child(s.into())
    }
    pub fn sm_tnum(c: Hsla, s: impl Str) -> Div {
        text(ty::SM, c).tnum().child(s.into())
    }
    pub fn xs(c: Hsla, s: impl Str) -> Div {
        text(ty::XS, c).child(s.into())
    }
    pub fn xs_tnum(c: Hsla, s: impl Str) -> Div {
        text(ty::XS, c).tnum().child(s.into())
    }
    pub fn tip(
        s: impl Str,
        key: Option<&'static str>,
    ) -> impl Fn(&mut Window, &mut folo_ui::App) -> AnyView + 'static {
        crate::controls::tip(s, key)
    }
    pub fn tip0(s: impl Str) -> impl Fn(&mut Window, &mut folo_ui::App) -> AnyView + 'static {
        crate::controls::tip(s, None)
    }
    pub fn empty_panel(
        t: &Theme,
        ic: &'static str,
        title: &str,
        body: &str,
        tone: Tone,
        action: Option<AnyElement>,
    ) -> AnyElement {
        panel(t).child(empty_state(t, ic, title, body, tone).children(action)).into_any_element()
    }
    pub fn text_box(
        t: &Theme,
        app: &FoloApp,
        input: Entity<crate::input::TextInput>,
        mono: bool,
        h: f32,
        window: &Window,
        cx: &Context<FoloApp>,
    ) -> Div {
        let fh = input.read(cx).focus_handle(cx);
        let ring = app.ring(&fh, window);
        div()
            .relative()
            .h(px(h))
            .px(px(10.))
            .flex()
            .items_center()
            .rounded(px(radius::MD))
            .bg(t.bg_raised)
            .border_1()
            .border_color(if fh.is_focused(window) { t.accent_line } else { t.line_control })
            .when(mono, |d| d.font_family(crate::theme::MONO))
            .text_size(px(ty::SM.size))
            .when(ring, |d| d.child(crate::app::focus_ring(t, radius::MD)))
            .child(input)
    }
    pub fn sync_disabled_focus(app: &FoloApp, key: &'static str, dis: bool, w: &mut Window, cx: &mut Cx<'_>) {
        let dis_key = format!("{key}-disabled");
        if dis && app.fh(key, cx).is_focused(w) {
            w.focus(&app.fh(dis_key, cx));
        } else if !dis && app.fh(&dis_key, cx).is_focused(w) {
            w.focus(&app.fh(key, cx));
        }
    }

    pub struct ScreenUi<'a, 'w, 'c, 'b> {
        pub app: &'a FoloApp,
        pub w: &'w Window,
        pub cx: &'c mut Cx<'b>,
    }

    impl ScreenUi<'_, '_, '_, '_> {
        pub fn btn(&mut self, k: &str, l: impl Str, kind: Btn, ic: Opt, f: impl AppFn) -> S {
            self.app.button(k, l, kind, ic, self.w, self.cx, act(f))
        }
        pub fn sec(&mut self, k: &str, l: impl Str, ic: Opt, f: impl AppFn) -> S {
            self.btn(k, l, Btn::Secondary, ic, f)
        }
        pub fn pri(&mut self, k: &str, l: impl Str, ic: Opt, f: impl AppFn) -> S {
            self.btn(k, l, Btn::Primary, ic, f)
        }
        pub fn dis(&mut self, k: &str, l: impl Str, kind: Btn, ic: Opt, why: &'static str) -> S {
            self.app.button_disabled(k, l, kind, ic, why, self.w, self.cx)
        }
        pub fn opt(&mut self, k: &str, l: impl Str, kind: Btn, ic: Opt, off: Opt, f: impl AppFn) -> S {
            match off {
                Some(why) => self.dis(k, l, kind, ic, why),
                None => self.btn(k, l, kind, ic, f),
            }
        }
        pub fn opt_tip(
            &mut self,
            k: &str,
            l: impl Str,
            kind: Btn,
            ic: Opt,
            off: Opt,
            h: (impl Str, Opt),
            f: impl AppFn,
        ) -> S {
            match off {
                Some(why) => self.dis(k, l, kind, ic, why),
                None => self.btn(k, l, kind, ic, f).tooltip(tip(h.0, h.1)),
            }
        }
        pub fn ico(&mut self, k: &str, ic: &'static str, hint: &'static str, f: impl AppFn) -> S {
            self.app.icon_button(k, ic, hint, self.w, self.cx, act(f))
        }
        pub fn seg(&mut self, k: &'static str, items: &[&str], sel: usize, f: impl IdxFn) -> S {
            self.app.segmented(k, items, sel, self.w, self.cx, Rc::new(move |this, i, _, cx| f(this, i, cx)))
        }
        pub fn select(
            &mut self,
            k: &'static str,
            cur: SharedString,
            o: SelOpts,
            sel: usize,
            f: impl IdxFn,
        ) -> AnyElement {
            self.app
                .select(k, cur, o, sel, self.w, self.cx, Rc::new(move |this, i, _, cx| f(this, i, cx)))
                .into_any_element()
        }
        pub fn switch(&mut self, k: &'static str, on: bool, f: impl AppFn) -> S {
            self.app.switch(k, on, self.w, self.cx, act(f))
        }
        pub fn chip(
            &mut self,
            k: &str,
            l: impl Str,
            on: bool,
            dot: Option<u32>,
            n: Option<u64>,
            f: impl AppFn,
        ) -> S {
            self.app.chip(k, l, on, dot, n, self.w, self.cx, act(f))
        }
        pub fn bind(&mut self, el: S, k: &str, rad: f32, f: impl AppFn) -> S {
            self.app.bind(el, k, rad, self.w, self.cx, act(f))
        }
        pub fn bind_any(&mut self, el: S, k: &str, rad: f32, f: impl AppFn) -> AnyElement {
            self.bind(el, k, rad, f).into_any_element()
        }
        pub fn failed_row(&mut self, t: &Theme, msg: impl Str, k: &str, f: impl AppFn) -> AnyElement {
            let retry = self.sec(k, "Retry", Some("icons/refresh-cw.svg"), f);
            hstack(16.)
                .p(px(16.))
                .justify_between()
                .child(sm(t.danger_text, msg).grow())
                .child(retry)
                .into_any_element()
        }
    }

    impl FoloApp {
        pub(in crate::screens) fn kit<'a, 'w, 'c, 'b>(
            &'a self,
            w: &'w Window,
            cx: &'c mut Cx<'b>,
        ) -> ScreenUi<'a, 'w, 'c, 'b> {
            ScreenUi { app: self, w, cx }
        }
    }
}

pub(super) use kit::*;

pub(super) fn ov_panel(t: &Theme) -> Div {
    panel_col(t).grow()
}
pub(super) fn ov_table_head(t: &Theme) -> Div {
    hstack(12.).h(px(32.)).px(px(16.)).bg(t.bg_hover).rule_b(t)
}
pub(super) fn ov_table_row(t: &Theme, key: &str, focus_text: Option<String>) -> S {
    hstack(12.)
        .id(SharedString::from(key.to_string()))
        .when_some(focus_text, |d, s| d.child(crate::controls::focus_tip(t, s, 36.)))
        .h(px(36.))
        .mx(px(4.))
        .px(px(12.))
        .rounded(px(radius::MD))
        .click_bg(t)
}
pub(super) fn mem_meter_data(s: &SystemInfo) -> (f32, String) {
    let frac = s.memory.used_bytes as f32 / s.memory.total_bytes.max(1) as f32;
    let ((used, _), (total, unit)) = (bytes(s.memory.used_bytes), bytes(s.memory.total_bytes));
    (frac, format!("{used} / {total} {unit}"))
}
