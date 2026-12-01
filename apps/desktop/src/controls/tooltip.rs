//! Tooltips: hover tips, focus tips, help icons, and ellipsized-label disclosure.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, AnyView, AppContext, Context, Div, InteractiveElement, IntoElement, ParentElement, Render,
    SharedString, Stateful, StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::app::{FoloApp, focus_ring};
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::ui_ext::LayoutExt;
use crate::ui::*;

pub struct Tip(pub SharedString, pub Option<SharedString>);

impl Render for Tip {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = theme(cx);
        div().p(px(4.)).child(
            div()
                .row()
                .gap(px(8.))
                .px(px(8.))
                .py(px(5.))
                .overlay_box(&t, radius::MD)
                .shadow(t.shadow_md())
                .child(text(ty::SM, t.text_primary).max_w(px(280.)).child(self.0.clone()))
                .when_some(self.1.clone(), |d, k| d.child(text(ty::SM, t.text_tertiary).child(k))),
        )
    }
}

pub fn tip(
    text: impl Into<SharedString>,
    keys: Option<&'static str>,
) -> impl Fn(&mut Window, &mut folo_ui::App) -> AnyView + 'static {
    let text: SharedString = text.into();
    move |_, cx| cx.new(|_| Tip(text.clone(), keys.map(Into::into))).into()
}

fn overlay_popover(priority: usize, body: Div) -> impl IntoElement {
    folo_ui::deferred(folo_ui::anchored().snap_to_window_with_margin(px(8.)).child(body))
        .with_priority(priority)
}

impl FoloApp {
    pub fn help_icon(
        &self,
        key: &str,
        help: &'static str,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let shown = self.ring(&self.fh(key.to_string(), cx), window);
        let el = div()
            .id(SharedString::from(key.to_string()))
            .relative()
            .size(px(28.))
            .m(px(-4.))
            .center()
            .flex_none()
            .rounded(px(radius::SM))
            .cursor_default()
            .hover(|s| s.bg(t.bg_hover))
            .tooltip(tip(help, None))
            .child(icon("icons/info.svg", 12., t.text_tertiary))
            .when(shown, |d| {
                d.child(
                    div().absolute().top(px(28.)).left(px(-4.)).child(overlay_popover(
                        1,
                        div()
                            .w(px(260.))
                            .p(px(8.))
                            .overlay_box(&t, radius::MD)
                            .shadow(t.shadow_md())
                            .child(text(ty::SM, t.text_primary).child(help)),
                    )),
                )
            });
        self.bind(el, key, radius::SM, window, cx, std::rc::Rc::new(|_, _, _| {})).into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn disclose(
        &self,
        el: Stateful<Div>,
        key: &str,
        full: impl Into<SharedString>,
        long: bool,
        below: f32,
        tab_stop: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        if !long {
            return el;
        }
        let (t, full, fh) = (theme(cx), full.into(), self.fh(key.to_string(), cx));
        let ring = self.ring(&fh, window);
        el.relative()
            .tooltip(tip(full.clone(), None))
            .when(tab_stop, |d| d.track_focus(&fh))
            .when(ring && tab_stop, |d| d.child(focus_ring(&t, radius::SM)))
            .when(ring, |d| d.child(focus_tip(&t, full, below)))
    }
}

pub fn focus_tip(t: &Theme, text_: impl Into<SharedString>, below: f32) -> Div {
    div().absolute().top(px(below + 6.)).left_0().w(px(320.)).child(overlay_popover(
        3,
        div()
            .px(px(8.))
            .py(px(4.))
            .overlay_box(t, radius::SM)
            .shadow(t.shadow_lg())
            .max_w(px(320.))
            .child(text(ty::SM, t.text_secondary).whitespace_normal().child(text_.into())),
    ))
}
