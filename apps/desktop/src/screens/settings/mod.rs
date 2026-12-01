//! Settings: connection, device throughput, appearance, keyboard shortcuts and about.

mod appearance;
mod cloud;
mod page;
mod throughput;

use folo_ui::{AnyElement, Context, Div, InteractiveElement, IntoElement, ParentElement, Styled, div, px};

use crate::app::FoloApp;
pub(super) use crate::screens::overview::kit::*;
use crate::theme::{Theme, ty};
use crate::ui::{rich, text};

pub(super) fn help_rich(t: &Theme, s: &str) -> AnyElement {
    rich(t, ty::SM, t.text_tertiary, s).text_left().into_any_element()
}

pub(super) fn settings_row(t: &Theme, title: &str, help: AnyElement, control: AnyElement) -> Div {
    hstack(24.)
        .w_full()
        .justify_between()
        .pad_xy(16., 8.)
        .min_h(px(56.))
        .rule_b(t)
        .child(
            vstack(2.)
                .grow()
                .child(text(ty::BASE, t.text_primary).med().child(title.to_string()))
                .child(help),
        )
        .child(div().flex_none().flex().justify_end().child(control))
}

pub(super) fn retry_anchor(app: &FoloApp, k: &str, shown: bool, cx: &mut Context<FoloApp>) -> Option<Div> {
    app.passing_stop(k, shown, cx).filter(|_| !shown).map(|fh| div().track_focus(&fh))
}
