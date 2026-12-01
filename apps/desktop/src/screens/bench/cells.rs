//! Table cells the benchmark tables share: names with badges, numbers, deltas, and bars.

use folo_ui::{
    AnyElement, Div, FontWeight, Hsla, IntoElement, ParentElement, StatefulInteractiveElement, Styled,
    Window, px,
};

use super::leaderboard::delta_text;
use super::{Str, grow, hstack, id_div, sm, sm_tnum, tip0, w_fix};
use crate::theme::Theme;
use crate::ui::*;

/// A name, its status (the table form: glyph and plain word) and its badges on one line `width` px
/// wide. folo-ui truncates text only against a width it knows, so the name gets one: its own width,
/// or what the status and badges leave of the line. `id` keys the status mark's animation.
pub(super) fn name_with_badges(
    t: &Theme,
    window: &mut Window,
    name: &str,
    status: Option<(StatusKind, &str)>,
    badges: &[(&str, Tone, Option<String>)],
    width: f32,
    id: &str,
) -> Div {
    let mut measure =
        |s: &str| f32::from(crate::charts::text_width(window, s, crate::theme::ty::SM.size)) * 1.04;
    let status_w = status.map_or(0., |(_, w)| measure(w) + 22.);
    let badge_w: f32 = badges.iter().map(|(l, _, _)| measure(l) + 20.).sum::<f32>() + status_w;
    let (full_w, avail_w) = (measure(name) + 2., (width - badge_w).max(48.));
    let name_w = full_w.min(avail_w);
    let name_text =
        sm(t.text_primary, name.to_string()).font_weight(FontWeight::MEDIUM).w(px(name_w)).ellipsis();
    let name_el: AnyElement = if full_w > avail_w + 0.5 {
        id_div(format!("{id}-name"))
            .w(px(name_w))
            .tooltip(tip0(name.to_string()))
            .child(name_text)
            .into_any_element()
    } else {
        name_text.into_any_element()
    };
    hstack(8.)
        .w(px(width))
        .child(name_el)
        .children(status.map(|(k, w)| status_cell(t, k, w.to_string(), format!("nb-{id}")).flex_none()))
        .children(badges.iter().enumerate().map(|(i, (l, tone, tip))| {
            let b = badge(t, l.to_string(), *tone);
            match tip {
                Some(tip) => id_div(format!("{id}-badge-{i}"))
                    .flex_none()
                    .tooltip(tip0(tip.clone()))
                    .child(b)
                    .into_any_element(),
                None => b.into_any_element(),
            }
        }))
}

/// The "partial" badge with its reasons on hover (`partial_why`), as Studio's.
pub(super) fn partial_badge(t: &Theme, why: String, id: String) -> AnyElement {
    id_div(id).flex_none().tooltip(tip0(why)).child(badge(t, "partial", Tone::Neutral)).into_any_element()
}

pub(super) fn num_cell(w: f32, content: impl IntoElement) -> Div {
    w_fix(w).flex().justify_end().child(content)
}

pub(super) fn tnum_cell(w: f32, color: Hsla, value: impl Str) -> Div {
    num_cell(w, sm_tnum(color, value))
}

pub(super) fn tnum_right(w: f32, color: Hsla, value: impl Str) -> Div {
    sm_tnum(color, value).w(px(w)).flex_none().flex().justify_end()
}

/// Formatted `+/-` delta against a baseline, coloured semantically (`higher_is_better` flips polarity).
pub(super) fn delta_el(t: &Theme, val: f32, base: f32, decimals: usize, higher_is_better: bool) -> Div {
    let (label, raw) = delta_text(val, base, decimals);
    let tone = match (higher_is_better, raw) {
        (false, Tone::Success) => Tone::Danger,
        (false, Tone::Danger) => Tone::Success,
        (_, other) => other,
    };
    sm_tnum(if tone == Tone::Neutral { t.text_tertiary } else { tone.colors(t).1 }, label)
}

/// A labelled bar: a 0..=1 value as a filled track with its text on the right.
pub(super) fn bar_row(t: &Theme, label: impl Str, frac: f32, value: String, color: Hsla) -> Div {
    hstack(12.)
        .h(px(28.))
        .child(sm(t.text_secondary, label).w(px(140.)).flex_none().ellipsis())
        .child(grow().child(progress(t, frac, color, 6.)))
        .child(tnum_right(56., t.text_primary, value))
}
