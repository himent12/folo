//! Typography, layout extensions, inline rich text, icons, ellipses, links, meta rows, and keycaps.

use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{Div, FontFeatures, FontWeight, Hsla, ParentElement, SharedString, Styled, Svg, div, px, svg};

use crate::theme::{MONO, SANS, Theme, TypeStep, radius, ty};

pub fn weight(w: u16) -> FontWeight {
    FontWeight(w as f32)
}

pub trait StyledExt: Styled + Sized {
    /// Tabular numerals for stable live counters and table columns.
    fn tnum(mut self) -> Self {
        self.text_style().get_or_insert_with(Default::default).font_features =
            Some(FontFeatures(Arc::new(vec![("tnum".into(), 1)])));
        self
    }

    fn step(self, s: TypeStep) -> Self {
        self.text_size(px(s.size)).line_height(px(s.line)).font_weight(weight(s.weight))
    }
}

impl<T: Styled> StyledExt for T {}

use super::ui_ext::LayoutExt;

/// Sans text at a type step.
pub fn text(s: TypeStep, color: Hsla) -> Div {
    div().font_family(SANS).step(s).text_color(color)
}

/// Sentence-case section heading.
pub fn overline(t: &Theme, label: &str) -> Div {
    text(ty::SM, t.text_tertiary).font_weight(FontWeight::MEDIUM).child(label.to_string())
}

/// Single-line metric or field label.
pub fn caption(t: &Theme, label: &str) -> Div {
    overline(t, label).whitespace_nowrap()
}

/// Centred text where `` `backticked` `` spans render as inline mono code chips.
pub fn rich(t: &Theme, s: TypeStep, color: Hsla, content: &str) -> Div {
    let (sans, mono) = (folo_ui::font(SANS), folo_ui::font(MONO));
    let (mut out, mut runs) = (String::new(), Vec::new());
    for (i, part) in content.split('`').enumerate() {
        if part.is_empty() {
            continue;
        }
        let code = i % 2 == 1;
        let seg =
            if code { format!("\u{a0}{}\u{a0}", part.replace(' ', "\u{a0}")) } else { part.to_string() };
        runs.push(folo_ui::TextRun {
            len: seg.len(),
            font: if code { mono.clone() } else { sans.clone() },
            color: if code { t.text_primary } else { color },
            background_color: code.then_some(t.bg_active),
            underline: None,
            strikethrough: None,
        });
        out.push_str(&seg);
    }
    div()
        .text_size(px(s.size))
        .line_height(px(s.line))
        .text_color(color)
        .text_center()
        .child(folo_ui::StyledText::new(out).with_runs(runs))
}

pub fn icon(path: &'static str, size: f32, color: Hsla) -> Svg {
    svg().path(path).size(px(size)).flex_none().text_color(color)
}

/// Inline action link with secondary ink and trailing chevron.
pub fn inline_link(t: &Theme, label: impl Into<SharedString>) -> Div {
    div().row().gap(px(2.)).child(text(ty::SM, t.text_secondary).child(label.into())).child(icon(
        "icons/chevron-right.svg",
        12.,
        t.text_secondary,
    ))
}

/// Single-line ellipsis that re-measures at flex widths (preferred over `.truncate()`).
pub trait Ellipsis: Styled + Sized {
    fn ellipsis(self) -> Self {
        self.overflow_hidden().whitespace_normal().line_clamp(1).text_ellipsis()
    }
}

impl<T: Styled> Ellipsis for T {}

/// Metadata line: fixed `lead` + optional `tag`, followed by ellipsized `" · "`-joined `rest`.
pub fn meta_row(
    size: TypeStep,
    color: Hsla,
    lead: impl Into<SharedString>,
    tag: Option<folo_ui::Stateful<Div>>,
    rest: &[String],
) -> Div {
    let rest: Vec<&str> = rest.iter().map(String::as_str).filter(|s| !s.is_empty()).collect();
    div()
        .w_full()
        .row()
        .gap(px(4.))
        .min_w_0()
        .child(text(size, color).flex_none().whitespace_nowrap().child(lead.into()))
        .children(tag)
        .when(!rest.is_empty(), |d| {
            d.child(
                text(size, color)
                    .flex_1()
                    .min_w_0()
                    .ml(px(-4.))
                    .ellipsis()
                    .child(format!(" · {}", rest.join(" · "))),
            )
        })
}

/// Keycap for shortcut hints.
pub fn kbd(t: &Theme, key: impl Into<SharedString>) -> Div {
    text(ty::SM, t.text_secondary)
        .font_weight(FontWeight::MEDIUM)
        .h(px(18.))
        .min_w(px(18.))
        .px(px(4.))
        .center()
        .flex_none()
        .rounded(px(radius::SM))
        .bg(t.bg_active)
        .border_1()
        .border_color(t.line_subtle)
        .child(key.into())
}

/// Row of keycaps (`"Ctrl"`, `"K"`).
pub fn shortcut(t: &Theme, keys: &[&str]) -> Div {
    div().row().gap(px(3.)).children(keys.iter().map(|k| kbd(t, k.to_string())))
}

/// Monospace path wrapped after path separators to fit `width`.
pub fn path_text(window: &mut folo_ui::Window, s: TypeStep, color: Hsla, path: &str, width: f32) -> Div {
    let lines = path_lines(path, width, |p| crate::charts::mono_width(window, p, s.size) / px(1.));
    div()
        .w_full()
        .min_w_0()
        .col()
        .children(lines.into_iter().map(|l| text(s, color).font_family(MONO).whitespace_normal().child(l)))
}

/// Split `path` into lines ≤ `width` ending after `/` or `\` separators.
pub fn path_lines(path: &str, width: f32, mut width_of: impl FnMut(&str) -> f32) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for seg in path.split_inclusive(['\\', '/']) {
        match lines.last_mut() {
            Some(line) if width_of(&format!("{line}{seg}")) <= width => line.push_str(seg),
            _ => lines.push(seg.to_string()),
        }
    }
    lines
}

#[cfg(test)]
mod path_tests {
    use super::path_lines;

    #[test]
    fn a_path_wraps_after_a_separator_never_inside_a_name() {
        let lines = |p: &str| path_lines(p, 24., |s| s.chars().count() as f32);
        assert_eq!(
            lines(r"D:\folo-ux\data2-v-desktop-e2e\datasets\shapes"),
            [r"D:\folo-ux\", r"data2-v-desktop-e2e\", r"datasets\shapes"]
        );
        assert_eq!(lines("/srv/folo/datasets/x"), ["/srv/folo/datasets/x"]);
        assert_eq!(
            lines(r"D:\a-very-long-folder-name-indeed\x"),
            [r"D:\", r"a-very-long-folder-name-indeed\", "x"]
        );
    }
}
