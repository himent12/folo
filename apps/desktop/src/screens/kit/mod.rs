//! Shared zero-wrapper layout, text, sorting, and formatting helpers used across screens.

mod ui;
pub use ui::*;

/// Common `folo_ui` types and traits plus ubiquitous `kit`, `ui`, `theme`, and `app` helpers
/// imported across screens and overlays.
pub mod prelude {
    pub use super::{
        ClickBgExt, El, S, SelOpts, Str, action_cell, chevron_icon, chevron_up_down, class_name, col,
        compare_chip_frame, danger_retry_panel, dense_table_panel, dense_table_row, dense_th_row, ell_sm,
        empty_panel, error_note, fit_cols, fmt_pair, form_field, hbetween, hrow, hstack, hwrap,
        loading_panel, mono_sm, muted_wrap, named_slug, nbsp_count, panel_col, panel_sub, passing_anchor,
        right_tnum, row, selectable_row, sm, sm_tnum, sm_wrap, table_head, th_cells, titled_loading_panel,
        tnum_cell, toned_empty_panel, vstack, w_fix, xs, xs_tnum, xs_wrap,
    };
    pub(crate) use super::{RowKeys, elems};
    pub(crate) use crate::app::Cx;
    pub use crate::app::{FoloApp, Route, act};
    pub use crate::controls::Btn;
    pub use crate::store::Load;
    pub use crate::theme::{Theme, radius, space, theme, ty};
    pub use crate::ui::*;
    pub use folo_ui::prelude::FluentBuilder;
    pub use folo_ui::{
        AnyElement, Context, Div, FontWeight, Hsla, InteractiveElement, IntoElement, ParentElement, Pixels,
        SharedString, Stateful, StatefulInteractiveElement, Styled, Window, div, px,
    };
}

use std::cmp::Ordering;
use std::fmt::Display;
use std::rc::Rc;

use folo_ui::{AnyView, Entity, Focusable};

use crate::api::{LabelAgent, LabelAgentId, LabelUsage, WorldActionSpace};
use crate::app::FoloApp;
use crate::theme::{Theme, radius, size, space, ty};
use crate::ui::{
    ChildExt, Ellipsis, LayoutExt, StyledExt, Tone, badge, counted, empty_state, icon, int, panel,
    panel_header, text,
};
use prelude::*;

/// Builds a `Vec<AnyElement>` from heterogeneous `IntoElement` items.
macro_rules! elems {
    ($($e:expr),* $(,)?) => { vec![$($e.any()),*] };
}
pub(crate) use elems;

/// Defines a small CLI option enum with `ALL`, `LABELS`, `label()`, and optional `cli_value()`.
macro_rules! cli_enum {
    ($(#[$meta:meta])* pub enum $name:ident { $( $(#[$vm:meta])* $var:ident => $lbl:literal ),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
        pub enum $name { $($(#[$vm])* $var,)+ }
        impl $name {
            pub const ALL: [Self; [$($lbl),+].len()] = [$(Self::$var),+];
            pub const LABELS: [&'static str; [$($lbl),+].len()] = [$($lbl),+];
            #[allow(dead_code)]
            pub fn label(self) -> &'static str { Self::LABELS[self as usize] }
        }
    };
    ($(#[$meta:meta])* pub enum $name:ident { $( $(#[$vm:meta])* $var:ident => ($lbl:literal, $cli:literal) ),+ $(,)? }) => {
        crate::screens::kit::cli_enum!($(#[$meta])* pub enum $name { $( $(#[$vm])* $var => $lbl ),+ });
        impl $name {
            pub fn cli_value(self) -> &'static str { [$($cli),+][self as usize] }
        }
    };
}
pub(crate) use cli_enum;

/// Defines a responsive optional-column set backed by [`fit_prefix`] and [`fixed_cols_width`].
macro_rules! cols_spec {
    ($vis:vis struct $name:ident {
        base: [$($base:expr),+ $(,)?],
        min: $min:expr,
        optional: [$($field:ident : $w:expr),+ $(,)?] $(,)?
    }) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        $vis struct $name { $($vis $field: bool,)+ }
        impl $name {
            const BASE: [f32; [$($base),+].len()] = [$($base),+];
            $vis fn fit(content: f32) -> Self {
                let n = crate::screens::kit::fit_prefix(content, &Self::BASE, &[$($w),+], $min);
                let mut i = 0usize;
                Self { $($field: { i += 1; n >= i },)+ }
            }
            fn fixed(&self) -> f32 {
                crate::screens::kit::fixed_cols_width(&Self::BASE, &[$((self.$field, $w)),+])
            }
        }
    };
}
pub(crate) use cols_spec;

pub trait Str: Into<SharedString> {}
impl<T: Into<SharedString>> Str for T {}
pub trait AppFn: Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static {}
impl<F: Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static> AppFn for F {}
pub trait IdxFn: Fn(&mut FoloApp, usize, &mut Context<FoloApp>) + 'static {}
impl<F: Fn(&mut FoloApp, usize, &mut Context<FoloApp>) + 'static> IdxFn for F {}

pub type El = AnyElement;
pub type S = Stateful<Div>;
pub type Opt = Option<&'static str>;
pub type SelOpts = Vec<(SharedString, Option<SharedString>)>;

pub trait ClickBgExt: StatefulInteractiveElement + Styled {
    fn click_bg(self, t: &Theme) -> Self {
        self.cursor_pointer().hover(|s| s.bg(t.bg_hover)).active(|s| s.bg(t.bg_active))
    }
    /// Pointer cursor with a transparent border that highlights on hover and active states.
    fn border_hover(self, t: &Theme) -> Self {
        self.cursor_pointer()
            .border_1()
            .border_color(folo_ui::transparent_black())
            .hover(|s| s.border_color(t.line_strong))
            .active(|s| s.border_color(t.text_tertiary))
    }
    fn tip(self, text: impl Str) -> Self {
        self.tooltip(tip0(text))
    }
}
impl<T: StatefulInteractiveElement + Styled> ClickBgExt for T {}

crate::impl_fns! {
    pub fn col() -> Div => div().col();
    pub fn row(g: f32) -> Div => div().flex_gap(g);
    pub fn vstack(g: f32) -> Div => col().gap(px(g));
    pub fn hstack(g: f32) -> Div => div().row().gap(px(g));
    pub fn hwrap(g: f32) -> Div => hstack(g).flex_wrap();
    pub fn hbetween(g: f32) -> Div => div().wrap_between(g);
    pub fn w_fix(w: f32) -> Div => div().w_fix(w);
    /// Right-aligned tabular numbers in a fixed column.
    pub fn tnum_cell(width: f32, color: Hsla, value: impl Str) -> Div => crate::ui::right_cell(width, sm_tnum(color, value));
    pub fn right_tnum(color: Hsla, width: f32, value: impl Str) -> Div => sm_tnum(color, value).w_fix(width).text_right();
    pub fn epoch_tick(x: f32) -> String => format!("{}", x.round().max(0.) as u32);
    pub fn panel_col(t: &Theme) -> Div => panel(t).col().overflow_hidden();
    pub fn hrow(t: &Theme, gap: f32, pad_x: f32) -> Div => hstack(gap).px(px(pad_x)).rule_b(t);
    pub fn table_head(t: &Theme, gap: f32, pad_x: f32) -> Div => hrow(t, gap, pad_x).h(px(36.)).bg(t.bg_hover);
    pub fn panel_sub(t: &Theme, title: &str, sub: impl Str) -> Div => panel(t).child(panel_header(t, title).child(sm(t.text_tertiary, sub)));
    pub fn loading_panel(t: &Theme, id: &str, rows: usize) -> El => panel(t).child(super::loading_rows(t, id, rows)).any();
    pub fn titled_loading_panel(t: &Theme, header: Div, id: &str, rows: usize) -> El => panel_col(t).pair(header, super::loading_rows(t, id, rows)).any();
    pub fn dense_table_panel(t: &Theme, header: Div, head: Div, rows: Vec<El>) -> El => panel_col(t).trio(header, head, vstack(space::S_0_5).py(px(space::S_1)).children(rows)).any();
    pub fn danger_callout(t: &Theme, msg: impl Str) -> Div => div().pad(space::S_2).rad(radius::MD).bg(t.danger_muted).child(xs_wrap(t.danger_text, msg));
    pub fn sep_v(t: &Theme, h: f32) -> Div => div().w(px(1.)).h(px(h)).bg(t.line_subtle);
    pub fn eval_error_badges(t: &Theme, tp: u32, fp: u32, fn_count: u32) -> Div => hwrap(4.).child(badge(t, format!("TP {tp}"), if tp > 0 { Tone::Success } else { Tone::Neutral })).child_if(fp > 0, || badge(t, format!("FP {fp}"), Tone::Danger)).child_if(fn_count > 0, || badge(t, format!("FN {fn_count}"), Tone::Warning));
    pub fn compare_need_two(t: &Theme, chips_bar: AnyElement, title: &str, desc: &str, back_btn: impl IntoElement) -> Div => vstack(16.).pair(chips_bar, panel(t).child(empty_state(t, "icons/git-compare-arrows.svg", title, desc).child(back_btn)));
    pub fn compare_make_baseline(ids: &mut Vec<String>, id: &str) -> bool => { let Some(pos) = ids.iter().position(|x| x == id) else { return false }; let item = ids.remove(pos); ids.insert(0, item); true };
    /// Chip container for comparison bars: swatch, truncated title, and summary metric.
    pub fn compare_chip_frame(t: &Theme, bg: Hsla, border: Hsla, swatch: impl IntoElement, name: String, metric: impl IntoElement) -> Div => hstack(8.).pad_xy(10., 6.).surface_box(bg, border, radius::MD).trio(swatch, sm(t.text_primary, name).med().max_w(px(180.)).ellipsis(), metric);
    /// Danger-tinted banner panel wrapping one or more error/retry rows.
    pub fn danger_retry_panel(t: &Theme, rows: impl IntoIterator<Item = Div>) -> El => panel(t).bg(t.danger_muted).border_color(t.danger_solid).child(vstack(8.).pad_xy(16., 10.).children(rows)).any();
    /// Shared unavailable reason for coding-agent actions (Agent Labeling and RL Studio).
    pub fn agent_unavailable_reason(agents: Option<&[LabelAgent]>, selected: Option<&LabelAgent>, loading_msg: &'static str) -> Option<&'static str> => if agents.is_none() { Some(loading_msg) } else if !selected.is_some_and(|a| a.available) { Some("Install Claude Code, Codex, or Antigravity on the server") } else { None };
    /// Returns a replacement default coding agent when `current` is absent or unavailable.
    pub fn pick_default_agent(agents: &[LabelAgent], current: Option<LabelAgentId>) -> Option<&LabelAgent> => (!current.is_some_and(|id| agents.iter().any(|a| a.id == id && a.available))).then(|| agents.iter().find(|a| a.available).or_else(|| agents.first())).flatten();
}
/// Greedily enables optional columns in priority order while they fit within `content - inset`.
pub fn fit_cols<const N: usize>(
    content: f32,
    inset: f32,
    base: f32,
    gap: f32,
    widths: [f32; N],
) -> [bool; N] {
    let inner = (content - inset).max(0.);
    let mut used = base;
    widths.map(|w| {
        let ok = used + w + gap <= inner;
        if ok {
            used += w + gap;
        }
        ok
    })
}
/// Appends column headers to `row` (`w == 0.` flexes, `right` right-aligns, else left-aligns).
pub fn th_cells(row: Div, t: &Theme, cols: &[(&str, f32, bool)]) -> Div {
    row.children(cols.iter().map(|&(label, w, right)| {
        let h = crate::screens::th(t, label);
        if w == 0. {
            flex_cell(h)
        } else if right {
            right_cell(w, h)
        } else {
            fixed_cell(w, h)
        }
    }))
}

crate::impl_fns! {
    /// Inset monospace command box shared by CLI builders.
    pub fn cli_code_box(t: &Theme, cmd: impl Str, pad_x: f32, pad_y: f32) -> Div => div().pad_xy(pad_x, pad_y).surface_box(t.bg_inset, t.line_subtle, radius::MD).child(mono_sm(t.text_primary, cmd).wrap());
    /// Stacked label and control used by the World and RL forms.
    pub fn form_field(t: &Theme, label: &'static str, control: impl IntoElement) -> Div => vstack(space::S_1).pair(text(ty::SM, t.text_secondary).med().child(label), control);
    /// Dense header or data row aligned with inset, rounded rows.
    pub fn dense_table_row(t: &Theme, gap: f32) -> Div => hstack(gap).h(px(size::ROW_DENSE)).mx(px(space::S_1)).px(px(space::S_3)).rule_b(t);
    /// Dense table header row populated from `(label, width, right_aligned)` column specs.
    pub fn dense_th_row(t: &Theme, gap: f32, cols: &[(&str, f32, bool)]) -> Div => th_cells(dense_table_row(t, gap), t, cols);
    /// Selected rows keep their highlight on hover and press.
    pub fn selectable_row(t: &Theme, gap: f32, key: String, selected: bool) -> S => { let row = hstack(gap).id(key).h(px(size::ROW)).mx(px(space::S_1)).px(px(space::S_3)).rounded(px(radius::MD)); if selected { row.bg(t.bg_selected).cursor_pointer() } else { row.click_bg(t) } };
    /// Reserve a minimum width for actions without clipping their labels.
    pub fn action_cell(min_width: f32, actions: impl IntoElement) -> Div => div().min_w(px(min_width)).flex_none().flex().justify_end().child(actions);
    pub fn hover_bg<E: StatefulInteractiveElement + Styled>(t: &Theme, el: E) -> E => el.rounded(px(radius::SM)).click_bg(t);
    pub fn dot(c: Hsla) -> Div => dot_px(6., c);
    pub fn dot_px(sz: f32, c: Hsla) -> Div => div().size(px(sz)).flex_none().rounded_full().bg(c);
    pub fn sm(c: Hsla, s: impl Str) -> Div => text(ty::SM, c).child(s.into());
    pub fn sm_tnum(c: Hsla, s: impl Str) -> Div => text(ty::SM, c).tnum().child(s.into());
    pub fn sm_wrap(c: Hsla, s: impl Str) -> Div => text(ty::SM, c).wrap().child(s.into());
    pub fn muted_wrap(t: &Theme, s: impl Str) -> Div => sm_wrap(t.text_tertiary, s);
    pub fn ell_sm(c: Hsla, s: impl Str) -> Div => text(ty::SM, c).min_w_0().ellipsis().child(s.into());
    pub fn mono_sm(c: Hsla, s: impl Str) -> Div => text(ty::SM, c).mono().child(s.into());
    pub fn xs(c: Hsla, s: impl Str) -> Div => text(ty::XS, c).child(s.into());
    pub fn xs_wrap(c: Hsla, s: impl Str) -> Div => text(ty::XS, c).wrap().child(s.into());
    pub fn xs_tnum(c: Hsla, s: impl Str) -> Div => text(ty::XS, c).tnum().child(s.into());
    pub fn tip(s: impl Str, key: Option<&'static str>) -> impl Fn(&mut Window, &mut folo_ui::App) -> AnyView + 'static => crate::controls::tip(s, key);
    pub fn tip0(s: impl Str) -> impl Fn(&mut Window, &mut folo_ui::App) -> AnyView + 'static => crate::controls::tip(s, None);
    /// A neutral placeholder in a panel, optionally followed by an action.
    pub fn empty_panel(t: &Theme, ic: &'static str, title: &str, body: &str, action: Option<El>) -> El => toned_empty_panel(t, ic, title, body, Tone::Neutral, action);
    /// A panel with a status-specific placeholder and optional action.
    pub fn toned_empty_panel(t: &Theme, ic: &'static str, title: &str, body: &str, tone: Tone, action: Option<El>) -> El => panel(t).child(crate::ui::toned_empty_state(t, ic, title, body, tone).children(action)).any();
    pub fn passing_anchor(app: &FoloApp, key: &str, active: bool, cx: &mut Cx<'_>) -> Option<Div> => app.passing_stop(key, active, cx).filter(|_| !active).map(|fh| div().track_focus(&fh));
    pub fn nbsp_count(label: &str, count: impl Display) -> String => format!("{label}\u{a0}{count}");
    pub fn class_name(classes: &[String], c: usize) -> String => classes.get(c).cloned().unwrap_or_else(|| format!("class {c}"));
    /// Joins a `(value, unit)` pair from `count_si` or `bytes` with a space.
    pub fn fmt_pair((v, u): (String, &str)) -> String => format!("{v} {u}");
    /// Disclosure chevron icon path for expanded (`down`) vs collapsed (`right`) sections.
    pub fn chevron_icon(expanded: bool) -> &'static str => if expanded { "icons/chevron-down.svg" } else { "icons/chevron-right.svg" };
    /// Vertical chevron icon path (`up` vs `down`) for sort direction and expandable details.
    pub fn chevron_up_down(up: bool) -> &'static str => if up { "icons/chevron-up.svg" } else { "icons/chevron-down.svg" };
    /// Slugifies `name` when non-blank, otherwise falls back to `id`, then `fallback`.
    pub fn named_slug(name: &str, id: &str, max_len: usize, fallback: &str) -> String => slugify(if name.trim().is_empty() { id } else { name }, max_len, fallback);
}
/// Rounded inline danger notice with icon, message, and optional secondary hint.
pub fn error_note(t: &Theme, message: impl Str, hint: Option<String>) -> Div {
    div().top_row(8.).p(px(10.)).rounded(px(radius::MD)).bg(t.danger_muted).pair(
        icon("icons/circle-alert.svg", 14., t.danger_solid),
        vstack(2.)
            .min_w_0()
            .child(sm_wrap(t.danger_text, message))
            .child_some(hint, |h| sm_wrap(t.text_secondary, h)),
    )
}
/// Styled `TextInput` container shared by screens, bench forms, and modal dialogs.
#[allow(clippy::too_many_arguments)]
pub fn input_box(
    t: &Theme,
    app: &FoloApp,
    input: Entity<crate::input::TextInput>,
    h: f32,
    pad_x: f32,
    text_sz: f32,
    mono: bool,
    bad: bool,
    window: &Window,
    cx: &Context<FoloApp>,
) -> Div {
    let fh = input.read(cx).focus_handle(cx);
    let border = if bad {
        t.danger_solid
    } else if fh.is_focused(window) {
        t.accent_line
    } else {
        t.line_control
    };
    div()
        .relative()
        .h(px(h))
        .px(px(pad_x))
        .row()
        .surface_box(t.bg_raised, border, radius::MD)
        .when(mono, |d| d.mono())
        .text_size(px(text_sz))
        .when(app.ring(&fh, window), |d| d.child(crate::app::focus_ring(t, radius::MD)))
        .child(input)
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
    let focus_fh = input.read(cx).focus_handle(cx);
    input_box(t, app, input, h, 10., ty::SM.size, mono, false, window, cx).cursor_text().on_mouse_down(
        folo_ui::MouseButton::Left,
        cx.listener(move |_, _: &folo_ui::MouseDownEvent, w, cx| {
            w.focus(&focus_fh);
            w.prevent_default();
            cx.notify();
        }),
    )
}
crate::impl_fns! {
    pub fn sync_disabled_focus(app: &FoloApp, key: &'static str, dis: bool, w: &mut Window, cx: &mut Cx<'_>) => { let dis_key = format!("{key}-disabled"); if dis && app.fh(key, cx).is_focused(w) { w.focus(&app.fh(dis_key, cx)); } else if !dis && app.fh(&dis_key, cx).is_focused(w) { w.focus(&app.fh(key, cx)); } };
    /// Shell-quotes `path` or returns `tag` plus a manual replacement note if unsafe to quote.
    pub fn quote_or_note(path: &str, tag: &str) -> (String, Option<String>) => match folo_api::json::quote_path(path) { Some(q) => (q, None), None => (tag.into(), Some(format!("Replace {tag} with this path, quoted for your shell: {path}"))) };
    /// Formats a world/RL action space badge label.
    pub fn action_space_summary(space: &WorldActionSpace) -> String => match space { WorldActionSpace::Discrete { names } => format!("Discrete ({})", names.len()), WorldActionSpace::Continuous { dim, .. } => format!("Continuous ({dim}D)"), WorldActionSpace::Unknown => "Unknown".into() };
    /// Compares optional values so `None` always sorts last in both ascending and descending order.
    pub fn cmp_opt<T>(a: Option<T>, b: Option<T>, desc: bool, cmp: impl FnOnce(&T, &T) -> Ordering) -> Ordering => match (a, b) { (Some(av), Some(bv)) if desc => cmp(&bv, &av), (Some(av), Some(bv)) => cmp(&av, &bv), (Some(_), None) => Ordering::Less, (None, Some(_)) => Ordering::Greater, (None, None) => Ordering::Equal };
    pub fn cmp_opt_f32(a: Option<f32>, b: Option<f32>, desc: bool) -> Ordering => cmp_opt(a.filter(|v| v.is_finite()), b.filter(|v| v.is_finite()), desc, f32::total_cmp);
    pub fn cmp_opt_f64(a: Option<f64>, b: Option<f64>, desc: bool) -> Ordering => cmp_opt(a.filter(|v| v.is_finite()), b.filter(|v| v.is_finite()), desc, f64::total_cmp);
    /// Total fixed width of `base` columns plus enabled `opt` columns (each with 16px gap).
    pub fn fixed_cols_width(base: &[f32], opt: &[(bool, f32)]) -> f32 => base.iter().map(|w| w + 16.).sum::<f32>() + opt.iter().filter(|(on, _)| *on).map(|(_, w)| w + 16.).sum::<f32>();
}

/// Normalizes text to an ASCII lowercase hyphenated slug capped at `max_len` chars.
pub fn slugify(raw: &str, max_len: usize, fallback: &str) -> String {
    let (mut out, mut prev_dash) = (String::with_capacity(raw.len()), false);
    for ch in raw.chars().map(|c| c.to_ascii_lowercase()) {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let mut s: String = out.chars().take(max_len).collect();
    while s.ends_with('-') {
        s.pop();
    }
    if s.is_empty() { fallback.into() } else { s }
}
/// Formats coding-agent call/token/cost usage shared by Agent Labeling and RL.
pub fn format_usage(u: &LabelUsage) -> String {
    let mut parts = vec![
        counted(u.calls, "call", "calls"),
        format!("{} in / {} out tok", int(u.input_tokens), int(u.output_tokens)),
    ];
    if let Some(c) = u.cost_usd.filter(|v| v.is_finite() && *v >= 0.0) {
        parts.push(format!("${c:.3}"));
    }
    parts.join(" · ")
}

/// Counts how many optional columns (each plus 16px gap) fit alongside `base` + `reserve`.
pub fn fit_prefix(content: f32, base: &[f32], opt: &[f32], reserve: f32) -> usize {
    let mut used: f32 = base.iter().map(|w| w + 16.).sum();
    let mut n = 0;
    for &w in opt {
        if used + w + 16. + reserve > content {
            break;
        }
        used += w + 16.;
        n += 1;
    }
    n
}

/// Keyboard navigation in display order. Share one snapshot across the rendered list,
/// including across group headings. A lone row has no navigation targets.
pub(crate) struct RowKeys {
    prefix: &'static str,
    ids: Option<Rc<[String]>>,
}

impl RowKeys {
    /// Read the ids once, after the caller has sorted and filtered the displayed rows.
    pub fn new<'a>(prefix: &'static str, ids: impl Iterator<Item = &'a String>) -> Self {
        let mut ids = ids.peekable();
        let first = ids.next();
        let ids = ids.peek().is_some().then(|| first.into_iter().chain(ids).cloned().collect());
        Self { prefix, ids }
    }

    /// Only consume navigation keys that have a destination.
    pub fn at(
        &self,
        index: usize,
    ) -> impl Fn(&mut FoloApp, &folo_ui::KeyDownEvent, &mut Window, &mut Cx<'_>) + use<> {
        let (prefix, ids) = (self.prefix, self.ids.clone());
        move |app, event, window, cx| {
            let Some(ids) = &ids else { return };
            let m = &event.keystroke.modifiers;
            if m.control || m.alt || m.platform || m.shift {
                return;
            }
            let next = match event.keystroke.key.as_str() {
                "down" => index + 1,
                "up" if index > 0 => index - 1,
                "home" if index > 0 => 0,
                "end" if index + 1 < ids.len() => ids.len() - 1,
                _ => return,
            };
            if let Some(id) = ids.get(next) {
                app.focus_key_and_reveal(&format!("{prefix}-{id}"), window, cx);
                cx.stop_propagation();
            }
        }
    }
}

/// Fixed-height virtualised row window configuration (`row_h` + `gap`, optional top/bottom `pad`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct VirtualList {
    pub(crate) row_h: f32,
    pub(crate) gap: f32,
    pub(crate) pad: f32,
    pub(crate) overscan: usize,
}

impl VirtualList {
    crate::impl_fns! {
        #[inline] pub(crate) fn stride(&self) -> f32 => (self.row_h + self.gap).max(1.0);
        /// Exact total content height for `total` rows (including inter-row `gap` and top/bottom `pad`).
        pub(crate) fn total_height(&self, total: usize) -> f32 => if total == 0 { self.pad * 2.0 } else { total as f32 * self.row_h + (total - 1) as f32 * self.gap + self.pad * 2.0 };
        /// Spacer height replacing `skipped` hidden rows inside a `col(gap)` container.
        ///
        /// Replacing `k` rows and their `k` adjacent gaps with one spacer element (which itself gets one
        /// flex `gap` from its neighbour) requires `k * (row_h + gap) - gap` pixels.
        pub(crate) fn spacer_height(&self, skipped: usize) -> Option<f32> => (skipped > 0).then(|| (skipped as f32 * self.stride() - self.gap).max(0.0));
    }

    /// Visible row index window `[start..end)` for `scroll_y` and `viewport_h` (including `overscan`).
    pub(crate) fn visible_range(
        &self,
        total: usize,
        scroll_y: f32,
        viewport_h: f32,
    ) -> std::ops::Range<usize> {
        if total == 0 {
            return 0..0;
        }
        let stride = self.stride();
        let scroll_y = scroll_y.max(0.0);
        let viewport_h = viewport_h.max(stride);
        let first = ((scroll_y - self.pad).max(0.0) / stride).floor() as usize;
        let last = ((scroll_y + viewport_h - self.pad).max(0.0) / stride).ceil() as usize;
        first.saturating_sub(self.overscan).min(total)..last.saturating_add(self.overscan).min(total)
    }

    /// Computes the mounted window using the scroll handle's measured height (or `fallback_h` before
    /// first layout) with upfront scroll-offset clamping. Returns `0..total` when `accessible` is true.
    pub(crate) fn window_for(
        &self,
        total: usize,
        scroll: &folo_ui::ScrollHandle,
        fallback_h: f32,
        accessible: bool,
    ) -> std::ops::Range<usize> {
        if accessible || total == 0 {
            return 0..total;
        }
        let measured_h = f32::from(scroll.bounds().size.height);
        let viewport_h = if measured_h > 0.0 { measured_h } else { fallback_h };
        let max_scroll = (self.total_height(total) - viewport_h).max(0.0);
        let scroll_y = f32::from(-scroll.offset().y).clamp(0.0, max_scroll);
        self.visible_range(total, scroll_y, viewport_h)
    }

    /// Emits spacers and mounted rows for the union of `ranges`, preserving total scroll height.
    pub(crate) fn mount_ranges(
        &self,
        total: usize,
        mut ranges: impl AsMut<[std::ops::Range<usize>]>,
        mut build_row: impl FnMut(usize) -> AnyElement,
    ) -> Vec<AnyElement> {
        let ranges = ranges.as_mut();
        ranges.sort_by_key(|r| r.start);
        let row_cap: usize = ranges.iter().map(|r| r.end.min(total).saturating_sub(r.start.min(total))).sum();
        let mut children = Vec::with_capacity(row_cap.min(total) + ranges.len() + 2);
        let mut next = 0usize;
        for range in ranges.iter() {
            if range.is_empty() {
                continue;
            }
            let end = range.end.min(total);
            if end <= next {
                continue;
            }
            let start = range.start.max(next).min(total);
            if let Some(h) = self.spacer_height(start - next) {
                children.push(div().h(px(h)).flex_none().any());
            }
            for idx in start..end {
                children.push(build_row(idx));
            }
            next = end;
        }
        if let Some(h) = self.spacer_height(total.saturating_sub(next)) {
            children.push(div().h(px(h)).flex_none().any());
        }
        children
    }

    /// Post-layout viewport resync canvas (out of flow so it adds zero height or flex gap).
    /// Schedules one refresh if layout grows the scrollport or clamps the offset outside `built`.
    pub(crate) fn sync_viewport(
        &self,
        total: usize,
        scroll: &folo_ui::ScrollHandle,
        built: std::ops::Range<usize>,
        accessible: bool,
    ) -> Option<AnyElement> {
        (!accessible && total > 0).then(|| {
            let scroll = scroll.clone();
            let list = *self;
            folo_ui::canvas(
                move |_, window, _| {
                    let post_h = f32::from(scroll.bounds().size.height);
                    if post_h > 0.0 {
                        let post_y = f32::from(-scroll.offset().y).max(0.0);
                        let needed = list.visible_range(total, post_y, post_h);
                        if needed.start < built.start || needed.end > built.end {
                            window.on_next_frame(|w, _| w.refresh());
                        }
                    }
                },
                |_, _, _, _| {},
            )
            .absolute()
            .top(px(self.pad))
            .left(px(self.pad))
            .size_0()
            .any()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{VirtualList, fit_prefix, fixed_cols_width};

    #[test]
    fn fit_prefix_and_fixed_cols_width_respect_breakpoints() {
        let base = [100., 80.];
        let opt = [60., 70., 90.];
        let base_w = fixed_cols_width(&base, &[]);
        assert_eq!(base_w, 212.);
        assert_eq!(fit_prefix(base_w + 100., &base, &opt, 100.), 0);
        assert_eq!(fit_prefix(base_w + 176., &base, &opt, 100.), 1);
        assert_eq!(fit_prefix(base_w + 262., &base, &opt, 100.), 2);
        assert_eq!(fit_prefix(base_w + 368., &base, &opt, 100.), 3);
        assert_eq!(fixed_cols_width(&base, &[(true, 60.), (false, 70.), (true, 90.)]), base_w + 76. + 106.);
    }

    #[test]
    fn virtual_list_spacers_preserve_exact_height_with_and_without_gaps() {
        for list in [
            VirtualList { row_h: 32., gap: 0., pad: 0., overscan: 2 },
            VirtualList { row_h: 28., gap: 2., pad: 0., overscan: 2 },
            VirtualList { row_h: 32., gap: 0., pad: 4., overscan: 2 },
        ] {
            let total = 80;
            let expected = list.total_height(total);
            // Measure height of leading + mounted + middle + mounted + trailing spacers in a flex col(gap).
            let cases: [&[std::ops::Range<usize>]; 5] = [
                std::slice::from_ref(&(0..10)),
                std::slice::from_ref(&(20..30)),
                std::slice::from_ref(&(70..80)),
                &[0..1, 25..32, 79..80],
                &[0..1, 10..12, 40..48, 79..80],
            ];
            for ranges in cases {
                let mut ranges = ranges.to_vec();
                ranges.sort_by_key(|r| r.start);
                let mut child_heights = Vec::new();
                let mut next = 0usize;
                for r in ranges {
                    let end = r.end.min(total);
                    if end <= next {
                        continue;
                    }
                    let start = r.start.max(next);
                    child_heights.extend(list.spacer_height(start - next));
                    for _ in start..end {
                        child_heights.push(list.row_h);
                    }
                    next = end;
                }
                child_heights.extend(list.spacer_height(total - next));
                let actual = child_heights.iter().sum::<f32>()
                    + child_heights.len().saturating_sub(1) as f32 * list.gap
                    + list.pad * 2.0;
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "height mismatch for {list:?}: actual={actual} expected={expected}"
                );
            }
            assert_eq!(list.visible_range(0, 0., 200.), 0..0);
            let top = list.visible_range(total, 0., 210.);
            assert!(top.start == 0 && top.end < total);
            let mid = list.visible_range(total, 600., 210.);
            assert!(mid.start > 0 && mid.end < total);
        }
    }
}
