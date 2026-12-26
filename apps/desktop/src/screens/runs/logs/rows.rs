//! Cached log row formatting, height measurement, and viewport-virtualised rendering.

use std::cell::RefCell;
use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, App, AvailableSpace, Bounds, Element, ElementId, GlobalElementId, InspectorElementId,
    IntoElement, LayoutId, ParentElement, Pixels, SharedString, Style, Styled, Window, div, point, px,
    relative, size,
};

use super::{level_tag, log_fields};
use crate::api::{LogLevel, LogLine, time};
use crate::theme::{Theme, ty};
use crate::ui::LayoutExt;

const LOG_PAD_Y: f32 = 2.;
const LOG_LINE_H: f32 = 17.;
pub(super) const LOG_LINE: f32 = LOG_LINE_H + 2. * LOG_PAD_Y;
const LOG_FIELD_GAP: f32 = 7.;

#[derive(Clone)]
pub(super) struct FormattedLog {
    level: LogLevel,
    clock: SharedString,
    fields: Rc<[(SharedString, bool)]>,
    total_chars: usize,
    simple_glyphs: bool,
}

impl FormattedLog {
    pub(super) fn from_line(line: &LogLine) -> Self {
        let clock = time::parse(&line.t).map(time::local_clock).unwrap_or_default().into();
        let fields_vec: Vec<(SharedString, bool)> = log_fields(&line.message)
            .into_iter()
            .map(|f| {
                let long = f.chars().count() > 36;
                (f.into(), long)
            })
            .collect();
        let mut total_chars = 0usize;
        let mut simple_glyphs = true;
        for (text, _) in &fields_vec {
            for ch in text.chars() {
                total_chars += 1;
                if !ch.is_ascii() && ch != '·' {
                    simple_glyphs = false;
                }
            }
        }
        Self { level: line.level, clock, fields: Rc::from(fields_vec), total_chars, simple_glyphs }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct LayoutKey {
    view_rev: u64,
    width_bits: u32,
    scale_bits: u32,
}

#[derive(Default)]
pub(super) struct LogViewState {
    pub(super) view_rev: u64,
    pub(super) rows: Vec<FormattedLog>,
    pub(super) layout_key: Option<LayoutKey>,
    pub(super) offsets: Vec<f32>,
    pub(super) last_width: Option<Pixels>,
    #[cfg(test)]
    measure_runs: usize,
    #[cfg(test)]
    last_built_rows: usize,
}

fn build_log_row(t: &Theme, row: &FormattedLog, fixed_h: Option<Pixels>) -> AnyElement {
    let color = match row.level {
        LogLevel::Debug | LogLevel::Info => t.text_tertiary,
        LogLevel::Warn => t.warning_text,
        LogLevel::Error => t.danger_text,
    };
    div()
        .w_full()
        .flex_gap(12.)
        .pad_xy(16., LOG_PAD_Y)
        .when_some(fixed_h, |d, h| d.h(h))
        .mono()
        .text_size(px(ty::SM.size))
        .line_height(px(LOG_LINE_H))
        .when(row.level == LogLevel::Error, |d| d.bg(t.danger_muted))
        .child(div().flex_none().text_color(t.text_tertiary).child(row.clock.clone()))
        .child(div().w_fix(24.).text_color(color).child(level_tag(row.level)))
        .child(
            div()
                .grow()
                .text_color(if row.level == LogLevel::Debug { t.text_tertiary } else { t.text_secondary })
                .flex()
                .flex_wrap()
                .gap_x(px(LOG_FIELD_GAP))
                .children(row.fields.iter().map(|(f, long)| {
                    div().max_w_full().when(!*long, |d| d.whitespace_nowrap()).child(f.clone())
                })),
        )
        .into_any_element()
}

/// Recover the unrounded logical height of a measured log row from `layout_as_root`'s
/// physical-pixel-rounded height so fractional DPI scales (e.g. 1.25x, 1.5x) do not
/// accumulate per-row rounding drift across hundreds of lines.
fn unround_log_row_height(measured: f32, scale: f32) -> f32 {
    let pad = 2.0 * LOG_PAD_Y;
    let lines = ((measured - pad) / LOG_LINE_H).round().max(1.0);
    let exact = pad + lines * LOG_LINE_H;
    if (measured - exact).abs() <= 0.55 / scale.max(0.5) { exact } else { measured }
}

fn visible_log_range(offsets: &[f32], y0: f32, y1: f32) -> (usize, usize) {
    let n = offsets.len().saturating_sub(1);
    if n == 0 || y1 <= y0 {
        return (0, 0);
    }
    let first = offsets[1..].partition_point(|&bottom| bottom <= y0);
    let last = offsets[..n].partition_point(|&top| top < y1);
    if first < last { (first, last) } else { (0, 0) }
}

fn ensure_log_offsets(
    state: &Rc<RefCell<LogViewState>>,
    width: Pixels,
    t: &Theme,
    window: &mut Window,
    cx: &mut App,
) -> f32 {
    let width_f = f32::from(width).max(1.0);
    let scale = window.scale_factor();
    {
        let view = state.borrow();
        let key =
            LayoutKey { view_rev: view.view_rev, width_bits: width_f.to_bits(), scale_bits: scale.to_bits() };
        if view.layout_key == Some(key) {
            return view.offsets.last().copied().unwrap_or(0.0);
        }
    }

    let (view_rev, row_count) = {
        let view = state.borrow();
        (view.view_rev, view.rows.len())
    };
    let mut offsets = Vec::with_capacity(row_count + 1);
    offsets.push(0.0);
    if row_count > 0 {
        let fs = ty::SM.size;
        let max_char_w = f32::from(crate::charts::mono_width(window, "W", fs))
            .max(f32::from(crate::charts::mono_width(window, "·", fs)));
        let clock_w = f32::from(crate::charts::mono_width(window, "00:00:00", fs));
        // Row inner budget: width - pad_x(32) - clock - gap(12) - level(24) - gap(12).
        let msg_w_with_clock = (width_f - 80.0 - clock_w).max(0.0);
        let msg_w_no_clock = (width_f - 80.0).max(0.0);
        let avail = size(AvailableSpace::Definite(px(width_f)), AvailableSpace::MaxContent);
        let mut y = 0.0f32;
        for i in 0..row_count {
            let row_snapshot = {
                let view = state.borrow();
                let r = &view.rows[i];
                let msg_w = if r.clock.is_empty() { msg_w_no_clock } else { msg_w_with_clock };
                let upper_w = r.total_chars as f32 * max_char_w
                    + r.fields.len().saturating_sub(1) as f32 * LOG_FIELD_GAP
                    + 8.0;
                let fits = r.simple_glyphs && upper_w <= msg_w;
                (!fits).then(|| r.clone())
            };
            let h = match row_snapshot {
                None => LOG_LINE,
                Some(snap) => {
                    let mut el = build_log_row(t, &snap, None);
                    let measured = f32::from(el.layout_as_root(avail, window, cx).height);
                    unround_log_row_height(measured, scale)
                }
            };
            y += h;
            offsets.push(y);
        }
    }
    let total_h = offsets.last().copied().unwrap_or(0.0);
    let mut view = state.borrow_mut();
    view.offsets = offsets;
    view.layout_key =
        Some(LayoutKey { view_rev, width_bits: width_f.to_bits(), scale_bits: scale.to_bits() });
    #[cfg(test)]
    {
        view.measure_runs += 1;
    }
    total_h
}

/// Virtualised log rows: keeps exact total scroll height in one layout node and builds only the
/// lines intersecting the current scroll and page viewport.
pub(super) struct VirtualLogRows {
    pub(super) view: Rc<RefCell<LogViewState>>,
    pub(super) t: Theme,
    pub(super) fallback_width: Pixels,
}

impl IntoElement for VirtualLogRows {
    type Element = Self;
    fn into_element(self) -> Self::Element {
        self
    }
}

impl Element for VirtualLogRows {
    type RequestLayoutState = ();
    type PrepaintState = Vec<AnyElement>;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let width = {
            let v = self.view.borrow();
            v.last_width.filter(|&w| w > px(0.)).unwrap_or(self.fallback_width)
        };
        let total_h = ensure_log_offsets(&self.view, width, &self.t, window, cx);
        let mut style = Style::default();
        style.size.width = relative(1.0).into();
        style.size.height = px(total_h).into();
        style.min_size.height = px(total_h).into();
        style.flex_shrink = 0.0;
        (window.request_layout(style, [], cx), ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        let width = bounds.size.width;
        if width > px(0.) {
            let prev_h = {
                let mut v = self.view.borrow_mut();
                v.last_width = Some(width);
                v.offsets.last().copied().unwrap_or(0.0)
            };
            let new_h = ensure_log_offsets(&self.view, width, &self.t, window, cx);
            if (new_h - prev_h).abs() > 0.5 {
                window.request_animation_frame();
            }
        }
        let vis = bounds.intersect(&window.content_mask().bounds);
        if vis.size.width <= px(0.) || vis.size.height <= px(0.) {
            #[cfg(test)]
            {
                self.view.borrow_mut().last_built_rows = 0;
            }
            return Vec::new();
        }
        let y0 = f32::from(vis.top() - bounds.top()).max(0.0);
        let y1 = f32::from(vis.bottom() - bounds.top()).max(0.0);
        let (first, last) = {
            let v = self.view.borrow();
            visible_log_range(&v.offsets, y0, y1)
        };
        #[cfg(test)]
        {
            self.view.borrow_mut().last_built_rows = last - first;
        }
        let mut rows = Vec::with_capacity(last - first);
        let scale = window.scale_factor().max(0.5);
        let v = self.view.borrow();
        for i in first..last {
            // Round un-scrolled offsets before adding `bounds.top()` (which already includes
            // scroll_offset), matching Taffy's round_layout + Div scroll offset order.
            let rel_top = (v.offsets[i] * scale).round() / scale;
            let rel_bot = (v.offsets[i + 1] * scale).round() / scale;
            let row_h = (rel_bot - rel_top).max(1.0 / scale);
            let mut el = build_log_row(&self.t, &v.rows[i], Some(px(row_h)));
            let origin = point(bounds.left(), bounds.top() + px(rel_top));
            let space =
                size(AvailableSpace::Definite(bounds.size.width), AvailableSpace::Definite(px(row_h)));
            el.prepaint_as_root(origin, space, window, cx);
            rows.push(el);
        }
        rows
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        for row in prepaint.iter_mut() {
            row.paint(window, cx);
        }
    }
}

#[cfg(test)]
mod tests {
    use folo_ui::{
        AppContext, Context, HeadlessApp, HeadlessOptions, InteractiveElement, Render, ScrollHandle,
        StatefulInteractiveElement, TextBackend, WindowBounds, WindowOptions,
    };

    use super::*;
    use crate::app::LogFilter;
    use crate::screens::runs::logs::{LOG_DISPLAY_CAP, LogFilterCache};
    use crate::theme::theme;

    fn ln(level: LogLevel, message: &str) -> LogLine {
        LogLine { t: String::new(), level, message: message.into() }
    }

    #[test]
    fn virtual_log_range_formatting_and_height_unrounding() {
        assert_eq!(visible_log_range(&[], 0., 100.), (0, 0));
        assert_eq!(visible_log_range(&[0.], 0., 100.), (0, 0));
        let offsets = [0., 21., 59., 80., 135.];
        assert_eq!(visible_log_range(&offsets, 10., 10.), (0, 0));
        assert_eq!(visible_log_range(&offsets, 0., 21.), (0, 1));
        assert_eq!(visible_log_range(&offsets, 21., 80.), (1, 3));
        assert_eq!(visible_log_range(&offsets, 20.5, 59.5), (0, 3));
        assert_eq!(visible_log_range(&offsets, 135., 200.), (0, 0));

        for scale in [1.0f32, 1.25, 1.5, 2.0] {
            for exact in [21.0f32, 38.0, 55.0] {
                let rounded = (exact * scale).round() / scale;
                assert_eq!(unround_log_row_height(rounded, scale), exact, "scale={scale} exact={exact}");
            }
        }
        assert_eq!(unround_log_row_height(30.0, 1.5), 30.0);

        let f1 = FormattedLog::from_line(&LogLine {
            t: "2026-11-10T12:00:00Z".into(),
            level: LogLevel::Info,
            message: "epoch 1/100 · mAP50 0.745 · loaded C:\\a\\b".into(),
        });
        assert!(!f1.clock.is_empty() && f1.simple_glyphs && f1.fields.len() == 3);
        assert_eq!(f1.fields[2].0.as_ref(), "· loaded C:/a/b");
        assert!(f1.fields.iter().all(|(_, long)| !*long));

        let f2 = FormattedLog::from_line(&ln(
            LogLevel::Error,
            "very long diagnostic message exceeding thirty six characters with 日本語",
        ));
        assert!(f2.clock.is_empty() && !f2.simple_glyphs && f2.fields[0].1);

        let many: Vec<LogLine> =
            (0..LOG_DISPLAY_CAP + 40).map(|i| ln(LogLevel::Info, &format!("line {i}"))).collect();
        let mut cache = LogFilterCache::default();
        cache.ensure("run_cap", 1, &many, LogFilter::All, "");
        assert_eq!(cache.view().borrow().rows.len(), LOG_DISPLAY_CAP);
        let rev = cache.view().borrow().view_rev;
        cache.clear();
        assert!(cache.view().borrow().rows.is_empty() && cache.view().borrow().view_rev != rev);
    }

    #[test]
    fn virtual_log_rows_match_eager_layout_and_cull_offscreen() {
        struct Pane {
            virtualized: bool,
            hide_offscreen: bool,
            scroll: ScrollHandle,
            view: Rc<RefCell<LogViewState>>,
        }
        impl Render for Pane {
            fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
                let t = theme(cx);
                let body = if self.virtualized {
                    VirtualLogRows { view: Rc::clone(&self.view), t, fallback_width: px(520.) }
                        .into_any_element()
                } else {
                    let v = self.view.borrow();
                    div().children(v.rows.iter().map(|r| build_log_row(&t, r, None))).into_any_element()
                };
                let scroller = div()
                    .id("test-log-scroll")
                    .w(px(520.))
                    .h(px(160.))
                    .overflow_y_scroll()
                    .track_scroll(&self.scroll)
                    .bg(t.bg_inset)
                    .py(px(10.))
                    .child(body);
                div()
                    .size_full()
                    .col()
                    .overflow_hidden()
                    .bg(t.bg_app)
                    .when(self.hide_offscreen, |d| d.child(div().h(px(260.)).flex_none()))
                    .child(scroller)
            }
        }

        let lines: Vec<LogLine> = (0..60)
            .map(|i| {
                let (lvl, msg) = match i % 7 {
                    0 => (
                        LogLevel::Error,
                        format!(
                            "CUDA out of memory while allocating tensor batch_{i} at C:\\runs\\exp_{i}\\checkpoints\\best.folo · retry with smaller batch"
                        ),
                    ),
                    2 => (
                        LogLevel::Warn,
                        format!("step {i} · label 'img_{i:04}' clipped outside frame · check αβγ"),
                    ),
                    4 => (LogLevel::Debug, format!("prefetch queue depth {i} · worker 3")),
                    _ => (
                        LogLevel::Info,
                        format!("epoch {i}/100 · mAP50-95 0.654 · mAP50 0.816 · 14.3 s"),
                    ),
                };
                LogLine { t: "2026-11-10T12:00:00Z".into(), level: lvl, message: msg }
            })
            .collect();

        let open = |scale: f32, virtualized: bool| {
            let sz = size(px(520.), px(160.));
            let mut app = HeadlessApp::new(HeadlessOptions {
                size: sz,
                scale_factor: scale,
                text: TextBackend::Native,
            });
            let mut cache = LogFilterCache::default();
            cache.ensure("run_t", 1, &lines, LogFilter::All, "");
            let view = cache.view();
            let scroll = ScrollHandle::new();
            let mut entity = None;
            let win: folo_ui::AnyWindowHandle = app.update(|cx| {
                cx.text_system()
                    .add_fonts(crate::FONTS.iter().map(|f| std::borrow::Cow::Borrowed(*f)).collect())
                    .unwrap();
                cx.set_global(Theme::new(crate::theme::Mode::Dark));
                let opts = WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(Bounds::new(point(px(0.), px(0.)), sz))),
                    ..Default::default()
                };
                let s = scroll.clone();
                let v = Rc::clone(&view);
                cx.open_window(opts, |_, cx| {
                    let e = cx.new(|_| Pane { virtualized, hide_offscreen: false, scroll: s, view: v });
                    entity = Some(e.clone());
                    e
                })
                .unwrap()
                .into()
            });
            (app, win, entity.unwrap(), scroll, view)
        };

        for scale in [1.0f32, 1.5] {
            let (mut ea, ew, ee, es, _) = open(scale, false);
            let (mut va, vw, ve, vs, vv) = open(scale, true);
            for _ in 0..2 {
                ea.frame(ew);
                va.frame(vw);
            }
            let max_e = f32::from(es.max_offset().height);
            let max_v = f32::from(vs.max_offset().height);
            assert!((max_e - max_v).abs() <= 1.0 / scale, "scale={scale} max_e={max_e} max_v={max_v}");
            assert!(va.frame(vw) == ea.frame(ew), "top parity failed at scale={scale}");
            let built_top = vv.borrow().last_built_rows;
            assert!(built_top > 0 && built_top < 15, "built_top={built_top}");
            let runs_after_init = vv.borrow().measure_runs;
            assert!(runs_after_init >= 1);

            for y in [-(max_e * 0.45).round(), -max_e] {
                es.set_offset(point(px(0.), px(y)));
                vs.set_offset(point(px(0.), px(y)));
                ea.update(|cx| ee.update(cx, |_, cx| cx.notify()));
                va.update(|cx| ve.update(cx, |_, cx| cx.notify()));
                assert!(va.frame(vw) == ea.frame(ew), "scroll y={y} parity failed at scale={scale}");
                assert_eq!(
                    vv.borrow().measure_runs,
                    runs_after_init,
                    "layout cache must not re-measure on scroll"
                );
                let built = vv.borrow().last_built_rows;
                assert!(built > 0 && built < 15, "built={built} at y={y}");
            }

            va.update(|cx| {
                ve.update(cx, |p, cx| {
                    p.hide_offscreen = true;
                    cx.notify();
                })
            });
            va.frame(vw);
            assert_eq!(vv.borrow().last_built_rows, 0, "off-screen log panel must build 0 rows");
        }
    }
}
