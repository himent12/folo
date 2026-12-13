//! Canvas charts: specs, text shaping, line charts, sparklines, and histograms.

mod axis;
mod line;
pub mod marks;
mod series;

/// Compatibility re-exports for `crate::charts::domain::*`.
pub mod domain {
    pub use super::axis::{UNIT_ZOOM_NOTE, unit_top, unit_zoomed};
}
pub use axis::{axis_pow, in_pow, nice_step, superscript};
pub use line::line_chart;
pub use marks::End;
pub(crate) use series::ComparisonSlots;
pub use series::{Points, ease_key, ema, nearest, smoothed, value_at, value_near};

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, App, Bounds, Font, FontFeatures, Hsla, InteractiveElement, IntoElement, MouseMoveEvent,
    ParentElement, Pixels, Point, ShapedLine, SharedString, StatefulInteractiveElement, Styled, TextRun,
    Window, canvas, div, fill, point, px, size,
};

use crate::theme::{MONO, SANS, Theme, alpha, ty};

pub type HoverFn = Rc<dyn Fn(Option<f32>, &mut Window, &mut App)>;

#[derive(Clone)]
pub struct Series {
    pub name: SharedString,
    pub color: Hsla,
    pub points: Arc<Vec<(f32, f32)>>,
    pub smooth: f32,
    pub area: bool,
    pub width: f32,
    pub dashed: bool,
    pub dotted: bool,
    pub end: End,
    pub end_label: Option<Hsla>,
}

impl Series {
    pub fn new(name: impl Into<SharedString>, color: Hsla, points: Arc<Vec<(f32, f32)>>) -> Self {
        Self {
            name: name.into(),
            color,
            points,
            smooth: 0.0,
            area: false,
            width: 1.5,
            dashed: false,
            dotted: false,
            end: End::None,
            end_label: None,
        }
    }

    pub fn dashed(mut self) -> Self {
        self.dashed = true;
        self
    }
    pub fn dotted(mut self) -> Self {
        self.dotted = true;
        self
    }
    pub fn smooth(mut self, w: f32) -> Self {
        self.smooth = w;
        self
    }
    pub fn area(mut self) -> Self {
        self.area = true;
        self
    }
    pub fn live(mut self, live: bool) -> Self {
        if live {
            self.end = End::Live;
        }
        self
    }
    pub fn end(mut self, end: End) -> Self {
        self.end = end;
        self
    }
    pub fn end_label(mut self, ink: Hsla) -> Self {
        self.end_label = Some(ink);
        self
    }
    pub fn width(mut self, w: f32) -> Self {
        self.width = w;
        self
    }
}

#[derive(Clone)]
pub struct Marker {
    pub x: f32,
    pub label: SharedString,
    pub color: Hsla,
    pub lane: Option<usize>,
}

pub struct LineChart {
    pub id: SharedString,
    pub series: Vec<Series>,
    pub x_range: Option<(f32, f32)>,
    pub y_range: Option<(f32, f32)>,
    pub y_fmt: Option<fn(f32) -> String>,
    pub x_fmt: fn(f32) -> String,
    pub cursor_fmt: Option<Rc<dyn Fn(f32) -> String>>,
    pub value_fmt: Option<fn(f32) -> String>,
    pub x_name: &'static str,
    pub markers: Vec<Marker>,
    pub hover: Option<f32>,
    pub on_hover: Option<HoverFn>,
    pub height: f32,
    pub y_ticks: usize,
    pub y_tick_values: Option<Vec<f32>>,
    pub log_y: bool,
    pub axis_titles: Option<(&'static str, &'static str)>,
    pub min_lanes: usize,
    pub x_int: bool,
    pub readout: bool,
    pub x_ticks: Option<usize>,
    pub ease_key: u64,
    pub pow_caption: bool,
    pub future: Option<(f32, SharedString)>,
    pub dots: Vec<(f32, f32, Hsla)>,
    pub best: Option<(f32, f32)>,
    pub unit_max: Option<f32>,
    pub end_labels: bool,
}

impl LineChart {
    pub fn new(id: impl Into<SharedString>, series: Vec<Series>) -> Self {
        Self {
            id: id.into(),
            series,
            x_range: None,
            y_range: None,
            y_tick_values: None,
            y_fmt: None,
            x_fmt: axis::format_tick,
            cursor_fmt: None,
            value_fmt: None,
            x_name: "",
            markers: Vec::new(),
            hover: None,
            on_hover: None,
            height: 180.,
            y_ticks: 4,
            log_y: false,
            axis_titles: None,
            min_lanes: 0,
            x_int: false,
            readout: true,
            x_ticks: None,
            future: None,
            ease_key: 0,
            pow_caption: true,
            dots: Vec::new(),
            best: None,
            unit_max: None,
            end_labels: false,
        }
    }
}

fn tnum_sans() -> Font {
    Font { features: FontFeatures(Arc::new(vec![("tnum".into(), 1)])), ..folo_ui::font(SANS) }
}

fn shape(window: &mut Window, text: &str, size_px: f32, font: Font, color: Hsla) -> ShapedLine {
    let run = TextRun {
        len: text.len(),
        font,
        color,
        background_color: None,
        underline: None,
        strikethrough: None,
    };
    window.text_system().shape_line(SharedString::from(text.to_string()), px(size_px), &[run], None)
}

pub(super) fn paint_text(
    w: &mut Window,
    cx: &mut App,
    text: &str,
    origin: Point<Pixels>,
    color: Hsla,
    sz: f32,
) -> Pixels {
    paint_text_aligned(w, cx, text, origin, color, sz, false)
}

pub(super) fn paint_text_aligned(
    w: &mut Window,
    cx: &mut App,
    text: &str,
    origin: Point<Pixels>,
    color: Hsla,
    sz: f32,
    align_right: bool,
) -> Pixels {
    let line = shape(w, text, sz, tnum_sans(), color);
    let o = if align_right { point(origin.x - line.width, origin.y) } else { origin };
    let _ = line.paint(o, px(sz + 4.), w, cx);
    line.width
}

/// Width of `text` in Geist Mono at `size_px` (with fallbacks).
pub fn mono_width(window: &mut Window, text: &str, size_px: f32) -> Pixels {
    shape(window, text, size_px, folo_ui::font(MONO), folo_ui::black()).width
}

pub fn text_width(window: &mut Window, text: &str, size_px: f32) -> Pixels {
    shape(window, text, size_px, tnum_sans(), folo_ui::black()).width
}

/// Fit `text` inside `max_w` (trimming with `"…"` if needed), or `None` if nothing fits.
pub(super) fn elide_text(window: &mut Window, text: &str, size_px: f32, max_w: Pixels) -> Option<String> {
    if max_w <= px(0.) || text.is_empty() {
        return None;
    }
    if text_width(window, text, size_px) <= max_w {
        return Some(text.to_string());
    }
    if text_width(window, "…", size_px) > max_w {
        return None;
    }
    let boundaries: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    let (mut lo, mut hi) = (0usize, boundaries.len());
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let end = boundaries.get(mid).copied().unwrap_or(text.len());
        if text_width(window, &format!("{}…", text[..end].trim_end()), size_px) <= max_w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let prefix = (lo > 0).then(|| text[..boundaries.get(lo).copied().unwrap_or(text.len())].trim_end())?;
    (!prefix.is_empty()).then(|| format!("{prefix}…"))
}

pub(super) fn rect(x: Pixels, y: Pixels, w: Pixels, h: Pixels) -> Bounds<Pixels> {
    Bounds::new(point(x, y), size(w, h))
}

pub(super) fn paint_rect(window: &mut Window, x: Pixels, y: Pixels, w: Pixels, h: Pixels, color: Hsla) {
    window.paint_quad(fill(rect(x, y, w, h), color));
}

pub(super) fn paint_rounded(window: &mut Window, b: Bounds<Pixels>, r: f32, color: Hsla) {
    window.paint_quad(fill(b, color).corner_radii(px(r)));
}

pub(super) fn hover_canvas(
    id: SharedString,
    height: f32,
    flex_none: bool,
    on_hover: Option<HoverFn>,
    hit: impl Fn(Bounds<Pixels>, Point<Pixels>) -> Option<f32> + 'static,
    paint: impl FnOnce(Bounds<Pixels>, &Cell<Option<Bounds<Pixels>>>, &mut Window, &mut App) + 'static,
) -> AnyElement {
    let cell: Rc<Cell<Option<Bounds<Pixels>>>> = Rc::new(Cell::new(None));
    let (paint_cell, leave) = (cell.clone(), on_hover.clone());
    div()
        .id(folo_ui::ElementId::Name(id))
        .w_full()
        .h(px(height))
        .when(flex_none, Styled::flex_none)
        .when_some(on_hover, |d, f| {
            let cell = cell.clone();
            d.on_mouse_move(move |ev: &MouseMoveEvent, window, cx| {
                if let Some(b) = cell.get()
                    && b.size.width > px(0.)
                    && b.size.height > px(0.)
                {
                    f(hit(b, ev.position), window, cx);
                }
            })
        })
        .when_some(leave, |d, f| {
            d.on_hover(move |h, w, cx| {
                if !h {
                    f(None, w, cx)
                }
            })
        })
        .child(canvas(|_, _, _| (), move |b, _, w, cx| paint(b, &paint_cell, w, cx)).size_full())
        .into_any_element()
}

pub fn sparkline(t: &Theme, values: Arc<Vec<f32>>, color: Hsla, height: f32, live: bool) -> AnyElement {
    sparkline_in(t, values, color, height, live, None)
}

/// Sparkline over an optional fixed value range `(lo, hi)`.
pub fn sparkline_in(
    t: &Theme,
    values: Arc<Vec<f32>>,
    color: Hsla,
    height: f32,
    live: bool,
    range: Option<(f32, f32)>,
) -> AnyElement {
    let t = *t;
    canvas(
        |_, _, _| (),
        move |b, _, window, _| {
            let finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
            if finite.len() < 2 {
                return;
            }
            let (lo, hi) =
                range.filter(|(a, b)| a.is_finite() && b.is_finite() && b > a).unwrap_or_else(|| {
                    finite.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)))
                });
            let (span, inset) = ((hi - lo).max(1e-6), px(3.));
            let (w, h) = (b.size.width - inset * 2., b.size.height - inset * 2.);
            if w <= px(0.) || h <= px(0.) {
                return;
            }
            let n = finite.len();
            let pts: Vec<Point<Pixels>> = finite
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let ty = ((v - lo) / span).clamp(0.0, 1.0);
                    point(
                        b.left() + inset + w * (i as f32 / (n - 1) as f32),
                        b.top() + inset + h * (1.0 - ty),
                    )
                })
                .collect();
            line::fill_area(window, &pts, b.bottom(), color, t.chart_area_opacity * 1.4);
            line::stroke_path(window, &pts, 1.25, color, &[]);
            if live {
                marks::disc(window, pts[n - 1], 2., color);
            }
        },
    )
    .w_full()
    .map(|d| if height > 0. { d.h(px(height)) } else { d.h_full() })
    .into_any_element()
}

#[allow(clippy::too_many_arguments)]
pub fn histogram(
    t: &Theme,
    id: impl Into<SharedString>,
    counts: Arc<Vec<u64>>,
    labels: Arc<Vec<String>>,
    color: Hsla,
    height: f32,
    hover: Option<f32>,
    on_hover: Option<HoverFn>,
) -> AnyElement {
    let t = *t;
    hover_canvas(
        id.into(),
        height,
        false,
        on_hover,
        |b, pos| b.contains(&pos).then_some(((pos.x - b.left()) / b.size.width).clamp(0.0, 0.9999)),
        move |b, cell, window, cx| {
            let n = counts.len().max(1);
            let max = counts.iter().copied().max().unwrap_or(1).max(1) as f32;
            let plot =
                Bounds::new(b.origin, size(b.size.width.max(px(0.)), (b.size.height - px(18.)).max(px(0.))));
            if plot.size.width <= px(0.) || plot.size.height <= px(0.) {
                cell.set(None);
                return;
            }
            cell.set(Some(plot));
            let gap = if n > 1 && plot.size.width >= px(5.) * n as f32 - px(4.) { px(4.) } else { px(0.) };
            let bw = ((plot.size.width - gap * (n as f32 - 1.)) / n as f32).max(px(0.));
            let hovered = hover
                .filter(|f| f.is_finite() && (0.0..=1.0).contains(f))
                .map(|f| ((f * n as f32).floor() as usize).min(n - 1));
            paint_rect(window, plot.left(), plot.bottom(), plot.size.width, px(1.), t.chart_axis);
            let mut last_right: Option<Pixels> = None;
            for (i, &c) in counts.iter().enumerate() {
                let x = plot.left() + (bw + gap) * i as f32;
                let h = if c > 0 {
                    ((plot.size.height - px(16.)).max(px(0.)) * (c as f32 / max))
                        .max(px(2.))
                        .min(plot.size.height)
                } else {
                    px(0.)
                };
                let hot = hovered == Some(i);
                let col = if hovered.is_some() && !hot { alpha(color, 0.45) } else { color };
                if h > px(0.) {
                    window.paint_quad(fill(rect(x, plot.bottom() - h, bw, h), col).corner_radii(
                        folo_ui::Corners { top_left: px(2.), top_right: px(2.), ..Default::default() },
                    ));
                }
                if let Some(l) = labels.get(i) {
                    let fs = ty::XS.size;
                    let w = text_width(window, l, fs);
                    let lx = (x + bw / 2. - w / 2.).min(b.right() - w).max(b.left());
                    if last_right.is_none_or(|prev| lx >= prev + px(4.)) {
                        paint_text(window, cx, l, point(lx, plot.bottom() + px(5.)), t.chart_label, fs);
                        last_right = Some(lx + w);
                    }
                }
                if hot {
                    let s = crate::ui::int(c);
                    let w = text_width(window, &s, ty::SM.size);
                    let lx = (x + bw / 2. - w / 2.).clamp(b.left(), (b.right() - w).max(b.left()));
                    let ly = (plot.bottom() - h - px(15.)).max(b.top());
                    paint_text(window, cx, &s, point(lx, ly), t.text_primary, ty::SM.size);
                }
            }
        },
    )
}
