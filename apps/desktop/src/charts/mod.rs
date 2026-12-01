//! Canvas charts: line charts (raw + smoothed, area, markers, end marks, hover cursor), sparklines, histograms.

mod axis;
mod cursor;
pub mod domain;
mod ease;
mod end_labels;
mod histogram;
mod line;
pub mod marks;
mod smooth;
mod sparkline;
mod spec;
mod text;

pub use axis::{axis_pow, in_pow, nice_step, superscript};
pub use cursor::{nearest, value_at, value_near};
pub use ease::{Points, ease_key};
pub use histogram::histogram;
pub use line::line_chart;
pub use marks::End;
pub use smooth::{ema, smoothed};
pub use sparkline::{sparkline, sparkline_in};
pub use spec::{LineChart, Marker, Series};
pub use text::{mono_width, text_width};

use std::cell::Cell;
use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, App, Bounds, Hsla, InteractiveElement, IntoElement, MouseMoveEvent, ParentElement, Pixels,
    Point, SharedString, StatefulInteractiveElement, Styled, Window, canvas, div, fill, point, px, size,
};

pub type HoverFn = Rc<dyn Fn(Option<f32>, &mut Window, &mut App)>;

pub(super) fn paint_rect(window: &mut Window, x: Pixels, y: Pixels, w: Pixels, h: Pixels, color: Hsla) {
    window.paint_quad(fill(Bounds::new(point(x, y), size(w, h)), color));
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
