//! Sparklines: compact axis-less trend lines with gradient fill and optional live dot.

use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Hsla, IntoElement, Pixels, Point, Styled, canvas, point, px};

use super::line::{fill_area, stroke_path};
use super::marks::disc;
use crate::theme::Theme;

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
            let span = (hi - lo).max(1e-6);
            let inset = px(3.);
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
            fill_area(window, &pts, b.bottom(), color, t.chart_area_opacity * 1.4);
            stroke_path(window, &pts, 1.25, color, &[]);
            if live {
                disc(window, pts[n - 1], 2., color);
            }
        },
    )
    .w_full()
    .map(|d| if height > 0. { d.h(px(height)) } else { d.h_full() })
    .into_any_element()
}
