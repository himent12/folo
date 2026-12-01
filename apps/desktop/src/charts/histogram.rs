//! Histograms: vertical bars with non-overlapping bin labels and hover count callout.

use std::sync::Arc;

use folo_ui::{AnyElement, Bounds, Hsla, Pixels, SharedString, fill, point, px, size};

use super::text::{paint_text, text_width};
use super::{HoverFn, hover_canvas, paint_rect};
use crate::theme::{Theme, alpha, ty};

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
                    window.paint_quad(
                        fill(Bounds::new(point(x, plot.bottom() - h), size(bw, h)), col).corner_radii(
                            folo_ui::Corners { top_left: px(2.), top_right: px(2.), ..Default::default() },
                        ),
                    );
                }
                if let Some(l) = labels.get(i) {
                    let fs = ty::XS.size;
                    let w = text_width(window, l, fs);
                    let lx = (x + bw / 2. - w / 2.).min(b.right() - w).max(b.left());
                    if last_right.is_none_or(|prev| lx >= prev + px(4.)) {
                        paint_text(
                            window,
                            cx,
                            l,
                            point(lx, plot.bottom() + px(5.)),
                            t.chart_label,
                            fs,
                            false,
                        );
                        last_right = Some(lx + w);
                    }
                }
                if hot {
                    let s = crate::ui::int(c);
                    let w = text_width(window, &s, ty::SM.size);
                    let lx = (x + bw / 2. - w / 2.).clamp(b.left(), (b.right() - w).max(b.left()));
                    let ly = (plot.bottom() - h - px(15.)).max(b.top());
                    paint_text(window, cx, &s, point(lx, ly), t.text_primary, ty::SM.size, false);
                }
            }
        },
    )
}
