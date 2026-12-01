//! Line chart: stroke/area helpers, interactive hover wrapper, and canvas painter.

use std::cell::Cell;

use folo_ui::{
    AnyElement, App, Bounds, Hsla, PathBuilder, Pixels, Point, Window, fill, linear_color_stop,
    linear_gradient, point, px, size,
};

use super::axis::{
    even_ticks, format_step, int_ticks, label_pow, nice_step, pow2_stride, pow2_ticks_every, superscript,
    ticks,
};
use super::cursor::{chip_label, cursor_value, cursor_x, finite_pt, nearest_in_range, series_data};
use super::domain::unit_domain;
use super::ease::ease;
use super::end_labels::{end_gutter, paint_end_names};
use super::marks::{End, disc, end_ink, end_radius, is_ink, merged_end, one_live, paint_best, paint_end};
use super::smooth::{cached_envelope, memo, smoothed};
use super::spec::{LineChart, Marker};
use super::text::{elide_text, paint_text, text_width};
use super::{hover_canvas, paint_rect};
use crate::theme::{Theme, alpha, ty};

const LANE: f32 = 16.;
const DASHED: &[f32] = &[4., 3.];
const DOTTED: &[f32] = &[1.5, 3.];

pub(super) fn last_x(series: &[super::spec::Series]) -> f32 {
    series.iter().filter_map(|s| s.points.last().map(|p| p.0)).fold(f32::NEG_INFINITY, f32::max)
}

fn clamp_in(v: Pixels, lo: Pixels, hi: Pixels) -> Pixels {
    v.min(hi).max(lo)
}

fn spans_overlap(ax: Pixels, aw: Pixels, bx: Pixels, bw: Pixels, pad: Pixels) -> bool {
    ax < bx + bw + pad && bx < ax + aw + pad
}

fn base_domain(data: [f32; 4], x_range: Option<(f32, f32)>) -> [f32; 4] {
    let [mut x0, mut x1, mut y0, mut y1] = data;
    if !y0.is_finite() {
        (x0, x1, y0, y1) = (0.0, 1.0, 0.0, 1.0);
    }
    if let Some((a, b)) = x_range
        && a.is_finite()
        && b.is_finite()
    {
        (x0, x1) = (a, b);
    }
    [x0, x1, y0, y1]
}

pub(super) fn stroke_path(window: &mut Window, pts: &[Point<Pixels>], width: f32, color: Hsla, dash: &[f32]) {
    if pts.len() < 2 {
        return;
    }
    let mut b = PathBuilder::stroke(px(width));
    if !dash.is_empty() {
        let d: Vec<Pixels> = dash.iter().map(|v| px(*v)).collect();
        b = b.dash_array(&d);
    }
    b.move_to(pts[0]);
    for p in &pts[1..] {
        b.line_to(*p);
    }
    if let Ok(path) = b.build() {
        window.paint_path(path, color);
    }
}

pub(super) fn fill_area(
    window: &mut Window,
    pts: &[Point<Pixels>],
    bottom: Pixels,
    color: Hsla,
    top_opacity: f32,
) {
    if pts.len() < 2 {
        return;
    }
    let mut b = PathBuilder::fill();
    b.move_to(point(pts[0].x, bottom));
    for p in pts {
        b.line_to(*p);
    }
    b.line_to(point(pts[pts.len() - 1].x, bottom));
    b.close();
    if let Ok(path) = b.build() {
        let grad = linear_gradient(
            180.,
            linear_color_stop(alpha(color, top_opacity), 0.),
            linear_color_stop(alpha(color, 0.), 1.),
        );
        window.paint_path(path, grad);
    }
}

pub fn line_chart(t: &Theme, mut spec: LineChart) -> AnyElement {
    let t = *t;
    hover_canvas(
        spec.id.clone(),
        spec.height,
        true,
        spec.on_hover.clone(),
        |b, pos| {
            let inside = b.contains(&pos)
                || (pos.y >= b.top()
                    && pos.y <= b.bottom() + px(20.)
                    && pos.x >= b.left() - px(4.)
                    && pos.x <= b.right() + px(4.));
            inside.then_some(((pos.x - b.left()) / b.size.width).clamp(0.0, 1.0))
        },
        move |bounds, cell, window, cx| {
            ease(&mut spec, window, cx.background_executor().now());
            paint_line_chart(&t, &spec, bounds, cell, window, cx);
        },
    )
}

struct YAxis {
    ly0: f32,
    ly1: f32,
    ystep: f32,
    ypow: Option<i32>,
    yticks: Vec<f32>,
    ylabels: Vec<String>,
}

fn resolve_y_axis(spec: &LineChart, mut y0: f32, mut y1: f32, height: f32) -> YAxis {
    let unit = spec.unit_max.map(|m| {
        let lanes = spec.min_lanes.max(usize::from(!spec.markers.is_empty()));
        let pads = if spec.axis_titles.is_some() { 66. } else { 28. };
        unit_domain(m, height - pads - lanes as f32 * LANE)
    });
    if let Some(f) = &unit {
        (y0, y1) = f.domain;
    } else if let Some((a, b)) = spec.y_range
        && a.is_finite()
        && b.is_finite()
    {
        (y0, y1) = (a, b);
    } else {
        let pad = ((y1 - y0) * 0.08).max(1e-6);
        y0 = if y0 >= 0.0 && y0 - pad < 0.0 { 0.0 } else { y0 - pad };
        y1 += pad;
        if !spec.log_y {
            let step = nice_step(y1 - y0, spec.y_ticks);
            y1 = (y1 / step).ceil() * step;
            if y0 != 0.0 {
                y0 = (y0 / step).floor() * step;
            }
        }
    }
    if y1 <= y0 {
        y1 = y0 + 1.0;
    }
    let fit = ((height - 40.) / 22.).floor().max(2.) as usize;
    let stride = pow2_stride(y0, y1, fit);
    let (mut ly0, mut ly1) = if spec.log_y { (y0.max(1e-6).ln(), y1.max(1e-6).ln()) } else { (y0, y1) };
    if !ly0.is_finite() || !ly1.is_finite() {
        (ly0, ly1) = (0.0, 1.0);
    } else if ly1 <= ly0 {
        ly1 = ly0 + 1.0;
    }
    let yticks = if let Some(f) = &unit {
        f.ticks.clone()
    } else if let Some(v) = &spec.y_tick_values {
        v.clone()
    } else if spec.log_y {
        pow2_ticks_every(y0, y1, stride)
    } else {
        ticks(y0, y1, spec.y_ticks)
    };
    let ystep = nice_step(y1 - y0, spec.y_ticks);
    let ypow = label_pow(unit.is_some(), spec.y_fmt.is_some(), spec.log_y, y0, y1, spec.y_ticks);
    let ylabels = yticks
        .iter()
        .map(|v| match (spec.y_fmt, ypow) {
            _ if unit.is_some() => format!("{v:.prec$}", prec = unit.as_ref().map_or(2, |f| f.decimals)),
            (None, _) if spec.log_y => format!("{v}"),
            (Some(f), _) => f(*v),
            (None, Some(p)) => format_step(*v * 10f32.powi(-p), ystep * 10f32.powi(-p)),
            (None, None) => format_step(*v, ystep),
        })
        .collect();
    YAxis { ly0, ly1, ystep, ypow, yticks, ylabels }
}

fn layout_markers<'a>(
    ms: &[&'a Marker],
    sx: impl Fn(f32) -> Pixels,
    left: Pixels,
    plot_w: Pixels,
    bounds: Bounds<Pixels>,
    window: &mut Window,
) -> Vec<(Pixels, Pixels, usize, String, &'a Marker)> {
    let (annot, min_x, max_x) =
        (ty::SM.size, (left - px(4.)).max(bounds.left()), (left + plot_w + px(4.)).min(bounds.right()));
    let max_text = (max_x - min_x - px(8.)).max(px(0.));
    let mut layout: Vec<(Pixels, Pixels, usize, String, &Marker)> = Vec::new();
    for &m in ms {
        let Some(fitted) = elide_text(window, &m.label, annot, max_text) else { continue };
        let (x, w) = (sx(m.x), text_width(window, &fitted, annot) + px(8.));
        let (r, l) = (x + px(2.), x - px(2.) - w);
        let sides = if r + w > left + plot_w { [l, r] } else { [r, l] };
        let free = |lx: Pixels, lane: usize| {
            lx >= min_x
                && lx + w <= max_x
                && !layout
                    .iter()
                    .any(|(ox, ow, ol, _, _)| *ol == lane && spans_overlap(*ox, *ow, lx, w, px(6.)))
        };
        let order: Vec<usize> = match m.lane {
            Some(l) => std::iter::once(l).chain((0..3).filter(move |&i| i != l)).collect(),
            None => (0..3).collect(),
        };
        let fallback = (clamp_in(sides[0], min_x, max_x - w), m.lane.unwrap_or(2));
        let (lx, lane) = order
            .into_iter()
            .flat_map(|ln| sides.into_iter().map(move |lx| (lx, ln)))
            .find(|&(lx, ln)| free(lx, ln))
            .unwrap_or(fallback);
        layout.push((lx, w, lane, fitted, m));
    }
    layout
}

struct PlotCtx<'a> {
    t: &'a Theme,
    spec: &'a LineChart,
    bounds: Bounds<Pixels>,
    plot: Bounds<Pixels>,
    x0: f32,
    x1: f32,
    ly0: f32,
    ly1: f32,
    ystep: f32,
    columns: usize,
    has_data: bool,
}

impl PlotCtx<'_> {
    fn sx(&self, x: f32) -> Pixels {
        self.plot.left() + self.plot.size.width * ((x - self.x0) / (self.x1 - self.x0))
    }

    fn sy(&self, y: f32) -> Pixels {
        let v = if self.spec.log_y { y.max(1e-6).ln() } else { y };
        self.plot.bottom()
            - self.plot.size.height * ((v - self.ly0) / (self.ly1 - self.ly0)).clamp(-0.05, 1.05)
    }

    fn pt(&self, x: f32, y: f32) -> Point<Pixels> {
        point(self.sx(x), self.sy(y))
    }

    fn paint_hover(
        &self,
        chip_min: Pixels,
        chip_max: Pixels,
        max_chip_text: Pixels,
        window: &mut Window,
        cx: &mut App,
    ) {
        let Some(frac) = self.spec.hover.filter(|f| self.has_data && f.is_finite()) else { return };
        let hx = self.x0 + (self.x1 - self.x0) * frac;
        let (mut rows, mut point_ys, mut snap_x) = (Vec::new(), Vec::new(), None);
        for s in &self.spec.series {
            let data = series_data(s);
            if let Some(i) = nearest_in_range(&data, hx, self.x0, self.x1) {
                let (x, y) = data[i];
                if !finite_pt(&(x, y))
                    || !(self.x0..=self.x1).contains(&x)
                    || ((x - hx).abs() > (self.x1 - self.x0) * 0.06 && s.points.len() > 1)
                {
                    continue;
                }
                snap_x.get_or_insert(x);
                let c = self.pt(x, y);
                point_ys.push(c.y);
                disc(window, c, 4.5, self.t.bg_overlay);
                disc(window, c, 3., s.color);
                rows.push((
                    s.color,
                    s.name.to_string(),
                    self.spec.value_fmt.map_or_else(|| format_step(y, self.ystep / 10.), |f| f(y)),
                ));
            }
        }
        let Some(snap) = snap_x else { return };
        let (cx_px, fs, plot, bounds, t) = (self.sx(snap), ty::SM.size, self.plot, self.bounds, self.t);
        paint_rect(window, cx_px, plot.top(), px(1.), plot.size.height, t.chart_cursor);
        if !self.spec.readout {
            if let Some(l) = elide_text(window, &chip_label(self.spec, snap), fs, max_chip_text) {
                let w = text_width(window, &l, fs) + px(10.);
                let chip = Bounds::new(
                    point(clamp_in(cx_px - w / 2., chip_min, chip_max - w), plot.bottom() + px(3.)),
                    size(w, px(16.)),
                );
                window.paint_quad(fill(chip, t.text_primary).corner_radii(px(3.)));
                paint_text(
                    window,
                    cx,
                    &l,
                    point(chip.left() + px(5.), chip.top() + px(1.)),
                    t.bg_panel,
                    fs,
                    false,
                );
            }
            return;
        }
        let title = format!(
            "{} {}{}",
            self.spec.x_name,
            cursor_value(self.spec, snap),
            if self.spec.series.iter().any(|s| s.smooth > 0.0) { " · smoothed" } else { "" }
        )
        .trim()
        .to_string();
        let title_w = text_width(window, &title, fs);
        let name_w = rows.iter().map(|r| text_width(window, &r.1, fs)).fold(title_w, Pixels::max);
        let val_w = rows.iter().map(|r| text_width(window, &r.2, fs)).fold(px(0.), Pixels::max);
        let (w, h) = (px(48.) + name_w + val_w, px(14.) + px(16.) * (rows.len() as f32 + 1.));
        let data_end = last_x(&self.spec.series);
        let extent_right =
            if data_end.is_finite() { self.sx(data_end).min(plot.right()) } else { plot.right() };
        let (fits_l, fits_r) = (cx_px - px(12.) - w >= bounds.left(), cx_px + px(12.) + w <= plot.right());
        let flip = (cx_px > plot.left() + (extent_right - plot.left()) * 0.6 && fits_l) || !fits_r;
        let max_x = (bounds.right() - w).max(bounds.left());
        let (left_x, right_x) = (
            (cx_px - px(12.) - w).clamp(bounds.left(), max_x),
            (cx_px + px(12.)).clamp(bounds.left(), max_x),
        );
        let sides = match (flip, fits_l, fits_r) {
            (true, _, true) => vec![left_x, right_x],
            (false, true, true) => vec![right_x, left_x],
            (_, true, false) => vec![left_x],
            _ => vec![if flip { left_x } else { right_x }],
        };
        let covered = |bx: Pixels, by: Pixels| {
            let r = Bounds::new(point(bx - px(4.), by - px(4.)), size(w + px(8.), h + px(8.)));
            self.spec
                .series
                .iter()
                .map(|s| {
                    cached_envelope(&s.points, self.x0, self.x1, self.columns)
                        .iter()
                        .filter(|&&(x, y)| r.contains(&self.pt(x, y)))
                        .count()
                })
                .sum::<usize>()
                + point_ys.iter().filter(|&&y| y > r.top() && y < r.bottom()).count() * 50
        };
        let max_y = (bounds.bottom() - h).max(bounds.top());
        let (top_y, bot_y) = (
            (plot.top() + px(4.)).clamp(bounds.top(), max_y),
            (plot.bottom() - h - px(4.)).clamp(bounds.top(), max_y),
        );
        let (bx, by) = sides
            .iter()
            .flat_map(|&x| [(x, top_y), (x, bot_y)])
            .min_by_key(|&(x, y)| covered(x, y))
            .unwrap_or((sides[0], top_y));
        let rect = Bounds::new(point(bx, by), size(w, h));
        window.with_content_mask(Some(folo_ui::ContentMask { bounds }), |window| {
            window.paint_quad(folo_ui::quad(
                rect,
                px(6.),
                t.bg_overlay,
                px(1.),
                t.line_strong,
                folo_ui::BorderStyle::Solid,
            ));
            paint_text(window, cx, &title, point(bx + px(10.), by + px(6.)), t.text_tertiary, fs, false);
            for (i, (color, name, value)) in rows.iter().enumerate() {
                let y = by + px(6.) + px(16.) * (i as f32 + 1.);
                window.paint_quad(
                    fill(Bounds::new(point(bx + px(10.), y + px(4.)), size(px(8.), px(8.))), *color)
                        .corner_radii(px(2.)),
                );
                paint_text(window, cx, name, point(bx + px(24.), y), t.text_secondary, fs, false);
                paint_text(window, cx, value, point(bx + w - px(10.), y), t.text_primary, fs, true);
            }
        });
    }
}

fn paint_line_chart(
    t: &Theme,
    spec: &LineChart,
    bounds: Bounds<Pixels>,
    plot_cell: &Cell<Option<Bounds<Pixels>>>,
    window: &mut Window,
    cx: &mut App,
) {
    let (label_size, annot_size) = (ty::XS.size, ty::SM.size);
    let mut extents = [f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY];
    for s in &spec.series {
        let e = memo(&s.points, [2, 0, 0, 0], |pts| {
            let (mut lo, mut hi) = ((f32::INFINITY, f32::INFINITY), (f32::NEG_INFINITY, f32::NEG_INFINITY));
            for &(x, y) in pts.iter().filter(|p| finite_pt(p)) {
                lo = (lo.0.min(x), lo.1.min(y));
                hi = (hi.0.max(x), hi.1.max(y));
            }
            vec![lo, hi]
        });
        extents =
            [extents[0].min(e[0].0), extents[1].max(e[1].0), extents[2].min(e[0].1), extents[3].max(e[1].1)];
    }
    let has_data = extents[2].is_finite();
    let [x0, mut x1, y0, y1] = base_domain(extents, spec.x_range);
    if x1 <= x0 {
        x1 = x0 + 1.0;
    }
    let ya = resolve_y_axis(spec, y0, y1, f32::from(bounds.size.height));
    let label_w = ya.ylabels.iter().map(|l| text_width(window, l, label_size)).fold(px(30.), Pixels::max);
    let left = bounds.left() + label_w + px(10.);
    let avail_w = (bounds.right() - left - px(2.)).max(px(0.));
    let (named, gutter) = end_gutter(spec, window, x0, x1, avail_w);
    let plot_w = (avail_w - gutter).max(px(0.));
    let sx0 = |x: f32| left + plot_w * ((x - x0) / (x1 - x0));

    let ms: Vec<&Marker> =
        spec.markers.iter().filter(|m| m.x.is_finite() && (x0..=x1).contains(&m.x)).collect();
    let marker_layout = layout_markers(&ms, sx0, left, plot_w, bounds, window);
    let band = marker_layout.iter().map(|l| l.2 + 1).max().unwrap_or(0).max(spec.min_lanes) as f32 * LANE;
    let pow_pad = if ya.ypow.is_some() && spec.pow_caption { label_size + 10. } else { 0. };
    let (top_pad, bottom_pad) = if spec.axis_titles.is_some() {
        ((26. + band).max(pow_pad), 40.)
    } else {
        ((6. + band).max(pow_pad), 22.)
    };
    let plot_h = (bounds.size.height - px(top_pad) - px(bottom_pad)).max(px(0.));
    let plot = Bounds::new(point(left, bounds.top() + px(top_pad)), size(plot_w, plot_h));
    if plot_w <= px(0.) || plot_h <= px(0.) {
        plot_cell.set(None);
        return;
    }
    if let Some((xt, yt)) = spec.axis_titles {
        if let Some(f) = elide_text(window, yt, annot_size, bounds.size.width) {
            paint_text(window, cx, &f, bounds.origin, t.text_tertiary, annot_size, false);
        }
        if let Some(f) = elide_text(window, xt, annot_size, bounds.size.width) {
            let w = text_width(window, &f, annot_size);
            let x = clamp_in(plot.left() + (plot.size.width - w) / 2., bounds.left(), bounds.right() - w);
            paint_text(window, cx, &f, point(x, plot.bottom() + px(22.)), t.text_tertiary, annot_size, false);
        }
    }
    plot_cell.set(Some(plot));
    let ctx = PlotCtx {
        t,
        spec,
        bounds,
        plot,
        x0,
        x1,
        ly0: ya.ly0,
        ly1: ya.ly1,
        ystep: ya.ystep,
        columns: (plot.size.width / px(1.)).max(1.0) as usize,
        has_data,
    };

    window.paint_quad(fill(plot, t.bg_inset));
    if let Some(p) = ya.ypow.filter(|_| spec.pow_caption) {
        let f = format!("× 10{}", superscript(p));
        let px_x = (plot.left() - px(8.) - text_width(window, &f, label_size)).max(bounds.left());
        let px_y = (plot.top() - px(label_size + 10.)).max(bounds.top());
        paint_text(window, cx, &f, point(px_x, px_y), t.chart_label, label_size, false);
    }
    for (v, l) in ya.yticks.iter().zip(&ya.ylabels) {
        let y = ctx.sy(*v);
        paint_rect(window, plot.left(), y, plot.size.width, px(1.), t.chart_grid);
        paint_text(
            window,
            cx,
            l,
            point(plot.left() - px(8.), y - px(label_size / 2. + 2.)),
            t.chart_label,
            label_size,
            true,
        );
    }
    paint_rect(window, plot.left(), plot.bottom(), plot.size.width, px(1.), t.chart_axis);

    if let Some((from, label)) = &spec.future
        && *from < x1
    {
        let now = last_x(&spec.series);
        let fx = ctx.sx(if now.is_finite() { now.clamp(x0, x1) } else { *from }).max(plot.left());
        paint_rect(window, fx, plot.top(), plot.right() - fx, plot.size.height, t.bg_hover);
        paint_rect(window, fx, plot.top(), px(1.), plot.size.height, t.line_default);
        if let Some(fitted) = elide_text(window, label, annot_size, (plot.size.width - px(10.)).max(px(0.))) {
            let w = text_width(window, &fitted, annot_size);
            let lx = clamp_in(fx + px(6.), plot.left() + px(4.), plot.right() - w - px(6.));
            let in_band = band > 0.
                && !marker_layout
                    .iter()
                    .any(|(ox, ow, lane, _, _)| *lane == 0 && spans_overlap(*ox, *ow, lx, w, px(6.)));
            paint_text(
                window,
                cx,
                &fitted,
                point(lx, if in_band { plot.top() - px(band) } else { plot.top() + px(4.) }),
                t.text_tertiary,
                annot_size,
                false,
            );
        }
    }

    let max_x = spec.x_ticks.unwrap_or(((plot.size.width / px(90.)) as usize).clamp(2, 8));
    let xt = if spec.x_int { int_ticks(x0, x1, max_x) } else { even_ticks(x0, x1, max_x) };
    let (chip_min, chip_max) = ((plot.left() - px(4.)).max(bounds.left()), plot.right().min(bounds.right()));
    let max_chip_text = (chip_max - chip_min - px(10.)).max(px(0.));
    let chip_span = (!spec.readout && has_data)
        .then_some(spec.hover)
        .flatten()
        .filter(|f| f.is_finite())
        .and_then(|f| cursor_x(&spec.series, x0 + (x1 - x0) * f, x0, x1))
        .and_then(|v| {
            let fitted = elide_text(window, &chip_label(spec, v), annot_size, max_chip_text)?;
            let w = text_width(window, &fitted, annot_size) + px(10.);
            let left = clamp_in(ctx.sx(v) - w / 2., chip_min, chip_max - w);
            Some((left, left + w))
        });
    for v in &xt {
        let x = ctx.sx(*v);
        paint_rect(window, x, plot.bottom(), px(1.), px(4.), t.chart_axis);
        let l = (spec.x_fmt)(*v);
        let w = text_width(window, &l, label_size);
        let lx = clamp_in(x - w / 2., bounds.left(), bounds.right() - w);
        if chip_span.is_none_or(|(cl, cr)| !(lx < cr + px(4.) && lx + w > cl - px(4.))) {
            paint_text(window, cx, &l, point(lx, plot.bottom() + px(6.)), t.chart_label, label_size, false);
        }
    }

    for m in &ms {
        let x = ctx.sx(m.x);
        stroke_path(
            window,
            &[point(x, plot.top()), point(x, plot.bottom())],
            1.0,
            alpha(m.color, 0.5),
            DASHED,
        );
    }
    let mut ends: Vec<(Point<Pixels>, &super::spec::Series)> = Vec::new();
    let mask = Bounds::new(
        point(plot.left() - px(4.), plot.top() - px(4.)),
        size(plot.size.width + px(8.), plot.size.height + px(5.)),
    );
    window.with_content_mask(Some(folo_ui::ContentMask { bounds: mask }), |window| {
        for s in &spec.series {
            if s.points.is_empty() {
                continue;
            }
            let main = if s.smooth > 0.0 {
                let raw: Vec<_> = cached_envelope(&s.points, x0, x1, ctx.columns)
                    .iter()
                    .map(|&(x, y)| ctx.pt(x, y))
                    .collect();
                stroke_path(window, &raw, 1.0, alpha(s.color, 0.05), &[]);
                cached_envelope(&smoothed(&s.points, s.smooth), x0, x1, ctx.columns / 2 + 1)
            } else {
                cached_envelope(&s.points, x0, x1, ctx.columns)
            };
            let pts: Vec<_> = main.iter().map(|&(x, y)| ctx.pt(x, y)).collect();
            if s.area {
                fill_area(window, &pts, plot.bottom(), s.color, t.chart_area_opacity * 1.6);
            }
            stroke_path(
                window,
                &pts,
                s.width,
                s.color,
                if s.dotted {
                    DOTTED
                } else if s.dashed {
                    DASHED
                } else {
                    &[]
                },
            );
            if s.points.len() < 5 {
                for &(x, y) in s.points.iter().filter(|p| finite_pt(p)) {
                    disc(window, ctx.pt(x, y), 2.5, s.color);
                }
            }
            if let Some(&(x, y)) = main.last()
                && finite_pt(&(x, y))
                && (x0..=x1).contains(&x)
            {
                ends.push((ctx.pt(x, y), s));
            }
        }
    });

    let shown = one_live(ends.iter().map(|(_, s)| s.end));
    for ((c, s), &end) in ends.iter().zip(&shown) {
        paint_end(window, t, *c, end, end_ink(t, end, s.color, is_ink(t, s.color)));
    }
    if let Some((bx, by)) = spec.best.filter(|b| finite_pt(b) && (x0..=x1).contains(&b.0)) {
        let at: Vec<_> = ends
            .iter()
            .zip(&shown)
            .filter(|(_, end)| **end != End::None)
            .map(|((c, _), &end)| (f32::from(c.x), f32::from(c.y), end_radius(end)))
            .collect();
        let b = ctx.pt(bx, by);
        match merged_end((f32::from(b.x), f32::from(b.y)), &at) {
            Some(i) => paint_best(window, t, point(px(at[i].0), px(at[i].1)), Some(at[i].2)),
            None => paint_best(window, t, b, None),
        }
    }
    if named {
        paint_end_names(window, cx, t, &ends, plot, gutter > px(0.));
    }

    let mut placed: Vec<Point<Pixels>> = Vec::new();
    for &(x, y, c) in &spec.dots {
        if finite_pt(&(x, y)) && (x0..=x1).contains(&x) {
            let at = ctx.pt(x, y);
            let clear = |p: Point<Pixels>| {
                placed.iter().all(|q| f32::from(p.x - q.x).powi(2) + f32::from(p.y - q.y).powi(2) >= 63.9)
            };
            let p = std::iter::once(at)
                .chain([8f32, 12., 16.].into_iter().flat_map(|r| {
                    (0..8).map(move |k| {
                        let a = k as f32 * std::f32::consts::FRAC_PI_4;
                        point(at.x + px(r * a.cos()), at.y + px(r * a.sin()))
                    })
                }))
                .find(|&p| clear(p))
                .unwrap_or(at);
            placed.push(p);
            disc(window, p, 5., t.bg_inset);
            disc(window, p, 3.5, c);
        }
    }
    for (lx, w, lane, fitted, m) in &marker_layout {
        let r = Bounds::new(
            point(*lx, plot.top() - px(band) - px(1.) + px(*lane as f32 * LANE)),
            size(*w, px(15.)),
        );
        window.paint_quad(fill(r, t.bg_panel).corner_radii(px(3.)));
        paint_text(
            window,
            cx,
            fitted,
            point(r.left() + px(4.), r.top() + px(1.)),
            m.color,
            annot_size,
            false,
        );
    }

    ctx.paint_hover(chip_min, chip_max, max_chip_text, window, cx);
}

#[cfg(test)]
mod tests {
    use super::base_domain;

    const NONE: [f32; 4] = [f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY];

    #[test]
    fn an_empty_chart_keeps_its_planned_x_range() {
        assert_eq!(base_domain(NONE, Some((0., 4.))), [0., 4., 0., 1.]);
        assert_eq!(base_domain(NONE, None), [0., 1., 0., 1.]);
        assert_eq!(base_domain([1., 2., 0.3, 0.6], Some((0., 4.))), [0., 4., 0.3, 0.6]);
        assert_eq!(base_domain([1., 2., 0.3, 0.6], None), [1., 2., 0.3, 0.6]);
    }
}
