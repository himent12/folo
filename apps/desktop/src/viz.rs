//! Images with detection boxes and label chips, painted on a canvas (`design/README.md`).

use std::sync::{Arc, LazyLock};

use folo_ui::{
    App, BorderStyle, Bounds, Corners, Edges, FontWeight, Hsla, Pixels, Point, RenderImage, SharedString,
    TextRun, Window, fill, point, px, quad, size, transparent_black,
};

use crate::theme::{SANS, Theme, alpha, tokens, ty};

#[derive(Clone, Debug)]
pub struct DrawBox {
    pub class: u32,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub label: Option<SharedString>,
    pub score: Option<f32>,
    /// Ground truth drawn as a thin dashed outline without a label chip.
    pub truth: bool,
    pub highlight: bool,
    pub dim: bool,
    /// Shared-chip group: only the first eligible box placed receives a chip.
    pub one_of: bool,
}

impl DrawBox {
    pub fn new(class: u32, x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self {
            class,
            x1,
            y1,
            x2,
            y2,
            label: None,
            score: None,
            truth: false,
            highlight: false,
            dim: false,
            one_of: false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fit {
    Cover,
    Contain,
}

fn fit_scale(bw: f32, bh: f32, w: f32, h: f32, fit: Fit, zoom: f32) -> Option<f32> {
    if ![bw, bh, w, h, zoom].into_iter().all(f32::is_finite) || w <= 0. || h <= 0. || zoom <= 0. {
        return None;
    }
    Some(
        match fit {
            Fit::Cover => (bw / w).max(bh / h),
            Fit::Contain => (bw / w).min(bh / h),
        } * zoom,
    )
}

/// Clamp pan so at least a 48 px strip of the image stays in view.
pub fn clamp_pan(b: Bounds<Pixels>, w: f32, h: f32, fit: Fit, zoom: f32, pan: (f32, f32)) -> (f32, f32) {
    let (bw, bh) = (f32::from(b.size.width), f32::from(b.size.height));
    if bw <= 0. || bh <= 0. {
        return (0., 0.);
    }
    let Some(s) = fit_scale(bw, bh, w, h, fit, zoom) else { return (0., 0.) };
    let keep = |view: f32, drawn: f32| ((view + drawn) / 2. - 48.).max(0.);
    let (px_, py_) = (if pan.0.is_finite() { pan.0 } else { 0. }, if pan.1.is_finite() { pan.1 } else { 0. });
    (px_.clamp(-keep(bw, w * s), keep(bw, w * s)), py_.clamp(-keep(bh, h * s), keep(bh, h * s)))
}

pub fn image_rect(b: Bounds<Pixels>, w: f32, h: f32, fit: Fit, zoom: f32, pan: (f32, f32)) -> Bounds<Pixels> {
    let (bw, bh) = (f32::from(b.size.width).max(0.), f32::from(b.size.height).max(0.));
    let Some(s) = fit_scale(bw, bh, w, h, fit, zoom) else {
        return Bounds::new(b.origin, size(px(0.), px(0.)));
    };
    let ((dw, dh), pan) = ((w * s, h * s), clamp_pan(b, w, h, fit, zoom, pan));
    Bounds::new(
        point(
            px(f32::from(b.left()) + (bw - dw) / 2. + pan.0),
            px(f32::from(b.top()) + (bh - dh) / 2. + pan.1),
        ),
        size(px(dw), px(dh)),
    )
}

static TNUM_FEATURES: LazyLock<folo_ui::FontFeatures> =
    LazyLock::new(|| folo_ui::FontFeatures(Arc::new(vec![("tnum".into(), 1)])));

fn run(text: &str, weight: FontWeight, color: Hsla) -> TextRun {
    TextRun {
        len: text.len(),
        font: folo_ui::Font { weight, features: TNUM_FEATURES.clone(), ..folo_ui::font(SANS) },
        color,
        background_color: None,
        underline: None,
        strikethrough: None,
    }
}

fn paint_box_outline(
    window: &mut Window,
    r: Bounds<Pixels>,
    b: &DrawBox,
    color: Hsla,
    halo: Hsla,
    accent: Hsla,
) {
    let a = if b.dim { 0.3 } else { 1.0 };
    if b.highlight && !b.truth {
        window.paint_quad(fill(r, alpha(color, tokens::CLASS_FILL_OPACITY * 1.6)));
    }
    let (halo_a, stroke, ink, style) = if b.truth {
        (0.6 * a, 1., alpha(color, 0.9 * a), BorderStyle::Dashed)
    } else if b.highlight {
        (0.8 * a, 3., alpha(accent, a), BorderStyle::Solid)
    } else {
        (0.8 * a, 2., alpha(color, a), BorderStyle::Solid)
    };
    window.paint_quad(quad(
        r.dilate(px(1.)),
        px(0.),
        transparent_black(),
        px(1.),
        alpha(halo, halo_a),
        BorderStyle::Solid,
    ));
    window.paint_quad(quad(r, px(0.), transparent_black(), Edges::all(px(stroke)), ink, style));
}

struct ChipCtx<'a> {
    t: &'a Theme,
    bounds: Bounds<Pixels>,
    clip: Bounds<Pixels>,
    rects: &'a [Option<Bounds<Pixels>>],
    strong: &'a [Bounds<Pixels>],
    reveal: bool,
    dense: bool,
}

impl ChipCtx<'_> {
    fn place(
        &self,
        window: &mut Window,
        b: &DrawBox,
        r: Bounds<Pixels>,
        i: usize,
        placed: &[Bounds<Pixels>],
    ) -> Option<Chip> {
        let visible = r.intersect(&self.clip);
        if ((r.size.height < px(20.) || r.size.width < px(20.)) && !b.highlight)
            || visible.size.width < px(4.)
            || visible.size.height < px(4.)
        {
            return None;
        }
        let compact = self.bounds.size.width < px(480.);
        let (strict, fs, color) =
            (compact && !self.reveal, if compact { 10. } else { ty::XS.size }, self.t.class(b.class));
        let (chip_bg, ink) = if b.highlight {
            (self.t.accent_solid, self.t.accent_on)
        } else if b.dim {
            if strict {
                return None;
            }
            let muted = crate::theme::over(self.t.bg_panel, alpha(color, 0.25));
            (muted, alpha(self.t.readable_on(muted), 0.7))
        } else {
            (color, rgba(tokens::CLASS_CHIP_TEXT))
        };
        let mut name = b.label.clone().unwrap_or_default();
        let score = b
            .score
            .filter(|_| self.bounds.size.width >= px(140.))
            .map(|s| format!("{s:.2}"))
            .unwrap_or_default();
        if name.is_empty() && score.is_empty() {
            return None;
        }
        let shape = |w: &mut Window, text: SharedString, wt: FontWeight| {
            let r = run(&text, wt, ink);
            w.text_system().shape_line(text, px(fs), &[r], None)
        };
        let (mut name_line, score_line) = (
            shape(window, name.clone(), FontWeight::MEDIUM),
            shape(window, score.clone().into(), FontWeight::NORMAL),
        );
        if !score.is_empty()
            && !name.is_empty()
            && name_line.width + px(5.) + score_line.width + px(10.) > self.clip.size.width - px(4.)
        {
            name = Default::default();
            name_line = shape(window, name.clone(), FontWeight::MEDIUM);
        }
        if score.is_empty() && !b.highlight && name_line.width + px(10.) > self.clip.size.width - px(4.) {
            return None;
        }
        let gap = if score.is_empty() || name.is_empty() { px(0.) } else { px(5.) };
        let (cw, ch) =
            (name_line.width + gap + score_line.width + px(10.), px(if compact { 14. } else { 16. }));
        let area = |x: &Bounds<Pixels>| f32::from(x.size.width) * f32::from(x.size.height);
        let tall_enough = visible.size.height >= if b.one_of { ch + px(4.) } else { ch * 2. };
        if !b.highlight && (area(&visible) < area(&r) * 0.5 || strict && (!tall_enough || placed.len() >= 4))
        {
            return None;
        }
        let clamp_x = |x: Pixels| {
            let (lo, hi) =
                (visible.left().max(self.clip.left()), visible.right().min(self.clip.right()) - cw);
            if hi >= lo { x.max(lo).min(hi) } else { x.min(self.clip.right() - cw).max(self.clip.left()) }
        };
        let (vt, vb, lx) =
            (r.top().max(self.clip.top()), r.bottom().min(self.clip.bottom()), visible.left() - px(1.));
        let rx = if cw <= visible.size.width { visible.right() - cw + px(1.) } else { lx };
        let candidates = [
            point(clamp_x(lx), r.top() - ch - px(1.)),
            point(clamp_x(rx), r.top() - ch - px(1.)),
            point(clamp_x(visible.left() + px(1.)), vt + px(1.)),
            point(clamp_x(rx - px(2.)), vt + px(1.)),
            point(clamp_x(visible.left() + px(1.)), vb - ch - px(1.)),
            point(clamp_x(rx - px(2.)), vb - ch - px(1.)),
        ];
        let fits = |o: Point<Pixels>| o.y >= self.clip.top() && o.y + ch <= self.clip.bottom();
        let free = |c: &Bounds<Pixels>| {
            !placed.iter().any(|p| p.dilate(px(2.)).intersects(c))
                && !(b.dim && self.strong.iter().any(|s| s.dilate(px(2.)).intersects(c)))
        };
        let inside = (1..4)
            .map(|k| point(clamp_x(visible.left() + px(1.)), vt + px(1.) + (ch + px(2.)) * k as f32))
            .filter(|o| o.y + ch <= vb - px(1.));
        let crosses = |c: &Bounds<Pixels>| {
            self.rects.iter().enumerate().any(|(j, o)| {
                let Some(o) = o.filter(|_| j != i) else { return false };
                let inner = o.dilate(px(-2.));
                let within = c.left() >= inner.left()
                    && c.right() <= inner.right()
                    && c.top() >= inner.top()
                    && c.bottom() <= inner.bottom();
                o.dilate(px(2.)).intersects(c) && !within
            })
        };
        let spots = candidates.iter().copied().chain(inside);
        let open = |o: &Point<Pixels>| fits(*o) && free(&Bounds::new(*o, size(cw, ch)));
        // A comparison pane often puts several small objects against the top
        // of the image. Try a free outer edge before covering their pixels.
        // The chip stays attached to its box, inside the visible crop.
        let beside = [
            point(clamp_x(lx), vb + px(1.)),
            point(clamp_x(rx), vb + px(1.)),
            point(visible.right() + px(1.), vt),
            point(visible.left() - cw - px(1.), vt),
            point(visible.right() + px(1.), vb - ch),
            point(visible.left() - cw - px(1.), vb - ch),
        ];
        let clear = (!self.dense)
            .then(|| {
                let outer = beside
                    .into_iter()
                    .filter(|o| self.reveal && o.x >= self.clip.left() && o.x + cw <= self.clip.right());
                candidates[..2]
                    .iter()
                    .copied()
                    .chain(outer)
                    .chain(spots.clone().skip(2))
                    .find(|o| open(o) && !crosses(&Bounds::new(*o, size(cw, ch))))
            })
            .flatten();
        let free_spot = clear.or_else(|| {
            if self.dense || b.highlight {
                spots.clone().find(open)
            } else if !strict || b.one_of {
                candidates[2..].iter().copied().find(open)
            } else {
                None
            }
        });
        let origin = free_spot.or_else(|| {
            b.highlight.then(|| candidates.iter().copied().find(|o| fits(*o)).unwrap_or(candidates[2]))
        })?;
        let (ty_, lh) = if compact { (origin.y + px(1.), px(12.)) } else { (origin.y + px(1.5), px(13.)) };
        Some(Chip {
            bounds: Bounds::new(origin, size(cw, ch)),
            bg: chip_bg,
            name: name_line,
            score: score_line,
            gap,
            ty: ty_,
            lh,
        })
    }
}

/// Paint an image (or placeholder well) with detection boxes in image pixel coordinates.
#[allow(clippy::too_many_arguments)]
pub fn paint_image_with_boxes(
    t: &Theme,
    window: &mut Window,
    cx: &mut App,
    bounds: Bounds<Pixels>,
    img: Option<&Arc<RenderImage>>,
    (w, h): (f32, f32),
    boxes: &[DrawBox],
    fit: Fit,
    zoom: f32,
    pan: (f32, f32),
    labels: bool,
    reveal: bool,
    corner: f32,
) {
    let scale = window.scale_factor();
    let raw_rect = image_rect(bounds, w.max(1.), h.max(1.), fit, zoom, pan);
    let rect = Bounds::new(
        point(
            px((f32::from(raw_rect.origin.x) * scale).floor() / scale),
            px((f32::from(raw_rect.origin.y) * scale).floor() / scale),
        ),
        size(
            px((f32::from(raw_rect.size.width) * scale).ceil() / scale),
            px((f32::from(raw_rect.size.height) * scale).ceil() / scale),
        ),
    );
    let clip = bounds.intersect(&rect);
    window.with_content_mask(Some(folo_ui::ContentMask { bounds }), |window| {
        match img {
            Some(img) => {
                let _ = window.paint_image(
                    raw_rect,
                    Corners::all(px(if fit == Fit::Cover { corner } else { 0. })),
                    img.clone(),
                    0,
                    false,
                );
            }
            None => window.paint_quad(fill(rect, t.bg_raised)),
        }
        if clip.size.width <= px(0.) || clip.size.height <= px(0.) {
            return;
        }
        window.with_content_mask(Some(folo_ui::ContentMask { bounds: clip }), |window| {
            let (sx, sy) = (f32::from(rect.size.width) / w.max(1.), f32::from(rect.size.height) / h.max(1.));
            let snap = |v: Pixels| px((f32::from(v) * scale).round() / scale);
            let mut order: Vec<&DrawBox> = boxes.iter().collect();
            order.sort_by_key(|b| (b.highlight as u8, !b.dim as u8));
            let screen_rects: Vec<Bounds<Pixels>> = order
                .iter()
                .map(|b| {
                    Bounds::from_corners(
                        point(snap(rect.left() + px(b.x1 * sx)), snap(rect.top() + px(b.y1 * sy))),
                        point(snap(rect.left() + px(b.x2 * sx)), snap(rect.top() + px(b.y2 * sy))),
                    )
                })
                .collect();
            let rects: Vec<Option<Bounds<Pixels>>> =
                order.iter().zip(&screen_rects).map(|(b, &r)| (!b.truth).then_some(r)).collect();
            let strong: Vec<Bounds<Pixels>> = order
                .iter()
                .zip(&screen_rects)
                .filter(|(b, _)| !b.dim && !b.truth)
                .map(|(_, &r)| r)
                .collect();
            let mut chips: Vec<Option<Chip>> = order.iter().map(|_| None).collect();

            if labels {
                let (mut placed, mut one_done, mut seq) =
                    (Vec::new(), false, (0..order.len()).collect::<Vec<_>>());
                let area = |b: &DrawBox| (b.x2 - b.x1) * (b.y2 - b.y1);
                seq.sort_by(|&x, &y| {
                    let (a, b) = (order[x], order[y]);
                    b.highlight
                        .cmp(&a.highlight)
                        .then(a.dim.cmp(&b.dim))
                        .then(b.score.unwrap_or(0.).total_cmp(&a.score.unwrap_or(0.)))
                        .then(area(b).total_cmp(&area(a)))
                });
                let ctx = ChipCtx {
                    t,
                    bounds,
                    clip,
                    rects: &rects,
                    strong: &strong,
                    reveal,
                    dense: order.len() > 256,
                };
                for i in seq {
                    let b = order[i];
                    if b.truth || (b.one_of && one_done) || (b.label.is_none() && b.score.is_none()) {
                        continue;
                    }
                    if let Some(chip) = ctx.place(window, b, screen_rects[i], i, &placed) {
                        placed.push(chip.bounds);
                        one_done |= b.one_of;
                        chips[i] = Some(chip);
                    }
                }
            }

            let (halo, group) = (rgba(tokens::CLASS_HALO), |b: &DrawBox| (b.highlight, b.dim));
            for (i, &b) in order.iter().enumerate() {
                if i > 0 && group(order[i - 1]) != group(b) {
                    for c in chips[..i].iter_mut().filter_map(Option::take) {
                        c.paint(window, cx);
                    }
                }
                paint_box_outline(window, screen_rects[i], b, t.class(b.class), halo, t.accent_solid);
            }
            for c in chips.iter_mut().filter_map(Option::take) {
                c.paint(window, cx);
            }
        });
    });
}

struct Chip {
    bounds: Bounds<Pixels>,
    bg: Hsla,
    name: folo_ui::ShapedLine,
    score: folo_ui::ShapedLine,
    gap: Pixels,
    ty: Pixels,
    lh: Pixels,
}

impl Chip {
    fn paint(self, window: &mut Window, cx: &mut App) {
        window.paint_quad(fill(self.bounds, self.bg).corner_radii(px(tokens::radius::XS)));
        let x = self.bounds.origin.x + px(5.);
        let _ = self.name.paint(point(x, self.ty), self.lh, window, cx);
        let _ = self.score.paint(point(x + self.name.width + self.gap, self.ty), self.lh, window, cx);
    }
}

fn rgba(v: u32) -> Hsla {
    folo_ui::rgba(v).into()
}

pub fn zoom_step(zoom: f32, pan: (f32, f32), f: f32) -> (f32, (f32, f32)) {
    let z = (zoom * f).clamp(1.0, 12.0);
    if z <= 1.0 {
        return (1.0, (0., 0.));
    }
    let k = z / zoom;
    (z, (pan.0 * k, pan.1 * k))
}

pub fn zoom_about(
    bounds: Bounds<Pixels>,
    (w, h): (f32, f32),
    zoom: f32,
    pan: (f32, f32),
    cursor: Point<Pixels>,
    new_zoom: f32,
) -> (f32, f32) {
    if !new_zoom.is_finite() || new_zoom <= 1.0 {
        return (0., 0.);
    }
    let rect = image_rect(bounds, w, h, Fit::Contain, zoom, pan);
    let (rw, rh) = (f32::from(rect.size.width), f32::from(rect.size.height));
    if rw <= 0. || rh <= 0. {
        return (0., 0.);
    }
    let (fx, fy) = (f32::from(cursor.x - rect.left()) / rw, f32::from(cursor.y - rect.top()) / rh);
    let fresh = image_rect(bounds, w, h, Fit::Contain, new_zoom, (0., 0.));
    clamp_pan(
        bounds,
        w,
        h,
        Fit::Contain,
        new_zoom,
        (
            f32::from(cursor.x) - fx * f32::from(fresh.size.width) - f32::from(fresh.left()),
            f32::from(cursor.y) - fy * f32::from(fresh.size.height) - f32::from(fresh.top()),
        ),
    )
}

pub fn to_image(
    bounds: Bounds<Pixels>,
    (w, h): (f32, f32),
    fit: Fit,
    zoom: f32,
    pan: (f32, f32),
    p: Point<Pixels>,
) -> (f32, f32) {
    let rect = image_rect(bounds, w, h, fit, zoom, pan);
    let (rw, rh) = (f32::from(rect.size.width), f32::from(rect.size.height));
    if rw <= 0. || rh <= 0. {
        return (-1., -1.);
    }
    (f32::from(p.x - rect.left()) / rw * w, f32::from(p.y - rect.top()) / rh * h)
}

pub fn hit_box(boxes: &[DrawBox], x: f32, y: f32) -> Option<usize> {
    boxes
        .iter()
        .enumerate()
        .filter(|(_, b)| x >= b.x1 && x <= b.x2 && y >= b.y1 && y <= b.y2)
        .min_by(|a, b| {
            ((a.1.x2 - a.1.x1) * (a.1.y2 - a.1.y1)).total_cmp(&((b.1.x2 - b.1.x1) * (b.1.y2 - b.1.y1)))
        })
        .map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zoom_step_holds_still_at_the_cap() {
        assert_eq!(
            (zoom_step(2.0, (10., -4.), 2.0), zoom_step(12.0, (30., 6.), 1.4), zoom_step(1.2, (5., 5.), 0.5)),
            ((4.0, (20., -8.)), (12.0, (30., 6.)), (1.0, (0., 0.)))
        );
        let (z, p) = zoom_step(10.0, (10., 0.), 1.4);
        assert!(z == 12.0 && (p.0 - 12.0).abs() < 1e-4);
    }

    #[test]
    fn contain_letterboxes_and_cover_crops() {
        let b = Bounds::new(point(px(0.), px(0.)), size(px(200.), px(100.)));
        let (c, v) = (
            image_rect(b, 100., 100., Fit::Contain, 1.0, (0., 0.)),
            image_rect(b, 100., 100., Fit::Cover, 1.0, (0., 0.)),
        );
        assert_eq!(
            (f32::from(c.size.width), f32::from(c.left()), f32::from(v.size.width), f32::from(v.top())),
            (100., 50., 200., -50.)
        );
    }

    #[test]
    fn mapping_round_trips() {
        let b = Bounds::new(point(px(10.), px(20.)), size(px(400.), px(300.)));
        let r = image_rect(b, 640., 480., Fit::Contain, 2.0, (13., -7.));
        let (x, y) = to_image(
            b,
            (640., 480.),
            Fit::Contain,
            2.0,
            (13., -7.),
            point(r.left() + r.size.width / 4., r.top() + r.size.height / 2.),
        );
        assert!((x - 160.).abs() < 0.01 && (y - 240.).abs() < 0.01);
    }

    #[test]
    fn zoom_keeps_the_cursor_point() {
        let (b, cursor) =
            (Bounds::new(point(px(0.), px(0.)), size(px(400.), px(300.))), point(px(130.), px(90.)));
        let before = to_image(b, (640., 480.), Fit::Contain, 1.0, (0., 0.), cursor);
        let pan = zoom_about(b, (640., 480.), 1.0, (0., 0.), cursor, 3.0);
        let after = to_image(b, (640., 480.), Fit::Contain, 3.0, pan, cursor);
        assert!((before.0 - after.0).abs() < 0.01 && (before.1 - after.1).abs() < 0.01);
    }

    #[test]
    fn hit_prefers_smallest() {
        let boxes = [DrawBox::new(0, 0., 0., 100., 100.), DrawBox::new(1, 10., 10., 20., 20.)];
        assert_eq!(
            (hit_box(&boxes, 15., 15.), hit_box(&boxes, 50., 50.), hit_box(&boxes, 150., 50.)),
            (Some(1), Some(0), None)
        );
    }

    #[test]
    fn degenerate_bounds_and_dims_never_produce_nan() {
        let mk = |w, h| Bounds::new(point(px(10.), px(20.)), size(px(w), px(h)));
        let (valid_b, zero_b, neg_b) = (mk(400., 300.), mk(0., 300.), mk(-10., -20.));
        for (b, dims, zoom, pan) in [
            (valid_b, (0., 480.), 2.0, (10., 10.)),
            (valid_b, (640., 0.), 2.0, (10., 10.)),
            (valid_b, (f32::NAN, 480.), 2.0, (10., 10.)),
            (zero_b, (640., 480.), 2.0, (10., 10.)),
            (neg_b, (640., 480.), 2.0, (10., 10.)),
            (valid_b, (640., 480.), 0.0, (10., 10.)),
            (valid_b, (640., 480.), f32::NAN, (f32::NAN, f32::INFINITY)),
        ] {
            let p = clamp_pan(b, dims.0, dims.1, Fit::Contain, zoom, pan);
            let r = image_rect(b, dims.0, dims.1, Fit::Contain, zoom, pan);
            let z = zoom_about(b, dims, zoom, pan, point(px(50.), px(50.)), 2.5);
            let m = to_image(b, dims, Fit::Contain, zoom, pan, point(px(50.), px(50.)));
            assert!(
                [
                    p.0,
                    p.1,
                    f32::from(r.origin.x),
                    f32::from(r.origin.y),
                    f32::from(r.size.width),
                    f32::from(r.size.height),
                    z.0,
                    z.1,
                    m.0,
                    m.1
                ]
                .into_iter()
                .all(f32::is_finite)
            );
        }
        assert_eq!(
            to_image(zero_b, (640., 480.), Fit::Contain, 1.0, (0., 0.), point(px(10.), px(20.))),
            (-1., -1.)
        );
        assert_eq!(clamp_pan(valid_b, 640., 480., Fit::Contain, 2.0, (f32::NAN, f32::INFINITY)), (0., 0.));
    }

    #[test]
    fn comparison_labels_use_a_free_edge_without_hiding_the_detection() {
        use folo_ui::{AppContext, Context, IntoElement, Render, div};
        struct Pane;
        impl Render for Pane {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
            }
        }
        let (mut app, window, _) = crate::ui::open_headless(1.5, true, |_| Pane);
        app.update(|cx| {
            cx.update_window(window, |_, w, cx| {
                let clip = Bounds::new(point(px(0.), px(0.)), size(px(200.), px(120.)));
                let object = Bounds::new(point(px(8.), px(0.)), size(px(32.), px(32.)));
                let b = DrawBox { label: Some("bolt".into()), ..DrawBox::new(0, 8., 0., 40., 32.) };
                let ctx = ChipCtx {
                    t: &crate::theme::theme(cx),
                    bounds: clip,
                    clip,
                    rects: &[Some(object)],
                    strong: &[object],
                    reveal: true,
                    dense: false,
                };
                let first = ctx.place(w, &b, object, 0, &[]).unwrap().bounds;
                let next = ctx.place(w, &b, object, 0, &[first]).unwrap().bounds;
                assert!(!first.intersects(&next));
                for chip in [first, next] {
                    assert!(!object.intersects(&chip));
                    assert!(chip.left() >= clip.left() && chip.right() <= clip.right());
                    assert!(chip.top() >= clip.top() && chip.bottom() <= clip.bottom());
                }
            })
        })
        .unwrap();
    }

    #[test]
    fn unclipped_detections_never_paint_into_letterbox_padding() {
        use folo_ui::{
            AppContext, Context, HeadlessApp, HeadlessOptions, IntoElement, ParentElement, Render,
            RenderImage, Styled, TextBackend, WindowBounds, WindowOptions, canvas, div, rgb,
        };
        let img = Arc::new(RenderImage::new(vec![image::Frame::new(
            image::RgbaImage::from_raw(100, 100, [0xC0, 0x40, 0x20, 0xFF].repeat(10_000)).unwrap(),
        )]));
        struct View(Arc<RenderImage>, (f32, f32));
        impl Render for View {
            fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
                let (t, img, pan) = (crate::theme::theme(cx), self.0.clone(), self.1);
                let boxes = vec![
                    DrawBox {
                        label: Some("circle".into()),
                        score: Some(0.95),
                        ..DrawBox::new(0, -10., 5., 70., 80.)
                    },
                    DrawBox {
                        label: Some("wide".into()),
                        score: Some(0.88),
                        highlight: true,
                        ..DrawBox::new(1, -40., -10., 140., 110.)
                    },
                    DrawBox { truth: true, ..DrawBox::new(2, -20., 10., 120., 90.) },
                ];
                div().size_full().bg(rgb(0x101010)).child(
                    canvas(
                        |_, _, _| (),
                        move |b, _, window, cx| {
                            paint_image_with_boxes(
                                &t,
                                window,
                                cx,
                                b,
                                Some(&img),
                                (100., 100.),
                                &boxes,
                                Fit::Contain,
                                1.0,
                                pan,
                                true,
                                true,
                                0.,
                            )
                        },
                    )
                    .size_full(),
                )
            }
        }
        for (lw, lh, scale_factor, pan, dev_w, dev_h, x0, x1) in [
            (400., 200., 1.0, (0.75, 0.0), 400, 200, 100, 300),
            (660., 400., 1.75, (0.0, 0.0), 1155, 700, 227, 927),
        ] {
            let ws = size(px(lw), px(lh));
            let mut app =
                HeadlessApp::new(HeadlessOptions { size: ws, scale_factor, text: TextBackend::Native });
            let win_img = img.clone();
            let window = app.update(|cx: &mut App| {
                cx.text_system()
                    .add_fonts(crate::FONTS.iter().map(|f| std::borrow::Cow::Borrowed(*f)).collect())
                    .unwrap();
                cx.set_global(Theme::new(crate::theme::Mode::Dark));
                let opts = WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(Bounds::new(point(px(0.), px(0.)), ws))),
                    ..Default::default()
                };
                cx.open_window(opts, |_, cx| cx.new(|_| View(win_img, pan))).unwrap()
            });
            let frame = app.frame(window.into());
            for y in 0..dev_h {
                for x in (0..x0).chain(x1..dev_w) {
                    assert_eq!(frame.pixel(x, y), 0x0010_1010, "scale={scale_factor}: leaked at ({x}, {y})");
                }
            }
            let overlay = (0..dev_h)
                .flat_map(|y| (x0..x1).map(move |x| frame.pixel(x, y)))
                .filter(|&p| p != 0x0010_1010 && p != 0x0020_40C0)
                .count();
            assert!(overlay > 200, "scale={scale_factor}: overlay pixels {overlay}");
        }
    }
}
