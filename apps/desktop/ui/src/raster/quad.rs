// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/shaders.hlsl (quad_fragment, quad_sdf,
// pick_corner_radius, over, dash_alpha, corner_dash_velocity, quarter_ellipse_sdf)
//! GPUI's quad fragment shader (`QuadShader`) and span-band decomposition (`QuadPrep`, `opaque_core`).

use super::{
    Target,
    blend::{Src, fill_span, rgba, sat},
    gradient::{GradientSpan, Paint},
    items::{IRect, raster_span},
};
use crate::{BackgroundTag, BorderStyle, Quad};
use std::sync::OnceLock;

const M_PI_F: f32 = std::f32::consts::PI;
const AA: f32 = 0.5;
const MAX_BAND: i32 = 1024;
const EPS: f32 = 1e-2;

// ── Quad fragment shader ────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub(crate) struct QuadShader {
    pub origin: [f32; 2],
    pub size: [f32; 2],
    pub radii: [f32; 4],
    pub widths: [f32; 4],
    pub border: [f32; 4],
    pub paint: Paint,
    pub dashed: bool,
}

#[inline]
fn corner_index(c2p: [f32; 2]) -> usize {
    match (c2p[0] < 0., c2p[1] < 0.) {
        (true, true) => 0,
        (false, true) => 1,
        (false, false) => 2,
        (true, false) => 3,
    }
}

#[inline]
pub(crate) fn pick_corner_radius(c2p: [f32; 2], radii: &[f32; 4]) -> f32 {
    radii[corner_index(c2p)]
}

#[inline]
pub(crate) fn quad_sdf_impl(cctp: [f32; 2], r: f32) -> f32 {
    if r == 0. {
        cctp[0].max(cctp[1])
    } else {
        let (mx, my) = (cctp[0].max(0.), cctp[1].max(0.));
        (mx * mx + my * my).sqrt() + cctp[0].max(cctp[1]).min(0.) - r
    }
}

#[inline]
pub(crate) fn quad_sdf(p: [f32; 2], origin: [f32; 2], size: [f32; 2], radii: &[f32; 4]) -> f32 {
    let half = [size[0] / 2., size[1] / 2.];
    let c2p = [p[0] - (origin[0] + half[0]), p[1] - (origin[1] + half[1])];
    let r = pick_corner_radius(c2p, radii);
    let ctp = [c2p[0].abs() - half[0], c2p[1].abs() - half[1]];
    quad_sdf_impl([ctp[0] + r, ctp[1] + r], r)
}

fn over(below: [f32; 4], above: [f32; 4]) -> [f32; 4] {
    let alpha = above[3] + below[3] * (1.0 - above[3]);
    if alpha <= 0. {
        return [0.; 4];
    }
    let k = below[3] * (1.0 - above[3]);
    [
        (above[0] * above[3] + below[0] * k) / alpha,
        (above[1] * above[3] + below[1] * k) / alpha,
        (above[2] * above[3] + below[2] * k) / alpha,
        alpha,
    ]
}

fn corner_dash_velocity(dv1: f32, dv2: f32) -> f32 {
    if dv1 == 0.0 {
        dv2
    } else if dv2 == 0.0 {
        dv1
    } else {
        dv1.min(dv2)
    }
}

fn dash_alpha(t: f32, period: f32, length: f32, dash_velocity: f32, aa: f32) -> f32 {
    let (half_period, half_length) = (period / 2.0, length / 2.0);
    let centered = (t + half_period - half_length) % period - half_period;
    sat(aa - (centered.abs() - half_length) / dash_velocity)
}

fn quarter_ellipse_sdf(pt: [f32; 2], radii: [f32; 2]) -> f32 {
    let v = [pt[0] / radii[0], pt[1] / radii[1]];
    ((v[0] * v[0] + v[1] * v[1]).sqrt() - 1.0) * (radii[0] + radii[1]) * -0.5
}

impl QuadShader {
    pub fn new(q: &Quad) -> Self {
        let origin = [q.bounds.origin.x.0, q.bounds.origin.y.0];
        let size = [q.bounds.size.width.0, q.bounds.size.height.0];
        let (r, w) = (&q.corner_radii, &q.border_widths);
        Self {
            origin,
            size,
            radii: [r.top_left.0, r.top_right.0, r.bottom_right.0, r.bottom_left.0],
            widths: [w.top.0, w.right.0, w.bottom.0, w.left.0],
            border: rgba(q.border_color),
            paint: Paint::new(&q.background, origin, size),
            dashed: q.border_style == BorderStyle::Dashed,
        }
    }

    pub fn unrounded(&self) -> bool {
        self.radii.iter().all(|&r| r == 0.)
    }

    pub fn unbordered(&self) -> bool {
        self.widths.iter().all(|&w| w == 0.)
    }

    pub fn eval_with(&self, x: i32, y: i32, bg: [f32; 4]) -> [f32; 4] {
        let unrounded = self.unrounded();
        if self.unbordered() && unrounded {
            return bg;
        }
        let half = [self.size[0] / 2., self.size[1] / 2.];
        let the_point = [x as f32 + 0.5 - self.origin[0], y as f32 + 0.5 - self.origin[1]];
        let c2p = [the_point[0] - half[0], the_point[1] - half[1]];
        let r = pick_corner_radius(c2p, &self.radii);
        let [w_t, w_r, w_b, w_l] = self.widths;
        let border = [if c2p[0] < 0. { w_l } else { w_r }, if c2p[1] < 0. { w_t } else { w_b }];
        let reduced = border.map(|w| if w == 0. { -AA } else { w });
        let ctp = [c2p[0].abs() - half[0], c2p[1].abs() - half[1]];
        let cctp = [ctp[0] + r, ctp[1] + r];
        let near_rounded = cctp[0] >= 0. && cctp[1] >= 0.;
        let sbic = [ctp[0] + reduced[0], ctp[1] + reduced[1]];
        if sbic[0] < -AA && sbic[1] < -AA && !near_rounded {
            return bg;
        }
        let outer = quad_sdf_impl(cctp, r);
        let inner = if cctp[0] <= 0. || cctp[1] <= 0. {
            -sbic[0].max(sbic[1])
        } else if sbic[0] > 0. || sbic[1] > 0. {
            -1.0
        } else if reduced[0] == reduced[1] {
            -(outer + reduced[0])
        } else {
            quarter_ellipse_sdf(cctp, [(r - reduced[0]).max(0.), (r - reduced[1]).max(0.)])
        };
        let mut color = bg;
        if inner.max(outer) < AA {
            let mut bc = self.border;
            if self.dashed {
                bc[3] *= self.dash(the_point, c2p, cctp, near_rounded, r, unrounded);
            }
            let blended = over(bg, bc);
            let f = sat(AA - inner);
            color = std::array::from_fn(|i| bg[i] + (blended[i] - bg[i]) * f);
        }
        color[3] *= sat(AA - outer);
        color
    }

    pub fn eval(&self, x: i32, y: i32) -> [f32; 4] {
        self.eval_with(x, y, self.paint.color_at(x as f32 + 0.5, y as f32 + 0.5))
    }

    fn dash(
        &self,
        the_point: [f32; 2],
        c2p: [f32; 2],
        cctp: [f32; 2],
        near: bool,
        r: f32,
        unrounded: bool,
    ) -> f32 {
        let size = self.size;
        let (dash_length_per_width, dash_period_per_width) = (2.0f32, 3.0f32);
        let dv_num = 1.0 / dash_period_per_width;
        let [w_t, w_r, w_b, w_l] = self.widths;
        let (t, max_t, dash_velocity);
        if unrounded {
            let is_horizontal = cctp[0] < cctp[1];
            let bw = if is_horizontal { w_b.max(w_t) } else { w_r.max(w_l) };
            dash_velocity = dv_num / bw;
            t = (if is_horizontal { the_point[0] } else { the_point[1] }) * dash_velocity;
            let side = if is_horizontal { size[0] } else { size[1] };
            // Fused `mul_add` matches fxc's `mad` contraction on the GPU.
            max_t = side.mul_add(dash_velocity, -(dash_length_per_width / dash_period_per_width));
        } else {
            let [r_tl, r_tr, r_br, r_bl] = self.radii;
            let dv = |w: f32| if w <= 0. { 0. } else { dv_num / w };
            let (dv_t, dv_r, dv_b, dv_l) = (dv(w_t), dv(w_r), dv(w_b), dv(w_l));
            let (cdv_tr, cdv_br, cdv_bl, cdv_tl) = (
                corner_dash_velocity(dv_t, dv_r),
                corner_dash_velocity(dv_b, dv_r),
                corner_dash_velocity(dv_b, dv_l),
                corner_dash_velocity(dv_t, dv_l),
            );
            let q = M_PI_F / 2.0;
            let upto_tr = (size[0] - r_tl - r_tr) * dv_t;
            let upto_r = upto_tr + r_tr * q * cdv_tr;
            let upto_br = upto_r + (size[1] - r_tr - r_br) * dv_r;
            let upto_b = upto_br + r_br * q * cdv_br;
            let upto_bl = upto_b + (size[0] - r_br - r_bl) * dv_b;
            let upto_l = upto_bl + r_bl * q * cdv_bl;
            let upto_tl = upto_l + (size[1] - r_bl - r_tl) * dv_l;
            max_t = upto_tl + r_tl * q * cdv_tl;
            if near {
                let corner_t = cctp[1].atan2(cctp[0]) * r;
                (dash_velocity, t) = match (c2p[0] >= 0., c2p[1] < 0.) {
                    (true, true) => (cdv_tr, upto_r - corner_t * cdv_tr),
                    (true, false) => (cdv_br, upto_br + corner_t * cdv_br),
                    (false, false) => (cdv_bl, upto_l - corner_t * cdv_bl),
                    (false, true) => (cdv_tl, upto_tl + corner_t * cdv_tl),
                };
            } else if cctp[0] < cctp[1] {
                (dash_velocity, t) = if c2p[1] < 0. {
                    (dv_t, (the_point[0] - r_tl) * dv_t)
                } else {
                    (dv_b, upto_bl - (the_point[0] - r_bl) * dv_b)
                };
            } else {
                (dash_velocity, t) = if c2p[0] < 0. {
                    (dv_l, upto_tl - (the_point[1] - r_tl) * dv_l)
                } else {
                    (dv_r, upto_r + (the_point[1] - r_tr) * dv_r)
                };
            }
        }
        let dash_length = dash_length_per_width / dash_period_per_width;
        if max_t >= 1.0 {
            dash_alpha(t, max_t / max_t.floor(), dash_length, dash_velocity, AA)
        } else if unrounded && max_t > dash_length {
            dash_alpha(t, max_t, dash_length, dash_velocity, AA)
        } else {
            1.0
        }
    }
}

// ── Span-band decomposition ─────────────────────────────────────────────────────────────────────────

pub(crate) enum QuadMode {
    Bands,
    GradientBands(GradientSpan),
    GradientFill(GradientSpan),
    PerPixel,
}

pub(crate) struct QuadPrep {
    pub sh: QuadShader,
    pub mode: QuadMode,
    fx0: i32,
    fx1: i32,
    split_x: i32,
    fy0: i32,
    fy1: i32,
    split_y: i32,
    bg: Src,
    inside2: [f32; 4],
    outside2: [f32; 4],
    span: [i32; 4],
    edges: OnceLock<Option<Edges>>,
}

struct Edges {
    cols: [Vec<Src>; 2],
    rows: Vec<[Src; 2]>,
}

#[inline]
fn band_inset(r: f32, w: f32) -> f32 {
    r.max((if w == 0. { -AA } else { w }) + AA).max(AA)
}

#[inline]
pub(crate) fn is_plain_quad(q: &Quad) -> bool {
    let (r, w) = (&q.corner_radii, &q.border_widths);
    [r.top_left, r.top_right, r.bottom_right, r.bottom_left, w.top, w.right, w.bottom, w.left]
        .iter()
        .all(|v| v.0 == 0.)
}

#[inline]
fn ctp(i: i32, origin: f32, size: f32) -> (f32, bool) {
    let half = size / 2.;
    let c2p = (i as f32 + 0.5 - origin) - half;
    (c2p.abs() - half, c2p < 0.)
}

fn free_range(origin: f32, size: f32, t_low: f32, t_high: f32) -> (i32, i32, i32) {
    let (lo, hi) = raster_span(origin, origin + size);
    let free = |i: i32| {
        let (c, low) = ctp(i, origin, size);
        c < -(if low { t_low } else { t_high })
    };
    let low_half = |i: i32| ctp(i, origin, size).1;
    let mut split = ((origin + size / 2. - 0.5).ceil() as i32).clamp(lo, hi);
    while split > lo && !low_half(split - 1) {
        split -= 1;
    }
    while split < hi && low_half(split) {
        split += 1;
    }
    let mut f0 = ((origin + t_low - 0.5).floor() as i32).saturating_add(1).clamp(lo, split);
    while f0 > lo && free(f0 - 1) {
        f0 -= 1;
    }
    while f0 < split && !free(f0) {
        f0 += 1;
    }
    let mut f1 = ((origin + size - t_high - 0.5).ceil() as i32).clamp(split, hi);
    while f1 < hi && free(f1) {
        f1 += 1;
    }
    while f1 > split && !free(f1 - 1) {
        f1 -= 1;
    }
    if f0 == split && f1 == split { (split, split, split) } else { (f0, f1, split) }
}

impl QuadPrep {
    pub fn new(sh: QuadShader, grad: Option<GradientSpan>) -> Self {
        let [r_tl, r_tr, r_br, r_bl] = sh.radii;
        let [w_t, w_r, w_b, w_l] = sh.widths;
        let (fx0, fx1, split_x) = free_range(
            sh.origin[0],
            sh.size[0],
            band_inset(r_tl.max(r_bl), w_l),
            band_inset(r_tr.max(r_br), w_r),
        );
        let (fy0, fy1, split_y) = free_range(
            sh.origin[1],
            sh.size[1],
            band_inset(r_tl.max(r_tr), w_t),
            band_inset(r_bl.max(r_br), w_b),
        );
        let mode = if sh.dashed || !(sh.paint.is_solid() || sh.paint.is_gradient()) {
            QuadMode::PerPixel
        } else if let Some(g) = grad {
            if sh.unrounded() && sh.unbordered() {
                QuadMode::GradientFill(g)
            } else {
                QuadMode::GradientBands(g)
            }
        } else {
            QuadMode::Bands
        };
        let bg = Src::new(sh.paint.solid);
        let reduced = |w: f32| if w == 0. { -AA } else { w };
        let (mut inside2, mut outside2) = ([-1.; 4], [f32::INFINITY; 4]);
        for (k, &(bx, by)) in [(w_l, w_t), (w_r, w_t), (w_r, w_b), (w_l, w_b)].iter().enumerate() {
            let r = sh.radii[k];
            if r <= 0. {
                continue;
            }
            outside2[k] = (r + AA + EPS) * (r + AA + EPS);
            let (rx, ry) = (reduced(bx), reduced(by));
            let inner = r - rx.max(0.) - AA - EPS;
            if rx == ry && inner > 0. {
                inside2[k] = inner * inner;
            }
        }
        let (x0, x1) = raster_span(sh.origin[0], sh.origin[0] + sh.size[0]);
        let (y0, y1) = raster_span(sh.origin[1], sh.origin[1] + sh.size[1]);
        Self {
            sh,
            mode,
            fx0,
            fx1,
            split_x,
            fy0,
            fy1,
            split_y,
            bg,
            inside2,
            outside2,
            span: [x0, y0, x1, y1],
            edges: OnceLock::new(),
        }
    }

    fn rep_row(&self, half: usize) -> i32 {
        if half == 0 { self.fy0 } else { self.fy1 - 1 }
    }

    fn edges(&self) -> Option<&Edges> {
        self.edges
            .get_or_init(|| {
                let [x0, y0, x1, y1] = self.span;
                if [self.fx0 - x0, x1 - self.fx1, self.fy0 - y0, y1 - self.fy1].iter().any(|&b| b > MAX_BAND)
                {
                    return None;
                }
                let has_rows = [self.fy0 < self.fy1.min(self.split_y), self.fy0.max(self.split_y) < self.fy1];
                let cols = [0, 1].map(|half| {
                    if !has_rows[half] {
                        return Vec::new();
                    }
                    let rep = self.rep_row(half);
                    (x0..self.fx0).chain(self.fx1..x1).map(|x| self.eval(x, rep)).collect()
                });
                let (left, right) = (self.fx0 < self.split_x, self.split_x < self.fx1);
                let rows = (y0..self.fy0)
                    .chain(self.fy1..y1)
                    .map(|y| {
                        [
                            if left { self.eval(self.fx0, y) } else { Src::NOOP },
                            if right { self.eval(self.fx1 - 1, y) } else { Src::NOOP },
                        ]
                    })
                    .collect();
                Some(Edges { cols, rows })
            })
            .as_ref()
    }

    fn eval(&self, x: i32, y: i32) -> Src {
        if matches!(self.mode, QuadMode::Bands) {
            let sh = &self.sh;
            let half = [sh.size[0] / 2., sh.size[1] / 2.];
            let c2p = [x as f32 + 0.5 - sh.origin[0] - half[0], y as f32 + 0.5 - sh.origin[1] - half[1]];
            let k = corner_index(c2p);
            let r = sh.radii[k];
            let (cx, cy) = (c2p[0].abs() - half[0] + r, c2p[1].abs() - half[1] + r);
            if r > 0. && cx >= 0. && cy >= 0. {
                let d2 = cx * cx + cy * cy;
                if d2 >= self.outside2[k] {
                    return Src::NOOP;
                }
                if d2 <= self.inside2[k] {
                    return self.bg;
                }
            }
        }
        Src::new(self.sh.eval(x, y))
    }

    pub fn draw(&self, t: &mut Target, r: IRect) {
        match &self.mode {
            QuadMode::PerPixel => {
                for y in r.y0..r.y1 {
                    for (x, p) in (r.x0..r.x1).zip(t.row(y, r.x0, r.x1).iter_mut()) {
                        *p = self.eval(x, y).over(*p);
                    }
                }
            }
            QuadMode::GradientFill(g) => {
                for y in r.y0..r.y1 {
                    g.draw(t.row(y, r.x0, r.x1), r.x0, y);
                }
            }
            QuadMode::GradientBands(g) => self.draw_gradient_bands(t, r, g),
            QuadMode::Bands => self.draw_bands(t, r),
        }
    }

    fn free_cols(&self, r: &IRect) -> (i32, i32) {
        let a = self.fx0.clamp(r.x0, r.x1);
        (a, self.fx1.clamp(a, r.x1))
    }

    fn draw_bands(&self, t: &mut Target, r: IRect) {
        let (a, b) = self.free_cols(&r);
        let edges = self.edges();
        let [x0, y0, ..] = self.span;
        let col = |x: i32| (if x < self.fx0 { x - x0 } else { self.fx0 - x0 + x - self.fx1 }) as usize;
        let row_of = |y: i32| (if y < self.fy0 { y - y0 } else { self.fy0 - y0 + y - self.fy1 }) as usize;
        for y in r.y0..r.y1 {
            let row = t.row(y, r.x0, r.x1);
            if y >= self.fy0 && y < self.fy1 {
                let half = (y >= self.split_y) as usize;
                for x in (r.x0..a).chain(b..r.x1) {
                    let s = match edges {
                        Some(e) => e.cols[half][col(x)],
                        None => self.eval(x, self.rep_row(half)),
                    };
                    let p = &mut row[(x - r.x0) as usize];
                    *p = s.over(*p);
                }
                fill_span(&mut row[(a - r.x0) as usize..(b - r.x0) as usize], &self.bg);
            } else {
                for x in (r.x0..a).chain(b..r.x1) {
                    let p = &mut row[(x - r.x0) as usize];
                    *p = self.eval(x, y).over(*p);
                }
                let m = self.split_x.clamp(a, b);
                let colours = match edges {
                    Some(e) => e.rows[row_of(y)],
                    None => [
                        if a < m { self.eval(self.fx0, y) } else { Src::NOOP },
                        if m < b { self.eval(self.fx1 - 1, y) } else { Src::NOOP },
                    ],
                };
                fill_span(&mut row[(a - r.x0) as usize..(m - r.x0) as usize], &colours[0]);
                fill_span(&mut row[(m - r.x0) as usize..(b - r.x0) as usize], &colours[1]);
            }
        }
    }

    fn draw_gradient_bands(&self, t: &mut Target, r: IRect, g: &GradientSpan) {
        let (a, b) = self.free_cols(&r);
        for y in r.y0..r.y1 {
            let row = t.row(y, r.x0, r.x1);
            if y >= self.fy0 && y < self.fy1 {
                for x in (r.x0..a).chain(b..r.x1) {
                    let p = &mut row[(x - r.x0) as usize];
                    *p = self.eval(x, y).over(*p);
                }
                g.draw(&mut row[(a - r.x0) as usize..(b - r.x0) as usize], a, y);
            } else {
                for (x, p) in (r.x0..r.x1).zip(row.iter_mut()) {
                    *p = self.eval(x, y).over(*p);
                }
            }
        }
    }
}

/// Conservative opaque interior rectangle of `q` inside `rect` for tile occlusion.
pub(crate) fn opaque_core(q: &Quad, rect: IRect) -> IRect {
    let bg = &q.background;
    if bg.tag != BackgroundTag::Solid || bg.solid.a.is_nan() || bg.solid.a < 1. {
        return IRect::EMPTY;
    }
    if is_plain_quad(q) {
        return rect;
    }
    if q.border_style == BorderStyle::Dashed {
        return IRect::EMPTY;
    }
    let (r, w, o, s) = (&q.corner_radii, &q.border_widths, q.bounds.origin, q.bounds.size);
    let x0 = (o.x.0 + band_inset(r.top_left.0.max(r.bottom_left.0), w.left.0) + 1.).ceil();
    let x1 = (o.x.0 + s.width.0 - band_inset(r.top_right.0.max(r.bottom_right.0), w.right.0) - 1.).floor();
    let y0 = (o.y.0 + band_inset(r.top_left.0.max(r.top_right.0), w.top.0) + 1.).ceil();
    let y1 =
        (o.y.0 + s.height.0 - band_inset(r.bottom_left.0.max(r.bottom_right.0), w.bottom.0) - 1.).floor();
    IRect::new(x0 as i32, y0 as i32, x1 as i32, y1 as i32).intersect(&rect)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Background, Bounds, Corners, Edges, Hsla, ScaledPixels, hsla, linear_color_stop, linear_gradient,
        point,
        raster::{FrameMut, items::pixel_rect},
        size,
    };

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn f(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (self.next() >> 40) as f32 / (1u64 << 24) as f32 * (hi - lo)
        }
        fn pick<T: Copy>(&mut self, v: &[T]) -> T {
            v[(self.next() % v.len() as u64) as usize]
        }
    }

    fn px(v: f32) -> ScaledPixels {
        ScaledPixels(v)
    }

    fn random_quad(rng: &mut Rng, gradient: bool) -> Quad {
        let r = |rng: &mut Rng| {
            if rng.next().is_multiple_of(3) { 0. } else { rng.pick(&[1.5, 3., 4.5, 6., 9., 12., 30.]) }
        };
        let bw = |rng: &mut Rng| {
            if rng.next().is_multiple_of(2) { 0. } else { rng.pick(&[1., 1.5, 2., 3., 0.75]) }
        };
        let col = |rng: &mut Rng| -> Hsla {
            hsla(rng.f(0., 1.), rng.f(0., 1.), rng.f(0., 1.), rng.pick(&[1., 0.5, 0.9, 0.2]))
        };
        let background: Background = if gradient {
            linear_gradient(rng.f(0., 360.), linear_color_stop(col(rng), 0.), linear_color_stop(col(rng), 1.))
        } else {
            col(rng).into()
        };
        Quad {
            bounds: Bounds::new(
                point(px(rng.pick(&[3., 3.5, 4.25, 2.75])), px(rng.pick(&[2., 2.5, 3.1, 4.6]))),
                size(px(rng.f(4., 90.)), px(rng.f(4., 70.))),
            ),
            clip: Bounds::new(point(px(0.), px(0.)), size(px(200.), px(200.))),
            background,
            border_color: col(rng),
            corner_radii: Corners {
                top_left: px(r(rng)),
                top_right: px(r(rng)),
                bottom_right: px(r(rng)),
                bottom_left: px(r(rng)),
            },
            border_widths: Edges {
                top: px(bw(rng)),
                right: px(bw(rng)),
                bottom: px(bw(rng)),
                left: px(bw(rng)),
            },
            border_style: BorderStyle::Solid,
        }
    }

    fn render_quad(q: &Quad, bg: u32, tile: Option<i32>) -> Vec<u32> {
        let (w, h) = (128, 96);
        let mut buf = vec![bg; (w * h) as usize];
        let sh = QuadShader::new(q);
        let rect = pixel_rect(&q.bounds, &q.clip).intersect(&IRect::new(0, 0, w, h));
        let Some(tile) = tile else {
            for y in rect.y0..rect.y1 {
                for x in rect.x0..rect.x1 {
                    let p = &mut buf[(y * w + x) as usize];
                    *p = Src::new(sh.eval(x, y)).over(*p);
                }
            }
            return buf;
        };
        let g = (q.background.tag == BackgroundTag::LinearGradient)
            .then(|| GradientSpan::new(&sh.paint, GradientSpan::table(&sh.paint).into()));
        let p = QuadPrep::new(sh, g);
        let fm = FrameMut::new(&mut buf, w as u32);
        for ty in (0..h).step_by(tile as usize) {
            for tx in (0..w).step_by(tile as usize) {
                let t = IRect::new(tx, ty, (tx + tile).min(w), (ty + tile).min(h));
                let r = rect.intersect(&t);
                if !r.is_empty() {
                    // SAFETY: one target at a time, inside the buffer.
                    p.draw(&mut unsafe { fm.target(t) }, r);
                }
            }
        }
        buf
    }

    #[test]
    fn solid_gradient_opaque_core_and_dashed_quads_match_shader() {
        let mut rng = Rng(7);
        for case in 0..400 {
            let q = random_quad(&mut rng, false);
            let want = render_quad(&q, 0x203040, None);
            for tile in [64, 7] {
                assert_eq!(render_quad(&q, 0x203040, Some(tile)), want, "case {case} tile {tile}");
            }
        }

        let mut rng = Rng(11);
        for case in 0..100 {
            let q = random_quad(&mut rng, true);
            let want = render_quad(&q, 0x102030, None);
            let a = render_quad(&q, 0x102030, Some(64));
            assert_eq!(a, render_quad(&q, 0x102030, Some(5)), "case {case}: tile invariant");
            let diff = a
                .iter()
                .zip(&want)
                .map(|(&x, &y)| {
                    (0..3).map(|c| ((x >> (c * 8)) & 0xff).abs_diff((y >> (c * 8)) & 0xff)).max().unwrap()
                })
                .max()
                .unwrap_or(0);
            assert!(diff <= 1, "case {case}: max diff {diff}");
        }

        let mut rng = Rng(3);
        for case in 0..300 {
            let mut q = random_quad(&mut rng, false);
            q.background = hsla(0.3, 0.5, 0.5, 1.).into();
            let core = opaque_core(&q, pixel_rect(&q.bounds, &q.clip));
            let sh = QuadShader::new(&q);
            let bg = Src::new(sh.paint.solid).packed;
            for y in core.y0..core.y1 {
                for x in core.x0..core.x1 {
                    assert_eq!(Src::new(sh.eval(x, y)).over(0x123456), bg, "case {case} ({x},{y})");
                }
            }
        }

        let sh = QuadShader::new(&Quad {
            bounds: Bounds::new(point(px(0.), px(0.)), size(px(19.99997), px(21.))),
            clip: Bounds::new(point(px(0.), px(0.)), size(px(40.), px(40.))),
            background: hsla(0., 0., 0., 0.).into(),
            border_color: hsla(0.7, 1., 0.74, 1.),
            corner_radii: Corners::default(),
            border_widths: Edges { top: px(1.5), right: px(1.5), bottom: px(1.5), left: px(1.5) },
            border_style: BorderStyle::Dashed,
        });
        let (mut dashes, mut inside) = (0, false);
        for y in 0..21 {
            let on = sh.eval(0, y)[3] > 0.5;
            dashes += (on && !inside) as u32;
            inside = on;
        }
        assert_eq!(dashes, 5);
    }
}
