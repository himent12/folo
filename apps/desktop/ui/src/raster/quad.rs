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

const M_PI_F: f32 = std::f32::consts::PI;
const AA: f32 = 0.5;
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
            (dash_velocity, t) = if near {
                let ct = cctp[1].atan2(cctp[0]) * r;
                match (c2p[0] >= 0., c2p[1] < 0.) {
                    (true, true) => (cdv_tr, upto_r - ct * cdv_tr),
                    (true, false) => (cdv_br, upto_br + ct * cdv_br),
                    (false, false) => (cdv_bl, upto_l - ct * cdv_bl),
                    (false, true) => (cdv_tl, upto_tl + ct * cdv_tl),
                }
            } else if cctp[0] < cctp[1] {
                if c2p[1] < 0. {
                    (dv_t, (the_point[0] - r_tl) * dv_t)
                } else {
                    (dv_b, upto_bl - (the_point[0] - r_bl) * dv_b)
                }
            } else if c2p[0] < 0. {
                (dv_l, upto_tl - (the_point[1] - r_tl) * dv_l)
            } else {
                (dv_r, upto_r + (the_point[1] - r_tr) * dv_r)
            };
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
    bx0: i32,
    bx1: i32,
    split_x: i32,
    fy0: i32,
    fy1: i32,
    by0: i32,
    by1: i32,
    split_y: i32,
    bg: Src,
    blended_src: Src,
    half: [f32; 2],
    blended: [f32; 4],
    unrounded: bool,
    unbordered: bool,
    no_border_blend: bool,
    inside2: [f32; 4],
    outside2: [f32; 4],
}

#[inline]
fn band_inset(r: f32, w: f32) -> f32 {
    r.max((if w == 0. { -AA } else { w }) + AA).max(AA)
}

#[inline]
fn quad_insets(r: [f32; 4], w: [f32; 4]) -> [f32; 4] {
    [
        band_inset(r[0].max(r[3]), w[3]),
        band_inset(r[1].max(r[2]), w[1]),
        band_inset(r[0].max(r[1]), w[0]),
        band_inset(r[3].max(r[2]), w[2]),
    ]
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

fn snap_edge(mut v: i32, lo: i32, hi: i32, left: impl Fn(i32) -> bool) -> i32 {
    v = v.clamp(lo, hi);
    while v > lo && !left(v - 1) {
        v -= 1;
    }
    while v < hi && left(v) {
        v += 1;
    }
    v
}

fn free_range(origin: f32, size: f32, t_low: f32, t_high: f32) -> (i32, i32, i32) {
    let (lo, hi) = raster_span(origin, origin + size);
    let free = |i: i32| {
        let (c, low) = ctp(i, origin, size);
        c < -(if low { t_low } else { t_high })
    };
    let split = snap_edge((origin + size / 2. - 0.5).ceil() as i32, lo, hi, |i| ctp(i, origin, size).1);
    let f0 = snap_edge(((origin + t_low - 0.5).floor() as i32).saturating_add(1), lo, split, |i| !free(i));
    let f1 = snap_edge((origin + size - t_high - 0.5).ceil() as i32, split, hi, free);
    if f0 == split && f1 == split { (split, split, split) } else { (f0, f1, split) }
}

fn border_free_range(origin: f32, size: f32, split: i32, w_low: f32, w_high: f32) -> (i32, i32) {
    let (lo, hi) = raster_span(origin, origin + size);
    let (red_low, red_high) =
        (if w_low == 0. { -AA } else { w_low }, if w_high == 0. { -AA } else { w_high });
    let (t_low, t_high) = ((red_low + AA).max(AA), (red_high + AA).max(AA));
    let free = |i: i32| {
        let (c, low) = ctp(i, origin, size);
        c + (if low { red_low } else { red_high }) < -AA
    };
    let b0 = snap_edge(((origin + t_low - 0.5).floor() as i32).saturating_add(1), lo, split, |i| !free(i));
    let b1 = snap_edge((origin + size - t_high - 0.5).ceil() as i32, split, hi, free);
    if b0 == split && b1 == split { (split, split) } else { (b0, b1) }
}

impl QuadPrep {
    pub fn new(sh: QuadShader, grad: Option<GradientSpan>) -> Self {
        let [w_t, w_r, w_b, w_l] = sh.widths;
        let [in_l, in_r, in_t, in_b] = quad_insets(sh.radii, sh.widths);
        let (fx0, fx1, split_x) = free_range(sh.origin[0], sh.size[0], in_l, in_r);
        let (fy0, fy1, split_y) = free_range(sh.origin[1], sh.size[1], in_t, in_b);
        let (bx0, bx1) = border_free_range(sh.origin[0], sh.size[0], split_x, w_l, w_r);
        let (by0, by1) = border_free_range(sh.origin[1], sh.size[1], split_y, w_t, w_b);
        let finite_geom = sh.origin.iter().all(|v| v.is_finite())
            && sh.size.iter().all(|v| v.is_finite() && *v >= 0.)
            && sh.radii.iter().all(|v| v.is_finite() && *v >= 0.)
            && sh.widths.iter().all(|v| v.is_finite() && *v >= 0.);
        let unrounded = sh.unrounded();
        let unbordered = sh.unbordered();
        let mode = match grad {
            _ if sh.dashed || !finite_geom || !(sh.paint.is_solid() || sh.paint.is_gradient()) => {
                QuadMode::PerPixel
            }
            Some(g) if unrounded && unbordered => QuadMode::GradientFill(g),
            Some(g) => QuadMode::GradientBands(g),
            None => QuadMode::Bands,
        };
        let bg = Src::new(sh.paint.solid);
        let blended = if sh.dashed { [0.; 4] } else { over(sh.paint.solid, sh.border) };
        let blended_src = if sh.dashed {
            Src::NOOP
        } else {
            Src::new(std::array::from_fn(|i| sh.paint.solid[i] + (blended[i] - sh.paint.solid[i])))
        };
        let no_border_blend = !sh.dashed && blended == sh.paint.solid;
        let reduced = |w: f32| if w == 0. { -AA } else { w };
        let (mut inside2, mut outside2) = ([-1.; 4], [f32::INFINITY; 4]);
        for (k, &(bx, by)) in [(w_l, w_t), (w_r, w_t), (w_r, w_b), (w_l, w_b)].iter().enumerate() {
            let r = sh.radii[k];
            if r <= 0. || !r.is_finite() {
                continue;
            }
            let out2 = (r + AA + EPS) * (r + AA + EPS);
            if out2.is_finite() {
                outside2[k] = out2;
            }
            let (rx, ry) = (reduced(bx), reduced(by));
            let inner = r - rx.max(ry).max(0.) - AA - EPS;
            if inner > 0. {
                let in2 = inner * inner;
                if in2.is_finite() {
                    inside2[k] = in2;
                }
            }
        }
        let half = [sh.size[0] / 2., sh.size[1] / 2.];
        Self {
            sh,
            mode,
            fx0,
            fx1,
            bx0,
            bx1,
            split_x,
            fy0,
            fy1,
            by0,
            by1,
            split_y,
            bg,
            blended_src,
            half,
            blended,
            unrounded,
            unbordered,
            no_border_blend,
            inside2,
            outside2,
        }
    }

    #[inline]
    fn rep_row(&self, half: usize) -> i32 {
        if half == 0 { self.fy0 } else { self.fy1 - 1 }
    }

    #[inline]
    fn eval_bands_px(&self, x: i32, y: i32) -> Src {
        if self.unbordered && self.unrounded {
            return self.bg;
        }
        let sh = &self.sh;
        let half = self.half;
        let the_point = [x as f32 + 0.5 - sh.origin[0], y as f32 + 0.5 - sh.origin[1]];
        let c2p = [the_point[0] - half[0], the_point[1] - half[1]];
        let k = corner_index(c2p);
        let r = sh.radii[k];
        let ctp = [c2p[0].abs() - half[0], c2p[1].abs() - half[1]];
        let cctp = [ctp[0] + r, ctp[1] + r];
        let near_rounded = cctp[0] >= 0. && cctp[1] >= 0.;
        if r > 0. && near_rounded {
            let d2 = cctp[0] * cctp[0] + cctp[1] * cctp[1];
            if d2.is_finite() {
                if d2 >= self.outside2[k] {
                    return Src::NOOP;
                }
                if d2 <= self.inside2[k] {
                    return self.bg;
                }
            }
        }
        let [w_t, w_r, w_b, w_l] = sh.widths;
        let border = [if c2p[0] < 0. { w_l } else { w_r }, if c2p[1] < 0. { w_t } else { w_b }];
        let reduced = border.map(|w| if w == 0. { -AA } else { w });
        let sbic = [ctp[0] + reduced[0], ctp[1] + reduced[1]];
        if sbic[0] < -AA && sbic[1] < -AA && !near_rounded {
            return self.bg;
        }
        let outer = quad_sdf_impl(cctp, r);
        if outer >= AA {
            return Src::NOOP;
        }
        let bg = sh.paint.solid;
        if self.no_border_blend {
            if bg[3] <= 0. {
                return Src::NOOP;
            }
            if outer <= -AA {
                return self.bg;
            }
            let mut color = bg;
            color[3] *= sat(AA - outer);
            return Src::new(color);
        }
        let inner = if cctp[0] <= 0. || cctp[1] <= 0. {
            -sbic[0].max(sbic[1])
        } else if sbic[0] > 0. || sbic[1] > 0. {
            -1.0
        } else if reduced[0] == reduced[1] {
            -(outer + reduced[0])
        } else {
            quarter_ellipse_sdf(cctp, [(r - reduced[0]).max(0.), (r - reduced[1]).max(0.)])
        };
        if outer <= -AA {
            if inner >= AA {
                return self.bg;
            }
            if inner <= -AA {
                return self.blended_src;
            }
        }
        let mut color = bg;
        if inner.max(outer) < AA {
            let f = sat(AA - inner);
            color = std::array::from_fn(|i| bg[i] + (self.blended[i] - bg[i]) * f);
        }
        color[3] *= sat(AA - outer);
        Src::new(color)
    }

    fn eval(&self, x: i32, y: i32) -> Src {
        if matches!(self.mode, QuadMode::Bands) {
            return self.eval_bands_px(x, y);
        }
        Src::new(self.sh.eval(x, y))
    }

    pub fn draw(&self, t: &mut Target, r: IRect) {
        match &self.mode {
            QuadMode::PerPixel => {
                for y in r.y0..r.y1 {
                    for (x, p) in (r.x0..r.x1).zip(t.row(y, r.x0, r.x1).iter_mut()) {
                        let s = self.eval(x, y);
                        if !s.is_noop() {
                            *p = s.over(*p);
                        }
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

    fn border_cols(&self, r: &IRect) -> (i32, i32) {
        let a = self.bx0.clamp(r.x0, r.x1);
        (a, self.bx1.clamp(a, r.x1))
    }

    #[inline(always)]
    fn blend_range(&self, row: &mut [u32], rx0: i32, x0: i32, x1: i32, y: i32) {
        for x in x0..x1 {
            let s = self.eval_bands_px(x, y);
            if !s.is_noop() {
                let p = &mut row[(x - rx0) as usize];
                *p = s.over(*p);
            }
        }
    }

    #[inline]
    fn draw_corner(&self, row: &mut [u32], rx0: i32, x_lo: i32, x_hi: i32, y: i32, k: usize, left: bool) {
        if x_lo >= x_hi {
            return;
        }
        let sh = &self.sh;
        let r = sh.radii[k];
        if r > 0. {
            let half = self.half;
            let cy = ((y as f32 + 0.5 - sh.origin[1]) - half[1]).abs() - half[1] + r;
            if cy >= 0. {
                let cy2 = cy * cy;
                let (out2, in2) = (self.outside2[k], self.inside2[k]);
                if x_hi - x_lo <= 4 || !out2.is_finite() || !cy2.is_finite() {
                    self.blend_range(row, rx0, x_lo, x_hi, y);
                    return;
                }
                let cx_of = |x: i32| ((x as f32 + 0.5 - sh.origin[0]) - half[0]).abs() - half[0] + r;
                if left {
                    let edge_x = sh.origin[0] + r - 0.5;
                    let cx_end =
                        snap_edge((edge_x.floor() as i32).saturating_add(1), x_lo, x_hi, |x| cx_of(x) >= 0.);
                    let arc_start = if cy2 >= out2 {
                        cx_end
                    } else {
                        let g = (edge_x - (out2 - cy2).sqrt()).floor() as i32;
                        snap_edge(g, x_lo, cx_end, |x| {
                            let cx = cx_of(x);
                            cx * cx + cy2 >= out2
                        })
                    };
                    let arc_end = if in2 >= 0. && cy2 <= in2 {
                        let g = (edge_x - (in2 - cy2).sqrt()).ceil() as i32;
                        snap_edge(g, arc_start, cx_end, |x| {
                            let cx = cx_of(x);
                            cx * cx + cy2 > in2
                        })
                    } else {
                        cx_end
                    };
                    self.blend_range(row, rx0, arc_start, arc_end, y);
                    if arc_end < cx_end {
                        fill_span(&mut row[(arc_end - rx0) as usize..(cx_end - rx0) as usize], &self.bg);
                    }
                    self.blend_range(row, rx0, cx_end, x_hi, y);
                } else {
                    let edge_x = sh.origin[0] + sh.size[0] - r - 0.5;
                    let cx_start = snap_edge(edge_x.ceil() as i32, x_lo, x_hi, |x| cx_of(x) < 0.);
                    self.blend_range(row, rx0, x_lo, cx_start, y);
                    let arc_end = if cy2 >= out2 {
                        cx_start
                    } else {
                        let g = (edge_x + (out2 - cy2).sqrt()).ceil() as i32;
                        snap_edge(g, cx_start, x_hi, |x| {
                            let cx = cx_of(x);
                            cx * cx + cy2 < out2
                        })
                    };
                    let arc_start = if in2 >= 0. && cy2 <= in2 {
                        let g = ((edge_x + (in2 - cy2).sqrt()).floor() as i32).saturating_add(1);
                        snap_edge(g, cx_start, arc_end, |x| {
                            let cx = cx_of(x);
                            cx * cx + cy2 <= in2
                        })
                    } else {
                        cx_start
                    };
                    if cx_start < arc_start {
                        fill_span(&mut row[(cx_start - rx0) as usize..(arc_start - rx0) as usize], &self.bg);
                    }
                    self.blend_range(row, rx0, arc_start, arc_end, y);
                }
                return;
            }
        }
        if y >= self.by0 && y < self.by1 {
            if left {
                let ba = self.bx0.clamp(x_lo, x_hi);
                self.blend_range(row, rx0, x_lo, ba, y);
                fill_span(&mut row[(ba - rx0) as usize..(x_hi - rx0) as usize], &self.bg);
            } else {
                let bb = self.bx1.clamp(x_lo, x_hi);
                fill_span(&mut row[(x_lo - rx0) as usize..(bb - rx0) as usize], &self.bg);
                self.blend_range(row, rx0, bb, x_hi, y);
            }
            return;
        }
        self.blend_range(row, rx0, x_lo, x_hi, y);
    }

    fn draw_bands(&self, t: &mut Target, r: IRect) {
        let (a, b) = self.free_cols(&r);
        let (ba, bb) = self.border_cols(&r);
        let mid_y0 = self.fy0.clamp(r.y0, r.y1);
        let mid_y1 = self.fy1.clamp(mid_y0, r.y1);

        for y in r.y0..mid_y0 {
            self.draw_cap_row(t, r, y, a, b, 0, 1);
        }

        if mid_y0 < mid_y1 {
            let (ia, ib) = ((ba - r.x0) as usize, (bb - r.x0) as usize);
            let (left_len, right_len) = (ia, (r.x1 - bb) as usize);
            if left_len == 0 && right_len == 0 {
                if !self.bg.is_noop() {
                    for y in mid_y0..mid_y1 {
                        fill_span(t.row(y, r.x0, r.x1), &self.bg);
                    }
                }
            } else {
                let split = self.split_y.clamp(mid_y0, mid_y1);
                let mut left_buf = [Src::NOOP; 8];
                let mut right_buf = [Src::NOOP; 8];
                for (half, y0, y1) in [(0usize, mid_y0, split), (1usize, split, mid_y1)] {
                    if y0 >= y1 {
                        continue;
                    }
                    let rep = self.rep_row(half);
                    if left_len <= left_buf.len() && right_len <= right_buf.len() {
                        for (i, slot) in left_buf[..left_len].iter_mut().enumerate() {
                            *slot = self.eval_bands_px(r.x0 + i as i32, rep);
                        }
                        for (i, slot) in right_buf[..right_len].iter_mut().enumerate() {
                            *slot = self.eval_bands_px(bb + i as i32, rep);
                        }
                        let (lb, rb) = (&left_buf[..left_len], &right_buf[..right_len]);
                        let draw_bg = !self.bg.is_noop() && ia < ib;
                        for y in y0..y1 {
                            let row = t.row(y, r.x0, r.x1);
                            for (p, s) in row[..ia].iter_mut().zip(lb) {
                                if !s.is_noop() {
                                    *p = s.over(*p);
                                }
                            }
                            if draw_bg {
                                fill_span(&mut row[ia..ib], &self.bg);
                            }
                            for (p, s) in row[ib..].iter_mut().zip(rb) {
                                if !s.is_noop() {
                                    *p = s.over(*p);
                                }
                            }
                        }
                    } else {
                        for y in y0..y1 {
                            let row = t.row(y, r.x0, r.x1);
                            self.blend_range(row, r.x0, r.x0, ba, rep);
                            fill_span(&mut row[ia..ib], &self.bg);
                            self.blend_range(row, r.x0, bb, r.x1, rep);
                        }
                    }
                }
            }
        }

        for y in mid_y1..r.y1 {
            self.draw_cap_row(t, r, y, a, b, 3, 2);
        }
    }

    #[inline]
    fn draw_cap_row(&self, t: &mut Target, r: IRect, y: i32, a: i32, b: i32, kl: usize, kr: usize) {
        let row = t.row(y, r.x0, r.x1);
        self.draw_corner(row, r.x0, r.x0, a, y, kl, true);
        self.draw_corner(row, r.x0, b, r.x1, y, kr, false);
        if a < b {
            let (ia, ib) = ((a - r.x0) as usize, (b - r.x0) as usize);
            if y >= self.by0 && y < self.by1 {
                fill_span(&mut row[ia..ib], &self.bg);
            } else {
                let m = self.split_x.clamp(a, b);
                let im = (m - r.x0) as usize;
                let c0 = if a < m { self.eval_bands_px(self.fx0, y) } else { Src::NOOP };
                let c1 = if m < b { self.eval_bands_px(self.fx1 - 1, y) } else { Src::NOOP };
                if a < m && m < b && c0 == c1 {
                    fill_span(&mut row[ia..ib], &c0);
                } else {
                    fill_span(&mut row[ia..im], &c0);
                    fill_span(&mut row[im..ib], &c1);
                }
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
    let [in_l, in_r, in_t, in_b] = quad_insets(
        [r.top_left.0, r.top_right.0, r.bottom_right.0, r.bottom_left.0],
        [w.top.0, w.right.0, w.bottom.0, w.left.0],
    );
    IRect::new(
        (o.x.0 + in_l + 1.).ceil() as i32,
        (o.y.0 + in_t + 1.).ceil() as i32,
        (o.x.0 + s.width.0 - in_r - 1.).floor() as i32,
        (o.y.0 + s.height.0 - in_b - 1.).floor() as i32,
    )
    .intersect(&rect)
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
            px(if rng.next().is_multiple_of(3) { 0. } else { rng.pick(&[1.5, 3., 4.5, 6., 9., 12., 30.]) })
        };
        let bw = |rng: &mut Rng| {
            px(if rng.next().is_multiple_of(2) { 0. } else { rng.pick(&[1., 1.5, 2., 3., 0.75]) })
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
                top_left: r(rng),
                top_right: r(rng),
                bottom_right: r(rng),
                bottom_left: r(rng),
            },
            border_widths: Edges { top: bw(rng), right: bw(rng), bottom: bw(rng), left: bw(rng) },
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

    #[test]
    fn edge_cases_large_radii_wide_borders_and_blended_src_match_shader() {
        let clip = Bounds::new(point(px(0.), px(0.)), size(px(128.), px(96.)));
        let cases = [
            Quad {
                bounds: Bounds::new(point(px(4.), px(4.)), size(px(80.), px(60.))),
                clip,
                background: hsla(0.6, 0.7, 0.5, 1.).into(),
                border_color: hsla(0.1, 0.8, 0.4, 1.),
                corner_radii: Corners::all(px(1e10)),
                border_widths: Edges::all(px(2.)),
                border_style: BorderStyle::Solid,
            },
            Quad {
                bounds: Bounds::new(point(px(4.), px(4.)), size(px(80.), px(60.))),
                clip,
                background: hsla(0.6, 0.7, 0.5, 1.).into(),
                border_color: hsla(0.1, 0.8, 0.4, 1.),
                corner_radii: Corners::all(px(1e20)),
                border_widths: Edges::all(px(2.)),
                border_style: BorderStyle::Solid,
            },
            Quad {
                bounds: Bounds::new(point(px(-12.25), px(-8.5)), size(px(90.), px(72.))),
                clip,
                background: hsla(0., 0., 0., 0.).into(),
                border_color: hsla(0.3, 0.9, 0.5, 0.8),
                corner_radii: Corners::all(px(10.)),
                border_widths: Edges::all(px(12.)),
                border_style: BorderStyle::Solid,
            },
            Quad {
                bounds: Bounds::new(point(px(6.), px(6.)), size(px(70.), px(50.))),
                clip,
                background: hsla(0.5, 0.6, 0.4, 0.7).into(),
                border_color: hsla(0., 0., 0., 0.),
                corner_radii: Corners::all(px(8.)),
                border_widths: Edges::all(px(11.)),
                border_style: BorderStyle::Solid,
            },
        ];
        for (i, q) in cases.iter().enumerate() {
            let want = render_quad(q, 0x203040, None);
            for tile in [64, 7] {
                assert_eq!(render_quad(q, 0x203040, Some(tile)), want, "edge case {i} tile {tile}");
            }
        }
        // Direct 1-ULP `bg + (blended - bg) * 1.0` parity check for `blended_src`.
        let mut sh = QuadShader::new(&cases[0]);
        sh.radii = [0.; 4];
        sh.widths = [4.; 4];
        sh.paint.solid = [1., 1., 1., 1.];
        sh.border = [0.025490195, 0., 0., 1.];
        let prep = QuadPrep::new(sh.clone(), None);
        for y in 4..64 {
            for x in 4..84 {
                assert_eq!(prep.eval_bands_px(x, y), Src::new(sh.eval(x, y)), "({x},{y})");
            }
        }
    }
}
