// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/shaders.hlsl (gradient_color,
// prepare_gradient_color, srgb_to_oklab, oklab_to_srgb, shadow_fragment, erf, gaussian)
//! Backgrounds (solid, two-stop sRGB/Oklab linear gradients, slash pattern), integer gradient spans,
//! and analytic blurred rounded-rectangle box shadows (`ShadowMask`, `ShadowShape`).

use super::{
    Target,
    blend::{ONE, Src, Tint, rgba, sat},
    items::IRect,
    quad::pick_corner_radius,
};
use crate::{Background, BackgroundTag, ColorSpace};
use std::sync::Arc;

const M_PI_F: f32 = std::f32::consts::PI;

// ── Gradients & backgrounds ─────────────────────────────────────────────────────────────────────────

// GPUI's shader names these the other way round; kept exact.
fn srgb_to_linear(c: f32) -> f32 {
    c.max(0.).powf(1.0 / 2.2)
}

fn linear_to_srgb(c: f32) -> f32 {
    c.max(0.).powf(2.2)
}

#[allow(clippy::excessive_precision)]
fn srgb_to_oklab(c: [f32; 4]) -> [f32; 4] {
    let (r, g, b) = (srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]));
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).max(0.).powf(1. / 3.);
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).max(0.).powf(1. / 3.);
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).max(0.).powf(1. / 3.);
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
        c[3],
    ]
}

#[allow(clippy::excessive_precision)]
fn oklab_to_srgb(c: [f32; 4]) -> [f32; 4] {
    let (l, m, s) = (
        c[0] + 0.3963377774 * c[1] + 0.2158037573 * c[2],
        c[0] - 0.1055613458 * c[1] - 0.0638541728 * c[2],
        c[0] - 0.0894841775 * c[1] - 1.2914855480 * c[2],
    );
    let (l, m, s) = (l * l * l, m * m * m, s * s * s);
    [
        linear_to_srgb(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
        linear_to_srgb(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
        linear_to_srgb(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s),
        c[3],
    ]
}

/// A background ready to evaluate at the pixel centres of one primitive's `bounds`.
#[derive(Clone, Debug)]
pub(crate) struct Paint {
    pub tag: BackgroundTag,
    oklab: bool,
    pub solid: [f32; 4],
    c0: [f32; 4],
    c1: [f32; 4],
    p0: f32,
    p1: f32,
    ax: f32,
    ay: f32,
    a0: f32,
    pattern_height: f32,
    origin: [f32; 2],
}

impl Paint {
    pub fn new(bg: &Background, origin: [f32; 2], size: [f32; 2]) -> Self {
        let mut p = Self {
            tag: bg.tag,
            oklab: bg.color_space == ColorSpace::Oklab,
            solid: rgba(bg.solid),
            c0: [0.; 4],
            c1: [0.; 4],
            p0: bg.colors[0].percentage,
            p1: bg.colors[1].percentage,
            ax: 0.,
            ay: 0.,
            a0: 0.,
            pattern_height: bg.gradient_angle_or_pattern_height,
            origin,
        };
        if bg.tag == BackgroundTag::LinearGradient {
            p.c0 = rgba(bg.colors[0].color);
            p.c1 = rgba(bg.colors[1].color);
            if p.oklab {
                p.c0 = srgb_to_oklab(p.c0);
                p.c1 = srgb_to_oklab(p.c1);
            }
            let radians = (bg.gradient_angle_or_pattern_height % 360.0 - 90.0) * (M_PI_F / 180.0);
            let mut dir = [radians.cos(), radians.sin()];
            if size[0] > size[1] {
                dir[1] *= size[1] / size[0];
            } else {
                dir[0] *= size[0] / size[1];
            }
            let len = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt();
            let half = [size[0] * 0.5, size[1] * 0.5];
            let center = [origin[0] + half[0], origin[1] + half[1]];
            let (h, s) = if dir[0].abs() > dir[1].abs() { (half[0], size[0]) } else { (half[1], size[1]) };
            p.ax = dir[0] / len / s;
            p.ay = dir[1] / len / s;
            p.a0 = (-(center[0] * dir[0] + center[1] * dir[1]) / len + h) / s;
        }
        p
    }

    #[inline]
    pub fn t_at(&self, x: f32, y: f32) -> f32 {
        sat((self.ax * x + self.ay * y + self.a0 - self.p0) / (self.p1 - self.p0))
    }

    pub fn gradient(&self, t: f32) -> [f32; 4] {
        let c = std::array::from_fn(|i| self.c0[i] + (self.c1[i] - self.c0[i]) * t);
        if self.oklab { oklab_to_srgb(c) } else { c }
    }

    pub fn color_at(&self, x: f32, y: f32) -> [f32; 4] {
        match self.tag {
            BackgroundTag::Solid => self.solid,
            BackgroundTag::LinearGradient => self.gradient(self.t_at(x, y)),
            BackgroundTag::PatternSlash => {
                let h = self.pattern_height;
                let width = (h / 65535.0) / 255.0;
                let height = width + (h % 65535.0) / 255.0;
                let (s, c) = (M_PI_F / 4.0).sin_cos();
                let period = height * s;
                let pattern = ((x - self.origin[0]) * c + (y - self.origin[1]) * s) % period;
                let distance = pattern.min(period - pattern) - period * (width / height) / 2.0;
                let mut color = self.solid;
                color[3] *= sat(0.5 - distance);
                color
            }
        }
    }

    pub fn is_solid(&self) -> bool {
        self.tag == BackgroundTag::Solid
    }

    pub fn is_gradient(&self) -> bool {
        self.tag == BackgroundTag::LinearGradient
    }
}

pub(crate) const LUT_STEPS: usize = 1024;
const FRAC: i64 = 1 << 16;

/// Integer affine gradient table for tile-invariant span fills.
pub(crate) struct GradientSpan {
    lut: Arc<[Src]>,
    kx: i64,
    ky: i64,
    k0: i64,
}

impl GradientSpan {
    pub fn table(p: &Paint) -> Vec<Src> {
        (0..=LUT_STEPS).map(|i| Src::new(p.gradient(i as f32 / LUT_STEPS as f32))).collect()
    }

    pub fn new(p: &Paint, lut: Arc<[Src]>) -> Self {
        debug_assert_eq!(lut.len(), LUT_STEPS + 1);
        let scale = LUT_STEPS as f64 * FRAC as f64 / (p.p1 - p.p0) as f64;
        let finite = |v: f64| if v.is_finite() { v.round() as i64 } else { 0 };
        Self {
            lut,
            kx: finite(p.ax as f64 * scale),
            ky: finite(p.ay as f64 * scale),
            k0: finite(((p.ax + p.ay) as f64 * 0.5 + p.a0 as f64 - p.p0 as f64) * scale),
        }
    }

    #[inline]
    fn index(u: i64) -> usize {
        ((u.clamp(0, LUT_STEPS as i64 * FRAC) + FRAC / 2) >> 16) as usize
    }

    #[inline]
    pub fn at(&self, x: i32, y: i32) -> &Src {
        &self.lut[Self::index(self.k0 + self.kx * x as i64 + self.ky * y as i64)]
    }

    pub fn draw(&self, span: &mut [u32], x0: i32, y: i32) {
        let mut u = self.k0 + self.kx * x0 as i64 + self.ky * y as i64;
        for p in span {
            *p = self.lut[Self::index(u)].over(*p);
            u += self.kx;
        }
    }
}

// ── Analytic box shadows ────────────────────────────────────────────────────────────────────────────

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ShadowKey {
    pub bits: [u32; 9],
    pub w: i32,
    pub h: i32,
}

/// Shadow alpha (`0..=65535`) with identical interior rows deduplicated.
pub(crate) struct ShadowMask {
    w: usize,
    rows: Vec<u16>,
    row_of: Vec<u32>,
}

impl ShadowMask {
    pub fn bytes(&self) -> usize {
        self.rows.len() * 2 + self.row_of.len() * 4 + 64
    }

    fn row(&self, j: usize) -> &[u16] {
        let r = self.row_of[j] as usize;
        &self.rows[r * self.w..(r + 1) * self.w]
    }
}

#[inline(always)]
fn erf(v: f32) -> f32 {
    let s = if v > 0. {
        1.
    } else if v < 0. {
        -1.
    } else {
        0.
    };
    let a = v.abs();
    let mut x = 1. + (0.278393 + (0.230389 + 0.078108 * (a * a)) * a) * a;
    x *= x;
    s - s / (x * x)
}

fn gaussian(x: f32, sigma: f32) -> f32 {
    (-(x * x) / (2. * sigma * sigma)).exp() / ((2. * M_PI_F).sqrt() * sigma)
}

pub(crate) struct ShadowShape {
    pub half: [f32; 2],
    pub radii: [f32; 4],
    pub blur: f32,
    pub offset: [f32; 2],
    pub w: i32,
    pub h: i32,
}

impl ShadowShape {
    pub fn key(&self) -> ShadowKey {
        let bits = [
            self.half[0],
            self.half[1],
            self.radii[0],
            self.radii[1],
            self.radii[2],
            self.radii[3],
            self.blur,
            self.offset[0],
            self.offset[1],
        ]
        .map(f32::to_bits);
        ShadowKey { bits, w: self.w, h: self.h }
    }

    pub fn render(&self) -> ShadowMask {
        let (w, h) = (self.w.max(0) as usize, self.h.max(0) as usize);
        let sigma = self.blur;
        let k = 0.5f32.sqrt() / sigma;
        let hs = self.half;
        let xs: Vec<f32> = (0..w).map(|i| i as f32 + 0.5 + self.offset[0]).collect();
        let (mut rows, mut row_of) = (Vec::new(), Vec::with_capacity(h));
        let mut interior_row: Option<u32> = None;
        let mut alpha = vec![0f32; w];
        let max_r = self.radii.iter().fold(0f32, |m, &r| m.max(r));
        for j in 0..h {
            let py = j as f32 + 0.5 + self.offset[1];
            let (low, high) = (py - hs[1], py + hs[1]);
            let start = (-3. * sigma).max(low).min(high);
            let end = (3. * sigma).max(low).min(high);
            let step = (end - start) / 4.;
            let interior = low <= -3. * sigma && high >= 3. * sigma && py.abs() + 3. * sigma <= hs[1] - max_r;
            if interior && let Some(r) = interior_row {
                row_of.push(r);
                continue;
            }
            let mut ys = [0f32; 4];
            let mut wt = [0f32; 4];
            let mut y = start + step * 0.5;
            for i in 0..4 {
                ys[i] = y;
                wt[i] = gaussian(y, sigma) * step;
                y += step;
            }
            let curved = |corner: f32| -> [f32; 4] {
                std::array::from_fn(|i| {
                    let delta = (hs[1] - corner - (py - ys[i]).abs()).min(0.);
                    hs[0] - corner + (corner * corner - delta * delta).max(0.).sqrt()
                })
            };
            let cl = curved(pick_corner_radius([-1., py], &self.radii));
            let cr = curved(pick_corner_radius([1., py], &self.radii));
            for (a, &x) in alpha.iter_mut().zip(&xs) {
                let c = if x < 0. { &cl } else { &cr };
                let mut sum = 0.;
                for i in 0..4 {
                    let lo = 0.5 + 0.5 * erf((x - c[i]) * k);
                    let hi = 0.5 + 0.5 * erf((x + c[i]) * k);
                    sum += (hi - lo) * wt[i];
                }
                *a = sum;
            }
            let idx = (rows.len() / w.max(1)) as u32;
            rows.extend(alpha.iter().map(|&a| (a.clamp(0., 1.) * 65535. + 0.5) as u16));
            if interior {
                interior_row = Some(idx);
            }
            row_of.push(idx);
        }
        ShadowMask { w, rows, row_of }
    }
}

/// Draws `mask` (placed at `origin`) inside `r` in `tint` at `alpha`.
pub(crate) fn draw_shadow(
    t: &mut Target,
    mask: &ShadowMask,
    origin: (i32, i32),
    tint: &Tint,
    alpha: u32,
    r: IRect,
) {
    let (x0, n) = ((r.x0 - origin.0) as usize, (r.x1 - r.x0) as usize);
    for y in r.y0..r.y1 {
        let src = &mask.row((y - origin.1) as usize)[x0..x0 + n];
        for (p, &m) in t.row(y, r.x0, r.x1).iter_mut().zip(src) {
            if m != 0 {
                let a = (m as u32 * alpha + 32767) / 65535;
                if a != 0 {
                    *p = tint.over(*p, a.min(ONE));
                }
            }
        }
    }
}
