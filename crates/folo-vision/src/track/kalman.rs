//! Constant-velocity Kalman box filters: ByteTrack's `[cx, cy, a, h]`, BoT-SORT's `[cx, cy, w, h]` and
//! OC-SORT's `[cx, cy, s, r]`.
//!
//! The noise of each filter is diagonal, so its axes stay independent and every step has a closed form. Only a
//! camera warp couples `cx` with `cy`; the two filters that take one keep that pair as a 2x2 block ([`Kalman2D`]).

use crate::boxes::Xyxy;

use super::gmc::AffineWarp;
use super::shape::Shape;

pub(super) const STD_WEIGHT_POS: f64 = 1.0 / 20.0;
pub(super) const STD_WEIGHT_VEL: f64 = 1.0 / 160.0;

/// A box filter that a [`super::store::Track`] can carry.
pub(crate) trait BoxFilter: Clone {
    type Shape: Shape;

    fn from_bbox(b: Self::Shape) -> Self;

    /// One frame ahead. A `coasting` track missed its last detection.
    fn predict(&mut self, coasting: bool);

    fn update(&mut self, b: Self::Shape);

    fn bbox(&self) -> Self::Shape;

    /// Current linear center velocity `(vx, vy)` in pixels per frame.
    fn velocity(&self) -> (f32, f32);

    /// Non-mutating `steps`-ahead constant-velocity forecast box.
    fn forecast_bbox(&self, steps: u32, coasting: bool) -> Self::Shape {
        let mut copy = self.clone();
        for _ in 0..steps {
            copy.predict(coasting);
        }
        copy.bbox()
    }
}

/// A filter for the center and the sides of a box, `[cx, cy, w, h]`. It is the [`BoxFilter`] of upright boxes, and
/// [`super::turned::Turning`] adds an angle to it. Nothing here goes through `f32`, so a box that stays the same keeps
/// its exact size.
pub(crate) trait SidesFilter: Clone {
    fn start(b: [f64; 4]) -> Self;

    /// [`BoxFilter::predict`].
    fn step(&mut self, coasting: bool);

    /// [`BoxFilter::update`].
    fn correct(&mut self, b: [f64; 4]);

    fn sides(&self) -> [f64; 4];

    /// [`BoxFilter::velocity`].
    fn drift(&self) -> (f32, f32);
}

impl<F: SidesFilter> BoxFilter for F {
    type Shape = Xyxy;

    #[inline]
    fn from_bbox(b: Xyxy) -> Self {
        F::start(center_size(b))
    }

    #[inline]
    fn predict(&mut self, coasting: bool) {
        self.step(coasting);
    }

    #[inline]
    fn update(&mut self, b: Xyxy) {
        self.correct(center_size(b));
    }

    #[inline]
    fn bbox(&self) -> Xyxy {
        let [cx, cy, w, h] = self.sides();
        Xyxy::new((cx - 0.5 * w) as f32, (cy - 0.5 * h) as f32, (cx + 0.5 * w) as f32, (cy + 0.5 * h) as f32)
    }

    #[inline]
    fn velocity(&self) -> (f32, f32) {
        self.drift()
    }
}

/// A filter whose state moves with the camera.
pub(crate) trait Warp {
    /// `along` is the direction of the box's sides, 0 for an upright box.
    fn warp(&mut self, warp: &AffineWarp, along: f64);
}

/// `[cx, cy, w, h]` of an upright box.
#[inline]
pub(super) fn center_size(b: Xyxy) -> [f64; 4] {
    let w = (b.x2 as f64 - b.x1 as f64).max(1e-3);
    let h = (b.y2 as f64 - b.y1 as f64).max(1e-3);
    [b.x1 as f64 + 0.5 * w, b.y1 as f64 + 0.5 * h, w, h]
}

/// `[cx, cy, w / h, h]`, as ByteTrack's filter sees a box.
#[inline]
fn xyah([cx, cy, w, h]: [f64; 4]) -> [f64; 4] {
    [cx, cy, w / h, h]
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Kalman1D {
    pub(super) pos: f64,
    pub(super) vel: f64,
    p00: f64,
    p01: f64,
    p11: f64,
}

impl Kalman1D {
    #[inline]
    pub(super) fn new(pos: f64, std_pos: f64, std_vel: f64) -> Self {
        Kalman1D { pos, vel: 0.0, p00: std_pos * std_pos, p01: 0.0, p11: std_vel * std_vel }
    }

    #[inline]
    pub(super) fn predict(&mut self, q_std_pos: f64, q_std_vel: f64) {
        self.pos += self.vel;
        self.p00 = self.p00 + 2.0 * self.p01 + self.p11 + q_std_pos * q_std_pos;
        self.p01 += self.p11;
        self.p11 += q_std_vel * q_std_vel;
    }

    #[inline]
    pub(super) fn update(&mut self, z: f64, r_std: f64) {
        let s = self.p00 + r_std * r_std;
        if s <= 0.0 || !s.is_finite() {
            return;
        }
        let (y, k0, k1, p01_prior) = (z - self.pos, self.p00 / s, self.p01 / s, self.p01);
        self.pos += k0 * y;
        self.vel += k1 * y;
        let omk0 = (1.0 - k0).max(0.0);
        self.p00 = (omk0 * self.p00).max(1e-12);
        self.p01 = omk0 * p01_prior;
        self.p11 = (self.p11 - k1 * p01_prior).max(1e-12);
    }

    /// Changes the unit of the axis.
    fn scale(&mut self, k: f64) {
        (self.pos, self.vel) = (self.pos * k, self.vel * k);
        (self.p00, self.p01, self.p11) = (self.p00 * k * k, self.p01 * k * k, self.p11 * k * k);
    }
}

/// ByteTrack's filter for upright boxes.
pub(crate) type KalmanBox = KalmanXyah<1000>;

/// ByteTrack's filter for rotated boxes, which can be long and thin.
pub(crate) type KalmanLongBox = KalmanXyah<1_000_000_000_000>;

/// Decoupled 8-state constant-velocity Kalman box tracker over `(cx, cy, aspect_ratio, height)`. A box that is over
/// `LONGEST` times as high as it is wide gets wider.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KalmanXyah<const LONGEST: u64> {
    /// `[cx, cy, a, h]` 1-D constant-velocity filters.
    dims: [Kalman1D; 4],
}

impl<const LONGEST: u64> SidesFilter for KalmanXyah<LONGEST> {
    fn start(b: [f64; 4]) -> Self {
        let xyah = xyah(b);
        let (sp, sv) = (2.0 * STD_WEIGHT_POS * xyah[3], 10.0 * STD_WEIGHT_VEL * xyah[3]);
        let stds = [(sp, sv), (sp, sv), (1e-2, 1e-5), (sp, sv)];
        Self { dims: std::array::from_fn(|i| Kalman1D::new(xyah[i], stds[i].0, stds[i].1)) }
    }

    fn step(&mut self, coasting: bool) {
        if coasting || self.dims[3].pos + self.dims[3].vel <= 1e-3 {
            self.dims[3].vel = 0.0;
        }
        let h_ref = self.dims[3].pos.max(1.0);
        let (qp, qv) = (STD_WEIGHT_POS * h_ref, STD_WEIGHT_VEL * h_ref);
        for (d, (p, v)) in self.dims.iter_mut().zip([(qp, qv), (qp, qv), (1e-2, 1e-5), (qp, qv)]) {
            d.predict(p, v);
        }
        self.dims[3].pos = self.dims[3].pos.max(1e-3);
        self.dims[2].pos = self.dims[2].pos.max(Self::LEAST_RATIO);
    }

    fn correct(&mut self, b: [f64; 4]) {
        let xyah = xyah(b);
        let r = STD_WEIGHT_POS * self.dims[3].pos.max(1.0);
        for ((d, z), std) in self.dims.iter_mut().zip(xyah).zip([r, r, 1e-1, r]) {
            d.update(z, std);
        }
        self.dims[3].pos = self.dims[3].pos.max(1e-3);
        self.dims[2].pos = self.dims[2].pos.max(Self::LEAST_RATIO);
    }

    #[inline]
    fn sides(&self) -> [f64; 4] {
        let h = self.dims[3].pos.max(1e-3);
        let w = (self.dims[2].pos.max(Self::LEAST_RATIO) * h).max(1e-3);
        [self.dims[0].pos, self.dims[1].pos, w, h]
    }

    #[inline]
    fn drift(&self) -> (f32, f32) {
        (self.dims[0].vel as f32, self.dims[1].vel as f32)
    }
}

impl<const LONGEST: u64> KalmanXyah<LONGEST> {
    const LEAST_RATIO: f64 = 1.0 / LONGEST as f64;
}

impl KalmanBox {
    #[inline]
    pub(crate) fn center(&self) -> (f64, f64) {
        (self.dims[0].pos, self.dims[1].pos)
    }

    /// Replaces the velocity of the center, in pixels per camera frame.
    pub(super) fn set_velocity(&mut self, [vx, vy]: [f64; 2]) {
        (self.dims[0].vel, self.dims[1].vel) = (vx, vy);
    }

    /// Smoothly blend the post-predict state toward an external prior box by `trust` in `(0, 1]`.
    ///
    /// Blends `(cx, cy, a, h)` toward `prior` and shifts `(vx, vy)` toward the implied step
    /// displacement `prior_center - prev_center` so nonlinear turns/bounces steer both association
    /// and subsequent coasting frames.
    /// `prev_center` is the center `frames` camera frames ago.
    pub(crate) fn blend_with_prior(&mut self, prior: Xyxy, prev_center: (f64, f64), frames: u64, trust: f32) {
        let valid = trust.is_finite()
            && trust > 0.0
            && prior.is_finite()
            && prior.x2 > prior.x1
            && prior.y2 > prior.y1
            && prev_center.0.is_finite()
            && prev_center.1.is_finite();
        if !valid {
            return;
        }
        let alpha = trust.clamp(0.0, 1.0) as f64;
        let inv = 1.0 - alpha;
        let p = xyah(center_size(prior));
        for i in 0..4 {
            let v = inv * self.dims[i].pos + alpha * p[i];
            self.dims[i].pos = if i >= 2 { v.max(1e-3) } else { v };
        }
        let frames = frames.max(1) as f64;
        let (ivx, ivy) = ((p[0] - prev_center.0) / frames, (p[1] - prev_center.1) / frames);
        if ivx.is_finite() && ivy.is_finite() {
            self.dims[0].vel = inv * self.dims[0].vel + alpha * ivx;
            self.dims[1].vel = inv * self.dims[1].vel + alpha * ivy;
        }
    }
}

type M2 = [[f64; 2]; 2];

fn mul(a: &M2, b: &M2) -> M2 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j]))
}

fn transpose(a: &M2) -> M2 {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}

fn sub(a: &M2, b: &M2) -> M2 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] - b[i][j]))
}

fn apply(a: &M2, v: [f64; 2]) -> [f64; 2] {
    [a[0][0] * v[0] + a[0][1] * v[1], a[1][0] * v[0] + a[1][1] * v[1]]
}

/// Averages the off-diagonal pair, which rounding pulls apart.
fn symmetric(mut a: M2) -> M2 {
    let m = 0.5 * (a[0][1] + a[1][0]);
    (a[0][1], a[1][0]) = (m, m);
    a
}

/// A constant-velocity filter over the box center, with the full covariance of `(x, y, vx, vy)` in 2x2 blocks.
#[derive(Clone, Copy, Debug)]
struct Kalman2D {
    pos: [f64; 2],
    vel: [f64; 2],
    /// Covariance of position with position, position with velocity, and velocity with velocity.
    pp: M2,
    pv: M2,
    vv: M2,
}

impl Kalman2D {
    fn new(pos: [f64; 2], std_pos: [f64; 2], std_vel: [f64; 2]) -> Self {
        let diag = |s: [f64; 2]| [[s[0] * s[0], 0.0], [0.0, s[1] * s[1]]];
        Kalman2D { pos, vel: [0.0; 2], pp: diag(std_pos), pv: [[0.0; 2]; 2], vv: diag(std_vel) }
    }

    fn predict(&mut self, q_std_pos: [f64; 2], q_std_vel: [f64; 2]) {
        for i in 0..2 {
            self.pos[i] += self.vel[i];
            for j in 0..2 {
                self.pp[i][j] += self.pv[i][j] + self.pv[j][i] + self.vv[i][j];
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                self.pv[i][j] += self.vv[i][j];
            }
            self.pp[i][i] += q_std_pos[i] * q_std_pos[i];
            self.vv[i][i] += q_std_vel[i] * q_std_vel[i];
        }
    }

    fn update(&mut self, z: [f64; 2], r_std: [f64; 2]) {
        let mut s = self.pp;
        for i in 0..2 {
            s[i][i] += r_std[i] * r_std[i];
        }
        let det = s[0][0] * s[1][1] - s[0][1] * s[1][0];
        if det <= 0.0 || !det.is_finite() {
            return;
        }
        let inv = [[s[1][1] / det, -s[0][1] / det], [-s[1][0] / det, s[0][0] / det]];
        let (gain_pos, gain_vel) = (mul(&self.pp, &inv), mul(&transpose(&self.pv), &inv));
        let innovation = [z[0] - self.pos[0], z[1] - self.pos[1]];
        let (dp, dv) = (apply(&gain_pos, innovation), apply(&gain_vel, innovation));
        for i in 0..2 {
            self.pos[i] += dp[i];
            self.vel[i] += dv[i];
        }
        self.vv = symmetric(sub(&self.vv, &mul(&gain_vel, &self.pv)));
        self.pv = sub(&self.pv, &mul(&gain_pos, &self.pv));
        self.pp = symmetric(sub(&self.pp, &mul(&gain_pos, &self.pp)));
        for i in 0..2 {
            self.pp[i][i] = self.pp[i][i].max(1e-12);
            self.vv[i][i] = self.vv[i][i].max(1e-12);
        }
    }

    fn warp(&mut self, w: &AffineWarp) {
        let m = [[w.a, w.b], [w.c, w.d]];
        let mt = transpose(&m);
        let (x, y) = w.apply(self.pos[0], self.pos[1]);
        self.pos = [x, y];
        self.vel = apply(&m, self.vel);
        for block in [&mut self.pp, &mut self.pv, &mut self.vv] {
            *block = mul(&mul(&m, block), &mt);
        }
    }
}

/// BoT-SORT's filter for upright boxes, where the center is less certain along the longer side.
pub(crate) type KalmanXywh = KalmanSides<false>;

/// BoT-SORT's filter for rotated boxes. Its sides do not lie along x and y, so the center is as certain in every
/// direction, and tracks do not depend on where a scene points.
pub(crate) type KalmanTurnedXywh = KalmanSides<true>;

/// A filter over `(cx, cy, w, h)`, with noise in proportion to the width and the height, or for the center to their mean
/// if the box is `TURNED`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KalmanSides<const TURNED: bool> {
    center: Kalman2D,
    size: [Kalman1D; 2],
}

impl<const TURNED: bool> KalmanSides<TURNED> {
    /// What the noise of the center along x and y is in proportion to.
    fn around([w, h]: [f64; 2]) -> [f64; 2] {
        if TURNED { [0.5 * (w + h); 2] } else { [w, h] }
    }

    fn extent(&self) -> [f64; 2] {
        [self.size[0].pos.max(1.0), self.size[1].pos.max(1.0)]
    }

    fn keep_positive(&mut self) {
        for d in &mut self.size {
            d.pos = d.pos.max(1e-3);
        }
    }
}

impl<const TURNED: bool> SidesFilter for KalmanSides<TURNED> {
    fn start([cx, cy, w, h]: [f64; 4]) -> Self {
        let wh = [w, h];
        let stds = |v: [f64; 2]| (v.map(|s| 2.0 * STD_WEIGHT_POS * s), v.map(|s| 10.0 * STD_WEIGHT_VEL * s));
        let ((cp, cv), (sp, sv)) = (stds(Self::around(wh)), stds(wh));
        KalmanSides {
            center: Kalman2D::new([cx, cy], cp, cv),
            size: std::array::from_fn(|i| Kalman1D::new(wh[i], sp[i], sv[i])),
        }
    }

    fn step(&mut self, coasting: bool) {
        for d in &mut self.size {
            if coasting || d.pos + d.vel <= 1e-3 {
                d.vel = 0.0;
            }
        }
        let wh = self.extent();
        let stds = |v: [f64; 2]| (v.map(|s| STD_WEIGHT_POS * s), v.map(|s| STD_WEIGHT_VEL * s));
        let ((cp, cv), (qp, qv)) = (stds(Self::around(wh)), stds(wh));
        self.center.predict(cp, cv);
        for (i, d) in self.size.iter_mut().enumerate() {
            d.predict(qp[i], qv[i]);
        }
        self.keep_positive();
    }

    fn correct(&mut self, [cx, cy, w, h]: [f64; 4]) {
        let (wh, extent) = ([w, h], self.extent());
        let r = extent.map(|s| STD_WEIGHT_POS * s);
        self.center.update([cx, cy], Self::around(extent).map(|s| STD_WEIGHT_POS * s));
        for (i, d) in self.size.iter_mut().enumerate() {
            d.update(wh[i], r[i]);
        }
        self.keep_positive();
    }

    fn sides(&self) -> [f64; 4] {
        let [cx, cy] = self.center.pos;
        [cx, cy, self.size[0].pos.max(1e-3), self.size[1].pos.max(1e-3)]
    }

    fn drift(&self) -> (f32, f32) {
        (self.center.vel[0] as f32, self.center.vel[1] as f32)
    }
}

impl<const TURNED: bool> Warp for KalmanSides<TURNED> {
    fn warp(&mut self, warp: &AffineWarp, along: f64) {
        self.center.warp(warp);
        let (sx, sy) = warp.scale_along(along);
        self.size[0].scale(sx);
        self.size[1].scale(sy);
    }
}

/// OC-SORT's filter for upright boxes.
pub(crate) type KalmanSort = KalmanArea<1_000_000>;

/// OC-SORT's filter for rotated boxes, which can be long and thin.
pub(crate) type KalmanLongSort = KalmanArea<1_000_000_000_000>;

/// SORT's filter over `(cx, cy, s, r)`, area and aspect ratio, with fixed noise in pixels. The ratio has no velocity. A
/// box that is over `LONGEST` times as high as it is wide gets wider.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KalmanArea<const LONGEST: u64> {
    center: Kalman2D,
    area: Kalman1D,
    ratio: Kalman1D,
}

impl<const LONGEST: u64> KalmanArea<LONGEST> {
    const LEAST_RATIO: f64 = 1.0 / LONGEST as f64;
}

impl<const LONGEST: u64> SidesFilter for KalmanArea<LONGEST> {
    fn start([cx, cy, w, h]: [f64; 4]) -> Self {
        let (p, v) = (10f64.sqrt(), 1e2);
        KalmanArea {
            center: Kalman2D::new([cx, cy], [p; 2], [v; 2]),
            area: Kalman1D::new(w * h, p, v),
            ratio: Kalman1D::new(w / h, p, 0.0),
        }
    }

    fn step(&mut self, _coasting: bool) {
        if self.area.pos + self.area.vel <= 0.0 {
            self.area.vel = 0.0;
        }
        self.center.predict([1.0; 2], [0.1; 2]);
        self.area.predict(1.0, 1e-2);
        self.ratio.predict(1.0, 0.0);
    }

    fn correct(&mut self, [cx, cy, w, h]: [f64; 4]) {
        let r = 10f64.sqrt();
        self.center.update([cx, cy], [1.0; 2]);
        self.area.update(w * h, r);
        self.ratio.update(w / h, r);
        // The update keeps variances above zero. This one is zero.
        self.ratio.p11 = 0.0;
        self.area.pos = self.area.pos.max(1e-6);
        self.ratio.pos = self.ratio.pos.max(Self::LEAST_RATIO);
    }

    fn sides(&self) -> [f64; 4] {
        let ([cx, cy], area) = (self.center.pos, self.area.pos.max(1e-6));
        let w = (area * self.ratio.pos.max(Self::LEAST_RATIO)).sqrt();
        [cx, cy, w, area / w]
    }

    fn drift(&self) -> (f32, f32) {
        (self.center.vel[0] as f32, self.center.vel[1] as f32)
    }
}

impl<const LONGEST: u64> Warp for KalmanArea<LONGEST> {
    fn warp(&mut self, warp: &AffineWarp, along: f64) {
        self.center.warp(warp);
        let (sx, sy) = warp.scale_along(along);
        self.area.scale(sx * sy);
        self.ratio.scale(sx / sy);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct RefKalman8 {
        x: [f64; 8],
        p: [[f64; 8]; 8],
    }

    impl RefKalman8 {
        fn from_bbox(b: Xyxy) -> Self {
            let [cx, cy, a, h] = xyah(center_size(b));
            let (sp, sv) = (2.0 * STD_WEIGHT_POS * h, 10.0 * STD_WEIGHT_VEL * h);
            let stds = [sp, sp, 1e-2, sp, sv, sv, 1e-5, sv];
            let mut p = [[0.0; 8]; 8];
            for i in 0..8 {
                p[i][i] = stds[i] * stds[i];
            }
            RefKalman8 { x: [cx, cy, a, h, 0.0, 0.0, 0.0, 0.0], p }
        }

        fn predict(&mut self, coasting: bool) {
            if coasting || self.x[3] + self.x[7] <= 1e-3 {
                self.x[7] = 0.0;
            }
            let h_ref = self.x[3].max(1.0);
            let (qp, qv) = (STD_WEIGHT_POS * h_ref, STD_WEIGHT_VEL * h_ref);
            let q_stds = [qp, qp, 1e-2, qp, qv, qv, 1e-5, qv];
            let mut f = [[0.0; 8]; 8];
            for (i, row) in f.iter_mut().enumerate() {
                row[i] = 1.0;
                if i < 4 {
                    row[i + 4] = 1.0;
                }
            }
            let (mut nx, mut fp, mut np) = ([0.0; 8], [[0.0; 8]; 8], [[0.0; 8]; 8]);
            for i in 0..8 {
                for j in 0..8 {
                    nx[i] += f[i][j] * self.x[j];
                    fp[i][j] = (0..8).map(|k| f[i][k] * self.p[k][j]).sum();
                }
            }
            for i in 0..8 {
                for j in 0..8 {
                    np[i][j] = (0..8).map(|k| fp[i][k] * f[j][k]).sum();
                }
                np[i][i] += q_stds[i] * q_stds[i];
            }
            (self.x, self.p) = (nx, np);
        }

        fn update(&mut self, b: Xyxy) {
            let (z, r) = (xyah(center_size(b)), STD_WEIGHT_POS * self.x[3].max(1.0));
            let r_stds = [r, r, 1e-1, r];
            let mut k = [[0.0; 4]; 8];
            for j in 0..4 {
                let s_jj = self.p[j][j] + r_stds[j] * r_stds[j];
                for i in 0..8 {
                    k[i][j] = self.p[i][j] / s_jj;
                }
            }
            let innov: [f64; 4] = std::array::from_fn(|j| z[j] - self.x[j]);
            let mut np = self.p;
            for i in 0..8 {
                self.x[i] += (0..4).map(|j| k[i][j] * innov[j]).sum::<f64>();
                for j in 0..8 {
                    np[i][j] -= (0..4).map(|m| k[i][m] * self.p[m][j]).sum::<f64>();
                }
            }
            self.p = np;
        }
    }

    #[test]
    fn decoupled_kalman_matches_full_8x8_matrix_reference_across_steps() {
        let obs: Vec<Xyxy> = (0..7)
            .map(|i| {
                let (dx, dy) = (i as f32 * 10.0, i as f32);
                Xyxy::new(70.0 + dx, 60.0 + dy, 130.0 + dx, 140.0 + dy)
            })
            .collect();
        let (mut fast, mut ref8) = (KalmanBox::from_bbox(obs[0]), RefKalman8::from_bbox(obs[0]));
        for &z in &obs[1..] {
            fast.predict(false);
            ref8.predict(false);
            fast.update(z);
            ref8.update(z);
            for (idx, k1d) in fast.dims.iter().enumerate() {
                assert!((k1d.pos - ref8.x[idx]).abs() < 1e-10 && (k1d.vel - ref8.x[idx + 4]).abs() < 1e-10);
                assert!(
                    (k1d.p00 - ref8.p[idx][idx]).abs() < 1e-10
                        && (k1d.p01 - ref8.p[idx][idx + 4]).abs() < 1e-10
                        && (k1d.p11 - ref8.p[idx + 4][idx + 4]).abs() < 1e-10
                );
            }
        }
        fast.predict(false);
        ref8.predict(false);
        assert!((fast.dims[0].pos - ref8.x[0]).abs() < 1e-10 && (fast.dims[0].pos - 168.02).abs() < 0.05);
        fast.predict(true);
        ref8.predict(true);
        let z2 = Xyxy::new(145.0, 68.0, 205.0, 148.0);
        fast.update(z2);
        ref8.update(z2);
        let cx = fast.dims[0];
        assert!(
            (cx.pos - ref8.x[0]).abs() < 1e-10
                && (cx.vel - ref8.x[4]).abs() < 1e-10
                && (cx.p11 - ref8.p[4][4]).abs() < 1e-10
        );
    }

    /// A textbook filter whose first `Z` states are measured. The next ones are the velocities of the first.
    struct Dense<const N: usize, const Z: usize> {
        x: [f64; N],
        p: [[f64; N]; N],
    }

    impl<const N: usize, const Z: usize> Dense<N, Z> {
        fn new(z: [f64; Z], std: [f64; N]) -> Self {
            Dense {
                x: std::array::from_fn(|i| if i < Z { z[i] } else { 0.0 }),
                p: std::array::from_fn(|i| {
                    std::array::from_fn(|j| if i == j { std[i] * std[i] } else { 0.0 })
                }),
            }
        }

        /// `x = M x`, `P = M P Mt`.
        fn transform(&mut self, m: [[f64; N]; N]) {
            let p = self.p;
            self.x = m.map(|row| (0..N).map(|j| row[j] * self.x[j]).sum());
            let mp: [[f64; N]; N] =
                m.map(|row| std::array::from_fn(|j| (0..N).map(|k| row[k] * p[k][j]).sum()));
            self.p = mp.map(|row| std::array::from_fn(|j| (0..N).map(|k| row[k] * m[j][k]).sum()));
        }

        fn predict(&mut self, std: [f64; N]) {
            self.transform(std::array::from_fn(|i| {
                std::array::from_fn(|j| if i == j || (i < Z && j == i + Z) { 1.0 } else { 0.0 })
            }));
            for i in 0..N {
                self.p[i][i] += std[i] * std[i];
            }
        }

        /// One measured state at a time, which equals the joint update when their noise is independent.
        fn update(&mut self, z: [f64; Z], std: [f64; Z]) {
            for m in 0..Z {
                let s = self.p[m][m] + std[m] * std[m];
                let gain: [f64; N] = std::array::from_fn(|i| self.p[i][m] / s);
                let (innovation, row) = (z[m] - self.x[m], self.p[m]);
                for i in 0..N {
                    self.x[i] += gain[i] * innovation;
                    for j in 0..N {
                        self.p[i][j] -= gain[i] * row[j];
                    }
                }
            }
        }
    }

    #[test]
    fn warped_filters_match_dense_references() {
        let turn = AffineWarp { a: 1.03, b: -0.12, tx: -31.0, c: 0.1, d: 0.98, ty: 12.0 };
        let (sx, sy) = turn.scale();
        let boxes: Vec<Xyxy> = (0..12)
            .map(|i| {
                let (x, y) = (90.0 + 7.0 * i as f32, 60.0 + (i * i) as f32);
                Xyxy::new(x, y, x + 40.0 + i as f32, y + 90.0 - i as f32)
            })
            .collect();
        let [cx, cy, w, h] = center_size(boxes[0]);
        let mut bot = KalmanXywh::from_bbox(boxes[0]);
        let mut sort = KalmanSort::from_bbox(boxes[0]);
        let first = [w, h, w, h].map(|s| 0.1 * s);
        let std: [f64; 8] = std::array::from_fn(|i| if i < 4 { first[i] } else { 0.625 * first[i - 4] });
        let mut bot_ref = Dense::<8, 4>::new([cx, cy, w, h], std);
        let ten = 10f64.sqrt();
        let mut sort_ref = Dense::<7, 4>::new([cx, cy, w * h, w / h], [ten, ten, ten, ten, 1e2, 1e2, 1e2]);
        for (i, &b) in boxes.iter().enumerate().skip(1) {
            let e = [bot_ref.x[2], bot_ref.x[3], bot_ref.x[2], bot_ref.x[3]];
            bot_ref.predict(std::array::from_fn(|k| if k < 4 { e[k] / 20.0 } else { e[k - 4] / 160.0 }));
            sort_ref.predict([1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 1e-2]);
            bot.predict(false);
            sort.predict(false);
            if i % 3 == 1 {
                // The center block turns. Sizes and their velocities only stretch.
                let turned = |k: usize, j: usize, stretch: &[f64]| match (k, j) {
                    (0, 0) => turn.a,
                    (0, 1) => turn.b,
                    (1, 0) => turn.c,
                    (1, 1) => turn.d,
                    _ if k == j => stretch[k],
                    _ => 0.0,
                };
                let matrix = |n: usize, k: usize, j: usize, stretch: &[f64]| {
                    if k / n == j / n { turned(k % n, j % n, stretch) } else { 0.0 }
                };
                let (wide, area) = ([0.0, 0.0, sx, sy], [0.0, 0.0, sx * sy, sx / sy]);
                bot_ref.transform(std::array::from_fn(|k| std::array::from_fn(|j| matrix(4, k, j, &wide))));
                sort_ref.transform(std::array::from_fn(|k| std::array::from_fn(|j| matrix(4, k, j, &area))));
                for x in [&mut bot_ref.x[..2], &mut sort_ref.x[..2]] {
                    (x[0], x[1]) = (x[0] + turn.tx, x[1] + turn.ty);
                }
                bot.warp(&turn, 0.0);
                sort.warp(&turn, 0.0);
            }
            if i % 4 != 2 {
                let [cx, cy, w, h] = center_size(b);
                let noise = [bot_ref.x[2], bot_ref.x[3]].map(|s| s / 20.0);
                bot_ref.update([cx, cy, w, h], [noise[0], noise[1], noise[0], noise[1]]);
                sort_ref.update([cx, cy, w * h, w / h], [1.0, 1.0, ten, ten]);
                bot.update(b);
                sort.update(b);
            }
            let close =
                |a: f64, b: f64| assert!((a - b).abs() <= 1e-9 * (1.0 + b.abs()), "step {i}: {a} {b}");
            for k in 0..2 {
                close(bot.center.pos[k], bot_ref.x[k]);
                close(bot.center.vel[k], bot_ref.x[k + 4]);
                close(bot.size[k].pos, bot_ref.x[k + 2]);
                close(bot.size[k].vel, bot_ref.x[k + 6]);
                close(sort.center.pos[k], sort_ref.x[k]);
                close(sort.center.vel[k], sort_ref.x[k + 4]);
                for j in 0..2 {
                    close(bot.center.pp[k][j], bot_ref.p[k][j]);
                    close(bot.center.pv[k][j], bot_ref.p[k][j + 4]);
                    close(bot.center.vv[k][j], bot_ref.p[k + 4][j + 4]);
                }
            }
            close(sort.area.pos, sort_ref.x[2]);
            close(sort.area.vel, sort_ref.x[6]);
            close(sort.ratio.pos, sort_ref.x[3]);
            assert_eq!(sort.ratio.vel, 0.0);
        }
    }

    #[test]
    fn blend_with_prior_guards_nan_inf_degenerate_and_trust_bounds() {
        let mut kb = KalmanBox::from_bbox(Xyxy::new(10.0, 10.0, 30.0, 30.0));
        kb.predict(false);
        let (orig, valid_prior, prev_center) = (kb, Xyxy::new(20.0, 15.0, 40.0, 35.0), (20.0f64, 20.0f64));
        for (prior, pc, trust) in [
            (valid_prior, prev_center, 0.0),
            (valid_prior, prev_center, -0.5),
            (valid_prior, prev_center, f32::NAN),
            (valid_prior, prev_center, f32::INFINITY),
            (Xyxy::new(f32::NAN, 10.0, 30.0, 30.0), prev_center, 0.75),
            (Xyxy::new(10.0, f32::INFINITY, 30.0, 30.0), prev_center, 0.75),
            (Xyxy::new(30.0, 10.0, 30.0, 30.0), prev_center, 0.75),
            (Xyxy::new(10.0, 35.0, 30.0, 30.0), prev_center, 0.75),
            (valid_prior, (f64::NAN, 20.0), 0.75),
        ] {
            let mut k = orig;
            k.blend_with_prior(prior, pc, 1, trust);
            assert_eq!(k.bbox(), orig.bbox(), "invalid input must be no-op");
            assert_eq!(k.velocity(), orig.velocity());
        }
        let mut full = orig;
        full.blend_with_prior(valid_prior, prev_center, 1, 2.5);
        assert!((full.center().0 - 30.0).abs() < 1e-4 && (full.center().1 - 25.0).abs() < 1e-4);
        assert!((full.velocity().0 - 10.0).abs() < 1e-4 && (full.velocity().1 - 5.0).abs() < 1e-4);
    }
}
