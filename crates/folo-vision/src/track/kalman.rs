//! Decoupled 8-state constant-velocity Kalman box filter for ByteTrack (`[cx, cy, a, h, vx, vy, va, vh]`).

use crate::boxes::Xyxy;

const STD_WEIGHT_POS: f64 = 1.0 / 20.0;
const STD_WEIGHT_VEL: f64 = 1.0 / 160.0;

#[inline]
fn bbox_to_xyah(b: Xyxy) -> [f64; 4] {
    let w = (b.x2 as f64 - b.x1 as f64).max(1e-3);
    let h = (b.y2 as f64 - b.y1 as f64).max(1e-3);
    [b.x1 as f64 + 0.5 * w, b.y1 as f64 + 0.5 * h, w / h, h]
}

#[derive(Clone, Copy, Debug)]
struct Kalman1D {
    pos: f64,
    vel: f64,
    p00: f64,
    p01: f64,
    p11: f64,
}

impl Kalman1D {
    #[inline]
    fn new(pos: f64, std_pos: f64, std_vel: f64) -> Self {
        Kalman1D { pos, vel: 0.0, p00: std_pos * std_pos, p01: 0.0, p11: std_vel * std_vel }
    }

    #[inline]
    fn predict(&mut self, q_std_pos: f64, q_std_vel: f64) {
        self.pos += self.vel;
        self.p00 = self.p00 + 2.0 * self.p01 + self.p11 + q_std_pos * q_std_pos;
        self.p01 += self.p11;
        self.p11 += q_std_vel * q_std_vel;
    }

    #[inline]
    fn update(&mut self, z: f64, r_std: f64) {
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
}

/// Decoupled 8-state constant-velocity Kalman box tracker over `(cx, cy, aspect_ratio, height)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KalmanBox {
    cx: Kalman1D,
    cy: Kalman1D,
    a: Kalman1D,
    h: Kalman1D,
}

impl KalmanBox {
    pub(crate) fn from_bbox(b: Xyxy) -> Self {
        let [cx, cy, a, h] = bbox_to_xyah(b);
        let (sp, sv) = (2.0 * STD_WEIGHT_POS * h, 10.0 * STD_WEIGHT_VEL * h);
        KalmanBox {
            cx: Kalman1D::new(cx, sp, sv),
            cy: Kalman1D::new(cy, sp, sv),
            a: Kalman1D::new(a, 1e-2, 1e-5),
            h: Kalman1D::new(h, sp, sv),
        }
    }

    pub(crate) fn predict(&mut self, coasting: bool) {
        if coasting || self.h.pos + self.h.vel <= 1e-3 {
            self.h.vel = 0.0;
        }
        let h_ref = self.h.pos.max(1.0);
        let (qp, qv) = (STD_WEIGHT_POS * h_ref, STD_WEIGHT_VEL * h_ref);
        self.cx.predict(qp, qv);
        self.cy.predict(qp, qv);
        self.a.predict(1e-2, 1e-5);
        self.h.predict(qp, qv);
        (self.h.pos, self.a.pos) = (self.h.pos.max(1e-3), self.a.pos.max(1e-3));
    }

    pub(crate) fn update(&mut self, b: Xyxy) {
        let [cx, cy, a, h] = bbox_to_xyah(b);
        let r = STD_WEIGHT_POS * self.h.pos.max(1.0);
        self.cx.update(cx, r);
        self.cy.update(cy, r);
        self.a.update(a, 1e-1);
        self.h.update(h, r);
        (self.h.pos, self.a.pos) = (self.h.pos.max(1e-3), self.a.pos.max(1e-3));
    }

    pub(crate) fn bbox(&self) -> Xyxy {
        let h = self.h.pos.max(1e-3);
        let w = (self.a.pos.max(1e-3) * h).max(1e-3);
        Xyxy::new(
            (self.cx.pos - 0.5 * w) as f32,
            (self.cy.pos - 0.5 * h) as f32,
            (self.cx.pos + 0.5 * w) as f32,
            (self.cy.pos + 0.5 * h) as f32,
        )
    }

    #[inline]
    pub(crate) fn center(&self) -> (f64, f64) {
        (self.cx.pos, self.cy.pos)
    }

    /// Current linear center velocity `(vx, vy)` in pixels per frame.
    #[inline]
    pub(crate) fn velocity(&self) -> (f32, f32) {
        (self.cx.vel as f32, self.cy.vel as f32)
    }

    /// Non-mutating `steps`-ahead constant-velocity forecast box.
    pub(crate) fn forecast_bbox(&self, steps: u32, coasting: bool) -> Xyxy {
        let mut copy = *self;
        for _ in 0..steps {
            copy.predict(coasting);
        }
        copy.bbox()
    }

    /// Smoothly blend the post-predict state toward an external prior box by `trust` in `(0, 1]`.
    ///
    /// Blends `(cx, cy, a, h)` toward `prior` and shifts `(vx, vy)` toward the implied step
    /// displacement `prior_center - prev_center` so nonlinear turns/bounces steer both association
    /// and subsequent coasting frames.
    pub(crate) fn blend_with_prior(&mut self, prior: Xyxy, prev_center: (f64, f64), trust: f32) {
        if !trust.is_finite()
            || trust <= 0.0
            || !prior.is_finite()
            || prior.x2 <= prior.x1
            || prior.y2 <= prior.y1
            || !prev_center.0.is_finite()
            || !prev_center.1.is_finite()
        {
            return;
        }
        let alpha = (trust.clamp(0.0, 1.0)) as f64;
        let inv = 1.0 - alpha;
        let [pcx, pcy, pa, ph] = bbox_to_xyah(prior);
        self.cx.pos = inv * self.cx.pos + alpha * pcx;
        self.cy.pos = inv * self.cy.pos + alpha * pcy;
        self.a.pos = (inv * self.a.pos + alpha * pa).max(1e-3);
        self.h.pos = (inv * self.h.pos + alpha * ph).max(1e-3);
        let implied_vx = pcx - prev_center.0;
        let implied_vy = pcy - prev_center.1;
        if implied_vx.is_finite() && implied_vy.is_finite() {
            self.cx.vel = inv * self.cx.vel + alpha * implied_vx;
            self.cy.vel = inv * self.cy.vel + alpha * implied_vy;
        }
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
            let [cx, cy, a, h] = bbox_to_xyah(b);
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
            let mut nx = [0.0; 8];
            let (mut fp, mut np) = ([[0.0; 8]; 8], [[0.0; 8]; 8]);
            for i in 0..8 {
                for j in 0..8 {
                    nx[i] += f[i][j] * self.x[j];
                    for k in 0..8 {
                        fp[i][j] += f[i][k] * self.p[k][j];
                    }
                }
            }
            for i in 0..8 {
                for j in 0..8 {
                    for k in 0..8 {
                        np[i][j] += fp[i][k] * f[j][k];
                    }
                }
                np[i][i] += q_stds[i] * q_stds[i];
            }
            (self.x, self.p) = (nx, np);
        }

        fn update(&mut self, b: Xyxy) {
            let z = bbox_to_xyah(b);
            let r = STD_WEIGHT_POS * self.x[3].max(1.0);
            let r_stds = [r, r, 1e-1, r];
            let mut k = [[0.0; 4]; 8];
            for j in 0..4 {
                let s_jj = self.p[j][j] + r_stds[j] * r_stds[j];
                for i in 0..8 {
                    k[i][j] = self.p[i][j] / s_jj;
                }
            }
            let innov: [f64; 4] = std::array::from_fn(|j| z[j] - self.x[j]);
            for i in 0..8 {
                for j in 0..4 {
                    self.x[i] += k[i][j] * innov[j];
                }
            }
            let mut np = self.p;
            for i in 0..8 {
                for j in 0..8 {
                    for m in 0..4 {
                        np[i][j] -= k[i][m] * self.p[m][j];
                    }
                }
            }
            self.p = np;
        }
    }

    #[test]
    fn decoupled_kalman_matches_full_8x8_matrix_reference_across_steps() {
        let obs: Vec<Xyxy> = (0..7)
            .map(|i| {
                Xyxy::new(70.0 + i as f32 * 10.0, 60.0 + i as f32, 130.0 + i as f32 * 10.0, 140.0 + i as f32)
            })
            .collect();
        let (mut fast, mut ref8) = (KalmanBox::from_bbox(obs[0]), RefKalman8::from_bbox(obs[0]));
        for &z in &obs[1..] {
            fast.predict(false);
            ref8.predict(false);
            fast.update(z);
            ref8.update(z);
            for (k1d, idx) in [(fast.cx, 0usize), (fast.cy, 1), (fast.a, 2), (fast.h, 3)] {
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
        assert!((fast.cx.pos - ref8.x[0]).abs() < 1e-10 && (fast.cx.pos - 168.02).abs() < 0.05);
        fast.predict(true);
        ref8.predict(true);
        let z2 = Xyxy::new(145.0, 68.0, 205.0, 148.0);
        fast.update(z2);
        ref8.update(z2);
        assert!(
            (fast.cx.pos - ref8.x[0]).abs() < 1e-10
                && (fast.cx.vel - ref8.x[4]).abs() < 1e-10
                && (fast.cx.p11 - ref8.p[4][4]).abs() < 1e-10
        );
    }

    #[test]
    fn blend_with_prior_guards_nan_inf_degenerate_and_trust_bounds() {
        let mut kb = KalmanBox::from_bbox(Xyxy::new(10.0, 10.0, 30.0, 30.0));
        kb.predict(false);
        let orig = kb;
        let valid_prior = Xyxy::new(20.0, 15.0, 40.0, 35.0);
        let prev_center = (20.0f64, 20.0f64);

        // Non-finite / non-positive trust, non-finite prior, degenerate prior, and non-finite
        // prev_center must leave Kalman state completely unchanged.
        for (prior, pc, trust) in [
            (valid_prior, prev_center, 0.0),
            (valid_prior, prev_center, -0.5),
            (valid_prior, prev_center, f32::NAN),
            (valid_prior, prev_center, f32::INFINITY),
            (Xyxy::new(f32::NAN, 10.0, 30.0, 30.0), prev_center, 0.75),
            (Xyxy::new(10.0, f32::INFINITY, 30.0, 30.0), prev_center, 0.75),
            (Xyxy::new(30.0, 10.0, 30.0, 30.0), prev_center, 0.75), // zero width
            (Xyxy::new(10.0, 35.0, 30.0, 30.0), prev_center, 0.75), // inverted y
            (valid_prior, (f64::NAN, 20.0), 0.75),
        ] {
            let mut k = orig;
            k.blend_with_prior(prior, pc, trust);
            assert_eq!(k.bbox(), orig.bbox(), "invalid input must be no-op");
            assert_eq!(k.velocity(), orig.velocity());
        }

        // Valid trust > 1.0 clamps cleanly to 1.0 (full adoption of prior center & implied velocity).
        let mut full = orig;
        full.blend_with_prior(valid_prior, prev_center, 2.5);
        assert!((full.center().0 - 30.0).abs() < 1e-4 && (full.center().1 - 25.0).abs() < 1e-4);
        assert!((full.velocity().0 - 10.0).abs() < 1e-4 && (full.velocity().1 - 5.0).abs() < 1e-4);
    }
}
