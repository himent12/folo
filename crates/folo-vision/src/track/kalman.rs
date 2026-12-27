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
    /// `[cx, cy, a, h]` 1-D constant-velocity filters.
    dims: [Kalman1D; 4],
}

impl KalmanBox {
    pub(crate) fn from_bbox(b: Xyxy) -> Self {
        let xyah = bbox_to_xyah(b);
        let (sp, sv) = (2.0 * STD_WEIGHT_POS * xyah[3], 10.0 * STD_WEIGHT_VEL * xyah[3]);
        let stds = [(sp, sv), (sp, sv), (1e-2, 1e-5), (sp, sv)];
        Self { dims: std::array::from_fn(|i| Kalman1D::new(xyah[i], stds[i].0, stds[i].1)) }
    }

    pub(crate) fn predict(&mut self, coasting: bool) {
        if coasting || self.dims[3].pos + self.dims[3].vel <= 1e-3 {
            self.dims[3].vel = 0.0;
        }
        let h_ref = self.dims[3].pos.max(1.0);
        let (qp, qv) = (STD_WEIGHT_POS * h_ref, STD_WEIGHT_VEL * h_ref);
        for (d, (p, v)) in self.dims.iter_mut().zip([(qp, qv), (qp, qv), (1e-2, 1e-5), (qp, qv)]) {
            d.predict(p, v);
        }
        (self.dims[3].pos, self.dims[2].pos) = (self.dims[3].pos.max(1e-3), self.dims[2].pos.max(1e-3));
    }

    pub(crate) fn update(&mut self, b: Xyxy) {
        let xyah = bbox_to_xyah(b);
        let r = STD_WEIGHT_POS * self.dims[3].pos.max(1.0);
        for ((d, z), std) in self.dims.iter_mut().zip(xyah).zip([r, r, 1e-1, r]) {
            d.update(z, std);
        }
        (self.dims[3].pos, self.dims[2].pos) = (self.dims[3].pos.max(1e-3), self.dims[2].pos.max(1e-3));
    }

    pub(crate) fn bbox(&self) -> Xyxy {
        let h = self.dims[3].pos.max(1e-3);
        let w = (self.dims[2].pos.max(1e-3) * h).max(1e-3);
        let (cx, cy) = (self.dims[0].pos, self.dims[1].pos);
        Xyxy::new((cx - 0.5 * w) as f32, (cy - 0.5 * h) as f32, (cx + 0.5 * w) as f32, (cy + 0.5 * h) as f32)
    }

    #[inline]
    pub(crate) fn center(&self) -> (f64, f64) {
        (self.dims[0].pos, self.dims[1].pos)
    }

    /// Current linear center velocity `(vx, vy)` in pixels per frame.
    #[inline]
    pub(crate) fn velocity(&self) -> (f32, f32) {
        (self.dims[0].vel as f32, self.dims[1].vel as f32)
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
        let p = bbox_to_xyah(prior);
        for i in 0..4 {
            let v = inv * self.dims[i].pos + alpha * p[i];
            self.dims[i].pos = if i >= 2 { v.max(1e-3) } else { v };
        }
        let (ivx, ivy) = (p[0] - prev_center.0, p[1] - prev_center.1);
        if ivx.is_finite() && ivy.is_finite() {
            self.dims[0].vel = inv * self.dims[0].vel + alpha * ivx;
            self.dims[1].vel = inv * self.dims[1].vel + alpha * ivy;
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
            let (z, r) = (bbox_to_xyah(b), STD_WEIGHT_POS * self.x[3].max(1.0));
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
            k.blend_with_prior(prior, pc, trust);
            assert_eq!(k.bbox(), orig.bbox(), "invalid input must be no-op");
            assert_eq!(k.velocity(), orig.velocity());
        }
        let mut full = orig;
        full.blend_with_prior(valid_prior, prev_center, 2.5);
        assert!((full.center().0 - 30.0).abs() < 1e-4 && (full.center().1 - 25.0).abs() < 1e-4);
        assert!((full.velocity().0 - 10.0).abs() < 1e-4 && (full.velocity().1 - 5.0).abs() < 1e-4);
    }
}
