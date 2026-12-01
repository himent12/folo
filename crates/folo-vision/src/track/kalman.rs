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
        self.h.pos = self.h.pos.max(1e-3);
        self.a.pos = self.a.pos.max(1e-3);
    }

    pub(crate) fn update(&mut self, b: Xyxy) {
        let [cx, cy, a, h] = bbox_to_xyah(b);
        let r = STD_WEIGHT_POS * self.h.pos.max(1.0);
        self.cx.update(cx, r);
        self.cy.update(cy, r);
        self.a.update(a, 1e-1);
        self.h.update(h, r);
        self.h.pos = self.h.pos.max(1e-3);
        self.a.pos = self.a.pos.max(1e-3);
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
}
