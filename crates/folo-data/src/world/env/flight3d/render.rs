//! Shared 3D perspective camera projection, pixel renderer, and exact screen-space bounding-box
//! projection for [`Flight3dEnv`]. Both [`Flight3dEnv::render_frame`] and
//! [`Flight3dEnv::compute_render_boxes`] use the exact same unclamped projection and primitive
//! dimensions so boxes match rendered pixels and off-screen objects are dropped cleanly.

use super::{
    ASTEROID_RGB, BOLT_RGB, Flight3dEnv, HazardKind, NEAR_Z, PILLAR_RGB, PLAYER_RGB, RING_RGB, TRENCH_H,
    TRENCH_HALF_W, VIEW_DIST,
};
use crate::image::Image;
use crate::synthetic::math;
use crate::world::boxes::{FrameBox, env_entity_classes};
use crate::world::env::{
    PxBounds, alloc_rgb_frame, class_id_of, draw_flash_borders_u8, draw_hud_bar_u8, draw_hud_pips_u8,
    fill_rect_u8 as fill_rect, fog_factor, lerp_rgb_u8 as lerp_rgb, push_box, put_px_u8, px_range,
    rect_centered,
};

#[inline]
fn for_each_ring_pixel(
    sx: f32,
    sy: f32,
    outer_r: f32,
    [w, h]: [usize; 2],
    y_min: usize,
    mut f: impl FnMut(usize, usize, f32),
) {
    let inner_r = outer_r * 0.72;
    let (x0, x1) = px_range(sx - outer_r - 1.0, sx + outer_r + 1.0, w);
    let (y0, y1) = px_range(sy - outer_r - 1.0, sy + outer_r + 1.0, h);
    let (outer2, inner2) = (outer_r * outer_r, inner_r * inner_r);
    for py in y0.max(y_min)..y1 {
        let dy = py as f32 + 0.5 - sy;
        for px in x0..x1 {
            let dx = px as f32 + 0.5 - sx;
            let d2 = dx * dx + dy * dy;
            if d2 <= outer2 && d2 >= inner2 {
                f(px, py, d2);
            }
        }
    }
}

#[inline]
fn for_each_pillar_row(
    [bx, by]: [f32; 2],
    [tx, ty]: [f32; 2],
    hw: f32,
    [w, h]: [usize; 2],
    y_min: usize,
    mut f: impl FnMut(usize, f32, f32, usize, usize),
) {
    let (y_top, y_bot) = (ty.min(by), ty.max(by));
    let (y0, y1) = px_range(y_top, y_bot, h);
    let span_y = (y_bot - y_top).max(1.0);
    for py in y0.max(y_min)..y1 {
        let t = ((py as f32 + 0.5 - y_top) / span_y).clamp(0.0, 1.0);
        let cx_row = tx + (bx - tx) * t;
        let (x0, x1) = px_range(cx_row - hw, cx_row + hw, w);
        f(py, t, cx_row, x0, x1);
    }
}

#[inline]
fn ring_outer_radius(r: f32, focal: f32, dz: f32, wf: f32, hf: f32) -> f32 {
    (r * focal / dz).clamp(2.0, wf.max(hf))
}

#[inline]
fn pillar_half_width(r: f32, focal: f32, dz: f32) -> f32 {
    (r * focal / dz).max(1.5)
}

#[inline]
fn asteroid_radius(r: f32, focal: f32, dz: f32, wf: f32, hf: f32) -> f32 {
    (r * focal / dz).clamp(2.0, wf.max(hf) * 0.6)
}

#[inline]
fn bolt_radius(focal: f32, dz: f32) -> f32 {
    (0.18 * focal / dz).clamp(1.0, 5.0)
}

#[inline]
fn reticle_bounds(w: usize, h: usize) -> [usize; 4] {
    let (cxi, cyi) = (w / 2, h / 2);
    let ret_r = (w.min(h) / 14).max(3);
    [cxi.saturating_sub(ret_r), cyi.saturating_sub(ret_r), (cxi + ret_r + 1).min(w), (cyi + ret_r + 1).min(h)]
}

impl Flight3dEnv {
    pub(super) fn focal(&self) -> f32 {
        (self.base.cfg.resolution[0].min(self.base.cfg.resolution[1]) as f32) * 0.78
    }

    pub(super) fn project_point(
        res: [u32; 2],
        focal: f32,
        cam: [f32; 5],
        pt: [f32; 3],
    ) -> Option<(f32, f32, f32)> {
        let [sx_c, sy_c, sz_c, roll, pitch] = cam;
        let dz = pt[2] - sz_c;
        if dz <= NEAR_Z {
            return None;
        }
        let (w, h) = (res[0] as f32, res[1] as f32);
        let (dx, dy) = (pt[0] - sx_c, pt[1] - sy_c);
        let (sr, cr) = math::sin_cos(roll);
        let (rx, ry) = (dx * cr - dy * sr, dx * sr + dy * cr);
        Some((w * 0.5 + (rx / dz) * focal, h * 0.5 - ((ry / dz) - pitch) * focal, dz))
    }

    /// Projects a 3D world point `(wx, wy, wz)` into unclamped screen pixels `(sx, sy, dz)`.
    pub(super) fn project(&self, wx: f32, wy: f32, wz: f32) -> Option<(f32, f32, f32)> {
        let s = &self.s;
        Self::project_point(
            self.base.cfg.resolution,
            self.focal(),
            [s.ship_x, s.ship_y, s.ship_z, s.roll, s.pitch],
            [wx, wy, wz],
        )
    }

    pub(super) fn render_frame(&self) -> Image {
        let s = &self.s;
        let (w, h) = (self.base.cfg.resolution[0] as usize, self.base.cfg.resolution[1] as usize);
        let (wf, hf) = (w as f32, h as f32);
        let (cx, cy, focal) = (wf * 0.5, hf * 0.5, self.focal());
        let inv_focal = 1.0 / focal;
        let (sr, cr) = math::sin_cos(s.roll);
        let fog_col = [26u8, 22, 44];
        let mut data = alloc_rgb_frame(w, h, "flight3d image size overflow");

        // 1. Exact analytical 3D ray-vs-canyon background (sky, terraced walls, scrolling perspective floor grid).
        for y in 0..h {
            let ny = (cy - (y as f32 + 0.5)) * inv_focal + s.pitch;
            let row = &mut data[y * w * 3..(y + 1) * w * 3];
            for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let nx = (x as f32 + 0.5 - cx) * inv_focal;
                let (dx, dy) = (nx * cr + ny * sr, -nx * sr + ny * cr);

                let t_floor = if dy < -1e-4 { s.ship_y / (-dy) } else { f32::INFINITY };
                let t_wall = if dx < -1e-4 {
                    (-TRENCH_HALF_W - s.ship_x) / dx
                } else if dx > 1e-4 {
                    (TRENCH_HALF_W - s.ship_x) / dx
                } else {
                    f32::INFINITY
                };

                let wall_y = if t_wall.is_finite() { s.ship_y + t_wall * dy } else { -1.0 };
                let hits_wall = t_wall < t_floor && t_wall < VIEW_DIST && (0.0..=TRENCH_H).contains(&wall_y);
                let hits_floor = !hits_wall && t_floor < VIEW_DIST;

                *px = if hits_floor {
                    let (wx, wz) = (s.ship_x + t_floor * dx, s.ship_z + t_floor);
                    let (gx, gz) = ((wx * 0.5).rem_euclid(1.0), (wz * 0.28).rem_euclid(1.0));
                    let base = if gx < 0.07 || gx > 0.93 || gz < 0.08 || gz > 0.92 {
                        [52, 165, 195]
                    } else if ((wx.floor() as i32 + (wz * 0.28).floor() as i32) & 1) == 0 {
                        [32, 28, 52]
                    } else {
                        [24, 21, 42]
                    };
                    lerp_rgb(fog_col, base, fog_factor(t_floor, 0.0022))
                } else if hits_wall {
                    let wz = s.ship_z + t_wall;
                    let band = (wall_y * 1.15).floor() as i32;
                    let z_frac = (wz * 0.22).rem_euclid(1.0);
                    let base = if wall_y > TRENCH_H - 0.32 && z_frac < 0.35 {
                        [248, 178, 68]
                    } else if z_frac < 0.09 {
                        [98, 50, 44]
                    } else if band & 1 == 0 {
                        [156, 78, 56]
                    } else {
                        [126, 62, 50]
                    };
                    let side_k = if dx > 0.0 { 1.0 } else { 0.84 };
                    lerp_rgb(fog_col, base, (fog_factor(t_wall, 0.0020) * side_k).clamp(0.0, 1.0))
                } else {
                    lerp_rgb([62, 38, 86], [10, 14, 34], (dy * 1.8).clamp(0.0, 1.0))
                };
            }
        }

        // Faint starfield in upper sky.
        for &(ux, uy, b) in &s.stars {
            let (sx, sy) = (
                ((ux * wf) as usize).min(w.saturating_sub(1)),
                ((uy * hf) as usize).min(h.saturating_sub(1)),
            );
            let off = (sy * w + sx) * 3;
            if data[off] < 65 && data[off + 1] < 50 {
                data[off..off + 3].copy_from_slice(&[b.saturating_sub(25), b.saturating_sub(12), b]);
            }
        }

        // 2. Depth-sort 3D objects back-to-front by Z distance.
        #[derive(Clone, Copy)]
        enum Obj {
            Ring(usize),
            Hazard(usize),
            Bolt(usize),
        }
        let mut draw_list: Vec<(f32, Obj)> = s
            .rings
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.passed && r.z > s.ship_z + NEAR_Z)
            .map(|(i, r)| (r.z - s.ship_z, Obj::Ring(i)))
            .chain(
                s.hazards
                    .iter()
                    .enumerate()
                    .filter(|(_, hz)| hz.active && !hz.passed && hz.z > s.ship_z + NEAR_Z)
                    .map(|(i, hz)| (hz.z - s.ship_z, Obj::Hazard(i))),
            )
            .chain(
                s.bolts
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| b.z > s.ship_z + NEAR_Z)
                    .map(|(i, b)| (b.z - s.ship_z, Obj::Bolt(i))),
            )
            .collect();
        draw_list.sort_by(|a, b| b.0.total_cmp(&a.0));

        for &(_, obj) in &draw_list {
            match obj {
                Obj::Ring(idx) => {
                    let r = &s.rings[idx];
                    let Some((sx, sy, dz)) = self.project(r.x, r.y, r.z) else { continue };
                    let outer_r = ring_outer_radius(r.r, focal, dz, wf, hf);
                    let fog = fog_factor(dz, 0.0018);
                    let (ring_col, rim_col) =
                        (lerp_rgb(fog_col, RING_RGB, fog), lerp_rgb(fog_col, [250, 240, 125], fog));
                    let mid2 = (outer_r * 0.86) * (outer_r * 0.86);
                    for_each_ring_pixel(sx, sy, outer_r, [w, h], 0, |px, py, d2| {
                        put_px_u8(&mut data, w, px, py, if d2 >= mid2 { rim_col } else { ring_col });
                    });
                }
                Obj::Hazard(idx) => {
                    let hz = &s.hazards[idx];
                    match hz.kind {
                        HazardKind::Pillar => {
                            let (Some((bx, by, dz)), Some((tx, ty, _))) =
                                (self.project(hz.x, 0.0, hz.z), self.project(hz.x, hz.y, hz.z))
                            else {
                                continue;
                            };
                            let hw = pillar_half_width(hz.r, focal, dz);
                            let fog = fog_factor(dz, 0.0020);
                            let (col_a, col_b, col_hi) = (
                                lerp_rgb(fog_col, PILLAR_RGB, fog),
                                lerp_rgb(fog_col, [120, 36, 32], fog),
                                lerp_rgb(fog_col, [252, 200, 75], fog),
                            );
                            for_each_pillar_row(
                                [bx, by],
                                [tx, ty],
                                hw,
                                [w, h],
                                0,
                                |py, t, cx_row, x0, x1| {
                                    let stripe = ((t * 6.0).floor() as i32) & 1 == 0;
                                    for px in x0..x1 {
                                        let u =
                                            ((px as f32 + 0.5 - (cx_row - hw)) / (2.0 * hw)).clamp(0.0, 1.0);
                                        let col = if u < 0.14 || u > 0.86 {
                                            col_b
                                        } else if t < 0.12 {
                                            col_hi
                                        } else if stripe {
                                            col_a
                                        } else {
                                            col_b
                                        };
                                        put_px_u8(&mut data, w, px, py, col);
                                    }
                                },
                            );
                        }
                        HazardKind::Asteroid => {
                            let Some((sx, sy, dz)) = self.project(hz.x, hz.y, hz.z) else { continue };
                            let rad = asteroid_radius(hz.r, focal, dz, wf, hf);
                            let fog = fog_factor(dz, 0.0020);
                            let (body, shade, core) = (
                                lerp_rgb(fog_col, ASTEROID_RGB, fog),
                                lerp_rgb(fog_col, [145, 76, 30], fog),
                                lerp_rgb(fog_col, [255, 75, 55], fog),
                            );
                            let ((x0, x1), (y0, y1)) =
                                (px_range(sx - rad, sx + rad, w), px_range(sy - rad, sy + rad, h));
                            for py in y0..y1 {
                                let dy = (py as f32 + 0.5 - sy) / rad;
                                for px in x0..x1 {
                                    let dx = (px as f32 + 0.5 - sx) / rad;
                                    let r2 = dx * dx + dy * dy;
                                    if dx.abs() + dy.abs() <= 1.24 && r2 <= 1.0 {
                                        let col = if r2 < 0.16 {
                                            core
                                        } else if dx + dy > 0.25 {
                                            shade
                                        } else {
                                            body
                                        };
                                        put_px_u8(&mut data, w, px, py, col);
                                    }
                                }
                            }
                        }
                    }
                }
                Obj::Bolt(idx) => {
                    let b = &s.bolts[idx];
                    let Some((sx, sy, dz)) = self.project(b.x, b.y, b.z) else { continue };
                    let rad = bolt_radius(focal, dz);
                    let ((x0, x1), (y0, y1)) =
                        (px_range(sx - rad, sx + rad, w), px_range(sy - rad, sy + rad, h));
                    fill_rect(&mut data, [w, h], [x0, y0, x1, y1], BOLT_RGB);
                }
            }
        }

        // 3. First-person targeting reticle + subtle cockpit wing tips + HUD.
        let dims = [w, h];
        let (cxi, cyi, ret_r) = (w / 2, h / 2, (w.min(h) / 14).max(3));
        let ret_col = if s.ring_flash > 0 { [120, 255, 210] } else { PLAYER_RGB };
        for rect in [
            [cxi.saturating_sub(ret_r), cyi, cxi.saturating_sub(ret_r / 2), cyi + 1],
            [cxi + (ret_r / 2).max(1), cyi, cxi + ret_r + 1, cyi + 1],
            [cxi, cyi.saturating_sub(ret_r), cxi + 1, cyi.saturating_sub(ret_r / 2)],
            [cxi, cyi + (ret_r / 2).max(1), cxi + 1, cyi + ret_r + 1],
        ] {
            fill_rect(&mut data, dims, rect, ret_col);
        }

        let (strut_w, strut_h) = ((w / 6).max(4), (h / 10).max(3));
        let bank_px = (s.roll * hf * 0.10).round() as isize;
        let ly = (h as isize - strut_h as isize + bank_px).clamp(0, h as isize) as usize;
        let ry = (h as isize - strut_h as isize - bank_px).clamp(0, h as isize) as usize;
        fill_rect(&mut data, dims, [0, ly, strut_w, h], [32, 40, 56]);
        fill_rect(&mut data, dims, [w.saturating_sub(strut_w), ry, w, h], [32, 40, 56]);
        if s.muzzle_flash > 0 {
            fill_rect(
                &mut data,
                dims,
                [strut_w.saturating_sub(2), ly, strut_w + 2, (ly + 3).min(h)],
                BOLT_RGB,
            );
            fill_rect(
                &mut data,
                dims,
                [
                    w.saturating_sub(strut_w + 2),
                    ry,
                    w.saturating_sub(strut_w.saturating_sub(2)),
                    (ry + 3).min(h),
                ],
                BOLT_RGB,
            );
        }

        let (hud_h, pad) = ((h / 16).max(3), (w / 32).max(2));
        fill_rect(&mut data, dims, [0, 0, w, hud_h + 2], [10, 12, 22]);
        draw_hud_pips_u8(&mut data, dims, pad, hud_h, (w / 14).max(3), s.shields as usize, PLAYER_RGB);
        let (bar_x0, bar_w) = (w / 3, w.saturating_sub(w / 3 + pad));
        if bar_w >= 4 {
            draw_hud_bar_u8(
                &mut data,
                dims,
                [bar_x0, 1, bar_w, hud_h],
                self.base.score.max(0.0) / 14.0,
                [28, 34, 48],
                RING_RGB,
            );
        }
        if s.hit_flash > 0 {
            draw_flash_borders_u8(&mut data, dims, hud_h, [235, 55, 55]);
        }

        Image { width: w as u32, height: h as u32, data }
    }

    pub(super) fn compute_render_boxes(&self) -> Vec<FrameBox> {
        let s = &self.s;
        let res = self.base.cfg.resolution;
        let classes = env_entity_classes("flight3d").unwrap_or(&[]);
        if res[0] == 0 || res[1] == 0 || classes.is_empty() {
            return Vec::new();
        }
        let (w, h, wf, hf) = (res[0] as usize, res[1] as usize, res[0] as f32, res[1] as f32);
        let (hud_cutoff, focal) = (((h / 16).max(3) + 2).min(h), self.focal());
        let mut boxes = Vec::with_capacity(1 + s.rings.len() + s.hazards.len() + s.bolts.len());

        let [rx0, ry0, rx1, ry1] = reticle_bounds(w, h);
        push_box(&mut boxes, classes, "player", [rx0 as f32, ry0 as f32, rx1 as f32, ry1 as f32], res);

        if let Some(cid) = class_id_of(classes, "ring") {
            for r in s.rings.iter().filter(|r| !r.passed) {
                if let Some((sx, sy, dz)) = self.project(r.x, r.y, r.z) {
                    let outer_r = ring_outer_radius(r.r, focal, dz, wf, hf);
                    let mut b = PxBounds::empty();
                    for_each_ring_pixel(sx, sy, outer_r, [w, h], hud_cutoff, |px, py, _| b.include(px, py));
                    b.push_to(&mut boxes, cid, res);
                }
            }
        }

        let pillar_cid = class_id_of(classes, "pillar");
        for hz in s.hazards.iter().filter(|hz| hz.active && !hz.passed) {
            match hz.kind {
                HazardKind::Pillar => {
                    if let Some(cid) = pillar_cid
                        && let Some((bx, by, dz)) = self.project(hz.x, 0.0, hz.z)
                        && let Some((tx, ty, _)) = self.project(hz.x, hz.y, hz.z)
                    {
                        let hw = pillar_half_width(hz.r, focal, dz);
                        let mut b = PxBounds::empty();
                        for_each_pillar_row(
                            [bx, by],
                            [tx, ty],
                            hw,
                            [w, h],
                            hud_cutoff,
                            |py, _, _, x0, x1| {
                                b.include_span(x0, x1, py);
                            },
                        );
                        b.push_to(&mut boxes, cid, res);
                    }
                }
                HazardKind::Asteroid => {
                    if let Some((sx, sy, dz)) = self.project(hz.x, hz.y, hz.z) {
                        let rad = asteroid_radius(hz.r, focal, dz, wf, hf);
                        push_box(&mut boxes, classes, "asteroid", rect_centered(sx, sy, rad, rad), res);
                    }
                }
            }
        }

        for b in &s.bolts {
            if let Some((sx, sy, dz)) = self.project(b.x, b.y, b.z) {
                let rad = bolt_radius(focal, dz);
                push_box(&mut boxes, classes, "bolt", rect_centered(sx, sy, rad, rad), res);
            }
        }
        boxes
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Bolt, Flight3dEnv, Hazard, HazardKind, Ring};
    use crate::world::boxes::env_entity_classes;
    use crate::world::env::{EnvConfig, Environment, class_id_of};

    fn test_env() -> Flight3dEnv {
        let mut env = Flight3dEnv::new(EnvConfig { resolution: [128, 128], ..Default::default() });
        (env.s.ship_x, env.s.ship_y, env.s.ship_z, env.s.roll, env.s.pitch) = (0.0, 2.6, 0.0, 0.0, 0.0);
        env.s.rings.clear();
        env.s.hazards.clear();
        env.s.bolts.clear();
        env
    }

    fn mk_ring(id: u32, x: f32, y: f32, z: f32, r: f32) -> Ring {
        Ring { id, x, y, z, r, passed: false, prev_screen: None }
    }

    fn mk_hazard(id: u32, kind: HazardKind, x: f32, y: f32, z: f32, r: f32) -> Hazard {
        Hazard { id, kind, x, y, z, r, active: true, passed: false, prev_screen: None }
    }

    #[test]
    fn offscreen_objects_are_dropped_and_pillar_spans_floor_to_top() {
        let mut env = test_env();
        env.s.rings = vec![mk_ring(10, 3.5, 2.6, 1.0, 0.4), mk_ring(11, 0.0, 2.6, 10.0, 1.3)];
        env.s.hazards = vec![
            mk_hazard(20, HazardKind::Pillar, 1.2, 4.2, 12.0, 0.62),
            mk_hazard(21, HazardKind::Asteroid, -4.0, 2.6, 1.0, 0.5),
        ];
        env.s.bolts = vec![Bolt { id: 30, x: 4.0, y: 2.6, z: 0.8, vz: 3.4, prev_screen: None }];

        let classes = env_entity_classes("flight3d").unwrap();
        let cid = |name| class_id_of(classes, name).unwrap();
        let boxes = env.render_boxes();
        let rings: Vec<_> = boxes.iter().filter(|b| b.class_id == cid("ring")).collect();
        assert_eq!(rings.len(), 1, "off-screen ring must be dropped; got {rings:?}");
        assert!((rings[0].cx - 0.5).abs() < 0.02);
        assert!(boxes.iter().all(|b| b.class_id != cid("asteroid") && b.class_id != cid("bolt")));

        let pillars: Vec<_> = boxes.iter().filter(|b| b.class_id == cid("pillar")).collect();
        assert_eq!(pillars.len(), 1);
        assert!(pillars[0].h > pillars[0].w * 2.5, "pillar must span floor-to-top, got {:?}", pillars[0]);
    }

    #[test]
    fn close_centered_ring_hole_emits_no_box_and_banked_pillar_clips_to_visible_rows() {
        let mut env = test_env();
        env.s.rings = vec![mk_ring(1, 0.0, 2.6, 0.7, 1.30)];

        let classes = env_entity_classes("flight3d").unwrap();
        let (ring_cid, pillar_cid) =
            (class_id_of(classes, "ring").unwrap(), class_id_of(classes, "pillar").unwrap());

        assert!(env.render_boxes().iter().all(|b| b.class_id != ring_cid));

        env.s.rings.clear();
        env.s.roll = 0.6;
        env.s.hazards = vec![mk_hazard(2, HazardKind::Pillar, 0.4, 4.5, 2.5, 0.35)];
        let pillars: Vec<_> = env.render_boxes().into_iter().filter(|b| b.class_id == pillar_cid).collect();
        assert_eq!(pillars.len(), 1);
        let (bx, _, dz) = env.project(0.4, 0.0, 2.5).unwrap();
        let (tx, _, _) = env.project(0.4, 4.5, 2.5).unwrap();
        let hw = super::pillar_half_width(0.35, env.focal(), dz);
        let unclipped_w = ((tx.max(bx) + hw).clamp(0.0, 128.0) - (tx.min(bx) - hw).clamp(0.0, 128.0)) / 128.0;
        assert!(pillars[0].w < unclipped_w, "banked pillar width {} >= {unclipped_w}", pillars[0].w);
    }
}
