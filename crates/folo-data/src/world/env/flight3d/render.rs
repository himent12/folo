//! Shared 3D perspective camera projection, pixel renderer, and exact screen-space bounding-box
//! projection for [`Flight3dEnv`]. Both [`Flight3dEnv::render_frame`] and
//! [`Flight3dEnv::compute_render_boxes`] use the exact same unclamped projection and primitive
//! dimensions so boxes match rendered pixels and off-screen objects are dropped cleanly.

use super::{
    ASTEROID_RGB, BOLT_RGB, Flight3dEnv, HazardKind, NEAR_Z, PILLAR_RGB, PLAYER_RGB, RING_RGB, TRENCH_H,
    TRENCH_HALF_W, VIEW_DIST,
};
use crate::buffers;
use crate::image::Image;
use crate::synthetic::math;
use crate::world::boxes::{FrameBox, env_entity_classes, rect_to_frame_box};
use crate::world::env::{fill_rect_u8 as fill_rect, lerp_rgb_u8 as lerp_rgb};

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
        (self.cfg.resolution[0].min(self.cfg.resolution[1]) as f32) * 0.78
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
        Self::project_point(
            self.cfg.resolution,
            self.focal(),
            [self.ship_x, self.ship_y, self.ship_z, self.roll, self.pitch],
            [wx, wy, wz],
        )
    }

    pub(super) fn render_frame(&self) -> Image {
        let w = self.cfg.resolution[0] as usize;
        let h = self.cfg.resolution[1] as usize;
        let wf = w as f32;
        let hf = h as f32;
        let cx = wf * 0.5;
        let cy = hf * 0.5;
        let focal = self.focal();
        let inv_focal = 1.0 / focal;
        let (sr, cr) = math::sin_cos(self.roll);
        let fog_col = [26u8, 22, 44];

        let len = w.checked_mul(h).and_then(|n| n.checked_mul(3)).expect("flight3d image size overflow");
        let mut data = buffers::scratch(len);

        // 1. Exact analytical 3D ray-vs-canyon background (sky, terraced walls, scrolling perspective floor grid).
        for y in 0..h {
            let ny = (cy - (y as f32 + 0.5)) * inv_focal + self.pitch;
            let row = &mut data[y * w * 3..(y + 1) * w * 3];
            for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let nx = (x as f32 + 0.5 - cx) * inv_focal;
                // Un-roll camera ray into world-aligned trench space.
                let dx = nx * cr + ny * sr;
                let dy = -nx * sr + ny * cr;

                let t_floor = if dy < -1e-4 { self.ship_y / (-dy) } else { f32::INFINITY };
                let t_wall = if dx < -1e-4 {
                    (-TRENCH_HALF_W - self.ship_x) / dx
                } else if dx > 1e-4 {
                    (TRENCH_HALF_W - self.ship_x) / dx
                } else {
                    f32::INFINITY
                };

                let wall_y = if t_wall.is_finite() { self.ship_y + t_wall * dy } else { -1.0 };
                let hits_wall = t_wall < t_floor && t_wall < VIEW_DIST && (0.0..=TRENCH_H).contains(&wall_y);
                let hits_floor = !hits_wall && t_floor < VIEW_DIST;

                *px = if hits_floor {
                    let wx = self.ship_x + t_floor * dx;
                    let wz = self.ship_z + t_floor;
                    let gx = (wx * 0.5).rem_euclid(1.0);
                    let gz = (wz * 0.28).rem_euclid(1.0);
                    let is_grid = gx < 0.07 || gx > 0.93 || gz < 0.08 || gz > 0.92;
                    let base = if is_grid {
                        [52, 165, 195]
                    } else if ((wx.floor() as i32 + (wz * 0.28).floor() as i32) & 1) == 0 {
                        [32, 28, 52]
                    } else {
                        [24, 21, 42]
                    };
                    let fog = 1.0 / (1.0 + t_floor * t_floor * 0.0022);
                    lerp_rgb(fog_col, base, fog)
                } else if hits_wall {
                    let wz = self.ship_z + t_wall;
                    let band = (wall_y * 1.15).floor() as i32;
                    let rib = (wz * 0.22).rem_euclid(1.0) < 0.09;
                    let rim_beacon = wall_y > TRENCH_H - 0.32 && (wz * 0.22).rem_euclid(1.0) < 0.35;
                    let base = if rim_beacon {
                        [248, 178, 68]
                    } else if rib {
                        [98, 50, 44]
                    } else if band & 1 == 0 {
                        [156, 78, 56]
                    } else {
                        [126, 62, 50]
                    };
                    let side_k = if dx > 0.0 { 1.0 } else { 0.84 };
                    let fog = (1.0 / (1.0 + t_wall * t_wall * 0.0020)) * side_k;
                    lerp_rgb(fog_col, base, fog.clamp(0.0, 1.0))
                } else {
                    // Twilight canyon sky gradient above the trench horizon.
                    let sky_t = (dy * 1.8).clamp(0.0, 1.0);
                    lerp_rgb([62, 38, 86], [10, 14, 34], sky_t)
                };
            }
        }

        // Faint starfield in upper sky.
        for &(ux, uy, b) in &self.stars {
            let sx = ((ux * wf) as usize).min(w.saturating_sub(1));
            let sy = ((uy * hf) as usize).min(h.saturating_sub(1));
            let off = (sy * w + sx) * 3;
            if data[off] < 65 && data[off + 1] < 50 {
                data[off] = b.saturating_sub(25);
                data[off + 1] = b.saturating_sub(12);
                data[off + 2] = b;
            }
        }

        // 2. Depth-sort 3D objects back-to-front by Z distance.
        #[derive(Clone, Copy)]
        enum Obj {
            Ring(usize),
            Hazard(usize),
            Bolt(usize),
        }
        let mut draw_list: Vec<(f32, Obj)> =
            Vec::with_capacity(self.rings.len() + self.hazards.len() + self.bolts.len());
        for (i, r) in self.rings.iter().enumerate() {
            if !r.passed && r.z > self.ship_z + NEAR_Z {
                draw_list.push((r.z - self.ship_z, Obj::Ring(i)));
            }
        }
        for (i, hz) in self.hazards.iter().enumerate() {
            if hz.active && !hz.passed && hz.z > self.ship_z + NEAR_Z {
                draw_list.push((hz.z - self.ship_z, Obj::Hazard(i)));
            }
        }
        for (i, b) in self.bolts.iter().enumerate() {
            if b.z > self.ship_z + NEAR_Z {
                draw_list.push((b.z - self.ship_z, Obj::Bolt(i)));
            }
        }
        draw_list.sort_by(|a, b| b.0.total_cmp(&a.0));

        for &(_, obj) in &draw_list {
            match obj {
                Obj::Ring(idx) => {
                    let r = &self.rings[idx];
                    let Some((sx, sy, dz)) = self.project(r.x, r.y, r.z) else {
                        continue;
                    };
                    let outer_r = ring_outer_radius(r.r, focal, dz, wf, hf);
                    let inner_r = outer_r * 0.72;
                    let fog = 1.0 / (1.0 + dz * dz * 0.0018);
                    let ring_col = lerp_rgb(fog_col, RING_RGB, fog);
                    let rim_col = lerp_rgb(fog_col, [250, 240, 125], fog);
                    let x0 = ((sx - outer_r - 1.0).floor() as isize).max(0) as usize;
                    let x1 = ((sx + outer_r + 1.0).ceil() as isize).min(w as isize).max(0) as usize;
                    let y0 = ((sy - outer_r - 1.0).floor() as isize).max(0) as usize;
                    let y1 = ((sy + outer_r + 1.0).ceil() as isize).min(h as isize).max(0) as usize;
                    let outer2 = outer_r * outer_r;
                    let inner2 = inner_r * inner_r;
                    let mid2 = (outer_r * 0.86) * (outer_r * 0.86);
                    for py in y0..y1 {
                        let dy = py as f32 + 0.5 - sy;
                        for px in x0..x1 {
                            let dx = px as f32 + 0.5 - sx;
                            let d2 = dx * dx + dy * dy;
                            if d2 <= outer2 && d2 >= inner2 {
                                let col = if d2 >= mid2 { rim_col } else { ring_col };
                                let off = (py * w + px) * 3;
                                data[off] = col[0];
                                data[off + 1] = col[1];
                                data[off + 2] = col[2];
                            }
                        }
                    }
                }
                Obj::Hazard(idx) => {
                    let hz = &self.hazards[idx];
                    match hz.kind {
                        HazardKind::Pillar => {
                            let Some((bx, by, dz)) = self.project(hz.x, 0.0, hz.z) else {
                                continue;
                            };
                            let Some((tx, ty, _)) = self.project(hz.x, hz.y, hz.z) else {
                                continue;
                            };
                            let hw = pillar_half_width(hz.r, focal, dz);
                            let fog = 1.0 / (1.0 + dz * dz * 0.0020);
                            let col_a = lerp_rgb(fog_col, PILLAR_RGB, fog);
                            let col_b = lerp_rgb(fog_col, [120, 36, 32], fog);
                            let col_hi = lerp_rgb(fog_col, [252, 200, 75], fog);
                            let y_top = ty.min(by);
                            let y_bot = ty.max(by);
                            let y0 = (y_top.floor() as isize).max(0) as usize;
                            let y1 = (y_bot.ceil() as isize).min(h as isize).max(0) as usize;
                            let span_y = (y_bot - y_top).max(1.0);
                            for py in y0..y1 {
                                let t = ((py as f32 + 0.5 - y_top) / span_y).clamp(0.0, 1.0);
                                let cx_row = tx + (bx - tx) * t;
                                let x0 = ((cx_row - hw).floor() as isize).max(0) as usize;
                                let x1 = ((cx_row + hw).ceil() as isize).min(w as isize).max(0) as usize;
                                let stripe = ((t * 6.0).floor() as i32) & 1 == 0;
                                for px in x0..x1 {
                                    let u = ((px as f32 + 0.5 - (cx_row - hw)) / (2.0 * hw)).clamp(0.0, 1.0);
                                    let col = if u < 0.14 || u > 0.86 {
                                        col_b
                                    } else if t < 0.12 {
                                        col_hi
                                    } else if stripe {
                                        col_a
                                    } else {
                                        col_b
                                    };
                                    let off = (py * w + px) * 3;
                                    data[off] = col[0];
                                    data[off + 1] = col[1];
                                    data[off + 2] = col[2];
                                }
                            }
                        }
                        HazardKind::Asteroid => {
                            let Some((sx, sy, dz)) = self.project(hz.x, hz.y, hz.z) else {
                                continue;
                            };
                            let rad = asteroid_radius(hz.r, focal, dz, wf, hf);
                            let fog = 1.0 / (1.0 + dz * dz * 0.0020);
                            let body = lerp_rgb(fog_col, ASTEROID_RGB, fog);
                            let shade = lerp_rgb(fog_col, [145, 76, 30], fog);
                            let core = lerp_rgb(fog_col, [255, 75, 55], fog);
                            let x0 = ((sx - rad).floor() as isize).max(0) as usize;
                            let x1 = ((sx + rad).ceil() as isize).min(w as isize).max(0) as usize;
                            let y0 = ((sy - rad).floor() as isize).max(0) as usize;
                            let y1 = ((sy + rad).ceil() as isize).min(h as isize).max(0) as usize;
                            for py in y0..y1 {
                                let dy = (py as f32 + 0.5 - sy) / rad;
                                for px in x0..x1 {
                                    let dx = (px as f32 + 0.5 - sx) / rad;
                                    // Octahedral diamond silhouette for crisp 3D asteroid/drone look.
                                    let oct = dx.abs() + dy.abs();
                                    let r2 = dx * dx + dy * dy;
                                    if oct <= 1.24 && r2 <= 1.0 {
                                        let col = if r2 < 0.16 {
                                            core
                                        } else if dx + dy > 0.25 {
                                            shade
                                        } else {
                                            body
                                        };
                                        let off = (py * w + px) * 3;
                                        data[off] = col[0];
                                        data[off + 1] = col[1];
                                        data[off + 2] = col[2];
                                    }
                                }
                            }
                        }
                    }
                }
                Obj::Bolt(idx) => {
                    let b = &self.bolts[idx];
                    let Some((sx, sy, dz)) = self.project(b.x, b.y, b.z) else {
                        continue;
                    };
                    let rad = bolt_radius(focal, dz);
                    let x0 = ((sx - rad).floor() as isize).max(0) as usize;
                    let x1 = ((sx + rad).ceil() as isize).min(w as isize).max(0) as usize;
                    let y0 = ((sy - rad).floor() as isize).max(0) as usize;
                    let y1 = ((sy + rad).ceil() as isize).min(h as isize).max(0) as usize;
                    fill_rect(&mut data, [w, h], [x0, y0, x1, y1], BOLT_RGB);
                }
            }
        }

        // 3. First-person targeting reticle + subtle cockpit wing tips + HUD.
        let dims = [w, h];
        let (cxi, cyi) = (w / 2, h / 2);
        let ret_r = (w.min(h) / 14).max(3);
        let ret_col = if self.ring_flash > 0 { [120, 255, 210] } else { PLAYER_RGB };
        fill_rect(
            &mut data,
            dims,
            [cxi.saturating_sub(ret_r), cyi, cxi.saturating_sub(ret_r / 2), cyi + 1],
            ret_col,
        );
        fill_rect(&mut data, dims, [cxi + (ret_r / 2).max(1), cyi, cxi + ret_r + 1, cyi + 1], ret_col);
        fill_rect(
            &mut data,
            dims,
            [cxi, cyi.saturating_sub(ret_r), cxi + 1, cyi.saturating_sub(ret_r / 2)],
            ret_col,
        );
        fill_rect(&mut data, dims, [cxi, cyi + (ret_r / 2).max(1), cxi + 1, cyi + ret_r + 1], ret_col);

        // Cockpit nose/wing struts at bottom corners (banked subtly with roll).
        let (strut_w, strut_h) = ((w / 6).max(4), (h / 10).max(3));
        let bank_px = (self.roll * hf * 0.10).round() as isize;
        let ly = (h as isize - strut_h as isize + bank_px).clamp(0, h as isize) as usize;
        let ry = (h as isize - strut_h as isize - bank_px).clamp(0, h as isize) as usize;
        fill_rect(&mut data, dims, [0, ly, strut_w, h], [32, 40, 56]);
        fill_rect(&mut data, dims, [w.saturating_sub(strut_w), ry, w, h], [32, 40, 56]);
        if self.muzzle_flash > 0 {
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

        // Top HUD: shield pips + score progress bar.
        let (hud_h, pad) = ((h / 16).max(3), (w / 32).max(2));
        fill_rect(&mut data, dims, [0, 0, w, hud_h + 2], [10, 12, 22]);
        let pip_w = (w / 14).max(3);
        for i in 0..self.shields as usize {
            let x0 = pad + i * (pip_w + 2);
            fill_rect(&mut data, dims, [x0, 1, x0 + pip_w, hud_h], PLAYER_RGB);
        }
        let bar_x0 = w / 3;
        let bar_w = w.saturating_sub(bar_x0 + pad);
        if bar_w >= 4 {
            fill_rect(&mut data, dims, [bar_x0, 1, bar_x0 + bar_w, hud_h], [28, 34, 48]);
            let fill = (bar_w as f32 * (self.score.max(0.0) / 14.0).clamp(0.0, 1.0)).round() as usize;
            fill_rect(&mut data, dims, [bar_x0, 1, bar_x0 + fill, hud_h], RING_RGB);
        }

        if self.hit_flash > 0 {
            let b = (w.min(h) / 24).max(1);
            fill_rect(&mut data, dims, [0, hud_h + 2, b, h], [235, 55, 55]);
            fill_rect(&mut data, dims, [w.saturating_sub(b), hud_h + 2, w, h], [235, 55, 55]);
        }

        Image { width: w as u32, height: h as u32, data }
    }

    pub(super) fn compute_render_boxes(&self) -> Vec<FrameBox> {
        let res = self.cfg.resolution;
        let classes = env_entity_classes("flight3d").unwrap_or(&[]);
        if res[0] == 0 || res[1] == 0 || classes.is_empty() {
            return Vec::new();
        }
        let (w, h) = (res[0] as usize, res[1] as usize);
        let (wf, hf) = (res[0] as f32, res[1] as f32);
        let hud_cutoff = ((h / 16).max(3) + 2).min(h);
        let focal = self.focal();
        let class_id = |name: &str| classes.iter().position(|&c| c == name).map(|i| i as u32);

        let mut boxes = Vec::with_capacity(1 + self.rings.len() + self.hazards.len() + self.bolts.len());

        // First-person targeting reticle (exact pixel bounds drawn in render_frame).
        if let Some(cid) = class_id("player") {
            let [rx0, ry0, rx1, ry1] = reticle_bounds(w, h);
            if let Some(fb) = rect_to_frame_box(cid, rx0 as f32, ry0 as f32, rx1 as f32, ry1 as f32, res) {
                boxes.push(fb);
            }
        }

        // Rings: scan exact annulus coverage (d2 <= outer2 && d2 >= inner2) below the opaque HUD strip so
        // rings whose empty hole covers the viewport emit zero phantom boxes and partial arcs are tightly boxed.
        if let Some(cid) = class_id("ring") {
            for r in &self.rings {
                if r.passed {
                    continue;
                }
                if let Some((sx, sy, dz)) = self.project(r.x, r.y, r.z) {
                    let outer_r = ring_outer_radius(r.r, focal, dz, wf, hf);
                    let inner_r = outer_r * 0.72;
                    let x0 = ((sx - outer_r - 1.0).floor() as isize).max(0) as usize;
                    let x1 = ((sx + outer_r + 1.0).ceil() as isize).min(w as isize).max(0) as usize;
                    let y0 = (((sy - outer_r - 1.0).floor() as isize).max(0) as usize).max(hud_cutoff);
                    let y1 = ((sy + outer_r + 1.0).ceil() as isize).min(h as isize).max(0) as usize;
                    let outer2 = outer_r * outer_r;
                    let inner2 = inner_r * inner_r;
                    let mut min_x = w;
                    let mut min_y = h;
                    let mut max_x = 0usize;
                    let mut max_y = 0usize;
                    let mut found = false;
                    for py in y0..y1 {
                        let dy = py as f32 + 0.5 - sy;
                        for px in x0..x1 {
                            let dx = px as f32 + 0.5 - sx;
                            let d2 = dx * dx + dy * dy;
                            if d2 <= outer2 && d2 >= inner2 {
                                if px < min_x {
                                    min_x = px;
                                }
                                if py < min_y {
                                    min_y = py;
                                }
                                if px > max_x {
                                    max_x = px;
                                }
                                if py > max_y {
                                    max_y = py;
                                }
                                found = true;
                            }
                        }
                    }
                    if found
                        && let Some(fb) = rect_to_frame_box(
                            cid,
                            min_x as f32,
                            min_y as f32,
                            (max_x + 1) as f32,
                            (max_y + 1) as f32,
                            res,
                        )
                    {
                        boxes.push(fb);
                    }
                }
            }
        }

        // Hazards: exact visible-row pillar bounds (matching banked scanlines in render_frame) and asteroid bounds.
        let pillar_cid = class_id("pillar");
        let asteroid_cid = class_id("asteroid");
        for hz in &self.hazards {
            if !hz.active || hz.passed {
                continue;
            }
            match hz.kind {
                HazardKind::Pillar => {
                    if let Some(cid) = pillar_cid
                        && let Some((bx, by, dz)) = self.project(hz.x, 0.0, hz.z)
                        && let Some((tx, ty, _)) = self.project(hz.x, hz.y, hz.z)
                    {
                        let hw = pillar_half_width(hz.r, focal, dz);
                        let y_top = ty.min(by);
                        let y_bot = ty.max(by);
                        let y0 = ((y_top.floor() as isize).max(0) as usize).max(hud_cutoff);
                        let y1 = (y_bot.ceil() as isize).min(h as isize).max(0) as usize;
                        let span_y = (y_bot - y_top).max(1.0);
                        let mut min_x = w;
                        let mut min_y = h;
                        let mut max_x = 0usize;
                        let mut max_y = 0usize;
                        let mut found = false;
                        for py in y0..y1 {
                            let t = ((py as f32 + 0.5 - y_top) / span_y).clamp(0.0, 1.0);
                            let cx_row = tx + (bx - tx) * t;
                            let rx0 = ((cx_row - hw).floor() as isize).max(0) as usize;
                            let rx1 = ((cx_row + hw).ceil() as isize).min(w as isize).max(0) as usize;
                            if rx0 < rx1 {
                                if rx0 < min_x {
                                    min_x = rx0;
                                }
                                if rx1 - 1 > max_x {
                                    max_x = rx1 - 1;
                                }
                                if py < min_y {
                                    min_y = py;
                                }
                                if py > max_y {
                                    max_y = py;
                                }
                                found = true;
                            }
                        }
                        if found
                            && let Some(fb) = rect_to_frame_box(
                                cid,
                                min_x as f32,
                                min_y as f32,
                                (max_x + 1) as f32,
                                (max_y + 1) as f32,
                                res,
                            )
                        {
                            boxes.push(fb);
                        }
                    }
                }
                HazardKind::Asteroid => {
                    if let Some(cid) = asteroid_cid
                        && let Some((sx, sy, dz)) = self.project(hz.x, hz.y, hz.z)
                    {
                        let rad = asteroid_radius(hz.r, focal, dz, wf, hf);
                        if let Some(fb) = rect_to_frame_box(cid, sx - rad, sy - rad, sx + rad, sy + rad, res)
                        {
                            boxes.push(fb);
                        }
                    }
                }
            }
        }

        // Blaster bolts: exact unclamped projection matching render_frame.
        if let Some(cid) = class_id("bolt") {
            for b in &self.bolts {
                if let Some((sx, sy, dz)) = self.project(b.x, b.y, b.z) {
                    let rad = bolt_radius(focal, dz);
                    if let Some(fb) = rect_to_frame_box(cid, sx - rad, sy - rad, sx + rad, sy + rad, res) {
                        boxes.push(fb);
                    }
                }
            }
        }

        boxes
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Bolt, Flight3dEnv, Hazard, HazardKind, Ring};
    use crate::world::boxes::env_entity_classes;
    use crate::world::env::{EnvConfig, Environment};

    #[test]
    fn offscreen_objects_are_dropped_and_pillar_spans_floor_to_top() {
        let mut env = Flight3dEnv::new(EnvConfig { resolution: [128, 128], ..Default::default() });
        env.ship_x = 0.0;
        env.ship_y = 2.6;
        env.ship_z = 0.0;
        env.roll = 0.0;
        env.pitch = 0.0;
        env.rings = vec![
            // Far to the right and close -> completely off-screen right (must be dropped, not pinned to edge).
            Ring { id: 10, x: 3.5, y: 2.6, z: 1.0, r: 0.4, passed: false, prev_screen: None },
            // Centered ring in front of camera -> visible.
            Ring { id: 11, x: 0.0, y: 2.6, z: 10.0, r: 1.3, passed: false, prev_screen: None },
        ];
        env.hazards = vec![
            // Tall pillar standing from floor y=0 to y=4.2 at z=12.
            Hazard {
                id: 20,
                kind: HazardKind::Pillar,
                x: 1.2,
                y: 4.2,
                z: 12.0,
                r: 0.62,
                active: true,
                passed: false,
                prev_screen: None,
            },
            // Off-screen left asteroid -> must be dropped.
            Hazard {
                id: 21,
                kind: HazardKind::Asteroid,
                x: -4.0,
                y: 2.6,
                z: 1.0,
                r: 0.5,
                active: true,
                passed: false,
                prev_screen: None,
            },
        ];
        env.bolts = vec![
            // Off-screen bolt -> must be dropped.
            Bolt { id: 30, x: 4.0, y: 2.6, z: 0.8, vz: 3.4, prev_screen: None },
        ];

        let classes = env_entity_classes("flight3d").unwrap();
        let ring_cid = classes.iter().position(|&c| c == "ring").unwrap() as u32;
        let pillar_cid = classes.iter().position(|&c| c == "pillar").unwrap() as u32;
        let asteroid_cid = classes.iter().position(|&c| c == "asteroid").unwrap() as u32;
        let bolt_cid = classes.iter().position(|&c| c == "bolt").unwrap() as u32;

        let boxes = env.render_boxes();
        let rings: Vec<_> = boxes.iter().filter(|b| b.class_id == ring_cid).collect();
        assert_eq!(rings.len(), 1, "off-screen ring must be dropped; got {rings:?}");
        assert!((rings[0].cx - 0.5).abs() < 0.02);

        assert!(boxes.iter().all(|b| b.class_id != asteroid_cid), "off-screen asteroid must be dropped");
        assert!(boxes.iter().all(|b| b.class_id != bolt_cid), "off-screen bolt must be dropped");

        let pillars: Vec<_> = boxes.iter().filter(|b| b.class_id == pillar_cid).collect();
        assert_eq!(pillars.len(), 1);
        // Pillar height is 4.2 vs half-width 0.62 -> height must be much larger than width!
        assert!(
            pillars[0].h > pillars[0].w * 2.5,
            "pillar box must span floor-to-top height, got {:?}",
            pillars[0]
        );
    }

    #[test]
    fn close_centered_ring_hole_emits_no_box_and_banked_pillar_clips_to_visible_rows() {
        let mut env = Flight3dEnv::new(EnvConfig { resolution: [128, 128], ..Default::default() });
        env.ship_x = 0.0;
        env.ship_y = 2.6;
        env.ship_z = 0.0;
        env.roll = 0.0;
        env.pitch = 0.0;
        // Centered ring at dz = 0.7: inner hole covers the entire 128x128 viewport so 0 rim pixels render.
        env.rings = vec![Ring { id: 1, x: 0.0, y: 2.6, z: 0.7, r: 1.30, passed: false, prev_screen: None }];
        env.hazards.clear();
        env.bolts.clear();

        let classes = env_entity_classes("flight3d").unwrap();
        let ring_cid = classes.iter().position(|&c| c == "ring").unwrap() as u32;
        let pillar_cid = classes.iter().position(|&c| c == "pillar").unwrap() as u32;

        let boxes = env.render_boxes();
        assert!(
            boxes.iter().all(|b| b.class_id != ring_cid),
            "ring whose empty hole covers the viewport must emit zero boxes, got {boxes:?}"
        );

        // Banked close pillar whose base projects well below the viewport: visible box must not be stretched
        // by off-screen base x coordinates.
        env.rings.clear();
        env.roll = 0.6;
        env.hazards = vec![Hazard {
            id: 2,
            kind: HazardKind::Pillar,
            x: 0.4,
            y: 4.5,
            z: 2.5,
            r: 0.35,
            active: true,
            passed: false,
            prev_screen: None,
        }];
        let banked_boxes = env.render_boxes();
        let pillars: Vec<_> = banked_boxes.iter().filter(|b| b.class_id == pillar_cid).collect();
        assert_eq!(pillars.len(), 1);
        let (bx, _, dz) = env.project(0.4, 0.0, 2.5).unwrap();
        let (tx, _, _) = env.project(0.4, 4.5, 2.5).unwrap();
        let hw = super::pillar_half_width(0.35, env.focal(), dz);
        let unclipped_x0 = (tx.min(bx) - hw).clamp(0.0, 128.0);
        let unclipped_x1 = (tx.max(bx) + hw).clamp(0.0, 128.0);
        let unclipped_w = (unclipped_x1 - unclipped_x0) / 128.0;
        assert!(
            pillars[0].w < unclipped_w,
            "banked clipped pillar width ({}) should be tighter than unclipped endpoint span ({unclipped_w})",
            pillars[0].w
        );
    }
}
