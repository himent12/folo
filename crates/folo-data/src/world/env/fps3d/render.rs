//! Shared camera projection, wall Z-buffer, pixel renderer, and screen-space bounding-box projection
//! for [`Fps3dEnv`]. Both [`Fps3dEnv::render_frame`] and [`Fps3dEnv::compute_render_boxes`] use the exact
//! same camera, DDA column rays, sprite projection, and visibility test so boxes never drift from pixels.

use super::{
    AMMO_RGB, ENEMY_RGB, FOG_RGB, FOV_PLANE, Fps3dEnv, HEALTH_RGB, MAX_AMMO, MAX_HP, PROJ_RGB, PickupKind,
    SpriteKind,
};
use crate::buffers;
use crate::image::Image;
use crate::synthetic::math;
use crate::world::boxes::{FrameBox, env_entity_classes, rect_to_frame_box};
use crate::world::env::{fill_rect_u8 as fill_rect, lerp_rgb_u8 as lerp_rgb};

struct Camera {
    w: usize,
    h: usize,
    horizon: usize,
    dir_x: f32,
    dir_y: f32,
    plane_x: f32,
    plane_y: f32,
    inv_det: f32,
}

struct ProjectedSprite {
    kind: SpriteKind,
    ty: f32,
    screen_x: f32,
    cy_s: f32,
    sp_w: f32,
    sp_h: f32,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
}

#[inline]
fn shade_rgb(base: [u8; 3], factor: f32) -> [u8; 3] {
    let k = factor.clamp(0.0, 1.35);
    [
        (base[0] as f32 * k).round().clamp(0.0, 255.0) as u8,
        (base[1] as f32 * k).round().clamp(0.0, 255.0) as u8,
        (base[2] as f32 * k).round().clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn sprite_pixel(kind: SpriteKind, ax: f32, v: f32) -> Option<[u8; 3]> {
    match kind {
        SpriteKind::Enemy { hp, flash } => {
            let in_body = (v < 0.28 && ax < 0.48)
                || ((0.26..0.76).contains(&v) && ax < 0.84)
                || (v >= 0.74 && ax > 0.14 && ax < 0.68);
            if !in_body {
                None
            } else if flash {
                Some([255, 245, 220])
            } else if (0.10..0.20).contains(&v) && ax > 0.08 && ax < 0.36 {
                Some([255, 232, 68])
            } else if (0.42..0.58).contains(&v) && ax < 0.26 {
                Some(if hp > 1 { [255, 195, 55] } else { [255, 95, 40] })
            } else if ax > 0.72 || v > 0.72 {
                Some([120, 28, 36])
            } else {
                Some(ENEMY_RGB)
            }
        }
        SpriteKind::Projectile => {
            let dy_n = (v - 0.5) * 2.0;
            let r2 = ax * ax + dy_n * dy_n;
            if r2 > 1.0 {
                None
            } else if r2 < 0.32 {
                Some([255, 235, 255])
            } else {
                Some(PROJ_RGB)
            }
        }
        SpriteKind::Health => {
            let cross = (ax < 0.22 && (0.20..0.80).contains(&v)) || ((0.40..0.60).contains(&v) && ax < 0.62);
            if cross {
                Some(HEALTH_RGB)
            } else if ax > 0.85 || v < 0.10 || v > 0.90 {
                Some([28, 72, 46])
            } else {
                Some([225, 240, 230])
            }
        }
        SpriteKind::Ammo => {
            if ax > 0.85 || v < 0.12 || v > 0.88 {
                Some([26, 62, 86])
            } else if (0.30..0.46).contains(&v) || (0.60..0.74).contains(&v) {
                Some(AMMO_RGB)
            } else {
                Some([44, 92, 128])
            }
        }
    }
}

/// Visits every unoccluded opaque pixel `(x, y, rgb)` of `sp` against the column wall `z_buf`.
#[inline]
fn for_each_visible_sprite_pixel(
    sp: &ProjectedSprite,
    z_buf: &[f32],
    mut f: impl FnMut(usize, usize, [u8; 3]),
) {
    for (x, &z_wall) in z_buf.iter().enumerate().take(sp.x1).skip(sp.x0) {
        if sp.ty >= z_wall {
            continue;
        }
        let u = ((x as f32 + 0.5 - (sp.screen_x - sp.sp_w * 0.5)) / sp.sp_w).clamp(0.0, 1.0);
        let ax = (u - 0.5).abs() * 2.0;
        for y in sp.y0..sp.y1 {
            let v = ((y as f32 + 0.5 - (sp.cy_s - sp.sp_h * 0.5)) / sp.sp_h).clamp(0.0, 1.0);
            if let Some(col) = sprite_pixel(sp.kind, ax, v) {
                f(x, y, col);
            }
        }
    }
}

impl Fps3dEnv {
    fn camera(&self) -> Camera {
        let (w, h) = (self.cfg.resolution[0] as usize, self.cfg.resolution[1] as usize);
        let (sy, cy) = math::sin_cos(self.yaw);
        let (dir_x, dir_y) = (cy, sy);
        let (plane_x, plane_y) = (-dir_y * FOV_PLANE, dir_x * FOV_PLANE);
        let inv_det = 1.0 / (plane_x * dir_y - dir_x * plane_y);
        Camera { w, h, horizon: h / 2, dir_x, dir_y, plane_x, plane_y, inv_det }
    }

    #[inline]
    fn cast_wall_column(&self, cam: &Camera, x: usize) -> (f32, u8, u8, f32) {
        let cam_x = 2.0 * (x as f32 + 0.5) / cam.w as f32 - 1.0;
        Self::cast_ray(self.px, self.py, cam.dir_x + cam.plane_x * cam_x, cam.dir_y + cam.plane_y * cam_x)
    }

    fn collect_projected_sprites(&self, cam: &Camera) -> Vec<ProjectedSprite> {
        let mut sprites: Vec<(f32, f32, f32, SpriteKind)> = Vec::with_capacity(16);
        for e in self.enemies.iter().filter(|e| e.hp > 0) {
            let (dx, dy) = (e.x - self.px, e.y - self.py);
            sprites.push((dx * dx + dy * dy, e.x, e.y, SpriteKind::Enemy { hp: e.hp, flash: e.flash > 0 }));
        }
        for pr in &self.projectiles {
            let (dx, dy) = (pr.x - self.px, pr.y - self.py);
            sprites.push((dx * dx + dy * dy, pr.x, pr.y, SpriteKind::Projectile));
        }
        for pk in self.pickups.iter().filter(|p| p.active) {
            let (dx, dy) = (pk.x - self.px, pk.y - self.py);
            let k = if pk.kind == PickupKind::Health { SpriteKind::Health } else { SpriteKind::Ammo };
            sprites.push((dx * dx + dy * dy, pk.x, pk.y, k));
        }
        sprites.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut projected = Vec::with_capacity(sprites.len());
        for &(_, sx_w, sy_w, kind) in &sprites {
            let (dx, dy) = (sx_w - self.px, sy_w - self.py);
            let tx = cam.inv_det * (cam.dir_y * dx - cam.dir_x * dy);
            let ty = cam.inv_det * (-cam.plane_y * dx + cam.plane_x * dy);
            if ty <= 0.14 {
                continue;
            }
            let screen_x = (cam.w as f32 * 0.5) * (1.0 + tx / ty);
            let (sh, sw, vs) = match kind {
                SpriteKind::Enemy { .. } => (0.86, 0.66, 0.07),
                SpriteKind::Projectile => (0.30, 0.30, 0.0),
                SpriteKind::Health | SpriteKind::Ammo => (0.40, 0.42, 0.30),
            };
            let (sp_h, sp_w) = ((cam.h as f32 / ty * sh).max(2.0), (cam.h as f32 / ty * sw).max(2.0));
            let cy_s = cam.horizon as f32 + (cam.h as f32 / ty) * vs;
            let y0 = ((cy_s - sp_h * 0.5).floor() as isize).max(0) as usize;
            let y1 = ((cy_s + sp_h * 0.5).ceil() as isize).min(cam.h as isize).max(0) as usize;
            let x0 = ((screen_x - sp_w * 0.5).floor() as isize).max(0) as usize;
            let x1 = ((screen_x + sp_w * 0.5).ceil() as isize).min(cam.w as isize).max(0) as usize;
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            projected.push(ProjectedSprite { kind, ty, screen_x, cy_s, sp_w, sp_h, x0, x1, y0, y1 });
        }
        projected
    }

    pub(super) fn render_frame(&self) -> Image {
        let cam = self.camera();
        let (w, h, horizon) = (cam.w, cam.h, cam.horizon);
        let len = w.checked_mul(h).and_then(|n| n.checked_mul(3)).expect("fps3d image size overflow");
        let mut data = buffers::scratch(len);

        // 1. Ceiling gradient & perspective floor casting with subtle tiled grid + depth fog.
        for y in 0..h {
            let row = &mut data[y * w * 3..(y + 1) * w * 3];
            if y < horizon {
                let col = lerp_rgb([24, 30, 50], FOG_RGB, y as f32 / horizon.max(1) as f32 * 0.85);
                for px in row.as_chunks_mut::<3>().0 {
                    *px = col;
                }
            } else {
                let row_dist = (0.5 * h as f32) / ((y - horizon) as f32 + 0.5);
                let fog = 1.0 / (1.0 + row_dist * row_dist * 0.055);
                let (rlx, rly) = (cam.dir_x - cam.plane_x, cam.dir_y - cam.plane_y);
                let step_x = row_dist * (2.0 * cam.plane_x) / w as f32;
                let step_y = row_dist * (2.0 * cam.plane_y) / w as f32;
                let (mut fx, mut fy) = (self.px + row_dist * rlx, self.py + row_dist * rly);
                for px in row.as_chunks_mut::<3>().0 {
                    let (tx, ty) = (fx.floor() as i32, fy.floor() as i32);
                    let base = if (fx - tx as f32) < 0.05 || (fy - ty as f32) < 0.05 {
                        [52, 62, 82]
                    } else if (tx + ty) & 1 == 0 {
                        [38, 44, 58]
                    } else {
                        [31, 36, 48]
                    };
                    *px = lerp_rgb(FOG_RGB, base, fog);
                    fx += step_x;
                    fy += step_y;
                }
            }
        }

        // 2. DDA raycast walls column-by-column and populate Z-buffer.
        let mut z_buf = vec![1e6f32; w];
        for (x, z_slot) in z_buf.iter_mut().enumerate() {
            let (dist, wall, side, wall_u) = self.cast_wall_column(&cam, x);
            *z_slot = dist;
            let line_h = (h as f32 / dist).max(1.0);
            let y_top = horizon as f32 - line_h * 0.5;
            let y0 = (y_top.floor() as isize).max(0) as usize;
            let y1 = ((horizon as f32 + line_h * 0.5).ceil() as isize).min(h as isize).max(0) as usize;
            let base_col = match wall {
                2 => [178, 94, 58],
                3 => [54, 148, 134],
                _ => [78, 108, 158],
            };
            let side_shade = if side == 1 { 0.74 } else { 1.0 };
            let fog = 1.0 / (1.0 + dist * dist * 0.055);
            let seam_x = wall_u < 0.06 || wall_u > 0.94;
            let mid_rib = (wall_u - 0.5).abs() < 0.035;
            for y in y0..y1 {
                let v = ((y as f32 - y_top) / line_h).clamp(0.0, 1.0);
                let mut k = side_shade;
                if seam_x || v < 0.07 || v > 0.93 {
                    k *= 0.62;
                } else if wall == 3 && (v - 0.5).abs() < 0.07 {
                    k *= 1.28;
                } else if wall == 2 && mid_rib {
                    k *= 0.78;
                } else if wall == 1 && ((v * 4.0).floor() as i32) & 1 == 0 {
                    k *= 0.92;
                }
                let col = lerp_rgb(FOG_RGB, shade_rgb(base_col, k), fog);
                let off = (y * w + x) * 3;
                data[off..off + 3].copy_from_slice(&col);
            }
        }

        // 3. Z-buffered 3D billboards sorted back-to-front.
        for sp in self.collect_projected_sprites(&cam) {
            let fog = 1.0 / (1.0 + sp.ty * sp.ty * 0.045);
            for_each_visible_sprite_pixel(&sp, &z_buf, |x, y, col| {
                let off = (y * w + x) * 3;
                data[off..off + 3].copy_from_slice(&lerp_rgb(FOG_RGB, col, fog));
            });
        }

        // 4. Blaster viewmodel, muzzle flash, crosshair, and minimal top HUD.
        let dims = [w, h];
        let (cx, cy_px) = (w / 2, h / 2);
        let (gun_w, gun_h) = ((w / 7).max(6), (h / 5).max(6));
        let recoil = if self.muzzle_timer > 0 { (h / 32).max(1) } else { 0 };
        let (gx0, gy0) = (cx.saturating_sub(gun_w / 2), h.saturating_sub(gun_h) + recoil);
        if self.muzzle_timer > 0 {
            let fl = (w.min(h) / 14).max(3);
            fill_rect(
                &mut data,
                dims,
                [cx.saturating_sub(fl), gy0.saturating_sub(fl), cx + fl, gy0 + 1],
                [255, 235, 115],
            );
            fill_rect(
                &mut data,
                dims,
                [cx.saturating_sub(fl / 2), gy0.saturating_sub(fl / 2), cx + (fl / 2).max(1), gy0],
                [255, 255, 235],
            );
            fill_rect(&mut data, dims, [cx, cy_px, (cx + 1).min(w), gy0], [145, 245, 255]);
        }
        fill_rect(&mut data, dims, [gx0, gy0, gx0 + gun_w, h], [42, 48, 62]);
        let rail_w = (gun_w / 4).max(2);
        fill_rect(
            &mut data,
            dims,
            [cx.saturating_sub(rail_w / 2), gy0, cx + rail_w.div_ceil(2), h],
            [65, 210, 235],
        );

        let aim_col = if self.target_in_crosshair().is_some() { [255, 85, 55] } else { [220, 248, 255] };
        let arm = (w.min(h) / 28).max(2);
        fill_rect(&mut data, dims, [cx.saturating_sub(arm), cy_px, cx + arm + 1, cy_px + 1], aim_col);
        fill_rect(&mut data, dims, [cx, cy_px.saturating_sub(arm), cx + 1, cy_px + arm + 1], aim_col);

        let (hud_h, pad, bar_w) = ((h / 16).max(3), (w / 32).max(2), (w / 3).max(8));
        fill_rect(&mut data, dims, [0, 0, w, hud_h + 2], [12, 15, 24]);
        let hp_frac = (self.hp as f32 / MAX_HP as f32).clamp(0.0, 1.0);
        let hp_col = if hp_frac > 0.5 {
            [55, 225, 115]
        } else if hp_frac > 0.25 {
            [245, 195, 45]
        } else {
            [240, 60, 60]
        };
        fill_rect(&mut data, dims, [pad, 1, pad + bar_w, hud_h], [36, 42, 54]);
        fill_rect(&mut data, dims, [pad, 1, pad + (bar_w as f32 * hp_frac).round() as usize, hud_h], hp_col);
        let ammo_x0 = w.saturating_sub(pad + bar_w);
        let ammo_fill =
            (bar_w as f32 * (self.ammo as f32 / MAX_AMMO as f32).clamp(0.0, 1.0)).round() as usize;
        fill_rect(&mut data, dims, [ammo_x0, 1, ammo_x0 + bar_w, hud_h], [36, 42, 54]);
        fill_rect(&mut data, dims, [ammo_x0, 1, ammo_x0 + ammo_fill, hud_h], AMMO_RGB);
        if self.damage_flash > 0 {
            let b = (w.min(h) / 24).max(1);
            fill_rect(&mut data, dims, [0, hud_h + 2, b, h], [215, 45, 45]);
            fill_rect(&mut data, dims, [w.saturating_sub(b), hud_h + 2, w, h], [215, 45, 45]);
        }

        Image { width: w as u32, height: h as u32, data }
    }

    /// Visits every opaque overlay rectangle (HUD, viewmodel, muzzle flash, crosshair, damage borders)
    /// drawn on top of 3D sprites in [`Self::render_frame`].
    fn for_each_overlay_rect(&self, w: usize, h: usize, mut f: impl FnMut([usize; 4])) {
        let (cx, cy_px) = (w / 2, h / 2);
        let (gun_w, gun_h) = ((w / 7).max(6), (h / 5).max(6));
        let recoil = if self.muzzle_timer > 0 { (h / 32).max(1) } else { 0 };
        let (gx0, gy0) = (cx.saturating_sub(gun_w / 2), h.saturating_sub(gun_h) + recoil);
        if self.muzzle_timer > 0 {
            let fl = (w.min(h) / 14).max(3);
            f([cx.saturating_sub(fl), gy0.saturating_sub(fl), cx + fl, gy0 + 1]);
            f([cx.saturating_sub(fl / 2), gy0.saturating_sub(fl / 2), cx + (fl / 2).max(1), gy0]);
            f([cx, cy_px, (cx + 1).min(w), gy0]);
        }
        f([gx0, gy0, gx0 + gun_w, h]);

        let arm = (w.min(h) / 28).max(2);
        f([cx.saturating_sub(arm), cy_px, cx + arm + 1, cy_px + 1]);
        f([cx, cy_px.saturating_sub(arm), cx + 1, cy_px + arm + 1]);

        let hud_h = (h / 16).max(3);
        f([0, 0, w, hud_h + 2]);
        if self.damage_flash > 0 {
            let b = (w.min(h) / 24).max(1);
            f([0, hud_h + 2, b, h]);
            f([w.saturating_sub(b), hud_h + 2, w, h]);
        }
    }

    pub(super) fn compute_render_boxes(&self) -> Vec<FrameBox> {
        let res = self.cfg.resolution;
        let classes = env_entity_classes("fps3d").unwrap_or(&[]);
        if res[0] == 0 || res[1] == 0 || classes.is_empty() {
            return Vec::new();
        }
        let cam = self.camera();
        let projected = self.collect_projected_sprites(&cam);
        if projected.is_empty() {
            return Vec::new();
        }
        let mut z_buf = vec![1e6f32; cam.w];
        for (x, z_slot) in z_buf.iter_mut().enumerate() {
            *z_slot = self.cast_wall_column(&cam, x).0;
        }

        // Compute the tight union screen rect of all projected sprites to bound the ownership buffer.
        let (mut ux0, mut uy0) = (usize::MAX, usize::MAX);
        let (mut ux1, mut uy1) = (0usize, 0usize);
        for sp in &projected {
            ux0 = ux0.min(sp.x0);
            uy0 = uy0.min(sp.y0);
            ux1 = ux1.max(sp.x1);
            uy1 = uy1.max(sp.y1);
        }
        if ux0 >= ux1 || uy0 >= uy1 {
            return Vec::new();
        }
        let (uw, uh) = (ux1 - ux0, uy1 - uy0);
        let mut owner = vec![u32::MAX; uw * uh];

        // 1. Paint sprite pixel ownership in exact back-to-front renderer draw order (nearer overwrites farther).
        for (idx, sp) in projected.iter().enumerate() {
            let tag = idx as u32;
            for_each_visible_sprite_pixel(sp, &z_buf, |x, y, _| {
                owner[(y - uy0) * uw + (x - ux0)] = tag;
            });
        }

        // 2. Clear opaque HUD/viewmodel/crosshair/overlay regions drawn over sprites in render_frame.
        self.for_each_overlay_rect(cam.w, cam.h, |rect| {
            let rx0 = rect[0].clamp(ux0, ux1);
            let ry0 = rect[1].clamp(uy0, uy1);
            let rx1 = rect[2].clamp(ux0, ux1);
            let ry1 = rect[3].clamp(uy0, uy1);
            if rx0 >= rx1 || ry0 >= ry1 {
                return;
            }
            for y in ry0..ry1 {
                let row = &mut owner[(y - uy0) * uw + (rx0 - ux0)..(y - uy0) * uw + (rx1 - ux0)];
                row.fill(u32::MAX);
            }
        });

        // 3. Accumulate final visible pixel bounding boxes per sprite from surviving pixel ownership.
        let mut bounds = vec![(usize::MAX, usize::MAX, 0usize, 0usize); projected.len()];
        for dy in 0..uh {
            let y = uy0 + dy;
            let row = &owner[dy * uw..(dy + 1) * uw];
            for (dx, &own) in row.iter().enumerate() {
                if own != u32::MAX {
                    let x = ux0 + dx;
                    let b = &mut bounds[own as usize];
                    if x < b.0 {
                        b.0 = x;
                    }
                    if y < b.1 {
                        b.1 = y;
                    }
                    if x > b.2 {
                        b.2 = x;
                    }
                    if y > b.3 {
                        b.3 = y;
                    }
                }
            }
        }

        let mut boxes = Vec::with_capacity(projected.len());
        for (sp, &(min_x, min_y, max_x, max_y)) in projected.iter().zip(&bounds) {
            if min_x > max_x || min_y > max_y {
                continue;
            }
            let Some(cid) = classes.iter().position(|&c| c == sp.kind.class_name()).map(|i| i as u32) else {
                continue;
            };
            if let Some(fb) = rect_to_frame_box(
                cid,
                min_x as f32,
                min_y as f32,
                (max_x + 1) as f32,
                (max_y + 1) as f32,
                res,
            ) {
                boxes.push(fb);
            }
        }
        boxes
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Enemy, Fps3dEnv, is_map_open};
    use crate::world::env::{EnvConfig, Environment};

    #[test]
    fn wall_occlusion_and_behind_camera_culling_are_exact() {
        // MAP_GRID[3][3] is a solid wall (value 2); cells (1,3), (2,3), and (4,3) are open.
        assert!(!is_map_open(3, 3));
        assert!(is_map_open(1, 3) && is_map_open(2, 3) && is_map_open(4, 3));

        let mut env = Fps3dEnv::new(EnvConfig { resolution: [64, 64], ..Default::default() });
        env.px = 1.5;
        env.py = 3.5;
        env.yaw = 0.0; // looking directly east (+x) toward wall at (3, 3)
        env.pickups.clear();
        env.projectiles.clear();
        env.enemies = vec![Enemy {
            id: 10,
            x: 4.5,
            y: 3.5,
            vx: 0.0,
            vy: 0.0,
            hp: 2,
            fire_cd: 99,
            contact_cd: 0,
            flash: 0,
            strafe_sign: 1.0,
        }];

        // Enemy directly behind solid wall at (3, 3) must produce zero screen-space boxes.
        assert!(
            env.render_boxes().is_empty(),
            "enemy occluded behind wall at (3,3) must not appear in render_boxes"
        );

        // Move the same enemy in front of the wall at (2.5, 3.5) -> must emit exactly 1 centered box.
        env.enemies[0].x = 2.5;
        let visible = env.render_boxes();
        assert_eq!(visible.len(), 1, "unoccluded enemy in front of wall must emit 1 box");
        assert!((visible[0].cx - 0.5).abs() < 0.05, "expected centered enemy box, got {:?}", visible[0]);

        // Turn 180 degrees away (west, yaw = PI) -> enemy is behind camera, must emit 0 boxes.
        env.yaw = std::f32::consts::PI;
        assert!(env.render_boxes().is_empty(), "enemy behind camera must not appear in render_boxes");
    }

    #[test]
    fn sprite_overlap_and_hud_exclusion_reflect_final_pixel_ownership() {
        use super::super::{Pickup, PickupKind};
        use crate::world::boxes::env_entity_classes;

        let classes = env_entity_classes("fps3d").unwrap();
        let enemy_cid = classes.iter().position(|&c| c == "enemy").unwrap() as u32;
        let health_cid = classes.iter().position(|&c| c == "health_pickup").unwrap() as u32;

        // Open central room around rows y=5..6 (cells x=2..9 are open in MAP_GRID).
        let mut env = Fps3dEnv::new(EnvConfig { resolution: [96, 96], ..Default::default() });
        env.px = 4.5;
        env.py = 5.5;
        env.yaw = 0.0; // looking directly east (+x)
        env.projectiles.clear();
        env.pickups.clear();

        // 1. Place a nearer enemy at x=6.0 directly blocking a smaller health pickup behind it at x=7.2.
        env.enemies = vec![Enemy {
            id: 1,
            x: 6.0,
            y: 5.5,
            vx: 0.0,
            vy: 0.0,
            hp: 2,
            fire_cd: 99,
            contact_cd: 0,
            flash: 0,
            strafe_sign: 1.0,
        }];
        env.pickups = vec![Pickup { id: 2, x: 7.2, y: 5.5, kind: PickupKind::Health, active: true }];

        let boxes_blocked = env.render_boxes();
        assert_eq!(
            boxes_blocked.len(),
            1,
            "completely occluded pickup behind enemy must have no phantom box"
        );
        assert_eq!(boxes_blocked[0].class_id, enemy_cid);

        // 2. Shift the health pickup slightly right (y=6.12) so its right edge peeks out beside the nearer enemy.
        env.pickups[0].y = 6.12;
        let boxes_partial = env.render_boxes();
        let peek_box = boxes_partial
            .iter()
            .find(|b| b.class_id == health_cid)
            .expect("partially peeking pickup must emit a box");
        // Now remove the blocking enemy and verify the unoccluded pickup box is wider and extends further left!
        env.enemies.clear();
        let boxes_unblocked = env.render_boxes();
        let full_box = boxes_unblocked
            .iter()
            .find(|b| b.class_id == health_cid)
            .expect("unblocked pickup must emit a box");
        assert!(
            peek_box.w < full_box.w && (peek_box.cx - peek_box.w * 0.5) > (full_box.cx - full_box.w * 0.5),
            "partially occluded pickup box {peek_box:?} must tightly shrink to its visible peeking pixels vs full {full_box:?}"
        );

        // 3. Verify HUD exclusion: a close enemy whose sprite extends up into y < hud_h + 2 has y0 >= hud_h + 2.
        env.pickups.clear();
        env.enemies = vec![Enemy {
            id: 3,
            x: 5.05,
            y: 5.5,
            vx: 0.0,
            vy: 0.0,
            hp: 2,
            fire_cd: 99,
            contact_cd: 0,
            flash: 0,
            strafe_sign: 1.0,
        }];
        let close_boxes = env.render_boxes();
        assert_eq!(close_boxes.len(), 1);
        let hud_cutoff = (96usize / 16 + 2) as f32;
        let y0_px = (close_boxes[0].cy - close_boxes[0].h * 0.5) * 96.0;
        assert!(
            y0_px >= hud_cutoff - 1e-4,
            "close sprite box top ({y0_px}) must exclude top HUD band (< {hud_cutoff})"
        );
    }
}
