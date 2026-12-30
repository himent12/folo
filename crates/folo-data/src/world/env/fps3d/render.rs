//! Shared camera projection, wall Z-buffer, pixel renderer, and screen-space bounding-box projection
//! for [`Fps3dEnv`]. Both [`Fps3dEnv::render_frame`] and [`Fps3dEnv::compute_render_boxes`] use the exact
//! same camera, DDA column rays, sprite projection, and visibility test so boxes never drift from pixels.

use super::{
    AMMO_RGB, ENEMY_RGB, FOG_RGB, FOV_PLANE, Fps3dEnv, HEALTH_RGB, MAX_AMMO, MAX_HP, PROJ_RGB, PickupKind,
    SpriteKind,
};
use crate::image::Image;
use crate::synthetic::math;
use crate::synthetic::raster::{round_u8, with_avx2};
use crate::world::boxes::FrameBox;
use crate::world::env::{
    PxBounds, alloc_rgb_frame, class_id_of, draw_hud_bar_u8, fill_rect_u8 as fill_rect, fill_rgb, floor_i32,
    fog_factor, lerp_rgb_u8 as lerp_rgb, put_px_u8, px_range,
};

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
    base.map(|c| round_u8(c as f32 * k))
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

/// Pixels coloured together, so the compiler can use SIMD for the arithmetic.
const BLOCK: usize = 16;

with_avx2! {
    /// Colours one floor row, whose first pixel looks at `at` and each next one `step` further, from the
    /// `[even tile, odd tile, grid line]` palette.
    fn floor_row(row: &mut [[u8; 3]], at: [f32; 2], step: [f32; 2], palette: [[u8; 3]; 3]) = floor_row_body;
}

#[inline(always)]
fn floor_row_body(row: &mut [[u8; 3]], [mut fx, mut fy]: [f32; 2], step: [f32; 2], palette: [[u8; 3]; 3]) {
    for px in row.chunks_mut(BLOCK) {
        let (mut xs, mut ys, mut colour) = ([0.0f32; BLOCK], [0.0f32; BLOCK], [0i32; BLOCK]);
        for (x, y) in xs.iter_mut().zip(&mut ys) {
            (*x, *y) = (fx, fy);
            fx += step[0];
            fy += step[1];
        }
        for i in 0..BLOCK {
            let (tx, ty) = (floor_i32(xs[i]), floor_i32(ys[i]));
            let on_line = (xs[i] - (tx as f32) < 0.05) | (ys[i] - (ty as f32) < 0.05);
            colour[i] = if on_line { 2 } else { tx.wrapping_add(ty) & 1 };
        }
        px.iter_mut().zip(colour).for_each(|(px, c)| *px = palette[c as usize % 3]);
    }
}

/// Where a wall column shows its second shade.
#[derive(Clone, Copy)]
enum WallDetail {
    /// Less than this far from half height.
    Band(f32),
    /// In the first and third quarter.
    Stripes,
}

with_avx2! {
    /// Colours the rows of one wall column (`column` starts at its pixel of row 0) from the `[plain, detail, seam]`
    /// shades. The wall spans `line_h` pixels from `y_top`, both possibly outside the frame.
    fn wall_column(
        column: &mut [u8],
        stride: usize,
        rows: std::ops::Range<usize>,
        span: [f32; 2],
        seam: bool,
        detail: WallDetail,
        shades: [[u8; 3]; 3],
    ) = wall_column_body;
}

#[inline(always)]
fn wall_column_body(
    column: &mut [u8],
    stride: usize,
    rows: std::ops::Range<usize>,
    [y_top, line_h]: [f32; 2],
    seam: bool,
    detail: WallDetail,
    shades: [[u8; 3]; 3],
) {
    let (band, stripes) = match detail {
        WallDetail::Band(half) => (half, false),
        WallDetail::Stripes => (0.0, true),
    };
    for y0 in rows.clone().step_by(BLOCK) {
        let mut shade = [0i32; BLOCK];
        for (i, shade) in shade.iter_mut().enumerate() {
            let v = (((y0 as i32 + i as i32) as f32 - y_top) / line_h).clamp(0.0, 1.0);
            let is_detail = ((v - 0.5).abs() < band) | (stripes & (floor_i32(v * 4.0) & 1 == 0));
            *shade = if seam | (v < 0.07) | (v > 0.93) { 2 } else { i32::from(is_detail) };
        }
        for (y, shade) in (y0..rows.end).zip(shade) {
            column[y * stride..y * stride + 3].copy_from_slice(&shades[shade as usize % 3]);
        }
    }
}

impl Fps3dEnv {
    fn camera(&self) -> Camera {
        let (w, h) = self.base.res_usize();
        let (sy, cy) = math::sin_cos(self.s.yaw);
        let (dir_x, dir_y) = (cy, sy);
        let (plane_x, plane_y) = (-dir_y * FOV_PLANE, dir_x * FOV_PLANE);
        let inv_det = 1.0 / (plane_x * dir_y - dir_x * plane_y);
        Camera { w, h, horizon: h / 2, dir_x, dir_y, plane_x, plane_y, inv_det }
    }

    #[inline]
    fn cast_wall_column(&self, cam: &Camera, x: usize) -> (f32, u8, u8, f32) {
        let cam_x = 2.0 * (x as f32 + 0.5) / cam.w as f32 - 1.0;
        Self::cast_ray(self.s.px, self.s.py, cam.dir_x + cam.plane_x * cam_x, cam.dir_y + cam.plane_y * cam_x)
    }

    fn collect_projected_sprites(&self, cam: &Camera) -> Vec<ProjectedSprite> {
        let s = &self.s;
        let mut sprites: Vec<(f32, f32, f32, SpriteKind)> = Vec::with_capacity(16);
        let mut push_sp = |x: f32, y: f32, kind: SpriteKind| {
            let (dx, dy) = (x - s.px, y - s.py);
            sprites.push((dx * dx + dy * dy, x, y, kind));
        };
        s.enemies
            .iter()
            .filter(|e| e.hp > 0)
            .for_each(|e| push_sp(e.x, e.y, SpriteKind::Enemy { hp: e.hp, flash: e.flash > 0 }));
        s.projectiles.iter().for_each(|pr| push_sp(pr.x, pr.y, SpriteKind::Projectile));
        s.pickups.iter().filter(|p| p.active).for_each(|pk| {
            push_sp(
                pk.x,
                pk.y,
                if pk.kind == PickupKind::Health { SpriteKind::Health } else { SpriteKind::Ammo },
            );
        });
        sprites.sort_by(|a, b| b.0.total_cmp(&a.0));

        sprites
            .into_iter()
            .filter_map(|(_, sx_w, sy_w, kind)| {
                let (dx, dy) = (sx_w - s.px, sy_w - s.py);
                let (tx, ty) = (
                    cam.inv_det * (cam.dir_y * dx - cam.dir_x * dy),
                    cam.inv_det * (-cam.plane_y * dx + cam.plane_x * dy),
                );
                if ty <= 0.14 {
                    return None;
                }
                let screen_x = (cam.w as f32 * 0.5) * (1.0 + tx / ty);
                let (sh, sw, vs) = match kind {
                    SpriteKind::Enemy { .. } => (0.86, 0.66, 0.07),
                    SpriteKind::Projectile => (0.30, 0.30, 0.0),
                    SpriteKind::Health | SpriteKind::Ammo => (0.40, 0.42, 0.30),
                };
                let (sp_h, sp_w) = ((cam.h as f32 / ty * sh).max(2.0), (cam.h as f32 / ty * sw).max(2.0));
                let cy_s = cam.horizon as f32 + (cam.h as f32 / ty) * vs;
                let ((y0, y1), (x0, x1)) = (
                    px_range(cy_s - sp_h * 0.5, cy_s + sp_h * 0.5, cam.h),
                    px_range(screen_x - sp_w * 0.5, screen_x + sp_w * 0.5, cam.w),
                );
                (x0 < x1 && y0 < y1).then_some(ProjectedSprite {
                    kind,
                    ty,
                    screen_x,
                    cy_s,
                    sp_w,
                    sp_h,
                    x0,
                    x1,
                    y0,
                    y1,
                })
            })
            .collect()
    }

    /// Visits every opaque overlay rectangle `(rect, color)` in exact draw order (used by both
    /// [`Self::render_frame`] and [`Self::compute_render_boxes`]).
    fn for_each_overlay_rect(&self, w: usize, h: usize, mut f: impl FnMut([usize; 4], [u8; 3])) {
        let s = &self.s;
        let (cx, cy_px) = (w / 2, h / 2);
        let (gun_w, gun_h) = ((w / 7).max(6), (h / 5).max(6));
        let recoil = if s.muzzle_timer > 0 { (h / 32).max(1) } else { 0 };
        let (gx0, gy0) = (cx.saturating_sub(gun_w / 2), h.saturating_sub(gun_h) + recoil);
        if s.muzzle_timer > 0 {
            let fl = (w.min(h) / 14).max(3);
            f([cx.saturating_sub(fl), gy0.saturating_sub(fl), cx + fl, gy0 + 1], [255, 235, 115]);
            f(
                [cx.saturating_sub(fl / 2), gy0.saturating_sub(fl / 2), cx + (fl / 2).max(1), gy0],
                [255, 255, 235],
            );
            f([cx, cy_px, (cx + 1).min(w), gy0], [145, 245, 255]);
        }
        f([gx0, gy0, gx0 + gun_w, h], [42, 48, 62]);
        let rail_w = (gun_w / 4).max(2);
        f([cx.saturating_sub(rail_w / 2), gy0, cx + rail_w.div_ceil(2), h], [65, 210, 235]);

        let aim_col = if self.target_in_crosshair().is_some() { [255, 85, 55] } else { [220, 248, 255] };
        let arm = (w.min(h) / 28).max(2);
        f([cx.saturating_sub(arm), cy_px, cx + arm + 1, cy_px + 1], aim_col);
        f([cx, cy_px.saturating_sub(arm), cx + 1, cy_px + arm + 1], aim_col);

        let hud_h = (h / 16).max(3);
        f([0, 0, w, hud_h + 2], [12, 15, 24]);
        if s.damage_flash > 0 {
            let b = (w.min(h) / 24).max(1);
            f([0, hud_h + 2, b, h], [215, 45, 45]);
            f([w.saturating_sub(b), hud_h + 2, w, h], [215, 45, 45]);
        }
    }

    pub(super) fn render_frame(&self) -> Image {
        let s = &self.s;
        let cam = self.camera();
        let (w, h, horizon) = (cam.w, cam.h, cam.horizon);
        let mut data = alloc_rgb_frame(w, h, "fps3d image size overflow");

        // 1. Ceiling gradient & perspective floor casting with subtle tiled grid + depth fog.
        for y in 0..h {
            let row = &mut data[y * w * 3..(y + 1) * w * 3];
            if y < horizon {
                let t = y as f32 / horizon.max(1) as f32 * 0.85;
                fill_rgb(row, lerp_rgb([24, 30, 50], FOG_RGB, t));
            } else {
                let row_dist = (0.5 * h as f32) / ((y - horizon) as f32 + 0.5);
                let fog = fog_factor(row_dist, 0.055);
                let [grid, even, odd] =
                    [[52, 62, 82], [38, 44, 58], [31, 36, 48]].map(|base| lerp_rgb(FOG_RGB, base, fog));
                let (rlx, rly) = (cam.dir_x - cam.plane_x, cam.dir_y - cam.plane_y);
                let step_x = row_dist * (2.0 * cam.plane_x) / w as f32;
                let step_y = row_dist * (2.0 * cam.plane_y) / w as f32;
                let start = [s.px + row_dist * rlx, s.py + row_dist * rly];
                floor_row(row.as_chunks_mut::<3>().0, start, [step_x, step_y], [even, odd, grid]);
            }
        }

        // 2. DDA raycast walls column-by-column and populate Z-buffer.
        let mut z_buf = vec![1e6f32; w];
        for (x, z_slot) in z_buf.iter_mut().enumerate() {
            let (dist, wall, side, wall_u) = self.cast_wall_column(&cam, x);
            *z_slot = dist;
            let line_h = (h as f32 / dist).max(1.0);
            let y_top = horizon as f32 - line_h * 0.5;
            let (y0, y1) = px_range(y_top, horizon as f32 + line_h * 0.5, h);
            let base_col = match wall {
                2 => [178, 94, 58],
                3 => [54, 148, 134],
                _ => [78, 108, 158],
            };
            let side_shade = if side == 1 { 0.74 } else { 1.0 };
            let fog = fog_factor(dist, 0.055);
            let seam_x = wall_u < 0.06 || wall_u > 0.94;
            let mid_rib = (wall_u - 0.5).abs() < 0.035;
            // One column shows at most three shades: plain, the wall type's own detail, and seam.
            let shade = |k: f32| lerp_rgb(FOG_RGB, shade_rgb(base_col, k), fog);
            let (detail_k, detail) = match wall {
                3 => (1.28, WallDetail::Band(0.07)),
                2 => (0.78, WallDetail::Band(if mid_rib { f32::INFINITY } else { 0.0 })),
                1 => (0.92, WallDetail::Stripes),
                _ => (1.0, WallDetail::Band(0.0)),
            };
            let shades = [side_shade, side_shade * detail_k, side_shade * 0.62].map(shade);
            wall_column(&mut data[x * 3..], w * 3, y0..y1, [y_top, line_h], seam_x, detail, shades);
        }

        // 3. Z-buffered 3D billboards sorted back-to-front.
        for sp in self.collect_projected_sprites(&cam) {
            let fog = fog_factor(sp.ty, 0.045);
            for_each_visible_sprite_pixel(&sp, &z_buf, |x, y, col| {
                put_px_u8(&mut data, w, x, y, lerp_rgb(FOG_RGB, col, fog));
            });
        }

        // 4. Blaster viewmodel, muzzle flash, crosshair, HUD strip, damage borders, and HP/ammo bars.
        let dims = [w, h];
        self.for_each_overlay_rect(w, h, |rect, col| fill_rect(&mut data, dims, rect, col));
        let (hud_h, pad, bar_w) = ((h / 16).max(3), (w / 32).max(2), (w / 3).max(8));
        let hp_frac = (s.hp as f32 / MAX_HP as f32).clamp(0.0, 1.0);
        let hp_col = if hp_frac > 0.5 {
            [55, 225, 115]
        } else if hp_frac > 0.25 {
            [245, 195, 45]
        } else {
            [240, 60, 60]
        };
        draw_hud_bar_u8(&mut data, dims, [pad, 1, bar_w, hud_h], hp_frac, [36, 42, 54], hp_col);
        draw_hud_bar_u8(
            &mut data,
            dims,
            [w.saturating_sub(pad + bar_w), 1, bar_w, hud_h],
            s.ammo as f32 / MAX_AMMO as f32,
            [36, 42, 54],
            AMMO_RGB,
        );

        Image { width: w as u32, height: h as u32, data }
    }

    pub(super) fn compute_render_boxes(&self) -> Vec<FrameBox> {
        let res = self.base.cfg.resolution;
        let Some(classes) = self.base.render_box_classes("fps3d") else { return Vec::new() };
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
        self.for_each_overlay_rect(cam.w, cam.h, |rect, _| {
            let (rx0, ry0) = (rect[0].clamp(ux0, ux1), rect[1].clamp(uy0, uy1));
            let (rx1, ry1) = (rect[2].clamp(ux0, ux1), rect[3].clamp(uy0, uy1));
            if rx0 >= rx1 || ry0 >= ry1 {
                return;
            }
            for y in ry0..ry1 {
                owner[(y - uy0) * uw + (rx0 - ux0)..(y - uy0) * uw + (rx1 - ux0)].fill(u32::MAX);
            }
        });

        // 3. Accumulate final visible pixel bounding boxes per sprite from surviving pixel ownership.
        let mut bounds = vec![PxBounds::empty(); projected.len()];
        for dy in 0..uh {
            let y = uy0 + dy;
            for (dx, &own) in owner[dy * uw..(dy + 1) * uw].iter().enumerate() {
                if own != u32::MAX {
                    bounds[own as usize].include(ux0 + dx, y);
                }
            }
        }

        let mut boxes = Vec::with_capacity(projected.len());
        for (sp, b) in projected.iter().zip(&bounds) {
            if let Some(cid) = class_id_of(classes, sp.kind.class_name()) {
                b.push_to(&mut boxes, cid, res);
            }
        }
        boxes
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Enemy, Fps3dEnv, Pickup, PickupKind, is_map_open};
    use crate::world::boxes::env_entity_classes;
    use crate::world::env::{EnvConfig, Environment, class_id_of};

    fn test_env(res: u32, px: f32, py: f32) -> Fps3dEnv {
        let mut env = Fps3dEnv::new(EnvConfig { resolution: [res, res], ..Default::default() });
        (env.s.px, env.s.py, env.s.yaw) = (px, py, 0.0);
        env.s.pickups.clear();
        env.s.projectiles.clear();
        env.s.enemies.clear();
        env
    }

    fn enemy_at(id: u32, x: f32, y: f32) -> Enemy {
        Enemy { id, x, y, vx: 0.0, vy: 0.0, hp: 2, fire_cd: 99, contact_cd: 0, flash: 0, strafe_sign: 1.0 }
    }

    #[test]
    fn wall_occlusion_and_behind_camera_culling_are_exact() {
        assert!(!is_map_open(3, 3) && is_map_open(1, 3) && is_map_open(2, 3) && is_map_open(4, 3));
        let mut env = test_env(64, 1.5, 3.5);
        env.s.enemies.push(enemy_at(10, 4.5, 3.5));

        assert!(env.render_boxes().is_empty(), "enemy occluded behind wall at (3,3) must not appear");

        env.s.enemies[0].x = 2.5;
        let visible = env.render_boxes();
        assert_eq!(visible.len(), 1);
        assert!((visible[0].cx - 0.5).abs() < 0.05, "expected centered enemy box, got {:?}", visible[0]);

        env.s.yaw = std::f32::consts::PI;
        assert!(env.render_boxes().is_empty(), "enemy behind camera must not appear");
    }

    #[test]
    fn sprite_overlap_and_hud_exclusion_reflect_final_pixel_ownership() {
        let classes = env_entity_classes("fps3d").unwrap();
        let (enemy_cid, health_cid) =
            (class_id_of(classes, "enemy").unwrap(), class_id_of(classes, "health_pickup").unwrap());

        let mut env = test_env(96, 4.5, 5.5);
        env.s.enemies.push(enemy_at(1, 6.0, 5.5));
        env.s.pickups.push(Pickup { id: 2, x: 7.2, y: 5.5, kind: PickupKind::Health, active: true });

        let boxes_blocked = env.render_boxes();
        assert_eq!(boxes_blocked.len(), 1, "occluded pickup behind enemy must have no phantom box");
        assert_eq!(boxes_blocked[0].class_id, enemy_cid);

        env.s.pickups[0].y = 6.12;
        let peek_box =
            env.render_boxes().into_iter().find(|b| b.class_id == health_cid).expect("peeking pickup");
        env.s.enemies.clear();
        let full_box =
            env.render_boxes().into_iter().find(|b| b.class_id == health_cid).expect("unblocked pickup");
        assert!(
            peek_box.w < full_box.w && (peek_box.cx - peek_box.w * 0.5) > (full_box.cx - full_box.w * 0.5),
            "peeking pickup box {peek_box:?} must tightly shrink vs full {full_box:?}"
        );

        env.s.pickups.clear();
        env.s.enemies.push(enemy_at(3, 5.05, 5.5));
        let close_boxes = env.render_boxes();
        assert_eq!(close_boxes.len(), 1);
        let hud_cutoff = (96usize / 16 + 2) as f32;
        let y0_px = (close_boxes[0].cy - close_boxes[0].h * 0.5) * 96.0;
        assert!(y0_px >= hud_cutoff - 1e-4, "sprite top ({y0_px}) must exclude HUD (< {hud_cutoff})");
    }
}
