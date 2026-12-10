//! Isometric rasterizer, PoE2 HUD overlays, entity telemetry, and exact bounding boxes for
//! [`Poe2BossArenaEnv`].

use folo_data::Image;
use folo_data::world::boxes::FrameBox;
use folo_data::world::{EntityState, StepInfo};

use super::{ARENA_HALF, Poe2BossArenaEnv, SKILL_BURST_RANGE};
use crate::CLASS_NAMES;

impl Poe2BossArenaEnv {
    pub(super) fn render_frame(&self) -> Image {
        let [w_u32, h_u32] = self.cfg.resolution;
        let (w, h) = (w_u32 as usize, h_u32 as usize);
        let (wf, hf) = (w as f32, h as f32);
        let mut buf = vec![0u8; w * h * 3];

        // 1. Center-tracked dark gothic isometric stone arena floor.
        let scale = 0.42f32;
        for py in 0..h {
            let ny = py as f32 / hf;
            let wy = self.hero_y + (ny - 0.46) / (scale * 0.88);
            for px in 0..w {
                let nx = px as f32 / wf;
                let wx = self.hero_x + (nx - 0.50) / scale;
                let rgb = if wx.abs() > ARENA_HALF || wy.abs() > ARENA_HALF {
                    // Obsidian chasm border outside arena walls.
                    [10u8, 9, 14]
                } else {
                    // Isometric diamond stone tiles.
                    let iu = ((wx + wy) * 3.2).floor() as i32;
                    let iv = ((wx - wy) * 3.2).floor() as i32;
                    let dark = ((iu + iv) & 1) == 0;
                    let edge = (wx.abs() > ARENA_HALF - 0.08) || (wy.abs() > ARENA_HALF - 0.08);
                    if edge {
                        [58, 48, 44]
                    } else if dark {
                        [24, 22, 29]
                    } else {
                        [32, 29, 38]
                    }
                };
                let idx = (py * w + px) * 3;
                buf[idx] = rgb[0];
                buf[idx + 1] = rgb[1];
                buf[idx + 2] = rgb[2];
            }
        }

        // 2. Render AoE Hazards (glowing expanding telegraph rings + fiery detonation!).
        for hz in &self.hazards {
            let (sx, sy) = self.world_to_norm(hz.x, hz.y);
            let rx = hz.radius * scale * wf;
            let ry = hz.radius * scale * 0.88 * hf;
            let prog = (hz.age as f32 / hz.detonate_tick.max(1) as f32).clamp(0.15, 1.0);
            let fill_col = if hz.detonated { [255, 110, 30] } else { [215, 42, 42] };
            let alpha = if hz.detonated { 0.85 } else { 0.22 + 0.30 * prog };
            draw_ellipse_blend(&mut buf, w, h, sx * wf, sy * hf, rx * prog, ry * prog, fill_col, alpha);
            draw_ellipse_ring(&mut buf, w, h, sx * wf, sy * hf, rx, ry, [255, 80, 45], 2.2);
        }

        // 3. Render Loot Drops (golden/teal currency plates).
        for lt in &self.loot {
            let (sx, sy) = self.world_to_norm(lt.x, lt.y);
            let cx = sx * wf;
            let cy = sy * hf;
            let rw = (0.048 * wf).max(4.0);
            let rh = (0.022 * hf).max(3.0);
            let bg = if lt.tier >= 2 { [245, 200, 52] } else { [220, 175, 78] };
            let border = [255, 248, 210];
            draw_rect(&mut buf, w, h, cx - rw, cy - rh, cx + rw, cy + rh, border);
            draw_rect(&mut buf, w, h, cx - rw + 1.5, cy - rh + 1.5, cx + rw - 1.5, cy + rh - 1.5, bg);
        }

        // 4. Render Enemies (Boss + melee adds with overhead crimson HP bars).
        for e in &self.enemies {
            let (sx, sy) = self.world_to_norm(e.x, e.y);
            let cx = sx * wf;
            let cy = sy * hf;
            let r = e.radius * scale * wf;
            let body = if e.is_boss {
                if e.stagger_ticks > 0 { [230, 155, 55] } else { [185, 36, 56] }
            } else {
                [150, 72, 165]
            };
            let core = if e.is_boss { [250, 210, 130] } else { [225, 160, 240] };
            draw_disc(&mut buf, w, h, cx, cy, r, body);
            draw_disc(&mut buf, w, h, cx, cy - r * 0.2, r * 0.45, core);
            // Overhead enemy health bar.
            let bw = r * 2.0;
            let bh = (0.016 * hf).max(2.0);
            let frac = (e.hp / e.max_hp).clamp(0.0, 1.0);
            draw_rect(
                &mut buf,
                w,
                h,
                cx - bw * 0.5,
                cy - r - bh - 3.0,
                cx + bw * 0.5,
                cy - r - 3.0,
                [28, 12, 14],
            );
            draw_rect(
                &mut buf,
                w,
                h,
                cx - bw * 0.5,
                cy - r - bh - 3.0,
                cx - bw * 0.5 + bw * frac,
                cy - r - 3.0,
                [235, 38, 42],
            );
        }

        // 5. Render Projectiles (glowing cyan/violet bolts).
        for pr in &self.projectiles {
            let (sx, sy) = self.world_to_norm(pr.x, pr.y);
            let r = (pr.radius * scale * wf).max(2.5);
            draw_disc(&mut buf, w, h, sx * wf, sy * hf, r * 1.45, [130, 65, 245]);
            draw_disc(&mut buf, w, h, sx * wf, sy * hf, r * 0.85, [160, 245, 255]);
        }

        // 6. Render Hero at screen center (0.50, 0.46) with visual skill/dodge/flask/hurt cues.
        let hx_px = 0.50 * wf;
        let hy_px = 0.46 * hf;
        let hr = (0.044 * wf).max(4.0);
        if self.burst_flash > 0 {
            let br = SKILL_BURST_RANGE * scale * wf * 0.65;
            draw_ellipse_blend(&mut buf, w, h, hx_px, hy_px, br, br * 0.88, [80, 185, 255], 0.35);
            draw_ellipse_ring(&mut buf, w, h, hx_px, hy_px, br, br * 0.88, [165, 235, 255], 2.0);
        }
        if self.flask_flash > 0 {
            draw_ellipse_ring(&mut buf, w, h, hx_px, hy_px, hr * 2.1, hr * 1.9, [65, 245, 130], 2.5);
        }
        let hero_col = if self.iframe_ticks > 0 {
            [90, 235, 245] // cyan dodge roll i-frame glow
        } else if self.hurt_flash > 0 {
            [255, 95, 95] // hit flash
        } else {
            [235, 205, 135] // golden-armored exile
        };
        draw_disc(&mut buf, w, h, hx_px, hy_px, hr, hero_col);
        draw_disc(
            &mut buf,
            w,
            h,
            hx_px + self.hero_dir[0] * hr * 0.55,
            hy_px + self.hero_dir[1] * hr * 0.55,
            hr * 0.36,
            [255, 250, 230],
        );
        if self.attack_flash > 0 {
            draw_disc(
                &mut buf,
                w,
                h,
                hx_px + self.hero_dir[0] * hr * 1.45,
                hy_px + self.hero_dir[1] * hr * 1.45,
                hr * 0.40,
                [255, 230, 120],
            );
        }

        // 7. Authentic PoE2 HUD: Top Boss Bar + Bottom-Left Red Life Orb + Bottom-Right Blue Mana Orb.
        if let Some(boss) = self.enemies.iter().find(|e| e.is_boss) {
            let bw = wf * 0.46;
            let bx0 = (wf - bw) * 0.5;
            let by0 = hf * 0.03;
            let bh = (hf * 0.032).max(4.0);
            let frac = (boss.hp / boss.max_hp).clamp(0.0, 1.0);
            draw_rect(&mut buf, w, h, bx0 - 2.0, by0 - 2.0, bx0 + bw + 2.0, by0 + bh + 2.0, [95, 82, 58]);
            draw_rect(&mut buf, w, h, bx0, by0, bx0 + bw, by0 + bh, [26, 12, 16]);
            draw_rect(&mut buf, w, h, bx0, by0, bx0 + bw * frac, by0 + bh, [215, 28, 36]);
        }

        let orb_r = (wf.min(hf) * 0.095).max(8.0);
        let orb_y = hf - orb_r - hf * 0.025;
        draw_orb(&mut buf, w, h, orb_r + wf * 0.03, orb_y, orb_r, self.hero_hp, [218, 28, 38], [95, 16, 22]);
        draw_orb(
            &mut buf,
            w,
            h,
            wf - orb_r - wf * 0.03,
            orb_y,
            orb_r,
            self.hero_mana,
            [32, 96, 232],
            [16, 30, 72],
        );

        // Flask charge pips next to Life Orb.
        for i in 0..5u32 {
            let px0 = orb_r * 2.15 + wf * 0.04 + i as f32 * (wf * 0.026);
            let py0 = hf - hf * 0.065;
            let col = if i < self.flask_charges { [220, 48, 58] } else { [42, 34, 38] };
            draw_rect(&mut buf, w, h, px0, py0, px0 + wf * 0.018, py0 + hf * 0.042, col);
        }

        Image::from_raw(w_u32, h_u32, buf).expect("valid poe2 sim frame")
    }

    pub(super) fn build_state_info(&self) -> StepInfo {
        let [w_u32, h_u32] = self.cfg.resolution;
        let (wf, hf) = (w_u32 as f32, h_u32 as f32);
        let scale = 0.42f32;
        let mut entities = Vec::new();
        entities.push(EntityState {
            id: 1,
            kind: CLASS_NAMES[0].to_string(),
            x: 0.50 * wf,
            y: 0.46 * hf,
            vx: self.hero_vx * scale * wf,
            vy: self.hero_vy * scale * 0.88 * hf,
            radius: 0.048 * wf,
            color_rgb: [235, 205, 135],
            active: true,
        });
        for e in &self.enemies {
            let (sx, sy) = self.world_to_norm(e.x, e.y);
            entities.push(EntityState {
                id: e.id,
                kind: CLASS_NAMES[1].to_string(),
                x: sx * wf,
                y: sy * hf,
                vx: e.vx * scale * wf,
                vy: e.vy * scale * 0.88 * hf,
                radius: e.radius * scale * wf,
                color_rgb: if e.is_boss { [185, 36, 56] } else { [150, 72, 165] },
                active: true,
            });
        }
        for hz in &self.hazards {
            let (sx, sy) = self.world_to_norm(hz.x, hz.y);
            entities.push(EntityState {
                id: hz.id,
                kind: CLASS_NAMES[2].to_string(),
                x: sx * wf,
                y: sy * hf,
                vx: 0.0,
                vy: 0.0,
                radius: hz.radius * scale * wf,
                color_rgb: [255, 80, 45],
                active: true,
            });
        }
        for pr in &self.projectiles {
            let (sx, sy) = self.world_to_norm(pr.x, pr.y);
            entities.push(EntityState {
                id: pr.id,
                kind: CLASS_NAMES[3].to_string(),
                x: sx * wf,
                y: sy * hf,
                vx: pr.vx * scale * wf,
                vy: pr.vy * scale * 0.88 * hf,
                radius: (pr.radius * scale * wf).max(3.5),
                color_rgb: [160, 245, 255],
                active: true,
            });
        }
        for lt in &self.loot {
            let (sx, sy) = self.world_to_norm(lt.x, lt.y);
            entities.push(EntityState {
                id: lt.id,
                kind: CLASS_NAMES[4].to_string(),
                x: sx * wf,
                y: sy * hf,
                vx: 0.0,
                vy: 0.0,
                radius: 0.048 * wf,
                color_rgb: [245, 200, 52],
                active: true,
            });
        }
        StepInfo { step: self.step_count, score: self.score, events: self.last_events, entities }
    }

    pub(super) fn build_render_boxes(&self) -> Vec<FrameBox> {
        let mut out = Vec::new();
        let scale = 0.42f32;
        let mut push = |class_id: u32, sx: f32, sy: f32, hw: f32, hh: f32| {
            let x0 = (sx - hw).clamp(0.0, 1.0);
            let y0 = (sy - hh).clamp(0.0, 1.0);
            let x1 = (sx + hw).clamp(0.0, 1.0);
            let y1 = (sy + hh).clamp(0.0, 1.0);
            if x1 - x0 >= 0.025 && y1 - y0 >= 0.025 {
                out.push(FrameBox {
                    class_id,
                    cx: 0.5 * (x0 + x1),
                    cy: 0.5 * (y0 + y1),
                    w: x1 - x0,
                    h: y1 - y0,
                });
            }
        };
        // 0: player
        push(0, 0.50, 0.46, 0.055, 0.062);
        // 1: enemy
        for e in &self.enemies {
            let (sx, sy) = self.world_to_norm(e.x, e.y);
            let r = e.radius * scale;
            push(1, sx, sy, r * 1.15, r * 1.15);
        }
        // 2: aoe_hazard
        for hz in &self.hazards {
            let (sx, sy) = self.world_to_norm(hz.x, hz.y);
            let rx = hz.radius * scale;
            let ry = rx * 0.88;
            push(2, sx, sy, rx, ry);
        }
        // 3: projectile
        for pr in &self.projectiles {
            let (sx, sy) = self.world_to_norm(pr.x, pr.y);
            let r = (pr.radius * scale * 1.4).max(0.024);
            push(3, sx, sy, r, r);
        }
        // 4: loot
        for lt in &self.loot {
            let (sx, sy) = self.world_to_norm(lt.x, lt.y);
            push(4, sx, sy, 0.052, 0.028);
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_rect(buf: &mut [u8], w: usize, h: usize, x0: f32, y0: f32, x1: f32, y1: f32, rgb: [u8; 3]) {
    let ix0 = (x0.floor() as isize).clamp(0, w as isize) as usize;
    let iy0 = (y0.floor() as isize).clamp(0, h as isize) as usize;
    let ix1 = (x1.ceil() as isize).clamp(0, w as isize) as usize;
    let iy1 = (y1.ceil() as isize).clamp(0, h as isize) as usize;
    for y in iy0..iy1 {
        for x in ix0..ix1 {
            let idx = (y * w + x) * 3;
            buf[idx] = rgb[0];
            buf[idx + 1] = rgb[1];
            buf[idx + 2] = rgb[2];
        }
    }
}

fn draw_disc(buf: &mut [u8], w: usize, h: usize, cx: f32, cy: f32, r: f32, rgb: [u8; 3]) {
    let r2 = r * r;
    let ix0 = ((cx - r).floor() as isize).clamp(0, w as isize) as usize;
    let iy0 = ((cy - r).floor() as isize).clamp(0, h as isize) as usize;
    let ix1 = ((cx + r).ceil() as isize).clamp(0, w as isize) as usize;
    let iy1 = ((cy + r).ceil() as isize).clamp(0, h as isize) as usize;
    for y in iy0..iy1 {
        let dy = y as f32 + 0.5 - cy;
        for x in ix0..ix1 {
            let dx = x as f32 + 0.5 - cx;
            if dx * dx + dy * dy <= r2 {
                let idx = (y * w + x) * 3;
                buf[idx] = rgb[0];
                buf[idx + 1] = rgb[1];
                buf[idx + 2] = rgb[2];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_ellipse_blend(
    buf: &mut [u8],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    rgb: [u8; 3],
    alpha: f32,
) {
    if rx <= 0.5 || ry <= 0.5 {
        return;
    }
    let ix0 = ((cx - rx).floor() as isize).clamp(0, w as isize) as usize;
    let iy0 = ((cy - ry).floor() as isize).clamp(0, h as isize) as usize;
    let ix1 = ((cx + rx).ceil() as isize).clamp(0, w as isize) as usize;
    let iy1 = ((cy + ry).ceil() as isize).clamp(0, h as isize) as usize;
    let inv = 1.0 - alpha;
    for y in iy0..iy1 {
        let ny = (y as f32 + 0.5 - cy) / ry;
        for x in ix0..ix1 {
            let nx = (x as f32 + 0.5 - cx) / rx;
            if nx * nx + ny * ny <= 1.0 {
                let idx = (y * w + x) * 3;
                buf[idx] = (buf[idx] as f32 * inv + rgb[0] as f32 * alpha) as u8;
                buf[idx + 1] = (buf[idx + 1] as f32 * inv + rgb[1] as f32 * alpha) as u8;
                buf[idx + 2] = (buf[idx + 2] as f32 * inv + rgb[2] as f32 * alpha) as u8;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_ellipse_ring(
    buf: &mut [u8],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    rgb: [u8; 3],
    thickness: f32,
) {
    if rx <= 1.0 || ry <= 1.0 {
        return;
    }
    let ix0 = ((cx - rx - thickness).floor() as isize).clamp(0, w as isize) as usize;
    let iy0 = ((cy - ry - thickness).floor() as isize).clamp(0, h as isize) as usize;
    let ix1 = ((cx + rx + thickness).ceil() as isize).clamp(0, w as isize) as usize;
    let iy1 = ((cy + ry + thickness).ceil() as isize).clamp(0, h as isize) as usize;
    let inner_scale = ((rx - thickness) / rx).clamp(0.5, 0.96);
    let inner_r2 = inner_scale * inner_scale;
    for y in iy0..iy1 {
        let ny = (y as f32 + 0.5 - cy) / ry;
        for x in ix0..ix1 {
            let nx = (x as f32 + 0.5 - cx) / rx;
            let d2 = nx * nx + ny * ny;
            if d2 <= 1.0 && d2 >= inner_r2 {
                let idx = (y * w + x) * 3;
                buf[idx] = rgb[0];
                buf[idx + 1] = rgb[1];
                buf[idx + 2] = rgb[2];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_orb(
    buf: &mut [u8],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    r: f32,
    fill_frac: f32,
    fill_rgb: [u8; 3],
    empty_rgb: [u8; 3],
) {
    let frac = fill_frac.clamp(0.0, 1.0);
    let fill_y = (cy + r) - 2.0 * r * frac;
    let outer_r = r + 1.5;
    let ix0 = ((cx - outer_r).floor() as isize).clamp(0, w as isize) as usize;
    let iy0 = ((cy - outer_r).floor() as isize).clamp(0, h as isize) as usize;
    let ix1 = ((cx + outer_r).ceil() as isize).clamp(0, w as isize) as usize;
    let iy1 = ((cy + outer_r).ceil() as isize).clamp(0, h as isize) as usize;
    for y in iy0..iy1 {
        let dy = y as f32 + 0.5 - cy;
        for x in ix0..ix1 {
            let dx = x as f32 + 0.5 - cx;
            let d2 = dx * dx + dy * dy;
            if d2 <= outer_r * outer_r {
                let rgb = if d2 > r * r {
                    [115, 98, 70] // gilded rim
                } else if (y as f32) >= fill_y {
                    fill_rgb
                } else {
                    empty_rgb
                };
                let idx = (y * w + x) * 3;
                buf[idx] = rgb[0];
                buf[idx + 1] = rgb[1];
                buf[idx + 2] = rgb[2];
            }
        }
    }
}
