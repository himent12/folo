//! Shared road projection, hill-crest occlusion (`clip_y`), pixel renderer, and exact screen-space
//! bounding-box projection for [`Racer3dEnv`]. Both [`Racer3dEnv::render_frame`] and
//! [`Racer3dEnv::compute_render_boxes`] share `project_road()`, `compute_clip_y()`, and car/pad
//! dimensions so boxes match rendered pixels, omit the unrendered navigation-only `"checkpoint"`,
//! drop off-screen objects, and cull rivals/boost pads hidden behind hill crests.

use super::{
    BOOST_MAX_SPEED, BOOST_RGB, CAM_D, CAM_H, DRAW_DIST, NEAR_Z, PLAYER_RGB, ProjSeg, ROAD_SEGS, Racer3dEnv,
};
use crate::buffers;
use crate::image::Image;
use crate::synthetic::math;
use crate::world::boxes::{FrameBox, env_entity_classes, rect_to_frame_box};
use crate::world::env::{fill_rect_u8 as fill_rect, lerp_rgb_u8 as lerp_rgb};
use std::f32::consts::TAU;

fn compute_clip_y(proj: &[ProjSeg; DRAW_DIST + 1], hf: f32) -> [f32; DRAW_DIST + 1] {
    let mut clip_y = [hf; DRAW_DIST + 1];
    let mut max_y = hf;
    for n in 0..DRAW_DIST {
        let p0 = proj[n];
        let p1 = proj[n + 1];
        clip_y[n] = max_y;
        if p1.sy >= max_y || p0.sy <= p1.sy + 0.01 {
            continue;
        }
        max_y = max_y.min(p1.sy);
    }
    clip_y[DRAW_DIST] = max_y;
    clip_y
}

#[inline]
fn rival_car_size(rw: f32, wf: f32, hf: f32) -> (f32, f32) {
    let car_w = (rw * 0.34).clamp(4.0, wf * 0.45);
    let car_h = (car_w * 0.68).clamp(3.0, hf * 0.35);
    (car_w, car_h)
}

fn draw_car_sprite(
    data: &mut [u8],
    dims: [usize; 2],
    rect: [f32; 4],
    clip_y: f32,
    body_col: [u8; 3],
    (braking, boosting): (bool, bool),
) {
    let [w, h] = dims;
    let [cx, bottom_y, car_w, car_h] = rect;
    let x0 = ((cx - car_w * 0.5).floor() as isize).max(0) as usize;
    let x1 = ((cx + car_w * 0.5).ceil() as isize).min(w as isize).max(0) as usize;
    let y_top = bottom_y - car_h;
    let y0 = (y_top.floor() as isize).max(0) as usize;
    let y1 = (bottom_y.min(clip_y).ceil() as isize).min(h as isize).max(0) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let dark_body = lerp_rgb([18, 20, 28], body_col, 0.55);
    let glass = [32, 46, 72];
    let tire = [22, 24, 30];
    let tail = if braking { [255, 65, 45] } else { [225, 38, 38] };

    for py in y0..y1 {
        let v = ((py as f32 + 0.5 - y_top) / car_h.max(1.0)).clamp(0.0, 1.0);
        for px in x0..x1 {
            let u = ((px as f32 + 0.5 - (cx - car_w * 0.5)) / car_w.max(1.0)).clamp(0.0, 1.0);
            let ax = (u - 0.5).abs() * 2.0; // [0, 1] from center
            let col = if v < 0.28 {
                // Roof / canopy tapered top.
                if ax > 0.62 {
                    None
                } else if v > 0.08 && ax < 0.46 {
                    Some(glass)
                } else {
                    Some(body_col)
                }
            } else if v < 0.42 {
                // Rear deck & spoiler bar.
                if ax > 0.92 {
                    None
                } else if v < 0.34 {
                    Some(dark_body)
                } else {
                    Some(body_col)
                }
            } else if v < 0.78 {
                // Main lower chassis with glowing taillights.
                if (0.50..0.68).contains(&v) && ax > 0.52 && ax < 0.86 {
                    Some(tail)
                } else if ax > 0.88 {
                    Some(dark_body)
                } else {
                    Some(body_col)
                }
            } else {
                // Tires + rear diffuser + optional booster flames.
                if ax > 0.54 {
                    Some(tire)
                } else if boosting && ax > 0.14 && ax < 0.42 {
                    Some(if v > 0.88 { [255, 240, 115] } else { [65, 240, 255] })
                } else if v < 0.90 {
                    Some([38, 42, 52])
                } else {
                    None
                }
            };
            if let Some(rgb) = col {
                let off = (py * w + px) * 3;
                data[off] = rgb[0];
                data[off + 1] = rgb[1];
                data[off + 2] = rgb[2];
            }
        }
    }
}

impl Racer3dEnv {
    pub(super) fn project_road(&self) -> [ProjSeg; DRAW_DIST + 1] {
        let wf = self.cfg.resolution[0] as f32;
        let hf = self.cfg.resolution[1] as f32;
        let horizon_y = hf * 0.44;
        let base_seg = (self.player_z.floor() as usize) % ROAD_SEGS;
        let seg_frac = self.player_z - self.player_z.floor();
        let next_seg = (base_seg + 1) % ROAD_SEGS;
        let base_elev =
            self.segments[base_seg].elev * (1.0 - seg_frac) + self.segments[next_seg].elev * seg_frac;
        let cam_y = base_elev + CAM_H;

        let mut out = [ProjSeg { sx: wf * 0.5, sy: hf, rw: wf * 0.4, seg_idx: base_seg }; DRAW_DIST + 1];
        let mut x_acc = 0.0f32;
        let mut dx_curve = -self.segments[base_seg].curve * seg_frac * 0.075;

        for (n, slot) in out.iter_mut().enumerate() {
            let seg_idx = (base_seg + n) % ROAD_SEGS;
            let dz = (n as f32 - seg_frac).max(0.22);
            let scale = CAM_D / dz;
            let world_x = x_acc - self.player_x;
            let rel_y = self.segments[seg_idx].elev - cam_y;
            let sx = wf * 0.5 + world_x * scale * wf * 0.46;
            let sy = horizon_y - rel_y * scale * hf * 0.36;
            let rw = scale * wf * 0.46;
            *slot = ProjSeg { sx, sy, rw, seg_idx };
            dx_curve += self.segments[seg_idx].curve * 0.075;
            x_acc += dx_curve;
        }
        out
    }

    /// Projects `(obj_z, lane_x)` onto `(sx, sy, rw, dz, seg_n)` using pre-projected road segments.
    pub(super) fn project_on_road_at(
        player_z: f32,
        proj: &[ProjSeg; DRAW_DIST + 1],
        obj_z: f32,
        lane_x: f32,
    ) -> Option<(f32, f32, f32, f32, usize)> {
        let dz = Self::forward_dz(player_z, obj_z);
        if dz < NEAR_Z || dz >= (DRAW_DIST - 1) as f32 {
            return None;
        }
        let seg_frac = player_z - player_z.floor();
        let f_idx = dz + seg_frac;
        let i0 = (f_idx.floor() as usize).min(DRAW_DIST - 1);
        let t = (f_idx - i0 as f32).clamp(0.0, 1.0);
        let p0 = proj[i0];
        let p1 = proj[i0 + 1];
        let cx = p0.sx + (p1.sx - p0.sx) * t;
        let sy = p0.sy + (p1.sy - p0.sy) * t;
        let rw = p0.rw + (p1.rw - p0.rw) * t;
        Some((cx + lane_x * rw, sy, rw, dz, i0))
    }

    pub(super) fn project_on_road(
        &self,
        proj: &[ProjSeg; DRAW_DIST + 1],
        obj_z: f32,
        lane_x: f32,
    ) -> Option<(f32, f32, f32, f32, usize)> {
        Self::project_on_road_at(self.player_z, proj, obj_z, lane_x)
    }

    #[inline]
    fn player_car_rect(&self) -> [f32; 4] {
        let wf = self.cfg.resolution[0] as f32;
        let hf = self.cfg.resolution[1] as f32;
        let car_w = (wf * 0.24).max(10.0);
        let car_h = (hf * 0.17).max(7.0);
        let car_cx = self.player_screen_x();
        let car_bot = hf * 0.94;
        [car_cx, car_bot, car_w, car_h]
    }

    pub(super) fn render_frame(&self) -> Image {
        let w = self.cfg.resolution[0] as usize;
        let h = self.cfg.resolution[1] as usize;
        let wf = w as f32;
        let hf = h as f32;
        let horizon_y = (hf * 0.44).round() as usize;
        let len = w.checked_mul(h).and_then(|n| n.checked_mul(3)).expect("racer3d image size overflow");
        let mut data = buffers::scratch(len);

        // 1. Sunset sky gradient + sun + parallax mountains & skyline.
        for y in 0..h {
            let row = &mut data[y * w * 3..(y + 1) * w * 3];
            if y < horizon_y {
                let t = y as f32 / horizon_y.max(1) as f32;
                let col = lerp_rgb([24, 58, 134], [242, 148, 88], t * t);
                for px in row.as_chunks_mut::<3>().0 {
                    *px = col;
                }
            } else {
                // Fallback distant grass below horizon.
                for px in row.as_chunks_mut::<3>().0 {
                    *px = [36, 118, 54];
                }
            }
        }

        // Sun disc near horizon shifted by sky parallax.
        let sun_x = ((0.68 - self.sky_offset).rem_euclid(1.0)) * wf;
        let sun_y = hf * 0.28;
        let sun_r = (wf.min(hf) * 0.085).max(3.0);
        let sx0 = ((sun_x - sun_r).floor() as isize).max(0) as usize;
        let sx1 = ((sun_x + sun_r).ceil() as isize).min(w as isize).max(0) as usize;
        let sy0 = ((sun_y - sun_r).floor() as isize).max(0) as usize;
        let sy1 = ((sun_y + sun_r).ceil() as isize).min(horizon_y as isize).max(0) as usize;
        for py in sy0..sy1 {
            let dy = py as f32 + 0.5 - sun_y;
            for px in sx0..sx1 {
                let dx = px as f32 + 0.5 - sun_x;
                if dx * dx + dy * dy <= sun_r * sun_r {
                    let off = (py * w + px) * 3;
                    data[off] = 255;
                    data[off + 1] = 224;
                    data[off + 2] = 128;
                }
            }
        }

        // Parallax mountain ridges + distant skyline silhouette.
        for x in 0..w {
            let u = (x as f32 / wf + self.sky_offset).rem_euclid(1.0);
            let (m1, _) = math::sin_cos(u * TAU * 3.0);
            let (m2, _) = math::sin_cos(u * TAU * 7.0 + 1.1);
            let peak_h = (hf * (0.09 + 0.045 * m1.abs() + 0.025 * m2.abs())).round() as usize;
            let top = horizon_y.saturating_sub(peak_h);
            for y in top..horizon_y {
                let off = (y * w + x) * 3;
                data[off] = 68;
                data[off + 1] = 56;
                data[off + 2] = 98;
            }
            // Nearer skyline blocks.
            let u2 = (x as f32 / wf + self.sky_offset * 1.8).rem_euclid(1.0);
            let blk = (u2 * 24.0).floor() as usize;
            let spire = if blk.is_multiple_of(5) {
                (hf * 0.055) as usize
            } else if blk.is_multiple_of(3) {
                (hf * 0.038) as usize
            } else {
                (hf * 0.022) as usize
            };
            let s_top = horizon_y.saturating_sub(spire);
            for y in s_top..horizon_y {
                let off = (y * w + x) * 3;
                data[off] = 42;
                data[off + 1] = 38;
                data[off + 2] = 66;
            }
        }

        // 2. Project 3D road segments and rasterize strips bottom-to-top with hill clipping.
        let proj = self.project_road();
        let clip_y = compute_clip_y(&proj, hf);

        for n in 0..DRAW_DIST {
            let p0 = proj[n];
            let p1 = proj[n + 1];
            let max_y = clip_y[n];
            if p1.sy >= max_y || p0.sy <= p1.sy + 0.01 {
                continue;
            }
            let y_top = (p1.sy.ceil() as isize).max(0) as usize;
            let y_bot = (p0.sy.min(max_y).ceil() as isize).min(h as isize).max(0) as usize;
            if y_top >= y_bot {
                continue;
            }

            let seg_idx = p0.seg_idx;
            let band = (seg_idx / 2) & 1 == 0;
            let is_start = seg_idx <= 1;
            let grass_col = if band { [44, 142, 64] } else { [34, 118, 52] };
            let curb_col = if band { [230, 48, 48] } else { [242, 244, 248] };
            let road_col = if band { [62, 66, 76] } else { [52, 56, 66] };
            let pad_on_seg = self.boost_pads.iter().find(|bp| bp.seg == seg_idx && bp.cooldown == 0);

            let dy_span = (p0.sy - p1.sy).max(0.01);
            for y in y_top..y_bot {
                let t = ((p0.sy - (y as f32 + 0.5)) / dy_span).clamp(0.0, 1.0);
                let cx = p0.sx + (p1.sx - p0.sx) * t;
                let rw = (p0.rw + (p1.rw - p0.rw) * t).max(1.0);
                let curb_w = (rw * 0.14).max(1.0);
                let road_l = cx - rw;
                let road_r = cx + rw;
                let curb_l = road_l - curb_w;
                let curb_r = road_r + curb_w;
                let lane_w = (rw * 0.032).max(0.8);
                let row = &mut data[y * w * 3..(y + 1) * w * 3];

                for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let fx = x as f32 + 0.5;
                    *px = if fx < curb_l || fx > curb_r {
                        grass_col
                    } else if fx < road_l || fx > road_r {
                        curb_col
                    } else if is_start {
                        let chk = (((fx - road_l) / (rw * 0.25)).floor() as i32 + (y as i32 / 2)) & 1 == 0;
                        if chk { [242, 244, 248] } else { [26, 28, 34] }
                    } else {
                        let lane_u = (fx - cx) / rw; // [-1, 1]
                        if let Some(bp) = pad_on_seg
                            && (lane_u - bp.lane_x).abs() < 0.24
                        {
                            if ((y as i32) & 1) == 0 { BOOST_RGB } else { [252, 224, 65] }
                        } else if band
                            && ((lane_u + 0.333).abs() * rw < lane_w || (lane_u - 0.333).abs() * rw < lane_w)
                        {
                            [228, 232, 240]
                        } else {
                            road_col
                        }
                    };
                }
            }
        }

        // 3. Roadside corner pylons (back-to-front) for strong 3D speed cues.
        let dims = [w, h];
        for n in (1..DRAW_DIST).rev() {
            let p = proj[n];
            if !p.seg_idx.is_multiple_of(6) || p.sy >= clip_y[n] {
                continue;
            }
            let py_h = (p.rw * 0.26).clamp(2.0, hf * 0.3);
            let py_w = (p.rw * 0.055).clamp(1.0, wf * 0.06);
            let post_col =
                if self.segments[p.seg_idx].curve.abs() > 0.45 { [250, 195, 45] } else { [225, 230, 238] };
            for side in [-1.28f32, 1.28f32] {
                let px_c = p.sx + side * p.rw;
                let x0 = ((px_c - py_w * 0.5).floor() as isize).max(0) as usize;
                let x1 = ((px_c + py_w * 0.5).ceil() as isize).min(w as isize).max(0) as usize;
                let y0 = ((p.sy - py_h).floor() as isize).max(0) as usize;
                let y1 = (p.sy.min(clip_y[n]).ceil() as isize).min(h as isize).max(0) as usize;
                fill_rect(&mut data, dims, [x0, y0, x1, y1], post_col);
            }
        }

        // 4. Depth-sorted rival cars (back-to-front) with exact segment hill clipping (allowing roof peek).
        let mut visible_rivals: Vec<(f32, usize)> = self
            .rivals
            .iter()
            .enumerate()
            .filter_map(|(i, rv)| {
                let dz = Self::forward_dz(self.player_z, rv.z);
                if dz >= NEAR_Z && dz < (DRAW_DIST - 1) as f32 { Some((dz, i)) } else { None }
            })
            .collect();
        visible_rivals.sort_by(|a, b| b.0.total_cmp(&a.0));

        for (_, idx) in visible_rivals {
            let rv = &self.rivals[idx];
            let Some((sx, sy, rw, _, seg_n)) = self.project_on_road(&proj, rv.z, rv.lane_x) else {
                continue;
            };
            let cy_clip = clip_y[seg_n];
            let (car_w, car_h) = rival_car_size(rw, wf, hf);
            if sy - car_h >= cy_clip {
                continue;
            }
            draw_car_sprite(&mut data, dims, [sx, sy, car_w, car_h], cy_clip, rv.color, (false, false));
        }

        // 5. Player chase-car sprite at foreground bottom-center.
        draw_car_sprite(
            &mut data,
            dims,
            self.player_car_rect(),
            hf,
            PLAYER_RGB,
            (self.last_throttle < -0.2, self.boost_timer > 0),
        );

        // 6. Minimal top HUD: integrity pips, speed bar, and lap progress bar.
        let (hud_h, pad) = ((h / 16).max(3), (w / 32).max(2));
        fill_rect(&mut data, dims, [0, 0, w, hud_h + 2], [12, 16, 26]);
        let pip_w = (w / 16).max(2);
        for i in 0..self.hp as usize {
            let x0 = pad + i * (pip_w + 2);
            fill_rect(&mut data, dims, [x0, 1, x0 + pip_w, hud_h], PLAYER_RGB);
        }

        let (spd_x0, spd_w) = (w / 4, (w / 3).max(6));
        fill_rect(&mut data, dims, [spd_x0, 1, spd_x0 + spd_w, hud_h], [30, 36, 48]);
        let spd_frac = (self.speed / BOOST_MAX_SPEED).clamp(0.0, 1.0);
        let spd_col = if self.boost_timer > 0 {
            BOOST_RGB
        } else if spd_frac > 0.6 {
            [245, 205, 50]
        } else {
            [70, 225, 115]
        };
        let spd_fill = (spd_w as f32 * spd_frac).round() as usize;
        fill_rect(&mut data, dims, [spd_x0, 1, spd_x0 + spd_fill, hud_h], spd_col);

        let lap_x0 = spd_x0 + spd_w + pad;
        let lap_w = w.saturating_sub(lap_x0 + pad);
        if lap_w >= 4 {
            fill_rect(&mut data, dims, [lap_x0, 1, lap_x0 + lap_w, hud_h], [30, 36, 48]);
            let lap_fill =
                (lap_w as f32 * (self.player_z / ROAD_SEGS as f32).clamp(0.0, 1.0)).round() as usize;
            fill_rect(&mut data, dims, [lap_x0, 1, lap_x0 + lap_fill, hud_h], [230, 236, 245]);
        }

        if self.hit_flash > 0 {
            let b = (w.min(h) / 24).max(1);
            fill_rect(&mut data, dims, [0, hud_h + 2, b, h], [235, 50, 50]);
            fill_rect(&mut data, dims, [w.saturating_sub(b), hud_h + 2, w, h], [235, 50, 50]);
        }

        Image { width: w as u32, height: h as u32, data }
    }

    pub(super) fn compute_render_boxes(&self) -> Vec<FrameBox> {
        let res = self.cfg.resolution;
        let classes = env_entity_classes("racer3d").unwrap_or(&[]);
        if res[0] == 0 || res[1] == 0 || classes.is_empty() {
            return Vec::new();
        }
        let (w, h) = (res[0] as usize, res[1] as usize);
        let (wf, hf) = (res[0] as f32, res[1] as f32);
        let class_id = |name: &str| classes.iter().position(|&c| c == name).map(|i| i as u32);
        let proj = self.project_road();
        let clip_y = compute_clip_y(&proj, hf);

        let mut boxes = Vec::with_capacity(1 + self.rivals.len() + self.boost_pads.len());

        // Player chase car: exact bottom-anchored rectangle matching render_frame.
        // Note: unrendered navigation-only `"checkpoint"` is intentionally omitted.
        if let Some(cid) = class_id("player") {
            let [car_cx, car_bot, car_w, car_h] = self.player_car_rect();
            if let Some(fb) = rect_to_frame_box(
                cid,
                car_cx - car_w * 0.5,
                car_bot - car_h,
                car_cx + car_w * 0.5,
                car_bot,
                res,
            ) {
                boxes.push(fb);
            }
        }

        // Rivals: hill-crest culled & clipped, bottom-anchored, unclamped sx so off-screen rivals drop cleanly.
        if let Some(cid) = class_id("rival") {
            for rv in &self.rivals {
                let Some((sx, sy, rw, _, seg_n)) = self.project_on_road(&proj, rv.z, rv.lane_x) else {
                    continue;
                };
                let cy_clip = clip_y[seg_n];
                let (car_w, car_h) = rival_car_size(rw, wf, hf);
                if sy - car_h >= cy_clip {
                    continue;
                }
                if let Some(fb) = rect_to_frame_box(
                    cid,
                    sx - car_w * 0.5,
                    sy - car_h,
                    sx + car_w * 0.5,
                    sy.min(cy_clip),
                    res,
                ) {
                    boxes.push(fb);
                }
            }
        }

        // Boost pads: exact road-strip pixel bounds clipped by hill crests (`clip_y`), HUD, and screen bounds.
        if let Some(cid) = class_id("boost") {
            let hud_cutoff = (h / 16).max(3) + 2;
            for n in 0..DRAW_DIST {
                let p0 = proj[n];
                let p1 = proj[n + 1];
                let max_y = clip_y[n];
                if p1.sy >= max_y || p0.sy <= p1.sy + 0.01 {
                    continue;
                }
                let y_top = (p1.sy.ceil() as isize).max(0) as usize;
                let y_bot = (p0.sy.min(max_y).ceil() as isize).min(h as isize).max(0) as usize;
                if y_top >= y_bot || p0.seg_idx <= 1 {
                    continue;
                }
                let Some(bp) = self.boost_pads.iter().find(|bp| bp.seg == p0.seg_idx && bp.cooldown == 0)
                else {
                    continue;
                };
                let dy_span = (p0.sy - p1.sy).max(0.01);
                let (mut min_x, mut min_y) = (usize::MAX, usize::MAX);
                let (mut max_x, mut max_y_px) = (0usize, 0usize);
                for y in y_top.max(hud_cutoff)..y_bot {
                    let t = ((p0.sy - (y as f32 + 0.5)) / dy_span).clamp(0.0, 1.0);
                    let cx = p0.sx + (p1.sx - p0.sx) * t;
                    let rw = (p0.rw + (p1.rw - p0.rw) * t).max(1.0);
                    let road_l = cx - rw;
                    let road_r = cx + rw;
                    let pad_l = (cx + (bp.lane_x - 0.24) * rw).max(road_l);
                    let pad_r = (cx + (bp.lane_x + 0.24) * rw).min(road_r);
                    let x_lo = (pad_l.floor() as isize).max(0) as usize;
                    let x_hi = (pad_r.ceil() as isize).min(w as isize).max(0) as usize;
                    for x in x_lo..x_hi {
                        let fx = x as f32 + 0.5;
                        if fx >= road_l && fx <= road_r && ((fx - cx) / rw - bp.lane_x).abs() < 0.24 {
                            min_x = min_x.min(x);
                            min_y = min_y.min(y);
                            max_x = max_x.max(x);
                            max_y_px = max_y_px.max(y);
                        }
                    }
                }
                if min_x <= max_x
                    && min_y <= max_y_px
                    && let Some(fb) = rect_to_frame_box(
                        cid,
                        min_x as f32,
                        min_y as f32,
                        (max_x + 1) as f32,
                        (max_y_px + 1) as f32,
                        res,
                    )
                {
                    boxes.push(fb);
                }
            }
        }

        boxes
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BoostPad, ROAD_SEGS, Racer3dEnv, Rival, RoadSeg};
    use crate::world::boxes::env_entity_classes;
    use crate::world::env::{EnvConfig, Environment};

    #[test]
    fn hill_crest_occludes_rivals_and_boost_pads_and_omits_checkpoint() {
        let mut env = Racer3dEnv::new(EnvConfig { resolution: [128, 128], ..Default::default() });
        env.player_x = 0.0;
        env.player_z = 0.0;
        env.last_steer = 0.0;
        // Build a smooth uphill ramp peaking at segment 6 followed by a deep valley behind the crest.
        env.segments = (0..ROAD_SEGS)
            .map(|i| {
                let elev = if i <= 6 {
                    i as f32 * 0.5
                } else if (7..=32).contains(&i) {
                    -4.5
                } else {
                    0.0
                };
                RoadSeg { curve: 0.0, elev }
            })
            .collect();
        env.rivals = vec![
            // Visible rival on top of the hill crest.
            Rival {
                id: 10,
                z: 6.0,
                lane_x: 0.0,
                target_lane: 0.0,
                speed: 0.0,
                color: [245, 205, 40],
                prev_screen: None,
            },
            // Completely hidden rival down in the trough behind the hill crest.
            Rival {
                id: 11,
                z: 20.0,
                lane_x: 0.0,
                target_lane: 0.0,
                speed: 0.0,
                color: [230, 60, 185],
                prev_screen: None,
            },
        ];
        env.boost_pads = vec![
            // Boost pad hidden behind the hill crest.
            BoostPad { id: 20, seg: 22, lane_x: 0.0, cooldown: 0, occupied: false, prev_screen: None },
        ];

        let classes = env_entity_classes("racer3d").unwrap();
        let cp_cid = classes.iter().position(|&c| c == "checkpoint").unwrap() as u32;
        let rival_cid = classes.iter().position(|&c| c == "rival").unwrap() as u32;
        let boost_cid = classes.iter().position(|&c| c == "boost").unwrap() as u32;

        let boxes = env.render_boxes();
        assert!(boxes.iter().all(|b| b.class_id != cp_cid), "checkpoint must be omitted");
        assert_eq!(
            boxes.iter().filter(|b| b.class_id == rival_cid).count(),
            1,
            "hidden rival behind hill crest must be culled; got {boxes:?}"
        );
        assert_eq!(
            boxes.iter().filter(|b| b.class_id == boost_cid).count(),
            0,
            "hidden boost pad behind hill crest must be culled; got {boxes:?}"
        );
    }
}
