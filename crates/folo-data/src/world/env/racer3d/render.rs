//! Shared road projection, hill-crest occlusion (`clip_y`), pixel renderer, and exact screen-space
//! bounding-box projection for [`Racer3dEnv`]. Both [`Racer3dEnv::render_frame`] and
//! [`Racer3dEnv::compute_render_boxes`] share `project_road()`, `compute_clip_y()`, and car/pad
//! dimensions so boxes match rendered pixels, omit the unrendered navigation-only `"checkpoint"`,
//! drop off-screen objects, and cull rivals/boost pads hidden behind hill crests.

use super::{
    BOOST_MAX_SPEED, BOOST_RGB, CAM_D, CAM_H, DRAW_DIST, NEAR_Z, PLAYER_RGB, ProjSeg, ROAD_SEGS, Racer3dEnv,
};
use crate::image::Image;
use crate::synthetic::math;
use crate::world::boxes::FrameBox;
use crate::world::env::{
    PxBounds, alloc_rgb_frame, class_id_of, draw_flash_borders_u8, draw_hud_bar_u8, draw_hud_pips_u8,
    draw_hud_strip_u8, fill_rect_u8 as fill_rect, fill_rgb, floor_i32, fract_euclid, lerp_rgb_u8 as lerp_rgb,
    push_box, put_px_u8, px_range,
};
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
fn seg_y_span(p0: ProjSeg, p1: ProjSeg, max_y: f32, h: usize) -> Option<(usize, usize, f32)> {
    if p1.sy >= max_y || p0.sy <= p1.sy + 0.01 {
        return None;
    }
    let y_top = (p1.sy.ceil() as isize).max(0) as usize;
    let y_bot = (p0.sy.min(max_y).ceil() as isize).min(h as isize).max(0) as usize;
    (y_top < y_bot).then_some((y_top, y_bot, (p0.sy - p1.sy).max(0.01)))
}

/// Colours the pixels of `row` from `first` on whose centres pass `test`. All of those lie within `reach` of `centre`,
/// give or take the rounding of `test`.
#[inline]
fn fill_near(
    row: &mut [[u8; 3]],
    first: usize,
    [centre, reach]: [f32; 2],
    colour: [u8; 3],
    test: impl Fn(f32) -> bool,
) {
    let from = ((centre - reach - 2.0) as usize).max(first);
    let to = ((centre + reach + 2.0) as usize).min(row.len());
    for (x, px) in row.iter_mut().enumerate().take(to).skip(from) {
        if test(x as f32 + 0.5) {
            *px = colour;
        }
    }
}

/// How many of the `w` pixels of a row come before the first whose centre is `past` `edge`.
#[inline]
fn pixels_until(w: usize, edge: f32, past: impl Fn(f32) -> bool) -> usize {
    let past = |x: usize| past(x as f32 + 0.5);
    // At most a pixel off, for any `edge` in the row.
    let mut x = (edge as usize).min(w);
    while x > 0 && past(x - 1) {
        x -= 1;
    }
    while x < w && !past(x) {
        x += 1;
    }
    x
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
    let (x0, x1) = px_range(cx - car_w * 0.5, cx + car_w * 0.5, w);
    let y_top = bottom_y - car_h;
    let (y0, y1) = px_range(y_top, bottom_y.min(clip_y), h);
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
                put_px_u8(data, w, px, py, rgb);
            }
        }
    }
}

impl Racer3dEnv {
    pub(super) fn project_road(&self) -> [ProjSeg; DRAW_DIST + 1] {
        let s = &self.s;
        let (wf, hf) = self.base.res_f32();
        let horizon_y = hf * 0.44;
        let base_seg = (s.player_z.floor() as usize) % ROAD_SEGS;
        let seg_frac = s.player_z - s.player_z.floor();
        let next_seg = (base_seg + 1) % ROAD_SEGS;
        let base_elev = s.segments[base_seg].elev * (1.0 - seg_frac) + s.segments[next_seg].elev * seg_frac;
        let cam_y = base_elev + CAM_H;

        let mut out = [ProjSeg { sx: wf * 0.5, sy: hf, rw: wf * 0.4, seg_idx: base_seg }; DRAW_DIST + 1];
        let mut x_acc = 0.0f32;
        let mut dx_curve = -s.segments[base_seg].curve * seg_frac * 0.075;

        for (n, slot) in out.iter_mut().enumerate() {
            let seg_idx = (base_seg + n) % ROAD_SEGS;
            let dz = (n as f32 - seg_frac).max(0.22);
            let scale = CAM_D / dz;
            let world_x = x_acc - s.player_x;
            let rel_y = s.segments[seg_idx].elev - cam_y;
            *slot = ProjSeg {
                sx: wf * 0.5 + world_x * scale * wf * 0.46,
                sy: horizon_y - rel_y * scale * hf * 0.36,
                rw: scale * wf * 0.46,
                seg_idx,
            };
            dx_curve += s.segments[seg_idx].curve * 0.075;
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
        let f_idx = dz + (player_z - player_z.floor());
        let i0 = (f_idx.floor() as usize).min(DRAW_DIST - 1);
        let t = (f_idx - i0 as f32).clamp(0.0, 1.0);
        let (p0, p1) = (proj[i0], proj[i0 + 1]);
        let (cx, sy, rw) =
            (p0.sx + (p1.sx - p0.sx) * t, p0.sy + (p1.sy - p0.sy) * t, p0.rw + (p1.rw - p0.rw) * t);
        Some((cx + lane_x * rw, sy, rw, dz, i0))
    }

    pub(super) fn project_on_road(
        &self,
        proj: &[ProjSeg; DRAW_DIST + 1],
        obj_z: f32,
        lane_x: f32,
    ) -> Option<(f32, f32, f32, f32, usize)> {
        Self::project_on_road_at(self.s.player_z, proj, obj_z, lane_x)
    }

    #[inline]
    fn player_car_rect(&self) -> [f32; 4] {
        let (wf, hf) = self.base.res_f32();
        [self.player_screen_x(), hf * 0.94, (wf * 0.24).max(10.0), (hf * 0.17).max(7.0)]
    }

    #[inline]
    fn visible_rival_rect(
        &self,
        proj: &[ProjSeg; DRAW_DIST + 1],
        clip_y: &[f32; DRAW_DIST + 1],
        rv: &super::Rival,
        wf: f32,
        hf: f32,
    ) -> Option<([f32; 4], f32)> {
        let (sx, sy, rw, _, seg_n) = self.project_on_road(proj, rv.z, rv.lane_x)?;
        let cy_clip = clip_y[seg_n];
        let (car_w, car_h) = rival_car_size(rw, wf, hf);
        (sy - car_h < cy_clip).then_some(([sx, sy, car_w, car_h], cy_clip))
    }

    pub(super) fn render_frame(&self) -> Image {
        let s = &self.s;
        let (w, h) = self.base.res_usize();
        let (wf, hf) = (w as f32, h as f32);
        let horizon_y = (hf * 0.44).round() as usize;
        let mut data = alloc_rgb_frame(w, h, "racer3d image size overflow");

        // 1. Sunset sky gradient + sun + parallax mountains & skyline.
        for y in 0..h {
            let col = if y < horizon_y {
                let t = y as f32 / horizon_y.max(1) as f32;
                lerp_rgb([24, 58, 134], [242, 148, 88], t * t)
            } else {
                [36, 118, 54]
            };
            fill_rgb(&mut data[y * w * 3..(y + 1) * w * 3], col);
        }

        // Sun disc near horizon shifted by sky parallax.
        let (sun_x, sun_y, sun_r) =
            (((0.68 - s.sky_offset).rem_euclid(1.0)) * wf, hf * 0.28, (wf.min(hf) * 0.085).max(3.0));
        let ((sx0, sx1), (sy0, sy1)) =
            (px_range(sun_x - sun_r, sun_x + sun_r, w), px_range(sun_y - sun_r, sun_y + sun_r, horizon_y));
        for py in sy0..sy1 {
            let dy = py as f32 + 0.5 - sun_y;
            for px in sx0..sx1 {
                let dx = px as f32 + 0.5 - sun_x;
                if dx * dx + dy * dy <= sun_r * sun_r {
                    put_px_u8(&mut data, w, px, py, [255, 224, 128]);
                }
            }
        }

        // Parallax mountain ridges + distant skyline silhouette.
        for x in 0..w {
            let u = fract_euclid(x as f32 / wf + s.sky_offset);
            let ((m1, _), (m2, _)) = (math::sin_cos(u * TAU * 3.0), math::sin_cos(u * TAU * 7.0 + 1.1));
            let peak_h = (hf * (0.09 + 0.045 * m1.abs() + 0.025 * m2.abs())).round() as usize;
            for y in horizon_y.saturating_sub(peak_h)..horizon_y {
                put_px_u8(&mut data, w, x, y, [68, 56, 98]);
            }
            let blk = floor_i32(fract_euclid(x as f32 / wf + s.sky_offset * 1.8) * 24.0) as usize;
            let spire = (hf
                * if blk.is_multiple_of(5) {
                    0.055
                } else if blk.is_multiple_of(3) {
                    0.038
                } else {
                    0.022
                }) as usize;
            for y in horizon_y.saturating_sub(spire)..horizon_y {
                put_px_u8(&mut data, w, x, y, [42, 38, 66]);
            }
        }

        // 2. Project 3D road segments and rasterize strips bottom-to-top with hill clipping.
        let proj = self.project_road();
        let clip_y = compute_clip_y(&proj, hf);

        for n in 0..DRAW_DIST {
            let (p0, p1) = (proj[n], proj[n + 1]);
            let Some((y_top, y_bot, dy_span)) = seg_y_span(p0, p1, clip_y[n], h) else { continue };
            let seg_idx = p0.seg_idx;
            let band = (seg_idx / 2) & 1 == 0;
            let is_start = seg_idx <= 1;
            let grass_col = if band { [44, 142, 64] } else { [34, 118, 52] };
            let curb_col = if band { [230, 48, 48] } else { [242, 244, 248] };
            let road_col = if band { [62, 66, 76] } else { [52, 56, 66] };
            let pad_on_seg = s.boost_pads.iter().find(|bp| bp.seg == seg_idx && bp.cooldown == 0);

            for y in y_top..y_bot {
                let t = ((p0.sy - (y as f32 + 0.5)) / dy_span).clamp(0.0, 1.0);
                let cx = p0.sx + (p1.sx - p0.sx) * t;
                let rw = (p0.rw + (p1.rw - p0.rw) * t).max(1.0);
                let curb_w = (rw * 0.14).max(1.0);
                let (road_l, road_r) = (cx - rw, cx + rw);
                let (curb_l, curb_r, lane_w) = (road_l - curb_w, road_r + curb_w, (rw * 0.032).max(0.8));
                let row = &mut data[y * w * 3..(y + 1) * w * 3];

                let [c0, r0] = [curb_l, road_l].map(|edge| pixels_until(w, edge, |fx| fx >= edge));
                let [r1, c1] = [road_r, curb_r].map(|edge| pixels_until(w, edge, |fx| fx > edge));
                fill_rgb(&mut row[..c0 * 3], grass_col);
                fill_rgb(&mut row[c0 * 3..r0 * 3], curb_col);
                fill_rgb(&mut row[r0 * 3..r1 * 3], road_col);
                fill_rgb(&mut row[r1 * 3..c1 * 3], curb_col);
                fill_rgb(&mut row[c1 * 3..], grass_col);

                let road = &mut row.as_chunks_mut::<3>().0[..r1];
                if is_start {
                    for (x, px) in road.iter_mut().enumerate().skip(r0) {
                        let u = (x as f32 + 0.5 - road_l) / (rw * 0.25);
                        let chk = (floor_i32(u) + (y as i32 / 2)) & 1 == 0;
                        *px = if chk { [242, 244, 248] } else { [26, 28, 34] };
                    }
                    continue;
                }
                if band {
                    for lane in [-0.333f32, 0.333] {
                        fill_near(road, r0, [cx + lane * rw, lane_w], [228, 232, 240], |fx| {
                            ((fx - cx) / rw - lane).abs() * rw < lane_w
                        });
                    }
                }
                if let Some(bp) = pad_on_seg {
                    let col = if y % 2 == 0 { BOOST_RGB } else { [252, 224, 65] };
                    fill_near(road, r0, [cx + bp.lane_x * rw, 0.24 * rw], col, |fx| {
                        ((fx - cx) / rw - bp.lane_x).abs() < 0.24
                    });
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
            let (py_h, py_w) = ((p.rw * 0.26).clamp(2.0, hf * 0.3), (p.rw * 0.055).clamp(1.0, wf * 0.06));
            let post_col =
                if s.segments[p.seg_idx].curve.abs() > 0.45 { [250, 195, 45] } else { [225, 230, 238] };
            for side in [-1.28f32, 1.28f32] {
                let px_c = p.sx + side * p.rw;
                let ((x0, x1), (y0, y1)) = (
                    px_range(px_c - py_w * 0.5, px_c + py_w * 0.5, w),
                    px_range(p.sy - py_h, p.sy.min(clip_y[n]), h),
                );
                fill_rect(&mut data, dims, [x0, y0, x1, y1], post_col);
            }
        }

        // 4. Depth-sorted rival cars (back-to-front) with exact segment hill clipping.
        let mut visible_rivals: Vec<(f32, usize)> = s
            .rivals
            .iter()
            .enumerate()
            .filter_map(|(i, rv)| {
                let dz = Self::forward_dz(s.player_z, rv.z);
                (dz >= NEAR_Z && dz < (DRAW_DIST - 1) as f32).then_some((dz, i))
            })
            .collect();
        visible_rivals.sort_by(|a, b| b.0.total_cmp(&a.0));

        for (_, idx) in visible_rivals {
            let rv = &s.rivals[idx];
            if let Some((rect, cy_clip)) = self.visible_rival_rect(&proj, &clip_y, rv, wf, hf) {
                draw_car_sprite(&mut data, dims, rect, cy_clip, rv.color, (false, false));
            }
        }

        // 5. Player chase-car sprite at foreground bottom-center.
        draw_car_sprite(
            &mut data,
            dims,
            self.player_car_rect(),
            hf,
            PLAYER_RGB,
            (s.last_throttle < -0.2, s.boost_timer > 0),
        );

        // 6. Minimal top HUD: integrity pips, speed bar, and lap progress bar.
        let (hud_h, pad) = draw_hud_strip_u8(&mut data, dims, [12, 16, 26]);
        draw_hud_pips_u8(&mut data, dims, pad, hud_h, (w / 16).max(2), s.hp as usize, PLAYER_RGB);

        let (spd_x0, spd_w) = (w / 4, (w / 3).max(6));
        let spd_frac = (s.speed / BOOST_MAX_SPEED).clamp(0.0, 1.0);
        let spd_col = if s.boost_timer > 0 {
            BOOST_RGB
        } else if spd_frac > 0.6 {
            [245, 205, 50]
        } else {
            [70, 225, 115]
        };
        draw_hud_bar_u8(&mut data, dims, [spd_x0, 1, spd_w, hud_h], spd_frac, [30, 36, 48], spd_col);

        let (lap_x0, lap_w) = (spd_x0 + spd_w + pad, w.saturating_sub(spd_x0 + spd_w + pad * 2));
        if lap_w >= 4 {
            draw_hud_bar_u8(
                &mut data,
                dims,
                [lap_x0, 1, lap_w, hud_h],
                s.player_z / ROAD_SEGS as f32,
                [30, 36, 48],
                [230, 236, 245],
            );
        }
        if s.hit_flash > 0 {
            draw_flash_borders_u8(&mut data, dims, hud_h, [235, 50, 50]);
        }

        Image { width: w as u32, height: h as u32, data }
    }

    pub(super) fn compute_render_boxes(&self) -> Vec<FrameBox> {
        let s = &self.s;
        let res = self.base.cfg.resolution;
        let Some(classes) = self.base.render_box_classes("racer3d") else { return Vec::new() };
        let ((w, h), (wf, hf)) = (self.base.res_usize(), self.base.res_f32());
        let proj = self.project_road();
        let clip_y = compute_clip_y(&proj, hf);

        let mut boxes = Vec::with_capacity(1 + s.rivals.len() + s.boost_pads.len());
        let [car_cx, car_bot, car_w, car_h] = self.player_car_rect();
        push_box(
            &mut boxes,
            classes,
            "player",
            [car_cx - car_w * 0.5, car_bot - car_h, car_cx + car_w * 0.5, car_bot],
            res,
        );

        for rv in &s.rivals {
            if let Some(([sx, sy, car_w, car_h], cy_clip)) =
                self.visible_rival_rect(&proj, &clip_y, rv, wf, hf)
            {
                push_box(
                    &mut boxes,
                    classes,
                    "rival",
                    [sx - car_w * 0.5, sy - car_h, sx + car_w * 0.5, sy.min(cy_clip)],
                    res,
                );
            }
        }

        if let Some(cid) = class_id_of(classes, "boost") {
            let hud_cutoff = (h / 16).max(3) + 2;
            for n in 0..DRAW_DIST {
                let (p0, p1) = (proj[n], proj[n + 1]);
                let Some((y_top, y_bot, dy_span)) = seg_y_span(p0, p1, clip_y[n], h) else { continue };
                if p0.seg_idx <= 1 {
                    continue;
                }
                let Some(bp) = s.boost_pads.iter().find(|bp| bp.seg == p0.seg_idx && bp.cooldown == 0) else {
                    continue;
                };
                let mut bounds = PxBounds::empty();
                for y in y_top.max(hud_cutoff)..y_bot {
                    let t = ((p0.sy - (y as f32 + 0.5)) / dy_span).clamp(0.0, 1.0);
                    let cx = p0.sx + (p1.sx - p0.sx) * t;
                    let rw = (p0.rw + (p1.rw - p0.rw) * t).max(1.0);
                    let (road_l, road_r) = (cx - rw, cx + rw);
                    let (x_lo, x_hi) = px_range(
                        (cx + (bp.lane_x - 0.24) * rw).max(road_l),
                        (cx + (bp.lane_x + 0.24) * rw).min(road_r),
                        w,
                    );
                    for x in x_lo..x_hi {
                        let fx = x as f32 + 0.5;
                        if fx >= road_l && fx <= road_r && ((fx - cx) / rw - bp.lane_x).abs() < 0.24 {
                            bounds.include(x, y);
                        }
                    }
                }
                bounds.push_to(&mut boxes, cid, res);
            }
        }
        boxes
    }
}

#[cfg(test)]
mod tests {
    use super::super::{BoostPad, ROAD_SEGS, Racer3dEnv, Rival, RoadSeg};
    use crate::world::boxes::env_entity_classes;
    use crate::world::env::{EnvConfig, Environment, class_id_of};

    #[test]
    fn hill_crest_occludes_rivals_and_boost_pads_and_omits_checkpoint() {
        let mut env = Racer3dEnv::new(EnvConfig { resolution: [128, 128], ..Default::default() });
        (env.s.player_x, env.s.player_z, env.s.last_steer) = (0.0, 0.0, 0.0);
        env.s.segments = (0..ROAD_SEGS)
            .map(|i| RoadSeg {
                curve: 0.0,
                elev: if i <= 6 {
                    i as f32 * 0.5
                } else if (7..=32).contains(&i) {
                    -4.5
                } else {
                    0.0
                },
            })
            .collect();
        let rival = |id, z, color| Rival {
            id,
            z,
            lane_x: 0.0,
            target_lane: 0.0,
            speed: 0.0,
            color,
            prev_screen: None,
        };
        env.s.rivals = vec![rival(10, 6.0, [245, 205, 40]), rival(11, 20.0, [230, 60, 185])];
        env.s.boost_pads =
            vec![BoostPad { id: 20, seg: 22, lane_x: 0.0, cooldown: 0, occupied: false, prev_screen: None }];

        let classes = env_entity_classes("racer3d").unwrap();
        let cid = |name| class_id_of(classes, name).unwrap();
        let boxes = env.render_boxes();
        assert!(boxes.iter().all(|b| b.class_id != cid("checkpoint")));
        assert_eq!(boxes.iter().filter(|b| b.class_id == cid("rival")).count(), 1);
        assert_eq!(boxes.iter().filter(|b| b.class_id == cid("boost")).count(), 0);
    }
}
