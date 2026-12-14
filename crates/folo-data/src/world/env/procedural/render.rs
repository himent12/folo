//! Deterministic, zero-`libm` raster renderer for [`super::ProceduralEnv`].

use super::sim::{SimState, SmRng};
use super::spec::{ProceduralBackdrop, ProceduralEnvSpec, ProceduralShape};
use crate::image::Image;
use crate::synthetic::raster::{Canvas, Paint, Prim};
use crate::world::env::{draw_hud_bar, entity_paint, fill_canvas_rect, flat_paint, rect_prim, rgb_f32};

const PROJECTILE_RGB: [u8; 3] = [245, 240, 95];
pub(crate) const ENTITY_MIN_RENDER_RADIUS: f32 = 1.5;
pub(crate) const PROJECTILE_MIN_RENDER_RADIUS: f32 = 1.2;
pub(crate) const PLAYER_MIN_RENDER_RADIUS: f32 = 2.0;
const RECT_HALF_SCALE: f32 = 0.92;

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    [a[0] * inv + b[0] * t, a[1] * inv + b[1] * t, a[2] * inv + b[2] * t]
}

/// Builds the cached static background (backdrop pattern + static walls) for `spec`.
pub(crate) fn build_bg_cache(spec: &ProceduralEnvSpec) -> Canvas {
    let (w, h) = (spec.resolution[0] as usize, spec.resolution[1] as usize);
    let mut canvas = Canvas::new(w, h);
    let bg = rgb_f32(spec.theme.background);
    let acc = rgb_f32(spec.theme.accent);
    let wall_rgb = rgb_f32(spec.theme.wall_color);

    match spec.theme.style {
        ProceduralBackdrop::Plain => {
            let top = lerp_rgb(bg, [0.0, 0.0, 0.0], 0.12);
            let bot = lerp_rgb(bg, acc, 0.08);
            for y in 0..h {
                let t = y as f32 / h.max(1) as f32;
                canvas.px[y * w..(y + 1) * w].fill(lerp_rgb(top, bot, t));
            }
        }
        ProceduralBackdrop::Grid => {
            canvas.px.fill(bg);
            let step = (w.min(h) / 8).max(6);
            let line = lerp_rgb(bg, acc, 0.35);
            for y in 0..h {
                if y % step == 0 {
                    canvas.px[y * w..(y + 1) * w].fill(line);
                } else {
                    let row = &mut canvas.px[y * w..(y + 1) * w];
                    let mut x = 0;
                    while x < w {
                        row[x] = line;
                        x += step;
                    }
                }
            }
            draw_border_frame(&mut canvas, lerp_rgb(bg, acc, 0.55));
        }
        ProceduralBackdrop::Arena => {
            let tile = (w.min(h) / 8).max(4);
            let alt = lerp_rgb(bg, acc, 0.16);
            for y in 0..h {
                for x in 0..w {
                    let even = ((x / tile) + (y / tile)).is_multiple_of(2);
                    canvas.px[y * w + x] = if even { bg } else { alt };
                }
            }
            let ring_r = w.min(h) as f32 * 0.24;
            canvas.draw(
                &[Prim::Annulus {
                    c: [w as f32 * 0.5, h as f32 * 0.5],
                    mid: ring_r,
                    half: (w.min(h) as f32 * 0.015).max(0.8),
                }],
                &flat_paint(lerp_rgb(bg, acc, 0.35)),
            );
            draw_border_frame(&mut canvas, lerp_rgb(bg, wall_rgb, 0.65));
        }
        ProceduralBackdrop::Road => {
            let verge = lerp_rgb(bg, [0.12, 0.28, 0.14], 0.45);
            let asphalt = lerp_rgb(bg, [0.05, 0.06, 0.08], 0.25);
            canvas.px.fill(verge);
            let rx0 = (w as f32 * 0.14).round() as usize;
            let rx1 = (w as f32 * 0.86).round() as usize;
            fill_canvas_rect(&mut canvas, rx0, 0, rx1, h, asphalt);
            let edge_w = (w / 48).max(1);
            let edge_col = lerp_rgb(asphalt, acc, 0.65);
            fill_canvas_rect(&mut canvas, rx0, 0, rx0 + edge_w, h, edge_col);
            fill_canvas_rect(&mut canvas, rx1.saturating_sub(edge_w), 0, rx1, h, edge_col);
            // Dashed centre lane divider.
            let dash_h = (h / 10).max(4);
            let cx0 = w / 2;
            let cx1 = (cx0 + edge_w).min(w);
            let mut y = 0;
            while y < h {
                fill_canvas_rect(&mut canvas, cx0, y, cx1, (y + dash_h / 2).min(h), acc);
                y += dash_h;
            }
        }
        ProceduralBackdrop::Corridor => {
            let floor = bg;
            let tile_col = lerp_rgb(bg, wall_rgb, 0.18);
            let panel = (w.min(h) / 6).max(6);
            for y in 0..h {
                for x in 0..w {
                    let stripe = (x % panel == 0) || (y % panel == 0);
                    canvas.px[y * w + x] = if stripe { tile_col } else { floor };
                }
            }
            let rail = (h / 14).max(3);
            fill_canvas_rect(&mut canvas, 0, 0, w, rail, lerp_rgb(bg, wall_rgb, 0.5));
            fill_canvas_rect(&mut canvas, 0, h.saturating_sub(rail), w, h, lerp_rgb(bg, wall_rgb, 0.5));
            let trim = lerp_rgb(wall_rgb, acc, 0.6);
            fill_canvas_rect(&mut canvas, 0, rail, w, (rail + 1).min(h), trim);
            fill_canvas_rect(&mut canvas, 0, h.saturating_sub(rail + 1), w, h.saturating_sub(rail), trim);
        }
        ProceduralBackdrop::Space => {
            let top = lerp_rgb(bg, [0.01, 0.01, 0.04], 0.55);
            let bot = lerp_rgb(bg, acc, 0.15);
            for y in 0..h {
                let t = y as f32 / h.max(1) as f32;
                canvas.px[y * w..(y + 1) * w].fill(lerp_rgb(top, bot, t));
            }
            let mut star_rng = SmRng::new(0x57A8_F1E1_D000_0001 ^ ((w as u64) << 16) ^ h as u64);
            let num_stars = ((w * h) / 140).clamp(16, 180);
            for _ in 0..num_stars {
                let sx = star_rng.below(w);
                let sy = star_rng.below(h);
                let bright = 0.45 + 0.55 * star_rng.f32();
                let tint = if star_rng.below(4) == 0 {
                    lerp_rgb([bright, bright, bright], acc, 0.45)
                } else {
                    [bright, bright, (bright * 1.05).min(1.0)]
                };
                canvas.px[sy * w + sx] = tint;
            }
        }
    }

    // Draw static walls directly into the background cache.
    let (wf, hf) = (w as f32, h as f32);
    for wall in &spec.walls {
        let x0 = (wall.x * wf).clamp(0.0, wf);
        let y0 = (wall.y * hf).clamp(0.0, hf);
        let x1 = ((wall.x + wall.w) * wf).clamp(0.0, wf);
        let y1 = ((wall.y + wall.h) * hf).clamp(0.0, hf);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let fill = if wall.deadly { lerp_rgb(wall_rgb, [0.95, 0.16, 0.16], 0.72) } else { wall_rgb };
        canvas.draw(
            &[rect_prim(x0, y0, x1, y1)],
            &Paint { color: fill, shade: 0.08, shadow: ([1.0, 1.0], 0.2), rim: 0.12 },
        );
        if wall.deadly {
            // Crisp bright hazard inner accent so deadly walls read unmistakably at 64x64.
            let inset = ((x1 - x0).min(y1 - y0) * 0.22).max(0.8);
            if x1 - x0 > inset * 2.0 && y1 - y0 > inset * 2.0 {
                canvas.draw(
                    &[rect_prim(x0 + inset, y0 + inset, x1 - inset, y1 - inset)],
                    &flat_paint([1.0, 0.42, 0.22]),
                );
            }
        }
    }

    canvas
}

fn draw_border_frame(canvas: &mut Canvas, color: [f32; 3]) {
    let (w, h) = (canvas.w, canvas.h);
    if w < 2 || h < 2 {
        return;
    }
    fill_canvas_rect(canvas, 0, 0, w, 1, color);
    fill_canvas_rect(canvas, 0, h - 1, w, h, color);
    fill_canvas_rect(canvas, 0, 0, 1, h, color);
    fill_canvas_rect(canvas, w - 1, 0, w, h, color);
}

/// Renders the live simulation state onto a copy of `bg_cache`, applying an optional precomputed RGB lighting LUT.
pub(crate) fn render_frame(
    spec: &ProceduralEnvSpec,
    state: &SimState,
    bg_cache: &Canvas,
    lighting_lut: Option<&[[u8; 256]; 3]>,
) -> Image {
    let mut canvas = Canvas::new(0, 0);
    canvas.copy_from(bg_cache);

    let (wf, hf) = (spec.resolution[0] as f32, spec.resolution[1] as f32);
    let scale = wf.min(hf);

    // 1. Entities.
    for e in &state.entities {
        if !e.active {
            continue;
        }
        let ent_spec = &spec.entities[e.spec_idx];
        let cx = e.x * wf;
        let cy = e.y * hf;
        let r = (ent_spec.radius * scale).max(ENTITY_MIN_RENDER_RADIUS);
        draw_shape(&mut canvas, ent_spec.shape, cx, cy, r, e.facing, ent_spec.color, false);
    }

    // 2. Projectiles.
    for p in &state.projectiles {
        let cx = p.x * wf;
        let cy = p.y * hf;
        let r = (p.r * scale).max(PROJECTILE_MIN_RENDER_RADIUS);
        canvas.draw(&[Prim::Disc { c: [cx, cy], r }], &flat_paint(rgb_f32(PROJECTILE_RGB)));
        canvas.draw(&[Prim::Disc { c: [cx, cy], r: (r * 0.55).max(0.6) }], &flat_paint([1.0, 1.0, 0.95]));
    }

    // 3. Player.
    let px = state.player_x * wf;
    let py = state.player_y * hf;
    let pr = (spec.player.radius * scale).max(PLAYER_MIN_RENDER_RADIUS);
    draw_shape(&mut canvas, spec.player.shape, px, py, pr, state.player_facing, spec.player.color, true);

    // 4. Subtle player HP bar when max HP > 1.
    if spec.player.hp > 1 {
        let (w, h) = (spec.resolution[0] as usize, spec.resolution[1] as usize);
        let bar_w = (w as f32 * 0.28).round().max(10.0) as usize;
        let bar_h = (h / 24).max(2);
        let x0 = 2usize.min(w.saturating_sub(bar_w));
        let y0 = 2usize.min(h.saturating_sub(bar_h));
        let frac = state.player_hp as f32 / spec.player.hp as f32;
        let fg = if frac > 0.5 {
            [0.24, 0.88, 0.45]
        } else if frac > 0.25 {
            [0.95, 0.76, 0.20]
        } else {
            [0.95, 0.24, 0.24]
        };
        draw_hud_bar(&mut canvas, [x0, y0, bar_w, bar_h], frac, [0.12, 0.14, 0.18], fg);
    }

    let mut img = canvas.to_image_clean();
    if let Some(lut) = lighting_lut {
        for px in img.data.as_chunks_mut::<3>().0 {
            px[0] = lut[0][px[0] as usize];
            px[1] = lut[1][px[1] as usize];
            px[2] = lut[2][px[2] as usize];
        }
    }
    img
}

#[inline]
fn triangle_verts(cx: f32, cy: f32, r: f32, facing: [f32; 2]) -> [[f32; 2]; 3] {
    let (fx, fy) = (facing[0], facing[1]);
    let (px, py) = (-fy, fx);
    let tip = [cx + fx * r, cy + fy * r];
    let left = [cx - fx * r * 0.82 + px * r * 0.82, cy - fy * r * 0.82 + py * r * 0.82];
    let right = [cx - fx * r * 0.82 - px * r * 0.82, cy - fy * r * 0.82 - py * r * 0.82];
    [tip, left, right]
}

#[inline]
fn diamond_verts(cx: f32, cy: f32, r: f32) -> [[f32; 2]; 4] {
    [[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]]
}

#[inline]
fn ring_params(r: f32) -> (f32, f32) {
    (r * 0.72, (r * 0.28).max(0.9))
}

#[inline]
fn ship_verts(cx: f32, cy: f32, r: f32, facing: [f32; 2]) -> [[f32; 2]; 4] {
    let (fx, fy) = (facing[0], facing[1]);
    let (px, py) = (-fy, fx);
    let nose = [cx + fx * r, cy + fy * r];
    let wing_l = [cx - fx * r * 0.78 + px * r * 0.90, cy - fy * r * 0.78 + py * r * 0.90];
    let notch = [cx - fx * r * 0.35, cy - fy * r * 0.35];
    let wing_r = [cx - fx * r * 0.78 - px * r * 0.90, cy - fy * r * 0.78 - py * r * 0.90];
    [nose, wing_l, notch, wing_r]
}

#[inline]
fn ship_cockpit(cx: f32, cy: f32, r: f32, facing: [f32; 2]) -> ([f32; 2], f32) {
    ([cx + facing[0] * r * 0.12, cy + facing[1] * r * 0.12], (r * 0.22).max(0.8))
}

#[inline]
fn car_body_verts(cx: f32, cy: f32, r: f32, facing: [f32; 2]) -> [[f32; 2]; 4] {
    let (fx, fy) = (facing[0], facing[1]);
    let (px, py) = (-fy, fx);
    let hl = r * 0.95;
    let hw = r * 0.62;
    let fl = [cx + fx * hl + px * hw, cy + fy * hl + py * hw];
    let fr = [cx + fx * hl - px * hw, cy + fy * hl - py * hw];
    let br = [cx - fx * hl - px * hw, cy - fy * hl - py * hw];
    let bl = [cx - fx * hl + px * hw, cy - fy * hl + py * hw];
    [fl, fr, br, bl]
}

#[inline]
fn car_headlights(cx: f32, cy: f32, r: f32, facing: [f32; 2]) -> ([f32; 2], [f32; 2], f32) {
    let (fx, fy) = (facing[0], facing[1]);
    let (px, py) = (-fy, fx);
    let hl = r * 0.95;
    let hw = r * 0.62;
    let hr = (r * 0.16).max(0.7);
    let h_off = hl * 0.88;
    let hw_off = hw * 0.55;
    (
        [cx + fx * h_off + px * hw_off, cy + fy * h_off + py * hw_off],
        [cx + fx * h_off - px * hw_off, cy + fy * h_off - py * hw_off],
        hr,
    )
}

#[inline]
fn has_player_pip(shape: ProceduralShape) -> bool {
    matches!(
        shape,
        ProceduralShape::Circle | ProceduralShape::Rect | ProceduralShape::Diamond | ProceduralShape::Ring
    )
}

#[inline]
fn player_pip(cx: f32, cy: f32, r: f32, facing: [f32; 2]) -> ([f32; 2], f32) {
    ([cx + facing[0] * r * 0.48, cy + facing[1] * r * 0.48], (r * 0.22).max(0.8))
}

#[inline]
fn disc_bounds(c: [f32; 2], r: f32) -> [f32; 4] {
    [c[0] - r, c[1] - r, c[0] + r, c[1] + r]
}

#[inline]
fn poly_bounds(pts: &[[f32; 2]]) -> [f32; 4] {
    let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for p in pts {
        b[0] = b[0].min(p[0]);
        b[1] = b[1].min(p[1]);
        b[2] = b[2].max(p[0]);
        b[3] = b[3].max(p[1]);
    }
    b
}

#[inline]
fn union_bounds(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

/// Computes exact clamped axis-aligned pixel bounds `[x0, y0, x1, y1]` for a rendered shape
/// using the exact primitive vertices, discs, orientation, and minimum pixel radius of [`draw_shape`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn shape_pixel_bounds(
    shape: ProceduralShape,
    x: f32,
    y: f32,
    radius: f32,
    min_radius_px: f32,
    facing: [f32; 2],
    is_player: bool,
    res: [u32; 2],
) -> [f32; 4] {
    let (wf, hf) = (res[0] as f32, res[1] as f32);
    let cx = x * wf;
    let cy = y * hf;
    let r = (radius * wf.min(hf)).max(min_radius_px);

    let mut b = match shape {
        ProceduralShape::Circle => disc_bounds([cx, cy], r),
        ProceduralShape::Rect => {
            let h = r * RECT_HALF_SCALE;
            [cx - h, cy - h, cx + h, cy + h]
        }
        ProceduralShape::Triangle => poly_bounds(&triangle_verts(cx, cy, r, facing)),
        ProceduralShape::Diamond => poly_bounds(&diamond_verts(cx, cy, r)),
        ProceduralShape::Ring => {
            let (mid, half) = ring_params(r);
            disc_bounds([cx, cy], mid + half)
        }
        ProceduralShape::Ship => {
            let body = poly_bounds(&ship_verts(cx, cy, r, facing));
            let (cc, cr) = ship_cockpit(cx, cy, r, facing);
            union_bounds(body, disc_bounds(cc, cr))
        }
        ProceduralShape::Car => {
            let body = poly_bounds(&car_body_verts(cx, cy, r, facing));
            let (hl_c, hr_c, hr) = car_headlights(cx, cy, r, facing);
            union_bounds(union_bounds(body, disc_bounds(hl_c, hr)), disc_bounds(hr_c, hr))
        }
    };

    if is_player && has_player_pip(shape) {
        let (pc, pr) = player_pip(cx, cy, r, facing);
        b = union_bounds(b, disc_bounds(pc, pr));
    }

    [b[0].clamp(0.0, wf), b[1].clamp(0.0, hf), b[2].clamp(0.0, wf), b[3].clamp(0.0, hf)]
}

#[allow(clippy::too_many_arguments)]
fn draw_shape(
    canvas: &mut Canvas,
    shape: ProceduralShape,
    cx: f32,
    cy: f32,
    r: f32,
    facing: [f32; 2],
    color: [u8; 3],
    is_player: bool,
) {
    let (fx, fy) = (facing[0], facing[1]);
    let (px, py) = (-fy, fx);
    let paint = entity_paint(color, 0.08);

    match shape {
        ProceduralShape::Circle => {
            canvas.draw(&[Prim::Disc { c: [cx, cy], r }], &paint);
        }
        ProceduralShape::Rect => {
            let h = r * RECT_HALF_SCALE;
            canvas.draw(&[rect_prim(cx - h, cy - h, cx + h, cy + h)], &paint);
        }
        ProceduralShape::Triangle => {
            canvas.draw(&[Prim::Poly(triangle_verts(cx, cy, r, facing).to_vec())], &paint);
        }
        ProceduralShape::Diamond => {
            canvas.draw(&[Prim::Poly(diamond_verts(cx, cy, r).to_vec())], &paint);
        }
        ProceduralShape::Ring => {
            let (mid, half) = ring_params(r);
            canvas.draw(&[Prim::Annulus { c: [cx, cy], mid, half }], &paint);
        }
        ProceduralShape::Ship => {
            canvas.draw(&[Prim::Poly(ship_verts(cx, cy, r, facing).to_vec())], &paint);
            // Bright cockpit accent.
            let (cc, cr) = ship_cockpit(cx, cy, r, facing);
            canvas.draw(&[Prim::Disc { c: cc, r: cr }], &flat_paint([0.92, 0.98, 1.0]));
        }
        ProceduralShape::Car => {
            canvas.draw(&[Prim::Poly(car_body_verts(cx, cy, r, facing).to_vec())], &paint);
            // Windshield near the front.
            let hw = r * 0.62;
            let wf0 = r * 0.15;
            let wf1 = r * 0.52;
            let ww = hw * 0.76;
            let wfl = [cx + fx * wf1 + px * ww, cy + fy * wf1 + py * ww];
            let wfr = [cx + fx * wf1 - px * ww, cy + fy * wf1 - py * ww];
            let wbr = [cx + fx * wf0 - px * ww, cy + fy * wf0 - py * ww];
            let wbl = [cx + fx * wf0 + px * ww, cy + fy * wf0 + py * ww];
            canvas.draw(&[Prim::Poly(vec![wfl, wfr, wbr, wbl])], &flat_paint([0.14, 0.22, 0.30]));
            // Headlights.
            let (hl_c, hr_c, hr) = car_headlights(cx, cy, r, facing);
            canvas.draw(
                &[Prim::Disc { c: hl_c, r: hr }, Prim::Disc { c: hr_c, r: hr }],
                &flat_paint([1.0, 0.98, 0.72]),
            );
        }
    }

    // Subtle heading indicator pip on symmetric player silhouettes so orientation is visually legible.
    if is_player && has_player_pip(shape) {
        let (pc, pr) = player_pip(cx, cy, r, facing);
        canvas.draw(&[Prim::Disc { c: pc, r: pr }], &flat_paint([0.96, 0.99, 1.0]));
    }
}
