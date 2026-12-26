//! `arena` synthetic environment: controllable cyan player disc with thrust chevron, elastic bouncing shapes,
//! collectible golden stars (`+1.0` + respawn), static obstacles, and top HUD score bar.
//!
//! Zero `libm` calls: uses only IEEE basic ops and `synthetic::math::sin_cos`.

use crate::image::Image;
use crate::synthetic::math;
use crate::synthetic::raster::{Canvas, Paint, Prim};
use crate::world::env::{
    EnvBase, EnvConfig, Environment, bounce_in_bounds, clone_bg, continuous_space, discrete_space, dist2,
    draw_hud_bar, empty_bg, entity, fill_canvas_rect, flat_paint, impl_env_common, rgb_f32, step_out,
};
use crate::world::types::{Action, ActionSpace, DoneFlag, StepInfo, StepOut, event};
use std::f32::consts::PI;

const PLAYER_RGB: [u8; 3] = [30, 225, 245];
const STAR_RGB: [u8; 3] = [250, 210, 35];
const OBSTACLE_RGB: [u8; 3] = [115, 130, 150];
const BOUNCER_RGBS: [[u8; 3]; 4] = [
    [235, 65, 175], // magenta
    [75, 225, 90],  // lime
    [245, 115, 55], // coral
    [155, 95, 245], // violet
];

#[derive(Clone)]
struct Body {
    id: u32,
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    r: f32,
    color: [u8; 3],
    shape_sides: u8,
}

#[derive(Clone)]
struct Star {
    id: u32,
    x: f32,
    y: f32,
    r: f32,
}

#[derive(Clone)]
struct Obstacle {
    id: u32,
    x: f32,
    y: f32,
    r: f32,
}

#[derive(Clone, Default)]
struct ArenaState {
    player_x: f32,
    player_y: f32,
    player_vx: f32,
    player_vy: f32,
    player_r: f32,
    thrust_dir: [f32; 2],
    bouncers: Vec<Body>,
    stars: Vec<Star>,
    obstacles: Vec<Obstacle>,
}

/// Interactive 2D physics arena with elastic collisions and star collection.
#[derive(Clone)]
pub struct ArenaEnv {
    base: EnvBase,
    continuous: bool,
    s: ArenaState,
    bg_cache: std::sync::Arc<Canvas>,
}

impl ArenaEnv {
    /// Creates a new `arena` environment (default: 9-way discrete action space).
    pub fn new(cfg: EnvConfig) -> Self {
        let continuous = cfg.continuous.unwrap_or(false);
        let mut env =
            ArenaEnv { base: EnvBase::new(cfg), continuous, s: ArenaState::default(), bg_cache: empty_bg() };
        env.reset(0);
        env
    }

    fn play_bounds(&self) -> (f32, f32, f32, f32) {
        let (w, h) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let margin = (w.min(h) * 0.04).max(3.0);
        let top = (h * 0.09).max(margin + 4.0);
        (margin, top, w - margin, h - margin)
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.base.cfg.resolution[0] as usize, self.base.cfg.resolution[1] as usize);
        let mut c = Canvas::new(w, h);
        let tile = (w.min(h) / 8).max(4);
        for y in 0..h {
            for x in 0..w {
                let dark = ((x / tile) + (y / tile)).is_multiple_of(2);
                c.px[y * w + x] = if dark { [0.11, 0.13, 0.17] } else { [0.14, 0.16, 0.21] };
            }
        }
        let (x0, y0, x1, y1) = self.play_bounds();
        let (ix0, iy0, ix1, iy1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
        let wall = [0.22, 0.26, 0.33];
        fill_canvas_rect(&mut c, 0, 0, w, iy0, [0.08, 0.10, 0.13]);
        fill_canvas_rect(&mut c, 0, iy0, ix0, h, wall);
        fill_canvas_rect(&mut c, ix1, iy0, w, h, wall);
        fill_canvas_rect(&mut c, 0, iy1, w, h, wall);
        fill_canvas_rect(&mut c, ix0, iy0.saturating_sub(2), ix1, iy0, wall);
        for obs in &self.s.obstacles {
            c.draw(
                &[Prim::Disc { c: [obs.x, obs.y], r: obs.r }],
                &Paint { color: rgb_f32(OBSTACLE_RGB), shade: 0.08, shadow: ([1.5, 1.5], 0.2), rim: 0.12 },
            );
        }
        self.bg_cache = std::sync::Arc::new(c);
    }

    fn spawn_clear_pos(&mut self, r: f32) -> (f32, f32) {
        let (x0, y0, x1, y1) = self.play_bounds();
        let pad = r + 3.0;
        let (lo_x, hi_x) = (x0 + pad, (x1 - pad).max(x0 + pad + 1.0));
        let (lo_y, hi_y) = (y0 + pad, (y1 - pad).max(y0 + pad + 1.0));
        let s = &self.s;
        for _ in 0..32 {
            let (x, y) = (self.base.rng.uniform(lo_x, hi_x), self.base.rng.uniform(lo_y, hi_y));
            let clear = |ox, oy, or, gap| {
                let d = r + or + gap;
                dist2(x, y, ox, oy) > d * d
            };
            if clear(s.player_x, s.player_y, s.player_r, 6.0)
                && s.obstacles.iter().all(|o| clear(o.x, o.y, o.r, 4.0))
                && s.bouncers.iter().all(|b| clear(b.x, b.y, b.r, 4.0))
                && s.stars.iter().all(|st| clear(st.x, st.y, st.r, 6.0))
            {
                return (x, y);
            }
        }
        (self.base.rng.uniform(lo_x, hi_x), self.base.rng.uniform(lo_y, hi_y))
    }

    fn parse_accel(&self, action: &Action) -> (f32, f32) {
        match action {
            Action::Discrete(a) => {
                const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
                match a {
                    1 => (0.0, -1.0),
                    2 => (0.0, 1.0),
                    3 => (-1.0, 0.0),
                    4 => (1.0, 0.0),
                    5 => (-D, -D),
                    6 => (D, -D),
                    7 => (-D, D),
                    8 => (D, D),
                    _ => (0.0, 0.0),
                }
            }
            Action::Continuous(v) => {
                let ax = v.first().copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                let ay = v.get(1).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                let mag = (ax * ax + ay * ay).sqrt();
                if mag > 1.0 { (ax / mag, ay / mag) } else { (ax, ay) }
            }
        }
    }
}

fn star_poly(cx: f32, cy: f32, r: f32) -> Prim {
    Prim::Poly(
        (0..10)
            .map(|i| {
                let (s, c) = math::sin_cos(-PI * 0.5 + PI * i as f32 / 5.0);
                let rr = if i % 2 == 0 { r } else { r * 0.45 };
                [cx + rr * c, cy + rr * s]
            })
            .collect(),
    )
}

fn reg_poly(cx: f32, cy: f32, r: f32, sides: u8, phase: f32) -> Prim {
    let n = sides as usize;
    Prim::Poly(
        (0..n)
            .map(|i| {
                let (s, c) = math::sin_cos(phase + 2.0 * PI * i as f32 / n as f32);
                [cx + r * c, cy + r * s]
            })
            .collect(),
    )
}

type CircleMut<'a> = (&'a mut f32, &'a mut f32, &'a mut f32, &'a mut f32, f32);

fn bounce_circle_circle(
    (ax, ay, avx, avy, ar): CircleMut<'_>,
    (bx, by, bvx, bvy, br): CircleMut<'_>,
) -> bool {
    let ((dx, dy), min_d) = ((*bx - *ax, *by - *ay), ar + br);
    let d2 = dx * dx + dy * dy;
    if d2 >= min_d * min_d {
        return false;
    }
    let d = d2.sqrt().max(1e-4);
    let ((nx, ny), overlap) = ((dx / d, dy / d), 0.5 * (min_d - d) + 0.05);
    (*ax, *ay, *bx, *by) = (*ax - nx * overlap, *ay - ny * overlap, *bx + nx * overlap, *by + ny * overlap);
    let vn = (*bvx - *avx) * nx + (*bvy - *avy) * ny;
    if vn < 0.0 {
        (*avx, *avy, *bvx, *bvy) = (*avx + vn * nx, *avy + vn * ny, *bvx - vn * nx, *bvy - vn * ny);
    }
    true
}

fn bounce_static_obs(x: &mut f32, y: &mut f32, vx: &mut f32, vy: &mut f32, r: f32, obs: &Obstacle) -> bool {
    let ((dx, dy), min_d) = ((*x - obs.x, *y - obs.y), r + obs.r);
    let d2 = dx * dx + dy * dy;
    if d2 >= min_d * min_d {
        return false;
    }
    let d = d2.sqrt().max(1e-4);
    let (nx, ny) = (dx / d, dy / d);
    (*x, *y) = (obs.x + nx * (min_d + 0.05), obs.y + ny * (min_d + 0.05));
    let vn = *vx * nx + *vy * ny;
    if vn < 0.0 {
        (*vx, *vy) = (*vx - 2.0 * vn * nx, *vy - 2.0 * vn * ny);
    }
    true
}

impl Environment for ArenaEnv {
    impl_env_common!("arena");

    fn action_space(&self) -> ActionSpace {
        if self.continuous {
            continuous_space(&["ax", "ay"], &[-1.0, -1.0], &[1.0, 1.0])
        } else {
            discrete_space(&[
                "noop",
                "up",
                "down",
                "left",
                "right",
                "up_left",
                "up_right",
                "down_left",
                "down_right",
            ])
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.base.reset(seed, 0xA8E4_A001);
        let scale = self.base.cfg.resolution[0].min(self.base.cfg.resolution[1]) as f32;
        let (x0, y0, x1, y1) = self.play_bounds();
        self.s = ArenaState {
            player_x: (x0 + x1) * 0.5,
            player_y: (y0 + y1) * 0.5,
            player_r: (scale * 0.065).max(3.5),
            thrust_dir: [1.0, 0.0],
            ..Default::default()
        };

        let n_obs = 1 + self.base.rng.below(2);
        let obs_r = (scale * 0.06).max(3.5);
        for i in 0..n_obs {
            let (ox, oy) = self.spawn_clear_pos(obs_r);
            self.s.obstacles.push(Obstacle { id: 20 + i as u32, x: ox, y: oy, r: obs_r });
        }

        let n_bouncers = 2 + self.base.rng.below(3);
        let (br, speed) = ((scale * 0.055).max(3.0), scale * 0.028);
        for i in 0..n_bouncers {
            let (bx, by) = self.spawn_clear_pos(br);
            let (sv, cv) = math::sin_cos(self.base.rng.uniform(0.0, 2.0 * PI));
            self.s.bouncers.push(Body {
                id: 1 + i as u32,
                x: bx,
                y: by,
                vx: cv * speed,
                vy: sv * speed,
                r: br,
                color: BOUNCER_RGBS[i % BOUNCER_RGBS.len()],
                shape_sides: [0, 4, 3, 6][i % 4],
            });
        }

        let n_stars = 1 + self.base.rng.below(2);
        let sr = (scale * 0.058).max(3.5);
        for i in 0..n_stars {
            let (sx, sy) = self.spawn_clear_pos(sr);
            self.s.stars.push(Star { id: 10 + i as u32, x: sx, y: sy, r: sr });
        }

        self.build_bg_cache();
        step_out(self, 0.0, DoneFlag::Running)
    }

    fn step(&mut self, action: &Action) -> StepOut {
        self.base.step_count += 1;
        let scale = self.base.cfg.resolution[0].min(self.base.cfg.resolution[1]) as f32;
        let (accel_gain, max_speed) = (scale * 0.015, scale * 0.055);
        let (ax, ay) = self.parse_accel(action);
        let (x0, y0, x1, y1) = self.play_bounds();
        let bounds = [x0, y0, x1, y1];
        let s = &mut self.s;
        if ax * ax + ay * ay > 1e-4 {
            let m = (ax * ax + ay * ay).sqrt();
            s.thrust_dir = [ax / m, ay / m];
        }
        s.player_vx = (s.player_vx + ax * accel_gain) * 0.86;
        s.player_vy = (s.player_vy + ay * accel_gain) * 0.86;
        let p_spd = (s.player_vx * s.player_vx + s.player_vy * s.player_vy).sqrt();
        if p_spd > max_speed {
            s.player_vx *= max_speed / p_spd;
            s.player_vy *= max_speed / p_spd;
        }
        s.player_x += s.player_vx;
        s.player_y += s.player_vy;

        let (mut events, mut reward) = (event::NONE, 0.0f32);
        if bounce_in_bounds(
            &mut s.player_x,
            &mut s.player_y,
            &mut s.player_vx,
            &mut s.player_vy,
            s.player_r,
            bounds,
            0.7,
        ) {
            events |= event::WALL_BOUNCE;
        }
        for obs in &s.obstacles {
            if bounce_static_obs(
                &mut s.player_x,
                &mut s.player_y,
                &mut s.player_vx,
                &mut s.player_vy,
                s.player_r,
                obs,
            ) {
                events |= event::WALL_BOUNCE;
            }
        }
        for b in &mut s.bouncers {
            b.x += b.vx;
            b.y += b.vy;
            if bounce_in_bounds(&mut b.x, &mut b.y, &mut b.vx, &mut b.vy, b.r, bounds, 1.0) {
                events |= event::WALL_BOUNCE;
            }
            for obs in &s.obstacles {
                if bounce_static_obs(&mut b.x, &mut b.y, &mut b.vx, &mut b.vy, b.r, obs) {
                    events |= event::WALL_BOUNCE;
                }
            }
        }
        for b in &mut s.bouncers {
            if bounce_circle_circle(
                (&mut s.player_x, &mut s.player_y, &mut s.player_vx, &mut s.player_vy, s.player_r),
                (&mut b.x, &mut b.y, &mut b.vx, &mut b.vy, b.r),
            ) {
                events |= event::COLLISION;
            }
        }
        for i in 0..s.bouncers.len() {
            for j in (i + 1)..s.bouncers.len() {
                let (left, right) = s.bouncers.split_at_mut(j);
                let (a, b) = (&mut left[i], &mut right[0]);
                if bounce_circle_circle(
                    (&mut a.x, &mut a.y, &mut a.vx, &mut a.vy, a.r),
                    (&mut b.x, &mut b.y, &mut b.vx, &mut b.vy, b.r),
                ) {
                    events |= event::COLLISION;
                }
            }
        }

        let collected: Vec<usize> = s
            .stars
            .iter()
            .enumerate()
            .filter_map(|(i, st)| {
                let cr = s.player_r + st.r;
                (dist2(s.player_x, s.player_y, st.x, st.y) <= cr * cr).then_some(i)
            })
            .collect();
        for i in collected {
            self.base.award(&mut reward, &mut events, 1.0, event::COLLECT);
            let sr = self.s.stars[i].r;
            (self.s.stars[i].x, self.s.stars[i].y) = self.spawn_clear_pos(sr);
        }

        let done = self.base.finish(events, DoneFlag::Running);
        step_out(self, reward, done)
    }

    fn render(&self) -> Image {
        let s = &self.s;
        let mut canvas = clone_bg(&self.bg_cache);

        let (w, h) = (self.base.cfg.resolution[0] as usize, self.base.cfg.resolution[1] as usize);
        let bar_h = (h / 24).max(2);
        let bar_y0 = ((h as f32 * 0.045) as usize).saturating_sub(bar_h / 2).max(1);
        let bar_x0 = (w / 16).max(3);
        draw_hud_bar(
            &mut canvas,
            [bar_x0, bar_y0, w.saturating_sub(bar_x0 * 2), bar_h],
            self.base.score / 10.0,
            [0.18, 0.21, 0.27],
            rgb_f32(STAR_RGB),
        );

        for st in &s.stars {
            canvas.draw(
                &[star_poly(st.x, st.y, st.r)],
                &Paint { color: rgb_f32(STAR_RGB), shade: 0.06, shadow: ([1.0, 1.0], 0.15), rim: 0.06 },
            );
        }
        for b in &s.bouncers {
            let prim = if b.shape_sides == 0 {
                Prim::Disc { c: [b.x, b.y], r: b.r }
            } else {
                reg_poly(b.x, b.y, b.r, b.shape_sides, 0.4)
            };
            canvas.draw(
                &[prim],
                &Paint { color: rgb_f32(b.color), shade: 0.06, shadow: ([1.0, 1.0], 0.18), rim: 0.06 },
            );
        }
        canvas.draw(
            &[Prim::Disc { c: [s.player_x, s.player_y], r: s.player_r }],
            &Paint { color: rgb_f32(PLAYER_RGB), shade: 0.06, shadow: ([1.0, 1.5], 0.2), rim: 0.06 },
        );
        let (dx, dy) = (s.thrust_dir[0], s.thrust_dir[1]);
        let ((px, py), r) = ((-dy, dx), s.player_r);
        let tip = [s.player_x + dx * r * 0.72, s.player_y + dy * r * 0.72];
        let left = [s.player_x - dx * r * 0.35 + px * r * 0.42, s.player_y - dy * r * 0.35 + py * r * 0.42];
        let right = [s.player_x - dx * r * 0.35 - px * r * 0.42, s.player_y - dy * r * 0.35 - py * r * 0.42];
        canvas.draw(&[Prim::Poly(vec![tip, left, right])], &flat_paint([0.95, 0.99, 1.0]));

        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let s = &self.s;
        let mut entities = Vec::with_capacity(1 + s.bouncers.len() + s.stars.len() + s.obstacles.len());
        entities.push(entity(
            0,
            "player",
            [s.player_x, s.player_y],
            [s.player_vx, s.player_vy],
            s.player_r,
            PLAYER_RGB,
            true,
        ));
        for b in &s.bouncers {
            entities.push(entity(b.id, "bouncer", [b.x, b.y], [b.vx, b.vy], b.r, b.color, true));
        }
        for st in &s.stars {
            entities.push(entity(st.id, "star", [st.x, st.y], [0.0, 0.0], st.r, STAR_RGB, true));
        }
        for o in &s.obstacles {
            entities.push(entity(o.id, "obstacle", [o.x, o.y], [0.0, 0.0], o.r, OBSTACLE_RGB, true));
        }
        self.base.step_info(entities)
    }
}
