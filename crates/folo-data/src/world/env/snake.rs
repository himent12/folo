//! `snake` synthetic arcade environment: grid-based Snake on a dark board with a glowing border,
//! bright green head, emerald body segments, and a pulsing red apple.
//!
//! Discrete actions: `["noop", "up", "down", "left", "right"]` (preventing instant 180° reversal).
//! Rewards: `+1.0` eating apple (grows snake, deterministic respawn), potential-based shaping
//! (`+0.02` moving closer to apple, `-0.02` moving farther), `-1.0` wall or self collision
//! ([`DoneFlag::Terminated`]).
//!
//! Zero `libm` calls: uses only IEEE basic ops (`+ - * / sqrt`).

use crate::image::Image;
use crate::rng::Rng;
use crate::synthetic::raster::{Canvas, Paint, Prim};
use crate::world::env::{EnvConfig, Environment, fill_canvas_rect, rgb_f32};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};
use std::collections::VecDeque;

const GRID_COLS: i32 = 12;
const GRID_ROWS: i32 = 12;

const HEAD_RGB: [u8; 3] = [65, 245, 95];
const BODY_RGB: [u8; 3] = [20, 155, 85];
const APPLE_RGB: [u8; 3] = [245, 55, 65];
const HUD_BAR_RGB: [f32; 3] = [0.60, 0.78, 0.88];

/// Interactive grid-based Snake arcade environment.
#[derive(Clone)]
pub struct SnakeEnv {
    cfg: EnvConfig,
    rng: Rng,
    step_count: u32,
    score: f32,
    apples_eaten: u32,
    last_events: u32,
    done: DoneFlag,
    /// Front is the head, back is the tail.
    segments: VecDeque<(i32, i32)>,
    dir: (i32, i32),
    apple: Option<(i32, i32)>,
    bg_cache: std::sync::Arc<Canvas>,
}

impl SnakeEnv {
    /// Creates a new `snake` environment (5-way discrete action space).
    pub fn new(cfg: EnvConfig) -> Self {
        let [w, h] = cfg.resolution;
        let mut env = SnakeEnv {
            cfg,
            rng: Rng::new(0),
            step_count: 0,
            score: 0.0,
            apples_eaten: 0,
            last_events: event::NONE,
            done: DoneFlag::Running,
            segments: VecDeque::new(),
            dir: (1, 0),
            apple: None,
            bg_cache: std::sync::Arc::new(Canvas::new(w as usize, h as usize)),
        };
        env.reset(0);
        env
    }

    fn board_rect(&self) -> (f32, f32, f32, f32) {
        let (w, h) = (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32);
        let border = (w.min(h) * 0.045).max(2.0);
        let top = (h * 0.11).max(border + 4.0);
        let x0 = border;
        let x1 = (w - border).max(x0 + GRID_COLS as f32);
        let y0 = top;
        let y1 = (h - border).max(y0 + GRID_ROWS as f32);
        (x0, y0, x1, y1)
    }

    fn cell_size(&self) -> (f32, f32) {
        let (x0, y0, x1, y1) = self.board_rect();
        ((x1 - x0) / GRID_COLS as f32, (y1 - y0) / GRID_ROWS as f32)
    }

    fn cell_center(&self, gx: i32, gy: i32) -> (f32, f32) {
        let (x0, y0, _, _) = self.board_rect();
        let (cw, ch) = self.cell_size();
        (x0 + (gx as f32 + 0.5) * cw, y0 + (gy as f32 + 0.5) * ch)
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.cfg.resolution[0] as usize, self.cfg.resolution[1] as usize);
        let mut c = Canvas::new(w, h);
        // Dark obsidian backdrop.
        c.px.fill([0.04, 0.05, 0.08]);
        let (bx0, by0, bx1, by1) = self.board_rect();
        let (cw, ch) = self.cell_size();

        // Outer glowing teal border around board.
        let glow_pad = (w.min(h) / 36).max(1);
        let x0 = bx0.floor() as usize;
        let y0 = by0.floor() as usize;
        let x1 = (bx1.ceil() as usize).min(w);
        let y1 = (by1.ceil() as usize).min(h);
        fill_canvas_rect(
            &mut c,
            x0.saturating_sub(glow_pad * 2),
            y0.saturating_sub(glow_pad * 2),
            (x1 + glow_pad * 2).min(w),
            (y1 + glow_pad * 2).min(h),
            [0.10, 0.24, 0.34],
        );
        fill_canvas_rect(
            &mut c,
            x0.saturating_sub(glow_pad),
            y0.saturating_sub(glow_pad),
            (x1 + glow_pad).min(w),
            (y1 + glow_pad).min(h),
            [0.20, 0.54, 0.72],
        );

        // Top HUD header strip.
        fill_canvas_rect(&mut c, 0, 0, w, y0.saturating_sub(glow_pad), [0.04, 0.05, 0.09]);

        // Subtle checkerboard grid tiles inside board.
        for gy in 0..GRID_ROWS {
            for gx in 0..GRID_COLS {
                let tx0 = (bx0 + gx as f32 * cw).round() as usize;
                let ty0 = (by0 + gy as f32 * ch).round() as usize;
                let tx1 = (bx0 + (gx + 1) as f32 * cw).round().min(w as f32) as usize;
                let ty1 = (by0 + (gy + 1) as f32 * ch).round().min(h as f32) as usize;
                let col = if (gx + gy) % 2 == 0 { [0.06, 0.08, 0.11] } else { [0.08, 0.10, 0.14] };
                fill_canvas_rect(&mut c, tx0, ty0, tx1, ty1, col);
            }
        }

        self.bg_cache = std::sync::Arc::new(c);
    }

    fn spawn_apple(&mut self) -> Option<(i32, i32)> {
        let mut free = Vec::with_capacity((GRID_COLS * GRID_ROWS) as usize);
        for gy in 0..GRID_ROWS {
            for gx in 0..GRID_COLS {
                if !self.segments.contains(&(gx, gy)) {
                    free.push((gx, gy));
                }
            }
        }
        if free.is_empty() {
            None
        } else {
            let idx = self.rng.below(free.len());
            Some(free[idx])
        }
    }

    fn parse_dir(&self, action: &Action) -> Option<(i32, i32)> {
        match action {
            Action::Discrete(a) => match a {
                1 => Some((0, -1)), // up
                2 => Some((0, 1)),  // down
                3 => Some((-1, 0)), // left
                4 => Some((1, 0)),  // right
                _ => None,          // noop
            },
            Action::Continuous(v) => {
                let dx = v.first().copied().unwrap_or(0.0);
                let dy = v.get(1).copied().unwrap_or(0.0);
                if dx.abs() < 0.25 && dy.abs() < 0.25 {
                    None
                } else if dx.abs() >= dy.abs() {
                    Some((if dx > 0.0 { 1 } else { -1 }, 0))
                } else {
                    Some((0, if dy > 0.0 { 1 } else { -1 }))
                }
            }
        }
    }
}

fn rect_prim(x0: f32, y0: f32, x1: f32, y1: f32) -> Prim {
    Prim::Poly(vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
}

impl Environment for SnakeEnv {
    fn name(&self) -> &'static str {
        "snake"
    }

    fn resolution(&self) -> [u32; 2] {
        self.cfg.resolution
    }

    fn fps(&self) -> f32 {
        self.cfg.fps
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete {
            names: vec!["noop".into(), "up".into(), "down".into(), "left".into(), "right".into()],
        }
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.rng = Rng::derive(&[seed, 0x5A4E_0001]);
        self.step_count = 0;
        self.score = 0.0;
        self.apples_eaten = 0;
        self.last_events = event::NONE;
        self.done = DoneFlag::Running;

        let dirs = [(1, 0), (-1, 0), (0, -1), (0, 1)];
        self.dir = dirs[self.rng.below(dirs.len())];
        let hx = GRID_COLS / 2 + self.rng.range_inclusive(-1, 1) as i32;
        let hy = GRID_ROWS / 2 + self.rng.range_inclusive(-1, 1) as i32;
        self.segments.clear();
        self.segments.push_back((hx, hy));
        self.segments.push_back((hx - self.dir.0, hy - self.dir.1));
        self.segments.push_back((hx - self.dir.0 * 2, hy - self.dir.1 * 2));
        self.apple = self.spawn_apple();

        self.build_bg_cache();
        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.done.is_done() {
            return StepOut { frame: self.render(), reward: 0.0, done: self.done, info: self.state_info() };
        }
        self.step_count += 1;

        // Prevent instant 180-degree self-reversal.
        if let Some(req) = self.parse_dir(action)
            && (req.0 != -self.dir.0 || req.1 != -self.dir.1)
        {
            self.dir = req;
        }

        let head = self.segments.front().copied().unwrap_or((GRID_COLS / 2, GRID_ROWS / 2));
        let next = (head.0 + self.dir.0, head.1 + self.dir.1);

        let mut events = event::NONE;
        let mut reward = 0.0f32;
        let mut done = DoneFlag::Running;

        let hit_wall = next.0 < 0 || next.0 >= GRID_COLS || next.1 < 0 || next.1 >= GRID_ROWS;
        let will_eat = self.apple == Some(next);
        let hit_self = if will_eat {
            self.segments.contains(&next)
        } else {
            // Tail cell vacates on non-eating move.
            self.segments.iter().take(self.segments.len().saturating_sub(1)).any(|&s| s == next)
        };

        if hit_wall || hit_self {
            reward = -1.0;
            self.score -= 1.0;
            events |=
                if hit_wall { event::WALL_BOUNCE | event::MISS } else { event::COLLISION | event::MISS };
            done = DoneFlag::Terminated;
        } else {
            let old_dist = self.apple.map(|(ax, ay)| (head.0 - ax).abs() + (head.1 - ay).abs());
            self.segments.push_front(next);
            if will_eat {
                reward += 1.0;
                self.score += 1.0;
                self.apples_eaten += 1;
                events |= event::COLLECT;
                self.apple = self.spawn_apple();
                if self.apple.is_none() {
                    reward += 5.0;
                    self.score += 5.0;
                    events |= event::GOAL;
                    done = DoneFlag::Terminated;
                }
            } else {
                self.segments.pop_back();
                if let (Some(d0), Some((ax, ay))) = (old_dist, self.apple) {
                    let d1 = (next.0 - ax).abs() + (next.1 - ay).abs();
                    if d1 < d0 {
                        reward += 0.02;
                    } else if d1 > d0 {
                        reward -= 0.02;
                    }
                }
            }
        }

        if done == DoneFlag::Running && self.step_count >= self.cfg.max_steps {
            done = DoneFlag::Truncated;
        }
        self.last_events = events;
        self.done = done;
        StepOut { frame: self.render(), reward, done, info: self.state_info() }
    }

    fn render(&self) -> Image {
        let mut canvas = Canvas::new(0, 0);
        canvas.copy_from(&self.bg_cache);

        let (w, _) = (self.cfg.resolution[0] as usize, self.cfg.resolution[1] as usize);
        let (_, by0, _, _) = self.board_rect();
        let (cw, ch) = self.cell_size();
        let cmin = cw.min(ch);

        // Top HUD progress bar.
        let hud_h = by0.floor() as usize;
        let bar_h = (hud_h / 3).max(2);
        let bar_y0 = hud_h.saturating_sub(bar_h) / 2;
        let pad_x = (w / 14).max(2);
        let max_w = w.saturating_sub(pad_x * 2);
        if max_w >= 2 && bar_h >= 1 {
            fill_canvas_rect(&mut canvas, pad_x, bar_y0, pad_x + max_w, bar_y0 + bar_h, [0.13, 0.16, 0.22]);
            let frac = (self.apples_eaten as f32 / 15.0).clamp(0.0, 1.0);
            let fill_w = (max_w as f32 * frac).round() as usize;
            if fill_w > 0 {
                fill_canvas_rect(&mut canvas, pad_x, bar_y0, pad_x + fill_w, bar_y0 + bar_h, HUD_BAR_RGB);
            }
        }

        // Pulsing red apple (deterministic triangle wave, zero libm).
        if let Some((ax, ay)) = self.apple {
            let (cx, cy) = self.cell_center(ax, ay);
            let phase = (self.step_count % 8) as f32;
            let pulse = if phase < 4.0 { phase / 4.0 } else { (8.0 - phase) / 4.0 };
            let r = (cmin * (0.37 + 0.06 * pulse)).max(1.4);
            canvas.draw(
                &[Prim::Disc { c: [cx, cy], r }],
                &Paint { color: rgb_f32(APPLE_RGB), shade: 0.06, shadow: ([0.5, 0.6], 0.16), rim: 0.06 },
            );
        }

        // Emerald body segments (tail -> neck).
        let body_inset_x = (cw * 0.14).max(0.4);
        let body_inset_y = (ch * 0.14).max(0.4);
        for &(gx, gy) in self.segments.iter().skip(1) {
            let (cx, cy) = self.cell_center(gx, gy);
            let hw = (cw * 0.5 - body_inset_x).max(0.8);
            let hh = (ch * 0.5 - body_inset_y).max(0.8);
            canvas.draw(
                &[rect_prim(cx - hw, cy - hh, cx + hw, cy + hh)],
                &Paint { color: rgb_f32(BODY_RGB), shade: 0.05, shadow: ([0.4, 0.5], 0.14), rim: 0.04 },
            );
        }

        // Bright green head + subtle eyes when resolution allows.
        if let Some(&(hx, hy)) = self.segments.front() {
            let (cx, cy) = self.cell_center(hx, hy);
            let hw = (cw * 0.44).max(1.0);
            let hh = (ch * 0.44).max(1.0);
            canvas.draw(
                &[rect_prim(cx - hw, cy - hh, cx + hw, cy + hh)],
                &Paint { color: rgb_f32(HEAD_RGB), shade: 0.04, shadow: ([0.5, 0.6], 0.16), rim: 0.05 },
            );
            if cmin >= 6.0 {
                let (dx, dy) = (self.dir.0 as f32, self.dir.1 as f32);
                let (px, py) = (-dy, dx);
                let eye_r = (cmin * 0.09).max(0.6);
                let fwd = cmin * 0.18;
                let sep = cmin * 0.18;
                let eye_paint =
                    Paint { color: [0.05, 0.08, 0.06], shade: 0.0, shadow: ([0.0, 0.0], 0.0), rim: 0.0 };
                canvas.draw(
                    &[
                        Prim::Disc { c: [cx + dx * fwd + px * sep, cy + dy * fwd + py * sep], r: eye_r },
                        Prim::Disc { c: [cx + dx * fwd - px * sep, cy + dy * fwd - py * sep], r: eye_r },
                    ],
                    &eye_paint,
                );
            }
        }

        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let (cw, ch) = self.cell_size();
        let cmin = cw.min(ch);
        let mut entities = Vec::with_capacity(self.segments.len() + 1);
        if let Some(&(hx, hy)) = self.segments.front() {
            let (cx, cy) = self.cell_center(hx, hy);
            entities.push(EntityState {
                id: 0,
                kind: "head".into(),
                x: cx,
                y: cy,
                vx: self.dir.0 as f32 * cw,
                vy: self.dir.1 as f32 * ch,
                radius: (cmin * 0.44).max(1.0),
                color_rgb: HEAD_RGB,
                active: true,
            });
        }
        if let Some((ax, ay)) = self.apple {
            let (cx, cy) = self.cell_center(ax, ay);
            entities.push(EntityState {
                id: 1,
                kind: "apple".into(),
                x: cx,
                y: cy,
                vx: 0.0,
                vy: 0.0,
                radius: (cmin * 0.40).max(1.4),
                color_rgb: APPLE_RGB,
                active: true,
            });
        }
        for (i, &(bx, by)) in self.segments.iter().skip(1).enumerate() {
            let (cx, cy) = self.cell_center(bx, by);
            entities.push(EntityState {
                id: 10 + i as u32,
                kind: "body".into(),
                x: cx,
                y: cy,
                vx: 0.0,
                vy: 0.0,
                radius: (cmin * 0.36).max(0.8),
                color_rgb: BODY_RGB,
                active: true,
            });
        }
        StepInfo { step: self.step_count, score: self.score, events: self.last_events, entities }
    }

    fn clone_box(&self) -> Box<dyn Environment> {
        Box::new(self.clone())
    }
}
