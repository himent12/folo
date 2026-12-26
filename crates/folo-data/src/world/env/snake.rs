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
use crate::synthetic::raster::{Canvas, Prim};
use crate::world::env::{
    EnvBase, EnvConfig, Environment, GridBoard, clone_bg, discrete_space, draw_top_hud_bar, empty_bg, entity,
    entity_paint, fill_canvas_rect, flat_paint, impl_env_common, parse_4dir, rect_prim, step_out,
};
use crate::world::types::{Action, ActionSpace, DoneFlag, StepInfo, StepOut, event};
use std::collections::VecDeque;

const GRID_COLS: i32 = 12;
const GRID_ROWS: i32 = 12;

const HEAD_RGB: [u8; 3] = [65, 245, 95];
const BODY_RGB: [u8; 3] = [20, 155, 85];
const APPLE_RGB: [u8; 3] = [245, 55, 65];
const HUD_BAR_RGB: [f32; 3] = [0.60, 0.78, 0.88];

#[derive(Clone, Default)]
struct SnakeState {
    apples_eaten: u32,
    segments: VecDeque<(i32, i32)>,
    dir: (i32, i32),
    apple: Option<(i32, i32)>,
}

/// Interactive grid-based Snake arcade environment.
#[derive(Clone)]
pub struct SnakeEnv {
    base: EnvBase,
    s: SnakeState,
    bg_cache: std::sync::Arc<Canvas>,
}

impl SnakeEnv {
    /// Creates a new `snake` environment (discrete-only 5-way action space; `cfg.continuous` is ignored).
    pub fn new(cfg: EnvConfig) -> Self {
        let mut env = SnakeEnv { base: EnvBase::new(cfg), s: SnakeState::default(), bg_cache: empty_bg() };
        env.reset(0);
        env
    }

    fn board(&self) -> GridBoard {
        let (w, h) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let border = (w.min(h) * 0.045).max(2.0);
        let top = (h * 0.11).max(border + 4.0);
        GridBoard::new(
            border,
            top,
            (w - border).max(border + GRID_COLS as f32),
            (h - border).max(top + GRID_ROWS as f32),
            GRID_COLS as usize,
            GRID_ROWS as usize,
        )
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.base.cfg.resolution[0] as usize, self.base.cfg.resolution[1] as usize);
        let mut c = Canvas::new(w, h);
        c.px.fill([0.04, 0.05, 0.08]);
        let b = self.board();

        let glow_pad = (w.min(h) / 36).max(1);
        let (x0, y0) = (b.x0.floor() as usize, b.y0.floor() as usize);
        let (x1, y1) = ((b.x1.ceil() as usize).min(w), (b.y1.ceil() as usize).min(h));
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
        fill_canvas_rect(&mut c, 0, 0, w, y0.saturating_sub(glow_pad), [0.04, 0.05, 0.09]);

        for gy in 0..GRID_ROWS as usize {
            for gx in 0..GRID_COLS as usize {
                let [tx0, ty0, tx1, ty1] = b.cell_rect_px(gx, gy, w, h);
                let col = if (gx + gy).is_multiple_of(2) { [0.06, 0.08, 0.11] } else { [0.08, 0.10, 0.14] };
                fill_canvas_rect(&mut c, tx0, ty0, tx1, ty1, col);
            }
        }
        self.bg_cache = std::sync::Arc::new(c);
    }

    fn spawn_apple(&mut self) -> Option<(i32, i32)> {
        let mut free = Vec::with_capacity((GRID_COLS * GRID_ROWS) as usize);
        for gy in 0..GRID_ROWS {
            for gx in 0..GRID_COLS {
                if !self.s.segments.contains(&(gx, gy)) {
                    free.push((gx, gy));
                }
            }
        }
        (!free.is_empty()).then(|| free[self.base.rng.below(free.len())])
    }
}

impl Environment for SnakeEnv {
    impl_env_common!("snake");

    fn action_space(&self) -> ActionSpace {
        discrete_space(&["noop", "up", "down", "left", "right"])
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.base.reset(seed, 0x5A4E_0001);
        let dirs = [(1, 0), (-1, 0), (0, -1), (0, 1)];
        let dir = dirs[self.base.rng.below(dirs.len())];
        let hx = GRID_COLS / 2 + self.base.rng.range_inclusive(-1, 1) as i32;
        let hy = GRID_ROWS / 2 + self.base.rng.range_inclusive(-1, 1) as i32;
        self.s = SnakeState {
            dir,
            segments: VecDeque::from([(hx, hy), (hx - dir.0, hy - dir.1), (hx - dir.0 * 2, hy - dir.1 * 2)]),
            ..Default::default()
        };
        self.s.apple = self.spawn_apple();
        self.build_bg_cache();
        step_out(self, 0.0, DoneFlag::Running)
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.base.done.is_done() {
            return step_out(self, 0.0, self.base.done);
        }
        self.base.step_count += 1;

        if let Some(req) = parse_4dir(action)
            && (req.0 != -self.s.dir.0 || req.1 != -self.s.dir.1)
        {
            self.s.dir = req;
        }

        let head = self.s.segments.front().copied().unwrap_or((GRID_COLS / 2, GRID_ROWS / 2));
        let next = (head.0 + self.s.dir.0, head.1 + self.s.dir.1);
        let (mut events, mut reward, mut done) = (event::NONE, 0.0f32, DoneFlag::Running);

        let hit_wall = next.0 < 0 || next.0 >= GRID_COLS || next.1 < 0 || next.1 >= GRID_ROWS;
        let will_eat = self.s.apple == Some(next);
        let check_len =
            if will_eat { self.s.segments.len() } else { self.s.segments.len().saturating_sub(1) };
        let hit_self = self.s.segments.iter().take(check_len).any(|&seg| seg == next);

        if hit_wall || hit_self {
            let ev = if hit_wall { event::WALL_BOUNCE | event::MISS } else { event::COLLISION | event::MISS };
            self.base.award(&mut reward, &mut events, -1.0, ev);
            done = DoneFlag::Terminated;
        } else {
            let old_dist = self.s.apple.map(|(ax, ay)| (head.0 - ax).abs() + (head.1 - ay).abs());
            self.s.segments.push_front(next);
            if will_eat {
                self.base.award(&mut reward, &mut events, 1.0, event::COLLECT);
                self.s.apples_eaten += 1;
                self.s.apple = self.spawn_apple();
                if self.s.apple.is_none() {
                    self.base.award(&mut reward, &mut events, 5.0, event::GOAL);
                    done = DoneFlag::Terminated;
                }
            } else {
                self.s.segments.pop_back();
                if let (Some(d0), Some((ax, ay))) = (old_dist, self.s.apple) {
                    let d1 = (next.0 - ax).abs() + (next.1 - ay).abs();
                    if d1 < d0 {
                        reward += 0.02;
                    } else if d1 > d0 {
                        reward -= 0.02;
                    }
                }
            }
        }

        let done = self.base.finish(events, done);
        step_out(self, reward, done)
    }

    fn render(&self) -> Image {
        let s = &self.s;
        let mut canvas = clone_bg(&self.bg_cache);
        let (w, b) = (self.base.cfg.resolution[0] as usize, self.board());
        let cmin = b.cmin();

        draw_top_hud_bar(
            &mut canvas,
            w,
            b.y0.floor() as usize,
            s.apples_eaten as f32 / 15.0,
            [0.13, 0.16, 0.22],
            HUD_BAR_RGB,
        );

        if let Some((ax, ay)) = s.apple {
            let (cx, cy) = b.center(ax, ay);
            let phase = (self.base.step_count % 8) as f32;
            let pulse = if phase < 4.0 { phase / 4.0 } else { (8.0 - phase) / 4.0 };
            let r = (cmin * (0.37 + 0.06 * pulse)).max(1.4);
            canvas.draw(&[Prim::Disc { c: [cx, cy], r }], &entity_paint(APPLE_RGB, 0.06));
        }

        let (hw, hh) =
            ((b.cw * 0.5 - (b.cw * 0.14).max(0.4)).max(0.8), (b.ch * 0.5 - (b.ch * 0.14).max(0.4)).max(0.8));
        let body_paint = entity_paint(BODY_RGB, 0.05);
        for &(gx, gy) in s.segments.iter().skip(1) {
            let (cx, cy) = b.center(gx, gy);
            canvas.draw(&[rect_prim(cx - hw, cy - hh, cx + hw, cy + hh)], &body_paint);
        }

        if let Some(&(hx, hy)) = s.segments.front() {
            let (cx, cy) = b.center(hx, hy);
            let (hw, hh) = ((b.cw * 0.44).max(1.0), (b.ch * 0.44).max(1.0));
            canvas.draw(&[rect_prim(cx - hw, cy - hh, cx + hw, cy + hh)], &entity_paint(HEAD_RGB, 0.04));
            if cmin >= 6.0 {
                let (dx, dy) = (s.dir.0 as f32, s.dir.1 as f32);
                let ((px, py), eye_r, fwd, sep) =
                    ((-dy, dx), (cmin * 0.09).max(0.6), cmin * 0.18, cmin * 0.18);
                canvas.draw(
                    &[
                        Prim::Disc { c: [cx + dx * fwd + px * sep, cy + dy * fwd + py * sep], r: eye_r },
                        Prim::Disc { c: [cx + dx * fwd - px * sep, cy + dy * fwd - py * sep], r: eye_r },
                    ],
                    &flat_paint([0.05, 0.08, 0.06]),
                );
            }
        }
        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let s = &self.s;
        let b = self.board();
        let cmin = b.cmin();
        let mut entities = Vec::with_capacity(s.segments.len() + 1);
        if let Some(&(hx, hy)) = s.segments.front() {
            let (cx, cy) = b.center(hx, hy);
            entities.push(entity(
                0,
                "head",
                [cx, cy],
                [s.dir.0 as f32 * b.cw, s.dir.1 as f32 * b.ch],
                (cmin * 0.44).max(1.0),
                HEAD_RGB,
                true,
            ));
        }
        if let Some((ax, ay)) = s.apple {
            let (cx, cy) = b.center(ax, ay);
            entities.push(entity(1, "apple", [cx, cy], [0.0, 0.0], (cmin * 0.40).max(1.4), APPLE_RGB, true));
        }
        for (i, &(bx, by)) in s.segments.iter().skip(1).enumerate() {
            let (cx, cy) = b.center(bx, by);
            entities.push(entity(
                10 + i as u32,
                "body",
                [cx, cy],
                [0.0, 0.0],
                (cmin * 0.36).max(0.8),
                BODY_RGB,
                true,
            ));
        }
        self.base.step_info(entities)
    }
}
