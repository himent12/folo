//! `pacman` synthetic arcade environment: compact symmetric 11×11 arcade maze with cobalt blue walls,
//! warm gold pellets, pulsing mint power pellets, yellow Pac-Man, and 2 deterministic colored ghosts
//! (red chaser, pink ambusher; ice-cyan when frightened).
//!
//! Discrete actions: `["noop", "up", "down", "left", "right"]`.
//! Rewards: `+0.2` pellet, `+1.0` power pellet or eating a frightened ghost, `+2.0` clearing maze
//! ([`DoneFlag::Terminated`]), `-2.0` caught by a ghost ([`DoneFlag::Terminated`]). Zero `libm` calls.

use crate::image::Image;
use crate::synthetic::raster::{Canvas, Prim};
use crate::world::env::{
    EnvBase, EnvConfig, Environment, GridBoard, clone_bg, discrete_space, draw_top_hud_bar, empty_bg, entity,
    entity_paint, fill_canvas_rect, flat_paint, impl_env_common, parse_4dir, rect_prim, rgb_f32, step_out,
};
use crate::world::types::{Action, ActionSpace, DoneFlag, StepInfo, StepOut, event};

pub(crate) const MAZE_COLS: usize = 11;
pub(crate) const MAZE_ROWS: usize = 11;

/// Symmetric 11×11 maze (`#` = wall, `.` = pellet, `O` = power pellet, ` ` = empty corridor).
/// Every open cell has degree >= 2 (no dead ends).
const MAZE_LAYOUT: [&str; MAZE_ROWS] = [
    "###########",
    "#O.......O#",
    "#.##.#.##.#",
    "#....#....#",
    "#.##   ##.#",
    "#.........#",
    "#.##.#.##.#",
    "#....#....#",
    "#.##.#.##.#",
    "#O... ...O#",
    "###########",
];

/// Returns true if `(gx, gy)` is an open corridor tile in the canonical `pacman` maze.
#[inline]
pub(crate) fn is_maze_open(gx: i32, gy: i32) -> bool {
    gx >= 0
        && gy >= 0
        && (gx as usize) < MAZE_COLS
        && (gy as usize) < MAZE_ROWS
        && MAZE_LAYOUT[gy as usize].as_bytes()[gx as usize] != b'#'
}

const PACMAN_RGB: [u8; 3] = [250, 225, 30];
const GHOST_CHASER_RGB: [u8; 3] = [240, 55, 65];
const GHOST_AMBUSHER_RGB: [u8; 3] = [245, 105, 215];
const GHOST_FRIGHT_RGB: [u8; 3] = [55, 215, 245];
const PELLET_RGB: [u8; 3] = [240, 195, 115];
const POWER_PELLET_RGB: [u8; 3] = [80, 245, 145];
const HUD_BAR_RGB: [f32; 3] = [0.72, 0.78, 0.88];
const FRIGHT_DURATION: u32 = 16;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum CellItem {
    #[default]
    Empty,
    Pellet,
    PowerPellet,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GhostRole {
    Chaser,
    Ambusher,
}

#[derive(Clone)]
struct Ghost {
    id: u32,
    role: GhostRole,
    x: i32,
    y: i32,
    home: (i32, i32),
    dir: (i32, i32),
    moved_dir: (i32, i32),
    frightened: bool,
    just_respawned: bool,
    color: [u8; 3],
}

#[derive(Clone, Default)]
struct PacmanState {
    pellets_total: u32,
    pellets_remaining: u32,
    player_alive: bool,
    walls: [[bool; MAZE_COLS]; MAZE_ROWS],
    items: [[CellItem; MAZE_COLS]; MAZE_ROWS],
    pac_x: i32,
    pac_y: i32,
    pac_dir: (i32, i32),
    pac_moved_dir: (i32, i32),
    fright_steps: u32,
    ghosts: Vec<Ghost>,
}

/// Interactive compact arcade Pac-Man maze environment.
#[derive(Clone)]
pub struct PacmanEnv {
    base: EnvBase,
    s: PacmanState,
    bg_cache: std::sync::Arc<Canvas>,
}

impl PacmanEnv {
    /// Creates a new `pacman` environment (discrete-only 5-way action space; `cfg.continuous` is ignored).
    pub fn new(cfg: EnvConfig) -> Self {
        let mut env = PacmanEnv { base: EnvBase::new(cfg), s: PacmanState::default(), bg_cache: empty_bg() };
        env.reset(0);
        env
    }

    fn board(&self) -> GridBoard {
        let (w, h) = (self.base.cfg.resolution[0] as f32, self.base.cfg.resolution[1] as f32);
        let pad = (w.min(h) * 0.02).max(1.0);
        let top = (h * 0.10).max(pad + 4.0);
        GridBoard::new(
            pad,
            top,
            (w - pad).max(pad + MAZE_COLS as f32),
            (h - pad).max(top + MAZE_ROWS as f32),
            MAZE_COLS,
            MAZE_ROWS,
        )
    }

    fn is_open(&self, gx: i32, gy: i32) -> bool {
        gx >= 0
            && gy >= 0
            && (gx as usize) < MAZE_COLS
            && (gy as usize) < MAZE_ROWS
            && !self.s.walls[gy as usize][gx as usize]
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.base.cfg.resolution[0] as usize, self.base.cfg.resolution[1] as usize);
        let mut c = Canvas::new(w, h);
        c.px.fill([0.03, 0.04, 0.08]);
        let b = self.board();
        fill_canvas_rect(&mut c, 0, 0, w, b.y0.floor() as usize, [0.05, 0.06, 0.12]);

        let inset = ((b.cmin() * 0.18).floor() as usize).max(1);
        for (gy, row) in self.s.walls.iter().enumerate() {
            for (gx, &is_wall) in row.iter().enumerate() {
                if !is_wall {
                    continue;
                }
                let [x0, y0, x1, y1] = b.cell_rect_px(gx, gy, w, h);
                fill_canvas_rect(&mut c, x0, y0, x1, y1, [0.13, 0.28, 0.78]);
                if x1 > x0 + inset * 2 && y1 > y0 + inset * 2 {
                    fill_canvas_rect(
                        &mut c,
                        x0 + inset,
                        y0 + inset,
                        x1 - inset,
                        y1 - inset,
                        [0.20, 0.42, 0.90],
                    );
                }
            }
        }
        self.bg_cache = std::sync::Arc::new(c);
    }

    fn resolve_ghost_collisions(&mut self, reward: &mut f32, events: &mut u32, done: &mut DoneFlag) {
        let s = &mut self.s;
        for g in &mut s.ghosts {
            if g.just_respawned || g.x != s.pac_x || g.y != s.pac_y {
                continue;
            }
            if g.frightened && s.fright_steps > 0 {
                self.base.award(reward, events, 1.0, event::COLLECT);
                (g.x, g.y) = if (s.pac_x, s.pac_y) != g.home {
                    g.home
                } else if (s.pac_x, s.pac_y) != (5, 4) {
                    (5, 4)
                } else {
                    (10 - g.home.0, g.home.1)
                };
                (g.moved_dir, g.frightened, g.just_respawned) = ((0, 0), false, true);
            } else {
                self.base.award(reward, events, -2.0, event::COLLISION | event::MISS);
                s.player_alive = false;
                *done = DoneFlag::Terminated;
                return;
            }
        }
    }

    fn move_ghosts(&mut self) {
        const DIRS: [(i32, i32); 4] = [(0, -1), (-1, 0), (0, 1), (1, 0)];
        let (px, py, pdir, step) = (self.s.pac_x, self.s.pac_y, self.s.pac_dir, self.base.step_count);
        for idx in 0..self.s.ghosts.len() {
            let g = self.s.ghosts[idx].clone();
            if g.just_respawned || (g.frightened && self.s.fright_steps > 0 && !step.is_multiple_of(2)) {
                self.s.ghosts[idx].moved_dir = (0, 0);
                continue;
            }
            let choices: Vec<_> =
                DIRS.iter().copied().filter(|&d| self.is_open(g.x + d.0, g.y + d.1)).collect();
            if choices.is_empty() {
                self.s.ghosts[idx].moved_dir = (0, 0);
                continue;
            }
            let non_rev: Vec<_> =
                choices.iter().copied().filter(|&d| d.0 != -g.dir.0 || d.1 != -g.dir.1).collect();
            let cands = if non_rev.is_empty() { &choices } else { &non_rev };

            let chosen = if !g.frightened && self.base.rng.chance(0.14) {
                cands[self.base.rng.below(cands.len())]
            } else if g.frightened && self.s.fright_steps > 0 {
                *cands
                    .iter()
                    .max_by_key(|&&(dx, dy)| (g.x + dx - px).pow(2) + (g.y + dy - py).pow(2))
                    .unwrap()
            } else {
                let (tx, ty) = match g.role {
                    GhostRole::Chaser => (px, py),
                    GhostRole::Ambusher => (px + pdir.0 * 3, py + pdir.1 * 3),
                };
                *cands
                    .iter()
                    .min_by_key(|&&(dx, dy)| (g.x + dx - tx).pow(2) + (g.y + dy - ty).pow(2))
                    .unwrap()
            };
            let gt = &mut self.s.ghosts[idx];
            (gt.x, gt.y, gt.dir, gt.moved_dir) = (gt.x + chosen.0, gt.y + chosen.1, chosen, chosen);
        }
    }
}

impl Environment for PacmanEnv {
    impl_env_common!("pacman");

    fn action_space(&self) -> ActionSpace {
        discrete_space(&["noop", "up", "down", "left", "right"])
    }

    fn reset(&mut self, seed: u64) -> StepOut {
        self.base.reset(seed, 0x9AC3_0001);
        let mut s = PacmanState { player_alive: true, pac_x: 5, pac_y: 9, ..Default::default() };
        for (ry, row) in MAZE_LAYOUT.iter().enumerate() {
            for (rx, ch) in row.bytes().enumerate() {
                s.walls[ry][rx] = ch == b'#';
                s.items[ry][rx] = match ch {
                    b'.' => {
                        s.pellets_total += 1;
                        CellItem::Pellet
                    }
                    b'O' => {
                        s.pellets_total += 1;
                        CellItem::PowerPellet
                    }
                    _ => CellItem::Empty,
                };
            }
        }
        s.pellets_remaining = s.pellets_total;
        s.pac_dir = if self.base.rng.chance(0.5) { (1, 0) } else { (-1, 0) };
        s.pac_moved_dir = s.pac_dir;
        let (c_home, a_home) = if self.base.rng.chance(0.5) { ((6, 4), (4, 4)) } else { ((4, 4), (6, 4)) };
        let mk_ghost = |id, role, home: (i32, i32), dir, color| Ghost {
            id,
            role,
            x: home.0,
            y: home.1,
            home,
            dir,
            moved_dir: (0, 0),
            frightened: false,
            just_respawned: false,
            color,
        };
        s.ghosts = vec![
            mk_ghost(1, GhostRole::Chaser, c_home, (0, -1), GHOST_CHASER_RGB),
            mk_ghost(2, GhostRole::Ambusher, a_home, (0, 1), GHOST_AMBUSHER_RGB),
        ];
        self.s = s;
        self.build_bg_cache();
        step_out(self, 0.0, DoneFlag::Running)
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.base.done.is_done() {
            return step_out(self, 0.0, self.base.done);
        }
        self.base.step_count += 1;
        for g in &mut self.s.ghosts {
            g.moved_dir = (0, 0);
            g.just_respawned = false;
        }
        let (mut events, mut reward, mut done) = (event::NONE, 0.0f32, DoneFlag::Running);

        let (px, py, pdir) = (self.s.pac_x, self.s.pac_y, self.s.pac_dir);
        let chosen = match parse_4dir(action) {
            Some(d) if self.is_open(px + d.0, py + d.1) => Some(d),
            Some(_) => {
                events |= event::WALL_BOUNCE;
                self.is_open(px + pdir.0, py + pdir.1).then_some(pdir)
            }
            None if self.is_open(px + pdir.0, py + pdir.1) => Some(pdir),
            None => {
                events |= event::WALL_BOUNCE;
                None
            }
        };
        if let Some(d) = chosen {
            (self.s.pac_x, self.s.pac_y, self.s.pac_dir, self.s.pac_moved_dir) = (px + d.0, py + d.1, d, d);
        } else {
            self.s.pac_moved_dir = (0, 0);
        }

        let cell = &mut self.s.items[self.s.pac_y as usize][self.s.pac_x as usize];
        match std::mem::replace(cell, CellItem::Empty) {
            CellItem::Pellet => {
                self.s.pellets_remaining = self.s.pellets_remaining.saturating_sub(1);
                self.base.award(&mut reward, &mut events, 0.2, event::COLLECT);
            }
            CellItem::PowerPellet => {
                self.s.pellets_remaining = self.s.pellets_remaining.saturating_sub(1);
                self.base.award(&mut reward, &mut events, 1.0, event::COLLECT);
                self.s.fright_steps = FRIGHT_DURATION;
                self.s.ghosts.iter_mut().for_each(|g| g.frightened = true);
            }
            CellItem::Empty => {}
        }

        self.resolve_ghost_collisions(&mut reward, &mut events, &mut done);
        if done == DoneFlag::Running {
            self.move_ghosts();
            self.resolve_ghost_collisions(&mut reward, &mut events, &mut done);
        }

        if self.s.fright_steps > 0 {
            self.s.fright_steps -= 1;
            if self.s.fright_steps == 0 {
                self.s.ghosts.iter_mut().for_each(|g| g.frightened = false);
            }
        }
        if done == DoneFlag::Running && self.s.pellets_remaining == 0 {
            self.base.award(&mut reward, &mut events, 2.0, event::GOAL);
            done = DoneFlag::Terminated;
        }
        let done = self.base.finish(events, done);
        step_out(self, reward, done)
    }

    fn render(&self) -> Image {
        let s = &self.s;
        let mut canvas = clone_bg(&self.bg_cache);
        let (w, b) = (self.base.cfg.resolution[0] as usize, self.board());
        let cmin = b.cmin();

        let cleared = s.pellets_total.saturating_sub(s.pellets_remaining);
        draw_top_hud_bar(
            &mut canvas,
            w,
            b.y0.floor() as usize,
            cleared as f32 / s.pellets_total.max(1) as f32,
            [0.13, 0.16, 0.24],
            HUD_BAR_RGB,
        );

        let pellet_r = (cmin * 0.21).max(1.1);
        let phase = (self.base.step_count % 6) as f32;
        let pulse = if phase < 3.0 { phase / 3.0 } else { (6.0 - phase) / 3.0 };
        let power_r = (cmin * (0.31 + 0.06 * pulse)).max(1.6);
        let (pellet_paint, power_paint) =
            (flat_paint(rgb_f32(PELLET_RGB)), entity_paint(POWER_PELLET_RGB, 0.04));
        for (gy, row) in s.items.iter().enumerate() {
            for (gx, &item) in row.iter().enumerate() {
                let (cx, cy) = b.center(gx as i32, gy as i32);
                match item {
                    CellItem::Pellet => {
                        canvas.draw(&[Prim::Disc { c: [cx, cy], r: pellet_r }], &pellet_paint)
                    }
                    CellItem::PowerPellet => {
                        canvas.draw(&[Prim::Disc { c: [cx, cy], r: power_r }], &power_paint)
                    }
                    CellItem::Empty => {}
                }
            }
        }

        if s.player_alive {
            let (px, py) = b.center(s.pac_x, s.pac_y);
            let pac_r = (cmin * 0.43).max(1.8);
            canvas.draw(&[Prim::Disc { c: [px, py], r: pac_r }], &entity_paint(PACMAN_RGB, 0.04));
            if self.base.step_count.is_multiple_of(2) && cmin >= 5.0 {
                let (dx, dy) = (s.pac_dir.0 as f32, s.pac_dir.1 as f32);
                let (nx, ny, m, sw) = (-dy, dx, pac_r * 1.15, pac_r * 0.52);
                let mouth = Prim::Poly(vec![
                    [px, py],
                    [px + dx * m + nx * sw, py + dy * m + ny * sw],
                    [px + dx * m - nx * sw, py + dy * m - ny * sw],
                ]);
                canvas.draw(&[mouth], &flat_paint([0.03, 0.04, 0.08]));
            }
        }

        let gr = (cmin * 0.42).max(1.8);
        let eye_paint = flat_paint([0.96, 0.97, 1.0]);
        for g in &s.ghosts {
            let (gx, gy) = b.center(g.x, g.y);
            let col = if g.frightened && s.fright_steps > 0 { GHOST_FRIGHT_RGB } else { g.color };
            let dome = Prim::Disc { c: [gx, gy - gr * 0.12], r: gr * 0.92 };
            let skirt = rect_prim(gx - gr * 0.92, gy - gr * 0.12, gx + gr * 0.92, gy + gr * 0.88);
            canvas.draw(&[dome, skirt], &entity_paint(col, 0.05));
            if cmin >= 6.5 {
                let er = (gr * 0.18).max(0.6);
                canvas.draw(
                    &[
                        Prim::Disc { c: [gx - gr * 0.30, gy - gr * 0.20], r: er },
                        Prim::Disc { c: [gx + gr * 0.30, gy - gr * 0.20], r: er },
                    ],
                    &eye_paint,
                );
            }
        }
        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let s = &self.s;
        let b = self.board();
        let cmin = b.cmin();
        let mut entities = Vec::with_capacity(3 + s.pellets_remaining as usize);
        let (px, py) = b.center(s.pac_x, s.pac_y);
        entities.push(entity(
            0,
            "player",
            [px, py],
            [s.pac_moved_dir.0 as f32 * b.cw, s.pac_moved_dir.1 as f32 * b.ch],
            (cmin * 0.43).max(1.8),
            PACMAN_RGB,
            s.player_alive,
        ));
        for g in &s.ghosts {
            let (gx, gy) = b.center(g.x, g.y);
            let (kind, col) = if g.frightened && s.fright_steps > 0 {
                ("frightened_ghost", GHOST_FRIGHT_RGB)
            } else {
                ("ghost", g.color)
            };
            entities.push(entity(
                g.id,
                kind,
                [gx, gy],
                [g.moved_dir.0 as f32 * b.cw, g.moved_dir.1 as f32 * b.ch],
                (cmin * 0.42).max(1.8),
                col,
                true,
            ));
        }
        let (pellet_r, power_r) = ((cmin * 0.21).max(1.1), (cmin * 0.34).max(1.6));
        for (gy, row) in s.items.iter().enumerate() {
            for (gx, &item) in row.iter().enumerate() {
                let (kind, radius, color_rgb) = match item {
                    CellItem::Pellet => ("pellet", pellet_r, PELLET_RGB),
                    CellItem::PowerPellet => ("power_pellet", power_r, POWER_PELLET_RGB),
                    CellItem::Empty => continue,
                };
                let (cx, cy) = b.center(gx as i32, gy as i32);
                entities.push(entity(
                    20 + (gy * MAZE_COLS + gx) as u32,
                    kind,
                    [cx, cy],
                    [0.0, 0.0],
                    radius,
                    color_rgb,
                    true,
                ));
            }
        }
        self.base.step_info(entities)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eating_frightened_ghost_near_home_does_not_counter_kill_same_step() {
        let mut env = PacmanEnv::new(EnvConfig { resolution: [64, 64], max_steps: 40, ..Default::default() });
        let _ = env.reset(0);
        let home = env.s.ghosts[0].home;
        (env.s.pac_x, env.s.pac_y, env.s.fright_steps) = (5, 4, 10);
        (env.s.ghosts[0].x, env.s.ghosts[0].y, env.s.ghosts[0].frightened) = (home.0, home.1, true);
        (env.s.ghosts[1].x, env.s.ghosts[1].y) = (1, 1);

        let act = if home.0 > 5 { Action::Discrete(4) } else { Action::Discrete(3) };
        let out = env.step(&act);
        assert_eq!(out.done, DoneFlag::Running, "respawned ghost must not counter-kill Pac-Man on same turn");
        assert!(out.reward >= 1.0, "eating frightened ghost must award +1.0, got {}", out.reward);
        assert_ne!((env.s.ghosts[0].x, env.s.ghosts[0].y), (env.s.pac_x, env.s.pac_y));
        assert_eq!(env.s.ghosts[0].moved_dir, (0, 0), "respawned ghost must stay stationary for this step");
    }

    #[test]
    fn dying_on_last_pellet_marks_player_inactive_and_zeros_ghost_vel() {
        let mut env = PacmanEnv::new(EnvConfig { resolution: [64, 64], max_steps: 40, ..Default::default() });
        let _ = env.reset(0);
        env.s.items.iter_mut().for_each(|row| row.fill(CellItem::Empty));
        env.s.items[9][6] = CellItem::Pellet;
        (env.s.pellets_remaining, env.s.pac_x, env.s.pac_y) = (1, 5, 9);
        (env.s.ghosts[0].x, env.s.ghosts[0].y, env.s.ghosts[0].frightened, env.s.ghosts[0].moved_dir) =
            (6, 9, false, (1, 0));
        env.s.ghosts[1].moved_dir = (-1, 0);

        let out = env.step(&Action::Discrete(4));
        assert_eq!(out.done, DoneFlag::Terminated);
        let player = out.info.entities.iter().find(|e| e.kind == "player").unwrap();
        assert!(!player.active, "player killed on final pellet must be marked inactive");
        for g in out.info.entities.iter().filter(|e| e.kind == "ghost") {
            assert_eq!((g.vx, g.vy), (0.0, 0.0), "first-pass death must report zero velocity for ghosts");
        }
    }
}
