//! `pacman` synthetic arcade environment: compact symmetric 11×11 arcade maze with cobalt blue walls,
//! warm gold pellets, pulsing mint power pellets, yellow Pac-Man, and 2 deterministic colored ghosts
//! (red chaser, pink ambusher; ice-cyan when frightened).
//!
//! Discrete actions: `["noop", "up", "down", "left", "right"]`.
//! Rewards: `+0.2` pellet, `+1.0` power pellet or eating a frightened ghost, `+2.0` clearing maze
//! ([`DoneFlag::Terminated`]), `-2.0` caught by a ghost ([`DoneFlag::Terminated`]). Zero `libm` calls.

use crate::image::Image;
use crate::rng::Rng;
use crate::synthetic::raster::{Canvas, Prim};
use crate::world::env::{EnvConfig, Environment, entity_paint, fill_canvas_rect, flat_paint, rgb_f32};
use crate::world::types::{Action, ActionSpace, DoneFlag, EntityState, StepInfo, StepOut, event};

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum CellItem {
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

/// Interactive compact arcade Pac-Man maze environment.
#[derive(Clone)]
pub struct PacmanEnv {
    cfg: EnvConfig,
    rng: Rng,
    step_count: u32,
    score: f32,
    pellets_total: u32,
    pellets_remaining: u32,
    last_events: u32,
    done: DoneFlag,
    player_alive: bool,
    walls: [[bool; MAZE_COLS]; MAZE_ROWS],
    items: [[CellItem; MAZE_COLS]; MAZE_ROWS],
    pac_x: i32,
    pac_y: i32,
    pac_dir: (i32, i32),
    pac_moved_dir: (i32, i32),
    fright_steps: u32,
    ghosts: Vec<Ghost>,
    bg_cache: std::sync::Arc<Canvas>,
}

impl PacmanEnv {
    /// Creates a new `pacman` environment (discrete-only 5-way action space; `cfg.continuous` is ignored).
    pub fn new(cfg: EnvConfig) -> Self {
        let [w, h] = cfg.resolution;
        let mut env = PacmanEnv {
            cfg,
            rng: Rng::new(0),
            step_count: 0,
            score: 0.0,
            pellets_total: 0,
            pellets_remaining: 0,
            last_events: event::NONE,
            done: DoneFlag::Running,
            player_alive: true,
            walls: [[false; MAZE_COLS]; MAZE_ROWS],
            items: [[CellItem::Empty; MAZE_COLS]; MAZE_ROWS],
            pac_x: 5,
            pac_y: 9,
            pac_dir: (1, 0),
            pac_moved_dir: (0, 0),
            fright_steps: 0,
            ghosts: Vec::new(),
            bg_cache: std::sync::Arc::new(Canvas::new(w as usize, h as usize)),
        };
        env.reset(0);
        env
    }

    fn maze_rect(&self) -> (f32, f32, f32, f32) {
        let (w, h) = (self.cfg.resolution[0] as f32, self.cfg.resolution[1] as f32);
        let pad = (w.min(h) * 0.02).max(1.0);
        let top = (h * 0.10).max(pad + 4.0);
        (pad, top, (w - pad).max(pad + MAZE_COLS as f32), (h - pad).max(top + MAZE_ROWS as f32))
    }

    fn cell_size(&self) -> (f32, f32) {
        let (x0, y0, x1, y1) = self.maze_rect();
        ((x1 - x0) / MAZE_COLS as f32, (y1 - y0) / MAZE_ROWS as f32)
    }

    fn cell_center(&self, gx: i32, gy: i32) -> (f32, f32) {
        let (x0, y0, _, _) = self.maze_rect();
        let (cw, ch) = self.cell_size();
        (x0 + (gx as f32 + 0.5) * cw, y0 + (gy as f32 + 0.5) * ch)
    }

    fn is_open(&self, gx: i32, gy: i32) -> bool {
        gx >= 0
            && gy >= 0
            && (gx as usize) < MAZE_COLS
            && (gy as usize) < MAZE_ROWS
            && !self.walls[gy as usize][gx as usize]
    }

    fn build_bg_cache(&mut self) {
        let (w, h) = (self.cfg.resolution[0] as usize, self.cfg.resolution[1] as usize);
        let mut c = Canvas::new(w, h);
        c.px.fill([0.03, 0.04, 0.08]);
        let (mx0, my0, _, _) = self.maze_rect();
        let (cw, ch) = self.cell_size();

        fill_canvas_rect(&mut c, 0, 0, w, my0.floor() as usize, [0.05, 0.06, 0.12]);

        let inset = ((cw.min(ch) * 0.18).floor() as usize).max(1);
        for (gy, row) in self.walls.iter().enumerate() {
            for (gx, &is_wall) in row.iter().enumerate() {
                if !is_wall {
                    continue;
                }
                let x0 = (mx0 + gx as f32 * cw).round() as usize;
                let y0 = (my0 + gy as f32 * ch).round() as usize;
                let x1 = (mx0 + (gx + 1) as f32 * cw).round().min(w as f32) as usize;
                let y1 = (my0 + (gy + 1) as f32 * ch).round().min(h as f32) as usize;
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

    fn parse_dir(&self, action: &Action) -> Option<(i32, i32)> {
        match action {
            Action::Discrete(1) => Some((0, -1)),
            Action::Discrete(2) => Some((0, 1)),
            Action::Discrete(3) => Some((-1, 0)),
            Action::Discrete(4) => Some((1, 0)),
            Action::Discrete(_) => None,
            Action::Continuous(v) => {
                let dx = v.first().copied().filter(|x| x.is_finite()).unwrap_or(0.0);
                let dy = v.get(1).copied().filter(|x| x.is_finite()).unwrap_or(0.0);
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

    fn resolve_ghost_collisions(&mut self, reward: &mut f32, events: &mut u32, done: &mut DoneFlag) {
        for g in &mut self.ghosts {
            if g.just_respawned {
                continue;
            }
            if g.x == self.pac_x && g.y == self.pac_y {
                if g.frightened && self.fright_steps > 0 {
                    *reward += 1.0;
                    self.score += 1.0;
                    *events |= event::COLLECT;
                    let respawn = if (self.pac_x, self.pac_y) != g.home {
                        g.home
                    } else if (self.pac_x, self.pac_y) != (5, 4) {
                        (5, 4)
                    } else {
                        (10 - g.home.0, g.home.1)
                    };
                    (g.x, g.y) = respawn;
                    g.moved_dir = (0, 0);
                    g.frightened = false;
                    g.just_respawned = true;
                } else {
                    *reward -= 2.0;
                    self.score -= 2.0;
                    *events |= event::COLLISION | event::MISS;
                    self.player_alive = false;
                    *done = DoneFlag::Terminated;
                    return;
                }
            }
        }
    }

    fn move_ghosts(&mut self) {
        const DIRS: [(i32, i32); 4] = [(0, -1), (-1, 0), (0, 1), (1, 0)];
        let (px, py, pdir, step) = (self.pac_x, self.pac_y, self.pac_dir, self.step_count);
        for idx in 0..self.ghosts.len() {
            let g = self.ghosts[idx].clone();
            if g.just_respawned || (g.frightened && self.fright_steps > 0 && !step.is_multiple_of(2)) {
                self.ghosts[idx].moved_dir = (0, 0);
                continue;
            }
            let choices: Vec<(i32, i32)> =
                DIRS.iter().copied().filter(|&d| self.is_open(g.x + d.0, g.y + d.1)).collect();
            if choices.is_empty() {
                self.ghosts[idx].moved_dir = (0, 0);
                continue;
            }
            let non_rev: Vec<(i32, i32)> =
                choices.iter().copied().filter(|&d| d.0 != -g.dir.0 || d.1 != -g.dir.1).collect();
            let cands = if non_rev.is_empty() { &choices } else { &non_rev };

            let chosen = if !g.frightened && self.rng.chance(0.14) {
                cands[self.rng.below(cands.len())]
            } else if g.frightened && self.fright_steps > 0 {
                *cands
                    .iter()
                    .max_by_key(|&&(dx, dy)| {
                        let (nx, ny) = (g.x + dx - px, g.y + dy - py);
                        nx * nx + ny * ny
                    })
                    .unwrap()
            } else {
                let (tx, ty) = match g.role {
                    GhostRole::Chaser => (px, py),
                    GhostRole::Ambusher => (px + pdir.0 * 3, py + pdir.1 * 3),
                };
                *cands
                    .iter()
                    .min_by_key(|&&(dx, dy)| {
                        let (nx, ny) = (g.x + dx - tx, g.y + dy - ty);
                        nx * nx + ny * ny
                    })
                    .unwrap()
            };
            self.ghosts[idx].x += chosen.0;
            self.ghosts[idx].y += chosen.1;
            self.ghosts[idx].dir = chosen;
            self.ghosts[idx].moved_dir = chosen;
        }
    }
}

impl Environment for PacmanEnv {
    fn name(&self) -> &'static str {
        "pacman"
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
        self.rng = Rng::derive(&[seed, 0x9AC3_0001]);
        self.step_count = 0;
        self.score = 0.0;
        self.last_events = event::NONE;
        self.done = DoneFlag::Running;
        self.player_alive = true;
        self.fright_steps = 0;
        self.pellets_total = 0;

        for (ry, row) in MAZE_LAYOUT.iter().enumerate() {
            for (rx, ch) in row.bytes().enumerate() {
                self.walls[ry][rx] = ch == b'#';
                self.items[ry][rx] = match ch {
                    b'.' => {
                        self.pellets_total += 1;
                        CellItem::Pellet
                    }
                    b'O' => {
                        self.pellets_total += 1;
                        CellItem::PowerPellet
                    }
                    _ => CellItem::Empty,
                };
            }
        }
        self.pellets_remaining = self.pellets_total;

        (self.pac_x, self.pac_y) = (5, 9);
        self.pac_dir = if self.rng.chance(0.5) { (1, 0) } else { (-1, 0) };
        self.pac_moved_dir = self.pac_dir;

        let (c_home, a_home) = if self.rng.chance(0.5) { ((6, 4), (4, 4)) } else { ((4, 4), (6, 4)) };
        self.ghosts = vec![
            Ghost {
                id: 1,
                role: GhostRole::Chaser,
                x: c_home.0,
                y: c_home.1,
                home: c_home,
                dir: (0, -1),
                moved_dir: (0, 0),
                frightened: false,
                just_respawned: false,
                color: GHOST_CHASER_RGB,
            },
            Ghost {
                id: 2,
                role: GhostRole::Ambusher,
                x: a_home.0,
                y: a_home.1,
                home: a_home,
                dir: (0, 1),
                moved_dir: (0, 0),
                frightened: false,
                just_respawned: false,
                color: GHOST_AMBUSHER_RGB,
            },
        ];

        self.build_bg_cache();
        StepOut { frame: self.render(), reward: 0.0, done: DoneFlag::Running, info: self.state_info() }
    }

    fn step(&mut self, action: &Action) -> StepOut {
        if self.done.is_done() {
            return StepOut { frame: self.render(), reward: 0.0, done: self.done, info: self.state_info() };
        }
        self.step_count += 1;
        for g in &mut self.ghosts {
            g.moved_dir = (0, 0);
            g.just_respawned = false;
        }
        let (mut events, mut reward, mut done) = (event::NONE, 0.0f32, DoneFlag::Running);

        // Pac-Man movement with classic arcade corridor continuation.
        let chosen = match self.parse_dir(action) {
            Some(d) if self.is_open(self.pac_x + d.0, self.pac_y + d.1) => Some(d),
            Some(_) => {
                events |= event::WALL_BOUNCE;
                self.is_open(self.pac_x + self.pac_dir.0, self.pac_y + self.pac_dir.1).then_some(self.pac_dir)
            }
            None => {
                if self.is_open(self.pac_x + self.pac_dir.0, self.pac_y + self.pac_dir.1) {
                    Some(self.pac_dir)
                } else {
                    events |= event::WALL_BOUNCE;
                    None
                }
            }
        };
        if let Some(d) = chosen {
            self.pac_x += d.0;
            self.pac_y += d.1;
            self.pac_dir = d;
            self.pac_moved_dir = d;
        } else {
            self.pac_moved_dir = (0, 0);
        }

        match self.items[self.pac_y as usize][self.pac_x as usize] {
            CellItem::Pellet => {
                self.items[self.pac_y as usize][self.pac_x as usize] = CellItem::Empty;
                self.pellets_remaining = self.pellets_remaining.saturating_sub(1);
                reward += 0.2;
                self.score += 0.2;
                events |= event::COLLECT;
            }
            CellItem::PowerPellet => {
                self.items[self.pac_y as usize][self.pac_x as usize] = CellItem::Empty;
                self.pellets_remaining = self.pellets_remaining.saturating_sub(1);
                reward += 1.0;
                self.score += 1.0;
                self.fright_steps = FRIGHT_DURATION;
                for g in &mut self.ghosts {
                    g.frightened = true;
                }
                events |= event::COLLECT;
            }
            CellItem::Empty => {}
        }

        self.resolve_ghost_collisions(&mut reward, &mut events, &mut done);
        if done == DoneFlag::Running {
            self.move_ghosts();
            self.resolve_ghost_collisions(&mut reward, &mut events, &mut done);
        }

        if self.fright_steps > 0 {
            self.fright_steps -= 1;
            if self.fright_steps == 0 {
                for g in &mut self.ghosts {
                    g.frightened = false;
                }
            }
        }
        if done == DoneFlag::Running && self.pellets_remaining == 0 {
            reward += 2.0;
            self.score += 2.0;
            events |= event::GOAL;
            done = DoneFlag::Terminated;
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

        let w = self.cfg.resolution[0] as usize;
        let hud_h = self.maze_rect().1.floor() as usize;
        let (cw, ch) = self.cell_size();
        let cmin = cw.min(ch);

        let bar_h = (hud_h / 3).max(2);
        let (bar_y0, pad_x) = (hud_h.saturating_sub(bar_h) / 2, (w / 14).max(2));
        let max_w = w.saturating_sub(pad_x * 2);
        if max_w >= 2 {
            fill_canvas_rect(&mut canvas, pad_x, bar_y0, pad_x + max_w, bar_y0 + bar_h, [0.13, 0.16, 0.24]);
            let cleared = self.pellets_total.saturating_sub(self.pellets_remaining);
            let frac = (cleared as f32 / self.pellets_total.max(1) as f32).clamp(0.0, 1.0);
            let fill_w = (max_w as f32 * frac).round() as usize;
            if fill_w > 0 {
                fill_canvas_rect(&mut canvas, pad_x, bar_y0, pad_x + fill_w, bar_y0 + bar_h, HUD_BAR_RGB);
            }
        }

        let pellet_r = (cmin * 0.21).max(1.1);
        let phase = (self.step_count % 6) as f32;
        let pulse = if phase < 3.0 { phase / 3.0 } else { (6.0 - phase) / 3.0 };
        let power_r = (cmin * (0.31 + 0.06 * pulse)).max(1.6);
        let (pellet_paint, power_paint) =
            (flat_paint(rgb_f32(PELLET_RGB)), entity_paint(POWER_PELLET_RGB, 0.04));
        for (gy, row) in self.items.iter().enumerate() {
            for (gx, &item) in row.iter().enumerate() {
                let (cx, cy) = self.cell_center(gx as i32, gy as i32);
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

        if self.player_alive {
            let (px, py) = self.cell_center(self.pac_x, self.pac_y);
            let pac_r = (cmin * 0.43).max(1.8);
            canvas.draw(&[Prim::Disc { c: [px, py], r: pac_r }], &entity_paint(PACMAN_RGB, 0.04));
            if self.step_count.is_multiple_of(2) && cmin >= 5.0 {
                let (dx, dy) = (self.pac_dir.0 as f32, self.pac_dir.1 as f32);
                let (nx, ny, m, s) = (-dy, dx, pac_r * 1.15, pac_r * 0.52);
                let mouth = Prim::Poly(vec![
                    [px, py],
                    [px + dx * m + nx * s, py + dy * m + ny * s],
                    [px + dx * m - nx * s, py + dy * m - ny * s],
                ]);
                canvas.draw(&[mouth], &flat_paint([0.03, 0.04, 0.08]));
            }
        }

        let gr = (cmin * 0.42).max(1.8);
        let eye_paint = flat_paint([0.96, 0.97, 1.0]);
        for g in &self.ghosts {
            let (gx, gy) = self.cell_center(g.x, g.y);
            let col = if g.frightened && self.fright_steps > 0 { GHOST_FRIGHT_RGB } else { g.color };
            let dome = Prim::Disc { c: [gx, gy - gr * 0.12], r: gr * 0.92 };
            let skirt = Prim::Poly(vec![
                [gx - gr * 0.92, gy - gr * 0.12],
                [gx + gr * 0.92, gy - gr * 0.12],
                [gx + gr * 0.92, gy + gr * 0.88],
                [gx - gr * 0.92, gy + gr * 0.88],
            ]);
            canvas.draw(&[dome, skirt], &entity_paint(col, 0.05));
            if cmin >= 6.5 {
                let er = (gr * 0.18).max(0.6);
                let eyes = [
                    Prim::Disc { c: [gx - gr * 0.30, gy - gr * 0.20], r: er },
                    Prim::Disc { c: [gx + gr * 0.30, gy - gr * 0.20], r: er },
                ];
                canvas.draw(&eyes, &eye_paint);
            }
        }
        canvas.to_image_clean()
    }

    fn state_info(&self) -> StepInfo {
        let (cw, ch) = self.cell_size();
        let cmin = cw.min(ch);
        let mut entities = Vec::with_capacity(3 + self.pellets_remaining as usize);
        let (px, py) = self.cell_center(self.pac_x, self.pac_y);
        entities.push(EntityState {
            id: 0,
            kind: "player".into(),
            x: px,
            y: py,
            vx: self.pac_moved_dir.0 as f32 * cw,
            vy: self.pac_moved_dir.1 as f32 * ch,
            radius: (cmin * 0.43).max(1.8),
            color_rgb: PACMAN_RGB,
            active: self.player_alive,
        });
        for g in &self.ghosts {
            let (gx, gy) = self.cell_center(g.x, g.y);
            let fright = g.frightened && self.fright_steps > 0;
            entities.push(EntityState {
                id: g.id,
                kind: if fright { "frightened_ghost".into() } else { "ghost".into() },
                x: gx,
                y: gy,
                vx: g.moved_dir.0 as f32 * cw,
                vy: g.moved_dir.1 as f32 * ch,
                radius: (cmin * 0.42).max(1.8),
                color_rgb: if fright { GHOST_FRIGHT_RGB } else { g.color },
                active: true,
            });
        }
        let (pellet_r, power_r) = ((cmin * 0.21).max(1.1), (cmin * 0.34).max(1.6));
        for (gy, row) in self.items.iter().enumerate() {
            for (gx, &item) in row.iter().enumerate() {
                let (kind, radius, color_rgb) = match item {
                    CellItem::Pellet => ("pellet", pellet_r, PELLET_RGB),
                    CellItem::PowerPellet => ("power_pellet", power_r, POWER_PELLET_RGB),
                    CellItem::Empty => continue,
                };
                let (cx, cy) = self.cell_center(gx as i32, gy as i32);
                let id = 20 + (gy * MAZE_COLS + gx) as u32;
                entities.push(EntityState {
                    id,
                    kind: kind.into(),
                    x: cx,
                    y: cy,
                    vx: 0.0,
                    vy: 0.0,
                    radius,
                    color_rgb,
                    active: true,
                });
            }
        }
        StepInfo { step: self.step_count, score: self.score, events: self.last_events, entities }
    }

    fn clone_box(&self) -> Box<dyn Environment> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eating_frightened_ghost_near_home_does_not_counter_kill_same_step() {
        let mut env = PacmanEnv::new(EnvConfig { resolution: [64, 64], max_steps: 40, ..Default::default() });
        let _ = env.reset(0);
        // Place Pac-Man adjacent to ghost 0's home and put frightened ghost 0 directly on home.
        let home = env.ghosts[0].home;
        env.pac_x = 5;
        env.pac_y = 4;
        env.ghosts[0].x = home.0;
        env.ghosts[0].y = home.1;
        env.ghosts[0].frightened = true;
        env.ghosts[1].x = 1;
        env.ghosts[1].y = 1;
        env.fright_steps = 10;

        // Step Pac-Man onto home to eat frightened ghost 0.
        let act = if home.0 > 5 { Action::Discrete(4) } else { Action::Discrete(3) };
        let out = env.step(&act);
        assert_eq!(out.done, DoneFlag::Running, "respawned ghost must not counter-kill Pac-Man on same turn");
        assert!(out.reward >= 1.0, "eating frightened ghost must award +1.0, got {}", out.reward);
        assert_ne!((env.ghosts[0].x, env.ghosts[0].y), (env.pac_x, env.pac_y));
        assert_eq!(env.ghosts[0].moved_dir, (0, 0), "respawned ghost must stay stationary for this step");
    }

    #[test]
    fn dying_on_last_pellet_marks_player_inactive_and_zeros_ghost_vel() {
        let mut env = PacmanEnv::new(EnvConfig { resolution: [64, 64], max_steps: 40, ..Default::default() });
        let _ = env.reset(0);
        // Clear all pellets except (6, 9), where an unfrightened ghost waits.
        for row in &mut env.items {
            row.fill(CellItem::Empty);
        }
        env.items[9][6] = CellItem::Pellet;
        env.pellets_remaining = 1;
        env.pac_x = 5;
        env.pac_y = 9;
        env.ghosts[0].x = 6;
        env.ghosts[0].y = 9;
        env.ghosts[0].frightened = false;
        env.ghosts[0].moved_dir = (1, 0); // prior step velocity
        env.ghosts[1].moved_dir = (-1, 0);

        let out = env.step(&Action::Discrete(4)); // move right onto (6, 9)
        assert_eq!(out.done, DoneFlag::Terminated);
        let player = out.info.entities.iter().find(|e| e.kind == "player").unwrap();
        assert!(!player.active, "player killed on final pellet must be marked inactive");
        for g in out.info.entities.iter().filter(|e| e.kind == "ghost") {
            assert_eq!((g.vx, g.vy), (0.0, 0.0), "first-pass death must report zero velocity for ghosts");
        }
    }
}
