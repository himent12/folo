//! Closed-loop expert policies for the 2D arcade suite (`pong`, `snake`, `shooter`, `pacman`).

use super::{find_active, grid_bfs, sign_dir};
use crate::world::env::pacman::{MAZE_COLS as PAC_COLS, MAZE_ROWS as PAC_ROWS, is_maze_open};
use crate::world::types::{Action, ActionSpace, StepInfo};

const CARDINAL_CANDS: [(u32, i32, i32); 4] = [(1, 0, -1), (2, 0, 1), (3, -1, 0), (4, 1, 0)];

fn discrete_or_default(space: &ActionSpace, code: u32) -> Action {
    match space {
        ActionSpace::Discrete { .. } => Action::Discrete(code),
        ActionSpace::Continuous { .. } => space.default_action(),
    }
}

pub(super) fn pong_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let (Some(paddle), Some(ball)) = (find_active(info, "paddle"), find_active(info, "ball")) else {
        return space.default_action();
    };
    let target_y = if ball.vx < 0.0 {
        let steps = ((ball.x - paddle.x).max(0.0) / (-ball.vx).max(0.5)).clamp(0.0, 5.0);
        ball.y + ball.vy * (steps * 0.55)
    } else {
        ball.y
    };
    let diff = target_y - paddle.y;
    match space {
        ActionSpace::Continuous { .. } => {
            Action::Continuous(vec![(diff / paddle.radius.max(3.0)).clamp(-1.0, 1.0)])
        }
        ActionSpace::Discrete { .. } => {
            let deadband = paddle.radius * 0.22;
            Action::Discrete(if diff < -deadband {
                1
            } else if diff > deadband {
                2
            } else {
                0
            })
        }
    }
}

pub(super) fn snake_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    snake_expert_with_hint(space, info, [None, None])
}

pub(super) fn snake_expert_with_hint(space: &ActionSpace, info: &StepInfo, hint: [Option<f32>; 2]) -> Action {
    let (Some(head), Some(apple)) = (find_active(info, "head"), find_active(info, "apple")) else {
        return space.default_action();
    };
    let bodies: Vec<_> = info.entities.iter().filter(|e| e.kind == "body" && e.active).collect();
    let (mut step_x, mut step_y) = (head.vx.abs(), head.vy.abs());
    if step_x < 1e-3 || step_y < 1e-3 {
        let mut prev = (head.x, head.y);
        for b in &bodies {
            let (dx, dy) = ((b.x - prev.0).abs(), (b.y - prev.1).abs());
            if step_x < 1e-3 && dx > 0.5 && dy < 0.25 {
                step_x = dx;
            }
            if step_y < 1e-3 && dy > 0.5 && dx < 0.25 {
                step_y = dy;
            }
            prev = (b.x, b.y);
        }
    }
    if step_x < 1e-3
        && let Some(hx) = hint[0]
    {
        step_x = hx;
    }
    if step_y < 1e-3
        && let Some(hy) = hint[1]
    {
        step_y = hy;
    }
    let (step_x_known, step_y_known) = (step_x >= 1e-3, step_y >= 1e-3);
    let fallback = (head.radius / 0.44).max(2.0);
    if !step_x_known {
        step_x = fallback;
    }
    if !step_y_known {
        step_y = fallback;
    }

    let (cur_dx, cur_dy) = (sign_dir(head.vx, 0.25), sign_dir(head.vy, 0.25));
    let by0_est = 6.0f32.max(1.52 * step_y);
    let d_now = (head.x - apple.x).abs() / step_x + (head.y - apple.y).abs() / step_y;
    let (mut best_code, mut best_score) = (0u32, f32::NEG_INFINITY);

    for (code, dx, dy) in CARDINAL_CANDS {
        if (cur_dx != 0 || cur_dy != 0) && dx == -cur_dx && dy == -cur_dy {
            continue;
        }
        let (nx, ny) = (head.x + dx as f32 * step_x, head.y + dy as f32 * step_y);
        let will_eat = (nx - apple.x).abs() < step_x * 0.55 && (ny - apple.y).abs() < step_y * 0.55;
        let check_len = if will_eat { bodies.len() } else { bodies.len().saturating_sub(1) };
        let hits_body = bodies
            .iter()
            .take(check_len)
            .any(|b| (nx - b.x).abs() < step_x * 0.55 && (ny - b.y).abs() < step_y * 0.55);
        let hits_wall = nx < step_x * 0.45
            || (step_x_known && nx > 12.45 * step_x)
            || ny < by0_est
            || (step_y_known && ny > by0_est + 12.0 * step_y);

        let delta = d_now - ((nx - apple.x).abs() / step_x + (ny - apple.y).abs() / step_y);
        let mut sc = delta;
        if delta > 0.1 {
            if dx == cur_dx && dy == cur_dy {
                sc += 0.05;
            }
        } else if dx * cur_dx + dy * cur_dy == 0 {
            sc += 0.35;
            if dx != 0 && step_x_known {
                let cx = 6.5 * step_x;
                sc += if (nx - cx).abs() < (head.x - cx).abs() { 0.10 } else { -0.05 };
            }
            if dy != 0 && step_y_known {
                let cy = by0_est + 6.0 * step_y;
                sc += if (ny - cy).abs() < (head.y - cy).abs() { 0.10 } else { -0.05 };
            }
        }
        if hits_body {
            sc -= 1000.0;
        }
        if hits_wall {
            sc -= 800.0;
        }
        if sc > best_score {
            best_score = sc;
            best_code = code;
        }
    }
    discrete_or_default(space, best_code)
}

pub(super) fn shooter_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = find_active(info, "player") else { return space.default_action() };
    let threat = info
        .entities
        .iter()
        .filter(|e| {
            e.kind == "enemy_bullet"
                && e.active
                && e.y < player.y + player.radius
                && (player.y - e.y) < player.radius * 9.5
                && (e.x - player.x).abs() < player.radius * 2.5
        })
        .max_by(|a, b| a.y.total_cmp(&b.y));
    if let Some(eb) = threat {
        let code = if eb.x >= player.x && player.x >= player.radius * 3.0 { 4 } else { 5 };
        return discrete_or_default(space, code);
    }
    let target = info.entities.iter().filter(|e| e.kind == "enemy" && e.active).max_by(|a, b| {
        (a.y * 1.4 - (a.x - player.x).abs() * 0.4).total_cmp(&(b.y * 1.4 - (b.x - player.x).abs() * 0.4))
    });
    let code = target.map_or(0, |enemy| {
        let diff = (enemy.x + enemy.vx * 2.2) - player.x;
        let deadband = player.radius * 0.45;
        if diff < -deadband {
            4
        } else if diff > deadband {
            5
        } else {
            3
        }
    });
    discrete_or_default(space, code)
}

fn min_sorted_gap(vals: &mut [f32], init: f32) -> f32 {
    vals.sort_by(f32::total_cmp);
    vals.windows(2).map(|w| w[1] - w[0]).filter(|&d| d > 0.5).fold(init, f32::min)
}

fn exact_axis(
    tagged: &[(i32, i32, f32, f32)],
    pick: impl Fn(&(i32, i32, f32, f32)) -> (i32, f32),
) -> Option<(f32, f32)> {
    let lo = tagged.iter().map(&pick).min_by_key(|p| p.0)?;
    let hi = tagged.iter().map(&pick).max_by_key(|p| p.0)?;
    if hi.0 > lo.0 {
        let c = (hi.1 - lo.1) / (hi.0 - lo.0) as f32;
        if c > 0.5 {
            return Some((lo.1 - (lo.0 as f32 + 0.5) * c, c));
        }
    }
    None
}

fn pacman_infer_grid(info: &StepInfo, player_r: f32) -> (f32, f32, f32, f32) {
    let mut tagged = Vec::new();
    let (mut xs, mut ys) = (Vec::with_capacity(info.entities.len()), Vec::with_capacity(info.entities.len()));
    let (mut vel_dx, mut vel_dy) = (f32::INFINITY, f32::INFINITY);
    for e in info.entities.iter().filter(|e| e.active) {
        xs.push(e.x);
        ys.push(e.y);
        if e.vx.abs() > 0.5 {
            vel_dx = vel_dx.min(e.vx.abs());
        }
        if e.vy.abs() > 0.5 {
            vel_dy = vel_dy.min(e.vy.abs());
        }
        if (e.kind == "pellet" || e.kind == "power_pellet") && e.id >= 20 {
            let idx = (e.id - 20) as usize;
            if idx < PAC_COLS * PAC_ROWS {
                tagged.push(((idx % PAC_COLS) as i32, (idx / PAC_COLS) as i32, e.x, e.y));
            }
        }
    }
    let exact_x = exact_axis(&tagged, |t| (t.0, t.2));
    let exact_y = exact_axis(&tagged, |t| (t.1, t.3));
    let fallback = (player_r / 0.43).max(2.0);
    let min_dx = min_sorted_gap(&mut xs, vel_dx);
    let min_dy = min_sorted_gap(&mut ys, vel_dy);
    let cw_est = exact_x.map_or(if min_dx.is_finite() { min_dx } else { fallback }, |(_, c)| c);
    let ch_est = exact_y.map_or(if min_dy.is_finite() { min_dy } else { fallback }, |(_, c)| c);
    let pad_est = ((PAC_COLS as f32 * cw_est / 0.96).min(PAC_ROWS as f32 * ch_est / 0.88) * 0.02).max(1.0);

    let (mx0, cw) = exact_x.unwrap_or_else(|| match tagged.first() {
        Some(&(gx, _, x, _)) => {
            let cw = if vel_dx.is_finite() { vel_dx } else { ((x - pad_est) / (gx as f32 + 0.5)).max(1.0) };
            (x - (gx as f32 + 0.5) * cw, cw)
        }
        None => (pad_est, cw_est),
    });
    let (my0, ch) = exact_y.unwrap_or_else(|| match tagged.first() {
        Some(&(_, gy, _, y)) => {
            let ch = if vel_dy.is_finite() {
                vel_dy
            } else {
                let ch_prop = (y - pad_est / 9.0) / (PAC_ROWS as f32 / 9.0 + gy as f32 + 0.5);
                if (PAC_ROWS as f32 * ch_prop + pad_est) / 9.0 >= pad_est + 4.0 {
                    ch_prop.max(1.0)
                } else {
                    ((y - (pad_est + 4.0)) / (gy as f32 + 0.5)).max(1.0)
                }
            };
            (y - (gy as f32 + 0.5) * ch, ch)
        }
        None => (((PAC_ROWS as f32 * ch_est + mx0) / 9.0).max(mx0 + 4.0), ch_est),
    });
    (mx0, my0, cw, ch)
}

fn pacman_bfs_from(
    starts: &[(i32, i32)],
    blocked: Option<&[bool; PAC_COLS * PAC_ROWS]>,
) -> [u8; PAC_COLS * PAC_ROWS] {
    grid_bfs(PAC_COLS, starts, [(0, -1), (0, 1), (-1, 0), (1, 0)], is_maze_open, blocked)
}

pub(super) fn pacman_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = find_active(info, "player") else { return space.default_action() };
    let (mx0, my0, cw, ch) = pacman_infer_grid(info, player.radius);
    let to_cell = |x: f32, y: f32| {
        (
            ((x - mx0) / cw - 0.5).round().clamp(0.0, (PAC_COLS - 1) as f32) as i32,
            ((y - my0) / ch - 0.5).round().clamp(0.0, (PAC_ROWS - 1) as f32) as i32,
        )
    };
    let (px, py) = to_cell(player.x, player.y);

    let (mut ghost_cells, mut fright_cells, mut power_cells, mut pellet_cells) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for e in info.entities.iter().filter(|e| e.active) {
        match e.kind.as_str() {
            "ghost" => ghost_cells.push(to_cell(e.x, e.y)),
            "frightened_ghost" => fright_cells.push(to_cell(e.x, e.y)),
            "power_pellet" => power_cells.push(to_cell(e.x, e.y)),
            "pellet" => pellet_cells.push(to_cell(e.x, e.y)),
            _ => {}
        }
    }
    let (cur_dx, cur_dy) = (sign_dir(player.vx, 0.25), sign_dir(player.vy, 0.25));
    let ghost_dist = pacman_bfs_from(&ghost_cells, None);
    let danger = std::array::from_fn(|i| ghost_dist[i] <= 1);
    let ghost_near = ghost_dist[py as usize * PAC_COLS + px as usize] <= 5;
    let min_dist_to = |dist: &[u8; PAC_COLS * PAC_ROWS], cells: &[(i32, i32)]| {
        cells
            .iter()
            .map(|&(cx, cy)| dist[cy as usize * PAC_COLS + cx as usize])
            .filter(|&d| d != u8::MAX)
            .min()
    };

    let (mut best_code, mut best_score) = (0u32, f32::NEG_INFINITY);
    for (code, dx, dy) in CARDINAL_CANDS {
        let (nx, ny) = (px + dx, py + dy);
        if !is_maze_open(nx, ny) {
            continue;
        }
        let mut sc = match ghost_dist[ny as usize * PAC_COLS + nx as usize] {
            0 => -1000.0,
            1 => -220.0,
            2 => -14.0,
            d => {
                if ghost_near {
                    (d.min(6) as f32) * 0.7
                } else {
                    0.0
                }
            }
        };
        let safe_d = pacman_bfs_from(&[(nx, ny)], Some(&danger));
        let raw_d = pacman_bfs_from(&[(nx, ny)], None);
        let best_of =
            |cells: &[(i32, i32)]| min_dist_to(&safe_d, cells).or_else(|| min_dist_to(&raw_d, cells));

        if let Some(df) = best_of(&fright_cells)
            && df <= 7
        {
            sc += 36.0 - df as f32 * 3.5;
        } else if ghost_near
            && let Some(dp) = best_of(&power_cells)
            && dp <= 5
        {
            sc += 24.0 - dp as f32 * 2.8;
        }
        let any_pellet = min_dist_to(&safe_d, &pellet_cells)
            .into_iter()
            .chain(min_dist_to(&safe_d, &power_cells))
            .min()
            .or_else(|| {
                min_dist_to(&raw_d, &pellet_cells).into_iter().chain(min_dist_to(&raw_d, &power_cells)).min()
            });
        if let Some(dp) = any_pellet {
            sc += 18.0 - dp as f32 * 1.25;
        }
        if dx == cur_dx && dy == cur_dy {
            sc += 0.05;
        }
        if sc > best_score {
            best_score = sc;
            best_code = code;
        }
    }
    discrete_or_default(space, best_code)
}
