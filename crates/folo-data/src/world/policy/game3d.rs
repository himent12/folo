//! Closed-loop expert policies for the 3D game suite (`fps3d`, `flight3d`, `racer3d`).

use super::{dist2, find_active, grid_bfs};
use crate::world::env::fps3d::{
    Fps3dEnv, MAP_H as FPS_H, MAP_W as FPS_W, PLAYER_RADIUS as FPS_PR, is_map_open,
};
use crate::world::types::{Action, ActionSpace, StepInfo};

pub(super) fn fps3d_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = find_active(info, "player") else { return space.default_action() };
    let scale = (player.radius / FPS_PR).max(1e-3);
    let (px, py) = (player.x / scale, player.y / scale);
    let (raw_fx, raw_fy) = find_active(info, "aim").map_or((1.0, 0.0), |a| (a.x - player.x, a.y - player.y));
    let f_len = (raw_fx * raw_fx + raw_fy * raw_fy).sqrt().max(1e-4);
    let (fx, fy) = (raw_fx / f_len, raw_fy / f_len);
    let (rx, ry) = (-fy, fx);

    let (mut dodge_strafe, mut imminent_hit) = (0.0f32, false);
    for pr in info.entities.iter().filter(|e| e.kind == "enemy_projectile" && e.active) {
        let (pvx, pvy) = (pr.vx / scale, pr.vy / scale);
        let pspd = (pvx * pvx + pvy * pvy).sqrt();
        if pspd < 1e-4 {
            continue;
        }
        let (to_px, to_py) = (px - pr.x / scale, py - pr.y / scale);
        let dist = (to_px * to_px + to_py * to_py).sqrt();
        if dist < 2.4
            && (to_px * pvx + to_py * pvy) / pspd > 0.0
            && ((to_px * (-pvy) + to_py * pvx) / pspd).abs() < 0.55
        {
            imminent_hit = dist < 1.35;
            let left_open = is_map_open((px - rx * 0.55).floor() as i32, (py - ry * 0.55).floor() as i32);
            let right_open = is_map_open((px + rx * 0.55).floor() as i32, (py + ry * 0.55).floor() as i32);
            let pref = if to_px * rx + to_py * ry >= 0.0 { 1.0 } else { -1.0 };
            dodge_strafe = if (pref > 0.0 && right_open) || (!(pref < 0.0 && left_open) && right_open) {
                1.0
            } else {
                -1.0
            };
            break;
        }
    }

    let enemies: Vec<(f32, f32, f32, bool)> = info
        .entities
        .iter()
        .filter(|e| e.kind == "enemy" && e.active)
        .map(|e| {
            let (ex, ey) = (e.x / scale, e.y / scale);
            (ex, ey, dist2(ex, ey, px, py).sqrt(), Fps3dEnv::has_line_of_sight(px, py, ex, ey))
        })
        .collect();
    if enemies.is_empty() {
        return space.default_action();
    }

    if let Some((ex, ey, dist, _)) =
        enemies.iter().copied().filter(|e| e.3).min_by(|a, b| a.2.total_cmp(&b.2))
    {
        let (dx, dy) = (ex - px, ey - py);
        let fwd_dot = (dx * fx + dy * fy) / dist.max(1e-4);
        let cross = (fx * dy - fy * dx) / dist.max(1e-4);
        let fwd_dist = dx * fx + dy * fy;
        let aligned = fwd_dot > 0.5 && (-dx * fy + dy * fx).abs() <= 0.30 + fwd_dist * 0.098;
        let in_sights = aligned && Fps3dEnv::cast_ray_dist(px, py, fx, fy) + 0.10 >= fwd_dist;
        return match space {
            ActionSpace::Continuous { .. } => {
                let fwd = if (aligned && !in_sights) || (dist > 4.2 && fwd_dot > 0.7) {
                    0.75
                } else if dist < 1.3 {
                    -0.5
                } else {
                    0.0
                };
                Action::Continuous(vec![
                    fwd,
                    dodge_strafe,
                    (cross * 4.5).clamp(-1.0, 1.0),
                    if in_sights { 1.0 } else { 0.0 },
                ])
            }
            ActionSpace::Discrete { .. } => Action::Discrete(if imminent_hit && dodge_strafe != 0.0 {
                if dodge_strafe < 0.0 { 5 } else { 6 }
            } else if in_sights {
                7
            } else if aligned {
                if cross >= 0.0 { 6 } else { 5 }
            } else if dodge_strafe != 0.0 {
                if dodge_strafe < 0.0 { 5 } else { 6 }
            } else if cross > 0.0 {
                4
            } else {
                3
            }),
        };
    }

    let targets: Vec<_> = enemies.iter().map(|e| (e.0.floor() as i32, e.1.floor() as i32)).collect();
    const DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    let bfs = grid_bfs::<{ FPS_W * FPS_H }>(FPS_W, &targets, DIRS, is_map_open, None);
    let (gx, gy) = (px.floor() as i32, py.floor() as i32);
    let (mut best_cell, mut best_d) = ((gx, gy), u8::MAX);
    for (dx, dy) in DIRS {
        let (nx, ny) = (gx + dx, gy + dy);
        if is_map_open(nx, ny) {
            let d = bfs[ny as usize * FPS_W + nx as usize];
            if d < best_d {
                best_d = d;
                best_cell = (nx, ny);
            }
        }
    }
    let need_center = ((best_cell.0 - gx) != 0 && (py - (gy as f32 + 0.5)).abs() > 0.22)
        || ((best_cell.1 - gy) != 0 && (px - (gx as f32 + 0.5)).abs() > 0.22);
    let (wx, wy) = if need_center {
        (gx as f32 + 0.5, gy as f32 + 0.5)
    } else {
        (best_cell.0 as f32 + 0.5, best_cell.1 as f32 + 0.5)
    };
    let (ddx, ddy) = (wx - px, wy - py);
    let dlen = (ddx * ddx + ddy * ddy).sqrt().max(1e-4);
    let (fwd_dot, cross) = ((ddx * fx + ddy * fy) / dlen, (fx * ddy - fy * ddx) / dlen);
    match space {
        ActionSpace::Continuous { .. } => Action::Continuous(vec![
            if fwd_dot > 0.35 { 1.0 } else { 0.15 },
            dodge_strafe,
            (cross * 3.5).clamp(-1.0, 1.0),
            0.0,
        ]),
        ActionSpace::Discrete { .. } => Action::Discrete(if dodge_strafe != 0.0 {
            if dodge_strafe < 0.0 { 5 } else { 6 }
        } else if fwd_dot < 0.84 {
            if cross >= 0.0 { 4 } else { 3 }
        } else {
            1
        }),
    }
}

pub(super) fn flight3d_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = find_active(info, "player") else { return space.default_action() };
    let (cx, cy, pr) = (player.x, player.y, player.radius.max(2.0));
    let shootable = info.entities.iter().any(|e| {
        e.kind == "asteroid"
            && e.active
            && e.radius >= pr * 0.55
            && e.radius < pr * 2.2
            && (e.x - cx).abs() < e.radius * 1.15
            && (e.y - cy).abs() < e.radius * 1.15
    });
    let (mut dodge_x, mut dodge_y, mut urgent) = (0.0f32, 0.0f32, false);
    for hz in info
        .entities
        .iter()
        .filter(|e| (e.kind == "pillar" || e.kind == "asteroid") && e.active && e.radius >= pr * 0.80)
    {
        let (dx, dy) = (hz.x - cx, hz.y - cy);
        let in_y = if hz.kind == "pillar" {
            cy >= hz.y - hz.radius * 3.0
        } else {
            dy.abs() < hz.radius * 1.65 + pr * 0.8
        };
        if dx.abs() < hz.radius * 1.75 + pr * 0.9 && in_y {
            urgent = true;
            dodge_x += (if dx >= 0.0 { -1.0 } else { 1.0 }) * (hz.radius / pr).clamp(0.8, 2.5);
            if hz.kind == "asteroid" && dy.abs() < hz.radius * 1.2 {
                dodge_y += if dy >= 0.0 { 0.8 } else { -0.8 };
            }
        }
    }
    let ring = info
        .entities
        .iter()
        .filter(|e| e.kind == "ring" && e.active)
        .max_by(|a, b| a.radius.total_cmp(&b.radius));
    let (cmd_x, cmd_y) = if urgent {
        (dodge_x.clamp(-1.0, 1.0), dodge_y.clamp(-1.0, 1.0))
    } else if let Some(r) = ring {
        (((r.x - cx) / (pr * 2.2)).clamp(-1.0, 1.0), ((cy - r.y) / (pr * 2.2)).clamp(-1.0, 1.0))
    } else {
        (0.0, 0.0)
    };
    match space {
        ActionSpace::Continuous { .. } => {
            Action::Continuous(vec![cmd_x, cmd_y, if shootable { 1.0 } else { -1.0 }])
        }
        ActionSpace::Discrete { .. } => Action::Discrete(if urgent {
            if cmd_x.abs() >= cmd_y.abs() {
                if cmd_x < 0.0 { 1 } else { 2 }
            } else if cmd_y > 0.0 {
                3
            } else {
                4
            }
        } else if shootable && cmd_x.abs() < 0.65 && cmd_y.abs() < 0.65 {
            5
        } else if cmd_x.abs() < 0.22 && cmd_y.abs() < 0.22 {
            if shootable { 5 } else { 0 }
        } else if cmd_x.abs() >= cmd_y.abs() {
            if cmd_x < 0.0 { 1 } else { 2 }
        } else if cmd_y > 0.0 {
            3
        } else {
            4
        }),
    }
}

pub(super) fn racer3d_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = find_active(info, "player") else { return space.default_action() };
    let cp = find_active(info, "checkpoint");
    let (road_cx, road_r) = (cp.map_or(player.x, |c| c.x), cp.map_or(player.radius * 1.5, |c| c.radius));
    let mut target_x = road_cx;
    if let Some(bp) = info
        .entities
        .iter()
        .filter(|e| e.kind == "boost" && e.active && e.radius >= player.radius * 0.35)
        .max_by(|a, b| a.radius.total_cmp(&b.radius))
        && (bp.x - road_cx).abs() <= road_r * 2.4
    {
        target_x = bp.x;
    }
    if let Some(rv) = info
        .entities
        .iter()
        .filter(|e| {
            e.kind == "rival"
                && e.active
                && e.radius >= player.radius * 0.32
                && (e.x - player.x).abs() < (player.radius + e.radius) * 1.45
        })
        .max_by(|a, b| a.radius.total_cmp(&b.radius))
    {
        let clear = (player.radius + rv.radius) * 1.75;
        target_x = if rv.x >= road_cx { rv.x - clear } else { rv.x + clear };
    }
    let err = (target_x - player.x) / player.radius.max(3.0);
    let steer = (err * 0.90).clamp(-1.0, 1.0);
    match space {
        ActionSpace::Continuous { .. } => {
            Action::Continuous(vec![steer, if err.abs() > 2.4 { 0.45 } else { 1.0 }])
        }
        ActionSpace::Discrete { .. } => Action::Discrete(if steer < -0.22 {
            3
        } else if steer > 0.22 {
            4
        } else {
            1
        }),
    }
}
