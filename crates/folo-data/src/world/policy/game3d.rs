//! Closed-loop expert policies for the 3D game suite (`fps3d`, `flight3d`, `racer3d`).

use crate::world::env::fps3d::{
    Fps3dEnv, MAP_H as FPS_H, MAP_W as FPS_W, PLAYER_RADIUS as FPS_PR, is_map_open,
};
use crate::world::types::{Action, ActionSpace, StepInfo};

fn fps3d_bfs_dist(targets: &[(i32, i32)]) -> [u8; FPS_W * FPS_H] {
    const N: usize = FPS_W * FPS_H;
    let mut dist = [u8::MAX; N];
    let mut q = [(0i32, 0i32); N];
    let (mut head, mut tail) = (0usize, 0usize);
    for &(tx, ty) in targets {
        if !is_map_open(tx, ty) {
            continue;
        }
        let idx = ty as usize * FPS_W + tx as usize;
        if dist[idx] == u8::MAX {
            dist[idx] = 0;
            q[tail] = (tx, ty);
            tail += 1;
        }
    }
    const DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    while head < tail {
        let (x, y) = q[head];
        head += 1;
        let nd = dist[y as usize * FPS_W + x as usize].saturating_add(1);
        for (dx, dy) in DIRS {
            let (nx, ny) = (x + dx, y + dy);
            if !is_map_open(nx, ny) {
                continue;
            }
            let nidx = ny as usize * FPS_W + nx as usize;
            if dist[nidx] != u8::MAX {
                continue;
            }
            dist[nidx] = nd;
            q[tail] = (nx, ny);
            tail += 1;
        }
    }
    dist
}

pub(super) fn fps3d_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = info.entities.iter().find(|e| e.kind == "player" && e.active) else {
        return space.default_action();
    };
    let scale = (player.radius / FPS_PR).max(1e-3);
    let px = player.x / scale;
    let py = player.y / scale;
    let (raw_fx, raw_fy) = match info.entities.iter().find(|e| e.kind == "aim" && e.active) {
        Some(aim) => (aim.x - player.x, aim.y - player.y),
        None => (1.0, 0.0),
    };
    let f_len = (raw_fx * raw_fx + raw_fy * raw_fy).sqrt().max(1e-4);
    let (fx, fy) = (raw_fx / f_len, raw_fy / f_len);
    let (rx, ry) = (-fy, fx); // camera right vector

    // 1. Evade incoming plasma projectiles heading straight toward the player.
    let mut dodge_strafe = 0.0f32;
    let mut imminent_hit = false;
    for pr in info.entities.iter().filter(|e| e.kind == "enemy_projectile" && e.active) {
        let prx = pr.x / scale;
        let pry = pr.y / scale;
        let pvx = pr.vx / scale;
        let pvy = pr.vy / scale;
        let pspd = (pvx * pvx + pvy * pvy).sqrt();
        if pspd < 1e-4 {
            continue;
        }
        let to_px = px - prx;
        let to_py = py - pry;
        let dist = (to_px * to_px + to_py * to_py).sqrt();
        let approach = (to_px * pvx + to_py * pvy) / pspd;
        if dist < 2.4 && approach > 0.0 {
            // Perpendicular miss distance if player stands still.
            let lat = (to_px * (-pvy) + to_py * pvx) / pspd;
            if lat.abs() < 0.55 {
                if dist < 1.35 {
                    imminent_hit = true;
                }
                // Choose left or right strafe that increases separation and avoids walls.
                let left_open = is_map_open((px - rx * 0.55).floor() as i32, (py - ry * 0.55).floor() as i32);
                let right_open =
                    is_map_open((px + rx * 0.55).floor() as i32, (py + ry * 0.55).floor() as i32);
                let pref = if to_px * rx + to_py * ry >= 0.0 { 1.0 } else { -1.0 };
                dodge_strafe = if pref > 0.0 && right_open {
                    1.0
                } else if pref < 0.0 && left_open {
                    -1.0
                } else if right_open {
                    1.0
                } else {
                    -1.0
                };
                break;
            }
        }
    }

    // 2. Collect active enemies; prefer closest enemy with clear line of sight.
    let enemies: Vec<(f32, f32, f32, bool)> = info
        .entities
        .iter()
        .filter(|e| e.kind == "enemy" && e.active)
        .map(|e| {
            let ex = e.x / scale;
            let ey = e.y / scale;
            let d = ((ex - px) * (ex - px) + (ey - py) * (ey - py)).sqrt();
            let los = Fps3dEnv::has_line_of_sight(px, py, ex, ey);
            (ex, ey, d, los)
        })
        .collect();

    if enemies.is_empty() {
        return space.default_action();
    }

    // Engage closest enemy with clear LOS.
    let los_target = enemies.iter().copied().filter(|e| e.3).min_by(|a, b| a.2.total_cmp(&b.2));

    if let Some((ex, ey, dist, _)) = los_target {
        let dx = ex - px;
        let dy = ey - py;
        let fwd_dot = (dx * fx + dy * fy) / dist.max(1e-4);
        let cross = (fx * dy - fy * dx) / dist.max(1e-4); // > 0 => turn right
        let fwd_dist = dx * fx + dy * fy;
        let lat_abs = (-dx * fy + dy * fx).abs();
        let center_wall = Fps3dEnv::cast_ray_dist(px, py, fx, fy);
        // Half-cone (`0.098` rad) strictly exceeds half a discrete turn step (`0.09` rad) so aiming never oscillates.
        let aligned = fwd_dot > 0.5 && lat_abs <= 0.30 + fwd_dist * 0.098;
        let in_sights = aligned && center_wall + 0.10 >= fwd_dist;

        return match space {
            ActionSpace::Continuous { .. } => {
                let turn = (cross * 4.5).clamp(-1.0, 1.0);
                let fwd = if (aligned && !in_sights) || (dist > 4.2 && fwd_dot > 0.7) {
                    0.75
                } else if dist < 1.3 {
                    -0.5
                } else {
                    0.0
                };
                let fire = if in_sights { 1.0 } else { 0.0 };
                Action::Continuous(vec![fwd, dodge_strafe, turn, fire])
            }
            ActionSpace::Discrete { .. } => {
                if imminent_hit && dodge_strafe != 0.0 {
                    Action::Discrete(if dodge_strafe < 0.0 { 5 } else { 6 })
                } else if in_sights {
                    Action::Discrete(7) // fire
                } else if aligned {
                    // Aligned but a wall corner clips the center ray: step forward or strafe to clear it.
                    Action::Discrete(if cross >= 0.0 { 6 } else { 5 })
                } else if dodge_strafe != 0.0 {
                    Action::Discrete(if dodge_strafe < 0.0 { 5 } else { 6 })
                } else if cross > 0.0 {
                    Action::Discrete(4) // turn_right
                } else {
                    Action::Discrete(3) // turn_left
                }
            }
        };
    }

    // 3. No direct LOS: run BFS over the 12x12 arena grid toward enemies and navigate cleanly.
    let targets: Vec<(i32, i32)> = enemies.iter().map(|e| (e.0.floor() as i32, e.1.floor() as i32)).collect();
    let bfs = fps3d_bfs_dist(&targets);
    let gx = px.floor() as i32;
    let gy = py.floor() as i32;
    const DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    let mut best_cell = (gx, gy);
    let mut best_d = u8::MAX;
    for (dx, dy) in DIRS {
        let (nx, ny) = (gx + dx, gy + dy);
        if !is_map_open(nx, ny) {
            continue;
        }
        let d = bfs[ny as usize * FPS_W + nx as usize];
        if d < best_d {
            best_d = d;
            best_cell = (nx, ny);
        }
    }
    // Center in current cell first when turning into an orthogonal corridor so we never snag corners.
    let step_dx = best_cell.0 - gx;
    let step_dy = best_cell.1 - gy;
    let need_center = (step_dx != 0 && (py - (gy as f32 + 0.5)).abs() > 0.22)
        || (step_dy != 0 && (px - (gx as f32 + 0.5)).abs() > 0.22);
    let (wx, wy) = if need_center {
        (gx as f32 + 0.5, gy as f32 + 0.5)
    } else {
        (best_cell.0 as f32 + 0.5, best_cell.1 as f32 + 0.5)
    };
    let ddx = wx - px;
    let ddy = wy - py;
    let dlen = (ddx * ddx + ddy * ddy).sqrt().max(1e-4);
    let fwd_dot = (ddx * fx + ddy * fy) / dlen;
    let cross = (fx * ddy - fy * ddx) / dlen;

    match space {
        ActionSpace::Continuous { .. } => {
            let turn = (cross * 3.5).clamp(-1.0, 1.0);
            let fwd = if fwd_dot > 0.35 { 1.0 } else { 0.15 };
            Action::Continuous(vec![fwd, dodge_strafe, turn, 0.0])
        }
        ActionSpace::Discrete { .. } => {
            if dodge_strafe != 0.0 {
                Action::Discrete(if dodge_strafe < 0.0 { 5 } else { 6 })
            } else if fwd_dot < 0.84 {
                Action::Discrete(if cross >= 0.0 { 4 } else { 3 })
            } else {
                Action::Discrete(1) // forward
            }
        }
    }
}

pub(super) fn flight3d_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = info.entities.iter().find(|e| e.kind == "player" && e.active) else {
        return space.default_action();
    };
    let (cx, cy, pr) = (player.x, player.y, player.radius.max(2.0));

    // 1. Check for shootable asteroid lined up ahead.
    let shootable = info.entities.iter().any(|e| {
        e.kind == "asteroid"
            && e.active
            && e.radius >= pr * 0.55
            && e.radius < pr * 2.2
            && (e.x - cx).abs() < e.radius * 1.15
            && (e.y - cy).abs() < e.radius * 1.15
    });

    // 2. Evade immediate close hazards (pillars & close asteroids) overlapping center corridor.
    let mut dodge_x = 0.0f32;
    let mut dodge_y = 0.0f32;
    let mut urgent = false;
    for hz in info
        .entities
        .iter()
        .filter(|e| (e.kind == "pillar" || e.kind == "asteroid") && e.active && e.radius >= pr * 0.80)
    {
        let dx = hz.x - cx;
        let dy = hz.y - cy;
        let safe_x = hz.radius * 1.75 + pr * 0.9;
        let in_y = if hz.kind == "pillar" {
            // Pillars rise from floor (larger screen y) up to near their center - height/2.
            cy >= hz.y - hz.radius * 3.0
        } else {
            dy.abs() < hz.radius * 1.65 + pr * 0.8
        };
        if dx.abs() < safe_x && in_y {
            urgent = true;
            // Push away from the hazard's X; break exact ties toward center/right.
            let push_dir = if dx >= 0.0 { -1.0 } else { 1.0 };
            dodge_x += push_dir * (hz.radius / pr).clamp(0.8, 2.5);
            if hz.kind == "asteroid" && dy.abs() < hz.radius * 1.2 {
                dodge_y += if dy >= 0.0 { 0.8 } else { -0.8 };
            }
        }
    }

    // 3. Otherwise fly smoothly toward the closest upcoming ring (largest projected radius).
    let ring = info
        .entities
        .iter()
        .filter(|e| e.kind == "ring" && e.active)
        .max_by(|a, b| a.radius.total_cmp(&b.radius));

    let (cmd_x, cmd_y, want_fire) = if urgent {
        (dodge_x.clamp(-1.0, 1.0), dodge_y.clamp(-1.0, 1.0), shootable)
    } else if let Some(r) = ring {
        let ex = (r.x - cx) / (pr * 2.2);
        // Screen Y increases downward, so ring above center (`r.y < cy`) requires positive pitch (`up`).
        let ey = (cy - r.y) / (pr * 2.2);
        (ex.clamp(-1.0, 1.0), ey.clamp(-1.0, 1.0), shootable)
    } else {
        (0.0, 0.0, shootable)
    };

    match space {
        ActionSpace::Continuous { .. } => {
            Action::Continuous(vec![cmd_x, cmd_y, if want_fire { 1.0 } else { -1.0 }])
        }
        ActionSpace::Discrete { .. } => {
            let dead = 0.22;
            if urgent {
                if cmd_x.abs() >= cmd_y.abs() {
                    Action::Discrete(if cmd_x < 0.0 { 1 } else { 2 })
                } else {
                    Action::Discrete(if cmd_y > 0.0 { 3 } else { 4 })
                }
            } else if want_fire && cmd_x.abs() < 0.65 && cmd_y.abs() < 0.65 {
                Action::Discrete(5) // fire
            } else if cmd_x.abs() < dead && cmd_y.abs() < dead {
                if want_fire { Action::Discrete(5) } else { Action::Discrete(0) }
            } else if cmd_x.abs() >= cmd_y.abs() {
                Action::Discrete(if cmd_x < 0.0 { 1 } else { 2 })
            } else {
                Action::Discrete(if cmd_y > 0.0 { 3 } else { 4 })
            }
        }
    }
}

pub(super) fn racer3d_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = info.entities.iter().find(|e| e.kind == "player" && e.active) else {
        return space.default_action();
    };
    let cp = info.entities.iter().find(|e| e.kind == "checkpoint" && e.active);
    let road_cx = cp.map(|c| c.x).unwrap_or(player.x);
    let road_r = cp.map(|c| c.radius).unwrap_or(player.radius * 1.5);

    let mut target_x = road_cx;

    // Aim for nearby boost pad if aligned on road.
    if let Some(bp) = info
        .entities
        .iter()
        .filter(|e| e.kind == "boost" && e.active && e.radius >= player.radius * 0.35)
        .max_by(|a, b| a.radius.total_cmp(&b.radius))
        && (bp.x - road_cx).abs() <= road_r * 2.4
    {
        target_x = bp.x;
    }

    // Overtake closest threatening rival car ahead.
    let threat = info
        .entities
        .iter()
        .filter(|e| {
            e.kind == "rival"
                && e.active
                && e.radius >= player.radius * 0.32
                && (e.x - player.x).abs() < (player.radius + e.radius) * 1.45
        })
        .max_by(|a, b| a.radius.total_cmp(&b.radius));

    if let Some(rv) = threat {
        let clear = (player.radius + rv.radius) * 1.75;
        // Pick the passing side closer to road center so we stay on asphalt.
        target_x = if rv.x >= road_cx { rv.x - clear } else { rv.x + clear };
    }

    let err = (target_x - player.x) / player.radius.max(3.0);
    let steer = (err * 0.90).clamp(-1.0, 1.0);
    let throttle = if err.abs() > 2.4 { 0.45 } else { 1.0 };

    match space {
        ActionSpace::Continuous { .. } => Action::Continuous(vec![steer, throttle]),
        ActionSpace::Discrete { .. } => {
            if steer < -0.22 {
                Action::Discrete(3) // left
            } else if steer > 0.22 {
                Action::Discrete(4) // right
            } else {
                Action::Discrete(1) // accel
            }
        }
    }
}
