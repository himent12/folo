//! Closed-loop expert policies for the core world suite (`arena`, `breakout`, `drive`).

use super::{dist2, find_active, paddle_1d_action, radial_avoid, sign_dir};
use crate::world::types::{Action, ActionSpace, StepInfo};

pub(super) fn arena_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = find_active(info, "player") else { return space.default_action() };
    let target =
        info.entities.iter().filter(|e| e.kind == "star" && e.active).min_by(|a, b| {
            dist2(a.x, a.y, player.x, player.y).total_cmp(&dist2(b.x, b.y, player.x, player.y))
        });
    let mut dir = target.map_or((0.0, 0.0), |t| (t.x - player.x, t.y - player.y));
    let len = (dir.0 * dir.0 + dir.1 * dir.1).sqrt();
    if len > 1e-4 {
        dir = (dir.0 / len, dir.1 / len);
    }
    for e in info.entities.iter().filter(|e| (e.kind == "bouncer" || e.kind == "obstacle") && e.active) {
        radial_avoid(player, e, 2.2, 0.9, &mut dir);
    }
    let norm = (dir.0 * dir.0 + dir.1 * dir.1).sqrt();
    let (dx, dy) = if norm > 1e-4 { (dir.0 / norm, dir.1 / norm) } else { dir };
    match space {
        ActionSpace::Continuous { .. } => Action::Continuous(vec![dx.clamp(-1.0, 1.0), dy.clamp(-1.0, 1.0)]),
        ActionSpace::Discrete { .. } => Action::Discrete(match (sign_dir(dx, 0.35), sign_dir(dy, 0.35)) {
            (0, -1) => 1,
            (0, 1) => 2,
            (-1, 0) => 3,
            (1, 0) => 4,
            (-1, -1) => 5,
            (1, -1) => 6,
            (-1, 1) => 7,
            (1, 1) => 8,
            _ => 0,
        }),
    }
}

crate::short_fns!(pub(super) fn breakout_expert(space: &ActionSpace, info: &StepInfo) -> Action => { let (Some(paddle), Some(ball)) = (find_active(info, "paddle"), find_active(info, "ball")) else { return space.default_action(); }; paddle_1d_action(space, (ball.x + ball.vx * 1.5) - paddle.x, paddle.radius.max(4.0), paddle.radius * 0.25) };);

pub(super) fn drive_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let (Some(car), Some(gate)) = (find_active(info, "car"), find_active(info, "checkpoint")) else {
        return space.default_action();
    };
    let spd = (car.vx * car.vx + car.vy * car.vy).sqrt();
    if spd < 1e-3 {
        return match space {
            ActionSpace::Continuous { .. } => Action::Continuous(vec![0.0, 0.8]),
            ActionSpace::Discrete { .. } => Action::Discrete(1),
        };
    }
    let (hx, hy) = (car.vx / spd, car.vy / spd);
    let tlen = dist2(gate.x, gate.y, car.x, car.y).sqrt().max(1e-4);
    let mut dir = ((gate.x - car.x) / tlen, (gate.y - car.y) / tlen);
    if let Some(haz) = find_active(info, "hazard")
        && radial_avoid(car, haz, 3.0, 1.1, &mut dir)
    {
        let n = (dir.0 * dir.0 + dir.1 * dir.1).sqrt().max(1e-4);
        dir = (dir.0 / n, dir.1 / n);
    }
    let (cross, dot) = (hx * dir.1 - hy * dir.0, hx * dir.0 + hy * dir.1);
    let steer = (cross * 2.2).clamp(-1.0, 1.0);
    let throttle = if dot < 0.0 { 0.25 } else { (0.45 + 0.55 * dot).clamp(0.2, 1.0) };
    match space {
        ActionSpace::Continuous { .. } => Action::Continuous(vec![steer, throttle]),
        ActionSpace::Discrete { .. } => Action::Discrete(if steer < -0.25 {
            3
        } else if steer > 0.25 {
            4
        } else if throttle > 0.1 {
            1
        } else {
            0
        }),
    }
}
