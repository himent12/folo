//! Closed-loop expert policies for the core world suite (`arena`, `breakout`, `drive`).

use super::{dist2, find_active, sign_dir};
use crate::world::types::{Action, ActionSpace, StepInfo};

pub(super) fn arena_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = find_active(info, "player") else { return space.default_action() };
    let target =
        info.entities.iter().filter(|e| e.kind == "star" && e.active).min_by(|a, b| {
            dist2(a.x, a.y, player.x, player.y).total_cmp(&dist2(b.x, b.y, player.x, player.y))
        });
    let (mut dx, mut dy) = target.map_or((0.0, 0.0), |t| (t.x - player.x, t.y - player.y));
    let len = (dx * dx + dy * dy).sqrt();
    if len > 1e-4 {
        dx /= len;
        dy /= len;
    }
    for e in info.entities.iter().filter(|e| (e.kind == "bouncer" || e.kind == "obstacle") && e.active) {
        let (rx, ry) = (player.x - e.x, player.y - e.y);
        let d2 = rx * rx + ry * ry;
        let avoid = (player.radius + e.radius) * 2.2;
        if d2 > 1e-4 && d2 < avoid * avoid {
            let d = d2.sqrt();
            let w = (avoid - d) / avoid;
            dx += (rx / d) * w * 0.9;
            dy += (ry / d) * w * 0.9;
        }
    }
    let norm = (dx * dx + dy * dy).sqrt();
    if norm > 1e-4 {
        dx /= norm;
        dy /= norm;
    }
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

pub(super) fn breakout_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let (Some(paddle), Some(ball)) = (find_active(info, "paddle"), find_active(info, "ball")) else {
        return space.default_action();
    };
    let diff = (ball.x + ball.vx * 1.5) - paddle.x;
    match space {
        ActionSpace::Continuous { .. } => {
            Action::Continuous(vec![(diff / paddle.radius.max(4.0)).clamp(-1.0, 1.0)])
        }
        ActionSpace::Discrete { .. } => {
            let deadband = paddle.radius * 0.25;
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
    let (mut tx, mut ty) = (gate.x - car.x, gate.y - car.y);
    let tlen = (tx * tx + ty * ty).sqrt().max(1e-4);
    tx /= tlen;
    ty /= tlen;
    if let Some(haz) = find_active(info, "hazard") {
        let (rx, ry) = (car.x - haz.x, car.y - haz.y);
        let d2 = rx * rx + ry * ry;
        let avoid = (car.radius + haz.radius) * 3.0;
        if d2 > 1e-4 && d2 < avoid * avoid {
            let d = d2.sqrt();
            let w = (avoid - d) / avoid;
            tx += (rx / d) * w * 1.1;
            ty += (ry / d) * w * 1.1;
            let n = (tx * tx + ty * ty).sqrt().max(1e-4);
            tx /= n;
            ty /= n;
        }
    }
    let (cross, dot) = (hx * ty - hy * tx, hx * tx + hy * ty);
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
