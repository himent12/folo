//! Closed-loop expert policies for the core world suite (`arena`, `breakout`, `drive`).

use crate::world::types::{Action, ActionSpace, StepInfo};

pub(super) fn arena_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(player) = info.entities.iter().find(|e| e.kind == "player" && e.active) else {
        return space.default_action();
    };
    // Seek nearest active star.
    let target = info.entities.iter().filter(|e| e.kind == "star" && e.active).min_by(|a, b| {
        let (adx, ady) = (a.x - player.x, a.y - player.y);
        let (bdx, bdy) = (b.x - player.x, b.y - player.y);
        let da = adx * adx + ady * ady;
        let db = bdx * bdx + bdy * bdy;
        da.total_cmp(&db)
    });
    let (mut dx, mut dy) = match target {
        Some(t) => (t.x - player.x, t.y - player.y),
        None => (0.0, 0.0),
    };
    let len = (dx * dx + dy * dy).sqrt();
    if len > 1e-4 {
        dx /= len;
        dy /= len;
    }
    // Repel gently from close obstacles and bouncers.
    for e in info.entities.iter().filter(|e| (e.kind == "bouncer" || e.kind == "obstacle") && e.active) {
        let rx = player.x - e.x;
        let ry = player.y - e.y;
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
        ActionSpace::Discrete { .. } => {
            let thresh = 0.35;
            let ix = if dx < -thresh {
                -1
            } else if dx > thresh {
                1
            } else {
                0
            };
            let iy = if dy < -thresh {
                -1
            } else if dy > thresh {
                1
            } else {
                0
            };
            let code = match (ix, iy) {
                (0, -1) => 1,  // up
                (0, 1) => 2,   // down
                (-1, 0) => 3,  // left
                (1, 0) => 4,   // right
                (-1, -1) => 5, // up_left
                (1, -1) => 6,  // up_right
                (-1, 1) => 7,  // down_left
                (1, 1) => 8,   // down_right
                _ => 0,
            };
            Action::Discrete(code)
        }
    }
}

pub(super) fn breakout_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(paddle) = info.entities.iter().find(|e| e.kind == "paddle" && e.active) else {
        return space.default_action();
    };
    let Some(ball) = info.entities.iter().find(|e| e.kind == "ball" && e.active) else {
        return space.default_action();
    };
    let lead_x = ball.x + ball.vx * 1.5;
    let diff = lead_x - paddle.x;
    match space {
        ActionSpace::Continuous { .. } => {
            let cmd = (diff / paddle.radius.max(4.0)).clamp(-1.0, 1.0);
            Action::Continuous(vec![cmd])
        }
        ActionSpace::Discrete { .. } => {
            let deadband = paddle.radius * 0.25;
            if diff < -deadband {
                Action::Discrete(1) // left
            } else if diff > deadband {
                Action::Discrete(2) // right
            } else {
                Action::Discrete(0) // stay
            }
        }
    }
}

pub(super) fn drive_expert(space: &ActionSpace, info: &StepInfo) -> Action {
    let Some(car) = info.entities.iter().find(|e| e.kind == "car" && e.active) else {
        return space.default_action();
    };
    let Some(gate) = info.entities.iter().find(|e| e.kind == "checkpoint" && e.active) else {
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
    let mut tx = gate.x - car.x;
    let mut ty = gate.y - car.y;
    let tlen = (tx * tx + ty * ty).sqrt().max(1e-4);
    tx /= tlen;
    ty /= tlen;

    // Gently evade patrolling hazard if close ahead.
    if let Some(haz) = info.entities.iter().find(|e| e.kind == "hazard" && e.active) {
        let rx = car.x - haz.x;
        let ry = car.y - haz.y;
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

    let cross = hx * ty - hy * tx;
    let dot = hx * tx + hy * ty;
    let steer = (cross * 2.2).clamp(-1.0, 1.0);
    let throttle = if dot < 0.0 { 0.25 } else { (0.45 + 0.55 * dot).clamp(0.2, 1.0) };

    match space {
        ActionSpace::Continuous { .. } => Action::Continuous(vec![steer, throttle]),
        ActionSpace::Discrete { .. } => {
            if steer < -0.25 {
                Action::Discrete(3) // left
            } else if steer > 0.25 {
                Action::Discrete(4) // right
            } else if throttle > 0.1 {
                Action::Discrete(1) // accel
            } else {
                Action::Discrete(0) // coast
            }
        }
    }
}
