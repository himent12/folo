//! Autonomous entity motions, projectile collisions, contact rules, and 2D circle/wall physics.

use super::sim::SimState;
use super::spec::{
    ProceduralContactEffect, ProceduralEnvSpec, ProceduralMotion, ProceduralRole, ProceduralWall,
};
use crate::synthetic::math;
use crate::world::env::dist2;
use crate::world::types::{DoneFlag, event};
use std::f32::consts::{PI, TAU};

pub(crate) fn step_entities(state: &mut SimState, spec: &ProceduralEnvSpec) {
    let px = state.player_x;
    let py = state.player_y;
    for idx in 0..state.entities.len() {
        if !state.entities[idx].active {
            continue;
        }
        let ent_spec = &spec.entities[state.entities[idx].spec_idx];
        let r = ent_spec.radius;
        let spd = ent_spec.speed;

        match ent_spec.motion {
            ProceduralMotion::Static => {
                state.entities[idx].vx = 0.0;
                state.entities[idx].vy = 0.0;
            }
            ProceduralMotion::Patrol | ProceduralMotion::Bounce => {
                let e = &mut state.entities[idx];
                e.x += e.vx;
                e.y += e.vy;
                bounce_bounds(&mut e.x, &mut e.y, &mut e.vx, &mut e.vy, r);
                for w in &spec.walls {
                    if w.solid {
                        bounce_circle_wall(&mut e.x, &mut e.y, &mut e.vx, &mut e.vy, r, w);
                    }
                }
                update_facing(&mut e.facing, e.vx, e.vy);
            }
            ProceduralMotion::Wander => {
                let dtheta = state.rng.uniform(-0.45, 0.45);
                let e = &mut state.entities[idx];
                rotate_unit(&mut e.facing, dtheta);
                e.vx = e.facing[0] * spd;
                e.vy = e.facing[1] * spd;
                e.x += e.vx;
                e.y += e.vy;
                bounce_bounds(&mut e.x, &mut e.y, &mut e.vx, &mut e.vy, r);
                for w in &spec.walls {
                    if w.solid {
                        bounce_circle_wall(&mut e.x, &mut e.y, &mut e.vx, &mut e.vy, r, w);
                    }
                }
                update_facing(&mut e.facing, e.vx, e.vy);
            }
            ProceduralMotion::ChasePlayer => {
                let e = &mut state.entities[idx];
                let (dx, dy) = (px - e.x, py - e.y);
                let d = (dx * dx + dy * dy).sqrt();
                if d > 1e-5 {
                    e.vx = (dx / d) * spd;
                    e.vy = (dy / d) * spd;
                    e.facing = [dx / d, dy / d];
                } else {
                    e.vx = 0.0;
                    e.vy = 0.0;
                }
                e.x = (e.x + e.vx).clamp(r, 1.0 - r);
                e.y = (e.y + e.vy).clamp(r, 1.0 - r);
                for w in &spec.walls {
                    if w.solid {
                        resolve_circle_wall(&mut e.x, &mut e.y, &mut e.vx, &mut e.vy, r, w);
                    }
                }
            }
            ProceduralMotion::FleePlayer => {
                let fallback_ang = state.rng.uniform(0.0, TAU);
                let e = &mut state.entities[idx];
                let (dx, dy) = (e.x - px, e.y - py);
                let d = (dx * dx + dy * dy).sqrt();
                let (ux, uy) = if d > 1e-5 {
                    (dx / d, dy / d)
                } else {
                    let (s, c) = math::sin_cos(fallback_ang);
                    (c, s)
                };
                e.vx = ux * spd;
                e.vy = uy * spd;
                e.facing = [ux, uy];
                e.x += e.vx;
                e.y += e.vy;
                bounce_bounds(&mut e.x, &mut e.y, &mut e.vx, &mut e.vy, r);
                for w in &spec.walls {
                    if w.solid {
                        resolve_circle_wall(&mut e.x, &mut e.y, &mut e.vx, &mut e.vy, r, w);
                    }
                }
            }
            ProceduralMotion::Orbit => {
                let e = &mut state.entities[idx];
                e.orbit_angle = (e.orbit_angle + spd * 2.5).rem_euclid(TAU);
                let (s, c) = math::sin_cos(e.orbit_angle);
                let nx = (e.home_x + e.orbit_radius * c).clamp(r, 1.0 - r);
                let ny = (e.home_y + e.orbit_radius * s).clamp(r, 1.0 - r);
                e.vx = nx - e.x;
                e.vy = ny - e.y;
                e.x = nx;
                e.y = ny;
                update_facing(&mut e.facing, e.vx, e.vy);
            }
            ProceduralMotion::ScrollDown => {
                let e = &mut state.entities[idx];
                e.vx = 0.0;
                e.vy = spd;
                e.facing = [0.0, 1.0];
                e.y += e.vy;
                if e.y - r > 1.0 {
                    if ent_spec.respawn {
                        let nx = state.rng.uniform(r + 0.02, (1.0 - r - 0.02).max(r + 0.03));
                        state.entities[idx].x = nx;
                        state.entities[idx].y = r;
                    } else {
                        state.entities[idx].active = false;
                    }
                }
            }
            ProceduralMotion::ScrollLeft => {
                let e = &mut state.entities[idx];
                e.vx = -spd;
                e.vy = 0.0;
                e.facing = [-1.0, 0.0];
                e.x += e.vx;
                if e.x + r < 0.0 {
                    if ent_spec.respawn {
                        let ny = state.rng.uniform(r + 0.02, (1.0 - r - 0.02).max(r + 0.03));
                        state.entities[idx].x = 1.0 - r;
                        state.entities[idx].y = ny;
                    } else {
                        state.entities[idx].active = false;
                    }
                }
            }
            ProceduralMotion::SineWave => {
                let e = &mut state.entities[idx];
                e.phase = (e.phase + 0.25).rem_euclid(TAU);
                let (s, _) = math::sin_cos(e.phase);
                let nx = e.x + e.vx;
                let ny = (e.home_y + 0.10 * s).clamp(r, 1.0 - r);
                e.vy = ny - e.y;
                e.x = nx;
                e.y = ny;
                if e.x < r {
                    e.x = r;
                    e.vx = e.vx.abs();
                } else if e.x > 1.0 - r {
                    e.x = 1.0 - r;
                    e.vx = -e.vx.abs();
                }
                update_facing(&mut e.facing, e.vx, e.vy);
            }
        }
    }
}

pub(crate) fn step_projectiles(state: &mut SimState, spec: &ProceduralEnvSpec) -> (f32, u32) {
    let mut reward = 0.0f32;
    let mut events = event::NONE;
    let mut keep = Vec::with_capacity(state.projectiles.len());
    let projs = std::mem::take(&mut state.projectiles);

    for mut p in projs {
        p.x += p.vx;
        p.y += p.vy;
        p.ttl = p.ttl.saturating_sub(1);
        if p.ttl == 0 || p.x < -p.r || p.x > 1.0 + p.r || p.y < -p.r || p.y > 1.0 + p.r {
            continue;
        }
        if spec.walls.iter().any(|w| w.solid && circle_hits_wall(p.x, p.y, p.r, w)) {
            events |= event::WALL_BOUNCE;
            continue;
        }

        let mut hit_idx = None;
        for (ei, e) in state.entities.iter().enumerate() {
            if !e.active {
                continue;
            }
            let ent_spec = &spec.entities[e.spec_idx];
            if matches!(ent_spec.role, ProceduralRole::Ally | ProceduralRole::Zone) {
                continue;
            }
            let hit_r = p.r + ent_spec.radius;
            if dist2(p.x, p.y, e.x, e.y) <= hit_r * hit_r {
                hit_idx = Some(ei);
                break;
            }
        }

        if let Some(ei) = hit_idx {
            let ent_spec = &spec.entities[state.entities[ei].spec_idx];
            if ent_spec.role == ProceduralRole::Obstacle {
                events |= event::COLLISION;
                continue;
            }
            let matched = spec.rules.contacts.iter().find(|c| c.with_class == ent_spec.class_name).cloned();
            match matched {
                Some(rule)
                    if matches!(
                        rule.effect,
                        ProceduralContactEffect::CollectRespawn
                            | ProceduralContactEffect::CollectRemove
                            | ProceduralContactEffect::TerminateWin
                    ) =>
                {
                    reward += rule.reward;
                    state.score += rule.reward;
                    events |= event::COLLECT;
                    match rule.effect {
                        ProceduralContactEffect::CollectRespawn => state.respawn_entity(ei, spec),
                        ProceduralContactEffect::CollectRemove => state.entities[ei].active = false,
                        ProceduralContactEffect::TerminateWin => {
                            state.entities[ei].active = false;
                            state.done = DoneFlag::Terminated;
                            events |= event::GOAL;
                        }
                        _ => {}
                    }
                }
                _ => {
                    reward += 1.0;
                    state.score += 1.0;
                    events |= event::COLLECT;
                    if ent_spec.respawn {
                        state.respawn_entity(ei, spec);
                    } else {
                        state.entities[ei].active = false;
                    }
                }
            }
        } else {
            keep.push(p);
        }
    }
    state.projectiles = keep;
    (reward, events)
}

pub(crate) fn resolve_contacts(state: &mut SimState, spec: &ProceduralEnvSpec) -> (f32, u32) {
    let mut reward = 0.0f32;
    let mut events = event::NONE;
    let pr = spec.player.radius;

    for ei in 0..state.entities.len() {
        if state.done.is_done() {
            break;
        }
        if !state.entities[ei].active {
            continue;
        }
        let ent_spec = &spec.entities[state.entities[ei].spec_idx];
        let er = ent_spec.radius;
        let touch_r = pr + er;
        if dist2(state.player_x, state.player_y, state.entities[ei].x, state.entities[ei].y)
            > touch_r * touch_r
        {
            continue;
        }

        let rule = spec.rules.contacts.iter().find(|c| c.with_class == ent_spec.class_name).cloned();
        if let Some(rule) = rule {
            reward += rule.reward;
            state.score += rule.reward;
            match rule.effect {
                ProceduralContactEffect::CollectRespawn => {
                    events |= event::COLLECT;
                    state.respawn_entity(ei, spec);
                }
                ProceduralContactEffect::CollectRemove => {
                    events |= event::COLLECT;
                    state.entities[ei].active = false;
                }
                ProceduralContactEffect::Bounce => {
                    events |= event::COLLISION;
                    bounce_player_entity(state, ei, pr, er, ent_spec.motion == ProceduralMotion::Static);
                }
                ProceduralContactEffect::Damage => {
                    events |= event::COLLISION;
                    state.player_hp = state.player_hp.saturating_sub(1);
                    if state.player_hp == 0 {
                        state.done = DoneFlag::Terminated;
                        events |= event::MISS;
                    } else {
                        bounce_player_entity(state, ei, pr, er, ent_spec.motion == ProceduralMotion::Static);
                    }
                }
                ProceduralContactEffect::TerminateWin => {
                    events |= event::GOAL;
                    state.done = DoneFlag::Terminated;
                }
                ProceduralContactEffect::TerminateLoss => {
                    events |= event::MISS;
                    state.done = DoneFlag::Terminated;
                }
            }
        } else if ent_spec.role == ProceduralRole::Obstacle {
            events |= event::COLLISION;
            bounce_player_entity(state, ei, pr, er, ent_spec.motion == ProceduralMotion::Static);
        }
    }
    (reward, events)
}

fn bounce_player_entity(state: &mut SimState, ei: usize, pr: f32, er: f32, entity_static: bool) {
    let (ex, ey) = (state.entities[ei].x, state.entities[ei].y);
    let (dx, dy) = (state.player_x - ex, state.player_y - ey);
    let d = (dx * dx + dy * dy).sqrt();
    let (nx, ny) = if d > 1e-5 { (dx / d, dy / d) } else { (1.0, 0.0) };
    let overlap = (pr + er - d).max(0.0) + 0.004;
    if entity_static {
        state.player_x = (state.player_x + nx * overlap).clamp(pr, 1.0 - pr);
        state.player_y = (state.player_y + ny * overlap).clamp(pr, 1.0 - pr);
        let vn = state.player_vx * nx + state.player_vy * ny;
        if vn < 0.0 {
            state.player_vx -= 1.6 * vn * nx;
            state.player_vy -= 1.6 * vn * ny;
        }
    } else {
        state.player_x = (state.player_x + nx * overlap * 0.5).clamp(pr, 1.0 - pr);
        state.player_y = (state.player_y + ny * overlap * 0.5).clamp(pr, 1.0 - pr);
        state.entities[ei].x = (ex - nx * overlap * 0.5).clamp(er, 1.0 - er);
        state.entities[ei].y = (ey - ny * overlap * 0.5).clamp(er, 1.0 - er);
        let vn =
            (state.player_vx - state.entities[ei].vx) * nx + (state.player_vy - state.entities[ei].vy) * ny;
        if vn < 0.0 {
            state.player_vx -= vn * nx;
            state.player_vy -= vn * ny;
            state.entities[ei].vx += vn * nx;
            state.entities[ei].vy += vn * ny;
        }
    }
}

pub(crate) fn rotate_unit(v: &mut [f32; 2], radians: f32) {
    if radians.abs() <= 1e-7 {
        return;
    }
    let (s, c) = math::sin_cos(radians);
    let (nx, ny) = (v[0] * c - v[1] * s, v[0] * s + v[1] * c);
    let len = (nx * nx + ny * ny).sqrt().max(1e-6);
    *v = [nx / len, ny / len];
}

pub(crate) fn clamp_speed(vx: &mut f32, vy: &mut f32, max_spd: f32) {
    let mag = (*vx * *vx + *vy * *vy).sqrt();
    if mag > max_spd && mag > 1e-6 {
        let s = max_spd / mag;
        *vx *= s;
        *vy *= s;
    }
}

fn update_facing(facing: &mut [f32; 2], vx: f32, vy: f32) {
    let mag = (vx * vx + vy * vy).sqrt();
    if mag > 1e-5 {
        *facing = [vx / mag, vy / mag];
    }
}

fn bounce_bounds(x: &mut f32, y: &mut f32, vx: &mut f32, vy: &mut f32, r: f32) {
    if *x < r {
        *x = r;
        *vx = vx.abs();
    } else if *x > 1.0 - r {
        *x = 1.0 - r;
        *vx = -vx.abs();
    }
    if *y < r {
        *y = r;
        *vy = vy.abs();
    } else if *y > 1.0 - r {
        *y = 1.0 - r;
        *vy = -vy.abs();
    }
}

/// Result of a continuous swept circle-vs-AABB intersection over `t in [0.0, 1.0]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SweptWallHit {
    /// Earliest entry fraction along the displacement segment in `[0.0, 1.0]`.
    pub t: f64,
    /// Outward unit normal at the contact point (pointing from wall toward circle center).
    pub nx: f32,
    pub ny: f32,
}

pub(crate) fn circle_hits_wall(cx: f32, cy: f32, r: f32, w: &ProceduralWall) -> bool {
    dist2(cx, cy, cx.clamp(w.x, w.x + w.w), cy.clamp(w.y, w.y + w.h)) < r * r
}

/// Exact, deterministic, zero-`libm` swept circle-vs-AABB intersection over `t in [0.0, 1.0]`.
///
/// Tests the segment `(x0, y0) -> (x0 + dx, y0 + dy)` against the open Minkowski sum of `w`
/// with a disc of radius `r` (open X-expanded slab, open Y-expanded slab, and 4 open corner
/// discs of radius `r`), returning the earliest entry time `t in [0.0, 1.0]` and outward normal.
pub(crate) fn swept_circle_wall(
    x0: f64,
    y0: f64,
    dx: f64,
    dy: f64,
    r: f64,
    w: &ProceduralWall,
) -> Option<SweptWallHit> {
    let (wx0, wy0) = (w.x as f64, w.y as f64);
    let (wx1, wy1) = ((w.x + w.w) as f64, (w.y + w.h) as f64);

    let mut best: Option<f64> = None;
    let mut consider = |cand: Option<f64>| {
        if let Some(t) = cand
            && best.is_none_or(|b| t < b)
        {
            best = Some(t);
        }
    };

    consider(segment_open_aabb(x0, y0, dx, dy, wx0 - r, wy0, wx1 + r, wy1));
    consider(segment_open_aabb(x0, y0, dx, dy, wx0, wy0 - r, wx1, wy1 + r));
    consider(segment_open_disc(x0, y0, dx, dy, wx0, wy0, r));
    consider(segment_open_disc(x0, y0, dx, dy, wx1, wy0, r));
    consider(segment_open_disc(x0, y0, dx, dy, wx0, wy1, r));
    consider(segment_open_disc(x0, y0, dx, dy, wx1, wy1, r));

    let t = best?.clamp(0.0, 1.0);
    let (px, py) = (x0 + dx * t, y0 + dy * t);
    let (ox, oy) = (px - px.clamp(wx0, wx1), py - py.clamp(wy0, wy1));
    let d2 = ox * ox + oy * oy;
    let (nx, ny) = if d2 > 1e-18 {
        let d = d2.sqrt();
        ((ox / d) as f32, (oy / d) as f32)
    } else {
        // Circle center is inside the unexpanded wall AABB (only possible at t == 0).
        let (dl, dr, dt, db) = ((px - wx0).abs(), (wx1 - px).abs(), (py - wy0).abs(), (wy1 - py).abs());
        let m = dl.min(dr).min(dt).min(db);
        if m == dl {
            (-1.0, 0.0)
        } else if m == dr {
            (1.0, 0.0)
        } else if m == dt {
            (0.0, -1.0)
        } else {
            (0.0, 1.0)
        }
    };
    Some(SweptWallHit { t, nx, ny })
}

#[allow(clippy::too_many_arguments)]
fn segment_open_aabb(
    x0: f64,
    y0: f64,
    dx: f64,
    dy: f64,
    ax0: f64,
    ay0: f64,
    ax1: f64,
    ay1: f64,
) -> Option<f64> {
    let (tx0, tx1) = if dx == 0.0 {
        if x0 > ax0 && x0 < ax1 {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            return None;
        }
    } else {
        let t0 = (ax0 - x0) / dx;
        let t1 = (ax1 - x0) / dx;
        if t0 <= t1 { (t0, t1) } else { (t1, t0) }
    };
    let (ty0, ty1) = if dy == 0.0 {
        if y0 > ay0 && y0 < ay1 {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            return None;
        }
    } else {
        let t0 = (ay0 - y0) / dy;
        let t1 = (ay1 - y0) / dy;
        if t0 <= t1 { (t0, t1) } else { (t1, t0) }
    };
    let t_enter = tx0.max(ty0);
    let t_exit = tx1.min(ty1);
    if t_enter < t_exit && t_exit > 0.0 && t_enter < 1.0 {
        // Reject 1-ULP corner-tangency artifacts when both slab intersections are finite.
        if t_enter.is_finite() && t_exit.is_finite() && (t_exit - t_enter) <= 1e-13 {
            return None;
        }
        Some(t_enter.max(0.0))
    } else {
        None
    }
}

fn segment_open_disc(x0: f64, y0: f64, dx: f64, dy: f64, cx: f64, cy: f64, r: f64) -> Option<f64> {
    let ox = x0 - cx;
    let oy = y0 - cy;
    let r2 = r * r;
    let c = ox * ox + oy * oy - r2;
    if c < 0.0 {
        return Some(0.0);
    }
    let a = dx * dx + dy * dy;
    if a <= 0.0 {
        return None;
    }
    let b = ox * dx + oy * dy;
    if b >= 0.0 {
        return None;
    }
    // Lagrange identity: b^2 - a*c = a*r^2 - (ox*dy - oy*dx)^2 avoids cancellation on grazing rays.
    let cross = ox * dy - oy * dx;
    let disc = a * r2 - cross * cross;
    if disc <= 1e-14 * a * r2 {
        return None;
    }
    let sqrt_disc = disc.sqrt();
    // Citardauq root avoids cancellation when c is small; non-negative since c >= 0 and -b > 0.
    let t_enter = c / (-b + sqrt_disc);
    if t_enter < 1.0 { Some(t_enter.max(0.0)) } else { None }
}

/// Separates circle `(cx, cy, r)` outside `w` with `skin` clearance and returns the outward normal.
pub(crate) fn push_circle_outside_wall(
    cx: &mut f32,
    cy: &mut f32,
    r: f32,
    w: &ProceduralWall,
    skin: f32,
    fallback_normal: (f32, f32),
) -> (f32, f32) {
    let (wx0, wy0, wx1, wy1) = (w.x, w.y, w.x + w.w, w.y + w.h);
    let (ox, oy) = (*cx - cx.clamp(wx0, wx1), *cy - cy.clamp(wy0, wy1));
    let d2 = ox * ox + oy * oy;
    let target = r + skin;
    if d2 > 1e-10 {
        let d = d2.sqrt();
        let (ux, uy) = (ox / d, oy / d);
        if d < target {
            let push = target - d;
            *cx += ux * push;
            *cy += uy * push;
        }
        (ux, uy)
    } else {
        let (dl, dr, dt, db) = ((*cx - wx0).abs(), (wx1 - *cx).abs(), (*cy - wy0).abs(), (wy1 - *cy).abs());
        let m = dl.min(dr).min(dt).min(db);
        if m == dl {
            *cx = wx0 - target;
            (-1.0, 0.0)
        } else if m == dr {
            *cx = wx1 + target;
            (1.0, 0.0)
        } else if m == dt {
            *cy = wy0 - target;
            (0.0, -1.0)
        } else if m == db {
            *cy = wy1 + target;
            (0.0, 1.0)
        } else {
            fallback_normal
        }
    }
}

pub(crate) fn resolve_circle_wall(
    cx: &mut f32,
    cy: &mut f32,
    vx: &mut f32,
    vy: &mut f32,
    r: f32,
    w: &ProceduralWall,
) -> bool {
    let (x0, y0, x1, y1) = (w.x, w.y, w.x + w.w, w.y + w.h);
    let (dx, dy) = (*cx - cx.clamp(x0, x1), *cy - cy.clamp(y0, y1));
    let d2 = dx * dx + dy * dy;
    if d2 >= r * r {
        return false;
    }
    if d2 > 1e-10 {
        let d = d2.sqrt();
        let (ux, uy) = (dx / d, dy / d);
        let push = r - d + 1e-4;
        *cx = (*cx + ux * push).clamp(r, 1.0 - r);
        *cy = (*cy + uy * push).clamp(r, 1.0 - r);
        let vn = *vx * ux + *vy * uy;
        if vn < 0.0 {
            *vx -= vn * ux;
            *vy -= vn * uy;
        }
    } else {
        let (dl, dr, dt, db) = ((*cx - x0).abs(), (x1 - *cx).abs(), (*cy - y0).abs(), (y1 - *cy).abs());
        let m = dl.min(dr).min(dt).min(db);
        if m == dl {
            *cx = (x0 - r - 1e-4).clamp(r, 1.0 - r);
            *vx = vx.min(0.0);
        } else if m == dr {
            *cx = (x1 + r + 1e-4).clamp(r, 1.0 - r);
            *vx = vx.max(0.0);
        } else if m == dt {
            *cy = (y0 - r - 1e-4).clamp(r, 1.0 - r);
            *vy = vy.min(0.0);
        } else {
            *cy = (y1 + r + 1e-4).clamp(r, 1.0 - r);
            *vy = vy.max(0.0);
        }
    }
    true
}

fn bounce_circle_wall(cx: &mut f32, cy: &mut f32, vx: &mut f32, vy: &mut f32, r: f32, w: &ProceduralWall) {
    let (old_vx, old_vy) = (*vx, *vy);
    if resolve_circle_wall(cx, cy, vx, vy, r, w) {
        if (*vx - old_vx).abs() > 1e-6 {
            *vx = -old_vx;
        }
        if (*vy - old_vy).abs() > 1e-6 {
            *vy = -old_vy;
        }
        if (*vx * *vx + *vy * *vy) < 1e-10 {
            let (s, c) = math::sin_cos(PI * 0.25);
            let spd = (old_vx * old_vx + old_vy * old_vy).sqrt();
            *vx = c * spd;
            *vy = s * spd;
        }
    }
}
