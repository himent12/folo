//! Continuous 60 Hz mouse-aim `(aim_x, aim_y)`, continuous movement `(move_dx, move_dy)`,
//! and multi-bind tactical action synthesis for `omni-poe2 live`.
//!
//! Pure geometry + RL policy synthesis from screen-space detections and `OmniActorCritic` action
//! scores (runs in < 0.05 ms on CPU with zero OS input side effects; actual optional desktop
//! dispatch lives exclusively in the opt-in client layer).

use serde::{Deserialize, Serialize};

use super::protocol::{DEFAULT_HP_PCT, DEFAULT_MANA_PCT, LiveActionBranch, LiveBoxOut, sanitize_unit_f32};

/// Safe playable viewport clamp for synthesized cursor coordinates so the aim target stays off
/// screen edges, title bars, bottom orbs, and flask/skill chrome.
const AIM_X_MIN: f32 = 0.12;
const AIM_X_MAX: f32 = 0.88;
const AIM_Y_MIN: f32 = 0.10;
const AIM_Y_MAX: f32 = 0.78;

/// Default screen-space hero anchor in PoE2 isometric gameplay.
const DEFAULT_HERO_X: f32 = 0.50;
const DEFAULT_HERO_Y: f32 = 0.46;

/// Active multi-bind control state emitted every tick alongside continuous cursor aim.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveButtonsOut {
    pub primary_attack: bool,
    pub secondary_skill: bool,
    pub skill_burst: bool,
    pub dodge_roll: bool,
    pub life_flask: bool,
    pub move_w: bool,
    pub move_a: bool,
    pub move_s: bool,
    pub move_d: bool,
}

/// Structured 60 Hz continuous mouse-aim + movement + multi-bind control output (`FLR1` JSON).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiveControlOutput {
    /// Smoothed normalized cursor aim X in `[0.0, 1.0]`.
    pub aim_x: f32,
    /// Smoothed normalized cursor aim Y in `[0.0, 1.0]`.
    pub aim_y: f32,
    /// Tracked normalized hero anchor X in `[0.0, 1.0]`.
    pub hero_x: f32,
    /// Tracked normalized hero anchor Y in `[0.0, 1.0]`.
    pub hero_y: f32,
    /// Continuous movement direction X in `[-1.0, 1.0]` (`-1` = West/A, `+1` = East/D).
    pub move_dx: f32,
    /// Continuous movement direction Y in `[-1.0, 1.0]` (`-1` = North/W, `+1` = South/S).
    pub move_dy: f32,
    /// Active key/mouse button flags for this tick.
    pub buttons: LiveButtonsOut,
    /// Aiming strategy label (`"target_lock"`, `"evade_vector"`, `"kite_target"`, `"center_guard"`).
    pub cursor_mode: String,
    /// Optional locked target box (`cx, cy, w, h` normalized) when aiming at a detected entity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_box: Option<[f32; 4]>,
    /// Optional locked target class label (`"enemy"`, `"aoe"`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_class: Option<String>,
}

/// Stateful exponential cursor smoother & hero anchor tracker for 60+ Hz control stability.
#[derive(Clone, Debug)]
pub struct CursorController {
    hero_x: f32,
    hero_y: f32,
    aim_x: f32,
    aim_y: f32,
    initialized: bool,
}

impl Default for CursorController {
    fn default() -> Self {
        Self::new()
    }
}

impl CursorController {
    /// Construct a fresh cursor controller centered on the hero.
    pub fn new() -> Self {
        Self { hero_x: DEFAULT_HERO_X, hero_y: DEFAULT_HERO_Y, aim_x: 0.56, aim_y: 0.44, initialized: false }
    }

    /// Reset tracked hero anchor and smoothed cursor state (e.g., on `Reset` or scene cut).
    pub fn reset(&mut self) {
        self.hero_x = DEFAULT_HERO_X;
        self.hero_y = DEFAULT_HERO_Y;
        self.aim_x = 0.56;
        self.aim_y = 0.44;
        self.initialized = false;
    }

    /// Synthesize continuous cursor aim, continuous movement vector, and active binds for one tick.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        chosen_action_id: u32,
        cur_boxes: &[LiveBoxOut],
        branches: &[LiveActionBranch],
        cur_risk: f64,
        hp_pct: f32,
        mana_pct: f32,
        recommendation_valid: bool,
    ) -> LiveControlOutput {
        let hp = sanitize_unit_f32(hp_pct, DEFAULT_HP_PCT);
        let mana = sanitize_unit_f32(mana_pct, DEFAULT_MANA_PCT);
        let risk = if cur_risk.is_finite() { cur_risk.max(0.0) } else { 0.0 };

        // 1. Update EMA hero anchor from highest-confidence central hero box (`class 0`).
        let mut best_hero: Option<(f32, f32, f32)> = None;
        for b in cur_boxes {
            if b.class_id != 0 || !box_is_finite(b) || b.score < 0.30 {
                continue;
            }
            let dist = (b.cx - DEFAULT_HERO_X).hypot(b.cy - DEFAULT_HERO_Y);
            if dist < 0.22 && best_hero.is_none_or(|(s, _, _)| b.score > s) {
                best_hero = Some((b.score, b.cx, b.cy));
            }
        }
        if let Some((_, hx, hy)) = best_hero {
            if self.initialized {
                self.hero_x += 0.35 * (hx - self.hero_x);
                self.hero_y += 0.35 * (hy - self.hero_y);
            } else {
                self.hero_x = hx;
                self.hero_y = hy;
            }
        } else if !self.initialized {
            self.hero_x = DEFAULT_HERO_X;
            self.hero_y = DEFAULT_HERO_Y;
        }
        let hx = self.hero_x.clamp(0.25, 0.75);
        let hy = self.hero_y.clamp(0.22, 0.68);

        // 2. Pick primary combat target (`class 1` enemy) while ignoring static PoE2 HUD chrome.
        let mut best_enemy: Option<(f32, &LiveBoxOut)> = None;
        let mut evade_x = 0.0f32;
        let mut evade_y = 0.0f32;
        for b in cur_boxes {
            if !box_is_finite(b) || is_static_poe2_hud_fp(b) {
                continue;
            }
            let dx = hx - b.cx;
            let dy = hy - b.cy;
            let dist = dx.hypot(dy).max(0.04);
            match b.class_id {
                1 if b.score >= 0.28 => {
                    let priority = b.score / (dist + 0.18);
                    if best_enemy.is_none_or(|(p, _)| priority > p) {
                        best_enemy = Some((priority, b));
                    }
                    if dist < 0.22 {
                        let w = 0.55 / (dist + 0.10);
                        evade_x += (dx / dist) * w;
                        evade_y += (dy / dist) * w;
                    }
                }
                2 if b.score >= 0.26 => {
                    let w = 1.50 * b.score / (dist + 0.08);
                    evade_x += (dx / dist) * w;
                    evade_y += (dy / dist) * w;
                }
                3 if b.score >= 0.26 => {
                    let w = 1.00 * b.score / (dist + 0.10);
                    evade_x += (dx / dist) * w;
                    evade_y += (dy / dist) * w;
                }
                _ => {}
            }
        }
        let evade_mag = evade_x.hypot(evade_y);
        let (ex, ey) = if evade_mag > 1e-4 { (evade_x / evade_mag, evade_y / evade_mag) } else { (0.0, 0.0) };

        // 3. Synthesize continuous movement vector `(move_dx, move_dy)` from policy + danger field.
        let (pol_dx, pol_dy) = discrete_move_vec(chosen_action_id);
        let (raw_mdx, raw_mdy) = match chosen_action_id {
            1..=4 => {
                if evade_mag > 0.15 {
                    (0.65 * pol_dx + 0.35 * ex, 0.65 * pol_dy + 0.35 * ey)
                } else {
                    (pol_dx, pol_dy)
                }
            }
            5 => {
                if evade_mag > 0.15 {
                    (ex, ey)
                } else {
                    best_move_branch_vec(branches)
                }
            }
            7 => {
                if risk >= 0.45 && evade_mag > 0.15 {
                    (ex, ey)
                } else {
                    (0.0, 0.0)
                }
            }
            0 | 6 if risk >= 0.65 && evade_mag > 0.25 => (0.55 * ex, 0.55 * ey),
            _ => (0.0, 0.0),
        };
        let move_norm = raw_mdx.hypot(raw_mdy);
        let (move_dx, move_dy) = if move_norm > 1.0 {
            (raw_mdx / move_norm, raw_mdy / move_norm)
        } else if move_norm < 0.05 {
            (0.0, 0.0)
        } else {
            (raw_mdx, raw_mdy)
        };

        // 4. Synthesize independent continuous mouse aim `(raw_ax, raw_ay)`.
        let enemy_target = best_enemy.map(|(_, b)| b);
        let (raw_ax, raw_ay, cursor_mode, target_box, target_class) = match chosen_action_id {
            5 => {
                // Dodge Roll aims along the escape trajectory so click-to-roll and WASD-roll align.
                let (dx, dy) = if move_dx.hypot(move_dy) > 0.15 {
                    (move_dx, move_dy)
                } else if evade_mag > 0.10 {
                    (ex, ey)
                } else {
                    (0.0, -1.0)
                };
                let norm = dx.hypot(dy).max(1e-4);
                (
                    (hx + 0.24 * (dx / norm)).clamp(AIM_X_MIN, AIM_X_MAX),
                    (hy + 0.22 * (dy / norm)).clamp(AIM_Y_MIN, AIM_Y_MAX),
                    "evade_vector".to_string(),
                    None,
                    None,
                )
            }
            1..=4 => {
                if let Some(en) = enemy_target {
                    // Kiting with WASD while keeping mouse locked onto the enemy/boss.
                    let ax = en.cx.clamp(AIM_X_MIN, AIM_X_MAX);
                    let ay = (en.cy - 0.04 * en.h).clamp(AIM_Y_MIN, AIM_Y_MAX);
                    (
                        ax,
                        ay,
                        "kite_target".to_string(),
                        Some([en.cx, en.cy, en.w, en.h]),
                        Some(en.class_name.clone()),
                    )
                } else {
                    let norm = move_dx.hypot(move_dy).max(1e-4);
                    (
                        (hx + 0.24 * (move_dx / norm)).clamp(AIM_X_MIN, AIM_X_MAX),
                        (hy + 0.22 * (move_dy / norm)).clamp(AIM_Y_MIN, AIM_Y_MAX),
                        "evade_vector".to_string(),
                        None,
                        None,
                    )
                }
            }
            _ => {
                if let Some(en) = enemy_target {
                    let ax = en.cx.clamp(AIM_X_MIN, AIM_X_MAX);
                    let ay = (en.cy - 0.04 * en.h).clamp(AIM_Y_MIN, AIM_Y_MAX);
                    (
                        ax,
                        ay,
                        "target_lock".to_string(),
                        Some([en.cx, en.cy, en.w, en.h]),
                        Some(en.class_name.clone()),
                    )
                } else if evade_mag > 0.20 {
                    (
                        (hx + 0.22 * ex).clamp(AIM_X_MIN, AIM_X_MAX),
                        (hy + 0.20 * ey).clamp(AIM_Y_MIN, AIM_Y_MAX),
                        "evade_vector".to_string(),
                        None,
                        None,
                    )
                } else {
                    (
                        (hx + 0.08).clamp(AIM_X_MIN, AIM_X_MAX),
                        (hy - 0.03).clamp(AIM_Y_MIN, AIM_Y_MAX),
                        "center_guard".to_string(),
                        None,
                        None,
                    )
                }
            }
        };

        // 5. Apply exponential smoothing, velocity clamp, and micro-deadzone for human-smooth aim.
        if !self.initialized {
            self.aim_x = raw_ax;
            self.aim_y = raw_ay;
            self.initialized = true;
        } else {
            let ddx = raw_ax - self.aim_x;
            let ddy = raw_ay - self.aim_y;
            let d = ddx.hypot(ddy);
            if d > 0.008 {
                let step_x = (0.45 * ddx).clamp(-0.18, 0.18);
                let step_y = (0.45 * ddy).clamp(-0.18, 0.18);
                self.aim_x = (self.aim_x + step_x).clamp(AIM_X_MIN, AIM_X_MAX);
                self.aim_y = (self.aim_y + step_y).clamp(AIM_Y_MIN, AIM_Y_MAX);
            }
        }

        // 6. Synthesize multi-bind button flags.
        let has_enemy = enemy_target.is_some();
        let buttons = if !recommendation_valid {
            LiveButtonsOut::default()
        } else {
            LiveButtonsOut {
                primary_attack: chosen_action_id == 0
                    || ((1..=4).contains(&chosen_action_id) && has_enemy && risk < 1.15),
                secondary_skill: chosen_action_id == 0 && has_enemy && mana >= 0.25 && risk < 0.85,
                skill_burst: chosen_action_id == 6 && mana >= 0.18,
                dodge_roll: chosen_action_id == 5,
                life_flask: chosen_action_id == 7 || hp < 0.32,
                move_w: move_dy < -0.28,
                move_s: move_dy > 0.28,
                move_a: move_dx < -0.28,
                move_d: move_dx > 0.28,
            }
        };

        LiveControlOutput {
            aim_x: finite_unit(self.aim_x, 0.5),
            aim_y: finite_unit(self.aim_y, 0.46),
            hero_x: finite_unit(hx, DEFAULT_HERO_X),
            hero_y: finite_unit(hy, DEFAULT_HERO_Y),
            move_dx: finite_signed(move_dx),
            move_dy: finite_signed(move_dy),
            buttons,
            cursor_mode,
            target_box,
            target_class,
        }
    }
}

#[inline]
fn box_is_finite(b: &LiveBoxOut) -> bool {
    b.cx.is_finite()
        && b.cy.is_finite()
        && b.w.is_finite()
        && b.h.is_finite()
        && b.score.is_finite()
        && b.w > 0.0
        && b.h > 0.0
}

#[inline]
fn is_static_poe2_hud_fp(b: &LiveBoxOut) -> bool {
    if b.cx < 0.14 && b.cy < 0.25 {
        return true;
    }
    if b.cy > 0.77 && (b.cx < 0.24 || b.cx > 0.76) {
        return true;
    }
    if b.cy > 0.84 && b.score < 0.65 {
        return true;
    }
    if b.cx > 0.80 && b.cy < 0.24 && b.score < 0.65 {
        return true;
    }
    false
}

#[inline]
fn discrete_move_vec(action_id: u32) -> (f32, f32) {
    match action_id {
        1 => (0.0, -1.0), // Move/Kite North
        2 => (0.0, 1.0),  // Move/Kite South
        3 => (-1.0, 0.0), // Move/Kite West
        4 => (1.0, 0.0),  // Move/Kite East
        _ => (0.0, 0.0),
    }
}

fn best_move_branch_vec(branches: &[LiveActionBranch]) -> (f32, f32) {
    let mut best: Option<(f64, u32)> = None;
    for br in branches {
        if !(1..=4).contains(&br.action_id) || !br.valid || !br.rl_score.is_finite() {
            continue;
        }
        if best.is_none_or(|(sc, _)| br.rl_score > sc) {
            best = Some((br.rl_score, br.action_id));
        }
    }
    best.map_or((0.0, -1.0), |(_, id)| discrete_move_vec(id))
}

#[inline]
fn finite_unit(v: f32, default: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { default }
}

#[inline]
fn finite_signed(v: f32) -> f32 {
    if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_box(class_id: u32, class_name: &str, cx: f32, cy: f32, score: f32) -> LiveBoxOut {
        LiveBoxOut { class_id, class_name: class_name.to_string(), cx, cy, w: 0.10, h: 0.14, score }
    }

    #[test]
    fn attack_and_kite_lock_cursor_onto_enemy_while_wasd_moves_independently() {
        let mut ctrl = CursorController::new();
        let boxes = vec![
            mk_box(0, "player", 0.50, 0.46, 0.95),
            mk_box(1, "enemy", 0.72, 0.32, 0.88),
            // Static top-left party portrait FP must never steal target lock.
            mk_box(1, "enemy", 0.06, 0.16, 0.99),
        ];
        // Action 3 = Move/Kite West while enemy is East-Northeast.
        let out = ctrl.update(3, &boxes, &[], 0.40, 0.85, 0.80, true);
        assert_eq!(out.cursor_mode, "kite_target");
        assert!(out.aim_x > 0.65, "cursor should aim at East enemy, got {}", out.aim_x);
        assert!(out.buttons.move_a, "WASD should kite West");
        assert!(out.buttons.primary_attack, "should keep attacking while kiting enemy");
        assert!(!out.buttons.life_flask);
        assert_eq!(out.target_class.as_deref(), Some("enemy"));
    }

    #[test]
    fn dodge_roll_aims_away_from_nearby_aoe() {
        let mut ctrl = CursorController::new();
        let boxes = vec![
            mk_box(0, "player", 0.50, 0.46, 0.96),
            // AoE directly below/right of hero -> escape should aim up/left.
            mk_box(2, "aoe", 0.62, 0.60, 0.82),
        ];
        let out = ctrl.update(5, &boxes, &[], 1.40, 0.72, 0.60, true);
        assert_eq!(out.cursor_mode, "evade_vector");
        assert!(out.buttons.dodge_roll);
        assert!(out.aim_x < 0.48, "dodge aim should point left of hero, got {}", out.aim_x);
        assert!(out.aim_y < 0.44, "dodge aim should point above hero, got {}", out.aim_y);
        assert!(out.move_dx < 0.0 && out.move_dy < 0.0);
    }

    #[test]
    fn invalid_recommendation_disarms_all_buttons_and_low_hp_triggers_flask() {
        let mut ctrl = CursorController::new();
        let out_invalid = ctrl.update(6, &[], &[], f64::NAN, 0.80, 0.80, false);
        assert_eq!(out_invalid.buttons, LiveButtonsOut::default());

        let out_flask = ctrl.update(0, &[], &[], 0.5, 0.25, 0.80, true);
        assert!(out_flask.buttons.life_flask, "critical HP < 0.32 must trigger life_flask");
    }
}
