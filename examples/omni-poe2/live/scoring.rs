//! Detection conversion, threat risk, counterfactual branch scoring, Fast-Actor fallback,
//! and dynamic tactical callout banner helpers for `omni-poe2 live`.

use folo_vision::nms::Detection;

use crate::{
    ACTION_NAMES, CLASS_NAMES, NUM_ACTIONS, argmax_finite, finite_f32, finite_f64, tactical_threat_risk,
};

use super::protocol::{DEFAULT_HP_PCT, DEFAULT_MANA_PCT, LiveActionBranch, LiveBoxOut, sanitize_unit_f32};

/// Convert raw pixel-space [`Detection`]s into normalized finite [`LiveBoxOut`] records.
pub(crate) fn dets_to_live_boxes(dets: &[Detection], w: f32, h: f32) -> Vec<LiveBoxOut> {
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return Vec::new();
    }
    dets.iter()
        .filter(|d| {
            d.bbox.x1.is_finite()
                && d.bbox.y1.is_finite()
                && d.bbox.x2.is_finite()
                && d.bbox.y2.is_finite()
                && d.score.is_finite()
        })
        .filter_map(|d| {
            let x1 = (d.bbox.x1 / w).clamp(0.0, 1.0);
            let y1 = (d.bbox.y1 / h).clamp(0.0, 1.0);
            let x2 = (d.bbox.x2 / w).clamp(0.0, 1.0);
            let y2 = (d.bbox.y2 / h).clamp(0.0, 1.0);
            if !(x2 > x1 && y2 > y1) {
                return None;
            }
            Some(LiveBoxOut {
                class_id: d.class,
                class_name: CLASS_NAMES.get(d.class as usize).copied().unwrap_or("obj").to_string(),
                cx: 0.5 * (x1 + x2),
                cy: 0.5 * (y1 + y2),
                w: x2 - x1,
                h: y2 - y1,
                score: finite_f32(d.score),
            })
        })
        .collect()
}

/// Compute scalar tactical threat risk in `[0.0, 2.5]` from pixel-space detections & hero HP.
pub(crate) fn dets_threat_risk(dets: &[Detection], w: f32, h: f32, hp_pct: f32) -> f64 {
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let tuples: Vec<(u32, f32, f32, f32, f32)> = dets
        .iter()
        .filter(|d| {
            d.bbox.x1.is_finite()
                && d.bbox.y1.is_finite()
                && d.bbox.x2.is_finite()
                && d.bbox.y2.is_finite()
                && d.score.is_finite()
        })
        .map(|d| {
            (
                d.class,
                0.5 * (d.bbox.x1 + d.bbox.x2) / w,
                0.5 * (d.bbox.y1 + d.bbox.y2) / h,
                (d.bbox.x2 - d.bbox.x1) / w,
                (d.bbox.y2 - d.bbox.y1) / h,
            )
        })
        .collect();
    finite_f64(f64::from(tactical_threat_risk(&tuples, hp_pct)))
}

/// Life Flask HP gate: boosts Life Flask (`action 7`) when HP is depleted and suppresses
/// wasteful flasks when HP is healthy.
#[inline]
pub(crate) fn life_flask_gate(action_idx: usize, hp: f32) -> f64 {
    if action_idx != 7 {
        return 0.0;
    }
    if hp < 0.45 {
        1.10 * f64::from(0.50 - hp)
    } else if hp < 0.68 {
        0.0
    } else if hp < 0.82 {
        -0.65
    } else {
        -1.35
    }
}

/// Score all 8 counterfactual MPC rollout branches using reward, critic value, risk, done prob,
/// and the Life Flask HP gate; returns `(branches, best_idx, any_valid)` with NaN/Inf-safe argmax.
/// Invalid/non-finite branches get `valid: false` and `rl_score: 0.0` and never beat valid scores.
pub(crate) fn score_mpc_branches(
    cum_r: &[f64; NUM_ACTIONS],
    max_d: &[f64; NUM_ACTIONS],
    mean_risk: &[f64; NUM_ACTIONS],
    term_vals: &[f64],
    branch_ok: &[bool; NUM_ACTIONS],
    disc: f64,
    hp_pct: f32,
) -> (Vec<LiveActionBranch>, usize, bool) {
    let hp = sanitize_unit_f32(hp_pct, DEFAULT_HP_PCT);
    let mut branches = Vec::with_capacity(NUM_ACTIONS);
    let mut argmax_scores = [f64::NEG_INFINITY; NUM_ACTIONS];
    let mut any_valid = false;
    for a in 0..NUM_ACTIONS {
        let tv = term_vals.get(a).copied().unwrap_or(f64::NAN);
        let inputs_ok = branch_ok[a]
            && cum_r[a].is_finite()
            && max_d[a].is_finite()
            && mean_risk[a].is_finite()
            && tv.is_finite()
            && disc.is_finite();
        let raw_score = if inputs_ok {
            cum_r[a] + disc * tv - 0.55 * mean_risk[a] - 1.5 * max_d[a] + life_flask_gate(a, hp)
        } else {
            f64::NEG_INFINITY
        };
        let valid = inputs_ok && raw_score.is_finite();
        if valid {
            argmax_scores[a] = raw_score;
            any_valid = true;
        }
        branches.push(LiveActionBranch {
            action_id: a as u32,
            action_name: ACTION_NAMES[a].to_string(),
            cum_reward: finite_f64(cum_r[a]),
            threat_risk: finite_f64(mean_risk[a]),
            max_done_prob: finite_f64(max_d[a]),
            terminal_value: finite_f64(tv),
            rl_score: if valid { raw_score } else { 0.0 },
            valid,
        });
    }
    let best_idx = if any_valid { argmax_finite(&argmax_scores) } else { 0 };
    (branches, best_idx, any_valid)
}

/// Fast deterministic threat heuristic fallback when Fast-Actor-Only runs without an `OmniActorCritic`.
pub(crate) fn score_heuristic_fallback(
    cur_boxes: &[LiveBoxOut],
    cur_risk: f64,
    hp_pct: f32,
    mana_pct: f32,
    base_val: f64,
) -> (Vec<LiveActionBranch>, usize) {
    let hp = sanitize_unit_f32(hp_pct, DEFAULT_HP_PCT);
    let mana = sanitize_unit_f32(mana_pct, DEFAULT_MANA_PCT);
    let (mut px, mut py) = (0.50f32, 0.46f32);
    for b in cur_boxes {
        if b.class_id == 0 && (b.cx - 0.50).hypot(b.cy - 0.46) < 0.20 {
            px = b.cx;
            py = b.cy;
            break;
        }
    }
    let (mut evade_x, mut evade_y) = (0.0f64, 0.0f64);
    let mut has_enemy = false;
    for b in cur_boxes {
        let dx = f64::from(px - b.cx);
        let dy = f64::from(py - b.cy);
        let dist = dx.hypot(dy).max(0.04);
        match b.class_id {
            2 => {
                let w = 1.4 / (dist + 0.08);
                evade_x += (dx / dist) * w;
                evade_y += (dy / dist) * w;
            }
            3 => {
                let w = 0.9 / (dist + 0.10);
                evade_x += (dx / dist) * w;
                evade_y += (dy / dist) * w;
            }
            1 => {
                has_enemy = true;
                if dist < 0.25 {
                    let w = 0.6 / (dist + 0.10);
                    evade_x += (dx / dist) * w;
                    evade_y += (dy / dist) * w;
                }
            }
            _ => {}
        }
    }
    let evade_mag = evade_x.hypot(evade_y);
    let (ex, ey) = if evade_mag > 1e-4 { (evade_x / evade_mag, evade_y / evade_mag) } else { (0.0, 0.0) };

    let mut raw = [0.0f64; NUM_ACTIONS];
    raw[0] = if cur_risk < 0.45 { 0.42 } else { 0.05 - 0.35 * cur_risk };
    let move_scale = 0.20 + 0.55 * cur_risk.min(1.5);
    raw[1] = move_scale * (-ey); // Move/Kite North
    raw[2] = move_scale * ey; // Move/Kite South
    raw[3] = move_scale * (-ex); // Move/Kite West
    raw[4] = move_scale * ex; // Move/Kite East
    raw[5] = if cur_risk >= 0.65 { 0.35 + 0.85 * cur_risk } else { -0.10 + 0.30 * cur_risk };
    raw[6] = if has_enemy && cur_risk < 0.60 && mana >= 0.28 { 0.58 } else { -0.15 };
    raw[7] = (if hp < 0.42 { 0.95 } else { 0.0 }) + life_flask_gate(7, hp);

    let mut branches = Vec::with_capacity(NUM_ACTIONS);
    let mut argmax_scores = [f64::NEG_INFINITY; NUM_ACTIONS];
    for a in 0..NUM_ACTIONS {
        let sc = finite_f64(raw[a]);
        argmax_scores[a] = sc;
        branches.push(LiveActionBranch {
            action_id: a as u32,
            action_name: ACTION_NAMES[a].to_string(),
            cum_reward: 0.0,
            threat_risk: finite_f64(cur_risk),
            max_done_prob: 0.0,
            terminal_value: finite_f64(base_val),
            rl_score: sc,
            valid: true,
        });
    }
    let best_idx = argmax_finite(&argmax_scores);
    (branches, best_idx)
}

/// Build the dynamic Co-Pilot tactical callout banner matching the chosen action & lookahead.
pub(crate) fn build_live_callout_banner(
    chosen_id: u32,
    hp_pct: f32,
    cur_risk: f64,
    fut_boxes: &[LiveBoxOut],
    lookahead_sec: f64,
    recommendation_valid: bool,
) -> String {
    if !recommendation_valid {
        if chosen_id == 0 {
            return "HOLD / FALLBACK — NON-FINITE MODEL OUTPUT".to_string();
        }
        let act_label = ACTION_NAMES.get(chosen_id as usize).copied().unwrap_or("HOLD").to_uppercase();
        return format!("{act_label} / FALLBACK — NON-FINITE MODEL OUTPUT");
    }
    let hp = sanitize_unit_f32(hp_pct, DEFAULT_HP_PCT);
    let hp_100 = hp * 100.0;
    if chosen_id == 7 {
        return if hp < 0.40 {
            format!("POP LIFE FLASK — HP CRITICAL ({hp_100:.0}%)!")
        } else {
            format!("POP LIFE FLASK — RECOVER LIFE ({hp_100:.0}%)")
        };
    }
    if hp < 0.40 {
        let act_label =
            ACTION_NAMES.get(chosen_id as usize).copied().unwrap_or("HOLD & ATTACK").to_uppercase();
        return format!("{act_label} — HP CRITICAL ({hp_100:.0}%)!");
    }
    let has_aoe = fut_boxes.iter().any(|b| b.class_id == 2);
    let has_proj = fut_boxes.iter().any(|b| b.class_id == 3);
    let horizon_lbl = if lookahead_sec > 0.01 { format!(" IN +{lookahead_sec:.2}s") } else { String::new() };
    match chosen_id {
        5 if has_aoe => format!("DODGE ROLL — BOSS AOE SLAM{horizon_lbl}!"),
        5 if has_proj => "DODGE ROLL — INCOMING PROJECTILE VOLLEY!".to_string(),
        5 => "DODGE ROLL — EVADE HIGH THREAT ZONE!".to_string(),
        6 => "SKILL BURST — DPS WINDOW OPEN!".to_string(),
        1..=4 if cur_risk >= 0.65 || has_aoe => {
            format!("{} — REPOSITION OUT OF DANGER!", ACTION_NAMES[chosen_id as usize].to_uppercase())
        }
        1..=4 => format!("{} — MAINTAIN KITING ANGLE", ACTION_NAMES[chosen_id as usize].to_uppercase()),
        _ => "HOLD & ATTACK — PRESSURE TARGET".to_string(),
    }
}
