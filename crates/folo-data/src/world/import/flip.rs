//! Automatic horizontal-flip action map inference ([`infer_flip_action_map`]).

use crate::world::augment::FlipActionMap;
use crate::world::types::ActionSpace;
use std::collections::HashMap;

/// Splits an action or dimension name into lowercase alphanumeric tokens, handling snake_case,
/// kebab-case, spaces, punctuation, and camelCase boundaries (e.g. `"steerLeft"` -> `["steer", "left"]`).
fn tokenize_name(raw: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = raw.trim().chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if !c.is_ascii_alphanumeric() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if c.is_ascii_uppercase() && !cur.is_empty() {
            let prev = chars[i - 1];
            let next_lower = chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
            if prev.is_ascii_lowercase() || prev.is_ascii_digit() || (prev.is_ascii_uppercase() && next_lower)
            {
                tokens.push(std::mem::take(&mut cur));
            }
        }
        cur.push(c.to_ascii_lowercase());
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn flip_token(tok: &str) -> Option<&'static str> {
    match tok {
        "left" => Some("right"),
        "right" => Some("left"),
        "west" => Some("east"),
        "east" => Some("west"),
        "ccw" => Some("cw"),
        "cw" => Some("ccw"),
        "counterclockwise" => Some("clockwise"),
        "clockwise" => Some("counterclockwise"),
        _ => None,
    }
}

fn mirror_tokens(tokens: &[String]) -> Option<String> {
    let mut changed = false;
    let mut out = Vec::with_capacity(tokens.len());
    for tok in tokens {
        if let Some(swapped) = flip_token(tok) {
            out.push(swapped);
            changed = true;
        } else {
            out.push(tok.as_str());
        }
    }
    if !changed {
        return None;
    }
    let joined = out.join("_");
    let orig = tokens.join("_");
    (joined != orig).then_some(joined)
}

fn mirror_compact(compact: &str) -> Option<String> {
    let has_left = compact.contains("left");
    let has_right = compact.contains("right");
    match (has_left, has_right) {
        (true, false) => Some(compact.replace("left", "right")),
        (false, true) => Some(compact.replace("right", "left")),
        _ => None,
    }
}

fn is_horizontal_continuous_dim(raw: &str) -> bool {
    let tokens = tokenize_name(raw);
    if tokens.is_empty() {
        return false;
    }
    let norm = tokens.join("_");
    if matches!(
        norm.as_str(),
        "steer"
            | "steering"
            | "steer_angle"
            | "steering_angle"
            | "dx"
            | "vx"
            | "ax"
            | "fx"
            | "x"
            | "yaw"
            | "yaw_rate"
            | "turn"
            | "turn_rate"
            | "pan"
            | "pan_rate"
            | "pan_vel"
            | "paddle_vel"
            | "paddle_x"
            | "strafe"
            | "lateral"
            | "horiz"
            | "horizontal"
            | "roll"
            | "heading_delta"
            | "angular_z"
            | "ang_z"
    ) {
        return true;
    }
    if tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "steer"
                | "steering"
                | "dx"
                | "vx"
                | "ax"
                | "yaw"
                | "turn"
                | "pan"
                | "strafe"
                | "lateral"
                | "horiz"
                | "horizontal"
        )
    }) {
        return true;
    }
    let has_x_tok = tokens.iter().any(|t| t == "x");
    let has_motion_tok = tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "vel"
                | "velocity"
                | "acc"
                | "accel"
                | "pos"
                | "position"
                | "delta"
                | "move"
                | "force"
                | "speed"
                | "cmd"
                | "axis"
                | "paddle"
                | "linear"
                | "lin"
                | "target"
                | "dir"
                | "step"
                | "offset"
                | "shift"
                | "trans"
                | "translation"
        )
    });
    has_x_tok && has_motion_tok
}

/// Automatically infers a horizontal-flip [`FlipActionMap`] from action or dimension names.
///
/// - For [`ActionSpace::Discrete`], pairs mirror names case-insensitively (`left` <-> `right`,
///   `up_left` <-> `up_right`, `down_left` <-> `down_right`, `steer_left` <-> `steer_right`,
///   `turn_left` <-> `turn_right`, camelCase, kebab-case, and concatenated forms such as `upleft`/`upright`).
///   Returns `None` if no directional pairs exist or if a directional action is missing its mirror partner.
/// - For [`ActionSpace::Continuous`], negates dimensions whose names indicate horizontal/lateral/yaw control
///   (such as `steer`, `steering`, `dx`, `vx`, `ax`, `yaw`, `turn`, `pan`, `x`, `paddle_vel`) and whose
///   declared bounds span zero symmetrically so negation stays in range.
///   Returns `None` if no eligible horizontal dimension is recognised.
pub fn infer_flip_action_map(space: &ActionSpace) -> Option<FlipActionMap> {
    match space {
        ActionSpace::Discrete { names } => {
            if names.len() < 2 {
                return None;
            }
            let tokenized: Vec<Vec<String>> = names.iter().map(|n| tokenize_name(n)).collect();
            let norm_keys: Vec<String> = tokenized.iter().map(|t| t.join("_")).collect();
            let compact_keys: Vec<String> = tokenized.iter().map(|t| t.concat()).collect();

            let mut by_norm: HashMap<&str, Option<usize>> = HashMap::with_capacity(names.len());
            let mut by_compact: HashMap<&str, Option<usize>> = HashMap::with_capacity(names.len());
            for i in 0..names.len() {
                by_norm.entry(norm_keys[i].as_str()).and_modify(|slot| *slot = None).or_insert(Some(i));
                by_compact.entry(compact_keys[i].as_str()).and_modify(|slot| *slot = None).or_insert(Some(i));
            }

            let mut perm: Vec<u32> = (0..names.len()).map(|i| i as u32).collect();
            let mut any_swapped = false;
            for i in 0..names.len() {
                if let Some(mirrored) = mirror_tokens(&tokenized[i]) {
                    let partner = by_norm.get(mirrored.as_str()).and_then(|v| *v)?;
                    if partner == i {
                        return None;
                    }
                    perm[i] = partner as u32;
                    any_swapped = true;
                } else if let Some(mirrored) = mirror_compact(&compact_keys[i]) {
                    let partner = by_compact.get(mirrored.as_str()).and_then(|v| *v)?;
                    if partner == i {
                        return None;
                    }
                    perm[i] = partner as u32;
                    any_swapped = true;
                }
            }

            if !any_swapped {
                return None;
            }
            // Verify involution: flipping twice always returns the original action.
            for (i, &p) in perm.iter().enumerate() {
                if perm[p as usize] as usize != i {
                    return None;
                }
            }
            Some(FlipActionMap::Discrete { perm })
        }
        ActionSpace::Continuous { dim, names, low, high } => {
            let count = (*dim).min(names.len()).min(low.len()).min(high.len());
            let dims: Vec<usize> = (0..count)
                .filter(|&i| {
                    is_horizontal_continuous_dim(&names[i])
                        && low[i] <= 0.0
                        && high[i] >= 0.0
                        && -high[i] >= low[i] - 1e-6
                        && -low[i] <= high[i] + 1e-6
                })
                .collect();
            if dims.is_empty() { None } else { Some(FlipActionMap::ContinuousNegate { dims }) }
        }
    }
}
