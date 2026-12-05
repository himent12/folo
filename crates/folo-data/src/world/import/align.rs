//! Timestamp alignment and dataset-wide action-space inference for world dataset importers.

use crate::error::{DataError, Result};
use crate::world::dataset::EpisodeTransitions;
use crate::world::import::log::{ActionLogMapping, LogRecord, RawAction, TimestampAlignMode};
use crate::world::types::{ActionSpace, DoneFlag};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Upper bound on inferred discrete action space size when no explicit [`ActionSpace`] is given.
const MAX_INFERRED_DISCRETE_ACTIONS: u32 = 65_536;

/// Validates that `src_names` and `target_names` contain the exact same set of unique dimension names
/// and returns `perm` where `perm[dst]` is the source index for `target_names[dst]`.
pub(crate) fn compute_dim_permutation(
    src_names: &[String],
    target_names: &[String],
) -> std::result::Result<Vec<usize>, String> {
    if src_names.len() != target_names.len() {
        return Err(format!(
            "continuous action dimension names mismatch: got {src_names:?}, expected {target_names:?}"
        ));
    }
    let mut src_pos = HashMap::with_capacity(src_names.len());
    for (i, name) in src_names.iter().enumerate() {
        if src_pos.insert(name.as_str(), i).is_some() {
            return Err(format!("duplicate continuous action dimension name {name:?} in {src_names:?}"));
        }
    }
    let mut perm = Vec::with_capacity(target_names.len());
    let mut seen_target = HashSet::with_capacity(target_names.len());
    for name in target_names {
        if !seen_target.insert(name.as_str()) {
            return Err(format!("duplicate continuous action dimension name {name:?} in {target_names:?}"));
        }
        let Some(&idx) = src_pos.get(name.as_str()) else {
            return Err(format!(
                "continuous action dimension names mismatch: got {src_names:?}, expected {target_names:?}"
            ));
        };
        perm.push(idx);
    }
    Ok(perm)
}

/// Validates and reorders a single row's named continuous action into `canonical` dimension order.
pub(crate) fn align_row_dim_names(
    canonical: &mut Option<Vec<String>>,
    action: &mut RawAction,
    row_names: Option<Vec<String>>,
) -> std::result::Result<(), String> {
    let Some(rnames) = row_names else {
        return Ok(());
    };
    if let Some(canon) = canonical.as_deref() {
        let perm = compute_dim_permutation(&rnames, canon)?;
        if let RawAction::Vec(vals) = action
            && perm.iter().enumerate().any(|(dst, &src)| dst != src)
        {
            *vals = perm.iter().map(|&src| vals[src]).collect();
        }
    } else {
        let _ = compute_dim_permutation(&rnames, &rnames)?;
        *canonical = Some(rnames);
    }
    Ok(())
}

fn is_generic_single_action_col(name: &str) -> bool {
    matches!(name.to_ascii_lowercase().as_str(), "action" | "act" | "actions" | "cmd" | "command" | "label")
}

fn compute_episode_permutations(
    episode_dim_names: &[Option<Vec<String>>],
    canonical: Option<&[String]>,
    dim: usize,
    allow_generic_1d: bool,
) -> Result<Vec<Option<Vec<usize>>>> {
    let Some(canon) = canonical else {
        return Ok(vec![None; episode_dim_names.len()]);
    };
    let mut perms = Vec::with_capacity(episode_dim_names.len());
    for (ep_idx, ep_names_opt) in episode_dim_names.iter().enumerate() {
        let Some(ep_names) = ep_names_opt.as_deref() else {
            perms.push(None);
            continue;
        };
        if allow_generic_1d && dim == 1 && ep_names.len() == 1 && is_generic_single_action_col(&ep_names[0]) {
            perms.push(None);
            continue;
        }
        let perm = compute_dim_permutation(ep_names, canon)
            .map_err(|m| DataError::Format(format!("episode #{ep_idx}: {m}")))?;
        perms.push(Some(perm));
    }
    Ok(perms)
}

/// Aligns log records to `num_frames - 1` transitions using either timestamps (when present and enabled)
/// or 1:1 transition index alignment.
///
/// For 1:1 index alignment, accepts either `num_frames - 1` records (one per transition) or `num_frames`
/// records (one per frame, using the first `num_frames - 1` records).
pub(crate) fn align_records_to_frames(
    records: &[LogRecord],
    num_frames: usize,
    fps: f32,
    mapping: &ActionLogMapping,
    context: &str,
) -> Result<Vec<LogRecord>> {
    if num_frames < 2 {
        return Err(DataError::Format(format!(
            "{context}: episode needs at least 2 frames, got {num_frames}"
        )));
    }
    if records.is_empty() {
        return Err(DataError::Format(format!("{context}: action log is empty")));
    }
    let num_transitions = num_frames - 1;
    let all_have_ts = mapping.align_timestamps && records.iter().all(|r| r.timestamp_s.is_some());

    if all_have_ts {
        let mut sorted: Vec<(f64, usize)> =
            records.iter().enumerate().map(|(i, r)| (r.timestamp_s.expect("checked"), i)).collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let t0 = sorted[0].0;
        let dt = 1.0 / (fps as f64);
        let mut out = Vec::with_capacity(num_transitions);
        for k in 0..num_transitions {
            let target_t = t0 + (k as f64) * dt;
            let chosen = match mapping.timestamp_align {
                TimestampAlignMode::Nearest => {
                    let pos = sorted.partition_point(|&(t, _)| t < target_t);
                    if pos == 0 {
                        sorted[0].1
                    } else if pos >= sorted.len() {
                        sorted[sorted.len() - 1].1
                    } else {
                        let d_prev = (target_t - sorted[pos - 1].0).abs();
                        let d_next = (sorted[pos].0 - target_t).abs();
                        if d_prev <= d_next { sorted[pos - 1].1 } else { sorted[pos].1 }
                    }
                }
                TimestampAlignMode::Previous => {
                    let pos = sorted.partition_point(|&(t, _)| t <= target_t + 1e-9);
                    if pos == 0 { sorted[0].1 } else { sorted[pos - 1].1 }
                }
            };
            out.push(records[chosen].clone());
        }
        return Ok(out);
    }

    if records.len() == num_transitions || records.len() == num_frames {
        Ok(records[..num_transitions].to_vec())
    } else {
        Err(DataError::Format(format!(
            "{context}: expected {num_transitions} (or {num_frames}) action records for {num_frames} frames, got {}",
            records.len()
        )))
    }
}

/// Resolves a unified dataset-wide [`ActionSpace`] and builds [`EpisodeTransitions`] for every episode.
pub(crate) fn resolve_action_space_and_transitions(
    episode_logs: &[Vec<LogRecord>],
    episode_dim_names: &[Option<Vec<String>>],
    explicit_space: Option<&ActionSpace>,
    has_rewards: bool,
    has_dones: bool,
) -> Result<(ActionSpace, Vec<EpisodeTransitions>)> {
    if episode_logs.is_empty() {
        return Err(DataError::Format("no episodes to import".into()));
    }

    let (space, perms) = if let Some(s) = explicit_space {
        s.validate()?;
        let perms = match s {
            ActionSpace::Continuous { dim, names, .. } if names.len() == *dim => {
                compute_episode_permutations(episode_dim_names, Some(names.as_slice()), *dim, true)?
            }
            _ => vec![None; episode_logs.len()],
        };
        (s.clone(), perms)
    } else {
        infer_action_space(episode_logs, episode_dim_names)?
    };

    let name_to_idx: HashMap<String, u32> = match &space {
        ActionSpace::Discrete { names } => {
            names.iter().enumerate().map(|(i, n)| (n.to_ascii_lowercase(), i as u32)).collect()
        }
        ActionSpace::Continuous { .. } => HashMap::new(),
    };

    let mut all_transitions = Vec::with_capacity(episode_logs.len());
    for (ep_idx, recs) in episode_logs.iter().enumerate() {
        let ep_perm = perms.get(ep_idx).and_then(|p| p.as_deref());
        let mut actions_discrete =
            if space.is_discrete() { Vec::with_capacity(recs.len()) } else { Vec::new() };
        let mut actions_continuous =
            if space.is_continuous() { Vec::with_capacity(recs.len() * space.size()) } else { Vec::new() };
        let mut rewards = has_rewards.then(|| Vec::with_capacity(recs.len()));
        let mut dones = has_dones.then(|| Vec::with_capacity(recs.len()));

        for (step_idx, rec) in recs.iter().enumerate() {
            match &space {
                ActionSpace::Discrete { names } => {
                    let idx = match &rec.action {
                        RawAction::Int(id) => {
                            if (*id as usize) >= names.len() {
                                return Err(DataError::Format(format!(
                                    "episode #{ep_idx} step {step_idx}: discrete action {id} out of range (space has {} actions)",
                                    names.len()
                                )));
                            }
                            *id
                        }
                        RawAction::Name(name) => {
                            if let Some(exact) = names.iter().position(|n| n == name) {
                                exact as u32
                            } else if let Some(&ci) = name_to_idx.get(&name.to_ascii_lowercase()) {
                                ci
                            } else {
                                return Err(DataError::Format(format!(
                                    "episode #{ep_idx} step {step_idx}: unknown discrete action {name:?} (expected one of {names:?})"
                                )));
                            }
                        }
                        RawAction::Float(v) => {
                            return Err(DataError::Format(format!(
                                "episode #{ep_idx} step {step_idx}: float action {v} is incompatible with discrete action space"
                            )));
                        }
                        RawAction::Vec(v) => {
                            return Err(DataError::Format(format!(
                                "episode #{ep_idx} step {step_idx}: vector action of len {} is incompatible with discrete action space",
                                v.len()
                            )));
                        }
                    };
                    actions_discrete.push(idx);
                }
                ActionSpace::Continuous { dim, low, high, .. } => {
                    let mut vals: Vec<f32> = match &rec.action {
                        RawAction::Vec(v) => v.clone(),
                        RawAction::Float(v) => vec![*v],
                        RawAction::Int(v) => vec![*v as f32],
                        RawAction::Name(name) => {
                            return Err(DataError::Format(format!(
                                "episode #{ep_idx} step {step_idx}: string action {name:?} is incompatible with continuous action space"
                            )));
                        }
                    };
                    if vals.len() != *dim {
                        return Err(DataError::Format(format!(
                            "episode #{ep_idx} step {step_idx}: continuous action dim {} != expected {dim}",
                            vals.len()
                        )));
                    }
                    if let Some(perm) = ep_perm
                        && perm.iter().enumerate().any(|(dst, &src)| dst != src)
                    {
                        vals = perm.iter().map(|&src| vals[src]).collect();
                    }
                    for (d, &v) in vals.iter().enumerate() {
                        if !v.is_finite() {
                            return Err(DataError::Format(format!(
                                "episode #{ep_idx} step {step_idx}: non-finite continuous action {v} at dim {d}"
                            )));
                        }
                        if v < low[d] || v > high[d] {
                            return Err(DataError::Format(format!(
                                "episode #{ep_idx} step {step_idx}: continuous action dim {d} value {v} outside bounds [{}, {}]",
                                low[d], high[d]
                            )));
                        }
                    }
                    actions_continuous.extend_from_slice(&vals);
                }
            }
            if let Some(ref mut rvec) = rewards {
                rvec.push(rec.reward.unwrap_or(0.0));
            }
            if let Some(ref mut dvec) = dones {
                dvec.push(rec.done.unwrap_or(DoneFlag::Running));
            }
        }
        all_transitions.push(EpisodeTransitions { actions_discrete, actions_continuous, rewards, dones });
    }
    Ok((space, all_transitions))
}

fn infer_action_space(
    episode_logs: &[Vec<LogRecord>],
    episode_dim_names: &[Option<Vec<String>>],
) -> Result<(ActionSpace, Vec<Option<Vec<usize>>>)> {
    let mut has_int = false;
    let mut has_name = false;
    let mut has_float = false;
    let mut vec_dim: Option<usize> = None;
    let mut max_int = 0u32;
    let mut seen_names: BTreeSet<String> = BTreeSet::new();

    for recs in episode_logs {
        for rec in recs {
            match &rec.action {
                RawAction::Int(id) => {
                    has_int = true;
                    max_int = max_int.max(*id);
                }
                RawAction::Name(s) => {
                    has_name = true;
                    seen_names.insert(s.clone());
                }
                RawAction::Float(_) => {
                    has_float = true;
                }
                RawAction::Vec(v) => {
                    if v.is_empty() {
                        return Err(DataError::Format("continuous action vector cannot be empty".into()));
                    }
                    if let Some(prev) = vec_dim {
                        if prev != v.len() {
                            return Err(DataError::Format(format!(
                                "inconsistent continuous action vector dimensions: {prev} vs {}",
                                v.len()
                            )));
                        }
                    } else {
                        vec_dim = Some(v.len());
                    }
                }
            }
        }
    }

    if has_name && (has_float || vec_dim.is_some()) {
        return Err(DataError::Format(
            "cannot mix discrete string actions with continuous numeric actions".into(),
        ));
    }
    if has_name && has_int {
        return Err(DataError::Format(
            "cannot mix discrete string action names with integer action IDs without an explicit ActionSpace"
                .into(),
        ));
    }
    if let Some(dim) = vec_dim {
        if has_int || has_float {
            return Err(DataError::Format(
                "cannot mix scalar actions with vector actions across episodes".into(),
            ));
        }
        let canonical = episode_dim_names.iter().find_map(|d| d.as_deref());
        let perms = compute_episode_permutations(episode_dim_names, canonical, dim, false)?;
        let space = infer_continuous_space(episode_logs, &perms, dim, canonical)?;
        return Ok((space, perms));
    }
    if has_float {
        let canonical = episode_dim_names.iter().find_map(|d| d.as_deref());
        let perms = compute_episode_permutations(episode_dim_names, canonical, 1, false)?;
        let space = infer_continuous_space(episode_logs, &perms, 1, canonical)?;
        return Ok((space, perms));
    }
    if has_name {
        let names: Vec<String> = seen_names.into_iter().collect();
        return Ok((ActionSpace::Discrete { names }, vec![None; episode_logs.len()]));
    }
    if has_int {
        let count = (max_int as u64) + 1;
        if count > MAX_INFERRED_DISCRETE_ACTIONS as u64 {
            return Err(DataError::Format(format!(
                "inferred discrete action count {count} (from max action ID {max_int}) exceeds maximum \
                 {MAX_INFERRED_DISCRETE_ACTIONS} (provide an explicit ActionSpace if intentional)"
            )));
        }
        let names = (0..count as usize).map(|i| format!("action_{i}")).collect();
        return Ok((ActionSpace::Discrete { names }, vec![None; episode_logs.len()]));
    }
    Err(DataError::Format("no actions found in imported logs".into()))
}

fn infer_continuous_space(
    episode_logs: &[Vec<LogRecord>],
    perms: &[Option<Vec<usize>>],
    dim: usize,
    dim_names: Option<&[String]>,
) -> Result<ActionSpace> {
    let mut low = vec![f32::INFINITY; dim];
    let mut high = vec![f32::NEG_INFINITY; dim];
    for (ep_idx, recs) in episode_logs.iter().enumerate() {
        let ep_perm = perms.get(ep_idx).and_then(|p| p.as_deref());
        for rec in recs {
            match &rec.action {
                RawAction::Vec(v) => {
                    for d in 0..dim {
                        let src = ep_perm.map_or(d, |p| p[d]);
                        let x = v[src];
                        if !x.is_finite() {
                            return Err(DataError::Format(format!("non-finite action value {x}")));
                        }
                        low[d] = low[d].min(x);
                        high[d] = high[d].max(x);
                    }
                }
                RawAction::Float(x) => {
                    if !x.is_finite() {
                        return Err(DataError::Format(format!("non-finite action value {x}")));
                    }
                    low[0] = low[0].min(*x);
                    high[0] = high[0].max(*x);
                }
                RawAction::Int(i) => {
                    let x = *i as f32;
                    low[0] = low[0].min(x);
                    high[0] = high[0].max(x);
                }
                RawAction::Name(_) => {}
            }
        }
    }
    let names: Vec<String> = match dim_names {
        Some(n) if n.len() == dim && n.iter().all(|s| !s.trim().is_empty()) => n.to_vec(),
        _ => (0..dim).map(|d| format!("action_{d}")).collect(),
    };
    let space = ActionSpace::Continuous { dim, names, low, high };
    space.validate()?;
    Ok(space)
}
