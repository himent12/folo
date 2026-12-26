//! Timestamp alignment and dataset-wide action-space inference for world dataset importers.

use crate::error::{DataError, Result};
use crate::world::bail_fmt;
use crate::world::dataset::EpisodeTransitions;
use crate::world::import::WorldImportConfig;
use crate::world::import::log::{ParsedLog, RawAction, TimestampAlignMode};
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
    let mismatch = || {
        format!("continuous action dimension names mismatch: got {src_names:?}, expected {target_names:?}")
    };
    if src_names.len() != target_names.len() {
        return Err(mismatch());
    }
    let mut src_pos = HashMap::with_capacity(src_names.len());
    for (i, name) in src_names.iter().enumerate() {
        if src_pos.insert(name.as_str(), i).is_some() {
            return Err(format!("duplicate continuous action dimension name {name:?} in {src_names:?}"));
        }
    }
    let mut seen_target = HashSet::with_capacity(target_names.len());
    target_names
        .iter()
        .map(|name| {
            if !seen_target.insert(name.as_str()) {
                return Err(format!(
                    "duplicate continuous action dimension name {name:?} in {target_names:?}"
                ));
            }
            src_pos.get(name.as_str()).copied().ok_or_else(mismatch)
        })
        .collect()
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
    logs: &[&ParsedLog],
    canonical: Option<&[String]>,
    dim: usize,
    allow_generic_1d: bool,
) -> Result<Vec<Option<Vec<usize>>>> {
    let Some(canon) = canonical else {
        return Ok(vec![None; logs.len()]);
    };
    let mut perms = Vec::with_capacity(logs.len());
    for (ep_idx, log) in logs.iter().enumerate() {
        let Some(ep_names) = log.dim_names.as_deref() else {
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
pub(super) fn align_records_to_frames(
    mut log: ParsedLog,
    num_frames: usize,
    cfg: &WorldImportConfig,
    context: &str,
) -> Result<ParsedLog> {
    let records = &mut log.records;
    if num_frames < 2 {
        bail_fmt!("{context}: episode needs at least 2 frames, got {num_frames}");
    }
    if records.is_empty() {
        bail_fmt!("{context}: action log is empty");
    }
    let num_transitions = num_frames - 1;
    let all_have_ts = cfg.mapping.align_timestamps && records.iter().all(|r| r.timestamp_s.is_some());

    if all_have_ts {
        let mut sorted: Vec<(f64, usize)> =
            records.iter().enumerate().map(|(i, r)| (r.timestamp_s.expect("checked"), i)).collect();
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let (t0, dt) = (sorted[0].0, 1.0 / (cfg.fps as f64));
        log.records = (0..num_transitions)
            .map(|k| {
                let target_t = t0 + (k as f64) * dt;
                let chosen = match cfg.mapping.timestamp_align {
                    TimestampAlignMode::Nearest => {
                        let pos = sorted.partition_point(|&(t, _)| t < target_t);
                        if pos == 0 {
                            sorted[0].1
                        } else if pos >= sorted.len() {
                            sorted[sorted.len() - 1].1
                        } else if (target_t - sorted[pos - 1].0).abs() <= (sorted[pos].0 - target_t).abs() {
                            sorted[pos - 1].1
                        } else {
                            sorted[pos].1
                        }
                    }
                    TimestampAlignMode::Previous => {
                        sorted[sorted.partition_point(|&(t, _)| t <= target_t + 1e-9).saturating_sub(1)].1
                    }
                };
                records[chosen].clone()
            })
            .collect();
        return Ok(log);
    }

    if records.len() == num_transitions || records.len() == num_frames {
        records.truncate(num_transitions);
        Ok(log)
    } else {
        bail_fmt!(
            "{context}: expected {num_transitions} (or {num_frames}) action records for {num_frames} frames, got {}",
            records.len()
        )
    }
}

/// Resolves a unified dataset-wide [`ActionSpace`] and builds [`EpisodeTransitions`] for every episode.
pub(crate) fn resolve_action_space_and_transitions(
    logs: &[&ParsedLog],
    explicit_space: Option<&ActionSpace>,
    has_rewards: bool,
    has_dones: bool,
) -> Result<(ActionSpace, Vec<EpisodeTransitions>)> {
    if logs.is_empty() {
        bail_fmt!("no episodes to import");
    }

    let (space, perms) = if let Some(s) = explicit_space {
        s.validate()?;
        let perms = match s {
            ActionSpace::Continuous { dim, names, .. } if names.len() == *dim => {
                compute_episode_permutations(logs, Some(names.as_slice()), *dim, true)?
            }
            _ => vec![None; logs.len()],
        };
        (s.clone(), perms)
    } else {
        infer_action_space(logs)?
    };

    let name_to_idx: HashMap<String, u32> = match &space {
        ActionSpace::Discrete { names } => {
            names.iter().enumerate().map(|(i, n)| (n.to_ascii_lowercase(), i as u32)).collect()
        }
        ActionSpace::Continuous { .. } => HashMap::new(),
    };

    let mut all_transitions = Vec::with_capacity(logs.len());
    for (ep_idx, log) in logs.iter().enumerate() {
        let recs = &log.records;
        let ep_perm = perms.get(ep_idx).and_then(|p| p.as_deref());
        let mut actions_discrete =
            if space.is_discrete() { Vec::with_capacity(recs.len()) } else { Vec::new() };
        let mut actions_continuous =
            if space.is_continuous() { Vec::with_capacity(recs.len() * space.size()) } else { Vec::new() };
        let mut rewards = has_rewards.then(|| Vec::with_capacity(recs.len()));
        let mut dones = has_dones.then(|| Vec::with_capacity(recs.len()));

        for (step_idx, rec) in recs.iter().enumerate() {
            let serr = |msg: String| DataError::Format(format!("episode #{ep_idx} step {step_idx}: {msg}"));
            match &space {
                ActionSpace::Discrete { names } => {
                    let idx = match &rec.action {
                        RawAction::Int(id) => {
                            if (*id as usize) >= names.len() {
                                return Err(serr(format!(
                                    "discrete action {id} out of range (space has {} actions)",
                                    names.len()
                                )));
                            }
                            *id
                        }
                        RawAction::Name(name) => names
                            .iter()
                            .position(|n| n == name)
                            .map(|i| i as u32)
                            .or_else(|| name_to_idx.get(&name.to_ascii_lowercase()).copied())
                            .ok_or_else(|| {
                                serr(format!("unknown discrete action {name:?} (expected one of {names:?})"))
                            })?,
                        RawAction::Float(v) => {
                            return Err(serr(format!(
                                "float action {v} is incompatible with discrete action space"
                            )));
                        }
                        RawAction::Vec(v) => {
                            return Err(serr(format!(
                                "vector action of len {} is incompatible with discrete action space",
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
                            return Err(serr(format!(
                                "string action {name:?} is incompatible with continuous action space"
                            )));
                        }
                    };
                    if vals.len() != *dim {
                        return Err(serr(format!("continuous action dim {} != expected {dim}", vals.len())));
                    }
                    if let Some(perm) = ep_perm
                        && perm.iter().enumerate().any(|(dst, &src)| dst != src)
                    {
                        vals = perm.iter().map(|&src| vals[src]).collect();
                    }
                    for (d, &v) in vals.iter().enumerate() {
                        if !v.is_finite() {
                            return Err(serr(format!("non-finite continuous action {v} at dim {d}")));
                        }
                        if v < low[d] || v > high[d] {
                            return Err(serr(format!(
                                "continuous action dim {d} value {v} outside bounds [{}, {}]",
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

fn infer_action_space(logs: &[&ParsedLog]) -> Result<(ActionSpace, Vec<Option<Vec<usize>>>)> {
    let (mut has_int, mut has_name, mut has_float, mut max_int) = (false, false, false, 0u32);
    let (mut vec_dim, mut seen_names): (Option<usize>, BTreeSet<String>) = (None, BTreeSet::new());

    for rec in logs.iter().flat_map(|l| &l.records) {
        match &rec.action {
            RawAction::Int(id) => (has_int, max_int) = (true, max_int.max(*id)),
            RawAction::Name(s) => {
                has_name = true;
                seen_names.insert(s.clone());
            }
            RawAction::Float(_) => has_float = true,
            RawAction::Vec(v) => {
                if v.is_empty() {
                    bail_fmt!("continuous action vector cannot be empty");
                }
                if let Some(prev) = vec_dim
                    && prev != v.len()
                {
                    bail_fmt!("inconsistent continuous action vector dimensions: {prev} vs {}", v.len());
                }
                vec_dim = Some(v.len());
            }
        }
    }

    if has_name && (has_float || vec_dim.is_some()) {
        bail_fmt!("cannot mix discrete string actions with continuous numeric actions");
    }
    if has_name && has_int {
        bail_fmt!(
            "cannot mix discrete string action names with integer action IDs without an explicit ActionSpace"
        );
    }
    if let Some(dim) = vec_dim.or(has_float.then_some(1)) {
        if vec_dim.is_some() && (has_int || has_float) {
            bail_fmt!("cannot mix scalar actions with vector actions across episodes");
        }
        let canonical = logs.iter().find_map(|log| log.dim_names.as_deref());
        let perms = compute_episode_permutations(logs, canonical, dim, false)?;
        let space = infer_continuous_space(logs, &perms, dim, canonical)?;
        return Ok((space, perms));
    }
    if has_name {
        return Ok((
            ActionSpace::Discrete { names: seen_names.into_iter().collect() },
            vec![None; logs.len()],
        ));
    }
    if has_int {
        let count = (max_int as u64) + 1;
        if count > MAX_INFERRED_DISCRETE_ACTIONS as u64 {
            bail_fmt!(
                "inferred discrete action count {count} (from max action ID {max_int}) exceeds maximum \
                 {MAX_INFERRED_DISCRETE_ACTIONS} (provide an explicit ActionSpace if intentional)"
            );
        }
        let names = (0..count as usize).map(|i| format!("action_{i}")).collect();
        return Ok((ActionSpace::Discrete { names }, vec![None; logs.len()]));
    }
    bail_fmt!("no actions found in imported logs")
}

fn infer_continuous_space(
    logs: &[&ParsedLog],
    perms: &[Option<Vec<usize>>],
    dim: usize,
    dim_names: Option<&[String]>,
) -> Result<ActionSpace> {
    let mut low = vec![f32::INFINITY; dim];
    let mut high = vec![f32::NEG_INFINITY; dim];
    for (ep_idx, log) in logs.iter().enumerate() {
        let ep_perm = perms.get(ep_idx).and_then(|p| p.as_deref());
        for rec in &log.records {
            match &rec.action {
                RawAction::Vec(v) => {
                    for d in 0..dim {
                        let x = v[ep_perm.map_or(d, |p| p[d])];
                        if !x.is_finite() {
                            bail_fmt!("non-finite action value {x}");
                        }
                        (low[d], high[d]) = (low[d].min(x), high[d].max(x));
                    }
                }
                RawAction::Float(x) => {
                    if !x.is_finite() {
                        bail_fmt!("non-finite action value {x}");
                    }
                    (low[0], high[0]) = (low[0].min(*x), high[0].max(*x));
                }
                RawAction::Int(i) => (low[0], high[0]) = (low[0].min(*i as f32), high[0].max(*i as f32)),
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
