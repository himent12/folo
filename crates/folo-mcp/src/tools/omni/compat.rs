//! Pre-flight compatibility checks between a FOLO-Omni `.folo` checkpoint and a local world dataset.

use std::collections::HashSet;
use std::path::Path;

use folo_data::world::{ActionSpace, WorldStorage};
use folo_omni::{OmniModelConfig, OmniWeightsMeta};
use folo_world::WorldActionConfig;

use super::world_inspect::{InspectedSplit, InspectedWorld, inspect_world_confined};
use super::{read_omni_header, summarize_model_action};
use crate::errors::Error;
use crate::paths::PathPolicy;
use crate::tools::results::{short, summary_classes};
use crate::types::*;

fn summarize_dataset_action(space: &ActionSpace) -> OmniActionSummary {
    match space {
        ActionSpace::Discrete { names } => OmniActionSummary {
            kind: "discrete".into(),
            size: names.len() as u32,
            passive: names.len() == 1,
            names: Some(summary_classes(names)),
            low: None,
            high: None,
        },
        ActionSpace::Continuous { dim, names, low, high } => OmniActionSummary {
            kind: "continuous".into(),
            size: *dim as u32,
            passive: false,
            names: Some(summary_classes(names)),
            low: Some(low.iter().take(100).copied().collect()),
            high: Some(high.iter().take(100).copied().collect()),
        },
    }
}

fn push_issue(
    issues: &mut Vec<OmniCompatIssue>,
    severity: CompatSeverity,
    category: &str,
    message: impl Into<String>,
    fix_hint: impl Into<String>,
) {
    issues.push(OmniCompatIssue {
        severity,
        category: category.into(),
        message: short(&message.into(), 400),
        fix_hint: short(&fix_hint.into(), 300),
    });
}

fn check_action_compat(
    meta: &OmniWeightsMeta,
    ds: &InspectedWorld,
    issues: &mut Vec<OmniCompatIssue>,
) -> bool {
    let ds_space = &ds.manifest.action_space;
    let model_cfg = &meta.model.action;
    let Ok(ds_cfg) = WorldActionConfig::from_action_space(ds_space) else {
        push_issue(
            issues,
            CompatSeverity::Error,
            "action_space",
            "dataset action_space failed validation",
            "fix the `action_space` section of `world.yaml`",
        );
        return false;
    };
    if *model_cfg != ds_cfg {
        let msg = match (model_cfg, &ds_cfg) {
            (
                WorldActionConfig::Discrete { num_actions: m },
                WorldActionConfig::Discrete { num_actions: d },
            ) => format!("discrete action count mismatch: model expects {m} actions, dataset defines {d}"),
            (WorldActionConfig::Continuous { dim: m }, WorldActionConfig::Continuous { dim: d }) => {
                format!(
                    "continuous action dimension mismatch: model expects dim={m}, dataset defines dim={d}"
                )
            }
            (WorldActionConfig::Discrete { num_actions: m }, WorldActionConfig::Continuous { dim: d }) => {
                format!("action kind mismatch: model expects discrete[{m}], dataset defines continuous[{d}]")
            }
            (WorldActionConfig::Continuous { dim: m }, WorldActionConfig::Discrete { num_actions: d }) => {
                format!("action kind mismatch: model expects continuous[{m}], dataset defines discrete[{d}]")
            }
        };
        push_issue(
            issues,
            CompatSeverity::Error,
            "action_space",
            msg,
            "use a world dataset with a matching action_space or initialize a new Omni checkpoint for this action space",
        );
        return false;
    }

    let mut ok = true;
    for (split_name, split) in [("train", &ds.train), ("val", &ds.val), ("test", &ds.test)] {
        if !split.action_errors.is_empty() {
            ok = false;
            let sample = &split.action_errors[0];
            let extra = split.action_errors.len().saturating_sub(1);
            let suffix = if extra > 0 { format!(" (+{extra} more)") } else { String::new() };
            push_issue(
                issues,
                CompatSeverity::Error,
                "action_space",
                format!("{split_name} split contains invalid recorded action(s): {sample}{suffix}"),
                "repair or clamp out-of-range/non-finite recorded actions to match `world.yaml` action_space bounds",
            );
        }
    }

    if let Some(model_space) = meta.action_space.as_ref() {
        match (model_space, ds_space) {
            (ActionSpace::Discrete { names: mn }, ActionSpace::Discrete { names: dn }) if mn != dn => {
                push_issue(
                    issues,
                    CompatSeverity::Warning,
                    "action_space",
                    format!(
                        "architectural discrete action count matches ({}), but action names/order differ: model={mn:?} vs dataset={dn:?}",
                        mn.len()
                    ),
                    "verify discrete action index mapping so model commands correspond to the same dataset actions",
                );
            }
            (
                ActionSpace::Continuous { names: mn, low: ml, high: mh, .. },
                ActionSpace::Continuous { names: dn, low: dl, high: dh, .. },
            ) if mn != dn || ml != dl || mh != dh => {
                push_issue(
                    issues,
                    CompatSeverity::Warning,
                    "action_space",
                    format!(
                        "architectural continuous action dimension matches ({}), but names or bounds differ (model names={mn:?} [{ml:?}..{mh:?}], dataset names={dn:?} [{dl:?}..{dh:?}])",
                        mn.len()
                    ),
                    "rescale or align continuous action bounds and channel ordering before fine-tuning or eval",
                );
            }
            _ => {}
        }
    }
    ok
}

fn validate_sidecar_alignment(
    split_name: &str,
    split: &InspectedSplit,
    sidecar: &folo_data::world::boxes::WorldBoxSidecar,
    require_all_episodes: bool,
    issues: &mut Vec<OmniCompatIssue>,
) -> bool {
    let mut ok = true;
    let mut seen_ids = HashSet::with_capacity(split.episodes.len());
    let mut missing_eps = 0usize;
    let mut first_missing: Option<&str> = None;
    let mut mismatched_eps = 0usize;
    let mut first_mismatch: Option<String> = None;

    for ep in &split.episodes {
        if !seen_ids.insert(ep.id.as_str()) {
            ok = false;
            push_issue(
                issues,
                CompatSeverity::Error,
                "box_sidecar",
                format!("{split_name} split contains duplicate episode id {:?}", ep.id),
                "ensure every episode in a split has a unique episode id before joint training",
            );
            continue;
        }
        match sidecar.episodes.get(ep.id.as_str()) {
            Some(frames) if frames.len() != ep.num_frames => {
                ok = false;
                mismatched_eps += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some(format!(
                        "episode {:?} has {} box frame(s), expected {}",
                        ep.id,
                        frames.len(),
                        ep.num_frames
                    ));
                }
            }
            Some(_) => {}
            None => {
                missing_eps += 1;
                if first_missing.is_none() {
                    first_missing = Some(ep.id.as_str());
                }
            }
        }
    }

    if let Some(detail) = first_mismatch {
        let extra =
            if mismatched_eps > 1 { format!(" (+{} more)", mismatched_eps - 1) } else { String::new() };
        push_issue(
            issues,
            CompatSeverity::Error,
            "box_sidecar",
            format!("{split_name}_boxes.json frame count mismatch: {detail}{extra}"),
            format!(
                "regenerate `{split_name}_boxes.json` so every episode has exactly one box list per frame"
            ),
        );
    }
    if let Some(ep_id) = first_missing {
        let extra = if missing_eps > 1 { format!(" (+{} more)", missing_eps - 1) } else { String::new() };
        if require_all_episodes {
            ok = false;
            push_issue(
                issues,
                CompatSeverity::Error,
                "box_sidecar",
                format!(
                    "{split_name}_boxes.json is missing episode {ep_id:?}{extra} (joint training requires boxes for every train episode)"
                ),
                format!("regenerate `{split_name}_boxes.json` covering all {split_name} episodes"),
            );
        } else {
            push_issue(
                issues,
                CompatSeverity::Warning,
                "box_sidecar",
                format!("{split_name}_boxes.json is missing episode {ep_id:?}{extra}"),
                format!(
                    "regenerate `{split_name}_boxes.json` so all {split_name} episodes have detection labels"
                ),
            );
        }
    }
    ok
}

fn check_boxes_and_classes(
    model: &OmniModelConfig,
    ds: &InspectedWorld,
    issues: &mut Vec<OmniCompatIssue>,
) -> Result<(OmniBoxSidecarPresence, Vec<String>, bool), Error> {
    let mut presence = OmniBoxSidecarPresence { train: false, val: false, test: false };
    let mut loaded: Vec<(&str, Vec<String>)> = Vec::new();
    let mut ok = true;

    for (name, split) in [("train", &ds.train), ("val", &ds.val), ("test", &ds.test)] {
        match &split.sidecar {
            Ok(Some(sidecar)) => {
                match name {
                    "train" => presence.train = true,
                    "val" => presence.val = true,
                    _ => presence.test = true,
                }
                if !validate_sidecar_alignment(name, split, sidecar, name == "train", issues) {
                    ok = false;
                }
                loaded.push((name, sidecar.classes.clone()));
            }
            Ok(None) => {}
            Err(msg) => {
                ok = false;
                push_issue(
                    issues,
                    CompatSeverity::Error,
                    "box_sidecar",
                    format!("failed to load {name}_boxes.json: {msg}"),
                    format!(
                        "repair or regenerate `{name}_boxes.json` with valid normalized boxes and class IDs"
                    ),
                );
            }
        }
    }

    if loaded.is_empty() {
        if ok {
            push_issue(
                issues,
                CompatSeverity::Warning,
                "class_names",
                "no <split>_boxes.json entity box sidecars found; only world self-supervised training/eval is possible",
                "generate `<split>_boxes.json` sidecars (e.g. `folo omni synth` or detector auto-labeling) for joint vision+world training",
            );
        }
        return Ok((presence, Vec::new(), ok));
    }

    if !ds.train.episodes.is_empty() && !presence.train {
        push_issue(
            issues,
            CompatSeverity::Warning,
            "box_sidecar",
            "train_boxes.json is missing while val/test box sidecars exist; joint vision+world training requires train boxes",
            "generate `train_boxes.json` (or train in WorldSelfSupervised mode)",
        );
    }

    let (first_split, first_classes) = &loaded[0];
    for (split_name, classes) in loaded.iter().skip(1) {
        if classes != first_classes {
            ok = false;
            push_issue(
                issues,
                CompatSeverity::Error,
                "class_names",
                format!(
                    "dataset box sidecars disagree across splits: {first_split}_boxes.json has {first_classes:?}, {split_name}_boxes.json has {classes:?}"
                ),
                "re-export all `<split>_boxes.json` sidecars with one consistent ordered class list",
            );
        }
    }

    if first_classes.len() != model.num_classes {
        ok = false;
        push_issue(
            issues,
            CompatSeverity::Error,
            "class_names",
            format!(
                "class count mismatch: model has num_classes={}, dataset box sidecar defines {} classes ({first_classes:?})",
                model.num_classes,
                first_classes.len()
            ),
            format!(
                "align dataset box classes to match the model or initialize a transfer run with num_classes={}",
                first_classes.len()
            ),
        );
    } else if !model.class_names.is_empty() && model.class_names != *first_classes {
        ok = false;
        let mut model_sorted = model.class_names.clone();
        let mut ds_sorted = first_classes.clone();
        model_sorted.sort();
        ds_sorted.sort();
        if model_sorted == ds_sorted {
            push_issue(
                issues,
                CompatSeverity::Error,
                "class_names",
                format!(
                    "class order mismatch (same classes in different order; class IDs would be scrambled): model={:?} vs dataset={first_classes:?}",
                    model.class_names
                ),
                "remap `class_id` indices in `<split>_boxes.json` to match the model's `class_names` order",
            );
        } else {
            push_issue(
                issues,
                CompatSeverity::Error,
                "class_names",
                format!("class names mismatch: model={:?} vs dataset={first_classes:?}", model.class_names),
                "align dataset class names with the checkpoint or start from a transfer checkpoint with updated class_names",
            );
        }
    } else if model.class_names.is_empty() {
        push_issue(
            issues,
            CompatSeverity::Warning,
            "class_names",
            format!(
                "class count matches ({}), but checkpoint omits `class_names` so semantic class order could not be verified against {first_classes:?}",
                model.num_classes
            ),
            "verify that checkpoint class IDs match the dataset sidecar ordering and save `class_names` in future checkpoints",
        );
    }

    Ok((presence, summary_classes(first_classes), ok))
}

fn check_rewards_and_dones(
    model: &OmniModelConfig,
    has_rewards: bool,
    has_dones: bool,
    issues: &mut Vec<OmniCompatIssue>,
) -> bool {
    if model.predict_reward_done {
        match (has_rewards, has_dones) {
            (true, true) => true,
            (false, false) => {
                push_issue(
                    issues,
                    CompatSeverity::Warning,
                    "rewards_dones",
                    "model has reward/done head enabled, but dataset provides neither rewards nor dones",
                    "record step rewards/dones in the dataset or disable reward/done supervision during fine-tuning",
                );
                false
            }
            (false, true) => {
                push_issue(
                    issues,
                    CompatSeverity::Warning,
                    "rewards_dones",
                    "model predicts rewards (predict_reward_done=true), but dataset has has_rewards=false",
                    "populate per-step rewards in the dataset or set reward loss weight to 0",
                );
                false
            }
            (true, false) => {
                push_issue(
                    issues,
                    CompatSeverity::Warning,
                    "rewards_dones",
                    "model predicts episode termination (predict_reward_done=true), but dataset has has_dones=false",
                    "populate per-step done flags in the dataset or set done loss weight to 0",
                );
                false
            }
        }
    } else {
        if has_rewards || has_dones {
            push_issue(
                issues,
                CompatSeverity::Info,
                "rewards_dones",
                format!(
                    "dataset provides rewards/dones (has_rewards={has_rewards}, has_dones={has_dones}), but checkpoint has predict_reward_done=false so they will be ignored"
                ),
                "train or export a checkpoint with predict_reward_done=true if reward/termination heads are needed",
            );
        }
        true
    }
}

fn check_episodes_and_context(
    model: &OmniModelConfig,
    ds: &InspectedWorld,
    issues: &mut Vec<OmniCompatIssue>,
) -> (OmniEpisodeCounts, bool) {
    let train = ds.train.episodes.len() as u64;
    let val = ds.val.episodes.len() as u64;
    let test = ds.test.episodes.len() as u64;
    let total = train.saturating_add(val).saturating_add(test);
    let counts = OmniEpisodeCounts { train, val, test, total };
    let mut ok = true;

    if total == 0 {
        ok = false;
        push_issue(
            issues,
            CompatSeverity::Error,
            "episodes",
            "world dataset has 0 episodes across train, val, and test splits",
            "populate at least one split with packed `.fep` shards or loose `frames/` episodes in `world.yaml`",
        );
        return (counts, ok);
    }

    if train == 0 && val == 0 {
        ok = false;
        push_issue(
            issues,
            CompatSeverity::Error,
            "episodes",
            format!("world dataset has 0 train and 0 val episodes (only {test} test episode(s))"),
            "add train and val splits in `world.yaml` before training or standard validation",
        );
    } else if train == 0 {
        push_issue(
            issues,
            CompatSeverity::Warning,
            "episodes",
            format!(
                "train split has 0 episodes ({val} val episode(s)): suitable for evaluation only, not training"
            ),
            "add training episodes to `splits.train` in `world.yaml` before launching training",
        );
    } else if val == 0 {
        push_issue(
            issues,
            CompatSeverity::Warning,
            "episodes",
            format!(
                "val split has 0 episodes ({train} train episode(s)): validation metrics and best-checkpoint selection will be unavailable"
            ),
            "split out a non-empty validation set in `splits.val` (e.g. 10-20% of episodes)",
        );
    }

    // Training uses `StartPadding::RepeatFirst`, so any episode with `>= 2` frames yields `len - 1`
    // 1-step training windows. Validation requires unpadded `context_len + horizon` (`>= context_len + 1`) frames.
    let min_val_frames = model.context_len.saturating_add(1);
    let train_windows: u64 =
        ds.train.episodes.iter().filter(|e| e.num_frames >= 2).map(|e| (e.num_frames - 1) as u64).sum();
    let train_unpadded = ds.train.episodes.iter().filter(|e| e.num_frames >= min_val_frames).count() as u64;
    if train > 0 && train_windows == 0 {
        ok = false;
        push_issue(
            issues,
            CompatSeverity::Error,
            "context",
            format!(
                "all {train} train episode(s) have fewer than 2 frames; 0 training windows can be formed"
            ),
            "record train episodes with at least 2 frames",
        );
    } else if train > 0 && train_unpadded == 0 {
        push_issue(
            issues,
            CompatSeverity::Warning,
            "context",
            format!(
                "all {train} train episode(s) have fewer than context_len + 1 ({min_val_frames}) frames; training remains usable ({train_windows} 1-step window(s)) via start-frame padding, but unpadded full-context windows are unavailable"
            ),
            format!(
                "record longer episodes (>= {min_val_frames} frames) to avoid relying solely on StartPadding::RepeatFirst"
            ),
        );
    } else if train > 0 && train_unpadded < train {
        let short = train - train_unpadded;
        push_issue(
            issues,
            CompatSeverity::Info,
            "context",
            format!(
                "{short} of {train} train episode(s) are shorter than context_len + 1 ({min_val_frames}) frames and will use start-frame padding ({train_windows} total 1-step train window(s))"
            ),
            "record episodes of at least context_len + 1 frames when full unpadded temporal context is desired",
        );
    }

    let val_usable = ds.val.episodes.iter().filter(|e| e.num_frames >= min_val_frames).count() as u64;
    let val_windows: u64 = ds
        .val
        .episodes
        .iter()
        .filter(|e| e.num_frames >= min_val_frames)
        .map(|e| (e.num_frames + 1 - min_val_frames) as u64)
        .sum();
    if val > 0 && val_usable == 0 {
        ok = false;
        push_issue(
            issues,
            CompatSeverity::Error,
            "context",
            format!(
                "all {val} val episode(s) have fewer than context_len + 1 ({min_val_frames}) frames (validation requires context_len + horizon frames; 0 usable val windows, {train_windows} padded 1-step train window(s))"
            ),
            format!(
                "record validation episodes with at least {min_val_frames} frames or use a model with smaller context_len"
            ),
        );
    } else if val > 0 && val_usable < val {
        let short = val - val_usable;
        push_issue(
            issues,
            CompatSeverity::Warning,
            "context",
            format!(
                "{short} of {val} val episode(s) have fewer than context_len + 1 ({min_val_frames}) frames and will be skipped during validation ({val_windows} usable 1-step val window(s))"
            ),
            format!("record or filter validation episodes to at least {min_val_frames} frames"),
        );
    }

    let test_usable = ds.test.episodes.iter().filter(|e| e.num_frames >= min_val_frames).count() as u64;
    if test > 0 && test_usable < test {
        let short = test - test_usable;
        push_issue(
            issues,
            CompatSeverity::Warning,
            "context",
            format!(
                "{short} of {test} test episode(s) have fewer than context_len + 1 ({min_val_frames}) frames (unpadded evaluation requires context_len + horizon frames)"
            ),
            format!("record or filter test episodes to at least {min_val_frames} frames"),
        );
    }

    (counts, ok)
}

pub(super) fn build_compat_result(
    policy: &PathPolicy,
    model_path: &Path,
    dataset_path: &Path,
) -> Result<CheckOmniDatasetCompatResult, Error> {
    let header = read_omni_header(policy, model_path)?;
    let ds = inspect_world_confined(policy, dataset_path)?;

    let m = &header.meta.model;
    let [op_w, op_h] = m.operating_size();
    let mut issues = Vec::new();

    let action_space_ok = check_action_compat(&header.meta, &ds, &mut issues);
    let (box_sidecars, box_classes, class_names_ok) = check_boxes_and_classes(m, &ds, &mut issues)?;
    let rewards_dones_ok =
        check_rewards_and_dones(m, ds.manifest.has_rewards, ds.manifest.has_dones, &mut issues);
    let (episodes, episodes_ok) = check_episodes_and_context(m, &ds, &mut issues);

    let model_res = [m.image_size[0] as u32, m.image_size[1] as u32];
    let ds_res = ds.manifest.resolution;
    let resolution_ok = model_res == ds_res;
    if !resolution_ok {
        push_issue(
            &mut issues,
            CompatSeverity::Warning,
            "resolution",
            format!(
                "dataset resolution {}x{} differs from model image_size {}x{}; frames will be resized at load time",
                ds_res[0], ds_res[1], model_res[0], model_res[1]
            ),
            format!(
                "pack or resize dataset frames to {}x{} for optimal throughput and pixel-aligned boxes",
                model_res[0], model_res[1]
            ),
        );
    }

    let error_count = issues.iter().filter(|i| i.severity == CompatSeverity::Error).count() as u32;
    let warning_count = issues.iter().filter(|i| i.severity == CompatSeverity::Warning).count() as u32;
    let storage = match ds.manifest.storage {
        WorldStorage::Packed => "packed",
        WorldStorage::Frames => "frames",
    };

    Ok(CheckOmniDatasetCompatResult {
        compatible: error_count == 0,
        model_path: folo_api::json::path(&header.resolved_path),
        dataset_path: folo_api::json::path(&ds.root),
        model: OmniCompatModelSummary {
            scale: m.scale.as_str().into(),
            image_size: model_res,
            operating_size: [op_w as u32, op_h as u32],
            latent_space: m.latent_space,
            context_len: m.context_len as u32,
            num_classes: m.num_classes as u32,
            class_names: summary_classes(&m.class_names),
            action_space: summarize_model_action(&m.action, header.meta.action_space.as_ref()),
            has_reward_done: m.predict_reward_done,
        },
        dataset: OmniCompatDatasetSummary {
            environment: ds.manifest.environment.clone(),
            storage: storage.into(),
            resolution: ds_res,
            fps: ds.manifest.fps,
            action_space: summarize_dataset_action(&ds.manifest.action_space),
            has_rewards: ds.manifest.has_rewards,
            has_dones: ds.manifest.has_dones,
            episodes,
            box_sidecars,
            box_classes,
        },
        checks: OmniCompatChecks {
            action_space_ok,
            class_names_ok,
            rewards_dones_ok,
            episodes_ok,
            resolution_ok,
        },
        error_count,
        warning_count,
        issues,
    })
}
