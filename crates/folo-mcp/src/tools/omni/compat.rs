//! Pre-flight compatibility checks between a FOLO-Omni `.folo` checkpoint and a local world dataset.

use std::collections::HashSet;
use std::path::Path;

use folo_data::world::{ActionSpace, WorldStorage};
use folo_omni::{OmniModelConfig, OmniWeightsMeta};
use folo_world::WorldActionConfig;

use super::world_inspect::{InspectedSplit, InspectedWorld, inspect_world_confined};
use super::{read_omni_header, summarize_action_space, summarize_model_action};
use crate::errors::Error;
use crate::paths::PathPolicy;
use crate::tools::results::{short, summary_classes};
use crate::types::*;

#[derive(Default)]
struct Issues(Vec<OmniCompatIssue>);

impl Issues {
    fn push(
        &mut self,
        severity: CompatSeverity,
        category: &str,
        msg: impl Into<String>,
        hint: impl Into<String>,
    ) {
        self.0.push(OmniCompatIssue {
            severity,
            category: category.into(),
            message: short(&msg.into(), 400),
            fix_hint: short(&hint.into(), 300),
        });
    }
    fn err(&mut self, cat: &str, msg: impl Into<String>, hint: impl Into<String>) {
        self.push(CompatSeverity::Error, cat, msg, hint);
    }
    fn warn(&mut self, cat: &str, msg: impl Into<String>, hint: impl Into<String>) {
        self.push(CompatSeverity::Warning, cat, msg, hint);
    }
    fn info(&mut self, cat: &str, msg: impl Into<String>, hint: impl Into<String>) {
        self.push(CompatSeverity::Info, cat, msg, hint);
    }
    fn count(&self, sev: CompatSeverity) -> u32 {
        self.0.iter().filter(|i| i.severity == sev).count() as u32
    }
}

fn more_suffix(total: usize) -> String {
    if total > 1 { format!(" (+{} more)", total - 1) } else { String::new() }
}

fn check_action_compat(meta: &OmniWeightsMeta, ds: &InspectedWorld, issues: &mut Issues) -> bool {
    let (ds_space, model_cfg) = (&ds.manifest.action_space, &meta.model.action);
    let Ok(ds_cfg) = WorldActionConfig::from_action_space(ds_space) else {
        issues.err(
            "action_space",
            "dataset action_space failed validation",
            "fix the `action_space` section of `world.yaml`",
        );
        return false;
    };
    if *model_cfg != ds_cfg {
        use WorldActionConfig::{Continuous as C, Discrete as D};
        let msg = match (model_cfg, &ds_cfg) {
            (D { num_actions: m }, D { num_actions: d }) => {
                format!("discrete action count mismatch: model expects {m} actions, dataset defines {d}")
            }
            (C { dim: m }, C { dim: d }) => format!(
                "continuous action dimension mismatch: model expects dim={m}, dataset defines dim={d}"
            ),
            (D { num_actions: m }, C { dim: d }) => {
                format!("action kind mismatch: model expects discrete[{m}], dataset defines continuous[{d}]")
            }
            (C { dim: m }, D { num_actions: d }) => {
                format!("action kind mismatch: model expects continuous[{m}], dataset defines discrete[{d}]")
            }
        };
        issues.err("action_space", msg, "use a world dataset with a matching action_space or initialize a new Omni checkpoint for this action space");
        return false;
    }

    let mut ok = true;
    for (split_name, split) in [("train", &ds.train), ("val", &ds.val), ("test", &ds.test)] {
        if let Some(sample) = split.action_errors.first() {
            ok = false;
            issues.err(
                "action_space",
                format!("{split_name} split contains invalid recorded action(s): {sample}{}", more_suffix(split.action_errors.len())),
                "repair or clamp out-of-range/non-finite recorded actions to match `world.yaml` action_space bounds",
            );
        }
    }

    if let Some(model_space) = meta.action_space.as_ref() {
        match (model_space, ds_space) {
            (ActionSpace::Discrete { names: mn }, ActionSpace::Discrete { names: dn }) if mn != dn => {
                issues.warn(
                    "action_space",
                    format!("architectural discrete action count matches ({}), but action names/order differ: model={mn:?} vs dataset={dn:?}", mn.len()),
                    "verify discrete action index mapping so model commands correspond to the same dataset actions",
                );
            }
            (
                ActionSpace::Continuous { names: mn, low: ml, high: mh, .. },
                ActionSpace::Continuous { names: dn, low: dl, high: dh, .. },
            ) if mn != dn || ml != dl || mh != dh => {
                issues.warn(
                    "action_space",
                    format!("architectural continuous action dimension matches ({}), but names or bounds differ (model names={mn:?} [{ml:?}..{mh:?}], dataset names={dn:?} [{dl:?}..{dh:?}])", mn.len()),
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
    issues: &mut Issues,
) -> bool {
    let mut ok = true;
    let mut seen_ids = HashSet::with_capacity(split.episodes.len());
    let (mut missing_eps, mut first_missing) = (0usize, None);
    let (mut mismatched_eps, mut first_mismatch) = (0usize, None);

    for ep in &split.episodes {
        if !seen_ids.insert(ep.id.as_str()) {
            ok = false;
            issues.err(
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
                first_mismatch.get_or_insert_with(|| {
                    format!(
                        "episode {:?} has {} box frame(s), expected {}",
                        ep.id,
                        frames.len(),
                        ep.num_frames
                    )
                });
            }
            Some(_) => {}
            None => {
                missing_eps += 1;
                first_missing.get_or_insert(ep.id.as_str());
            }
        }
    }

    if let Some(detail) = first_mismatch {
        issues.err(
            "box_sidecar",
            format!("{split_name}_boxes.json frame count mismatch: {detail}{}", more_suffix(mismatched_eps)),
            format!(
                "regenerate `{split_name}_boxes.json` so every episode has exactly one box list per frame"
            ),
        );
    }
    if let Some(ep_id) = first_missing {
        let extra = more_suffix(missing_eps);
        let (sev, msg, hint) = if require_all_episodes {
            ok = false;
            (
                CompatSeverity::Error,
                format!(
                    "{split_name}_boxes.json is missing episode {ep_id:?}{extra} (joint training requires boxes for every train episode)"
                ),
                format!("regenerate `{split_name}_boxes.json` covering all {split_name} episodes"),
            )
        } else {
            (
                CompatSeverity::Warning,
                format!("{split_name}_boxes.json is missing episode {ep_id:?}{extra}"),
                format!(
                    "regenerate `{split_name}_boxes.json` so all {split_name} episodes have detection labels"
                ),
            )
        };
        issues.push(sev, "box_sidecar", msg, hint);
    }
    ok
}

fn check_boxes_and_classes(
    model: &OmniModelConfig,
    ds: &InspectedWorld,
    issues: &mut Issues,
) -> Result<(OmniBoxSidecarPresence, Vec<String>, bool), Error> {
    let mut presence = OmniBoxSidecarPresence { train: false, val: false, test: false };
    let (mut loaded, mut ok) = (Vec::new(), true);

    for (name, split) in [("train", &ds.train), ("val", &ds.val), ("test", &ds.test)] {
        match &split.sidecar {
            Ok(Some(sidecar)) => {
                match name {
                    "train" => presence.train = true,
                    "val" => presence.val = true,
                    _ => presence.test = true,
                }
                ok &= validate_sidecar_alignment(name, split, sidecar, name == "train", issues);
                loaded.push((name, sidecar.classes.clone()));
            }
            Ok(None) => {}
            Err(msg) => {
                ok = false;
                issues.err(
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
            issues.warn(
                "class_names",
                "no <split>_boxes.json entity box sidecars found; only world self-supervised training/eval is possible",
                "generate `<split>_boxes.json` sidecars (e.g. `folo omni synth` or detector auto-labeling) for joint vision+world training",
            );
        }
        return Ok((presence, Vec::new(), ok));
    }

    if !ds.train.episodes.is_empty() && !presence.train {
        issues.warn(
            "box_sidecar",
            "train_boxes.json is missing while val/test box sidecars exist; joint vision+world training requires train boxes",
            "generate `train_boxes.json` (or train in WorldSelfSupervised mode)",
        );
    }

    let (first_split, first_classes) = &loaded[0];
    for (split_name, classes) in loaded.iter().skip(1) {
        if classes != first_classes {
            ok = false;
            issues.err(
                "class_names",
                format!("dataset box sidecars disagree across splits: {first_split}_boxes.json has {first_classes:?}, {split_name}_boxes.json has {classes:?}"),
                "re-export all `<split>_boxes.json` sidecars with one consistent ordered class list",
            );
        }
    }

    if first_classes.len() != model.num_classes {
        ok = false;
        issues.err(
            "class_names",
            format!("class count mismatch: model has num_classes={}, dataset box sidecar defines {} classes ({first_classes:?})", model.num_classes, first_classes.len()),
            format!("align dataset box classes to match the model or initialize a transfer run with num_classes={}", first_classes.len()),
        );
    } else if !model.class_names.is_empty() && model.class_names != *first_classes {
        ok = false;
        let (mut model_sorted, mut ds_sorted) = (model.class_names.clone(), first_classes.clone());
        model_sorted.sort();
        ds_sorted.sort();
        let (msg, hint) = if model_sorted == ds_sorted {
            (
                format!(
                    "class order mismatch (same classes in different order; class IDs would be scrambled): model={:?} vs dataset={first_classes:?}",
                    model.class_names
                ),
                "remap `class_id` indices in `<split>_boxes.json` to match the model's `class_names` order",
            )
        } else {
            (
                format!("class names mismatch: model={:?} vs dataset={first_classes:?}", model.class_names),
                "align dataset class names with the checkpoint or start from a transfer checkpoint with updated class_names",
            )
        };
        issues.err("class_names", msg, hint);
    } else if model.class_names.is_empty() {
        issues.warn(
            "class_names",
            format!("class count matches ({}), but checkpoint omits `class_names` so semantic class order could not be verified against {first_classes:?}", model.num_classes),
            "verify that checkpoint class IDs match the dataset sidecar ordering and save `class_names` in future checkpoints",
        );
    }

    Ok((presence, summary_classes(first_classes), ok))
}

fn check_rewards_and_dones(
    model: &OmniModelConfig,
    has_rewards: bool,
    has_dones: bool,
    issues: &mut Issues,
) -> bool {
    if model.predict_reward_done {
        let Some((msg, hint)) = (match (has_rewards, has_dones) {
            (true, true) => None,
            (false, false) => Some((
                "model has reward/done head enabled, but dataset provides neither rewards nor dones",
                "record step rewards/dones in the dataset or disable reward/done supervision during fine-tuning",
            )),
            (false, true) => Some((
                "model predicts rewards (predict_reward_done=true), but dataset has has_rewards=false",
                "populate per-step rewards in the dataset or set reward loss weight to 0",
            )),
            (true, false) => Some((
                "model predicts episode termination (predict_reward_done=true), but dataset has has_dones=false",
                "populate per-step done flags in the dataset or set done loss weight to 0",
            )),
        }) else {
            return true;
        };
        issues.warn("rewards_dones", msg, hint);
        return false;
    }
    if has_rewards || has_dones {
        issues.info(
            "rewards_dones",
            format!("dataset provides rewards/dones (has_rewards={has_rewards}, has_dones={has_dones}), but checkpoint has predict_reward_done=false so they will be ignored"),
            "train or export a checkpoint with predict_reward_done=true if reward/termination heads are needed",
        );
    }
    true
}

fn check_episodes_and_context(
    model: &OmniModelConfig,
    ds: &InspectedWorld,
    issues: &mut Issues,
) -> (OmniEpisodeCounts, bool) {
    let (train, val, test) =
        (ds.train.episodes.len() as u64, ds.val.episodes.len() as u64, ds.test.episodes.len() as u64);
    let total = train.saturating_add(val).saturating_add(test);
    let counts = OmniEpisodeCounts { train, val, test, total };
    let mut ok = true;

    if total == 0 {
        issues.err(
            "episodes",
            "world dataset has 0 episodes across train, val, and test splits",
            "populate at least one split with packed `.fep` shards or loose `frames/` episodes in `world.yaml`",
        );
        return (counts, false);
    }

    if train == 0 && val == 0 {
        ok = false;
        issues.err(
            "episodes",
            format!("world dataset has 0 train and 0 val episodes (only {test} test episode(s))"),
            "add train and val splits in `world.yaml` before training or standard validation",
        );
    } else if train == 0 {
        issues.warn(
            "episodes",
            format!("train split has 0 episodes ({val} val episode(s)): suitable for evaluation only, not training"),
            "add training episodes to `splits.train` in `world.yaml` before launching training",
        );
    } else if val == 0 {
        issues.warn(
            "episodes",
            format!("val split has 0 episodes ({train} train episode(s)): validation metrics and best-checkpoint selection will be unavailable"),
            "split out a non-empty validation set in `splits.val` (e.g. 10-20% of episodes)",
        );
    }

    // Training uses `StartPadding::RepeatFirst`, so any episode with `>= 2` frames yields `len - 1`
    // 1-step training windows. Validation requires unpadded `context_len + horizon` (`>= context_len + 1`) frames.
    let min_val_frames = model.context_len.saturating_add(1);
    let usable_in =
        |s: &InspectedSplit| s.episodes.iter().filter(|e| e.num_frames >= min_val_frames).count() as u64;
    let train_windows: u64 =
        ds.train.episodes.iter().filter(|e| e.num_frames >= 2).map(|e| (e.num_frames - 1) as u64).sum();
    let train_unpadded = usable_in(&ds.train);
    if train > 0 && train_windows == 0 {
        ok = false;
        issues.err(
            "context",
            format!(
                "all {train} train episode(s) have fewer than 2 frames; 0 training windows can be formed"
            ),
            "record train episodes with at least 2 frames",
        );
    } else if train > 0 && train_unpadded == 0 {
        issues.warn(
            "context",
            format!("all {train} train episode(s) have fewer than context_len + 1 ({min_val_frames}) frames; training remains usable ({train_windows} 1-step window(s)) via start-frame padding, but unpadded full-context windows are unavailable"),
            format!("record longer episodes (>= {min_val_frames} frames) to avoid relying solely on StartPadding::RepeatFirst"),
        );
    } else if train > 0 && train_unpadded < train {
        issues.info(
            "context",
            format!("{} of {train} train episode(s) are shorter than context_len + 1 ({min_val_frames}) frames and will use start-frame padding ({train_windows} total 1-step train window(s))", train - train_unpadded),
            "record episodes of at least context_len + 1 frames when full unpadded temporal context is desired",
        );
    }

    let val_usable = usable_in(&ds.val);
    let val_windows: u64 = ds
        .val
        .episodes
        .iter()
        .filter(|e| e.num_frames >= min_val_frames)
        .map(|e| (e.num_frames + 1 - min_val_frames) as u64)
        .sum();
    if val > 0 && val_usable == 0 {
        ok = false;
        issues.err(
            "context",
            format!("all {val} val episode(s) have fewer than context_len + 1 ({min_val_frames}) frames (validation requires context_len + horizon frames; 0 usable val windows, {train_windows} padded 1-step train window(s))"),
            format!("record validation episodes with at least {min_val_frames} frames or use a model with smaller context_len"),
        );
    } else if val > 0 && val_usable < val {
        issues.warn(
            "context",
            format!("{} of {val} val episode(s) have fewer than context_len + 1 ({min_val_frames}) frames and will be skipped during validation ({val_windows} usable 1-step val window(s))", val - val_usable),
            format!("record or filter validation episodes to at least {min_val_frames} frames"),
        );
    }

    let test_usable = usable_in(&ds.test);
    if test > 0 && test_usable < test {
        issues.warn(
            "context",
            format!("{} of {test} test episode(s) have fewer than context_len + 1 ({min_val_frames}) frames (unpadded evaluation requires context_len + horizon frames)", test - test_usable),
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
    let mut issues = Issues::default();

    let action_space_ok = check_action_compat(&header.meta, &ds, &mut issues);
    let (box_sidecars, box_classes, class_names_ok) = check_boxes_and_classes(m, &ds, &mut issues)?;
    let rewards_dones_ok =
        check_rewards_and_dones(m, ds.manifest.has_rewards, ds.manifest.has_dones, &mut issues);
    let (episodes, episodes_ok) = check_episodes_and_context(m, &ds, &mut issues);

    let (model_res, ds_res) = ([m.image_size[0] as u32, m.image_size[1] as u32], ds.manifest.resolution);
    let resolution_ok = model_res == ds_res;
    if !resolution_ok {
        issues.warn(
            "resolution",
            format!("dataset resolution {}x{} differs from model image_size {}x{}; frames will be resized at load time", ds_res[0], ds_res[1], model_res[0], model_res[1]),
            format!("pack or resize dataset frames to {}x{} for optimal throughput and pixel-aligned boxes", model_res[0], model_res[1]),
        );
    }

    let (error_count, warning_count) =
        (issues.count(CompatSeverity::Error), issues.count(CompatSeverity::Warning));
    let storage = match ds.manifest.storage {
        WorldStorage::Packed => "packed",
        WorldStorage::Frames => "frames",
    };
    let (model_path, dataset_path) =
        (folo_api::json::path(&header.resolved_path), folo_api::json::path(&ds.root));
    Ok(CheckOmniDatasetCompatResult {
        compatible: error_count == 0,
        model_path,
        dataset_path,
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
        dataset: crate::map_fields!(ds.manifest => OmniCompatDatasetSummary {
            has_rewards, has_dones, fps;
            environment: ds.manifest.environment.clone(),
            storage: storage.into(),
            resolution: ds_res,
            action_space: summarize_action_space(&ds.manifest.action_space),
            episodes, box_sidecars, box_classes,
        }),
        checks: OmniCompatChecks {
            action_space_ok,
            class_names_ok,
            rewards_dones_ok,
            episodes_ok,
            resolution_ok,
        },
        error_count,
        warning_count,
        issues: issues.0,
    })
}
