//! `folo omni synth`: atomic box-annotated synthetic world dataset generation (`include_boxes: true`).

use std::collections::BTreeMap;
use std::time::Instant;

use folo_api::json;
use folo_data::world::{FrameCodec, env_entity_classes, load_world_boxes, write_world_synth_claimed};
use serde_json::json;

use crate::cli::OmniSynthArgs;
use crate::output::{CliError, Out};
use crate::world::synth::{prepare_world_synth_config, run_staged};
use crate::world::{invalid_config, world_data_error};

pub(super) fn synth(args: OmniSynthArgs, out: Out) -> Result<(), CliError> {
    let (env_name, cfg) = prepare_world_synth_config(
        &args.env,
        &args.out,
        args.episodes,
        args.steps,
        args.val_fraction,
        &args.size,
        args.continuous,
        args.policy,
        FrameCodec::RawRgb24,
        args.seed,
        true,
        "pass a target folder path, e.g. `folo omni synth --env arena --out ./arena_omni`",
    )?;
    let classes: Vec<String> = env_entity_classes(&env_name)
        .ok_or_else(|| invalid_config(format!("environment `{env_name}` has no registered entity classes")))?
        .iter()
        .map(|s| (*s).to_string())
        .collect();

    let t0 = Instant::now();
    let written = run_staged(&args.out, |claim| write_world_synth_claimed(&cfg, claim))?;
    let secs = t0.elapsed().as_secs_f64();

    let (mut train_boxes, mut val_boxes) = (0u64, 0u64);
    let mut per_class: BTreeMap<String, u64> = classes.iter().map(|c| (c.clone(), 0u64)).collect();
    for (split_name, split_total) in [("train", &mut train_boxes), ("val", &mut val_boxes)] {
        if let Some(sidecar) =
            load_world_boxes(&written.root, split_name).map_err(|e| world_data_error(e, &written.root))?
        {
            for frames in sidecar.episodes.values() {
                for boxes in frames {
                    *split_total += boxes.len() as u64;
                    for b in boxes {
                        if let Some(cname) = sidecar.classes.get(b.class_id as usize) {
                            *per_class.entry(cname.clone()).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
    }
    let total_boxes = train_boxes + val_boxes;
    let [ep_train, ep_val] = written.episodes;
    let [fr_train, fr_val] = written.frames;

    out.record(&json!({
        "event": "done",
        "path": json::path(&written.root),
        "manifest_path": json::path(&written.manifest_path),
        "environment": env_name,
        "format": "packed",
        "codec": written.manifest.codec,
        "include_boxes": true,
        "resolution": written.manifest.resolution,
        "fps": written.manifest.fps,
        "seed": cfg.seed,
        "action_space": written.manifest.action_space,
        "classes": classes,
        "episodes": { "train": ep_train, "val": ep_val, "total": ep_train + ep_val },
        "frames": { "train": fr_train, "val": fr_val, "total": fr_train + fr_val },
        "boxes": {
            "train": train_boxes,
            "val": val_boxes,
            "total": total_boxes,
            "per_class": per_class,
        },
        "shards": { "train": written.shards[0], "val": written.shards[1] },
        "seconds": secs,
    }));
    out.human(format!(
        "wrote {} box-annotated {env_name} episodes ({ep_train} train / {ep_val} val, {} frames, {total_boxes} boxes across {} classes) to {} in {secs:.2}s",
        ep_train + ep_val,
        fr_train + fr_val,
        classes.len(),
        json::path(&written.root),
    ));
    out.human(format!("  classes  {}", classes.join(", ")));
    out.human(json::cli_command(
        "  next: folo omni train --dataset {dataset} --output ./runs/omni",
        &[("dataset", &args.out)],
    ));
    Ok(())
}
