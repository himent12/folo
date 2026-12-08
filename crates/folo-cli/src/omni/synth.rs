//! `folo omni synth`: atomic box-annotated synthetic world dataset generation (`include_boxes: true`).

use std::collections::BTreeMap;
use std::time::Instant;

use folo_api::json;
use folo_data::world::{
    EnvConfig, FrameCodec, WorldSynthConfig, create_env, env_entity_classes, load_world_boxes,
    write_world_synth_claimed,
};
use serde_json::json;

use crate::bench::usage_err;
use crate::cli::{OmniSynthArgs, bounds};
use crate::output::{CliError, Out};
use crate::world::synth::{ensure_empty_output, run_staged};
use crate::world::{invalid_config, parse_size, validate_env_name, world_data_error};

pub(super) fn synth(args: OmniSynthArgs, out: Out) -> Result<(), CliError> {
    let env_name = validate_env_name(&args.env)?;
    if args.out.as_os_str().is_empty() {
        return Err(usage_err("--out directory path must not be empty")
            .hint("pass a target folder path, e.g. `folo omni synth --env arena --out ./arena_omni`"));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.episodes as u64) {
        return Err(invalid_config("--episodes must be at least 1"));
    }
    if !bounds::POSITIVE_INT.contains_u64(u64::from(args.steps)) {
        return Err(invalid_config("--steps must be at least 1"));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.val_fraction)) {
        return Err(invalid_config(format!(
            "--val-fraction must be finite in 0..=1, got {}",
            args.val_fraction
        )));
    }
    let resolution = parse_size(&args.size, 32, 1024, 1)?;
    let classes: Vec<String> = env_entity_classes(&env_name)
        .ok_or_else(|| invalid_config(format!("environment `{env_name}` has no registered entity classes")))?
        .iter()
        .map(|s| (*s).to_string())
        .collect();

    if args.continuous {
        let probe = create_env(
            &env_name,
            EnvConfig { resolution: [32, 32], max_steps: 1, continuous: Some(true), ..EnvConfig::default() },
        )
        .map_err(|e| invalid_config(e.to_string()))?;
        if !probe.action_space().is_continuous() {
            return Err(invalid_config(format!(
                "environment `{env_name}` only supports discrete actions and does not support `--continuous`"
            ))
            .hint(
                "omit `--continuous`, or use a continuous-capable environment (`arena`, `breakout`, `drive`, `pong`, `fps3d`, `flight3d`, `racer3d`)",
            ));
        }
    }
    ensure_empty_output(&args.out)?;

    let cfg = WorldSynthConfig {
        environment: env_name.clone(),
        episodes: args.episodes,
        val_fraction: args.val_fraction,
        resolution,
        fps: 15.0,
        max_steps: args.steps,
        continuous: args.continuous.then_some(true),
        policy: args.policy.to_policy_kind(),
        codec: FrameCodec::RawRgb24,
        seed: args.seed,
        include_boxes: true,
        ..WorldSynthConfig::default()
    };
    cfg.validate().map_err(|e| world_data_error(e, &args.out))?;

    let t0 = Instant::now();
    let written = run_staged(&args.out, |claim| write_world_synth_claimed(&cfg, claim))?;
    let secs = t0.elapsed().as_secs_f64();

    // Tally exact box counts from the written `<split>_boxes.json` sidecars.
    let mut train_boxes = 0u64;
    let mut val_boxes = 0u64;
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
