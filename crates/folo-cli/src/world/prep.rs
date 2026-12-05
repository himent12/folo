//! `folo world pack`, `folo world split`, and `folo world import`: dataset preparation subcommands.

use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_api::json;
use folo_data::world::{
    VideoImportConfig, WORLD_MANIFEST_FILE, WorldDataset, WorldImportConfig, WorldSplitConfig, WorldStorage,
    import_episodes_jsonl, import_frames_with_log, import_video_with_log, pack_frames_to_fep,
    split_episode_indices, split_world_dataset,
};
use serde_json::json;

use crate::bench::{not_found_err, usage_err};
use crate::cli::{
    WorldFormatArg, WorldImportArgs, WorldImportModeArg, WorldPackArgs, WorldSplitArgs, bounds,
};
use crate::output::{CliError, Out};

use super::synth::ensure_empty_output;
use super::{invalid_config, open_world_dataset, parse_size, world_data_error};

const VIDEO_EXTENSIONS: &[&str] =
    &["mp4", "mkv", "webm", "avi", "mov", "m4v", "flv", "ts", "mpg", "mpeg", "ogv"];

// ---- pack --------------------------------------------------------------------------------------------------------

pub(super) fn pack(args: WorldPackArgs, out: Out) -> Result<(), CliError> {
    if args.out.as_os_str().is_empty() {
        return Err(usage_err("--out directory path must not be empty")
            .hint("pass a target folder path, e.g. `folo world pack --data ./frames_ds --out ./packed_ds`"));
    }
    if !bounds::JPEG_QUALITY.contains_u64(u64::from(args.jpeg_quality)) {
        return Err(invalid_config(format!("--jpeg-quality must be in 1..=100, got {}", args.jpeg_quality)));
    }
    if !args.data.exists() {
        return Err(not_found_err(
            "world_dataset_not_found",
            format!("{} does not exist", json::path(&args.data)),
        )
        .hint("pass a world dataset directory or `world.yaml` path"));
    }
    ensure_empty_output(&args.out)?;

    let codec = args.codec.to_frame_codec();
    let t0 = Instant::now();
    let manifest = pack_frames_to_fep(&args.data, &args.out, codec, args.jpeg_quality, None)
        .map_err(|e| world_data_error(e, &args.out))?;
    let secs = t0.elapsed().as_secs_f64();

    let manifest_path = args.out.join(WORLD_MANIFEST_FILE);
    let shards_train = manifest.splits.train.len();
    let shards_val = manifest.splits.val.len();
    let shards_test = manifest.splits.test.len();
    out.record(&json!({
        "event": "done",
        "src": json::path(&args.data),
        "path": json::path(&args.out),
        "manifest_path": json::path(&manifest_path),
        "storage": "packed",
        "codec": manifest.codec,
        "resolution": manifest.resolution,
        "fps": manifest.fps,
        "action_space": manifest.action_space,
        "shards": {
            "train": shards_train,
            "val": shards_val,
            "test": shards_test,
            "total": shards_train + shards_val + shards_test,
        },
        "seconds": secs,
    }));
    out.human(format!(
        "packed {} -> {} ({:?}, {} train / {} val / {} test shards) in {secs:.2}s",
        json::path(&args.data),
        json::path(&args.out),
        manifest.codec,
        shards_train,
        shards_val,
        shards_test,
    ));
    Ok(())
}

// ---- split -------------------------------------------------------------------------------------------------------

pub(super) fn split(args: WorldSplitArgs, out: Out) -> Result<(), CliError> {
    if args.out.as_os_str().is_empty() {
        return Err(usage_err("--out directory path must not be empty")
            .hint("pass a target folder path, e.g. `folo world split --data ./ds --out ./ds_split`"));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.val_fraction)) {
        return Err(invalid_config(format!(
            "--val-fraction must be finite in 0..=1, got {}",
            args.val_fraction
        )));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.test_fraction)) {
        return Err(invalid_config(format!(
            "--test-fraction must be finite in 0..=1, got {}",
            args.test_fraction
        )));
    }
    if args.val_fraction + args.test_fraction > 1.0 + 1e-5 {
        return Err(invalid_config(format!(
            "--val-fraction ({}) + --test-fraction ({}) must be <= 1.0",
            args.val_fraction, args.test_fraction
        )));
    }
    let train_ratio = (1.0 - args.val_fraction - args.test_fraction).max(0.0);
    let cfg = WorldSplitConfig {
        train_ratio,
        val_ratio: args.val_fraction,
        test_ratio: args.test_fraction,
        seed: args.seed,
    };
    cfg.validate().map_err(|e| world_data_error(e, &args.out))?;

    let ds = open_world_dataset(&args.data)?;
    let total_episodes = ds.train.len() + ds.val.len() + ds.test.len();
    if total_episodes == 0 {
        return Err(invalid_config(format!("cannot split empty world dataset {}", json::path(&args.data))));
    }
    ensure_empty_output(&args.out)?;

    let indices = split_episode_indices(total_episodes, &cfg).map_err(|e| world_data_error(e, &args.out))?;
    let t0 = Instant::now();
    let manifest = split_world_dataset(&ds, &args.out, &cfg, ds.manifest.codec, 90, None)
        .map_err(|e| world_data_error(e, &args.out))?;
    let secs = t0.elapsed().as_secs_f64();

    let manifest_path = args.out.join(WORLD_MANIFEST_FILE);
    let ep_train = indices.train.len();
    let ep_val = indices.val.len();
    let ep_test = indices.test.len();
    out.record(&json!({
        "event": "done",
        "src": json::path(&args.data),
        "path": json::path(&args.out),
        "manifest_path": json::path(&manifest_path),
        "storage": "packed",
        "codec": manifest.codec,
        "resolution": manifest.resolution,
        "fps": manifest.fps,
        "seed": args.seed,
        "episodes": {
            "train": ep_train,
            "val": ep_val,
            "test": ep_test,
            "total": total_episodes,
        },
        "shards": {
            "train": manifest.splits.train.len(),
            "val": manifest.splits.val.len(),
            "test": manifest.splits.test.len(),
        },
        "seconds": secs,
    }));
    out.human(format!(
        "split {} ({total_episodes} episodes -> {ep_train} train / {ep_val} val / {ep_test} test) into {} in {secs:.2}s",
        json::path(&args.data),
        json::path(&args.out),
    ));
    Ok(())
}

// ---- import ------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedImportMode {
    Frames,
    Video,
    Episodes,
}

impl ResolvedImportMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Frames => "frames",
            Self::Video => "video",
            Self::Episodes => "episodes",
        }
    }
}

pub(super) fn import(args: WorldImportArgs, out: Out) -> Result<(), CliError> {
    if args.out.as_os_str().is_empty() {
        return Err(usage_err("--out directory path must not be empty")
            .hint("pass a target folder path, e.g. `folo world import --src ./rec --out ./ds`"));
    }
    if !bounds::POSITIVE_FLOAT.contains_f64(f64::from(args.fps)) {
        return Err(invalid_config(format!("--fps must be finite and > 0, got {}", args.fps)));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.val_fraction)) {
        return Err(invalid_config(format!(
            "--val-fraction must be finite in 0..=1, got {}",
            args.val_fraction
        )));
    }
    if let Some(len) = args.episode_len
        && !bounds::WORLD_EPISODE_LEN.contains_u64(len as u64)
    {
        return Err(invalid_config(format!("--episode-len must be >= 2, got {len}")));
    }
    let target_size = args.size.as_deref().map(|s| parse_size(s, 8, 4096, 1)).transpose()?;
    if !args.src.exists() {
        return Err(not_found_err("path_not_found", format!("{} does not exist", json::path(&args.src)))
            .hint("pass a frames/episodes directory, an `episodes.jsonl` file, or a video file"));
    }

    let (mode, auto_dir_episodes_fallback) = resolve_import_mode(&args)?;
    if mode != ResolvedImportMode::Video
        && (args.episode_len.is_some() || args.chunk_overlap.is_some_and(|v| v > 0))
    {
        return Err(invalid_config(
            "--episode-len and --chunk-overlap are only supported with `--mode video`",
        ));
    }

    let storage = match args.format {
        WorldFormatArg::Packed => WorldStorage::Packed,
        WorldFormatArg::Frames => WorldStorage::Frames,
    };
    let codec = args.codec.to_frame_codec();
    let resolved_log = args.log.as_deref().map(resolve_log_path);

    let cfg = WorldImportConfig {
        storage,
        codec,
        fps: args.fps,
        target_size,
        val_fraction: args.val_fraction,
        seed: args.seed,
        log_file: if mode == ResolvedImportMode::Video { None } else { resolved_log.clone() },
        ..WorldImportConfig::default()
    };
    cfg.validate().map_err(|e| world_data_error(e, &args.out))?;

    let video_cfg = if mode == ResolvedImportMode::Video {
        let Some(ref log_path) = resolved_log else {
            return Err(usage_err("--mode video requires `--log <FILE>`")
                .hint("pass `--log <FILE>` pointing to a CSV or JSONL action log"));
        };
        if !log_path.is_file() {
            return Err(not_found_err(
                "path_not_found",
                format!("action log {} does not exist", json::path(log_path)),
            ));
        }
        let vcfg = VideoImportConfig {
            import: cfg.clone(),
            episode_len: args.episode_len,
            chunk_overlap: args.chunk_overlap.unwrap_or(0),
            ..VideoImportConfig::default()
        };
        vcfg.validate().map_err(|e| world_data_error(e, &args.out))?;
        Some((log_path.clone(), vcfg))
    } else {
        None
    };

    ensure_empty_output(&args.out)?;

    let t0 = Instant::now();
    let report = match mode {
        ResolvedImportMode::Video => {
            let (log_path, vcfg) = video_cfg.expect("validated");
            import_video_with_log(&args.src, &log_path, &args.out, &vcfg)
                .map_err(|e| world_data_error(e, &args.out))?
        }
        ResolvedImportMode::Frames if auto_dir_episodes_fallback => {
            import_episodes_jsonl(&args.src, &args.out, &cfg).map_err(|e| world_data_error(e, &args.out))?
        }
        ResolvedImportMode::Frames => {
            import_frames_with_log(&args.src, &args.out, &cfg).map_err(|e| world_data_error(e, &args.out))?
        }
        ResolvedImportMode::Episodes => {
            import_episodes_jsonl(&args.src, &args.out, &cfg).map_err(|e| world_data_error(e, &args.out))?
        }
    };
    let secs = t0.elapsed().as_secs_f64();

    let storage_str = match report.manifest.storage {
        WorldStorage::Packed => "packed",
        WorldStorage::Frames => "frames",
    };
    let ep_total: usize = report.episodes.iter().sum();
    let fr_total: usize = report.frames.iter().sum();
    let tr_total: usize = report.transitions.iter().sum();

    out.record(&json!({
        "event": "done",
        "mode": mode.as_str(),
        "src": json::path(&args.src),
        "path": json::path(&report.root),
        "manifest_path": json::path(&report.manifest_path),
        "storage": storage_str,
        "codec": report.manifest.codec,
        "resolution": report.manifest.resolution,
        "fps": report.manifest.fps,
        "action_space": report.manifest.action_space,
        "episodes": {
            "train": report.episodes[0],
            "val": report.episodes[1],
            "test": report.episodes[2],
            "total": ep_total,
        },
        "frames": {
            "train": report.frames[0],
            "val": report.frames[1],
            "test": report.frames[2],
            "total": fr_total,
        },
        "transitions": {
            "train": report.transitions[0],
            "val": report.transitions[1],
            "test": report.transitions[2],
            "total": tr_total,
        },
        "inferred_flip_action_map": report.inferred_flip_action_map,
        "seconds": secs,
    }));
    out.human(format!(
        "imported {ep_total} episode(s) ({} train / {} val / {} test, {fr_total} frames, {storage_str}, {:?}) from {} into {} in {secs:.2}s",
        report.episodes[0],
        report.episodes[1],
        report.episodes[2],
        report.manifest.codec,
        json::path(&args.src),
        json::path(&report.root),
    ));
    if report.inferred_flip_action_map.is_some() {
        out.human("  horizontal-flip action symmetry detected (`folo world train --flip-augment` ready)");
    }
    Ok(())
}

fn resolve_import_mode(args: &WorldImportArgs) -> Result<(ResolvedImportMode, bool), CliError> {
    match args.mode {
        WorldImportModeArg::Frames => Ok((ResolvedImportMode::Frames, false)),
        WorldImportModeArg::Video => Ok((ResolvedImportMode::Video, false)),
        WorldImportModeArg::Episodes => Ok((ResolvedImportMode::Episodes, false)),
        WorldImportModeArg::Auto => {
            if args.src.is_file() {
                let ext = args.src.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
                match ext.as_deref() {
                    Some(e) if VIDEO_EXTENSIONS.contains(&e) => Ok((ResolvedImportMode::Video, false)),
                    Some("jsonl" | "ndjson") => Ok((ResolvedImportMode::Episodes, false)),
                    _ if args.log.is_some() => Ok((ResolvedImportMode::Video, false)),
                    _ => Err(invalid_config(format!(
                        "cannot infer import mode for file {}",
                        json::path(&args.src)
                    ))
                    .hint("pass `--mode video --log <FILE>` for video files or `--mode episodes` for JSONL manifests")),
                }
            } else if args.src.join("episodes.jsonl").is_file()
                || args.src.join("meta").join("episodes.jsonl").is_file()
            {
                Ok((ResolvedImportMode::Episodes, false))
            } else if args.log.is_some() {
                Ok((ResolvedImportMode::Frames, false))
            } else {
                // Directory without `episodes.jsonl` or explicit `--log`: let `import_episodes_jsonl`
                // handle both grouped flat logs (`episode_id` column) and standard frames + log folders.
                Ok((ResolvedImportMode::Frames, true))
            }
        }
    }
}

/// If `log` exists relative to the current working directory, absolutize it so `import_frames_with_log`
/// finds it when resolving against an episode subdirectory; otherwise keep it relative so per-episode
/// filenames like `--log custom.csv` resolve inside each episode directory.
fn resolve_log_path(log: &Path) -> PathBuf {
    if log.is_absolute() || !log.is_file() {
        log.to_path_buf()
    } else {
        std::path::absolute(log).unwrap_or_else(|_| log.to_path_buf())
    }
}
