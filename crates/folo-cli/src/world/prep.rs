//! `folo world pack`, `folo world split`, and `folo world import`: dataset preparation subcommands.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_api::json;
use folo_data::DataError;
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
    match mode {
        ResolvedImportMode::Video if !args.src.is_file() => {
            return Err(invalid_config(format!(
                "`--mode video` requires `--src` to be a video file, got {}",
                json::path(&args.src)
            ))
            .hint("pass a video file (e.g. `.mp4`, `.mkv`, `.webm`) with `--log <FILE>`, or omit `--mode video` for a folder"));
        }
        ResolvedImportMode::Frames if !args.src.is_dir() => {
            return Err(invalid_config(format!(
                "`--mode frames` requires `--src` to be a directory, got {}",
                json::path(&args.src)
            ))
            .hint("pass a frames/episodes directory, or use `--mode video` / `--mode episodes` for a file"));
        }
        ResolvedImportMode::Episodes if !args.src.is_file() && !args.src.is_dir() => {
            return Err(invalid_config(format!(
                "`--mode episodes` requires `--src` to be a file or directory, got {}",
                json::path(&args.src)
            )));
        }
        _ => {}
    }
    if mode != ResolvedImportMode::Video && (args.episode_len.is_some() || args.chunk_overlap.is_some()) {
        return Err(invalid_config(
            "--episode-len and --chunk-overlap are only supported with `--mode video`",
        ));
    }

    let storage = match args.format {
        WorldFormatArg::Packed => WorldStorage::Packed,
        WorldFormatArg::Frames => WorldStorage::Frames,
    };
    let codec = args.codec.to_frame_codec();
    let resolved_log = args.log.as_deref().map(|log| resolve_log_path(log, &args.src, mode));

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
    cfg.validate().map_err(|e| import_data_error(e, &args.out))?;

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
        vcfg.validate().map_err(|e| import_data_error(e, &args.out))?;
        Some((log_path.clone(), vcfg))
    } else {
        None
    };

    ensure_empty_output(&args.out)?;

    let reported_mode =
        if auto_dir_episodes_fallback && dir_has_grouped_flat_log(&args.src, resolved_log.as_deref()) {
            ResolvedImportMode::Episodes
        } else {
            mode
        };

    let t0 = Instant::now();
    let report = match mode {
        ResolvedImportMode::Video => {
            let (log_path, vcfg) = video_cfg.expect("validated");
            import_video_with_log(&args.src, &log_path, &args.out, &vcfg)
                .map_err(|e| import_data_error(e, &args.out))?
        }
        ResolvedImportMode::Frames if auto_dir_episodes_fallback => {
            import_episodes_jsonl(&args.src, &args.out, &cfg).map_err(|e| import_data_error(e, &args.out))?
        }
        ResolvedImportMode::Frames => {
            import_frames_with_log(&args.src, &args.out, &cfg).map_err(|e| import_data_error(e, &args.out))?
        }
        ResolvedImportMode::Episodes => {
            import_episodes_jsonl(&args.src, &args.out, &cfg).map_err(|e| import_data_error(e, &args.out))?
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
        "mode": reported_mode.as_str(),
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
            } else if args.src.is_dir() {
                if args.src.join("episodes.jsonl").is_file()
                    || args.src.join("meta").join("episodes.jsonl").is_file()
                {
                    Ok((ResolvedImportMode::Episodes, false))
                } else {
                    // Directory without `episodes.jsonl`: route through `import_episodes_jsonl`
                    // regardless of `--log` so grouped flat CSV/JSONL logs (`episode_id`) and
                    // standard frames + log folders are both handled cleanly.
                    Ok((ResolvedImportMode::Frames, true))
                }
            } else {
                Err(invalid_config(format!(
                    "`--src` must be a file or directory, got {}",
                    json::path(&args.src)
                )))
            }
        }
    }
}

/// Resolves `--log` cleanly without letting an unrelated file in CWD hijack per-episode logs.
///
/// For `Video`, resolves relative to CWD unconditionally. For `Frames`/`Episodes`, prefers resolving a
/// bare filename relative to `src` or its episode subdirectories first, only absolutizing against CWD
/// when `--log` includes a directory component or does not exist inside `src` / its episode subdirs.
fn resolve_log_path(log: &Path, src: &Path, mode: ResolvedImportMode) -> PathBuf {
    if log.is_absolute() || !log.is_file() {
        return log.to_path_buf();
    }
    if mode == ResolvedImportMode::Video {
        return std::path::absolute(log).unwrap_or_else(|_| log.to_path_buf());
    }
    let has_dir_component = log.components().count() > 1;
    if has_dir_component || !log_exists_in_src(src, log) {
        std::path::absolute(log).unwrap_or_else(|_| log.to_path_buf())
    } else {
        log.to_path_buf()
    }
}

fn log_exists_in_src(src: &Path, log: &Path) -> bool {
    if !src.is_dir() {
        return false;
    }
    if src.join(log).is_file() {
        return true;
    }
    let in_subdirs = |parent: &Path| -> bool {
        let Ok(rd) = std::fs::read_dir(parent) else {
            return false;
        };
        rd.filter_map(Result::ok).map(|e| e.path()).any(|p| {
            p.is_dir()
                && !p.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.starts_with('.'))
                && p.join(log).is_file()
        })
    };
    if in_subdirs(src) {
        return true;
    }
    let episodes_sub = src.join("episodes");
    episodes_sub.is_dir() && in_subdirs(&episodes_sub)
}

const DEFAULT_LOG_NAMES: &[&str] = &[
    "steps.jsonl",
    "actions.jsonl",
    "actions.csv",
    "log.jsonl",
    "log.csv",
    "steps.csv",
    "transitions.jsonl",
    "transitions.csv",
];
const EPISODE_COL_ALIASES: &[&str] = &["episode_id", "episode", "episode_index", "ep_id", "ep"];

/// Detects whether `src` has a top-level grouped flat log (carrying an episode ID column/key),
/// so `--mode auto` reports `"episodes"` rather than `"frames"` in the JSON `done` record.
fn dir_has_grouped_flat_log(src: &Path, explicit_log: Option<&Path>) -> bool {
    let candidate = if let Some(p) = explicit_log {
        let cand = if p.is_absolute() { p.to_path_buf() } else { src.join(p) };
        if cand.is_file() { Some(cand) } else { None }
    } else {
        DEFAULT_LOG_NAMES.iter().map(|name| src.join(name)).find(|p| p.is_file()).or_else(|| {
            let rd = std::fs::read_dir(src).ok()?;
            let mut logs: Vec<PathBuf> = rd
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| {
                    if !p.is_file() {
                        return false;
                    }
                    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if fname.eq_ignore_ascii_case("episodes.jsonl") {
                        return false;
                    }
                    p.extension().and_then(|s| s.to_str()).is_some_and(|e| {
                        matches!(e.to_ascii_lowercase().as_str(), "csv" | "tsv" | "jsonl" | "ndjson")
                    })
                })
                .collect();
            if logs.len() == 1 { Some(logs.remove(0)) } else { None }
        })
    };
    let Some(log_path) = candidate else {
        return false;
    };
    let Ok(file) = std::fs::File::open(&log_path) else {
        return false;
    };
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let first = loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => return false,
            Ok(_) => {
                let trimmed = line.strip_prefix('\u{feff}').unwrap_or(&line).trim();
                if !trimmed.is_empty() {
                    break trimmed.to_string();
                }
            }
        }
    };
    if first.starts_with('{') {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&first) else {
            return false;
        };
        let Some(obj) = val.as_object() else {
            return false;
        };
        return obj.iter().any(|(k, v)| {
            EPISODE_COL_ALIASES.iter().any(|alias| k.eq_ignore_ascii_case(alias))
                && !v.is_null()
                && !v.as_str().is_some_and(|s| s.trim().is_empty())
        });
    }
    let is_tsv = log_path.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("tsv"))
        || (first.contains('\t') && !first.contains(','));
    let delim = if is_tsv { '\t' } else { ',' };
    first.split(delim).any(|col| {
        let cleaned = col.trim().trim_matches('"').trim();
        EPISODE_COL_ALIASES.iter().any(|alias| cleaned.eq_ignore_ascii_case(alias))
    })
}

fn import_data_error(e: DataError, fallback_path: &Path) -> CliError {
    use std::io::ErrorKind;
    match e {
        DataError::Io { path: err_path, source } if source.kind() == ErrorKind::NotFound => {
            let shown = if !err_path.as_os_str().is_empty() {
                json::path(&err_path)
            } else if !fallback_path.as_os_str().is_empty() {
                json::path(fallback_path)
            } else {
                "<unknown path>".to_string()
            };
            not_found_err("path_not_found", format!("{shown} does not exist"))
                .hint("check `--src`, `--log`, and frame paths referenced by the recording or manifest")
        }
        other => world_data_error(other, fallback_path),
    }
}
