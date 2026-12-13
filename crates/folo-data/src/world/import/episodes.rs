//! Importer for standard RL/robotics episode exports (`episodes.jsonl`, Gymnasium/Atari/LeRobot layouts).

use crate::error::{DataError, Result};
use crate::world::import::align::{align_records_to_frames, align_row_dim_names};
use crate::world::import::log::{
    ActionLogMapping, JsonlStepAccum, LogRecord, ParsedLog, lbl_err, parse_action_log, parse_bool_json,
    parse_done_json, parse_f32_json, parse_f64_json, parse_raw_action_json,
};
use crate::world::import::writer::sanitize_episode_id;
use crate::world::import::{
    RawEpisode, WorldImportConfig, WorldImportReport, collect_image_files, finalize_raw_episodes,
    find_log_file, import_frames_with_log, load_single_episode_dir,
};
use crate::world::types::DoneFlag;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

fn is_single_normal_segment(s: &str) -> bool {
    if s.is_empty() || s == "." || s == ".." || s.contains('/') || s.contains('\\') || s.contains('\0') {
        return false;
    }
    let mut comps = Path::new(s).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn resolve_rel_path(primary_base: &Path, root_dir: &Path, rel: &str) -> Result<PathBuf> {
    if rel.is_empty() || rel.contains('\0') {
        return Err(DataError::Format(format!("invalid path reference {rel:?} in dataset manifest")));
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        crate::guard::check(p).map_err(|e| DataError::io(p, e))?;
        return Ok(p.to_path_buf());
    }
    let escape = || {
        DataError::Format(format!(
            "relative path {rel:?} escapes dataset root {}",
            crate::paths::shown(root_dir)
        ))
    };
    if p.components().any(|c| matches!(c, Component::Prefix(_) | Component::RootDir)) {
        return Err(escape());
    }
    let norm_root = crate::paths::normalize(root_dir);
    let norm_frames = crate::paths::normalize(&root_dir.join("frames"));
    let mut first_valid: Option<PathBuf> = None;
    for (cand, scope) in [
        (primary_base.join(p), &norm_root),
        (root_dir.join(p), &norm_root),
        (root_dir.join("frames").join(p), &norm_frames),
    ] {
        if !crate::paths::normalize(&cand).starts_with(scope) {
            continue;
        }
        if first_valid.is_none() {
            first_valid = Some(cand.clone());
        }
        if crate::guard::check(&cand).is_ok() && cand.exists() {
            return Ok(cand);
        }
    }
    first_valid.ok_or_else(escape)
}

fn get_opt_array<'a>(
    obj: &'a Map<String, Value>,
    key: &str,
    path: &Path,
    line: usize,
) -> Result<Option<&'a Vec<Value>>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => Ok(Some(arr)),
        Some(_) => Err(lbl_err(path, line, format!("{key} must be a JSON array"))),
    }
}

fn first_str<'a>(obj: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|&k| obj.get(k)).and_then(Value::as_str)
}

struct InlineSteps {
    parsed: ParsedLog,
    frames: Vec<Option<String>>,
    next_frames: Vec<Option<String>>,
}

fn parse_inline_step_objects(
    steps: &[Value],
    mapping: &ActionLogMapping,
    path: &Path,
    line_no: usize,
) -> Result<InlineSteps> {
    let mut acc = JsonlStepAccum::new(mapping, false, steps.len());
    let (mut frames, mut next_frames) = (Vec::with_capacity(steps.len()), Vec::with_capacity(steps.len()));
    for (si, item) in steps.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| lbl_err(path, line_no, format!("steps[{si}] must be a JSON object")))?;
        let rec = acc.push_object(obj).map_err(|m| lbl_err(path, line_no, format!("steps[{si}]: {m}")))?;
        frames.push(rec.frame_path.clone());
        next_frames.push(first_str(obj, &["next_frame", "next_image"]).map(str::to_string));
    }
    if !steps.is_empty() {
        acc.check_explicit_seen(path)?;
    }
    Ok(InlineSteps { parsed: acc.into_parsed(), frames, next_frames })
}

fn build_aligned_episode(
    id: String,
    frames: Vec<PathBuf>,
    parsed: ParsedLog,
    meta_json: Option<String>,
    cfg: &WorldImportConfig,
    src_path: &Path,
) -> Result<RawEpisode> {
    let ctx = format!("{} (episode {id})", crate::paths::shown(src_path));
    let aligned = align_records_to_frames(&parsed.records, frames.len(), cfg.fps, &cfg.mapping, &ctx)?;
    Ok(RawEpisode {
        id,
        frame_paths: frames,
        aligned_records: aligned,
        meta_json,
        dim_names: parsed.dim_names,
        has_rewards: parsed.has_rewards,
        has_dones: parsed.has_dones,
    })
}

fn parse_episodes_jsonl_file(
    jsonl_path: &Path,
    root_dir: &Path,
    cfg: &WorldImportConfig,
) -> Result<Option<Vec<RawEpisode>>> {
    crate::guard::check(jsonl_path).map_err(|e| DataError::io(jsonl_path, e))?;
    let text = std::fs::read_to_string(jsonl_path).map_err(|e| DataError::io(jsonl_path, e))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let primary_base = crate::paths::parent_dir(jsonl_path);

    let mut raws = Vec::new();
    let mut first_meta_only: Option<usize> = None;

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let ln = line_idx + 1;
        let val: Value = serde_json::from_str(line)
            .map_err(|e| lbl_err(jsonl_path, ln, format!("invalid episodes.jsonl entry: {e}")))?;
        let obj = val
            .as_object()
            .ok_or_else(|| lbl_err(jsonl_path, ln, "expected a JSON object per line in episodes.jsonl"))?;

        let raw_id = ["episode_id", "id", "episode", "episode_index"]
            .iter()
            .find_map(|&k| obj.get(k))
            .map(|v| match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .unwrap_or_default();
        let id = sanitize_episode_id(&raw_id, raws.len());
        let meta_json = ["meta", "metadata", "info"]
            .iter()
            .find_map(|&k| obj.get(k))
            .filter(|v| !v.is_null())
            .map(|v| v.to_string());

        if let Some(dir_str) = first_str(obj, &["path", "dir", "episode_dir"]) {
            let ep_dir = resolve_rel_path(primary_base, root_dir, dir_str)?;
            let mut ep = load_single_episode_dir(&ep_dir, cfg, raws.len())?;
            if !raw_id.is_empty() {
                ep.id = id;
            }
            if meta_json.is_some() {
                ep.meta_json = meta_json;
            }
            raws.push(ep);
            continue;
        }

        let frame_paths: Option<Vec<PathBuf>> = if let Some(arr) =
            get_opt_array(obj, "frames", jsonl_path, ln)?
        {
            let mut paths = Vec::with_capacity(arr.len());
            for (fi, item) in arr.iter().enumerate() {
                let s = item
                    .as_str()
                    .ok_or_else(|| lbl_err(jsonl_path, ln, format!("frames[{fi}] must be a path string")))?;
                paths.push(resolve_rel_path(primary_base, root_dir, s)?);
            }
            Some(paths)
        } else if let Some(fd_val) = obj.get("frames_dir").filter(|v| !v.is_null()) {
            let fd =
                fd_val.as_str().ok_or_else(|| lbl_err(jsonl_path, ln, "frames_dir must be a path string"))?;
            Some(collect_image_files(&resolve_rel_path(primary_base, root_dir, fd)?)?)
        } else {
            None
        };

        if let Some(log_str) = first_str(obj, &["log", "actions_path", "steps_path", "log_path"]) {
            let parsed = parse_action_log(&resolve_rel_path(primary_base, root_dir, log_str)?, &cfg.mapping)?;
            let frames = frame_paths.ok_or_else(|| {
                lbl_err(jsonl_path, ln, "episode specifies a log file but neither `frames` nor `frames_dir`")
            })?;
            raws.push(build_aligned_episode(id, frames, parsed, meta_json, cfg, jsonl_path)?);
            continue;
        }

        if let Some(steps_arr) = get_opt_array(obj, "steps", jsonl_path, ln)? {
            let InlineSteps { parsed, frames: step_frames, next_frames: step_next_frames } =
                parse_inline_step_objects(steps_arr, &cfg.mapping, jsonl_path, ln)?;
            let ep = if frame_paths.is_none()
                && !step_frames.is_empty()
                && step_frames.iter().all(Option::is_some)
            {
                let mut rows: Vec<(PathBuf, Option<PathBuf>, LogRecord)> =
                    Vec::with_capacity(parsed.records.len());
                for ((f, nf), rec) in step_frames.into_iter().zip(step_next_frames).zip(parsed.records) {
                    let fp = resolve_rel_path(primary_base, root_dir, f.as_deref().expect("checked"))?;
                    let nfp =
                        nf.as_deref().map(|s| resolve_rel_path(primary_base, root_dir, s)).transpose()?;
                    rows.push((fp, nfp, rec));
                }
                if cfg.mapping.align_timestamps && rows.iter().all(|(_, _, r)| r.timestamp_s.is_some()) {
                    rows.sort_by(|a, b| {
                        a.2.timestamp_s.expect("checked").total_cmp(&b.2.timestamp_s.expect("checked"))
                    });
                }
                let trailing_next = if let Some(nf) = rows.last().and_then(|(_, nf, _)| nf.clone()) {
                    Some(nf)
                } else if let Some(lf) = obj.get("last_frame").and_then(Value::as_str) {
                    Some(resolve_rel_path(primary_base, root_dir, lf)?)
                } else {
                    None
                };
                let (mut frames, mut recs): (Vec<_>, Vec<_>) =
                    rows.into_iter().map(|(fp, _, r)| (fp, r)).unzip();
                if let Some(last) = trailing_next {
                    frames.push(last);
                }
                if frames.len() < 2 {
                    return Err(DataError::Format(format!(
                        "{} (episode {id}): episode needs at least 2 frames, got {}",
                        crate::paths::shown(jsonl_path),
                        frames.len()
                    )));
                }
                recs.truncate(frames.len() - 1);
                RawEpisode {
                    id,
                    frame_paths: frames,
                    aligned_records: recs,
                    meta_json,
                    dim_names: parsed.dim_names,
                    has_rewards: parsed.has_rewards,
                    has_dones: parsed.has_dones,
                }
            } else {
                let frames = frame_paths.ok_or_else(|| {
                    lbl_err(
                        jsonl_path,
                        ln,
                        "episode `steps` requires `frames`, `frames_dir`, or per-step `frame` paths",
                    )
                })?;
                build_aligned_episode(id, frames, parsed, meta_json, cfg, jsonl_path)?
            };
            raws.push(ep);
            continue;
        }

        if let Some(actions_arr) = get_opt_array(obj, "actions", jsonl_path, ln)? {
            let frames = frame_paths.ok_or_else(|| {
                lbl_err(jsonl_path, ln, "episode `actions` requires `frames` or `frames_dir`")
            })?;
            let rewards_arr = get_opt_array(obj, "rewards", jsonl_path, ln)?;
            let dones_arr = get_opt_array(obj, "dones", jsonl_path, ln)?;
            let term_arr = get_opt_array(obj, "terminated", jsonl_path, ln)?;
            let trunc_arr = get_opt_array(obj, "truncated", jsonl_path, ln)?;
            let ts_arr = get_opt_array(obj, "timestamps", jsonl_path, ln)?;

            for (field, arr_opt) in [
                ("rewards", rewards_arr),
                ("dones", dones_arr),
                ("terminated", term_arr),
                ("truncated", trunc_arr),
                ("timestamps", ts_arr),
            ] {
                if let Some(arr) = arr_opt
                    && arr.len() != actions_arr.len()
                {
                    return Err(lbl_err(
                        jsonl_path,
                        ln,
                        format!(
                            "{field} array length ({}) must match actions array length ({})",
                            arr.len(),
                            actions_arr.len()
                        ),
                    ));
                }
            }

            let has_rewards = rewards_arr.is_some();
            let has_dones = dones_arr.is_some() || term_arr.is_some() || trunc_arr.is_some();
            let mut dim_names: Option<Vec<String>> = None;
            let mut records = Vec::with_capacity(actions_arr.len());
            for (ai, aval) in actions_arr.iter().enumerate() {
                let (mut action, inferred) = parse_raw_action_json(aval)
                    .map_err(|m| lbl_err(jsonl_path, ln, format!("actions[{ai}]: {m}")))?;
                align_row_dim_names(&mut dim_names, &mut action, inferred)
                    .map_err(|m| lbl_err(jsonl_path, ln, format!("actions[{ai}]: {m}")))?;
                let reward = rewards_arr
                    .map(|ra| {
                        parse_f32_json(&ra[ai], &format!("rewards[{ai}]"))
                            .map_err(|m| lbl_err(jsonl_path, ln, m))
                    })
                    .transpose()?;
                let done = if has_dones {
                    let mut flag = match dones_arr {
                        Some(da) => parse_done_json(&da[ai])
                            .map_err(|m| lbl_err(jsonl_path, ln, format!("dones[{ai}]: {m}")))?,
                        None => DoneFlag::Running,
                    };
                    if let Some(ta) = term_arr
                        && parse_bool_json(&ta[ai])
                            .map_err(|m| lbl_err(jsonl_path, ln, format!("terminated[{ai}]: {m}")))?
                    {
                        flag = DoneFlag::Terminated;
                    }
                    if let Some(tr) = trunc_arr
                        && parse_bool_json(&tr[ai])
                            .map_err(|m| lbl_err(jsonl_path, ln, format!("truncated[{ai}]: {m}")))?
                        && flag == DoneFlag::Running
                    {
                        flag = DoneFlag::Truncated;
                    }
                    Some(flag)
                } else {
                    None
                };
                let timestamp_s = ts_arr
                    .map(|ta| {
                        parse_f64_json(&ta[ai], &format!("timestamps[{ai}]"))
                            .map(|t| t * cfg.mapping.timestamp_unit.scale_for(None))
                            .map_err(|m| lbl_err(jsonl_path, ln, m))
                    })
                    .transpose()?;
                records.push(LogRecord {
                    action,
                    reward,
                    done,
                    timestamp_s,
                    episode_id: None,
                    frame_path: None,
                });
            }
            let parsed = ParsedLog { records, dim_names, has_rewards, has_dones };
            raws.push(build_aligned_episode(id, frames, parsed, meta_json, cfg, jsonl_path)?);
            continue;
        }

        if frame_paths.is_some()
            || ["rewards", "dones", "terminated", "truncated"].iter().any(|&k| obj.contains_key(k))
        {
            return Err(lbl_err(
                jsonl_path,
                ln,
                "episode entry specifies frames or transition fields without `actions`, `steps`, or `log`",
            ));
        }
        first_meta_only.get_or_insert(ln);
    }

    if let Some(meta_line) = first_meta_only {
        return if raws.is_empty() {
            Ok(None)
        } else {
            Err(lbl_err(jsonl_path, meta_line, "episode entry is missing frame and action references"))
        };
    }
    if raws.is_empty() {
        return Err(DataError::Format(format!(
            "episodes file {} contains no episode entries",
            crate::paths::shown(jsonl_path)
        )));
    }
    Ok(Some(raws))
}

fn try_import_grouped_flat_log(src_dir: &Path, cfg: &WorldImportConfig) -> Result<Option<Vec<RawEpisode>>> {
    let log_path = match cfg.log_file.as_deref() {
        Some(p) if !p.is_absolute() => {
            let cand = src_dir.join(p);
            if crate::guard::check(&cand).is_ok() && cand.is_file() {
                cand
            } else {
                return Ok(None);
            }
        }
        other => match find_log_file(src_dir, other)? {
            Some(found) => found,
            None => return Ok(None),
        },
    };
    let parsed = parse_action_log(&log_path, &cfg.mapping)?;
    if !parsed.records.iter().any(|r| r.episode_id.is_some()) {
        return Ok(None);
    }

    let (mut order, mut groups): (Vec<String>, HashMap<String, Vec<LogRecord>>) =
        (Vec::new(), HashMap::new());
    for rec in parsed.records {
        let ep_key = rec.episode_id.clone().ok_or_else(|| {
            DataError::Format(format!(
                "{}: some rows have episode IDs and others are missing them",
                crate::paths::shown(&log_path)
            ))
        })?;
        if !is_single_normal_segment(&ep_key) {
            return Err(DataError::Format(format!(
                "{}: invalid episode id {ep_key:?} (must be a single path segment without separators or traversal)",
                crate::paths::shown(&log_path)
            )));
        }
        if !groups.contains_key(&ep_key) {
            order.push(ep_key.clone());
        }
        groups.entry(ep_key).or_default().push(rec);
    }

    if order.iter().any(|k| groups[k].iter().any(|r| r.frame_path.is_some())) {
        if !order.iter().all(|k| groups[k].iter().all(|r| r.frame_path.is_some())) {
            return Err(DataError::Format(format!(
                "{}: some rows specify frame paths and others are missing them (cannot mix explicit frame paths with positional fallback)",
                crate::paths::shown(&log_path)
            )));
        }
        let mut raws = Vec::with_capacity(order.len());
        for (idx, ep_key) in order.into_iter().enumerate() {
            let recs = groups.remove(&ep_key).expect("present");
            let id = sanitize_episode_id(&ep_key, idx);
            let mut pairs: Vec<(PathBuf, LogRecord)> = recs
                .into_iter()
                .map(|r| {
                    let fp = resolve_rel_path(src_dir, src_dir, r.frame_path.as_deref().expect("checked"))?;
                    Ok((fp, r))
                })
                .collect::<Result<_>>()?;
            if cfg.mapping.align_timestamps && pairs.iter().all(|(_, r)| r.timestamp_s.is_some()) {
                pairs.sort_by(|a, b| {
                    a.1.timestamp_s.expect("checked").total_cmp(&b.1.timestamp_s.expect("checked"))
                });
            }
            if pairs.len() < 2 {
                return Err(DataError::Format(format!(
                    "{} (episode {id}): episode needs at least 2 frames, got {}",
                    crate::paths::shown(&log_path),
                    pairs.len()
                )));
            }
            let (frames, mut recs): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
            recs.truncate(frames.len() - 1);
            raws.push(RawEpisode {
                id,
                frame_paths: frames,
                aligned_records: recs,
                meta_json: None,
                dim_names: parsed.dim_names.clone(),
                has_rewards: parsed.has_rewards,
                has_dones: parsed.has_dones,
            });
        }
        return Ok(Some(raws));
    }

    let ep_subdirs: Vec<Option<PathBuf>> = order
        .iter()
        .map(|ep_key| {
            [
                src_dir.join("frames").join(ep_key),
                src_dir.join("images").join(ep_key),
                src_dir.join(ep_key).join("frames"),
                src_dir.join(ep_key),
            ]
            .into_iter()
            .find(|p| crate::guard::check(p).is_ok() && p.is_dir())
        })
        .collect();
    let (all_subdirs, no_subdirs) =
        (ep_subdirs.iter().all(Option::is_some), ep_subdirs.iter().all(Option::is_none));
    let flat_images = if no_subdirs {
        ["frames", "images"]
            .into_iter()
            .map(|s| src_dir.join(s))
            .find(|p| crate::guard::check(p).is_ok() && p.is_dir())
            .map(|d| collect_image_files(&d))
            .transpose()?
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let total_rows: usize = order.iter().map(|k| groups[k].len()).sum();
    let use_flat_exact = no_subdirs && !flat_images.is_empty() && flat_images.len() == total_rows;
    let use_flat_plus_one =
        no_subdirs && !flat_images.is_empty() && flat_images.len() == total_rows + order.len();
    if !all_subdirs && !use_flat_exact && !use_flat_plus_one {
        return Err(DataError::Format(format!(
            "cannot resolve frame images consistently across episodes in {}",
            crate::paths::shown(src_dir)
        )));
    }

    let (mut cursor, mut raws) = (0usize, Vec::with_capacity(order.len()));
    for (idx, (ep_key, sub_opt)) in order.into_iter().zip(ep_subdirs).enumerate() {
        let recs = groups.remove(&ep_key).expect("present");
        let id = sanitize_episode_id(&ep_key, idx);
        let frames = if let Some(sub) = sub_opt {
            collect_image_files(&sub)?
        } else {
            let end = cursor + recs.len() + usize::from(!use_flat_exact);
            let slice = flat_images[cursor..end].to_vec();
            cursor = end;
            slice
        };
        let ep_parsed = ParsedLog {
            records: recs,
            dim_names: parsed.dim_names.clone(),
            has_rewards: parsed.has_rewards,
            has_dones: parsed.has_dones,
        };
        raws.push(build_aligned_episode(id, frames, ep_parsed, None, cfg, &log_path)?);
    }
    Ok(Some(raws))
}

/// Imports standard RL/robotics episode exports into a FOLO world dataset.
///
/// Accepts:
/// - A path to an `episodes.jsonl` manifest (or a directory containing `episodes.jsonl` or `meta/episodes.jsonl`)
///   with inline `frames` + `actions`/`steps`, `frames_dir` + external log, or episode directory `path` entries.
/// - A flat export directory containing `frames/` + `actions.csv` / `steps.jsonl` whose rows carry an
///   `episode_id` / `episode` / `episode_index` column (such as Gymnasium/Atari/LeRobot exports).
/// - A single or multi-episode folder of `frames/` + `actions.csv` / `steps.jsonl` (same layout as
///   [`import_frames_with_log`]).
pub fn import_episodes_jsonl(
    src_path: &Path,
    out_dir: &Path,
    cfg: &WorldImportConfig,
) -> Result<WorldImportReport> {
    cfg.validate()?;
    crate::guard::check(src_path).map_err(|e| DataError::io(src_path, e))?;

    if src_path.is_file() {
        let root_dir = crate::paths::parent_dir(src_path);
        let raws = parse_episodes_jsonl_file(src_path, root_dir, cfg)?.ok_or_else(|| {
            DataError::Format(format!(
                "{} contains only episode metadata without frame or action references",
                crate::paths::shown(src_path)
            ))
        })?;
        return finalize_raw_episodes(raws, out_dir, cfg);
    }

    if !src_path.is_dir() {
        return Err(DataError::io(
            src_path,
            std::io::Error::new(std::io::ErrorKind::NotFound, "source path does not exist"),
        ));
    }

    for rel in ["episodes.jsonl", "meta/episodes.jsonl"] {
        let cand = src_path.join(rel);
        if crate::guard::check(&cand).is_ok()
            && cand.is_file()
            && let Some(raws) = parse_episodes_jsonl_file(&cand, src_path, cfg)?
        {
            return finalize_raw_episodes(raws, out_dir, cfg);
        }
    }

    if let Some(raws) = try_import_grouped_flat_log(src_path, cfg)? {
        return finalize_raw_episodes(raws, out_dir, cfg);
    }

    import_frames_with_log(src_path, out_dir, cfg)
}
