//! Importer for standard RL/robotics episode exports (`episodes.jsonl`, Gymnasium/Atari/LeRobot layouts).

use crate::error::{DataError, Result};
use crate::world::import::align::{align_records_to_frames, align_row_dim_names};
use crate::world::import::log::{
    ActionLogMapping, LogRecord, RawAction, check_explicit_step_cols_seen, find_key, parse_action_log,
    parse_bool_json, parse_done_from_json_obj, parse_done_json, parse_f32_json, parse_f64_json,
    parse_raw_action_json,
};
use crate::world::import::writer::sanitize_episode_id;
use crate::world::import::{
    RawEpisode, WorldImportConfig, WorldImportReport, collect_image_files, finalize_raw_episodes,
    find_log_file, import_frames_with_log, load_single_episode_dir,
};
use crate::world::types::DoneFlag;
use serde_json::Value;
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
    if p.components().any(|c| matches!(c, Component::Prefix(_) | Component::RootDir)) {
        return Err(DataError::Format(format!(
            "relative path {rel:?} escapes dataset root {}",
            crate::paths::shown(root_dir)
        )));
    }
    let norm_root = crate::paths::normalize(root_dir);
    let norm_frames = crate::paths::normalize(&root_dir.join("frames"));
    let candidates = [
        (primary_base.join(p), &norm_root),
        (root_dir.join(p), &norm_root),
        (root_dir.join("frames").join(p), &norm_frames),
    ];
    let mut first_valid: Option<PathBuf> = None;
    for (cand, scope) in candidates {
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
    first_valid.ok_or_else(|| {
        DataError::Format(format!(
            "relative path {rel:?} escapes dataset root {}",
            crate::paths::shown(root_dir)
        ))
    })
}

fn get_opt_array<'a>(
    obj: &'a serde_json::Map<String, Value>,
    key: &str,
    path: &Path,
    line: usize,
) -> Result<Option<&'a Vec<Value>>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => Ok(Some(arr)),
        Some(_) => Err(DataError::Label {
            path: path.to_path_buf(),
            line,
            message: format!("{key} must be a JSON array"),
        }),
    }
}

struct InlineStepsParsed {
    records: Vec<LogRecord>,
    dim_names: Option<Vec<String>>,
    has_rewards: bool,
    has_dones: bool,
    step_frames: Vec<Option<String>>,
    step_next_frames: Vec<Option<String>>,
}

fn parse_inline_step_objects(
    steps: &[Value],
    mapping: &ActionLogMapping,
    path: &Path,
    line_no: usize,
) -> Result<InlineStepsParsed> {
    let mut records = Vec::with_capacity(steps.len());
    let mut dim_names: Option<Vec<String>> = None;
    let mut has_rewards = false;
    let mut has_dones = false;
    let mut step_frames = Vec::with_capacity(steps.len());
    let mut step_next_frames = Vec::with_capacity(steps.len());
    let mut seen_explicit = [false; 7];

    for (si, item) in steps.iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| DataError::Label {
            path: path.to_path_buf(),
            line: line_no,
            message: format!("steps[{si}] must be a JSON object"),
        })?;

        let (mut action, row_names) = if mapping.action_columns.len() > 1 {
            let mut vals = Vec::with_capacity(mapping.action_columns.len());
            for key in &mapping.action_columns {
                let v = obj.get(key).ok_or_else(|| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("steps[{si}] missing action key {key:?}"),
                })?;
                let f = parse_f32_json(v, key).map_err(|m| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("steps[{si}]: {m}"),
                })?;
                vals.push(f);
            }
            (RawAction::Vec(vals), Some(mapping.action_columns.clone()))
        } else {
            let found = find_key(
                obj,
                mapping.action_columns.first().map(|s| s.as_str()),
                &["action", "act", "actions", "cmd", "command", "label"],
            );
            let (k, cell) = found.ok_or_else(|| DataError::Label {
                path: path.to_path_buf(),
                line: line_no,
                message: format!("steps[{si}] missing action field"),
            })?;
            let (act, inferred) = parse_raw_action_json(cell).map_err(|m| DataError::Label {
                path: path.to_path_buf(),
                line: line_no,
                message: format!("steps[{si}]: {m}"),
            })?;
            let names = inferred.or_else(|| matches!(act, RawAction::Float(_)).then(|| vec![k.to_string()]));
            (act, names)
        };
        align_row_dim_names(&mut dim_names, &mut action, row_names).map_err(|m| DataError::Label {
            path: path.to_path_buf(),
            line: line_no,
            message: format!("steps[{si}]: {m}"),
        })?;

        if mapping.done_column.as_deref().is_some_and(|k| obj.contains_key(k)) {
            seen_explicit[1] = true;
        }
        if mapping.terminated_column.as_deref().is_some_and(|k| obj.contains_key(k)) {
            seen_explicit[2] = true;
        }
        if mapping.truncated_column.as_deref().is_some_and(|k| obj.contains_key(k)) {
            seen_explicit[3] = true;
        }

        let reward = if let Some((key, rv)) =
            find_key(obj, mapping.reward_column.as_deref(), &["reward", "rew", "r"])
        {
            seen_explicit[0] = true;
            if rv.is_null() {
                None
            } else {
                has_rewards = true;
                Some(parse_f32_json(rv, key).map_err(|m| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("steps[{si}]: {m}"),
                })?)
            }
        } else {
            None
        };

        let done = parse_done_from_json_obj(obj, mapping).map_err(|m| DataError::Label {
            path: path.to_path_buf(),
            line: line_no,
            message: format!("steps[{si}]: {m}"),
        })?;
        if done.is_some() {
            has_dones = true;
        }

        let timestamp_s = if let Some((k, tv)) = find_key(
            obj,
            mapping.timestamp_column.as_deref(),
            &[
                "timestamp",
                "time",
                "ts",
                "t",
                "timestamp_s",
                "time_s",
                "timestamp_ms",
                "time_ms",
                "timestamp_us",
            ],
        ) {
            seen_explicit[4] = true;
            if tv.is_null() {
                None
            } else {
                let raw = parse_f64_json(tv, k).map_err(|m| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("steps[{si}]: {m}"),
                })?;
                Some(raw * mapping.timestamp_unit.scale_for(Some(k)))
            }
        } else {
            None
        };

        let frame_found = find_key(
            obj,
            mapping.frame_column.as_deref(),
            &["frame", "frame_path", "image", "image_path", "frame_file"],
        );
        if frame_found.is_some() {
            seen_explicit[6] = true;
        }
        let frame_str = frame_found.and_then(|(_, v)| v.as_str().map(|s| s.to_string()));
        step_frames.push(frame_str.clone());
        let next_frame_str = obj
            .get("next_frame")
            .or_else(|| obj.get("next_image"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        step_next_frames.push(next_frame_str);

        records.push(LogRecord {
            action,
            reward,
            done,
            timestamp_s,
            episode_id: None,
            frame_path: frame_str,
        });
    }
    if !steps.is_empty() {
        check_explicit_step_cols_seen(path, mapping, seen_explicit)?;
    }
    Ok(InlineStepsParsed { records, dim_names, has_rewards, has_dones, step_frames, step_next_frames })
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
    let mut first_metadata_only_line: Option<usize> = None;

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let line_no = line_idx + 1;
        let val: Value = serde_json::from_str(line).map_err(|e| DataError::Label {
            path: jsonl_path.to_path_buf(),
            line: line_no,
            message: format!("invalid episodes.jsonl entry: {e}"),
        })?;
        let obj = val.as_object().ok_or_else(|| DataError::Label {
            path: jsonl_path.to_path_buf(),
            line: line_no,
            message: "expected a JSON object per line in episodes.jsonl".into(),
        })?;

        let raw_id = obj
            .get("episode_id")
            .or_else(|| obj.get("id"))
            .or_else(|| obj.get("episode"))
            .or_else(|| obj.get("episode_index"))
            .map(|v| match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .unwrap_or_default();
        let id = sanitize_episode_id(&raw_id, raws.len());
        let meta_json = obj
            .get("meta")
            .or_else(|| obj.get("metadata"))
            .or_else(|| obj.get("info"))
            .filter(|v| !v.is_null())
            .map(|v| v.to_string());

        if let Some(dir_str) = obj
            .get("path")
            .or_else(|| obj.get("dir"))
            .or_else(|| obj.get("episode_dir"))
            .and_then(|v| v.as_str())
        {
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

        let frame_paths: Option<Vec<PathBuf>> =
            if let Some(arr) = get_opt_array(obj, "frames", jsonl_path, line_no)? {
                let mut paths = Vec::with_capacity(arr.len());
                for (fi, item) in arr.iter().enumerate() {
                    let s = item.as_str().ok_or_else(|| DataError::Label {
                        path: jsonl_path.to_path_buf(),
                        line: line_no,
                        message: format!("frames[{fi}] must be a path string"),
                    })?;
                    paths.push(resolve_rel_path(primary_base, root_dir, s)?);
                }
                Some(paths)
            } else if let Some(fd_val) = obj.get("frames_dir").filter(|v| !v.is_null()) {
                let fd = fd_val.as_str().ok_or_else(|| DataError::Label {
                    path: jsonl_path.to_path_buf(),
                    line: line_no,
                    message: "frames_dir must be a path string".into(),
                })?;
                let dir = resolve_rel_path(primary_base, root_dir, fd)?;
                Some(collect_image_files(&dir)?)
            } else {
                None
            };

        let log_ref = obj
            .get("log")
            .or_else(|| obj.get("actions_path"))
            .or_else(|| obj.get("steps_path"))
            .or_else(|| obj.get("log_path"))
            .and_then(|v| v.as_str());

        if let Some(log_str) = log_ref {
            let log_path = resolve_rel_path(primary_base, root_dir, log_str)?;
            let parsed = parse_action_log(&log_path, &cfg.mapping)?;
            let frames = frame_paths.ok_or_else(|| DataError::Label {
                path: jsonl_path.to_path_buf(),
                line: line_no,
                message: "episode specifies a log file but neither `frames` nor `frames_dir`".into(),
            })?;
            let aligned = align_records_to_frames(
                &parsed.records,
                frames.len(),
                cfg.fps,
                &cfg.mapping,
                &format!("{} (episode {id})", crate::paths::shown(jsonl_path)),
            )?;
            raws.push(RawEpisode {
                id,
                frame_paths: frames,
                aligned_records: aligned,
                meta_json,
                dim_names: parsed.dim_names,
                has_rewards: parsed.has_rewards,
                has_dones: parsed.has_dones,
            });
            continue;
        }

        if let Some(steps_arr) = get_opt_array(obj, "steps", jsonl_path, line_no)? {
            let InlineStepsParsed {
                mut records,
                dim_names,
                has_rewards,
                has_dones,
                step_frames,
                step_next_frames,
            } = parse_inline_step_objects(steps_arr, &cfg.mapping, jsonl_path, line_no)?;
            let (frames, aligned) = if frame_paths.is_none()
                && !step_frames.is_empty()
                && step_frames.iter().all(|f| f.is_some())
            {
                let mut rows: Vec<(PathBuf, Option<PathBuf>, LogRecord)> = Vec::with_capacity(records.len());
                for ((f, nf), rec) in step_frames.into_iter().zip(step_next_frames).zip(records) {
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
                } else if let Some(lf) = obj.get("last_frame").and_then(|v| v.as_str()) {
                    Some(resolve_rel_path(primary_base, root_dir, lf)?)
                } else {
                    None
                };
                let mut frames: Vec<PathBuf> = Vec::with_capacity(rows.len() + 1);
                records = Vec::with_capacity(rows.len());
                for (fp, _, rec) in rows {
                    frames.push(fp);
                    records.push(rec);
                }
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
                let aligned = records[..frames.len() - 1].to_vec();
                (frames, aligned)
            } else {
                let frames = frame_paths.ok_or_else(|| DataError::Label {
                    path: jsonl_path.to_path_buf(),
                    line: line_no,
                    message: "episode `steps` requires `frames`, `frames_dir`, or per-step `frame` paths"
                        .into(),
                })?;
                let aligned = align_records_to_frames(
                    &records,
                    frames.len(),
                    cfg.fps,
                    &cfg.mapping,
                    &format!("{} (episode {id})", crate::paths::shown(jsonl_path)),
                )?;
                (frames, aligned)
            };
            raws.push(RawEpisode {
                id,
                frame_paths: frames,
                aligned_records: aligned,
                meta_json,
                dim_names,
                has_rewards,
                has_dones,
            });
            continue;
        }

        if let Some(actions_arr) = get_opt_array(obj, "actions", jsonl_path, line_no)? {
            let frames = frame_paths.ok_or_else(|| DataError::Label {
                path: jsonl_path.to_path_buf(),
                line: line_no,
                message: "episode `actions` requires `frames` or `frames_dir`".into(),
            })?;
            let rewards_arr = get_opt_array(obj, "rewards", jsonl_path, line_no)?;
            let dones_arr = get_opt_array(obj, "dones", jsonl_path, line_no)?;
            let term_arr = get_opt_array(obj, "terminated", jsonl_path, line_no)?;
            let trunc_arr = get_opt_array(obj, "truncated", jsonl_path, line_no)?;
            let ts_arr = get_opt_array(obj, "timestamps", jsonl_path, line_no)?;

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
                    return Err(DataError::Label {
                        path: jsonl_path.to_path_buf(),
                        line: line_no,
                        message: format!(
                            "{field} array length ({}) must match actions array length ({})",
                            arr.len(),
                            actions_arr.len()
                        ),
                    });
                }
            }

            let has_rewards = rewards_arr.is_some();
            let has_dones = dones_arr.is_some() || term_arr.is_some() || trunc_arr.is_some();
            let mut dim_names: Option<Vec<String>> = None;
            let mut records = Vec::with_capacity(actions_arr.len());
            for (ai, aval) in actions_arr.iter().enumerate() {
                let (mut action, inferred_names) =
                    parse_raw_action_json(aval).map_err(|m| DataError::Label {
                        path: jsonl_path.to_path_buf(),
                        line: line_no,
                        message: format!("actions[{ai}]: {m}"),
                    })?;
                align_row_dim_names(&mut dim_names, &mut action, inferred_names).map_err(|m| {
                    DataError::Label {
                        path: jsonl_path.to_path_buf(),
                        line: line_no,
                        message: format!("actions[{ai}]: {m}"),
                    }
                })?;
                let reward = if let Some(ra) = rewards_arr {
                    Some(parse_f32_json(&ra[ai], &format!("rewards[{ai}]")).map_err(|m| {
                        DataError::Label { path: jsonl_path.to_path_buf(), line: line_no, message: m }
                    })?)
                } else {
                    None
                };

                let done = if has_dones {
                    let mut flag = if let Some(da) = dones_arr {
                        parse_done_json(&da[ai]).map_err(|m| DataError::Label {
                            path: jsonl_path.to_path_buf(),
                            line: line_no,
                            message: format!("dones[{ai}]: {m}"),
                        })?
                    } else {
                        DoneFlag::Running
                    };
                    if let Some(ta) = term_arr
                        && parse_bool_json(&ta[ai]).map_err(|m| DataError::Label {
                            path: jsonl_path.to_path_buf(),
                            line: line_no,
                            message: format!("terminated[{ai}]: {m}"),
                        })?
                    {
                        flag = DoneFlag::Terminated;
                    }
                    if let Some(tr) = trunc_arr {
                        let is_trunc = parse_bool_json(&tr[ai]).map_err(|m| DataError::Label {
                            path: jsonl_path.to_path_buf(),
                            line: line_no,
                            message: format!("truncated[{ai}]: {m}"),
                        })?;
                        if flag == DoneFlag::Running && is_trunc {
                            flag = DoneFlag::Truncated;
                        }
                    }
                    Some(flag)
                } else {
                    None
                };

                let timestamp_s = if let Some(ta) = ts_arr {
                    let raw = parse_f64_json(&ta[ai], &format!("timestamps[{ai}]")).map_err(|m| {
                        DataError::Label { path: jsonl_path.to_path_buf(), line: line_no, message: m }
                    })?;
                    Some(raw * cfg.mapping.timestamp_unit.scale_for(None))
                } else {
                    None
                };

                records.push(LogRecord {
                    action,
                    reward,
                    done,
                    timestamp_s,
                    episode_id: None,
                    frame_path: None,
                });
            }

            let aligned = align_records_to_frames(
                &records,
                frames.len(),
                cfg.fps,
                &cfg.mapping,
                &format!("{} (episode {id})", crate::paths::shown(jsonl_path)),
            )?;
            raws.push(RawEpisode {
                id,
                frame_paths: frames,
                aligned_records: aligned,
                meta_json,
                dim_names,
                has_rewards,
                has_dones,
            });
            continue;
        }

        if frame_paths.is_some()
            || obj.contains_key("rewards")
            || obj.contains_key("dones")
            || obj.contains_key("terminated")
            || obj.contains_key("truncated")
        {
            return Err(DataError::Label {
                path: jsonl_path.to_path_buf(),
                line: line_no,
                message:
                    "episode entry specifies frames or transition fields without `actions`, `steps`, or `log`"
                        .into(),
            });
        }

        if first_metadata_only_line.is_none() {
            first_metadata_only_line = Some(line_no);
        }
    }

    if let Some(meta_line) = first_metadata_only_line {
        if raws.is_empty() {
            return Ok(None);
        }
        return Err(DataError::Label {
            path: jsonl_path.to_path_buf(),
            line: meta_line,
            message: "episode entry is missing frame and action references".into(),
        });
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
    let log_path = if let Some(p) = cfg.log_file.as_deref() {
        if !p.is_absolute() {
            let cand = src_dir.join(p);
            if crate::guard::check(&cand).is_ok() && cand.is_file() {
                cand
            } else {
                return Ok(None);
            }
        } else {
            let Some(found) = find_log_file(src_dir, Some(p))? else {
                return Ok(None);
            };
            found
        }
    } else {
        let Some(found) = find_log_file(src_dir, None)? else {
            return Ok(None);
        };
        found
    };
    let parsed = parse_action_log(&log_path, &cfg.mapping)?;
    if !parsed.records.iter().any(|r| r.episode_id.is_some()) {
        return Ok(None);
    }

    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<LogRecord>> = HashMap::new();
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

    let any_frame_path = order.iter().any(|k| groups[k].iter().any(|r| r.frame_path.is_some()));
    if any_frame_path {
        let all_frame_path = order.iter().all(|k| groups[k].iter().all(|r| r.frame_path.is_some()));
        if !all_frame_path {
            return Err(DataError::Format(format!(
                "{}: some rows specify frame paths and others are missing them (cannot mix explicit frame paths with positional fallback)",
                crate::paths::shown(&log_path)
            )));
        }
        let mut raws = Vec::with_capacity(order.len());
        for (idx, ep_key) in order.into_iter().enumerate() {
            let recs = groups.remove(&ep_key).expect("present");
            let id = sanitize_episode_id(&ep_key, idx);
            let mut pairs: Vec<(PathBuf, LogRecord)> = Vec::with_capacity(recs.len());
            for rec in recs {
                let fp = resolve_rel_path(src_dir, src_dir, rec.frame_path.as_deref().expect("checked"))?;
                pairs.push((fp, rec));
            }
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
            let (frames, recs): (Vec<PathBuf>, Vec<LogRecord>) = pairs.into_iter().unzip();
            let aligned = recs[..frames.len() - 1].to_vec();
            raws.push(RawEpisode {
                id,
                frame_paths: frames,
                aligned_records: aligned,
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

    let all_subdirs = ep_subdirs.iter().all(|s| s.is_some());
    let no_subdirs = ep_subdirs.iter().all(|s| s.is_none());

    let flat_images = if no_subdirs {
        let flat_frames_dir = ["frames", "images"]
            .into_iter()
            .map(|sub| src_dir.join(sub))
            .find(|cand| crate::guard::check(cand).is_ok() && cand.is_dir());
        match flat_frames_dir {
            Some(d) => collect_image_files(&d)?,
            None => Vec::new(),
        }
    } else {
        Vec::new()
    };

    let total_rows: usize = order.iter().map(|k| groups[k].len()).sum();
    let total_rows_plus_one: usize = total_rows + order.len();
    let use_flat_exact = no_subdirs && !flat_images.is_empty() && flat_images.len() == total_rows;
    let use_flat_plus_one = no_subdirs && !flat_images.is_empty() && flat_images.len() == total_rows_plus_one;
    if !all_subdirs && !use_flat_exact && !use_flat_plus_one {
        return Err(DataError::Format(format!(
            "cannot resolve frame images consistently across episodes in {}",
            crate::paths::shown(src_dir)
        )));
    }

    let mut flat_cursor = 0usize;
    let mut raws = Vec::with_capacity(order.len());
    for (idx, (ep_key, sub_opt)) in order.into_iter().zip(ep_subdirs).enumerate() {
        let recs = groups.remove(&ep_key).expect("present");
        let id = sanitize_episode_id(&ep_key, idx);

        let frames = if let Some(sub) = sub_opt {
            collect_image_files(&sub)?
        } else if use_flat_exact {
            let end = flat_cursor + recs.len();
            let slice = flat_images[flat_cursor..end].to_vec();
            flat_cursor = end;
            slice
        } else {
            let end = flat_cursor + recs.len() + 1;
            let slice = flat_images[flat_cursor..end].to_vec();
            flat_cursor = end;
            slice
        };

        let aligned = align_records_to_frames(
            &recs,
            frames.len(),
            cfg.fps,
            &cfg.mapping,
            &format!("{} (episode {id})", crate::paths::shown(&log_path)),
        )?;
        raws.push(RawEpisode {
            id,
            frame_paths: frames,
            aligned_records: aligned,
            meta_json: None,
            dim_names: parsed.dim_names.clone(),
            has_rewards: parsed.has_rewards,
            has_dones: parsed.has_dones,
        });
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
