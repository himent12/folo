//! Importer for standard RL/robotics episode exports (`episodes.jsonl`, Gymnasium/Atari/LeRobot layouts).

use crate::error::{DataError, Result};
use crate::world::import::align::align_records_to_frames;
use crate::world::import::log::{
    ActionLogMapping, LogRecord, RawAction, parse_action_log, parse_done_from_json_obj, parse_done_json,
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
use std::path::{Path, PathBuf};

fn resolve_rel_path(primary_base: &Path, fallback_base: &Path, rel: &str) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    let cand1 = primary_base.join(p);
    if cand1.exists() {
        return cand1;
    }
    let cand2 = fallback_base.join(p);
    if cand2.exists() {
        return cand2;
    }
    let cand3 = fallback_base.join("frames").join(p);
    if cand3.exists() {
        return cand3;
    }
    cand1
}

struct InlineStepsParsed {
    records: Vec<LogRecord>,
    dim_names: Option<Vec<String>>,
    has_rewards: bool,
    has_dones: bool,
    step_frames: Vec<Option<String>>,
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

    for (si, item) in steps.iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| DataError::Label {
            path: path.to_path_buf(),
            line: line_no,
            message: format!("steps[{si}] must be a JSON object"),
        })?;

        let (action, row_names) = if mapping.action_columns.len() > 1 {
            let mut vals = Vec::with_capacity(mapping.action_columns.len());
            for key in &mapping.action_columns {
                let v = obj.get(key).ok_or_else(|| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("steps[{si}] missing action key {key:?}"),
                })?;
                let f = v.as_f64().ok_or_else(|| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("steps[{si}].{key} must be numeric"),
                })? as f32;
                if !f.is_finite() {
                    return Err(DataError::Label {
                        path: path.to_path_buf(),
                        line: line_no,
                        message: format!("steps[{si}].{key} is non-finite"),
                    });
                }
                vals.push(f);
            }
            (RawAction::Vec(vals), Some(mapping.action_columns.clone()))
        } else {
            let key_opt = mapping.action_columns.first().map(|s| s.as_str());
            let mut found = None;
            if let Some(k) = key_opt {
                if let Some(v) = obj.get(k) {
                    found = Some((k, v));
                }
            } else {
                for cand in ["action", "act", "actions", "cmd", "command", "label"] {
                    if let Some(v) = obj.get(cand) {
                        found = Some((cand, v));
                        break;
                    }
                }
            }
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
        if dim_names.is_none() {
            dim_names = row_names;
        }

        let reward_key = mapping.reward_column.as_deref();
        let reward_val = reward_key
            .and_then(|k| obj.get(k))
            .or_else(|| obj.get("reward").or_else(|| obj.get("rew")).or_else(|| obj.get("r")));
        let reward = if let Some(rv) = reward_val
            && !rv.is_null()
        {
            has_rewards = true;
            let f = rv.as_f64().ok_or_else(|| DataError::Label {
                path: path.to_path_buf(),
                line: line_no,
                message: format!("steps[{si}] reward must be numeric"),
            })? as f32;
            if !f.is_finite() {
                return Err(DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("steps[{si}] reward is non-finite"),
                });
            }
            Some(f)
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

        let ts_val =
            mapping.timestamp_column.as_deref().and_then(|k| obj.get(k).map(|v| (k, v))).or_else(|| {
                ["timestamp", "time", "ts", "t", "timestamp_s", "timestamp_ms"]
                    .into_iter()
                    .find_map(|k| obj.get(k).map(|v| (k, v)))
            });
        let timestamp_s = if let Some((k, tv)) = ts_val
            && !tv.is_null()
        {
            let raw = tv.as_f64().ok_or_else(|| DataError::Label {
                path: path.to_path_buf(),
                line: line_no,
                message: format!("steps[{si}] timestamp must be numeric"),
            })?;
            if !raw.is_finite() {
                return Err(DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("steps[{si}] timestamp is non-finite"),
                });
            }
            Some(raw * mapping.timestamp_unit.scale_for(Some(k)))
        } else {
            None
        };

        let frame_str = mapping
            .frame_column
            .as_deref()
            .and_then(|k| obj.get(k))
            .or_else(|| {
                ["frame", "frame_path", "image", "image_path", "frame_file"]
                    .into_iter()
                    .find_map(|k| obj.get(k))
            })
            .and_then(|v| v.as_str().map(|s| s.to_string()));
        step_frames.push(frame_str.clone());

        records.push(LogRecord {
            action,
            reward,
            done,
            timestamp_s,
            episode_id: None,
            frame_path: frame_str,
        });
    }
    Ok(InlineStepsParsed { records, dim_names, has_rewards, has_dones, step_frames })
}

fn parse_episodes_jsonl_file(
    jsonl_path: &Path,
    root_dir: &Path,
    cfg: &WorldImportConfig,
) -> Result<Option<Vec<RawEpisode>>> {
    crate::guard::check(jsonl_path).map_err(|e| DataError::io(jsonl_path, e))?;
    let text = std::fs::read_to_string(jsonl_path).map_err(|e| DataError::io(jsonl_path, e))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let primary_base = jsonl_path.parent().unwrap_or(root_dir);

    let mut raws = Vec::new();
    let mut metadata_only = false;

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
            let ep_dir = resolve_rel_path(primary_base, root_dir, dir_str);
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

        let mut frame_paths: Option<Vec<PathBuf>> =
            if let Some(arr) = obj.get("frames").and_then(|v| v.as_array()) {
                let mut paths = Vec::with_capacity(arr.len());
                for (fi, item) in arr.iter().enumerate() {
                    let s = item.as_str().ok_or_else(|| DataError::Label {
                        path: jsonl_path.to_path_buf(),
                        line: line_no,
                        message: format!("frames[{fi}] must be a path string"),
                    })?;
                    paths.push(resolve_rel_path(primary_base, root_dir, s));
                }
                Some(paths)
            } else if let Some(fd) = obj.get("frames_dir").and_then(|v| v.as_str()) {
                let dir = resolve_rel_path(primary_base, root_dir, fd);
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
            let log_path = resolve_rel_path(primary_base, root_dir, log_str);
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

        if let Some(steps_arr) = obj.get("steps").and_then(|v| v.as_array()) {
            let InlineStepsParsed { records, dim_names, has_rewards, has_dones, step_frames } =
                parse_inline_step_objects(steps_arr, &cfg.mapping, jsonl_path, line_no)?;
            if frame_paths.is_none() && step_frames.iter().all(|f| f.is_some()) {
                let mut paths: Vec<PathBuf> = step_frames
                    .into_iter()
                    .map(|f| resolve_rel_path(primary_base, root_dir, f.as_deref().expect("checked")))
                    .collect();
                if let Some(last_next) = steps_arr
                    .last()
                    .and_then(|v| v.as_object())
                    .and_then(|o| o.get("next_frame").or_else(|| o.get("next_image")))
                    .and_then(|v| v.as_str())
                    .or_else(|| obj.get("last_frame").and_then(|v| v.as_str()))
                {
                    paths.push(resolve_rel_path(primary_base, root_dir, last_next));
                }
                frame_paths = Some(paths);
            }
            let frames = frame_paths.ok_or_else(|| DataError::Label {
                path: jsonl_path.to_path_buf(),
                line: line_no,
                message: "episode `steps` requires `frames`, `frames_dir`, or per-step `frame` paths".into(),
            })?;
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

        if let Some(actions_arr) = obj.get("actions").and_then(|v| v.as_array()) {
            let frames = frame_paths.ok_or_else(|| DataError::Label {
                path: jsonl_path.to_path_buf(),
                line: line_no,
                message: "episode `actions` requires `frames` or `frames_dir`".into(),
            })?;
            let rewards_arr = obj.get("rewards").and_then(|v| v.as_array());
            let dones_arr = obj.get("dones").and_then(|v| v.as_array());
            let term_arr = obj.get("terminated").and_then(|v| v.as_array());
            let trunc_arr = obj.get("truncated").and_then(|v| v.as_array());
            let ts_arr = obj.get("timestamps").and_then(|v| v.as_array());

            let has_rewards = rewards_arr.is_some();
            let has_dones = dones_arr.is_some() || term_arr.is_some() || trunc_arr.is_some();
            let mut dim_names: Option<Vec<String>> = None;
            let mut records = Vec::with_capacity(actions_arr.len());
            for (ai, aval) in actions_arr.iter().enumerate() {
                let (action, inferred_names) = parse_raw_action_json(aval).map_err(|m| DataError::Label {
                    path: jsonl_path.to_path_buf(),
                    line: line_no,
                    message: format!("actions[{ai}]: {m}"),
                })?;
                if dim_names.is_none() {
                    dim_names = inferred_names;
                }
                let reward = if let Some(ra) = rewards_arr {
                    let rv = ra.get(ai).ok_or_else(|| DataError::Label {
                        path: jsonl_path.to_path_buf(),
                        line: line_no,
                        message: format!("rewards array shorter than actions at index {ai}"),
                    })?;
                    let f = rv.as_f64().ok_or_else(|| DataError::Label {
                        path: jsonl_path.to_path_buf(),
                        line: line_no,
                        message: format!("rewards[{ai}] must be numeric"),
                    })? as f32;
                    if !f.is_finite() {
                        return Err(DataError::Label {
                            path: jsonl_path.to_path_buf(),
                            line: line_no,
                            message: format!("rewards[{ai}] is non-finite"),
                        });
                    }
                    Some(f)
                } else {
                    None
                };

                let done = if has_dones {
                    let mut flag = if let Some(da) = dones_arr {
                        let dv = da.get(ai).ok_or_else(|| DataError::Label {
                            path: jsonl_path.to_path_buf(),
                            line: line_no,
                            message: format!("dones array shorter than actions at index {ai}"),
                        })?;
                        parse_done_json(dv).map_err(|m| DataError::Label {
                            path: jsonl_path.to_path_buf(),
                            line: line_no,
                            message: format!("dones[{ai}]: {m}"),
                        })?
                    } else {
                        DoneFlag::Running
                    };
                    if let Some(ta) = term_arr
                        && ta.get(ai).and_then(|v| v.as_bool()).unwrap_or(false)
                    {
                        flag = DoneFlag::Terminated;
                    }
                    if flag == DoneFlag::Running
                        && let Some(tr) = trunc_arr
                        && tr.get(ai).and_then(|v| v.as_bool()).unwrap_or(false)
                    {
                        flag = DoneFlag::Truncated;
                    }
                    Some(flag)
                } else {
                    None
                };

                let timestamp_s = if let Some(ta) = ts_arr {
                    let tv = ta.get(ai).ok_or_else(|| DataError::Label {
                        path: jsonl_path.to_path_buf(),
                        line: line_no,
                        message: format!("timestamps array shorter than actions at index {ai}"),
                    })?;
                    let raw = tv.as_f64().ok_or_else(|| DataError::Label {
                        path: jsonl_path.to_path_buf(),
                        line: line_no,
                        message: format!("timestamps[{ai}] must be numeric"),
                    })?;
                    if !raw.is_finite() {
                        return Err(DataError::Label {
                            path: jsonl_path.to_path_buf(),
                            line: line_no,
                            message: format!("timestamps[{ai}] is non-finite"),
                        });
                    }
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

        metadata_only = true;
    }

    if raws.is_empty() && metadata_only {
        return Ok(None);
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
    let Some(log_path) = find_log_file(src_dir, cfg.log_file.as_deref())? else {
        return Ok(None);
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
        if !groups.contains_key(&ep_key) {
            order.push(ep_key.clone());
        }
        groups.entry(ep_key).or_default().push(rec);
    }

    let flat_frames_dir = if src_dir.join("frames").is_dir() {
        Some(src_dir.join("frames"))
    } else if src_dir.join("images").is_dir() {
        Some(src_dir.join("images"))
    } else {
        None
    };
    let flat_images = match &flat_frames_dir {
        Some(d) => collect_image_files(d)?,
        None => Vec::new(),
    };

    let total_rows: usize = order.iter().map(|k| groups[k].len()).sum();
    let total_rows_plus_one: usize = total_rows + order.len();
    let mut flat_cursor = 0usize;

    let mut raws = Vec::with_capacity(order.len());
    for (idx, ep_key) in order.into_iter().enumerate() {
        let recs = groups.remove(&ep_key).expect("present");
        let id = sanitize_episode_id(&ep_key, idx);

        let frames = if recs.iter().all(|r| r.frame_path.is_some()) {
            recs.iter()
                .map(|r| resolve_rel_path(src_dir, src_dir, r.frame_path.as_deref().expect("checked")))
                .collect::<Vec<_>>()
        } else if let Some(sub) = [
            src_dir.join("frames").join(&ep_key),
            src_dir.join("images").join(&ep_key),
            src_dir.join(&ep_key).join("frames"),
            src_dir.join(&ep_key),
        ]
        .into_iter()
        .find(|p| p.is_dir())
        {
            collect_image_files(&sub)?
        } else if !flat_images.is_empty() && flat_images.len() == total_rows {
            let end = flat_cursor + recs.len();
            let slice = flat_images[flat_cursor..end].to_vec();
            flat_cursor = end;
            slice
        } else if !flat_images.is_empty() && flat_images.len() == total_rows_plus_one {
            let end = flat_cursor + recs.len() + 1;
            let slice = flat_images[flat_cursor..end].to_vec();
            flat_cursor = end;
            slice
        } else {
            return Err(DataError::Format(format!(
                "cannot resolve frame images for episode {ep_key:?} in {}",
                crate::paths::shown(src_dir)
            )));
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
        let root_dir = src_path.parent().unwrap_or_else(|| Path::new("."));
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
        if cand.is_file()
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
