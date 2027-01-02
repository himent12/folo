//! `folo world`: built-in environments, synthetic episode datasets, stats/check, dataset prep
//! (`pack`, `split`, `import`), `WorldVae` (`vae`), training, evaluation, 4-axis benchmarks, rollouts,
//! export and weight inspection.

mod eval;
mod export;
pub(crate) mod plan;
mod prep;
pub(crate) mod rollout;
pub(crate) mod synth;
pub(crate) mod train;
pub(crate) mod vae;

use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use folo_api::{WorldActionSpace, WorldEnvInfo, WorldEnvList, json};
use folo_core::Device;
use folo_data::check::Severity;
use folo_data::world::{
    ALL_ENV_NAMES, Action, ActionSpace, ActionStats, ENV_NAMES, EnvConfig, EpisodeTransitions,
    LoadedWorldDataset, StepsAfterDone, WorldCheckKind, WorldCheckOptions, WorldDataset, WorldSplitStats,
    WorldStorage, check_world, compute_world_stats, create_env, open_world,
};
use folo_data::{DataError, Image, Split};
use folo_nn::io::{FoloFile, Namespace};
use folo_world::{
    FlowWorldModel, OdeSolver, TimeSchedule, WorldActionConfig, WorldError, WorldVae, WorldWeightsMeta,
    load_world_weights,
};
use serde_json::{Value, json};

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::bounds::{self, NumericBounds};
use crate::cli::{WorldCheckArgs, WorldCommand, WorldStatsArgs};
pub(crate) use crate::output::invalid_config;
use crate::output::{CliError, Out};
use crate::output_file::{invalid_weights_err, place_eval, require_model_exists};

/// Dispatches `folo world <subcommand>`.
pub fn run(cmd: WorldCommand, out: Out) -> Result<(), CliError> {
    match cmd {
        WorldCommand::Envs => envs(out),
        WorldCommand::Synth(a) => synth::synth(a, out),
        WorldCommand::Stats(a) => stats(a, out),
        WorldCommand::Check(a) => check(a, out),
        WorldCommand::Pack(a) => prep::pack(a, out),
        WorldCommand::Split(a) => prep::split(a, out),
        WorldCommand::Import(a) => prep::import(a, out),
        WorldCommand::Vae(a) => vae::run(a.command, out),
        WorldCommand::Train(a) => train::train(a, out),
        WorldCommand::Eval(a) => eval::eval(a, out),
        WorldCommand::Bench(a) => eval::bench(a, out),
        WorldCommand::Rollout(a) => rollout::rollout(a, out),
        WorldCommand::Plan(a) => plan::plan(a, out),
        WorldCommand::Export(a) => export::export(a, out),
        WorldCommand::Inspect(a) => export::inspect(a, out),
    }
}

// ---- envs --------------------------------------------------------------------------------------------------------

fn env_meta(id: &str) -> (&'static str, &'static str) {
    match id {
        "arena" => (
            "Arena",
            "2D physics arena with controllable player disc, elastic bouncing shapes, collectible golden stars and static obstacles.",
        ),
        "breakout" => (
            "Breakout",
            "Arcade brick-breaker with cyan paddle, swept circle-vs-AABB ball physics and a persistent 4x6 brick grid.",
        ),
        "drive" => (
            "Drive",
            "Top-down closed-track driving with steering, throttle, sequential checkpoint gates and a patrolling hazard.",
        ),
        "pong" => (
            "Pong",
            "2D arcade paddle rally against an AI opponent with spin/angle ball physics and score HUD.",
        ),
        "snake" => (
            "Snake",
            "Grid-based Snake with growing body segments, deterministic apple respawns and wall/self collision termination.",
        ),
        "shooter" => (
            "Shooter",
            "Top-down Space Shooter with a player starship, descending invader waves, laser bolts and lives/score HUD.",
        ),
        "pacman" => (
            "Pac-Man",
            "11x11 symmetric arcade maze with pellets, power pellets and two deterministic chasing/frightened ghosts.",
        ),
        "fps3d" => (
            "FPS 3D",
            "First-person DDA raycaster corridor arena with depth-fogged walls, 3D billboard enemies, projectiles and pickups.",
        ),
        "flight3d" => (
            "Flight 3D",
            "First-person 3D canyon trench-run flight game with banking horizon roll/pitch, glowing rings, pillars and blaster fire.",
        ),
        "racer3d" => (
            "Racer 3D",
            "Perspective 3D highway circuit racer with rolling elevation hills, rival cars, boost pads and high-speed crash termination.",
        ),
        _ => ("World", "Built-in deterministic world environment."),
    }
}

fn envs(out: Out) -> Result<(), CliError> {
    let mut infos = Vec::with_capacity(ALL_ENV_NAMES.len());
    for &id in &ALL_ENV_NAMES {
        let (name, description) = env_meta(id);
        let env = create_env(id, EnvConfig { resolution: [64, 64], max_steps: 32, ..EnvConfig::default() })
            .map_err(|e| rt_err("internal", format!("failed to construct built-in env `{id}`: {e}")))?;
        infos.push(WorldEnvInfo {
            id: id.to_string(),
            name: name.to_string(),
            description: description.to_string(),
            default_resolution: 64,
            fps: env.fps(),
            action_space: action_space_to_api(&env.action_space()),
            default_steps: 32,
        });
    }
    let list = WorldEnvList { envs: infos };
    out.record(&list);
    out.human(format!("{:<10} {:<8} {:>5} {:>5}  {}", "env", "size", "fps", "steps", "action space"));
    for info in &list.envs {
        let act = describe_api_action_space(&info.action_space);
        out.human(format!(
            "{:<10} {:<8} {:>5.1} {:>5}  {act}",
            info.id,
            format!("{}x{}", info.default_resolution, info.default_resolution),
            info.fps,
            info.default_steps
        ));
        out.human(format!("  {}", info.description));
    }
    Ok(())
}

// ---- stats -------------------------------------------------------------------------------------------------------

delegate_methods! {
    /// Canonical storage format name (`"packed"` or `"frames"`).
    pub(super) fn storage_str(s: WorldStorage) -> &'static str { match s { WorldStorage::Packed => "packed", WorldStorage::Frames => "frames" } }
}

fn stats(args: WorldStatsArgs, out: Out) -> Result<(), CliError> {
    let ds = open_world_dataset(&args.data)?;
    let st = compute_world_stats(&ds).map_err(|e| world_data_error(e, &args.data))?;
    let name = crate::engine::dataset_name(&args.data);
    let (m, storage) = (&ds.manifest, storage_str(ds.manifest.storage));
    out.record(&json!({
        "name": name, "path": json::path(&args.data), "root": json::path(&ds.root), "storage": storage,
        "codec": m.codec, "environment": m.environment, "resolution": m.resolution, "fps": m.fps,
        "has_rewards": m.has_rewards, "has_dones": m.has_dones, "action_space": m.action_space,
        "splits": { "train": ds.train.len(), "val": ds.val.len(), "test": ds.test.len() }, "stats": st,
    }));
    out.human(format!("{name}  ({storage}, {:?}, {})", m.codec, json::path(&ds.root)));
    out.human(format!(
        "episodes {} (train {} · val {} · test {})   frames {}   transitions {}   size {}",
        st.total_episodes,
        st.train.episodes,
        st.val.episodes,
        st.test.episodes,
        st.total_frames,
        st.total_transitions,
        format_bytes(st.total_bytes),
    ));
    out.human(format!(
        "frame    {}x{} @ {:.1} fps   rewards {}   dones {}   actions {}",
        m.resolution[0],
        m.resolution[1],
        m.fps,
        if m.has_rewards { "yes" } else { "no" },
        if m.has_dones { "yes" } else { "no" },
        describe_action_space(&m.action_space),
    ));
    for (label, split_st) in [("train", &st.train), ("val", &st.val), ("test", &st.test)] {
        if split_st.episodes == 0 {
            continue;
        }
        print_split_action_summary(label, split_st, &m.action_space, out);
    }
    Ok(())
}

fn print_split_action_summary(label: &str, st: &WorldSplitStats, space: &ActionSpace, out: Out) {
    out.human(format!(
        "\n{label} ({} episodes, {} frames, {} transitions):",
        st.episodes, st.frames, st.transitions
    ));
    match (&st.actions, space) {
        (ActionStats::Discrete { counts, normalized_entropy }, ActionSpace::Discrete { names }) => {
            let total: u64 = counts.iter().sum::<u64>().max(1);
            out.human(format!("  discrete entropy {:.3}", normalized_entropy));
            for (i, &c) in counts.iter().enumerate() {
                let name = names.get(i).map(String::as_str).unwrap_or("?");
                out.human(format!("  {i:>2}  {name:<12} {c:>8}  {:>5.1}%", 100.0 * c as f64 / total as f64));
            }
        }
        (ActionStats::Continuous { dims }, _) => {
            for d in dims {
                out.human(format!(
                    "  {:<12} min {:>6.3}  mean {:>6.3}  std {:>6.3}  max {:>6.3}",
                    d.name, d.min, d.mean, d.std, d.max
                ));
            }
        }
        _ => {}
    }
    if let Some(r) = &st.rewards {
        out.human(format!(
            "  rewards  count {}  min {:.3}  mean {:.3}  max {:.3}  sum {:.2}",
            r.count, r.min, r.mean, r.max, r.sum
        ));
    }
    if let Some(d) = &st.dones {
        out.human(format!(
            "  dones    running {}  terminated {}  truncated {}",
            d.running, d.terminated, d.truncated
        ));
    }
}

// ---- check -------------------------------------------------------------------------------------------------------

fn check(args: WorldCheckArgs, out: Out) -> Result<(), CliError> {
    bail_if!(
        !args.data.exists(),
        not_found_err("world_dataset_not_found", format!("{} does not exist", json::path(&args.data)),)
            .hint("pass a world dataset directory or `world.yaml` path")
    );
    let t0 = Instant::now();
    let opts = WorldCheckOptions {
        verify_frames: !args.headers_only,
        verify_digests: !args.skip_digests,
        ..Default::default()
    };
    let report = check_world(&args.data, &opts).map_err(|e| world_data_error(e, &args.data))?;
    let secs = t0.elapsed().as_secs_f64();
    let errors = report.error_count();
    let warnings = report.warning_count();
    let issues: Vec<Value> = report
        .issues
        .iter()
        .map(|i| {
            json!({
                "kind": i.kind, "severity": i.severity, "split": i.split, "episode_id": i.episode_id,
                "file": json::path(&i.file), "message": i.message, "fix": i.fix,
            })
        })
        .collect();
    out.record(&json!({
        "path": json::path(&args.data), "root": json::path(&report.root), "clean": report.is_clean(),
        "ok": !report.has_errors(), "episodes_checked": report.episodes_checked,
        "frames_checked": report.frames_checked, "transitions_checked": report.transitions_checked,
        "counts": { "error": errors, "warning": warnings, "total": report.issues.len() },
        "issues": issues, "seconds": secs,
    }));
    out.human(format!(
        "checked {} ({} episodes, {} frames, {} transitions) in {secs:.2}s: {errors} error(s), {warnings} warning(s)",
        json::path(&report.root),
        report.episodes_checked,
        report.frames_checked,
        report.transitions_checked,
    ));
    let (after_done, others): (Vec<_>, Vec<_>) =
        report.issues.iter().partition(|i| i.kind == WorldCheckKind::StepsAfterDone);
    for i in others {
        let sev = match i.severity {
            Severity::Error => "error",
            Severity::Warning => "warn",
            Severity::Info => "info",
        };
        let split = i.split.map(|s| format!("[{s}] ")).unwrap_or_default();
        out.human(format!("  {sev:<5} {split}{}: {}", json::path(&i.file), i.message));
    }
    print_steps_after_done(out, after_done.iter().map(|i| &i.message));
    if report.has_errors() {
        return Err(rt_err(
            "dataset_issues",
            format!("{} has {errors} error(s) and {warnings} warning(s)", json::path(&args.data)),
        )
        .hint("fix the errors listed above and re-run `folo world check`"));
    }
    Ok(())
}

/// The first three episodes, the number of the others, and the advice once: a big dataset can have thousands.
pub(super) fn print_steps_after_done(out: Out, mut episodes: impl ExactSizeIterator<Item = impl Display>) {
    if episodes.len() == 0 {
        return;
    }
    for text in episodes.by_ref().take(3) {
        out.human(format!("  warn  {text}"));
    }
    match episodes.len() {
        0 => {}
        1 => out.human("  warn  1 more episode goes on after done"),
        n => out.human(format!("  warn  {n} more episodes go on after done")),
    }
    out.human(format!("        Training mixes what comes before and after: {}.", StepsAfterDone::ADVICE));
}

// ---- shared helpers ----------------------------------------------------------------------------------------------

delegate_methods! {
    /// Validates a built-in world environment name and returns its canonical lowercase ID.
    pub(crate) fn validate_env_name(name: &str) -> Result<String, CliError> {
        let canonical = name.trim().to_ascii_lowercase();
        if ALL_ENV_NAMES.contains(&canonical.as_str()) { Ok(canonical) } else { Err(not_found_err("world_env_not_found", format!("unknown built-in world environment `{name}`")).hint(format!("available environments: {} (`folo world envs`)", ALL_ENV_NAMES.join(", ")))) }
    }
    /// Validates that `name` is part of the 4-axis world benchmark suite.
    pub(super) fn validate_bench_env_name(name: &str) -> Result<String, CliError> {
        let canonical = validate_env_name(name)?;
        if ENV_NAMES.contains(&canonical.as_str()) { Ok(canonical) } else { Err(invalid_config(format!("environment `{canonical}` is not part of the 4-axis benchmark suite (supported: {})", ENV_NAMES.join(", "))).hint(format!("use one of {} with `folo world bench`, or run `folo world eval --env {canonical}`", ENV_NAMES.join(", ")))) }
    }
    /// Formats a [`TimeSchedule`] into its CLI flag form.
    pub(super) fn format_schedule(schedule: TimeSchedule) -> String {
        match schedule { TimeSchedule::Uniform => "uniform".to_string(), TimeSchedule::Cosine => "cosine".to_string(), TimeSchedule::Shifted(s) => format!("shifted:{s}") }
    }
    /// Normalizes `-0.0` to `0.0`.
    #[inline] pub(super) fn normalize_zero(v: f32) -> f32 { if v == 0.0 { 0.0 } else { v } }
    /// Initializes and validates the compute device requested for a world command.
    pub(crate) fn resolve_world_device(command: &str, device_str: &str) -> Result<Device, CliError> {
        crate::engine::init_device(device_str);
        let device = folo_vision::train::resolve_device(device_str).map_err(|e| crate::engine::engine_error(command, e))?;
        folo_vision::train::can_place(device).map_err(|e| crate::engine::engine_error(command, e))?;
        Ok(device)
    }
    /// Canonical display string for a compute [`Device`].
    pub(crate) fn device_label(device: Device) -> String { match device { Device::Cpu => "cpu".to_string(), Device::Gpu(i) => format!("gpu:{i}") } }
    /// Opens a world dataset directory or manifest path.
    pub(crate) fn open_world_dataset(path: &Path) -> Result<LoadedWorldDataset, CliError> {
        bail_if!(!path.exists(), not_found_err("world_dataset_not_found", format!("{} does not exist", json::path(path))).hint("pass a world dataset folder or `world.yaml` path (generate one with `folo world synth`)"));
        open_world(path).map_err(|e| world_data_error(e, path))
    }
    /// Formats an error path with fallback when empty.
    pub(super) fn display_data_path(err_path: &Path, fallback: &Path) -> String {
        if !err_path.as_os_str().is_empty() { json::path(err_path) } else if !fallback.as_os_str().is_empty() { json::path(fallback) } else { "<unknown path>".into() }
    }
    /// Rejects an empty CLI path flag value.
    pub(crate) fn check_non_empty_path(flag: &str, path: &Path) -> Result<(), CliError> { usage_if!(path.as_os_str().is_empty(), "{flag} path must not be empty"); Ok(()) }
    /// Rejects an empty optional CLI path flag value.
    pub(crate) fn check_optional_path(flag: &str, path: Option<&Path>) -> Result<(), CliError> { path.map_or(Ok(()), |p| check_non_empty_path(flag, p)) }
    /// Checks an integer flag is at least 1.
    pub(crate) fn check_pos(flag: &str, v: impl Into<Option<u64>>) -> Result<(), CliError> { check_bound_u64(flag, v, bounds::POSITIVE_INT, "at least 1") }
    /// Checks an optional integer flag against [`NumericBounds`].
    pub(crate) fn check_bound_u64(flag: &str, v: impl Into<Option<u64>>, b: NumericBounds, desc: &str) -> Result<(), CliError> { let Some(v) = v.into() else { return Ok(()) }; invalid_if!(!b.contains_u64(v), "{flag} must be {desc}, got {v}"); Ok(()) }
    /// Checks an optional `f64` flag against [`NumericBounds`].
    pub(crate) fn check_bound_f64(flag: &str, v: impl Into<Option<f64>>, b: NumericBounds, desc: &str) -> Result<(), CliError> { let Some(v) = v.into() else { return Ok(()) }; invalid_if!(!b.contains_f64(v), "{flag} must be finite {desc}, got {v}"); Ok(()) }
    fn check_bound_f32(flag: &str, v: Option<f32>, b: NumericBounds, desc: &str) -> Result<(), CliError> { let Some(v) = v else { return Ok(()) }; invalid_if!(!b.contains_f64(f64::from(v)), "{flag} must be finite {desc}, got {v}"); Ok(()) }
    /// Checks an optional `f32` flag is in `0..=1`.
    pub(crate) fn check_unit_f32(flag: &str, v: impl Into<Option<f32>>) -> Result<(), CliError> { check_bound_f32(flag, v.into(), bounds::UNIT_INTERVAL, "in 0..=1") }
    /// Checks an optional `f32` flag is finite and non-negative.
    pub(crate) fn check_non_neg_f32(flag: &str, v: impl Into<Option<f32>>) -> Result<(), CliError> { check_bound_f32(flag, v.into(), bounds::NON_NEGATIVE_FLOAT, "and >= 0") }
    /// Probes a built-in environment's action space.
    pub(crate) fn probe_env_action_space(env_id: &str, resolution: [u32; 2], continuous: bool) -> Result<ActionSpace, CliError> {
        let cfg = EnvConfig { resolution, fps: 15.0, max_steps: 32, continuous: Some(continuous) };
        Ok(create_env(env_id, cfg).map_err(|e| invalid_config(e.to_string()))?.action_space())
    }
    /// Checks that a candidate action space matches a world checkpoint's saved action space.
    pub(super) fn check_action_space_compat(meta: &WorldWeightsMeta, candidate: &ActionSpace, source_label: &str) -> Result<(), CliError> {
        check_action_space_compat_raw(meta.action_space.as_ref(), &meta.model.action, candidate, source_label)
    }
    /// Loads an RGB image from disk for world inference.
    pub(crate) fn load_rgb_image(path: &Path) -> Result<Image, CliError> {
        bail_if!(!path.exists(), not_found_err("image_not_found", format!("{} does not exist", json::path(path))).hint("pass a readable `.png`, `.jpg`, `.jpeg`, `.bmp`, or `.webp` image path"));
        let rgb = image::open(path).map_err(|e| rt_err("image_decode_failed", format!("cannot decode image {}: {e}", json::path(path))))?.to_rgb8();
        Image::from_raw(rgb.width(), rgb.height(), rgb.into_raw()).map_err(|e| rt_err("image_decode_failed", format!("invalid RGB image {}: {e}", json::path(path))))
    }
    /// Extracts transition action `idx` from [`EpisodeTransitions`].
    pub(crate) fn extract_transition_action(space: &ActionSpace, trans: &EpisodeTransitions, idx: usize) -> Option<Action> {
        match space {
            ActionSpace::Discrete { .. } => trans.actions_discrete.get(idx).copied().map(Action::Discrete),
            ActionSpace::Continuous { dim, .. } => { let start = idx.checked_mul(*dim)?; trans.actions_continuous.get(start..start.checked_add(*dim)?).map(|s| Action::Continuous(s.to_vec())) }
        }
    }
    /// Open a training dataset and report an empty split with the calling command's recovery hint.
    pub(crate) fn open_training_dataset(data_path: &Path, hint: &str) -> Result<LoadedWorldDataset, CliError> {
        let loaded = open_world_dataset(data_path)?;
        bail_if!(loaded.train.is_empty(), rt_err("invalid_dataset", format!("{} has no training episodes", json::path(data_path))).hint(hint));
        Ok(loaded)
    }
    /// Creates `path`'s parent directory if non-empty.
    pub(crate) fn ensure_parent_dir(path: &Path) -> Result<(), CliError> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) { std::fs::create_dir_all(parent).map_err(|e| io_err(format!("cannot create {}: {e}", json::path(parent))))?; }
        Ok(())
    }
    /// Installs Ctrl+C and optional stop-file watchers returning a shared stop flag.
    pub(crate) fn watch_run_stop(dir: Option<&Path>, interrupt_msg: &'static str) -> Arc<AtomicBool> {
        let stop = Arc::new(AtomicBool::new(false));
        crate::train::watch_interrupt(stop.clone(), interrupt_msg);
        if let Some(d) = dir { crate::train::watch_stop_file(d, stop.clone()); }
        stop
    }
    /// Builds `{ last_path, best_path }` JSON for a training run directory.
    pub(crate) fn run_weights_json(dir: &Path, best_ok: bool) -> Value {
        let weights = dir.join("weights");
        let (last, best) = (weights.join("last.folo"), weights.join("best.folo"));
        json!({ "last_path": last.is_file().then(|| json::path(&last)), "best_path": (best_ok && best.is_file()).then(|| json::path(&best)) })
    }
    /// Counts non-excluded model parameters in a `.folo` file.
    pub(crate) fn count_model_params(file: &FoloFile, exclude: impl Fn(&str) -> bool) -> u64 {
        file.tensor_infos().iter().filter(|t| Namespace::of(&t.name) == Namespace::Model && !exclude(&t.name)).map(|t| t.shape.iter().fold(1u64, |acc, &d| acc.saturating_mul(d as u64))).sum()
    }
    /// Loads a [`FlowWorldModel`] from disk, moves it to `device`, and sets eval mode.
    pub(super) fn load_world_model(path: &Path, device: Device) -> Result<(FlowWorldModel, WorldWeightsMeta), CliError> {
        require_model_exists(path, true, "pass a `.folo` world weights or checkpoint file written by `folo world train` or `folo world export`")?;
        let (mut model, meta) = load_world_weights(path).map_err(|e| world_weights_error(path, e))?;
        place_eval(&mut model, device, |e| world_error("world", WorldError::Nn(e)))?;
        Ok((model, meta))
    }
    /// Formats a [`WorldError`] for a world checkpoint path.
    pub(super) fn world_weights_error(path: &Path, e: WorldError) -> CliError {
        world_file_error(path, e, "world", "pass a `.folo` file with `folo.task = \"world\"` produced by `folo world train` or `folo world export`")
    }
    /// Converts a dataset [`ActionSpace`] to its API wire type.
    pub(super) fn action_space_to_api(space: &ActionSpace) -> WorldActionSpace {
        match space {
            ActionSpace::Discrete { names } => WorldActionSpace::Discrete { names: names.clone() },
            ActionSpace::Continuous { dim, names, low, high } => WorldActionSpace::Continuous { dim: *dim as u32, names: names.clone(), low: low.clone(), high: high.clone() },
        }
    }
    /// Human-readable description of an [`ActionSpace`].
    pub(crate) fn describe_action_space(space: &ActionSpace) -> String { describe_api_action_space(&action_space_to_api(space)) }
}

pub(super) fn parse_schedule(spec: &str) -> Result<TimeSchedule, CliError> {
    const HINT: &str =
        "expected `uniform`, `cosine`, or `shifted:<S>` with finite S > 0 (e.g. `shifted:3.0`)";
    let lower = spec.trim().to_ascii_lowercase();
    match lower.as_str() {
        "uniform" => Ok(TimeSchedule::Uniform),
        "cosine" => Ok(TimeSchedule::Cosine),
        _ => {
            let Some(rest) = lower.strip_prefix("shifted:") else {
                return Err(invalid_config(format!("unknown --schedule `{spec}`")).hint(HINT));
            };
            let shift: f32 = rest.trim().parse().map_err(|_| {
                invalid_config(format!("--schedule `{spec}` has invalid shift `{rest}`")).hint(HINT)
            })?;
            let sched = TimeSchedule::Shifted(shift);
            sched.validate().map_err(|_| {
                invalid_config(format!("--schedule `{spec}` requires a finite shift > 0, got {shift}"))
                    .hint("pass a positive finite shift such as `--schedule shifted:3.0`")
            })?;
            Ok(sched)
        }
    }
}

pub(crate) fn parse_size(spec: &str, min: u32, max: u32, multiple_of: u32) -> Result<[u32; 2], CliError> {
    let s = spec.trim();
    let (w_str, h_str) = match s.split_once(['x', 'X']) {
        Some((w, h)) => (w.trim(), h.trim()),
        None => (s, s),
    };
    let parse_side = |part: &str| {
        part.parse::<u32>().map_err(|_| {
            usage_err(format!("--size `{spec}` must be square `N` or `WxH` (e.g. `64` or `128x64`)"))
        })
    };
    let (w, h) = (parse_side(w_str)?, parse_side(h_str)?);
    for (axis, v) in [("width", w), ("height", h)] {
        invalid_if!(!(min..=max).contains(&v), "--size {axis} must be in {min}..={max}, got {v} (`{spec}`)");
        invalid_if!(
            multiple_of > 1 && !v.is_multiple_of(multiple_of),
            "--size {axis} must be a multiple of {multiple_of}, got {v} (`{spec}`)"
        );
    }
    Ok([w, h])
}

pub(crate) fn world_data_error(e: DataError, path: &Path) -> CliError {
    use std::io::ErrorKind;
    match e {
        DataError::Io { path: err_path, source } if source.kind() == ErrorKind::NotFound => not_found_err(
            "world_dataset_not_found",
            format!("{} does not exist", display_data_path(&err_path, path)),
        )
        .hint("pass a world dataset folder or `world.yaml` path"),
        DataError::Io { path: err_path, source }
            if matches!(source.kind(), ErrorKind::AlreadyExists | ErrorKind::DirectoryNotEmpty) =>
        {
            rt_err(
                "output_exists",
                format!("{} exists and is not an empty folder", display_data_path(&err_path, path)),
            )
            .hint("pick a new folder, or delete this one first")
        }
        e @ DataError::Unfinished(_) => {
            rt_err("dataset_unfinished", e.to_string()).hint(folo_data::unfinished::HINT)
        }
        DataError::Format(m) if m.starts_with(folo_data::UNDETECTED) || m.starts_with("UNDETECTED:") => {
            rt_err("unknown_format", m)
                .hint("expected a world dataset folder containing `world.yaml` (`folo world synth`)")
        }
        DataError::Format(m) => rt_err("invalid_dataset", m),
        e @ DataError::Label { .. } => rt_err("invalid_dataset", e.to_string()),
        DataError::Config(m) => invalid_config(m),
        e => io_err(e.to_string()),
    }
}

pub(crate) fn resolve_default_action_space(
    saved: Option<&ActionSpace>,
    action: &WorldActionConfig,
) -> ActionSpace {
    if let Some(space) = saved {
        return space.clone();
    }
    match *action {
        WorldActionConfig::Discrete { num_actions } => {
            ActionSpace::Discrete { names: (0..num_actions).map(|i| format!("action_{i}")).collect() }
        }
        WorldActionConfig::Continuous { dim } => ActionSpace::Continuous {
            dim,
            names: (0..dim).map(|i| format!("dim_{i}")).collect(),
            low: vec![-1.0; dim],
            high: vec![1.0; dim],
        },
    }
}

pub(crate) fn check_action_space_compat_raw(
    expected: Option<&ActionSpace>,
    model_action: &WorldActionConfig,
    candidate: &ActionSpace,
    source_label: &str,
) -> Result<(), CliError> {
    if let Some(expected) = expected {
        invalid_if!(
            expected != candidate,
            "{source_label} action space ({}) does not match model action space ({})",
            describe_action_space(candidate),
            describe_action_space(expected),
        );
        return Ok(());
    }
    let cand_cfg = WorldActionConfig::from_action_space(candidate).map_err(|e| world_error("world", e))?;
    invalid_if!(
        cand_cfg != *model_action,
        "{source_label} action space {cand_cfg:?} does not match model {model_action:?}"
    );
    Ok(())
}

pub(super) fn load_vae_for_world_model(
    meta: &WorldWeightsMeta,
    model_path: &Path,
    vae_path: Option<&Path>,
    device: Device,
    verb: &str,
) -> Result<Option<WorldVae>, CliError> {
    match (meta.model.latent_space, vae_path) {
        (true, None) => Err(invalid_config(format!(
            "{} is a latent-space world model (latent_channels={}) and requires `--vae <PATH>`",
            json::path(model_path),
            meta.model.latent_channels,
        ))
        .hint("pass `--vae <PATH>` pointing to the matching `.folo` WorldVae weights")),
        (false, Some(_)) => Err(invalid_config(format!(
            "{} is a pixel-space world model and cannot be paired with `--vae`",
            json::path(model_path),
        ))
        .hint(format!("omit `--vae` when {verb} a pixel-space world model"))),
        (true, Some(p)) => Ok(Some(vae::load_world_vae_model(p, device)?.0)),
        (false, None) => Ok(None),
    }
}

pub(crate) fn list_frame_files(dir: &Path, empty_hint: &str) -> Result<Vec<PathBuf>, CliError> {
    bail_if!(
        !dir.exists(),
        not_found_err("path_not_found", format!("{} does not exist", json::path(dir)))
            .hint("pass a directory containing `.png` / `.jpg` frames for `--frames`")
    );
    bail_if!(
        !dir.is_dir(),
        invalid_config(format!("--frames {} is not a directory", json::path(dir)))
            .hint("pass a directory of image frames")
    );
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)
        .map_err(|e| io_err(format!("cannot read --frames {}: {e}", json::path(dir))))?
    {
        let p = entry.map_err(|e| io_err(format!("cannot list --frames {}: {e}", json::path(dir))))?.path();
        if p.is_file()
            && p.extension().and_then(|e| e.to_str()).is_some_and(|ext| {
                matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "bmp" | "webp")
            })
        {
            files.push(p);
        }
    }
    files.sort();
    bail_if!(
        files.is_empty(),
        rt_err(
            "invalid_dataset",
            format!(
                "--frames {} contains no supported image files (.png/.jpg/.jpeg/.bmp/.webp)",
                json::path(dir)
            ),
        )
        .hint(empty_hint)
    );
    Ok(files)
}

pub(crate) fn open_world_episode<'a>(
    loaded: &'a LoadedWorldDataset,
    data_path: &Path,
    split: Split,
    episode: Option<usize>,
) -> Result<(&'a dyn WorldDataset, usize), CliError> {
    let split_ds = loaded.split(split);
    bail_if!(
        split_ds.is_empty(),
        rt_err("invalid_dataset", format!("split `{split}` in {} has no episodes", json::path(data_path)),)
            .hint("pass `--split train` or generate a dataset with a non-empty validation split")
    );
    let ep_idx = episode.unwrap_or(0);
    bail_if!(
        ep_idx >= split_ds.len(),
        not_found_err(
            "world_episode_not_found",
            format!(
                "episode index {ep_idx} is out of range for split `{split}` (has {} episode(s))",
                split_ds.len()
            ),
        )
        .hint(format!("pass `--episode` in 0..{}", split_ds.len()))
    );
    Ok((split_ds, ep_idx))
}

pub(super) fn world_file_error(path: &Path, e: WorldError, kind: &str, hint: &str) -> CliError {
    match e {
        WorldError::Io(io) | WorldError::Nn(folo_nn::Error::Io { source: io, .. })
            if io.kind() == std::io::ErrorKind::NotFound =>
        {
            not_found_err("world_model_not_found", format!("{} does not exist", json::path(path)))
        }
        WorldError::Invalid(msg) => {
            invalid_weights_err(path, &format!("is not a valid {kind} `.folo` file ({msg})"), hint)
        }
        WorldError::Nn(nn_err) => {
            invalid_weights_err(path, &format!("is not a readable `.folo` weights file ({nn_err})"), hint)
        }
        other => world_error("world", other),
    }
}

pub(crate) fn world_error(command: &str, e: WorldError) -> CliError {
    let msg = folo_api::codes::cap(&e.to_string(), folo_api::codes::MAX_MESSAGE_CHARS);
    match e {
        WorldError::Invalid(_) => {
            invalid_config(msg).hint(format!("see `folo describe {command} --json` for accepted options"))
        }
        WorldError::Data(d) => world_data_error(d, Path::new("")),
        WorldError::Io(_) => io_err(msg),
        WorldError::Nn(nn) => crate::engine::engine_error(command, nn.into()),
        WorldError::Core(core) => crate::engine::engine_error(command, core.into()),
        WorldError::Stopped => rt_err("interrupted", msg),
    }
}

fn describe_api_action_space(space: &WorldActionSpace) -> String {
    match space {
        WorldActionSpace::Discrete { names } => format!("discrete({}) [{}]", names.len(), names.join(", ")),
        WorldActionSpace::Continuous { dim, names, .. } => {
            format!("continuous({dim}) [{}]", names.join(", "))
        }
        WorldActionSpace::Unknown => "unknown".into(),
    }
}

pub(crate) fn solver_name(solver: OdeSolver) -> &'static str {
    solver.to_api().as_str()
}

pub(crate) fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::ExitCode;

    #[test]
    fn env_meta_and_validation_cover_all_built_in_envs() {
        assert_eq!(ALL_ENV_NAMES.len(), 10);
        for &id in &ALL_ENV_NAMES {
            let (name, desc) = env_meta(id);
            assert!(name != "World" && desc != "Built-in deterministic world environment.", "{id}");
            assert_eq!(validate_env_name(id).unwrap(), id);
            assert_eq!(validate_env_name(&id.to_ascii_uppercase()).unwrap(), id);
        }
        let err = validate_env_name("does-not-exist").unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::NotFound, "world_env_not_found"));
    }

    #[test]
    fn validate_bench_env_name_separates_suite_other_and_unknown() {
        for &id in &ENV_NAMES {
            assert_eq!(validate_bench_env_name(id).unwrap(), id);
        }
        for id in ["pong", "snake", "fps3d", "racer3d"] {
            let err = validate_bench_env_name(id).unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "invalid_config"), "{id}");
        }
        let err = validate_bench_env_name("bogus").unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::NotFound, "world_env_not_found"));
    }

    #[test]
    fn parse_and_format_schedule_handles_valid_and_invalid_specs() {
        for (spec, want) in [
            ("uniform", TimeSchedule::Uniform),
            ("  COSINE ", TimeSchedule::Cosine),
            ("shifted:3.0", TimeSchedule::Shifted(3.0)),
            ("Shifted: 0.5", TimeSchedule::Shifted(0.5)),
        ] {
            assert_eq!(parse_schedule(spec).unwrap(), want);
        }
        for (sched, want) in [
            (TimeSchedule::Uniform, "uniform"),
            (TimeSchedule::Cosine, "cosine"),
            (TimeSchedule::Shifted(2.5), "shifted:2.5"),
        ] {
            assert_eq!(format_schedule(sched), want);
            assert_eq!(parse_schedule(want).unwrap(), sched);
        }
        for bad in [
            "",
            "shifted",
            "shifted:",
            "shifted:0",
            "shifted:-1.5",
            "shifted:nan",
            "shifted:inf",
            "logit-normal",
        ] {
            let err = parse_schedule(bad).unwrap_err();
            assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "invalid_config"), "{bad}");
        }
    }
}
