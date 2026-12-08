//! `folo world synth`: atomic synthetic world episode dataset generation in `packed` (`.fep`) or `frames` layout.

use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use folo_api::json;
use folo_data::world::{
    Action, DoneFlag, EnvConfig, FrameCodec, Policy, ScriptedPolicy, WORLD_FORMAT_VERSION,
    WORLD_MANIFEST_FILE, WorldManifest, WorldSplits, WorldStorage, WorldSynthConfig, WrittenWorldDataset,
    create_env, encode_frame, write_world_synth_claimed,
};
use folo_data::{DataError, Rng, mix_seed, unfinished::Claim};
use serde_json::json;

use crate::bench::{rt_err, usage_err};
use crate::cli::{WorldFormatArg, WorldSynthArgs, bounds};
use crate::output::{CliError, Out};

use super::{invalid_config, parse_size, validate_env_name, world_data_error};

pub(super) fn synth(args: WorldSynthArgs, out: Out) -> Result<(), CliError> {
    let env_name = validate_env_name(&args.env)?;
    if args.out.as_os_str().is_empty() {
        return Err(usage_err("--out directory path must not be empty")
            .hint("pass a target folder path, e.g. `folo world synth --env arena --out ./arena_ds`"));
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

    let codec = match args.format {
        WorldFormatArg::Packed => FrameCodec::RawRgb24,
        WorldFormatArg::Frames => FrameCodec::Png,
    };
    let cfg = WorldSynthConfig {
        environment: env_name.clone(),
        episodes: args.episodes,
        val_fraction: args.val_fraction,
        resolution,
        fps: 15.0,
        max_steps: args.steps,
        continuous: args.continuous.then_some(true),
        policy: args.policy.to_policy_kind(),
        codec,
        seed: args.seed,
        ..WorldSynthConfig::default()
    };
    cfg.validate().map_err(|e| world_data_error(e, &args.out))?;

    let t0 = Instant::now();
    let written = run_staged(&args.out, |claim| match args.format {
        WorldFormatArg::Packed => write_world_synth_claimed(&cfg, claim),
        WorldFormatArg::Frames => write_world_synth_frames(&cfg, claim),
    })?;
    let secs = t0.elapsed().as_secs_f64();

    let [ep_train, ep_val] = written.episodes;
    let [fr_train, fr_val] = written.frames;
    let format_str = match args.format {
        WorldFormatArg::Packed => "packed",
        WorldFormatArg::Frames => "frames",
    };
    out.record(&json!({
        "event": "done",
        "path": json::path(&written.root),
        "manifest_path": json::path(&written.manifest_path),
        "environment": env_name,
        "format": format_str,
        "codec": written.manifest.codec,
        "resolution": written.manifest.resolution,
        "fps": written.manifest.fps,
        "seed": cfg.seed,
        "action_space": written.manifest.action_space,
        "episodes": { "train": ep_train, "val": ep_val, "total": ep_train + ep_val },
        "frames": { "train": fr_train, "val": fr_val, "total": fr_train + fr_val },
        "shards": { "train": written.shards[0], "val": written.shards[1] },
        "seconds": secs,
    }));
    out.human(format!(
        "wrote {} {env_name} episodes ({ep_train} train / {ep_val} val, {} frames, {format_str}) to {} in {secs:.2}s",
        ep_train + ep_val,
        fr_train + fr_val,
        json::path(&written.root),
    ));
    out.human(format!("  manifest {}", json::path(&written.manifest_path)));
    out.human(json::cli_command("  next: folo world stats {dataset}", &[("dataset", &args.out)]));
    Ok(())
}

// ---- loose `frames` writer ---------------------------------------------------------------------------------------

struct FrameEpisode {
    id: String,
    frames_png: Vec<Vec<u8>>,
    actions: Vec<Action>,
    rewards: Vec<f32>,
    dones: Vec<DoneFlag>,
    meta_json: String,
}

fn generate_frame_episode(cfg: &WorldSynthConfig, ep_idx: usize) -> Result<FrameEpisode, DataError> {
    let ep_seed = mix_seed(&[cfg.seed, ep_idx as u64, 0xE915_0DE5]);
    let env_cfg = EnvConfig {
        resolution: cfg.resolution,
        fps: cfg.fps,
        max_steps: cfg.max_steps,
        continuous: cfg.continuous,
    };
    let mut env = create_env(&cfg.environment, env_cfg)?;
    let space = env.action_space();
    let mut policy = ScriptedPolicy::new(cfg.policy.clone());
    policy.reset();
    let mut rng = Rng::derive(&[ep_seed, 0xA1C7_1045]);

    let first = env.reset(ep_seed);
    let mut frames_png = Vec::with_capacity(cfg.max_steps as usize + 1);
    frames_png.push(encode_frame(&first.frame, FrameCodec::Png, 90)?);

    let mut actions = Vec::with_capacity(cfg.max_steps as usize);
    let mut rewards = Vec::with_capacity(cfg.max_steps as usize);
    let mut dones = Vec::with_capacity(cfg.max_steps as usize);

    let mut info = first.info;
    for _ in 0..cfg.max_steps {
        let act = policy.act(env.name(), &space, &info, &mut rng);
        let step = env.step(&act);
        frames_png.push(encode_frame(&step.frame, FrameCodec::Png, 90)?);
        actions.push(act);
        rewards.push(step.reward);
        dones.push(step.done);
        info = step.info;
        if step.done.is_done() {
            break;
        }
    }
    let meta_json = json!({
        "environment": cfg.environment,
        "seed": ep_seed,
        "final_score": info.score,
        "steps": rewards.len(),
    })
    .to_string();
    Ok(FrameEpisode {
        id: format!("{}-ep{ep_idx:06}", cfg.environment),
        frames_png,
        actions,
        rewards,
        dones,
        meta_json,
    })
}

fn write_world_synth_frames(cfg: &WorldSynthConfig, claim: Claim) -> Result<WrittenWorldDataset, DataError> {
    let env_cfg = EnvConfig {
        resolution: cfg.resolution,
        fps: cfg.fps,
        max_steps: cfg.max_steps,
        continuous: cfg.continuous,
    };
    let proto = create_env(&cfg.environment, env_cfg)?;
    let action_space = proto.action_space();
    let resolution = proto.resolution();
    let fps = proto.fps();

    let episodes: Vec<FrameEpisode> =
        (0..cfg.episodes).map(|i| generate_frame_episode(cfg, i)).collect::<Result<Vec<_>, _>>()?;

    let n_train = cfg.train_count();
    let mut splits = WorldSplits::default();
    let mut ep_counts = [0usize; 2];
    let mut frame_counts = [0usize; 2];

    for (si, (split_name, slice)) in
        [("train", &episodes[..n_train]), ("val", &episodes[n_train..])].into_iter().enumerate()
    {
        if slice.is_empty() {
            continue;
        }
        ep_counts[si] = slice.len();
        let rel_split = format!("episodes/{split_name}");
        if si == 0 {
            splits.train.push(rel_split.clone());
        } else {
            splits.val.push(rel_split.clone());
        }
        let split_dir = claim.dir().join(&rel_split);
        std::fs::create_dir_all(&split_dir).map_err(|e| data_io(&split_dir, e))?;

        for ep in slice {
            frame_counts[si] += ep.frames_png.len();
            let ep_dir = split_dir.join(&ep.id);
            let frames_dir = ep_dir.join("frames");
            std::fs::create_dir_all(&frames_dir).map_err(|e| data_io(&frames_dir, e))?;
            for (fi, bytes) in ep.frames_png.iter().enumerate() {
                let fp = frames_dir.join(format!("{fi:06}.png"));
                std::fs::write(&fp, bytes).map_err(|e| data_io(&fp, e))?;
            }
            let steps_path = ep_dir.join("steps.jsonl");
            let mut steps_file = std::fs::File::create(&steps_path).map_err(|e| data_io(&steps_path, e))?;
            for ((act, &rew), &done) in ep.actions.iter().zip(&ep.rewards).zip(&ep.dones) {
                let line = serde_json::to_string(&json!({ "action": act, "reward": rew, "done": done }))
                    .expect("step line serializes");
                writeln!(steps_file, "{line}").map_err(|e| data_io(&steps_path, e))?;
            }
            let meta_path = ep_dir.join("meta.json");
            std::fs::write(&meta_path, &ep.meta_json).map_err(|e| data_io(&meta_path, e))?;
        }
    }

    let manifest = WorldManifest {
        format_version: WORLD_FORMAT_VERSION,
        storage: WorldStorage::Frames,
        codec: FrameCodec::Png,
        fps,
        resolution,
        environment: Some(cfg.environment.clone()),
        seed: Some(cfg.seed),
        action_space,
        has_rewards: true,
        has_dones: true,
        splits,
    };
    let manifest_path = claim.dir().join(WORLD_MANIFEST_FILE);
    manifest.write_to(&manifest_path)?;
    let root = claim.dir().to_path_buf();
    claim.finish()?;

    Ok(WrittenWorldDataset {
        root,
        manifest_path,
        manifest,
        episodes: ep_counts,
        frames: frame_counts,
        shards: [0, 0],
    })
}

// ---- atomic sibling staging --------------------------------------------------------------------------------------

fn data_io(path: &Path, source: std::io::Error) -> DataError {
    DataError::Io { path: path.to_path_buf(), source }
}

pub(crate) fn ensure_empty_output(dir: &Path) -> Result<(), CliError> {
    let busy = if dir.is_dir() {
        std::fs::read_dir(dir).map(|mut rd| rd.next().is_some()).unwrap_or(true)
    } else {
        dir.exists() || std::fs::symlink_metadata(dir).is_ok()
    };
    if busy {
        return Err(output_exists(dir, dir.join(folo_data::unfinished::MARKER).exists()));
    }
    Ok(())
}

fn output_exists(dir: &Path, unfinished: bool) -> CliError {
    rt_err("output_exists", format!("{} exists and is not an empty folder", json::path(dir))).hint(
        if unfinished { folo_data::unfinished::HINT } else { "pick a new folder, or delete this one first" },
    )
}

struct WorldSynthStage {
    target: PathBuf,
    stage: PathBuf,
    created_parents: Vec<PathBuf>,
    published: bool,
}

impl WorldSynthStage {
    fn new(raw_target: &Path) -> Result<Self, CliError> {
        let parent = raw_target.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let name =
            raw_target.file_name().ok_or_else(|| usage_err("output directory path must name a folder"))?;
        let target = if raw_target.parent().is_some_and(|p| !p.as_os_str().is_empty()) {
            parent.join(name)
        } else {
            PathBuf::from(name)
        };
        let created_parents = create_parents_tracked(parent, &target)?;
        let target_name = name.to_string_lossy().to_lowercase();
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let stage = loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let candidate_name = format!(".folo-world-synth-{}-{n}.tmp", std::process::id());
            if candidate_name.to_lowercase() == target_name {
                continue;
            }
            let candidate = parent.join(&candidate_name);
            match std::fs::create_dir(&candidate) {
                Ok(()) => break candidate,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    remove_empty_parents(&created_parents);
                    return Err(world_data_error(DataError::Io { path: target.clone(), source: e }, &target));
                }
            }
        };
        Ok(Self { target, stage, created_parents, published: false })
    }

    fn publish(mut self) -> Result<PathBuf, CliError> {
        if std::fs::symlink_metadata(&self.target).is_ok() {
            return Err(output_exists(
                &self.target,
                self.target.join(folo_data::unfinished::MARKER).exists(),
            ));
        }
        let mut tries = 0;
        let res = loop {
            match crate::dataset::synth::rename_dir_noreplace(&self.stage, &self.target) {
                Ok(()) => break Ok(()),
                Err(e)
                    if tries < 10
                        && std::fs::symlink_metadata(&self.target).is_err()
                        && (e.kind() == std::io::ErrorKind::PermissionDenied
                            || (cfg!(windows) && e.raw_os_error() == Some(32))) =>
                {
                    tries += 1;
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(e) => break Err(e),
            }
        };
        match res {
            Ok(()) => {
                self.published = true;
                Ok(self.target.clone())
            }
            Err(e)
                if std::fs::symlink_metadata(&self.target).is_ok()
                    || matches!(
                        e.kind(),
                        std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::DirectoryNotEmpty
                    ) =>
            {
                Err(output_exists(&self.target, self.target.join(folo_data::unfinished::MARKER).exists()))
            }
            Err(e) => {
                Err(world_data_error(DataError::Io { path: self.target.clone(), source: e }, &self.target))
            }
        }
    }
}

impl Drop for WorldSynthStage {
    fn drop(&mut self) {
        if !self.published {
            let _ = std::fs::remove_dir_all(&self.stage);
            remove_empty_parents(&self.created_parents);
        }
    }
}

fn create_parents_tracked(parent: &Path, target: &Path) -> Result<Vec<PathBuf>, CliError> {
    if parent.is_dir() {
        return Ok(Vec::new());
    }
    let (mut missing, mut cur) = (Vec::new(), parent);
    while !cur.as_os_str().is_empty() && !cur.exists() {
        missing.push(cur.to_path_buf());
        match cur.parent() {
            Some(p) if p != cur => cur = p,
            _ => break,
        }
    }
    let mut created = Vec::new();
    for dir in missing.into_iter().rev() {
        match std::fs::create_dir(&dir) {
            Ok(()) => created.push(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && dir.is_dir() => {}
            Err(e) => {
                remove_empty_parents(&created);
                return Err(world_data_error(
                    DataError::Io { path: target.to_path_buf(), source: e },
                    target,
                ));
            }
        }
    }
    Ok(created)
}

fn remove_empty_parents(created: &[PathBuf]) {
    for dir in created.iter().rev() {
        let _ = std::fs::remove_dir(dir);
    }
}

struct CleanEmptyGuard {
    dir: PathBuf,
    finished: bool,
}

impl Drop for CleanEmptyGuard {
    fn drop(&mut self) {
        if !self.finished {
            for sub in ["shards", "episodes"] {
                let _ = std::fs::remove_dir_all(self.dir.join(sub));
            }
            for file in [WORLD_MANIFEST_FILE, folo_data::unfinished::MARKER] {
                let _ = std::fs::remove_file(self.dir.join(file));
            }
        }
    }
}

fn remap_stage_error(err: DataError, stage: &Path, target: &Path) -> DataError {
    match err {
        DataError::Io { path, source } => {
            let mapped = path.strip_prefix(stage).map(|rel| target.join(rel)).unwrap_or(path);
            DataError::Io { path: mapped, source }
        }
        other => other,
    }
}

pub(crate) fn run_staged(
    out_dir: &Path,
    writer: impl FnOnce(Claim) -> Result<WrittenWorldDataset, DataError>,
) -> Result<WrittenWorldDataset, CliError> {
    let can_stage = !out_dir.is_dir()
        && out_dir.file_name().is_some()
        && !matches!(
            out_dir.components().next_back(),
            Some(Component::CurDir | Component::ParentDir | Component::RootDir)
        );
    if can_stage {
        let stage = WorldSynthStage::new(out_dir)?;
        let stage_path = stage.stage.clone();
        let map_err = |e| world_data_error(remap_stage_error(e, &stage_path, out_dir), out_dir);
        let claim = folo_data::unfinished::claim(&stage_path).map_err(map_err)?;
        let mut written = writer(claim).map_err(map_err)?;
        let final_root = stage.publish()?;
        written.manifest_path = final_root.join(WORLD_MANIFEST_FILE);
        written.root = final_root;
        Ok(written)
    } else {
        // Acquire the directory claim BEFORE arming CleanEmptyGuard so a losing writer never
        // deletes another writer's marker or dataset files.
        let claim = folo_data::unfinished::claim(out_dir).map_err(|e| world_data_error(e, out_dir))?;
        let mut guard = CleanEmptyGuard { dir: out_dir.to_path_buf(), finished: false };
        let written = writer(claim).map_err(|e| world_data_error(e, out_dir))?;
        guard.finished = true;
        Ok(written)
    }
}
