//! `folo world synth`: atomic synthetic world episode dataset generation in `packed` (`.fep`) or `frames` layout.

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use folo_api::json;
use folo_data::world::{
    Action, DoneFlag, EnvConfig, FrameCodec, Policy, ScriptedPolicy, WORLD_FORMAT_VERSION,
    WORLD_MANIFEST_FILE, WorldManifest, WorldSplits, WorldStorage, WorldSynthConfig, WrittenWorldDataset,
    create_env, encode_frame, write_world_synth_claimed,
};
use folo_data::{DataError, Rng, mix_seed, unfinished::Claim};
use serde_json::json;

use crate::cli::{WorldFormatArg, WorldPolicyArg, WorldSynthArgs};
use crate::dataset::synth::run_staged_dir;
use crate::output::{CliError, Out};

pub(crate) use crate::dataset::ensure_empty_output;

use super::{
    check_non_empty_path, check_pos, check_unit_f32, invalid_config, parse_size, probe_env_action_space,
    validate_env_name, world_data_error,
};

/// Shared validation & [`WorldSynthConfig`] construction for `folo world synth` and `folo omni synth`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_world_synth_config(
    env: &str,
    out_dir: &Path,
    episodes: usize,
    steps: u32,
    val_fraction: f32,
    size: &str,
    continuous: bool,
    policy: WorldPolicyArg,
    codec: FrameCodec,
    seed: u64,
    include_boxes: bool,
    out_hint: &str,
) -> Result<(String, WorldSynthConfig), CliError> {
    let env_name = validate_env_name(env)?;
    check_non_empty_path("--out directory", out_dir).map_err(|e| e.hint(out_hint))?;
    check_pos("--episodes", episodes as u64)?;
    check_pos("--steps", u64::from(steps))?;
    check_unit_f32("--val-fraction", val_fraction)?;
    let resolution = parse_size(size, 32, 1024, 1)?;
    if continuous && !probe_env_action_space(&env_name, [32, 32], true)?.is_continuous() {
        return Err(invalid_config(format!(
            "environment `{env_name}` only supports discrete actions and does not support `--continuous`"
        ))
        .hint(
            "omit `--continuous`, or use a continuous-capable environment (`arena`, `breakout`, `drive`, `pong`, `fps3d`, `flight3d`, `racer3d`)",
        ));
    }
    ensure_empty_output(out_dir)?;
    let cfg = WorldSynthConfig {
        environment: env_name.clone(),
        episodes,
        val_fraction,
        resolution,
        fps: 15.0,
        max_steps: steps,
        continuous: continuous.then_some(true),
        policy: policy.to_policy_kind(),
        codec,
        seed,
        include_boxes,
        ..WorldSynthConfig::default()
    };
    cfg.validate().map_err(|e| world_data_error(e, out_dir))?;
    Ok((env_name, cfg))
}

/// Build the completion event with the output paths, episode and frame counts, seed and duration.
pub(crate) fn synth_done_json(
    written: &WrittenWorldDataset,
    env_name: &str,
    format: &str,
    seed: u64,
    secs: f64,
) -> serde_json::Value {
    let ([ep_train, ep_val], [fr_train, fr_val]) = (written.episodes, written.frames);
    json!({
        "event": "done",
        "path": json::path(&written.root),
        "manifest_path": json::path(&written.manifest_path),
        "environment": env_name,
        "format": format,
        "codec": written.manifest.codec,
        "resolution": written.manifest.resolution,
        "fps": written.manifest.fps,
        "seed": seed,
        "action_space": written.manifest.action_space,
        "episodes": { "train": ep_train, "val": ep_val, "total": ep_train + ep_val },
        "frames": { "train": fr_train, "val": fr_val, "total": fr_train + fr_val },
        "shards": { "train": written.shards[0], "val": written.shards[1] },
        "seconds": secs,
    })
}

pub(super) fn synth(args: WorldSynthArgs, out: Out) -> Result<(), CliError> {
    let codec = match args.format {
        WorldFormatArg::Packed => FrameCodec::RawRgb24,
        WorldFormatArg::Frames => FrameCodec::Png,
    };
    let (env_name, cfg) = prepare_world_synth_config(
        &args.env,
        &args.out,
        args.episodes,
        args.steps,
        args.val_fraction,
        &args.size,
        args.continuous,
        args.policy,
        codec,
        args.seed,
        false,
        "pass a target folder path, e.g. `folo world synth --env arena --out ./arena_ds`",
    )?;

    let t0 = Instant::now();
    let written = run_staged(&args.out, |claim| match args.format {
        WorldFormatArg::Packed => write_world_synth_claimed(&cfg, claim),
        WorldFormatArg::Frames => write_world_synth_frames(&cfg, claim),
    })?;
    let secs = t0.elapsed().as_secs_f64();

    let ([ep_train, ep_val], [fr_train, fr_val]) = (written.episodes, written.frames);
    let format_str = match args.format {
        WorldFormatArg::Packed => "packed",
        WorldFormatArg::Frames => "frames",
    };
    out.record(&synth_done_json(&written, &env_name, format_str, cfg.seed, secs));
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

fn synth_env_config(cfg: &WorldSynthConfig) -> EnvConfig {
    EnvConfig {
        resolution: cfg.resolution,
        fps: cfg.fps,
        max_steps: cfg.max_steps,
        continuous: cfg.continuous,
    }
}

fn generate_frame_episode(cfg: &WorldSynthConfig, ep_idx: usize) -> Result<FrameEpisode, DataError> {
    let ep_seed = mix_seed(&[cfg.seed, ep_idx as u64, 0xE915_0DE5]);
    let mut env = create_env(&cfg.environment, synth_env_config(cfg))?;
    let space = env.action_space();
    let mut policy = ScriptedPolicy::new(cfg.policy.clone());
    policy.reset();
    let mut rng = Rng::derive(&[ep_seed, 0xA1C7_1045]);

    let first = env.reset(ep_seed);
    let mut frames_png = Vec::with_capacity(cfg.max_steps as usize + 1);
    frames_png.push(encode_frame(&first.frame, FrameCodec::Png, 90)?);

    let (mut actions, mut rewards, mut dones) = (
        Vec::with_capacity(cfg.max_steps as usize),
        Vec::with_capacity(cfg.max_steps as usize),
        Vec::with_capacity(cfg.max_steps as usize),
    );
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
    let proto = create_env(&cfg.environment, synth_env_config(cfg))?;
    let (action_space, resolution, fps) = (proto.action_space(), proto.resolution(), proto.fps());
    let episodes: Vec<FrameEpisode> =
        (0..cfg.episodes).map(|i| generate_frame_episode(cfg, i)).collect::<Result<Vec<_>, _>>()?;

    let n_train = cfg.train_count();
    let mut splits = WorldSplits::default();
    let (mut ep_counts, mut frame_counts) = ([0usize; 2], [0usize; 2]);
    let data_io = |p: &Path, source| DataError::Io { path: p.to_path_buf(), source };

    for (si, (split_name, slice)) in
        [("train", &episodes[..n_train]), ("val", &episodes[n_train..])].into_iter().enumerate()
    {
        if slice.is_empty() {
            continue;
        }
        ep_counts[si] = slice.len();
        let rel_split = format!("episodes/{split_name}");
        if si == 0 {
            splits.train.push(rel_split.clone())
        } else {
            splits.val.push(rel_split.clone())
        };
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

pub(crate) fn run_staged(
    out_dir: &Path,
    writer: impl FnOnce(Claim) -> Result<WrittenWorldDataset, DataError>,
) -> Result<WrittenWorldDataset, CliError> {
    let (mut written, staged) = run_staged_dir(
        out_dir,
        ".folo-world-synth",
        &["shards", "episodes"],
        &[WORLD_MANIFEST_FILE],
        world_data_error,
        writer,
    )?;
    if let Some(final_root) = staged {
        written.manifest_path = final_root.join(WORLD_MANIFEST_FILE);
        written.root = final_root;
    }
    Ok(written)
}
