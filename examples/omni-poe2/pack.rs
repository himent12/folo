//! Stage 1 (`pack`): pack real PoE2 extracted frames + GPU-labeled `WorldBoxSidecar` boxes +
//! HUD Life/Mana + optical-flow actions into `.fep` world shards, OR synthesize a deterministic
//! `poe2_boss_arena` dataset via `--from-sim` with zero external downloads.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_data::world::boxes::{FrameBox, WorldBoxSidecar, load_world_boxes, save_world_boxes};
use folo_data::world::{
    DoneFlag, Environment, EpisodeWrite, FepHeader, FepWriter, FrameCodec, WORLD_FORMAT_VERSION,
    WORLD_MANIFEST_FILE, WorldManifest, WorldSplits, WorldStorage, encode_frame,
};
use folo_data::{Image, Rng, mix_seed};

use crate::sim::{Poe2BossArenaEnv, mixed_training_action};
use crate::{
    ACTION_NAMES, CLASS_NAMES, ClipMeta, DatasetMetaJson, FPS, IMG_SIZE, NUM_ACTIONS, NUM_CLASSES,
    action_space, has_flag, parse_arg, parse_arg_str, tactical_threat_risk, validate_known_flags,
    validate_subdir_name, work_dir_from_args,
};

fn load_rgb_image(path: &Path) -> Result<Image, Box<dyn std::error::Error>> {
    let rgb = image::open(path)?.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(Image::from_raw(w, h, rgb.into_raw())?)
}

fn replace_dir_atomically(staging: &Path, dst: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let name = dst.file_name().ok_or_else(|| {
        format!("cannot replace directory `{}` atomically: missing final path component", dst.display())
    })?;
    let backup = dst.with_file_name(format!("{}.bak", name.to_string_lossy()));
    if backup.exists() {
        fs::remove_dir_all(&backup)?;
    }
    let had_existing = dst.exists();
    if had_existing {
        fs::rename(dst, &backup)?;
    }
    if let Err(err) = fs::rename(staging, dst) {
        if had_existing && backup.exists() {
            let _ = fs::rename(&backup, dst);
        }
        return Err(err.into());
    }
    if had_existing && backup.exists() {
        fs::remove_dir_all(&backup)?;
    }
    Ok(())
}

fn sanitize_frame_box(b: FrameBox) -> Option<FrameBox> {
    if (b.class_id as usize) >= NUM_CLASSES {
        return None;
    }
    if !b.cx.is_finite() || !b.cy.is_finite() || !b.w.is_finite() || !b.h.is_finite() {
        return None;
    }
    if b.w <= 0.0 || b.h <= 0.0 {
        return None;
    }
    let x1 = (b.cx - 0.5 * b.w).clamp(0.0, 1.0);
    let y1 = (b.cy - 0.5 * b.h).clamp(0.0, 1.0);
    let x2 = (b.cx + 0.5 * b.w).clamp(0.0, 1.0);
    let y2 = (b.cy + 0.5 * b.h).clamp(0.0, 1.0);
    if !(x2 > x1 && y2 > y1) {
        return None;
    }
    let w = x2 - x1;
    let h = y2 - y1;
    let cx = 0.5 * (x1 + x2);
    let cy = 0.5 * (y1 + y2);
    if !cx.is_finite() || !cy.is_finite() || !w.is_finite() || !h.is_finite() {
        return None;
    }
    Some(FrameBox { class_id: b.class_id, cx, cy, w, h })
}

fn validate_boxes_sidecar(
    split_name: &str,
    sidecar: &WorldBoxSidecar,
) -> Result<(), Box<dyn std::error::Error>> {
    let expected: Vec<&str> = CLASS_NAMES.to_vec();
    let actual: Vec<&str> = sidecar.classes.iter().map(String::as_str).collect();
    if actual != expected {
        return Err(format!(
            "{split_name}_boxes.json classes mismatch: expected {expected:?}, got {actual:?}"
        )
        .into());
    }
    Ok(())
}

fn validate_sim_pack_args(
    train_eps: usize,
    val_eps: usize,
    sim_steps: u32,
    sim_size: u32,
    eps_random: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    if train_eps == 0 {
        return Err("--sim-train-eps must be >= 1".into());
    }
    if val_eps == 0 {
        return Err("--sim-val-eps must be >= 1".into());
    }
    if sim_steps == 0 {
        return Err("--sim-steps must be >= 1".into());
    }
    if sim_size < 32 || !sim_size.is_multiple_of(32) {
        return Err(format!("--sim-size must be >= 32 and divisible by 32 (got {sim_size})").into());
    }
    if !eps_random.is_finite() || !(0.0..=1.0).contains(&eps_random) {
        return Err(format!("--sim-eps-random must be finite and in [0.0, 1.0] (got {eps_random})").into());
    }
    Ok(())
}

fn validate_real_clips(
    split_name: &str,
    clips: &[ClipMeta],
    root: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    if clips.is_empty() {
        return Err(format!("split `{split_name}` contains zero clips in dataset_meta.json").into());
    }
    for clip in clips {
        if clip.num_frames < 2 {
            return Err(
                format!("clip `{}` has num_frames={} (need >= 2)", clip.clip_id, clip.num_frames).into()
            );
        }
        let steps = clip.num_frames - 1;
        if clip.actions.len() < steps
            || clip.hp_pct.len() < clip.num_frames
            || clip.mana_pct.len() < clip.num_frames
        {
            return Err(format!(
                "clip `{}` missing actions/hp_pct/mana_pct (frames={}, actions={}, hp={}, mana={})",
                clip.clip_id,
                clip.num_frames,
                clip.actions.len(),
                clip.hp_pct.len(),
                clip.mana_pct.len()
            )
            .into());
        }
        for (t, &act) in clip.actions[..steps].iter().enumerate() {
            if act >= NUM_ACTIONS as u32 {
                return Err(format!(
                    "clip `{}` has out-of-range action {act} at step {t} (expected 0..{})",
                    clip.clip_id,
                    NUM_ACTIONS - 1
                )
                .into());
            }
        }
        for f in 0..clip.num_frames {
            if !clip.hp_pct[f].is_finite() || !clip.mana_pct[f].is_finite() {
                return Err(format!(
                    "clip `{}` has non-finite hp_pct/mana_pct at frame {f} (hp={}, mana={})",
                    clip.clip_id, clip.hp_pct[f], clip.mana_pct[f]
                )
                .into());
            }
        }
        let dir_192 = root.join("frames_192").join(&clip.split).join(&clip.clip_id);
        for f in 0..clip.num_frames {
            let p = dir_192.join(format!("f{f:03}.png"));
            if !p.exists() {
                return Err(format!("missing 192px frame `{}`", p.display()).into());
            }
            let (w, h) = image::image_dimensions(&p)?;
            if w != IMG_SIZE || h != IMG_SIZE {
                return Err(format!(
                    "frame `{}` has resolution {w}x{h} (expected {IMG_SIZE}x{IMG_SIZE})",
                    p.display()
                )
                .into());
            }
        }
    }
    Ok(())
}

struct PackSplitStats {
    frames: usize,
    cls_counts: [usize; NUM_CLASSES],
    act_counts: [usize; NUM_ACTIONS],
    mean_reward: f64,
    terminals: usize,
}

#[allow(clippy::too_many_arguments)]
fn compute_poe2_step_reward(
    act: u32,
    hp_cur: f32,
    hp_next: f32,
    mana_cur: f32,
    mana_next: f32,
    risk_cur: f32,
    risk_next: f32,
    enemy_count_cur: usize,
    enemy_count_next: usize,
) -> Result<(f32, bool), Box<dyn std::error::Error>> {
    if !hp_cur.is_finite()
        || !hp_next.is_finite()
        || !mana_cur.is_finite()
        || !mana_next.is_finite()
        || !risk_cur.is_finite()
        || !risk_next.is_finite()
    {
        return Err(format!(
            "non-finite reward input (hp={hp_cur}->{hp_next}, mana={mana_cur}->{mana_next}, risk={risk_cur}->{risk_next})"
        )
        .into());
    }
    let hp_delta = hp_next - hp_cur;
    let mana_delta = mana_next - mana_cur;
    let risk_delta = risk_next - risk_cur;

    let mut r = 0.06f32; // small baseline combat survival
    // Damage taken penalty vs flask/recovery reward.
    if hp_delta < -0.02 {
        r += 3.2 * hp_delta;
    } else if hp_delta > 0.04 {
        r += 1.4 * hp_delta;
    }
    // Dodging / kiting out of danger zone rewards proactive survival.
    if risk_cur > 0.45 && risk_delta < -0.15 {
        r += 0.35 * (-risk_delta).min(1.0);
    }
    // Lingering inside active AoE/projectile threat penalizes greed.
    r -= 0.32 * risk_next;
    // Reward clutch Dodge Roll when under threat, and Skill Burst / attack pressure.
    if act == 5 && risk_cur > 0.40 {
        r += 0.25;
    }
    if act == 6 && mana_delta < -0.02 && enemy_count_cur > 0 {
        r += 0.20;
    }
    if act == 7 && hp_cur < 0.65 && hp_delta > 0.02 {
        r += 0.28;
    }
    if enemy_count_next < enemy_count_cur {
        r += 0.25 * (enemy_count_cur - enemy_count_next).min(3) as f32;
    }

    let died = hp_next < 0.05 || (hp_cur > 0.15 && hp_delta < -0.45);
    if died {
        r -= 2.0;
    }
    if !r.is_finite() {
        return Err(format!("computed non-finite step reward `{r}`").into());
    }
    let clamped = r.clamp(-2.5, 1.5);
    if !clamped.is_finite() {
        return Err(format!("clamped step reward is non-finite `{clamped}`").into());
    }
    Ok((clamped, died))
}

fn pack_real_split(
    split_name: &str,
    clips: &[ClipMeta],
    boxes_sidecar: &WorldBoxSidecar,
    root: &Path,
    staging: &Path,
    splits: &mut WorldSplits,
) -> Result<PackSplitStats, Box<dyn std::error::Error>> {
    validate_boxes_sidecar(split_name, boxes_sidecar)?;
    let shards_dir = staging.join("shards");
    fs::create_dir_all(&shards_dir)?;
    let rel = format!("shards/{split_name}-0000.fep");
    if split_name == "train" {
        splits.train.push(rel.clone());
    } else {
        splits.val.push(rel.clone());
    }
    let header = FepHeader {
        version: 1,
        has_rewards: true,
        has_dones: true,
        continuous_actions: false,
        codec: FrameCodec::RawRgb24,
        action_dim: NUM_ACTIONS as u32,
        width: IMG_SIZE,
        height: IMG_SIZE,
        fps: FPS as f32,
        episode_count: 0,
        index_offset: 64,
        payload_hash: 0,
    };
    let mut writer = FepWriter::create(&staging.join(&rel), header)?;
    let mut out_boxes: BTreeMap<String, Vec<Vec<FrameBox>>> = BTreeMap::new();
    let mut cls_counts = [0usize; NUM_CLASSES];
    let mut act_counts = [0usize; NUM_ACTIONS];
    let mut total_frames = 0usize;
    let mut reward_sum = 0.0f64;
    let mut terminals = 0usize;

    for (ci, clip) in clips.iter().enumerate() {
        let dir_192 = root.join("frames_192").join(&clip.split).join(&clip.clip_id);
        let n = clip.num_frames;
        let ep_boxes_src = boxes_sidecar
            .episodes
            .get(&clip.clip_id)
            .ok_or_else(|| format!("missing boxes for `{}` in {split_name}_boxes.json", clip.clip_id))?;
        if ep_boxes_src.len() < n {
            return Err(format!(
                "clip `{}` has only {} box frames in sidecar (expected {n})",
                clip.clip_id,
                ep_boxes_src.len()
            )
            .into());
        }

        let mut encoded_frames = Vec::with_capacity(n);
        let mut ep_boxes = Vec::with_capacity(n);
        let mut ep_risks = Vec::with_capacity(n);
        let mut ep_enemies = Vec::with_capacity(n);

        for f in 0..n {
            let frame_path = dir_192.join(format!("f{f:03}.png"));
            let img = load_rgb_image(&frame_path)?;
            if img.width != IMG_SIZE || img.height != IMG_SIZE {
                return Err(format!(
                    "frame `{}` has resolution {}x{} (expected {IMG_SIZE}x{IMG_SIZE})",
                    frame_path.display(),
                    img.width,
                    img.height
                )
                .into());
            }
            let fboxes: Vec<FrameBox> =
                ep_boxes_src[f].iter().copied().filter_map(sanitize_frame_box).collect();
            let mut n_enemies = 0usize;
            for b in &fboxes {
                cls_counts[b.class_id as usize] += 1;
                if b.class_id == 1 {
                    n_enemies += 1;
                }
            }
            let tuples: Vec<(u32, f32, f32, f32, f32)> =
                fboxes.iter().map(|b| (b.class_id, b.cx, b.cy, b.w, b.h)).collect();
            ep_risks.push(tactical_threat_risk(&tuples, clip.hp_pct[f]));
            ep_enemies.push(n_enemies);
            ep_boxes.push(fboxes);
            encoded_frames.push(encode_frame(&img, FrameCodec::RawRgb24, 90)?);
        }

        let steps = n - 1;
        let mut actions_discrete = Vec::with_capacity(steps);
        let mut rewards = Vec::with_capacity(steps);
        let mut dones = Vec::with_capacity(steps);

        for t in 0..steps {
            let act = clip.actions[t];
            if act >= NUM_ACTIONS as u32 {
                return Err(format!(
                    "clip `{}` has out-of-range action {act} at step {t} (expected 0..{})",
                    clip.clip_id,
                    NUM_ACTIONS - 1
                )
                .into());
            }
            act_counts[act as usize] += 1;
            let (r, died) = compute_poe2_step_reward(
                act,
                clip.hp_pct[t],
                clip.hp_pct[t + 1],
                clip.mana_pct[t],
                clip.mana_pct[t + 1],
                ep_risks[t],
                ep_risks[t + 1],
                ep_enemies[t],
                ep_enemies[t + 1],
            )?;
            if !r.is_finite() {
                return Err(
                    format!("clip `{}` step {t} produced non-finite reward `{r}`", clip.clip_id).into()
                );
            }
            if died {
                terminals += 1;
            }
            let done_flag = if died {
                DoneFlag::Terminated
            } else if t + 1 == steps {
                DoneFlag::Truncated
            } else {
                DoneFlag::Running
            };
            actions_discrete.push(act);
            rewards.push(r);
            dones.push(done_flag);
            reward_sum += f64::from(r);
        }

        writer.write_episode(&EpisodeWrite {
            id: &clip.clip_id,
            width: IMG_SIZE,
            height: IMG_SIZE,
            frames: &encoded_frames,
            actions_discrete: &actions_discrete,
            actions_continuous: &[],
            rewards: Some(&rewards),
            dones: Some(&dones),
            meta_json: None,
        })?;
        out_boxes.insert(clip.clip_id.clone(), ep_boxes);
        total_frames += n;
        if (ci + 1) % 60 == 0 || ci + 1 == clips.len() {
            println!("  [{split_name}] packed {}/{} clips ({total_frames} frames)", ci + 1, clips.len());
        }
    }

    writer.finish()?;
    let sidecar = WorldBoxSidecar {
        classes: CLASS_NAMES.iter().map(|s| (*s).to_string()).collect(),
        episodes: out_boxes,
    };
    save_world_boxes(staging, split_name, &sidecar)?;
    let steps_tot = clips.iter().map(|c| c.num_frames.saturating_sub(1)).sum::<usize>().max(1);
    Ok(PackSplitStats {
        frames: total_frames,
        cls_counts,
        act_counts,
        mean_reward: reward_sum / steps_tot as f64,
        terminals,
    })
}

#[allow(clippy::too_many_arguments)]
fn pack_sim_split(
    split_name: &str,
    num_episodes: usize,
    episode_steps: u32,
    size: u32,
    seed_base: u64,
    eps_random: f32,
    staging: &Path,
    splits: &mut WorldSplits,
) -> Result<(PackSplitStats, Vec<ClipMeta>), Box<dyn std::error::Error>> {
    let shards_dir = staging.join("shards");
    fs::create_dir_all(&shards_dir)?;
    let rel = format!("shards/{split_name}-0000.fep");
    if split_name == "train" {
        splits.train.push(rel.clone());
    } else {
        splits.val.push(rel.clone());
    }
    let header = FepHeader {
        version: 1,
        has_rewards: true,
        has_dones: true,
        continuous_actions: false,
        codec: FrameCodec::RawRgb24,
        action_dim: NUM_ACTIONS as u32,
        width: size,
        height: size,
        fps: FPS as f32,
        episode_count: 0,
        index_offset: 64,
        payload_hash: 0,
    };
    let mut writer = FepWriter::create(&staging.join(&rel), header)?;
    let mut out_boxes: BTreeMap<String, Vec<Vec<FrameBox>>> = BTreeMap::new();
    let mut metas = Vec::with_capacity(num_episodes);
    let mut cls_counts = [0usize; NUM_CLASSES];
    let mut act_counts = [0usize; NUM_ACTIONS];
    let mut total_frames = 0usize;
    let mut reward_sum = 0.0f64;
    let mut steps_tot = 0usize;
    let mut terminals = 0usize;

    let mut env = Poe2BossArenaEnv::new(Poe2BossArenaEnv::default_config(size, episode_steps));
    for ei in 0..num_episodes {
        let ep_id = format!("{split_name}_sim_{ei:03}");
        let ep_seed = mix_seed(&[seed_base, ei as u64, 0x504F_4532]);
        let mut pol_rng = Rng::derive(&[ep_seed, 0xA1B2_C3D4]);
        let init = env.reset(ep_seed);

        let mut encoded_frames = Vec::with_capacity(episode_steps as usize + 1);
        let mut ep_boxes = Vec::with_capacity(episode_steps as usize + 1);
        let mut actions_discrete = Vec::with_capacity(episode_steps as usize);
        let mut rewards = Vec::with_capacity(episode_steps as usize);
        let mut dones = Vec::with_capacity(episode_steps as usize);
        let mut hp_pct = Vec::with_capacity(episode_steps as usize + 1);
        let mut mana_pct = Vec::with_capacity(episode_steps as usize + 1);

        let b0 = env.render_boxes();
        for b in &b0 {
            cls_counts[b.class_id as usize] += 1;
        }
        encoded_frames.push(encode_frame(&init.frame, FrameCodec::RawRgb24, 90)?);
        ep_boxes.push(b0);
        hp_pct.push(env.hero_hp());
        mana_pct.push(env.hero_mana());

        for _ in 0..episode_steps {
            let act = mixed_training_action(&env, &mut pol_rng, eps_random);
            let a_id = act.as_discrete().unwrap_or(0);
            let out = env.step(&act);
            if !out.reward.is_finite() {
                return Err(
                    format!("sim episode `{ep_id}` produced non-finite reward `{}`", out.reward).into()
                );
            }
            let fb = env.render_boxes();
            for b in &fb {
                cls_counts[b.class_id as usize] += 1;
            }
            act_counts[a_id as usize] += 1;
            actions_discrete.push(a_id);
            rewards.push(out.reward);
            dones.push(out.done);
            encoded_frames.push(encode_frame(&out.frame, FrameCodec::RawRgb24, 90)?);
            ep_boxes.push(fb);
            hp_pct.push(env.hero_hp());
            mana_pct.push(env.hero_mana());
            reward_sum += f64::from(out.reward);
            steps_tot += 1;
            if out.done == DoneFlag::Terminated {
                terminals += 1;
            }
            if out.done.is_done() {
                break;
            }
        }
        let n_frames = encoded_frames.len();
        writer.write_episode(&EpisodeWrite {
            id: &ep_id,
            width: size,
            height: size,
            frames: &encoded_frames,
            actions_discrete: &actions_discrete,
            actions_continuous: &[],
            rewards: Some(&rewards),
            dones: Some(&dones),
            meta_json: None,
        })?;
        out_boxes.insert(ep_id.clone(), ep_boxes);
        total_frames += n_frames;
        metas.push(ClipMeta {
            clip_id: ep_id,
            split: split_name.to_string(),
            source_id: "poe2_boss_arena_sim".to_string(),
            scenario: "boss_arena_sim".to_string(),
            title: "PoE2 Boss Arena Tactical Simulator".to_string(),
            num_frames: n_frames,
            actions: actions_discrete,
            hp_pct,
            mana_pct,
            flow_dx: Vec::new(),
            flow_dy: Vec::new(),
            flow_speed: Vec::new(),
        });
    }

    writer.finish()?;
    let sidecar = WorldBoxSidecar {
        classes: CLASS_NAMES.iter().map(|s| (*s).to_string()).collect(),
        episodes: out_boxes,
    };
    save_world_boxes(staging, split_name, &sidecar)?;
    Ok((
        PackSplitStats {
            frames: total_frames,
            cls_counts,
            act_counts,
            mean_reward: reward_sum / steps_tot.max(1) as f64,
            terminals,
        },
        metas,
    ))
}

const PACK_VALUE_FLAGS: &[&str] = &[
    "--work-dir",
    "--dataset-subdir",
    "--boxes-dir",
    "--sim-train-eps",
    "--sim-val-eps",
    "--sim-steps",
    "--sim-size",
    "--sim-eps-random",
];

const PACK_BOOL_FLAGS: &[&str] = &["--from-sim"];

pub(crate) fn validate_pack_flags(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    validate_known_flags(args, PACK_VALUE_FLAGS, PACK_BOOL_FLAGS)
}

pub fn run_pack(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    validate_pack_flags(args)?;
    let root = work_dir_from_args(args)?;
    let from_sim = has_flag(args, "--from-sim");

    let dataset_subdir = validate_subdir_name(
        "--dataset-subdir",
        &parse_arg_str(args, "--dataset-subdir")?
            .unwrap_or_else(|| if from_sim { "sim_dataset".to_string() } else { "dataset".to_string() }),
    )?;
    fs::create_dir_all(&root)?;
    let ds_root = root.join(&dataset_subdir);
    let staging = root.join(format!("{dataset_subdir}.staging"));

    if from_sim {
        let train_eps: usize = parse_arg(args, "--sim-train-eps", 120)?;
        let val_eps: usize = parse_arg(args, "--sim-val-eps", 24)?;
        let sim_steps: u32 = parse_arg(args, "--sim-steps", 36)?;
        let sim_size: u32 = parse_arg(args, "--sim-size", 96)?;
        let eps_random: f32 = parse_arg(args, "--sim-eps-random", 0.35)?;
        validate_sim_pack_args(train_eps, val_eps, sim_steps, sim_size, eps_random)?;
        if staging.exists() {
            fs::remove_dir_all(&staging)?;
        }
        fs::create_dir_all(&staging)?;
        println!(
            "=== Stage 1 (Sim): Generating PoE2 Boss Arena dataset ({train_eps} train + {val_eps} val, {}x{}, <= {sim_steps} steps, eps_rand={eps_random:.2}) ===",
            sim_size, sim_size
        );
        let res =
            (|| -> Result<(PackSplitStats, PackSplitStats, DatasetMetaJson), Box<dyn std::error::Error>> {
                let mut splits = WorldSplits::default();
                let (tr, tr_meta) = pack_sim_split(
                    "train",
                    train_eps,
                    sim_steps,
                    sim_size,
                    202_601,
                    eps_random,
                    &staging,
                    &mut splits,
                )?;
                let (va, va_meta) = pack_sim_split(
                    "val",
                    val_eps,
                    sim_steps,
                    sim_size,
                    202_699,
                    0.20,
                    &staging,
                    &mut splits,
                )?;
                let manifest = WorldManifest {
                    format_version: WORLD_FORMAT_VERSION,
                    storage: WorldStorage::Packed,
                    codec: FrameCodec::RawRgb24,
                    fps: FPS as f32,
                    resolution: [sim_size, sim_size],
                    environment: Some("poe2_boss_arena_sim".to_string()),
                    seed: Some(2026),
                    action_space: action_space(),
                    has_rewards: true,
                    has_dones: true,
                    splits,
                };
                manifest.write_to(&staging.join(WORLD_MANIFEST_FILE))?;
                let meta = DatasetMetaJson {
                    hz: FPS,
                    num_frames_per_clip: sim_steps as usize + 1,
                    action_names: ACTION_NAMES.iter().map(|s| (*s).to_string()).collect(),
                    class_names: CLASS_NAMES.iter().map(|s| (*s).to_string()).collect(),
                    train: tr_meta,
                    val: va_meta,
                };
                Ok((tr, va, meta))
            })();
        let (tr, va, meta) = match res {
            Ok(v) => {
                replace_dir_atomically(&staging, &ds_root)?;
                v
            }
            Err(e) => {
                let _ = fs::remove_dir_all(&staging);
                return Err(e);
            }
        };
        fs::write(root.join(format!("{dataset_subdir}_meta.json")), serde_json::to_string_pretty(&meta)?)?;
        print_pack_summary(&ds_root, &tr, &va, t0.elapsed().as_secs_f64());
        return Ok(());
    }

    // Real PoE2 footage packing path.
    let meta: DatasetMetaJson = serde_json::from_str(&fs::read_to_string(root.join("dataset_meta.json"))?)?;
    validate_real_clips("train", &meta.train, &root)?;
    validate_real_clips("val", &meta.val, &root)?;
    let boxes_dir =
        parse_arg_str(args, "--boxes-dir")?.map(PathBuf::from).unwrap_or_else(|| root.join("labels"));
    let tr_boxes = load_world_boxes(&boxes_dir, "train")?.ok_or_else(|| {
        format!(
            "missing `{}` (run scripts/label_poe2_colab.py first)",
            boxes_dir.join("train_boxes.json").display()
        )
    })?;
    let va_boxes = load_world_boxes(&boxes_dir, "val")?.ok_or_else(|| {
        format!(
            "missing `{}` (run scripts/label_poe2_colab.py first)",
            boxes_dir.join("val_boxes.json").display()
        )
    })?;
    validate_boxes_sidecar("train", &tr_boxes)?;
    validate_boxes_sidecar("val", &va_boxes)?;

    if staging.exists() {
        fs::remove_dir_all(&staging)?;
    }
    fs::create_dir_all(&staging)?;

    println!(
        "=== Stage 1 (Real PoE2): Packing {} train + {} val clips ({}x{} @ {} Hz) with boxes from {} ===",
        meta.train.len(),
        meta.val.len(),
        IMG_SIZE,
        IMG_SIZE,
        FPS,
        boxes_dir.display()
    );
    let res = (|| -> Result<(PackSplitStats, PackSplitStats), Box<dyn std::error::Error>> {
        let mut splits = WorldSplits::default();
        let tr = pack_real_split("train", &meta.train, &tr_boxes, &root, &staging, &mut splits)?;
        let va = pack_real_split("val", &meta.val, &va_boxes, &root, &staging, &mut splits)?;
        let manifest = WorldManifest {
            format_version: WORLD_FORMAT_VERSION,
            storage: WorldStorage::Packed,
            codec: FrameCodec::RawRgb24,
            fps: FPS as f32,
            resolution: [IMG_SIZE, IMG_SIZE],
            environment: Some("poe2_real_gameplay_4hz_192".to_string()),
            seed: Some(2026),
            action_space: action_space(),
            has_rewards: true,
            has_dones: true,
            splits,
        };
        manifest.write_to(&staging.join(WORLD_MANIFEST_FILE))?;
        Ok((tr, va))
    })();

    let (tr, va) = match res {
        Ok(v) => {
            replace_dir_atomically(&staging, &ds_root)?;
            v
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    print_pack_summary(&ds_root, &tr, &va, t0.elapsed().as_secs_f64());
    Ok(())
}

fn print_pack_summary(ds_root: &Path, tr: &PackSplitStats, va: &PackSplitStats, secs: f64) {
    println!("\nPacked PoE2 world dataset -> {} in {secs:.1}s", ds_root.display());
    println!(
        "  train: {} frames | player={}, enemy={}, aoe={}, proj={}, loot={} | mean_r={:+.3}, term={}",
        tr.frames,
        tr.cls_counts[0],
        tr.cls_counts[1],
        tr.cls_counts[2],
        tr.cls_counts[3],
        tr.cls_counts[4],
        tr.mean_reward,
        tr.terminals
    );
    println!("         actions={:?}", tr.act_counts);
    println!(
        "  val  : {} frames | player={}, enemy={}, aoe={}, proj={}, loot={} | mean_r={:+.3}, term={}",
        va.frames,
        va.cls_counts[0],
        va.cls_counts[1],
        va.cls_counts[2],
        va.cls_counts[3],
        va.cls_counts[4],
        va.mean_reward,
        va.terminals
    );
    println!("         actions={:?}", va.act_counts);
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_data::world::FepShard;
    use image::{ImageBuffer, Rgb};

    fn write_rgb_png(path: &Path, w: u32, h: u32) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let buf: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_pixel(w, h, Rgb([32, 48, 64]));
        buf.save(path).unwrap();
    }

    #[test]
    fn sanitize_frame_box_clamps_edges_and_rejects_invalid_or_non_finite() {
        let clipped = sanitize_frame_box(FrameBox { class_id: 1, cx: 0.99, cy: 0.01, w: 0.04, h: 0.04 })
            .expect("partially overlapping box should clamp cleanly");
        assert!((clipped.cx - 0.985).abs() < 1e-5);
        assert!((clipped.w - 0.03).abs() < 1e-5);
        assert!((clipped.cy - 0.015).abs() < 1e-5);
        assert!((clipped.h - 0.03).abs() < 1e-5);

        assert!(sanitize_frame_box(FrameBox { class_id: 1, cx: 1.5, cy: 0.5, w: 0.1, h: 0.1 }).is_none());
        assert!(
            sanitize_frame_box(FrameBox { class_id: 1, cx: f32::NAN, cy: 0.5, w: 0.1, h: 0.1 }).is_none()
        );
        assert!(sanitize_frame_box(FrameBox { class_id: 99, cx: 0.5, cy: 0.5, w: 0.1, h: 0.1 }).is_none());
    }

    #[test]
    fn pack_validators_reject_bad_sim_args_sidecar_and_non_finite_rewards() {
        assert!(validate_sim_pack_args(1, 1, 1, 32, 0.0).is_ok());
        assert!(validate_sim_pack_args(0, 1, 1, 32, 0.0).is_err());
        assert!(validate_sim_pack_args(1, 0, 1, 32, 0.0).is_err());
        assert!(validate_sim_pack_args(1, 1, 0, 32, 0.0).is_err());
        assert!(validate_sim_pack_args(1, 1, 1, 16, 0.0).is_err());
        assert!(validate_sim_pack_args(1, 1, 1, 48, 0.0).is_err());
        assert!(validate_sim_pack_args(1, 1, 1, 32, f32::NAN).is_err());
        assert!(validate_sim_pack_args(1, 1, 1, 32, 1.2).is_err());

        let bad_sidecar =
            WorldBoxSidecar { classes: vec!["player".into(), "enemy".into()], episodes: BTreeMap::new() };
        assert!(validate_boxes_sidecar("train", &bad_sidecar).is_err());

        assert!(compute_poe2_step_reward(0, f32::NAN, 0.8, 0.8, 0.8, 0.1, 0.1, 1, 1).is_err());
        assert!(compute_poe2_step_reward(0, 0.8, 0.8, f32::INFINITY, 0.8, 0.1, 0.1, 1, 1).is_err());
        let (r, died) = compute_poe2_step_reward(0, 0.9, 0.9, 0.9, 0.9, 0.0, 0.0, 1, 1).unwrap();
        assert!(r.is_finite() && !died);
    }

    #[test]
    fn real_clip_validation_and_pack_emit_truncated_and_reject_bad_inputs() {
        let td = folo_test_support::TestDir::new("poe2-pack-real");
        let root = td.path();
        let clip_dir = root.join("frames_192").join("train").join("train_000");
        for f in 0..3 {
            write_rgb_png(&clip_dir.join(format!("f{f:03}.png")), IMG_SIZE, IMG_SIZE);
        }

        let base_clip = ClipMeta {
            clip_id: "train_000".into(),
            split: "train".into(),
            source_id: "src".into(),
            scenario: "boss".into(),
            title: "t".into(),
            num_frames: 3,
            actions: vec![0, 5],
            hp_pct: vec![0.9, 0.88, 0.86],
            mana_pct: vec![0.8, 0.8, 0.8],
            flow_dx: vec![],
            flow_dy: vec![],
            flow_speed: vec![],
        };
        assert!(validate_real_clips("train", &[base_clip.clone()], root).is_ok());

        // Reject out-of-range action (>= 8).
        let mut bad_act = base_clip.clone();
        bad_act.actions[1] = NUM_ACTIONS as u32;
        assert!(validate_real_clips("train", &[bad_act], root).is_err());

        // Reject non-finite hp_pct.
        let mut bad_hp = base_clip.clone();
        bad_hp.hp_pct[1] = f32::NAN;
        assert!(validate_real_clips("train", &[bad_hp], root).is_err());

        // Pack and verify DoneFlag::Truncated on final step when !died.
        let mut episodes = BTreeMap::new();
        episodes.insert(
            "train_000".to_string(),
            vec![
                vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.46, w: 0.1, h: 0.1 }],
                vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.46, w: 0.1, h: 0.1 }],
                vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.46, w: 0.1, h: 0.1 }],
            ],
        );
        let sidecar =
            WorldBoxSidecar { classes: CLASS_NAMES.iter().map(|s| (*s).to_string()).collect(), episodes };
        let staging = root.join("staging");
        fs::create_dir_all(&staging).unwrap();
        let mut splits = WorldSplits::default();
        pack_real_split("train", &[base_clip], &sidecar, root, &staging, &mut splits).unwrap();
        let shard = FepShard::open(&staging.join("shards/train-0000.fep")).unwrap();
        let ep = shard.episode(0).unwrap();
        assert_eq!(ep.dones().unwrap(), Some(vec![DoneFlag::Running, DoneFlag::Truncated]));
        assert!(ep.rewards().unwrap().unwrap().iter().all(|r| r.is_finite()));

        // Wrong frame dimensions MUST be rejected.
        write_rgb_png(&clip_dir.join("f000.png"), 64, 64);
        let mut bad_dim_clip = ClipMeta {
            clip_id: "train_000".into(),
            split: "train".into(),
            source_id: "src".into(),
            scenario: "boss".into(),
            title: "t".into(),
            num_frames: 3,
            actions: vec![0, 5],
            hp_pct: vec![0.9, 0.88, 0.86],
            mana_pct: vec![0.8, 0.8, 0.8],
            flow_dx: vec![],
            flow_dy: vec![],
            flow_speed: vec![],
        };
        assert!(validate_real_clips("train", &[bad_dim_clip.clone()], root).is_err());
        bad_dim_clip.actions[0] = 0;
        let staging2 = root.join("staging2");
        fs::create_dir_all(&staging2).unwrap();
        assert!(pack_real_split("train", &[bad_dim_clip], &sidecar, root, &staging2, &mut splits).is_err());
    }

    #[test]
    fn pack_flag_validation_accepts_dataset_subdir() {
        let ok: Vec<String> = [
            "--work-dir",
            "work-omni-poe2",
            "--dataset-subdir",
            "dataset_v2",
            "--boxes-dir",
            "work-omni-poe2/labels_v2",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(validate_pack_flags(&ok).is_ok());
        assert!(validate_pack_flags(&["--dataset-subdir".to_string()]).is_err());
        assert!(validate_pack_flags(&["--unknown-pack-flag".to_string()]).is_err());
    }

    #[test]
    fn replace_dir_atomically_preserves_dotted_names_and_rejects_missing_filename() {
        let td = folo_test_support::TestDir::new("poe2-pack-atomic");
        let root = td.path();
        let sibling_bak = root.join("dataset.bak");
        fs::create_dir_all(&sibling_bak).unwrap();
        fs::write(sibling_bak.join("keep.txt"), b"keep").unwrap();

        let dst = root.join("dataset.v2");
        let staging = root.join("dataset.v2.staging");
        fs::create_dir_all(&dst).unwrap();
        fs::write(dst.join("old.txt"), b"old").unwrap();
        fs::create_dir_all(&staging).unwrap();
        fs::write(staging.join("new.txt"), b"new").unwrap();

        replace_dir_atomically(&staging, &dst).unwrap();
        assert!(dst.join("new.txt").is_file());
        assert!(!dst.join("old.txt").exists());
        assert!(sibling_bak.join("keep.txt").is_file(), "sibling dataset.bak must not be touched");
        assert!(!root.join("dataset.v2.bak").exists());
        assert!(replace_dir_atomically(&staging, Path::new("..")).is_err());
    }
}
