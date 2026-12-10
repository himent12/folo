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
    work_dir_from_args,
};

fn load_rgb_image(path: &Path) -> Result<Image, Box<dyn std::error::Error>> {
    let rgb = image::open(path)?.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(Image::from_raw(w, h, rgb.into_raw())?)
}

fn replace_dir_atomically(staging: &Path, dst: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let backup = dst.with_extension("bak");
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
        let dir_192 = root.join("frames_192").join(&clip.split).join(&clip.clip_id);
        for f in 0..clip.num_frames {
            let p = dir_192.join(format!("f{f:03}.png"));
            if !p.exists() {
                return Err(format!("missing 192px frame `{}`", p.display()).into());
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
) -> (f32, bool) {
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
    (r.clamp(-2.5, 1.5), died)
}

fn pack_real_split(
    split_name: &str,
    clips: &[ClipMeta],
    boxes_sidecar: &WorldBoxSidecar,
    root: &Path,
    staging: &Path,
    splits: &mut WorldSplits,
) -> Result<PackSplitStats, Box<dyn std::error::Error>> {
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
            let img = load_rgb_image(&dir_192.join(format!("f{f:03}.png")))?;
            let fboxes: Vec<FrameBox> = ep_boxes_src[f]
                .iter()
                .copied()
                .filter(|b| (b.class_id as usize) < NUM_CLASSES && b.w > 0.0 && b.h > 0.0)
                .collect();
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
            let act = clip.actions[t].min((NUM_ACTIONS - 1) as u32);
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
            );
            if died {
                terminals += 1;
            }
            actions_discrete.push(act);
            rewards.push(r);
            dones.push(if died { DoneFlag::Terminated } else { DoneFlag::Running });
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

pub fn run_pack(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    validate_known_flags(
        args,
        &[
            "--work-dir",
            "--boxes-dir",
            "--sim-train-eps",
            "--sim-val-eps",
            "--sim-steps",
            "--sim-size",
            "--sim-eps-random",
        ],
        &["--from-sim"],
    )?;
    let root = work_dir_from_args(args)?;
    fs::create_dir_all(&root)?;
    let from_sim = has_flag(args, "--from-sim");

    let ds_root = root.join(if from_sim { "sim_dataset" } else { "dataset" });
    let staging = root.join(if from_sim { "sim_dataset.staging" } else { "dataset.staging" });
    if staging.exists() {
        fs::remove_dir_all(&staging)?;
    }
    fs::create_dir_all(&staging)?;

    if from_sim {
        let train_eps: usize = parse_arg(args, "--sim-train-eps", 120)?;
        let val_eps: usize = parse_arg(args, "--sim-val-eps", 24)?;
        let sim_steps: u32 = parse_arg(args, "--sim-steps", 36)?;
        let sim_size: u32 = parse_arg(args, "--sim-size", 96)?;
        let eps_random: f32 = parse_arg(args, "--sim-eps-random", 0.35)?;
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
        fs::write(root.join("sim_dataset_meta.json"), serde_json::to_string_pretty(&meta)?)?;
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
