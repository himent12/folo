use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use folo_core::Device;
use folo_data::Image;
use folo_data::world::boxes::{FrameBox, WorldBoxSidecar, load_world_boxes, save_world_boxes};
use folo_data::world::{
    DoneFlag, EpisodeWrite, FepHeader, FepWriter, FrameCodec, WORLD_FORMAT_VERSION, WORLD_MANIFEST_FILE,
    WorldManifest, WorldSplits, WorldStorage, encode_frame,
};
use folo_vision::nms::Detection;
use folo_vision::{Precision, PredictConfig, Predictor, TtaConfig};

use crate::{
    CLASS_NAMES, ClipMeta, DatasetMetaJson, FPS, IMG_SIZE, action_space, corridor_hazard_risk, parse_arg_str,
    validate_known_flags, work_dir_from_args,
};

fn map_coco_to_traffic(dets: &[Detection], w: f32, h: f32) -> Vec<FrameBox> {
    let mut vehicles = Vec::new();
    let mut two_wheelers: Vec<[f32; 4]> = Vec::new();
    let mut persons: Vec<[f32; 4]> = Vec::new();

    for d in dets {
        let x1 = (d.bbox.x1 / w).clamp(0.0, 1.0);
        let y1 = (d.bbox.y1 / h).clamp(0.0, 1.0);
        let x2 = (d.bbox.x2 / w).clamp(0.0, 1.0);
        let y2 = (d.bbox.y2 / h).clamp(0.0, 1.0);
        let bw = x2 - x1;
        let bh = y2 - y1;
        if bw < 0.025 || bh < 0.025 || bw * bh < 0.0008 || (y1 + y2) * 0.5 > 0.86 {
            continue;
        }
        match d.class {
            2 | 5 | 7 if d.score >= 0.30 => vehicles.push([x1, y1, x2, y2]),
            1 | 3 if d.score >= 0.24 => two_wheelers.push([x1, y1, x2, y2]),
            0 if d.score >= 0.26 => persons.push([x1, y1, x2, y2]),
            _ => {}
        }
    }

    // Merge riders sitting on motorcycles/bicycles into the `cyclist` class so they are not
    // double-counted as pedestrians.
    let mut person_is_rider = vec![false; persons.len()];
    for tw in &mut two_wheelers {
        let tw_w = tw[2] - tw[0];
        let tw_h = tw[3] - tw[1];
        for (pi, p) in persons.iter().enumerate() {
            let p_cx = 0.5 * (p[0] + p[2]);
            let p_y2 = p[3];
            let p_y1 = p[1];
            let x_overlap = p_cx >= tw[0] - 0.25 * tw_w && p_cx <= tw[2] + 0.25 * tw_w;
            let y_close = p_y2 >= tw[1] - 0.15 * tw_h && p_y1 <= tw[3];
            let ix1 = p[0].max(tw[0]);
            let iy1 = p[1].max(tw[1]);
            let ix2 = p[2].min(tw[2]);
            let iy2 = p[3].min(tw[3]);
            let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
            let p_area = ((p[2] - p[0]) * (p[3] - p[1])).max(1e-6);
            if (x_overlap && y_close && (inter > 0.0 || (tw[1] - p_y2).abs() < 0.04)) || inter / p_area > 0.35
            {
                person_is_rider[pi] = true;
                tw[0] = tw[0].min(p[0]);
                tw[1] = tw[1].min(p[1]);
                tw[2] = tw[2].max(p[2]);
                tw[3] = tw[3].max(p[3]);
            }
        }
    }

    let mut out = Vec::new();
    let mut push_box = |cls: u32, b: [f32; 4]| {
        let bw = (b[2] - b[0]).clamp(0.025, 1.0);
        let bh = (b[3] - b[1]).clamp(0.025, 1.0);
        let cx = (0.5 * (b[0] + b[2])).clamp(0.0, 1.0);
        let cy = (0.5 * (b[1] + b[3])).clamp(0.0, 1.0);
        out.push(FrameBox { class_id: cls, cx, cy, w: bw, h: bh });
    };
    for b in vehicles {
        push_box(0, b);
    }
    for b in two_wheelers {
        push_box(1, b);
    }
    for (pi, b) in persons.into_iter().enumerate() {
        if !person_is_rider[pi] {
            push_box(2, b);
        }
    }
    out
}

fn load_rgb_image(path: &Path) -> Result<Image, Box<dyn std::error::Error>> {
    let rgb = image::open(path)?.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(Image::from_raw(w, h, rgb.into_raw())?)
}

fn validate_clips(
    split_name: &str,
    clips: &[ClipMeta],
    root: &Path,
    needs_640: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if clips.is_empty() {
        return Err(format!("split `{split_name}` contains zero clips in dataset_meta.json").into());
    }
    for clip in clips {
        if clip.num_frames < 2 {
            return Err(format!(
                "clip `{}` in `{split_name}` has num_frames={} (need >= 2)",
                clip.clip_id, clip.num_frames
            )
            .into());
        }
        let steps = clip.num_frames - 1;
        if clip.actions.len() < steps || clip.speeds.len() < steps {
            return Err(format!(
                "clip `{}` in `{split_name}` has actions={} / speeds={} (need >= {steps})",
                clip.clip_id,
                clip.actions.len(),
                clip.speeds.len()
            )
            .into());
        }
        let dir_sz = root.join("frames_192").join(&clip.split).join(&clip.clip_id);
        let dir_640 = root.join("frames_640").join(&clip.split).join(&clip.clip_id);
        for f in 0..clip.num_frames {
            let p192 = dir_sz.join(format!("f{f:03}.png"));
            if !p192.exists() {
                return Err(format!("missing 192px frame `{}`", p192.display()).into());
            }
            if needs_640 {
                let p640 = dir_640.join(format!("f{f:03}.jpg"));
                if !p640.exists() {
                    return Err(format!("missing 640px frame `{}`", p640.display()).into());
                }
            }
        }
    }
    Ok(())
}

type PackStats = (usize, [usize; 3], f64, usize);

#[allow(clippy::too_many_arguments)]
fn pack_split(
    split_name: &str,
    clips: &[ClipMeta],
    predictor: Option<&Predictor>,
    tta_opt: Option<&TtaConfig>,
    precomputed: Option<&WorldBoxSidecar>,
    root: &Path,
    ds_root: &Path,
    splits: &mut WorldSplits,
) -> Result<PackStats, Box<dyn std::error::Error>> {
    let shards_dir = ds_root.join("shards");
    fs::create_dir_all(&shards_dir)?;
    let rel = format!("shards/{split_name}-0000.fep");
    if split_name == "train" {
        splits.train.push(rel.clone());
    } else {
        splits.val.push(rel.clone());
    }
    let shard_path = ds_root.join(&rel);

    let header = FepHeader {
        version: 1,
        has_rewards: true,
        has_dones: true,
        continuous_actions: false,
        codec: FrameCodec::RawRgb24,
        action_dim: 5,
        width: IMG_SIZE,
        height: IMG_SIZE,
        fps: FPS as f32,
        episode_count: 0,
        index_offset: 64,
        payload_hash: 0,
    };
    let mut writer = FepWriter::create(&shard_path, header)?;
    let mut box_episodes: BTreeMap<String, Vec<Vec<FrameBox>>> = BTreeMap::new();
    let mut cls_counts = [0usize; 3];
    let mut total_frames = 0usize;
    let mut reward_sum = 0.0f64;
    let mut terminal_count = 0usize;

    for (ci, clip) in clips.iter().enumerate() {
        let dir_640 = root.join("frames_640").join(&clip.split).join(&clip.clip_id);
        let dir_sz = root.join("frames_192").join(&clip.split).join(&clip.clip_id);
        let n = clip.num_frames;

        let mut encoded_frames = Vec::with_capacity(n);
        let mut ep_boxes: Vec<Vec<FrameBox>> = Vec::with_capacity(n);
        let mut ep_risks: Vec<f32> = Vec::with_capacity(n);

        for f in 0..n {
            let img_sz = load_rgb_image(&dir_sz.join(format!("f{f:03}.png")))?;
            let boxes = if let Some(pre) = precomputed {
                pre.episodes
                    .get(&clip.clip_id)
                    .and_then(|ep| ep.get(f))
                    .cloned()
                    .ok_or_else(|| format!("missing precomputed boxes for {} frame {f}", clip.clip_id))?
            } else {
                let img640 = load_rgb_image(&dir_640.join(format!("f{f:03}.jpg")))?;
                let p = predictor.ok_or("missing predictor")?;
                let pred = match tta_opt {
                    Some(tta) => p.predict_tta(&img640, tta)?,
                    None => p.predict(&img640)?,
                };
                map_coco_to_traffic(&pred.detections, img640.width as f32, img640.height as f32)
            };
            for b in &boxes {
                if (b.class_id as usize) < 3 {
                    cls_counts[b.class_id as usize] += 1;
                }
            }
            let tuples: Vec<(u32, f32, f32, f32, f32)> =
                boxes.iter().map(|b| (b.class_id, b.cx, b.cy, b.w, b.h)).collect();
            ep_risks.push(corridor_hazard_risk(&tuples));
            ep_boxes.push(boxes);
            encoded_frames.push(encode_frame(&img_sz, FrameCodec::RawRgb24, 90)?);
        }

        let steps = n - 1;
        let mut actions_discrete = Vec::with_capacity(steps);
        let mut rewards = Vec::with_capacity(steps);
        let mut dones = Vec::with_capacity(steps);

        for t in 0..steps {
            let act = clip.actions[t];
            let spd = clip.speeds[t];
            let next_risk = ep_risks[t + 1];
            let risk_delta = (ep_risks[t + 1] - ep_risks[t]).max(0.0);
            let progress = 1.05 * spd;
            let hazard_pen = 1.15 * (next_risk + 0.40 * risk_delta) * (0.18 + 1.25 * spd);
            let steer_pen = if act == 3 || act == 4 { 0.03 } else { 0.0 };
            let r = (progress - hazard_pen - steer_pen).clamp(-2.0, 1.2);
            let critical = next_risk > 0.85 && spd > 0.25;
            if critical {
                terminal_count += 1;
            }
            actions_discrete.push(act);
            rewards.push(r);
            dones.push(if critical { DoneFlag::Terminated } else { DoneFlag::Running });
            reward_sum += r as f64;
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
        box_episodes.insert(clip.clip_id.clone(), ep_boxes);
        total_frames += n;

        if (ci + 1) % 60 == 0 || ci + 1 == clips.len() {
            println!("  [{split_name}] labeled {}/{} clips ({total_frames} frames)", ci + 1, clips.len());
        }
    }

    writer.finish()?;
    let sidecar = WorldBoxSidecar {
        classes: CLASS_NAMES.iter().map(|s| (*s).to_string()).collect(),
        episodes: box_episodes,
    };
    save_world_boxes(ds_root, split_name, &sidecar)?;

    let denom = clips.iter().map(|c| c.num_frames.saturating_sub(1)).sum::<usize>().max(1);
    let mean_r = reward_sum / denom as f64;
    Ok((total_frames, cls_counts, mean_r, terminal_count))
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

pub fn run_label(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    validate_known_flags(args, &["--work-dir", "--device", "--teacher", "--reuse-boxes"], &[])?;
    let root = work_dir_from_args(args)?;
    let device_str = parse_arg_str(args, "--device")?.unwrap_or_else(|| "gpu".to_string());
    let reuse_boxes_dir = parse_arg_str(args, "--reuse-boxes")?.map(PathBuf::from);
    let device = match device_str.as_str() {
        "cpu" => Device::Cpu,
        "gpu" if reuse_boxes_dir.is_some() => Device::Cpu,
        "gpu" => {
            folo_gpu::init()?;
            Device::Gpu(0)
        }
        other => return Err(format!("invalid --device `{other}` (expected `gpu` or `cpu`)").into()),
    };
    let meta: DatasetMetaJson = serde_json::from_str(&fs::read_to_string(root.join("dataset_meta.json"))?)?;
    println!(
        "=== Stage 1: 4-View Multi-Scale Flip TTA Auto-Labeling ({} train clips) + Single-View Val ({} clips) ===",
        meta.train.len(),
        meta.val.len()
    );

    let needs_640 = reuse_boxes_dir.is_none();
    // Validate all inputs up front BEFORE touching or staging any dataset files.
    validate_clips("train", &meta.train, &root, needs_640)?;
    validate_clips("val", &meta.val, &root, needs_640)?;

    let (predictor_opt, pre_train, pre_val) = if let Some(ref bdir) = reuse_boxes_dir {
        println!("Reusing precomputed boxes from {} (instant .fep pack)", bdir.display());
        let tr = load_world_boxes(bdir, "train")?.ok_or("missing train_boxes.json")?;
        let va = load_world_boxes(bdir, "val")?.ok_or("missing val_boxes.json")?;
        (None, Some(tr), Some(va))
    } else {
        let teacher = parse_arg_str(args, "--teacher")?.ok_or(
            "missing --teacher <path/to/folo-s-coco.folo> (download via `folo weights pull folo-s-coco`)",
        )?;
        let cfg = PredictConfig {
            imgsz: 640,
            conf: 0.24,
            iou: 0.60,
            max_det: 64,
            rect: false,
            ..PredictConfig::default()
        };
        let prec = if device.is_cpu() { Precision::F32 } else { Precision::F16 };
        let predictor = Predictor::open_on(&teacher, cfg, device, prec)?;
        (Some(predictor), None, None)
    };

    let tta_cfg = TtaConfig::multi_scale(vec![1.0, 1.25]);

    // Write into a staging directory so an existing dataset is never destroyed on failure.
    let ds_root = root.join("dataset");
    let staging = root.join("dataset.staging");
    if staging.exists() {
        fs::remove_dir_all(&staging)?;
    }
    fs::create_dir_all(&staging)?;

    let pack_result = (|| -> Result<(PackStats, PackStats), Box<dyn std::error::Error>> {
        let mut splits = WorldSplits::default();
        let tr = pack_split(
            "train",
            &meta.train,
            predictor_opt.as_ref(),
            Some(&tta_cfg),
            pre_train.as_ref(),
            &root,
            &staging,
            &mut splits,
        )?;
        let va = pack_split(
            "val",
            &meta.val,
            predictor_opt.as_ref(),
            None,
            pre_val.as_ref(),
            &root,
            &staging,
            &mut splits,
        )?;

        let manifest = WorldManifest {
            format_version: WORLD_FORMAT_VERSION,
            storage: WorldStorage::Packed,
            codec: FrameCodec::RawRgb24,
            fps: FPS as f32,
            resolution: [IMG_SIZE, IMG_SIZE],
            environment: Some("roadscapes_real_dashcam_4hz_192_tta".to_string()),
            seed: Some(2026),
            action_space: action_space(),
            has_rewards: true,
            has_dones: true,
            splits,
        };
        manifest.write_to(&staging.join(WORLD_MANIFEST_FILE))?;
        Ok((tr, va))
    })();

    let ((tr_f, tr_c, tr_r, tr_term), (va_f, va_c, va_r, va_term)) = match pack_result {
        Ok(stats) => {
            replace_dir_atomically(&staging, &ds_root)?;
            stats
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&staging);
            return Err(e);
        }
    };

    println!("\nPacked dataset -> {} in {:.1}s", ds_root.display(), t0.elapsed().as_secs_f64());
    println!(
        "  train: {} clips ({} frames) | vehicle={}, cyclist={}, pedestrian={} | mean_r={:+.3}, critical={}",
        meta.train.len(),
        tr_f,
        tr_c[0],
        tr_c[1],
        tr_c[2],
        tr_r,
        tr_term
    );
    println!(
        "  val  : {} clips ({} frames) | vehicle={}, cyclist={}, pedestrian={} | mean_r={:+.3}, critical={}",
        meta.val.len(),
        va_f,
        va_c[0],
        va_c[1],
        va_c[2],
        va_r,
        va_term
    );
    Ok(())
}
