//! Shared helpers for world-model dataset, episode, box-sidecar, and check integration tests.
#![allow(dead_code)]

use super::{fep_header, save_img, world_manifest, write};
use folo_data::world::{
    ActionSpace, DoneFlag, EnvConfig, EpisodeTransitions, EpisodeWrite, FepWriter, FrameBox, FrameCodec,
    InMemoryEpisode, InMemoryWorldDataset, WORLD_MANIFEST_FILE, WorldBoxSidecar, WorldCheckOptions,
    WorldSplits, WorldStorage, check_world, encode_frame,
};
use folo_data::{Image, ImageFormat, Split};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// Resolves an entity class ID for built-in environment `env`.
pub fn cid(env: &str, cls: &str) -> u32 {
    folo_data::world::env_entity_classes(env).unwrap().iter().position(|&c| c == cls).unwrap() as u32
}

/// Shorthand constructor for [`FrameBox`].
pub fn fb(class_id: u32, cx: f32, cy: f32, w: f32, h: f32) -> FrameBox {
    FrameBox { class_id, cx, cy, w, h }
}

/// Shorthand constructor for a discrete [`ActionSpace`].
pub fn disc(names: &[&str]) -> ActionSpace {
    ActionSpace::Discrete { names: names.iter().map(|&s| s.into()).collect() }
}

/// Shorthand constructor for a continuous [`ActionSpace`].
pub fn cont(names: &[&str], low: &[f32], high: &[f32]) -> ActionSpace {
    ActionSpace::Continuous {
        dim: names.len(),
        names: names.iter().map(|&s| s.into()).collect(),
        low: low.to_vec(),
        high: high.to_vec(),
    }
}

/// Shorthand constructor for [`EnvConfig`].
pub fn env_cfg(resolution: [u32; 2], max_steps: u32, continuous: Option<bool>) -> EnvConfig {
    EnvConfig { resolution, max_steps, continuous, ..Default::default() }
}

/// [`WorldSplits`] with only the `train` list populated.
pub fn train_splits(paths: &[&str]) -> WorldSplits {
    WorldSplits { train: paths.iter().map(|&s| s.into()).collect(), ..Default::default() }
}

/// Shorthand constructor for [`WorldBoxSidecar`].
pub fn box_sidecar<K: Into<String>>(
    classes: &[&str],
    episodes: impl IntoIterator<Item = (K, Vec<Vec<FrameBox>>)>,
) -> WorldBoxSidecar {
    WorldBoxSidecar {
        classes: classes.iter().map(|&s| s.into()).collect(),
        episodes: episodes.into_iter().map(|(k, v)| (k.into(), v)).collect::<BTreeMap<_, _>>(),
    }
}

/// Builds a synthetic tagged test frame with an inner colored rectangle.
pub fn synth_frame(w: u32, h: u32, tag: u8) -> Image {
    let mut img = Image::new(w, h, [tag.wrapping_mul(19), tag.wrapping_mul(41), 255 - tag.wrapping_mul(13)]);
    img.fill_rect(3, 3, (w as i64 - 3).max(4), (h as i64 - 3).max(4), [tag, 120, 255 - tag]);
    img
}

/// Writes `count` synthetic PNG frames (`000000.png` ..) into `dir`.
pub fn write_frames(dir: &Path, count: usize, w: u32, h: u32, base: u8) {
    for i in 0..count {
        save_img(
            &synth_frame(w, h, base.wrapping_add((i as u8).wrapping_mul(7))),
            &dir.join(format!("{i:06}.png")),
            ImageFormat::Png,
        );
    }
}

/// Writes a loose episode directory from explicit `Option<Image>` frames (`None` writes invalid PNG bytes).
pub fn write_loose_ep(ep_dir: &Path, frames: &[Option<Image>], steps_jsonl: &str, meta_json: Option<&str>) {
    for (i, image) in frames.iter().enumerate() {
        let path = ep_dir.join(format!("frames/{i:06}.png"));
        match image {
            Some(img) => save_img(img, &path, ImageFormat::Png),
            None => write(&path, b"not-a-valid-png"),
        }
    }
    write(&ep_dir.join("steps.jsonl"), steps_jsonl);
    if let Some(meta) = meta_json {
        write(&ep_dir.join("meta.json"), meta);
    }
}

/// Writes a discrete `world.yaml` manifest into `dir`.
pub fn write_discrete_world_manifest(
    dir: &Path,
    storage: WorldStorage,
    codec: FrameCodec,
    res: [u32; 2],
    names: &[&str],
    has_rd: bool,
    splits: WorldSplits,
) {
    world_manifest(storage, codec, res, names, has_rd, splits)
        .write_to(&dir.join(WORLD_MANIFEST_FILE))
        .unwrap();
}

/// Writes a loose PNG `world.yaml` manifest for one discrete `train` split folder.
pub fn write_loose_train_manifest(dir: &Path, res: [u32; 2], names: &[&str], has_rd: bool, split_dir: &str) {
    write_discrete_world_manifest(
        dir,
        WorldStorage::Frames,
        FrameCodec::Png,
        res,
        names,
        has_rd,
        train_splits(&[split_dir]),
    );
}

/// Writes one discrete episode into an open [`FepWriter`].
pub fn write_fep_ep<W: std::io::Write + std::io::Seek>(
    w: &mut FepWriter<W>,
    id: &str,
    [width, height]: [u32; 2],
    frames: &[Vec<u8>],
    actions_discrete: &[u32],
    rewards: Option<&[f32]>,
    dones: Option<&[DoneFlag]>,
) {
    w.write_episode(&EpisodeWrite {
        id,
        width,
        height,
        frames,
        actions_discrete,
        actions_continuous: &[],
        rewards,
        dones,
        meta_json: None,
    })
    .unwrap();
}

/// Writes a discrete packed `.fep` shard and `world.yaml` under `dir/shards/train-0000.fep`.
pub fn write_packed_train_world(
    dir: &Path,
    codec: FrameCodec,
    res: [u32; 2],
    names: &[&str],
    episodes: &[(&str, &[Image])],
) {
    let shard_rel = "shards/train-0000.fep";
    std::fs::create_dir_all(dir.join("shards")).unwrap();
    let count = names.len() as u32;
    let mut w =
        FepWriter::create(&dir.join(shard_rel), fep_header(codec, false, count, res[0], res[1])).unwrap();
    for &(id, images) in episodes {
        let frames: Vec<_> = images.iter().map(|img| encode_frame(img, codec, 90).unwrap()).collect();
        let n = frames.len() - 1;
        let actions: Vec<_> = (0..n).map(|i| i as u32 % count).collect();
        write_fep_ep(
            &mut w,
            id,
            res,
            &frames,
            &actions,
            Some(&vec![0.0; n]),
            Some(&vec![DoneFlag::Running; n]),
        );
    }
    w.finish().unwrap();
    write_discrete_world_manifest(
        dir,
        WorldStorage::Packed,
        codec,
        res,
        names,
        true,
        WorldSplits { train: vec![shard_rel.into()], val: vec![], test: vec![] },
    );
}

/// Asserts `out` has no unfinished marker and passes `check_world` cleanly.
#[track_caller]
pub fn assert_world_clean(out: &Path) {
    assert!(!out.join(folo_data::unfinished::MARKER).exists());
    let chk = check_world(out, &WorldCheckOptions::default()).unwrap();
    assert!(chk.is_clean(), "issues: {:?}", chk.issues);
}

/// Builds a discrete `InMemoryEpisode`.
pub fn discrete_episode(
    id: impl Into<String>,
    frames: Vec<Image>,
    actions_discrete: Vec<u32>,
    rewards: Option<Vec<f32>>,
    dones: Option<Vec<DoneFlag>>,
    meta_json: Option<String>,
) -> InMemoryEpisode {
    InMemoryEpisode {
        id: id.into(),
        frames,
        transitions: EpisodeTransitions { actions_discrete, actions_continuous: Vec::new(), rewards, dones },
        meta_json,
    }
}

/// Builds an `Arc<InMemoryWorldDataset>` with discrete actions.
pub fn discrete_world_ds(
    resolution: [u32; 2],
    names: &[&str],
    has_rewards: bool,
    has_dones: bool,
    episodes: Vec<InMemoryEpisode>,
) -> Arc<InMemoryWorldDataset> {
    Arc::new(InMemoryWorldDataset {
        split: Split::Train,
        action_space: ActionSpace::Discrete { names: names.iter().map(|s| (*s).into()).collect() },
        fps: 15.0,
        resolution,
        has_rewards,
        has_dones,
        episodes,
    })
}

/// Pixel bounding box `[min_x, min_y, max_x_excl, max_y_excl]` in a CHW planar `u8` frame slice matching `pred(r, g, b)`.
pub fn find_planar_color_bbox(
    frames_u8: &[u8],
    off: usize,
    w: usize,
    h: usize,
    pred: impl Fn(u8, u8, u8) -> bool,
) -> Option<[usize; 4]> {
    let plane = w * h;
    let (r_ch, g_ch, b_ch) = (
        &frames_u8[off..off + plane],
        &frames_u8[off + plane..off + 2 * plane],
        &frames_u8[off + 2 * plane..off + 3 * plane],
    );
    pixel_bounds(w, h, 0, |x, y| {
        let i = y * w + x;
        pred(r_ch[i], g_ch[i], b_ch[i])
    })
}

/// Half-open bounds of the matching pixels, optionally skipping a header above `y_min`.
pub fn pixel_bounds(
    w: usize,
    h: usize,
    y_min: usize,
    matches: impl Fn(usize, usize) -> bool,
) -> Option<[usize; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for y in y_min..h {
        for x in 0..w {
            if matches(x, y) {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    (x1 > x0 && y1 > y0).then_some([x0, y0, x1, y1])
}

/// Converts a normalized `FrameBox` to pixel `[x0, y0, x1, y1]`.
pub fn box_rect(b: &FrameBox, w: u32, h: u32) -> [f32; 4] {
    let (wf, hf) = (w as f32, h as f32);
    [(b.cx - b.w * 0.5) * wf, (b.cy - b.h * 0.5) * hf, (b.cx + b.w * 0.5) * wf, (b.cy + b.h * 0.5) * hf]
}

/// Counts pixels inside `b`'s pixel rectangle (clipped below `y_min`) satisfying `pred`.
pub fn count_box_hits(img: &Image, b: &FrameBox, y_min: usize, pred: impl Fn([u8; 3]) -> bool) -> usize {
    let (w, h) = (img.width as usize, img.height as usize);
    let r = box_rect(b, img.width, img.height);
    let mut hits = 0;
    for y in (r[1].floor() as usize).max(y_min)..(r[3].ceil() as usize).min(h) {
        for x in (r[0].floor() as usize)..(r[2].ceil() as usize).min(w) {
            if pred(img.pixel(x as u32, y as u32)) {
                hits += 1;
            }
        }
    }
    hits
}
