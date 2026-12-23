//! Adaptive motion-guided cropping support for `folo omni detect` (`--adaptive-crops`,
//! `--crop-size`, `--crop-model`, `--crop-classes`, `--crop-conf`).

use std::collections::BTreeSet;
use std::path::Path;

use folo_api::json;
use folo_core::Device;
use folo_data::Image;
use folo_omni::{
    AdaptiveCropConfig, AdaptiveCropOutput, AdaptiveCropProposal, AdaptiveCropRunner, AdaptiveCropStats,
    CropTrackHint, OmniModel, OmniWeightsMeta,
};
use folo_vision::boxes::Xyxy;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::track::TrackedDetection;
use serde_json::{Value, json};

use crate::cli::OmniDetectArgs;
use crate::cli::bounds;
use crate::output::CliError;
use crate::world::{check_bound_u64, check_non_empty_path, check_unit_f32, invalid_config};

use super::super::{LoadedOmniModel, attach_omni_vae, load_omni_model_any_with_extra, omni_error};

const CROP_SIDE_MIN: u32 = 16;
const CROP_SIDE_MAX: u32 = 4096;
const DEFAULT_CROP_SIZE: [u32; 2] = [480, 480];

/// Upfront validation of `--adaptive-crops` and companion crop flags before opening models.
pub(super) fn validate_adaptive_args(args: &OmniDetectArgs) -> Result<(), CliError> {
    check_bound_u64(
        "--adaptive-crops",
        args.adaptive_crops as u64,
        bounds::OMNI_ADAPTIVE_CROPS,
        "in 0..=16",
    )?;
    if args.adaptive_crops == 0 {
        for (present, flag) in [
            (args.crop_size.is_some(), "--crop-size"),
            (args.crop_model.is_some(), "--crop-model"),
            (args.crop_classes.is_some(), "--crop-classes"),
            (args.crop_conf.is_some(), "--crop-conf"),
        ] {
            if present {
                return Err(invalid_config(format!("{flag} requires --adaptive-crops >= 1"))
                    .hint("pass `--adaptive-crops <K>` with K in 1..=16 to enable adaptive crops"));
            }
        }
        return Ok(());
    }
    if let Some(ref spec) = args.crop_size {
        parse_crop_size(spec)?;
    }
    if let Some(ref path) = args.crop_model {
        check_non_empty_path("--crop-model", path)?;
    }
    if let Some(conf) = args.crop_conf {
        check_unit_f32("--crop-conf", conf)?;
    }
    if let Some(ref csv) = args.crop_classes
        && csv.trim().is_empty()
    {
        return Err(invalid_config("--crop-classes must not be empty"));
    }
    Ok(())
}

/// Parse `--crop-size <WxH|N>` with each side in `16..=4096`.
pub(super) fn parse_crop_size(spec: &str) -> Result<[u32; 2], CliError> {
    let s = spec.trim();
    let (w_str, h_str) = match s.split_once(['x', 'X']) {
        Some((w, h)) => (w.trim(), h.trim()),
        None => (s, s),
    };
    let parse_side = |part: &str| {
        part.parse::<u32>().map_err(|_| {
            invalid_config(format!(
                "--crop-size `{spec}` must be square `N` or `WxH` with each side in {CROP_SIDE_MIN}..={CROP_SIDE_MAX} (e.g. `480` or `480x320`)"
            ))
        })
    };
    let (w, h) = (parse_side(w_str)?, parse_side(h_str)?);
    for (axis, v) in [("width", w), ("height", h)] {
        if !(CROP_SIDE_MIN..=CROP_SIDE_MAX).contains(&v) {
            return Err(invalid_config(format!(
                "--crop-size {axis} must be in {CROP_SIDE_MIN}..={CROP_SIDE_MAX}, got {v} (`{spec}`)"
            )));
        }
    }
    Ok([w, h])
}

/// Resolve comma-separated class names or numeric IDs against the primary model's class table.
pub(super) fn parse_crop_classes(spec: &str, primary: &OmniWeightsMeta) -> Result<Vec<u32>, CliError> {
    if spec.trim().is_empty() {
        return Err(invalid_config("--crop-classes must not be empty"));
    }
    let nc = primary.model.num_classes;
    let names = &primary.model.class_names;
    let mut ids = BTreeSet::new();
    for raw in spec.split(',') {
        let tok = raw.trim();
        if tok.is_empty() {
            return Err(invalid_config(format!(
                "--crop-classes `{spec}` contains an empty token (remove leading/trailing/repeated commas)"
            )));
        }
        if let Some(pos) = names.iter().position(|n| n == tok) {
            ids.insert(pos as u32);
        } else if let Ok(id) = tok.parse::<u32>() {
            if (id as usize) < nc {
                ids.insert(id);
            } else {
                return Err(invalid_config(format!(
                    "--crop-classes id {id} is out of range for primary model with {nc} class(es) (0..{nc})"
                )));
            }
        } else {
            let valid = if names.is_empty() {
                format!("numeric IDs in 0..{nc}")
            } else {
                format!("names {names:?} or numeric IDs in 0..{nc}")
            };
            return Err(invalid_config(format!("--crop-classes unknown class `{tok}` (expected {valid})")));
        }
    }
    Ok(ids.into_iter().collect())
}

/// Validate a dedicated `--crop-model`'s classes against the primary model and build an exact
/// crop-class → primary-class remap table (returning `None` for identity mapping).
pub(super) fn resolve_crop_class_remap(
    primary: &OmniWeightsMeta,
    crop: &OmniWeightsMeta,
) -> Result<Option<Vec<Option<u32>>>, CliError> {
    let p_nc = primary.model.num_classes;
    let c_nc = crop.model.num_classes;
    let p_names = &primary.model.class_names;
    let c_names = &crop.model.class_names;

    if !c_names.is_empty() && c_names.len() != c_nc {
        return Err(invalid_config(format!(
            "--crop-model metadata has {} class_names but num_classes={c_nc}",
            c_names.len()
        )));
    }
    if !p_names.is_empty() && p_names.len() != p_nc {
        return Err(invalid_config(format!(
            "primary model metadata has {} class_names but num_classes={p_nc}",
            p_names.len()
        )));
    }

    let distinct_non_empty = |xs: &[String]| {
        !xs.is_empty() && xs.iter().all(|s| !s.is_empty()) && {
            let uniq: BTreeSet<&str> = xs.iter().map(String::as_str).collect();
            uniq.len() == xs.len()
        }
    };

    if distinct_non_empty(p_names) && distinct_non_empty(c_names) {
        let mut remap = Vec::with_capacity(c_nc);
        for (ci, cname) in c_names.iter().enumerate() {
            let Some(pos) = p_names.iter().position(|pn| pn == cname) else {
                return Err(invalid_config(format!(
                    "--crop-model class `{cname}` (index {ci}) is not present in primary model classes {p_names:?}"
                )));
            };
            remap.push(Some(pos as u32));
        }
        let is_identity = remap.len() == p_nc && remap.iter().enumerate().all(|(i, &m)| m == Some(i as u32));
        return Ok((!is_identity).then_some(remap));
    }

    // Without distinct class names on both models, require exact class count and order so swapped
    // or mismatched classes are never silently mislabeled.
    if c_nc != p_nc {
        return Err(invalid_config(format!(
            "--crop-model has {c_nc} class(es) ({c_names:?}), but primary model has {p_nc} class(es) ({p_names:?}); \
             subset/reordered crop models require distinct matching class_names on both models"
        )));
    }
    if !p_names.is_empty() && !c_names.is_empty() && c_names != p_names {
        return Err(invalid_config(format!(
            "--crop-model class_names {c_names:?} do not match primary model class_names {p_names:?}"
        )));
    }
    Ok(None)
}

fn load_crop_model(
    crop_path: &Path,
    vae: Option<&Path>,
    device: Device,
) -> Result<(LoadedOmniModel, OmniWeightsMeta), CliError> {
    let (model, meta, extra) = load_omni_model_any_with_extra(crop_path, device)?;
    let is_latent = meta.model.latent_space || meta.model.latent_downsample > 1;
    let loaded = if is_latent {
        let Some(vae_path) = vae else {
            return Err(invalid_config(format!(
                "--crop-model {} is a latent-space omni model; pass `--vae <PATH>` with the matching WorldVae",
                json::path(crop_path)
            )));
        };
        LoadedOmniModel::Latent(attach_omni_vae(model, crop_path, &extra, vae_path, "omni detect")?)
    } else {
        LoadedOmniModel::Pixel(model)
    };
    Ok((loaded, meta))
}

/// Live adaptive cropping runner, optional dedicated crop model, and strictly causal (`<= t - 1`)
/// track-prior hint cache.
pub(super) struct AdaptiveCropState {
    runner: AdaptiveCropRunner,
    crop_model: Option<LoadedOmniModel>,
    crop_nms: NmsConfig,
    iou_alpha: f32,
    budget: usize,
    crop_classes: Option<Vec<u32>>,
    prev_hints: Vec<CropTrackHint>,
    prev_orig_size: Option<[u32; 2]>,
    total_crops: usize,
}

impl AdaptiveCropState {
    /// Build adaptive crop state when `args.adaptive_crops > 0`, returning `Ok(None)` when disabled.
    pub(super) fn maybe_new(
        args: &OmniDetectArgs,
        primary_meta: &OmniWeightsMeta,
        device: Device,
        iou_alpha: f32,
    ) -> Result<Option<Self>, CliError> {
        if args.adaptive_crops == 0 {
            return Ok(None);
        }
        let crop_size = match args.crop_size.as_deref() {
            Some(spec) => parse_crop_size(spec)?,
            None => DEFAULT_CROP_SIZE,
        };
        let crop_classes =
            args.crop_classes.as_deref().map(|spec| parse_crop_classes(spec, primary_meta)).transpose()?;

        let (crop_model, class_remap) = match args.crop_model.as_deref() {
            Some(path) => {
                let (loaded, crop_meta) = load_crop_model(path, args.vae.as_deref(), device)?;
                let remap = resolve_crop_class_remap(primary_meta, &crop_meta)?;
                (Some(loaded), remap)
            }
            None => (None, None),
        };

        let budget = args.adaptive_crops;
        let acfg = AdaptiveCropConfig::default()
            .with_max_crops(budget)
            .with_max_track_crops(1usize.min(budget))
            .with_crop_size(crop_size)
            .with_crop_classes(crop_classes.clone())
            .with_max_det(args.max_det);
        let mut runner = AdaptiveCropRunner::new(acfg).map_err(|e| omni_error("omni detect", e))?;
        runner.set_class_remap(class_remap);

        let crop_conf = args.crop_conf.unwrap_or(args.conf);
        let crop_nms =
            NmsConfig { conf: crop_conf, iou: args.iou, max_det: args.max_det, ..NmsConfig::default() };

        Ok(Some(Self {
            runner,
            crop_model,
            crop_nms,
            iou_alpha,
            budget,
            crop_classes,
            prev_hints: Vec::new(),
            prev_orig_size: None,
            total_crops: 0,
        }))
    }

    #[inline]
    pub(super) fn budget(&self) -> usize {
        self.budget
    }

    #[inline]
    pub(super) fn total_crops(&self) -> usize {
        self.total_crops
    }

    /// Reset temporal proposer state and clear causal track hints (clip boundary / scene cut).
    pub(super) fn reset(&mut self) {
        self.runner.reset();
        self.prev_hints.clear();
        self.prev_orig_size = None;
    }

    /// Execute adaptive crops on `orig_frame` using strictly causal hints from frame `<= t - 1`
    /// and merge with `full_frame_dets_orig` (in `[orig_frame.width, orig_frame.height]` pixels).
    pub(super) fn run_frame<M: OmniModel>(
        &mut self,
        primary_model: &M,
        orig_frame: &Image,
        full_frame_dets_orig: &[Detection],
    ) -> Result<AdaptiveCropOutput, CliError> {
        let orig_size = [orig_frame.width, orig_frame.height];
        if self.prev_orig_size.is_some_and(|prev| prev != orig_size) {
            self.prev_hints.clear();
        }
        self.prev_orig_size = Some(orig_size);

        let out = match self.crop_model.as_ref() {
            Some(LoadedOmniModel::Pixel(cm)) => self.runner.run_on_frame(
                cm,
                orig_frame,
                full_frame_dets_orig,
                &self.prev_hints,
                &self.crop_nms,
                self.iou_alpha,
            ),
            Some(LoadedOmniModel::Latent(cm)) => self.runner.run_on_frame(
                cm,
                orig_frame,
                full_frame_dets_orig,
                &self.prev_hints,
                &self.crop_nms,
                self.iou_alpha,
            ),
            None => self.runner.run_on_frame(
                primary_model,
                orig_frame,
                full_frame_dets_orig,
                &self.prev_hints,
                &self.crop_nms,
                self.iou_alpha,
            ),
        }
        .map_err(|e| omni_error("omni detect", e))?;
        self.total_crops += out.stats.crops_executed;
        Ok(out)
    }

    /// Populate strictly causal hints from completed frame `t` to guide frame `t + 1`.
    pub(super) fn update_causal_hints(
        &mut self,
        tracks: &[TrackedDetection],
        merged_dets_orig: &[Detection],
        from_size: [u32; 2],
        orig_size: [u32; 2],
        track_enabled: bool,
    ) {
        self.prev_hints.clear();
        let allow_class = |cls: u32| self.crop_classes.as_ref().is_none_or(|allow| allow.contains(&cls));

        if track_enabled {
            let sx = orig_size[0] as f32 / from_size[0].max(1) as f32;
            let sy = orig_size[1] as f32 / from_size[1].max(1) as f32;
            let (max_x, max_y) = (orig_size[0] as f32, orig_size[1] as f32);
            for tr in tracks {
                if !allow_class(tr.class_id) || !tr.score.is_finite() {
                    continue;
                }
                let x1 = (tr.bbox.x1 * sx).clamp(0.0, max_x);
                let y1 = (tr.bbox.y1 * sy).clamp(0.0, max_y);
                let x2 = (tr.bbox.x2 * sx).clamp(0.0, max_x);
                let y2 = (tr.bbox.y2 * sy).clamp(0.0, max_y);
                if x2 > x1 && y2 > y1 {
                    self.prev_hints.push(CropTrackHint {
                        center_px: [0.5 * (x1 + x2), 0.5 * (y1 + y2)],
                        class_id: tr.class_id,
                        priority: tr.score,
                    });
                }
            }
        }

        // When `--crop-classes` targets specific classes (e.g. a small ball missed by full-frame),
        // feed merged detections of those classes from frame `t` as causal hints for frame `t + 1`.
        if let Some(ref allow) = self.crop_classes {
            for d in merged_dets_orig {
                if allow.contains(&d.class)
                    && d.score.is_finite()
                    && d.bbox.x1.is_finite()
                    && d.bbox.y1.is_finite()
                    && d.bbox.x2.is_finite()
                    && d.bbox.y2.is_finite()
                {
                    self.prev_hints.push(CropTrackHint {
                        center_px: [0.5 * (d.bbox.x1 + d.bbox.x2), 0.5 * (d.bbox.y1 + d.bbox.y2)],
                        class_id: d.class,
                        priority: d.score,
                    });
                }
            }
        }
    }
}

/// Scale detections from model resolution `from_size` into original-frame pixel coordinates `to_size`.
pub(super) fn scale_detections_to_size(
    dets: &[Detection],
    from_size: [u32; 2],
    to_size: [u32; 2],
) -> Vec<Detection> {
    if from_size == to_size {
        return dets.to_vec();
    }
    let sx = to_size[0] as f32 / from_size[0].max(1) as f32;
    let sy = to_size[1] as f32 / from_size[1].max(1) as f32;
    let (max_x, max_y) = (to_size[0] as f32, to_size[1] as f32);
    dets.iter()
        .filter_map(|d| {
            let x1 = (d.bbox.x1 * sx).clamp(0.0, max_x);
            let y1 = (d.bbox.y1 * sy).clamp(0.0, max_y);
            let x2 = (d.bbox.x2 * sx).clamp(0.0, max_x);
            let y2 = (d.bbox.y2 * sy).clamp(0.0, max_y);
            (d.score.is_finite() && x1.is_finite() && y1.is_finite() && x2 > x1 && y2 > y1)
                .then_some(Detection { bbox: Xyxy::new(x1, y1, x2, y2), score: d.score, class: d.class })
        })
        .collect()
}

/// Serialize per-frame adaptive crop proposals into `[{"rect": [x, y, w, h], "origin": "...", "salience": ...}]`.
pub(super) fn proposals_to_json(proposals: &[AdaptiveCropProposal]) -> Vec<Value> {
    proposals
        .iter()
        .map(|p| {
            json!({
                "rect": [p.rect.x, p.rect.y, p.rect.width, p.rect.height],
                "origin": p.origin,
                "salience": p.salience,
            })
        })
        .collect()
}

/// Serialize per-frame [`AdaptiveCropStats`] to JSON.
pub(super) fn stats_to_json(stats: &AdaptiveCropStats) -> Value {
    serde_json::to_value(stats).expect("AdaptiveCropStats serializes")
}
