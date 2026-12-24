//! Adaptive motion-guided cropping and decoupled overview ROI support for `folo omni detect`
//! (`--adaptive-crops`, `--crop-size`, `--crop-model`, `--crop-vae`, `--crop-classes`,
//! `--crop-conf`, `--crop-track-crops`, `--overview-roi`).

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use folo_api::json;
use folo_core::Device;
use folo_data::Image;
use folo_omni::{
    AdaptiveCropConfig, AdaptiveCropOutput, AdaptiveCropProposal, AdaptiveCropRunner, AdaptiveCropStats,
    CropTrackHint, CutEvaluation, OmniModel, OmniWeightsMeta, SceneCutGuardConfig, StreamCutGuard,
    TemporalConfidenceConfig, TemporalConfidenceFilter,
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
const CUT_THUMB_MAX_W: u32 = 160;
const CUT_THUMB_MAX_H: u32 = 90;

/// Upfront validation of `--adaptive-crops`, companion crop flags, and `--overview-roi` before opening models.
pub(super) fn validate_adaptive_args(args: &OmniDetectArgs) -> Result<(), CliError> {
    if let Some(ref roi_spec) = args.overview_roi {
        parse_overview_roi(roi_spec)?;
    }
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
            (args.crop_vae.is_some(), "--crop-vae"),
            (args.crop_classes.is_some(), "--crop-classes"),
            (args.crop_conf.is_some(), "--crop-conf"),
            (args.crop_track_crops.is_some(), "--crop-track-crops"),
        ] {
            if present {
                return Err(invalid_config(format!("{flag} requires --adaptive-crops >= 1"))
                    .hint("pass `--adaptive-crops <K>` with K in 1..=16 to enable adaptive crops"));
            }
        }
        return Ok(());
    }
    if args.crop_vae.is_some() && args.crop_model.is_none() {
        return Err(invalid_config("--crop-vae requires --crop-model")
            .hint("pass `--crop-model <PATH>` alongside `--crop-vae <PATH>`"));
    }
    if let Some(tc) = args.crop_track_crops {
        check_bound_u64("--crop-track-crops", tc as u64, bounds::OMNI_ADAPTIVE_CROPS, "in 0..=16")?;
        if tc > args.adaptive_crops {
            return Err(invalid_config(format!(
                "--crop-track-crops ({tc}) must be <= --adaptive-crops ({})",
                args.adaptive_crops
            )));
        }
    }
    if let Some(ref spec) = args.crop_size {
        parse_crop_size(spec)?;
    }
    if let Some(ref path) = args.crop_model {
        check_non_empty_path("--crop-model", path)?;
    }
    if let Some(ref path) = args.crop_vae {
        check_non_empty_path("--crop-vae", path)?;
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

/// Parse `--overview-roi <X1,Y1,X2,Y2>` in source image pixels (`x1 < x2`, `y1 < y2`).
pub(super) fn parse_overview_roi(spec: &str) -> Result<[u32; 4], CliError> {
    let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    if parts.len() != 4 {
        return Err(invalid_config(format!(
            "--overview-roi `{spec}` must have 4 comma-separated pixel coordinates `x1,y1,x2,y2` (e.g. `384,648,3456,1368`)"
        )));
    }
    let mut vals = [0u32; 4];
    for (i, part) in parts.iter().enumerate() {
        vals[i] = part.parse::<u32>().map_err(|_| {
            invalid_config(format!(
                "--overview-roi `{spec}` contains non-integer coordinate `{part}` (expected non-negative pixel integers `x1,y1,x2,y2`)"
            ))
        })?;
    }
    if vals[0] >= vals[2] || vals[1] >= vals[3] {
        return Err(invalid_config(format!("--overview-roi `{spec}` requires x1 < x2 and y1 < y2")));
    }
    Ok(vals)
}

/// Crop an RGB24 [`Image`] to the validated source-pixel ROI `[x1, y1, x2, y2]`.
pub(super) fn crop_overview_image(image: &Image, roi: [u32; 4]) -> Result<Image, CliError> {
    let [x1, y1, x2, y2] = roi;
    if x2 > image.width || y2 > image.height {
        return Err(invalid_config(format!(
            "--overview-roi {x1},{y1},{x2},{y2} exceeds frame dimensions {}x{}",
            image.width, image.height
        )));
    }
    let rw = (x2 - x1) as usize;
    let rh = (y2 - y1) as usize;
    let src_stride = image.width as usize * 3;
    let row_bytes = rw * 3;
    let mut out = vec![0u8; rh * row_bytes];
    for row in 0..rh {
        let src_off = (y1 as usize + row) * src_stride + x1 as usize * 3;
        let dst_off = row * row_bytes;
        out[dst_off..dst_off + row_bytes].copy_from_slice(&image.data[src_off..src_off + row_bytes]);
    }
    Ok(Image { width: x2 - x1, height: y2 - y1, data: out })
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

    let distinct_non_empty = |xs: &[String], expected: usize| {
        xs.len() == expected && xs.iter().all(|s| !s.trim().is_empty()) && {
            let uniq: BTreeSet<&str> = xs.iter().map(String::as_str).collect();
            uniq.len() == xs.len()
        }
    };

    if !distinct_non_empty(p_names, p_nc) {
        return Err(invalid_config(format!(
            "primary model must declare {p_nc} unique, non-blank class_names to pair with --crop-model (found {p_names:?})"
        )));
    }
    if !distinct_non_empty(c_names, c_nc) {
        return Err(invalid_config(format!(
            "--crop-model must declare {c_nc} unique, non-blank class_names for exact class alignment (found {c_names:?})"
        )));
    }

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
    Ok((!is_identity).then_some(remap))
}

fn load_crop_model(
    crop_path: &Path,
    crop_vae: Option<&Path>,
    primary_vae: Option<&Path>,
    device: Device,
) -> Result<(LoadedOmniModel, OmniWeightsMeta), CliError> {
    let (model, meta, extra) = load_omni_model_any_with_extra(crop_path, device)?;
    let is_latent = meta.model.latent_space || meta.model.latent_downsample > 1;
    let loaded = if is_latent {
        let Some(vae_path) = crop_vae.or(primary_vae) else {
            return Err(invalid_config(format!(
                "--crop-model {} is a latent-space omni model; pass `--crop-vae <PATH>` with the matching WorldVae (or `--vae <PATH>` when the primary model shares the same latent VAE)",
                json::path(crop_path)
            )));
        };
        LoadedOmniModel::Latent(attach_omni_vae(model, crop_path, &extra, vae_path, "omni detect")?)
    } else {
        if crop_vae.is_some() {
            return Err(invalid_config(format!(
                "--crop-model {} is a pixel-space omni model; omit `--crop-vae`",
                json::path(crop_path)
            )));
        }
        LoadedOmniModel::Pixel(model)
    };
    Ok((loaded, meta))
}

/// Live adaptive cropping runner, optional dedicated crop model, optional post-merge causal
/// temporal confidence filter, source-frame scene-cut guard, and strictly causal (`<= t - 1`)
/// track-prior hint cache.
pub(super) struct AdaptiveCropState {
    runner: AdaptiveCropRunner,
    crop_model: Option<LoadedOmniModel>,
    crop_nms: NmsConfig,
    iou_alpha: f32,
    budget: usize,
    final_conf: f32,
    crop_final_conf: f32,
    final_max_det: usize,
    crop_classes: Option<Vec<u32>>,
    post_tc: Option<TemporalConfidenceFilter>,
    prev_hints: Vec<CropTrackHint>,
    prev_orig_size: Option<[u32; 2]>,
    cut_guard: StreamCutGuard,
    cut_thumb_buf: Vec<u8>,
    total_crops: usize,
}

/// Prepared source-frame cut evaluation ready to be committed once the frame succeeds.
pub(super) struct SourceCutCheck {
    pub(super) triggered: bool,
    eval: CutEvaluation,
    thumb: Option<Image>,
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

        let (crop_model, class_remap, crop_model_primary_classes) = match args.crop_model.as_deref() {
            Some(path) => {
                let (loaded, crop_meta) =
                    load_crop_model(path, args.crop_vae.as_deref(), args.vae.as_deref(), device)?;
                let remap = resolve_crop_class_remap(primary_meta, &crop_meta)?;
                let primary_ids: Vec<u32> = match remap.as_deref() {
                    Some(map) => {
                        let uniq: BTreeSet<u32> = map.iter().flatten().copied().collect();
                        uniq.into_iter().collect()
                    }
                    None => (0..crop_meta.model.num_classes as u32).collect(),
                };
                if let Some(ref allow) = crop_classes {
                    let has_overlap = primary_ids.iter().any(|p| allow.contains(p));
                    if !has_overlap {
                        return Err(invalid_config(format!(
                            "--crop-classes {:?} has no overlap with --crop-model classes {:?}",
                            allow, crop_meta.model.class_names
                        )));
                    }
                }
                (Some(loaded), remap, Some(primary_ids))
            }
            None => (None, None, None),
        };

        let budget = args.adaptive_crops;
        let max_track_crops = args.crop_track_crops.unwrap_or_else(|| 1usize.min(budget));
        // When `--temporal-confidence` runs post-merge, retain head-room above small `--max-det`
        // values during merge so suppressible stationary distractors cannot crowd out weak moving
        // targets before `post_tc.update` re-ranks them; `self.final_max_det` still enforces `--max-det`.
        let merge_max_det = if args.temporal_confidence {
            args.max_det.max(NmsConfig::default().max_det)
        } else {
            args.max_det
        };
        let acfg = AdaptiveCropConfig::default()
            .with_max_crops(budget)
            .with_max_track_crops(max_track_crops)
            .with_crop_size(crop_size)
            .with_crop_classes(crop_classes.clone())
            .with_max_det(merge_max_det);
        let mut runner = AdaptiveCropRunner::new(acfg).map_err(|e| omni_error("omni detect", e))?;
        runner.set_class_remap(class_remap);

        let crop_final_conf = args.crop_conf.unwrap_or(args.conf);
        let crop_nms_conf =
            if args.temporal_confidence { crop_final_conf.min(0.05) } else { crop_final_conf };
        // Keep per-crop NMS head-room above small `--max-det` values so suppressible cropped
        // fragments cannot crowd out valid tiny detections before Step 3 full-frame protection;
        // `AdaptiveCropConfig::max_det` / `self.final_max_det` still enforces the exact final output cap.
        let crop_nms = NmsConfig {
            conf: crop_nms_conf,
            iou: args.iou,
            max_det: args.max_det.max(NmsConfig::default().max_det),
            ..NmsConfig::default()
        };
        let post_tc = if args.temporal_confidence {
            let mut tc_cfg = TemporalConfidenceConfig::recommended();
            if let Some(ref allow) = crop_classes {
                tc_cfg.target_classes = Some(allow.clone());
            } else if let Some(ref ids) = crop_model_primary_classes
                && ids.len() < primary_meta.model.num_classes
            {
                tc_cfg.target_classes = Some(ids.clone());
            }
            Some(TemporalConfidenceFilter::new(tc_cfg).map_err(|e| omni_error("omni detect", e))?)
        } else {
            None
        };
        let cut_guard = StreamCutGuard::new(SceneCutGuardConfig::recommended())
            .map_err(|e| omni_error("omni detect", e))?;

        Ok(Some(Self {
            runner,
            crop_model,
            crop_nms,
            iou_alpha,
            budget,
            final_conf: args.conf,
            crop_final_conf,
            final_max_det: args.max_det,
            crop_classes,
            post_tc,
            prev_hints: Vec::new(),
            prev_orig_size: None,
            cut_guard,
            cut_thumb_buf: Vec::new(),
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

    /// Reset temporal proposer, post-merge confidence filter, cached causal hints, and source
    /// cut-guard history for a new clip.
    pub(super) fn reset_for_clip(&mut self) {
        self.runner.reset();
        if let Some(ref mut tc) = self.post_tc {
            tc.reset();
        }
        self.prev_hints.clear();
        self.prev_orig_size = None;
        self.cut_guard.reset();
    }

    /// Reset temporal proposer, post-merge confidence filter, and cached causal hints on a
    /// detected cut without invalidating the pending `CutEvaluation` token in `self.cut_guard`.
    pub(super) fn reset_for_cut(&mut self) {
        self.runner.reset();
        if let Some(ref mut tc) = self.post_tc {
            tc.reset();
        }
        self.prev_hints.clear();
    }

    /// Evaluate the full source frame (independent of `--overview-roi`) for either a source
    /// resolution change or a hard scene cut, returning a transactional [`SourceCutCheck`].
    pub(super) fn evaluate_source_cut(
        &mut self,
        orig_frame: &Image,
        is_clip_start: bool,
    ) -> Result<SourceCutCheck, CliError> {
        let orig_size = [orig_frame.width, orig_frame.height];
        let prepare =
            |guard: &StreamCutGuard, buf: &mut Vec<u8>| -> Result<(CutEvaluation, Option<Image>), CliError> {
                match downsample_cut_thumb(orig_frame, buf) {
                    Cow::Borrowed(img) => {
                        let eval = guard.evaluate(img).map_err(|e| omni_error("omni detect", e))?;
                        Ok((eval, None))
                    }
                    Cow::Owned(img) => {
                        let eval = guard.evaluate(&img).map_err(|e| omni_error("omni detect", e))?;
                        Ok((eval, Some(img)))
                    }
                }
            };
        if is_clip_start {
            self.reset_for_clip();
            let (eval, thumb) = prepare(&self.cut_guard, &mut self.cut_thumb_buf)?;
            return Ok(SourceCutCheck { triggered: false, eval, thumb });
        }
        let size_changed = self.prev_orig_size.is_some_and(|prev| prev != orig_size);
        if size_changed {
            self.runner.reset();
            if let Some(ref mut tc) = self.post_tc {
                tc.reset();
            }
            self.prev_hints.clear();
            self.cut_guard.reset();
            let (eval, thumb) = prepare(&self.cut_guard, &mut self.cut_thumb_buf)?;
            return Ok(SourceCutCheck { triggered: true, eval, thumb });
        }
        let (eval, thumb) = prepare(&self.cut_guard, &mut self.cut_thumb_buf)?;
        Ok(SourceCutCheck { triggered: eval.is_cut(), eval, thumb })
    }

    /// Commit a [`SourceCutCheck`] after the frame succeeds so the cut baseline stays transactional.
    pub(super) fn commit_source_cut(&mut self, orig_frame: &Image, check: SourceCutCheck) {
        if let Some(thumb) = check.thumb {
            self.cut_guard.commit(&thumb, check.eval);
            self.cut_thumb_buf = thumb.data;
        } else {
            self.cut_guard.commit(orig_frame, check.eval);
        }
        self.prev_orig_size = Some([orig_frame.width, orig_frame.height]);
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

        let mut out = match self.crop_model.as_ref() {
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
        if let Some(ref mut tc) = self.post_tc {
            // Preserve exact overview-vs-crop provenance across `merge_full_and_crop_detections`
            // and `tc.update` (which mutates only `score` and order, never `class` or `bbox`) so
            // `--conf` continues to govern overview detections while `--crop-conf` governs crops.
            let det_full_key = |d: &Detection| {
                (
                    d.class,
                    d.bbox.x1.to_bits(),
                    d.bbox.y1.to_bits(),
                    d.bbox.x2.to_bits(),
                    d.bbox.y2.to_bits(),
                    d.score.to_bits(),
                )
            };
            let det_geom_key = |d: &Detection| {
                (d.class, d.bbox.x1.to_bits(), d.bbox.y1.to_bits(), d.bbox.x2.to_bits(), d.bbox.y2.to_bits())
            };
            let mut full_counts: HashMap<_, usize> = HashMap::with_capacity(full_frame_dets_orig.len());
            for d in full_frame_dets_orig {
                *full_counts.entry(det_full_key(d)).or_insert(0) += 1;
            }
            let mut surviving_overview: HashMap<_, usize> = HashMap::new();
            for d in &out.detections {
                if let Some(cnt) = full_counts.get_mut(&det_full_key(d))
                    && *cnt > 0
                {
                    *cnt -= 1;
                    *surviving_overview.entry(det_geom_key(d)).or_insert(0) += 1;
                }
            }

            tc.update(&mut out.detections, orig_size).map_err(|e| omni_error("omni detect", e))?;
            let final_conf = self.final_conf;
            let crop_final_conf = self.crop_final_conf;
            out.detections.retain(|d| {
                let is_overview = if let Some(cnt) = surviving_overview.get_mut(&det_geom_key(d))
                    && *cnt > 0
                {
                    *cnt -= 1;
                    true
                } else {
                    false
                };
                let cutoff = if is_overview { final_conf } else { crop_final_conf };
                d.score >= cutoff
            });
            out.detections.truncate(self.final_max_det);
            out.stats.merged_detections = out.detections.len();
        }
        self.total_crops += out.stats.crops_executed;
        Ok(out)
    }

    /// Populate strictly causal hints from completed frame `t` to guide frame `t + 1`.
    pub(super) fn update_causal_hints(
        &mut self,
        tracks: &[TrackedDetection],
        merged_dets_orig: &[Detection],
        from_size: [u32; 2],
        overview_roi: Option<[u32; 4]>,
        orig_size: [u32; 2],
        track_enabled: bool,
    ) {
        self.prev_hints.clear();
        let allow_class = |cls: u32| self.crop_classes.as_ref().is_none_or(|allow| allow.contains(&cls));

        if let Some(ref tc) = self.post_tc {
            // Feed strictly causal velocity-extrapolated predictions from confirmed moving tracks
            // (including briefly coasting tracks; stationary distractors are excluded) for classes
            // managed by `post_tc`, while preserving `--track` hints for any unmanaged classes.
            let tc_manages_class =
                |cls: u32| tc.config().target_classes.as_ref().is_none_or(|cs| cs.contains(&cls));
            if track_enabled {
                let (ox, oy, rw, rh) = match overview_roi {
                    Some([x1, y1, x2, y2]) => (x1 as f32, y1 as f32, (x2 - x1) as f32, (y2 - y1) as f32),
                    None => (0.0, 0.0, orig_size[0] as f32, orig_size[1] as f32),
                };
                let sx = rw / from_size[0].max(1) as f32;
                let sy = rh / from_size[1].max(1) as f32;
                let (min_x, max_x) = (ox, (ox + rw).min(orig_size[0] as f32));
                let (min_y, max_y) = (oy, (oy + rh).min(orig_size[1] as f32));
                for tr in tracks {
                    if !allow_class(tr.class_id)
                        || tc_manages_class(tr.class_id)
                        || !tr.score.is_finite()
                        || !tr.bbox.x1.is_finite()
                        || !tr.bbox.y1.is_finite()
                        || !tr.bbox.x2.is_finite()
                        || !tr.bbox.y2.is_finite()
                    {
                        continue;
                    }
                    let x1 = (ox + tr.bbox.x1 * sx).clamp(min_x, max_x);
                    let y1 = (oy + tr.bbox.y1 * sy).clamp(min_y, max_y);
                    let x2 = (ox + tr.bbox.x2 * sx).clamp(min_x, max_x);
                    let y2 = (oy + tr.bbox.y2 * sy).clamp(min_y, max_y);
                    if x2 > x1 && y2 > y1 {
                        self.prev_hints.push(CropTrackHint {
                            center_px: [0.5 * (x1 + x2), 0.5 * (y1 + y2)],
                            class_id: tr.class_id,
                            priority: tr.score,
                        });
                    }
                }
            }
            let (max_x, max_y) = (orig_size[0] as f32, orig_size[1] as f32);
            for pred in tc.active_predictions() {
                if !allow_class(pred.class_id)
                    || !pred.confidence.is_finite()
                    || !pred.predicted_center_px[0].is_finite()
                    || !pred.predicted_center_px[1].is_finite()
                {
                    continue;
                }
                self.prev_hints.push(CropTrackHint {
                    center_px: [
                        pred.predicted_center_px[0].clamp(0.0, max_x),
                        pred.predicted_center_px[1].clamp(0.0, max_y),
                    ],
                    class_id: pred.class_id,
                    priority: pred.confidence,
                });
            }
            return;
        }

        if track_enabled {
            let (ox, oy, rw, rh) = match overview_roi {
                Some([x1, y1, x2, y2]) => (x1 as f32, y1 as f32, (x2 - x1) as f32, (y2 - y1) as f32),
                None => (0.0, 0.0, orig_size[0] as f32, orig_size[1] as f32),
            };
            let sx = rw / from_size[0].max(1) as f32;
            let sy = rh / from_size[1].max(1) as f32;
            let (min_x, max_x) = (ox, (ox + rw).min(orig_size[0] as f32));
            let (min_y, max_y) = (oy, (oy + rh).min(orig_size[1] as f32));
            for tr in tracks {
                if !allow_class(tr.class_id)
                    || !tr.score.is_finite()
                    || !tr.bbox.x1.is_finite()
                    || !tr.bbox.y1.is_finite()
                    || !tr.bbox.x2.is_finite()
                    || !tr.bbox.y2.is_finite()
                {
                    continue;
                }
                let x1 = (ox + tr.bbox.x1 * sx).clamp(min_x, max_x);
                let y1 = (oy + tr.bbox.y1 * sy).clamp(min_y, max_y);
                let x2 = (ox + tr.bbox.x2 * sx).clamp(min_x, max_x);
                let y2 = (oy + tr.bbox.y2 * sy).clamp(min_y, max_y);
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

/// Project detections from primary model resolution `from_size` (optionally cropped from
/// `overview_roi`) into full source-frame pixel coordinates `orig_size`.
pub(super) fn project_detections_to_orig(
    dets: &[Detection],
    from_size: [u32; 2],
    overview_roi: Option<[u32; 4]>,
    orig_size: [u32; 2],
) -> Vec<Detection> {
    let (ox, oy, rw, rh) = match overview_roi {
        Some([x1, y1, x2, y2]) => (x1 as f32, y1 as f32, (x2 - x1) as f32, (y2 - y1) as f32),
        None => {
            if from_size == orig_size {
                return dets.to_vec();
            }
            (0.0, 0.0, orig_size[0] as f32, orig_size[1] as f32)
        }
    };
    let sx = rw / from_size[0].max(1) as f32;
    let sy = rh / from_size[1].max(1) as f32;
    let (min_x, max_x) = (ox, (ox + rw).min(orig_size[0] as f32));
    let (min_y, max_y) = (oy, (oy + rh).min(orig_size[1] as f32));
    dets.iter()
        .filter_map(|d| {
            if !(d.score.is_finite()
                && d.bbox.x1.is_finite()
                && d.bbox.y1.is_finite()
                && d.bbox.x2.is_finite()
                && d.bbox.y2.is_finite())
            {
                return None;
            }
            let x1 = (ox + d.bbox.x1 * sx).clamp(min_x, max_x);
            let y1 = (oy + d.bbox.y1 * sy).clamp(min_y, max_y);
            let x2 = (ox + d.bbox.x2 * sx).clamp(min_x, max_x);
            let y2 = (oy + d.bbox.y2 * sy).clamp(min_y, max_y);
            (x2 > x1 && y2 > y1).then_some(Detection {
                bbox: Xyxy::new(x1, y1, x2, y2),
                score: d.score,
                class: d.class,
            })
        })
        .collect()
}

/// Strided RGB24 thumbnail (`<= 160x90`) for sub-millisecond full-frame scene-cut checks on 4K
/// streams without copying tens of megabytes per frame.
fn downsample_cut_thumb<'a>(frame: &'a Image, scratch: &mut Vec<u8>) -> Cow<'a, Image> {
    if frame.width <= CUT_THUMB_MAX_W && frame.height <= CUT_THUMB_MAX_H {
        return Cow::Borrowed(frame);
    }
    let tw = frame.width.clamp(1, CUT_THUMB_MAX_W);
    let th = frame.height.clamp(1, CUT_THUMB_MAX_H);
    let sw = frame.width as usize;
    let sh = frame.height as usize;
    scratch.resize((tw as usize) * (th as usize) * 3, 0);
    for ty in 0..th as usize {
        let sy = (ty * sh) / (th as usize);
        let src_row = sy * sw * 3;
        let dst_row = ty * (tw as usize) * 3;
        for tx in 0..tw as usize {
            let sx = (tx * sw) / (tw as usize);
            let si = src_row + sx * 3;
            let di = dst_row + tx * 3;
            scratch[di..di + 3].copy_from_slice(&frame.data[si..si + 3]);
        }
    }
    Cow::Owned(Image { width: tw, height: th, data: std::mem::take(scratch) })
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

#[cfg(test)]
mod tests {
    use folo_vision::boxes::Xyxy;
    use folo_vision::nms::Detection;

    use super::project_detections_to_orig;

    #[test]
    fn project_detections_drops_non_finite_coordinates_before_clamping() {
        let dets = [
            Detection { bbox: Xyxy::new(4.0, 4.0, f32::INFINITY, 12.0), score: 0.9, class: 0 },
            Detection { bbox: Xyxy::new(f32::NEG_INFINITY, 4.0, 12.0, 12.0), score: 0.9, class: 0 },
            Detection { bbox: Xyxy::new(4.0, f32::NAN, 12.0, 12.0), score: 0.9, class: 0 },
            Detection { bbox: Xyxy::new(4.0, 4.0, 12.0, 12.0), score: f32::NAN, class: 0 },
            Detection { bbox: Xyxy::new(4.0, 4.0, 12.0, 12.0), score: 0.8, class: 1 },
        ];
        let out = project_detections_to_orig(&dets, [32, 32], Some([10, 20, 74, 84]), [100, 100]);
        assert_eq!(out.len(), 1, "only the single finite detection should survive projection: {out:?}");
        assert_eq!(out[0].class, 1);
        assert_eq!(out[0].bbox, Xyxy::new(18.0, 28.0, 34.0, 44.0));
    }
}
