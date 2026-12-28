//! Zero-shot unseen-venue generalization benchmark for FOLO-Omni.
//!
//! Evaluates any [`OmniEntry`] on one base in-domain procedural room ([`ProceduralEnvSpec`]) and
//! three or more strictly unseen procedural test venues featuring novel backdrop styles, novel
//! wall topologies, novel warm/cool RGB palettes, deterministic zero-`libm` photometric
//! [`LightingShift`], and optional [`CameraShift`] (`ZoomCrop` / `Aspect16x9`).
//!
//! Crucially, entity tracking (`entity_iou_f1`, `entity_centroid_err`) is scored purely via
//! class-matched box-IoU and centroid error against transformed `Environment::render_boxes()` —
//! never via hardcoded RGB colour probes — so metrics remain exact across arbitrary palette,
//! lighting, and camera shifts.
//!
//! Pure in-memory library: zero file IO, zero platform `libm` calls, bit-identical deterministic
//! metrics and 128-bit FNV-1a fingerprints ([`Digest128`]) across OS, build profiles, and rayon
//! thread counts.

mod entries;
mod venues;

use folo_data::world::env::procedural::MAX_PROCEDURAL_STEPS;
use folo_data::world::{
    Action, ActionSpace, EnvConfig, Environment, FrameBox, ProceduralEnv, ProceduralEnvSpec,
};
use folo_data::{Image, Rng, mix_seed};
use folo_vision::{Detection, Evaluator, Truth};
use rayon::prelude::*;

use super::entries::frame_boxes_to_truths;
use super::eval::{
    box_iou_f64, eval_map50, match_dets_sorted, sanitize_detections, score_static_frames, validate_step_out,
};
use super::{OmniBenchError, OmniEntry, Result};
use crate::world::WorldRolloutContext;
use crate::world::eval::{OptionConsistency, env_domain_tag};
use crate::world::report::{Digest128, clean_f64, digest_write, is_finite_all, mean_f64, mean_opt_f64};

pub use entries::{ProceduralCopyLastEntry, ProceduralOracleOmniEntry};
use venues::transform_venue_observation;
pub use venues::{
    CameraShift, LightingShift, OmniGeneralizationConfig, OmniVenueSpec, apply_camera_shift,
    apply_lighting_shift,
};

/// Engine version of the zero-shot unseen-venue generalization benchmark (independent of
/// [`super::OMNI_BENCH_ENGINE_VERSION`]).
pub const OMNI_GENERALIZATION_ENGINE_VERSION: u32 = 1;

/// IoU matching threshold used for box-based entity tracking (`entity_iou_f1` & `entity_centroid_err`).
const ENTITY_TRACK_IOU_THRESH: f64 = 0.50;

crate::bench_structs! {
    /// Per-venue zero-shot detection, world-fidelity, and box-IoU entity-tracking metrics.
    OmniVenueMetrics {
        pub venue_name: String => "Venue identifier (or `\"unseen_mean\"` for the macro-average across unseen venues).", pub clean_map50: f64 => "Stateless single-frame detection `mAP@0.50` across all frames of this venue.",
        pub clean_map50_95: f64 => "Stateless single-frame detection `mAP@0.50:0.95` across all frames of this venue.", pub forecast_h1_map50: f64 => "1-step anticipatory future detection `mAP@0.50` at rollout horizon `h = 1`.",
        @opt pub psnr_1: Option<f64> => "1-step predicted frame PSNR (dB, finite-capped at `100.0`), or `None` when entry emits no frames.", pub ssim_1: f64 => "1-step predicted frame windowed SSIM (`0.0` when entry emits no frames).",
        pub entity_iou_f1: f64 => "Box-IoU entity tracking F1 (`IoU >= 0.50`, class-matched against `env.render_boxes()`).",
        @opt pub entity_centroid_err: Option<f64> => "Mean Euclidean centroid error in pixels across matched boxes (`None` when zero matches).",
    }
    /// Complete zero-shot unseen-venue generalization report produced by [`evaluate_omni_generalization`].
    OmniGeneralizationReport {
        pub entry_name: String => "Display name of the evaluated [`OmniEntry`].", pub engine_version: u32 => "Engine version ([`OMNI_GENERALIZATION_ENGINE_VERSION`]).",
        pub fingerprint: String => "Deterministic 128-bit lowercase hexadecimal fingerprint covering engine version, config, entry name, and every venue metric (excludes wall-clock timings).",
        pub in_domain: OmniVenueMetrics => "Metrics on the in-domain base venue.", pub unseen_venues: Vec<OmniVenueMetrics> => "Per-venue zero-shot metrics across all configured unseen venues in order.",
        pub unseen_mean: OmniVenueMetrics => "Macro-average metrics across [`Self::unseen_venues`].", pub generalization_gap_map50: f64 => "Clean `mAP@0.50` generalization gap (`in_domain.clean_map50 - unseen_mean.clean_map50`).",
        @opt pub generalization_gap_psnr: Option<f64> => "1-step PSNR generalization gap (`in_domain.psnr_1 - unseen_mean.psnr_1`), when frames are emitted.",
    }
}

impl OmniVenueMetrics {
    fn is_finite(&self) -> bool {
        is_finite_all!(self.clean_map50, self.clean_map50_95, self.forecast_h1_map50, self.ssim_1, self.entity_iou_f1; self.psnr_1, self.entity_centroid_err)
    }
}

impl OmniGeneralizationReport {
    fn check_finite(&self) -> Result<()> {
        crate::ensure!(
            self.in_domain.is_finite()
                && self.unseen_venues.iter().all(OmniVenueMetrics::is_finite)
                && self.unseen_mean.is_finite()
                && self.generalization_gap_map50.is_finite()
                && self.generalization_gap_psnr.is_none_or(f64::is_finite),
            OmniBenchError::Entry(
                "omni generalization report contains a non-finite floating-point value".into()
            ),
        );
        Ok(())
    }
}

struct VenueEpisode {
    ctx: WorldRolloutContext,
    context_boxes: Vec<Vec<FrameBox>>,
    actions: Vec<Action>,
    step_frames: Vec<Image>,
    step_boxes: Vec<Vec<FrameBox>>,
}

pub(super) fn build_venue_env(spec: &ProceduralEnvSpec, min_steps: u32) -> Result<ProceduralEnv> {
    let mut adj = spec.clone();
    adj.max_steps = adj.max_steps.max(min_steps).min(MAX_PROCEDURAL_STEPS);
    ProceduralEnv::new(adj).map_err(|e| OmniBenchError::Env(e.to_string()))
}

fn sample_exploratory_action(
    space: &ActionSpace,
    bindings: &[folo_data::world::ProceduralActionBinding],
    prev: Option<&Action>,
    step_idx: usize,
    rng: &mut Rng,
) -> Action {
    const STICKY_PROB: f32 = 0.65;
    if let Some(prev_act) = prev
        && step_idx > 0
        && rng.f32() < STICKY_PROB
    {
        return prev_act.clone();
    }
    match space {
        ActionSpace::Discrete { names } => {
            let n = names.len();
            if n <= 1 {
                return Action::Discrete(0);
            }
            let active: Vec<u32> = (0..n)
                .filter(|&i| {
                    if bindings.len() == n {
                        !matches!(bindings[i], folo_data::world::ProceduralActionBinding::Noop)
                    } else {
                        !matches!(
                            names[i].trim().to_ascii_lowercase().as_str(),
                            "noop" | "stay" | "idle" | "none"
                        )
                    }
                })
                .map(|i| i as u32)
                .collect();
            Action::Discrete(if active.is_empty() {
                rng.below(n) as u32
            } else {
                active[rng.below(active.len())]
            })
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            Action::Continuous((0..*dim).map(|i| rng.uniform(low[i], high[i])).collect())
        }
    }
}

fn generate_venue_episode(
    venue: &OmniVenueSpec,
    venue_tag: u64,
    ep_idx: usize,
    cfg: &OmniGeneralizationConfig,
) -> Result<VenueEpisode> {
    let warmup = cfg.context_len - 1;
    let min_steps = (warmup + cfg.horizon + 16) as u32;
    let mut env = build_venue_env(&venue.env_spec, min_steps)?;
    let action_space = env.action_space();
    let episode_seed = mix_seed(&[cfg.seed, venue_tag, 0x6E4E_5001, ep_idx as u64]);
    let mut act_rng = Rng::derive(&[cfg.seed, venue_tag, 0x6E4E_A002, ep_idx as u64]);

    let init = env.reset(episode_seed);
    let (init_frame, init_boxes) =
        transform_venue_observation(&init.frame, &env.render_boxes(), venue.lighting, venue.camera)?;

    let (mut context_frames, mut context_boxes, mut prefix_actions) = (
        Vec::with_capacity(cfg.context_len),
        Vec::with_capacity(cfg.context_len),
        Vec::with_capacity(warmup),
    );
    context_frames.push(init_frame);
    context_boxes.push(init_boxes);
    let (mut actions, mut step_frames, mut step_boxes) =
        (Vec::with_capacity(cfg.horizon), Vec::with_capacity(cfg.horizon), Vec::with_capacity(cfg.horizon));

    // Sticky actions continue across the context/forecast boundary.
    for step in 0..warmup + cfg.horizon {
        let action = sample_exploratory_action(
            &action_space,
            &venue.env_spec.action_bindings,
            actions.last().or_else(|| prefix_actions.last()),
            step,
            &mut act_rng,
        );
        let out = env.step(&action);
        let (frame, boxes) =
            transform_venue_observation(&out.frame, &env.render_boxes(), venue.lighting, venue.camera)?;
        if step < warmup {
            prefix_actions.push(action);
            context_frames.push(frame);
            context_boxes.push(boxes);
        } else {
            actions.push(action);
            step_frames.push(frame);
            step_boxes.push(boxes);
        }
    }
    let context_actions = prefix_actions.clone();

    let env_cfg = EnvConfig {
        resolution: venue.env_spec.resolution,
        fps: venue.env_spec.fps,
        max_steps: venue.env_spec.max_steps.max(min_steps).min(MAX_PROCEDURAL_STEPS),
        continuous: matches!(action_space, ActionSpace::Continuous { .. }).then_some(true),
    };
    let ctx = WorldRolloutContext {
        env_name: venue.venue_name.clone(),
        env_config: env_cfg,
        action_space,
        episode_seed,
        prefix_actions,
        context_frames,
        context_actions,
    };
    Ok(VenueEpisode { ctx, context_boxes, actions, step_frames, step_boxes })
}

/// Ignore low-confidence PR-curve tails only for hard entity F1 and centroid error.
const ENTITY_TRACK_CONF_THRESH: f32 = 0.25;

#[derive(Default)]
struct BoxTrackAccum {
    tp: u64,
    fp: u64,
    fn_count: u64,
    centroid_err_sum: f64,
}

impl BoxTrackAccum {
    fn add_frame(&mut self, preds: &[Detection], truths: &[Truth]) {
        let tp = match_dets_sorted(
            preds,
            truths,
            Some(ENTITY_TRACK_CONF_THRESH),
            ENTITY_TRACK_IOU_THRESH,
            box_iou_f64,
            |det, tr, _| {
                let (dx, dy) = (
                    0.5 * ((det.bbox.x1 + det.bbox.x2) - (tr.bbox.x1 + tr.bbox.x2)) as f64,
                    0.5 * ((det.bbox.y1 + det.bbox.y2) - (tr.bbox.y1 + tr.bbox.y2)) as f64,
                );
                self.centroid_err_sum += (dx * dx + dy * dy).sqrt();
            },
            |_| self.fp += 1,
        ) as u64;
        self.tp += tp;
        self.fn_count += (truths.len() as u64).saturating_sub(tp);
    }

    fn finalize(&self) -> (f64, Option<f64>) {
        let denom = 2 * self.tp + self.fp + self.fn_count;
        let f1 = if denom == 0 { 0.0 } else { clean_f64((2 * self.tp) as f64 / denom as f64) };
        (f1, (self.tp > 0).then(|| clean_f64(self.centroid_err_sum / self.tp as f64)))
    }
}

fn evaluate_venue<E: OmniEntry + ?Sized>(
    venue: &OmniVenueSpec,
    cfg: &OmniGeneralizationConfig,
    num_classes: usize,
    entry: &mut E,
) -> Result<OmniVenueMetrics> {
    let resolution = venue.env_spec.resolution;
    let venue_tag = env_domain_tag(&venue.venue_name);
    let episodes: Vec<VenueEpisode> = (0..cfg.episodes_per_venue)
        .into_par_iter()
        .map(|ep_idx| generate_venue_episode(venue, venue_tag, ep_idx, cfg))
        .collect::<Result<Vec<_>>>()?;

    let mut forecast_h1_eval = Evaluator::new(num_classes);
    let mut track = BoxTrackAccum::default();
    let mut frame_cons = OptionConsistency::default();
    let mut h1_pairs: Vec<(Image, Image)> = Vec::with_capacity(episodes.len());

    for ep in &episodes {
        entry.reset(&ep.ctx)?;
        for (h, (action, (gt_frame, gt_boxes))) in
            ep.actions.iter().zip(ep.step_frames.iter().zip(&ep.step_boxes)).enumerate()
        {
            let out = entry.step_rollout(action)?;
            validate_step_out("step_rollout", &out, resolution)?;
            frame_cons.record(out.frame.is_some());
            frame_cons
                .check("inconsistent frame output: step_rollout must emit Some(frame) or None consistently")
                .map_err(OmniBenchError::Entry)?;
            let preds = sanitize_detections(&out.anticipated_detections, num_classes, resolution);
            let truths = frame_boxes_to_truths(gt_boxes, resolution);
            if h == 0 {
                forecast_h1_eval.add_image(&preds, &truths);
                if let Some(pred_frame) = out.frame {
                    h1_pairs.push((pred_frame, gt_frame.clone()));
                }
            }
            track.add_frame(&preds, &truths);
        }
    }

    let (psnr_1, ssim_1) = if frame_cons.seen_some && !h1_pairs.is_empty() {
        let per_ep: Vec<(f64, f64)> = h1_pairs
            .par_iter()
            .map(|(pred_frame, gt_frame)| super::eval::frame_quality(pred_frame, gt_frame))
            .collect::<Result<Vec<_>>>()?;
        (Some(mean_f64(&per_ep, |&(p, _)| p)), mean_f64(&per_ep, |&(_, s)| s))
    } else {
        (None, 0.0)
    };

    let mut clean_eval = Evaluator::new(num_classes);
    for ep in &episodes {
        let frames = ep
            .ctx
            .context_frames
            .iter()
            .zip(ep.context_boxes.iter().map(Vec::as_slice))
            .chain(ep.step_frames.iter().zip(ep.step_boxes.iter().map(Vec::as_slice)));
        score_static_frames(entry, frames, num_classes, resolution, &mut clean_eval)?;
    }

    let clean_rep = clean_eval.compute();
    let (entity_iou_f1, entity_centroid_err) = track.finalize();

    Ok(OmniVenueMetrics {
        venue_name: venue.venue_name.clone(),
        clean_map50: clean_f64(clean_rep.map50 as f64),
        clean_map50_95: clean_f64(clean_rep.map50_95 as f64),
        forecast_h1_map50: eval_map50(&forecast_h1_eval),
        psnr_1,
        ssim_1,
        entity_iou_f1,
        entity_centroid_err,
    })
}

fn mean_unseen_metrics(venues: &[OmniVenueMetrics]) -> OmniVenueMetrics {
    OmniVenueMetrics {
        venue_name: "unseen_mean".into(),
        clean_map50: mean_f64(venues, |v| v.clean_map50),
        clean_map50_95: mean_f64(venues, |v| v.clean_map50_95),
        forecast_h1_map50: mean_f64(venues, |v| v.forecast_h1_map50),
        psnr_1: mean_opt_f64(venues, |v| v.psnr_1),
        ssim_1: mean_f64(venues, |v| v.ssim_1),
        entity_iou_f1: mean_f64(venues, |v| v.entity_iou_f1),
        entity_centroid_err: mean_opt_f64(venues, |v| v.entity_centroid_err),
    }
}

fn hash_venue_spec(h: &mut Digest128, v: &OmniVenueSpec) {
    use folo_data::world::ProceduralActionBinding as B;
    let (s, p, r) = (&v.env_spec, &v.env_spec.player, &v.env_spec.rules);
    digest_write!(*h;
        str: &v.venue_name, str: &s.name, str: &s.description, u32s: &s.resolution, f32: s.fps, u32: s.max_steps
    );
    match &s.action_space {
        ActionSpace::Discrete { names } => {
            digest_write!(*h; u8: 0, strs: names);
        }
        ActionSpace::Continuous { dim, low, high, names } => {
            digest_write!(*h; u8: 1, u64: *dim as u64, f32s: low, f32s: high, strs: names);
        }
    }
    digest_write!(*h;
        list: &s.action_bindings => |h, b| {
            let (tag, vals): (u8, &[f32]) = match *b {
                B::Noop => (0, &[]), B::Move { dx, dy } => (1, &[dx, dy]), B::Thrust { accel } => (2, &[accel]),
                B::Turn { radians } => (3, &[radians]), B::Dash { speed_mult } => (4, &[speed_mult]), B::Fire { speed } => (5, &[speed]),
            };
            digest_write!(*h; u8: tag, f32s: vals);
        },
        u8s: &[s.continuous_mode as u8, s.theme.style as u8],
        u8s: &s.theme.background, u8s: &s.theme.accent, u8s: &s.theme.wall_color,
        str: &p.class_name, u8: p.shape as u8, u8s: &p.color,
        f32s: &[p.radius, p.speed, p.start_pos[0], p.start_pos[1]], u32: p.hp,
        list: &s.walls => |h, w| { digest_write!(*h; f32s: &[w.x, w.y, w.w, w.h], u8s: &[u8::from(w.solid), u8::from(w.deadly)]); },
        strs: &s.class_names(),
        list: &s.entities => |h, e| {
            digest_write!(*h; str: &e.class_name, u8s: &[e.role as u8, e.shape as u8], u8s: &e.color,
                f32: e.radius, u32: e.count, u8s: &[u8::from(e.respawn), e.motion as u8], f32: e.speed, u8: e.spawn_region as u8);
        },
        f32: r.step_reward, opt_str: r.approach_class.as_deref(), f32: r.approach_weight,
        opt_str: r.avoid_class.as_deref(), f32s: &[r.avoid_min_dist, r.avoid_penalty],
        opt_str: r.align_class.as_deref(), opt_str: r.align_axis.as_deref(), f32: r.align_weight,
        list: &r.contacts => |h, ct| { digest_write!(*h; str: &ct.with_class, f32: ct.reward, u8: ct.effect as u8); },
        opt_f32: r.goal_score, f32s: &[v.lighting.exposure_gain, v.lighting.color_temp]
    );
    match v.camera {
        CameraShift::None => h.write_u8(0),
        CameraShift::ZoomCrop { zoom } => {
            digest_write!(*h; u8: 1, f32: zoom);
        }
        CameraShift::Aspect16x9 => h.write_u8(2),
    }
}

fn hash_venue_metrics(h: &mut Digest128, m: &OmniVenueMetrics) {
    digest_write!(*h;
        str: &m.venue_name, f64s: &[m.clean_map50, m.clean_map50_95, m.forecast_h1_map50],
        opt_f64: m.psnr_1, f64s: &[m.ssim_1, m.entity_iou_f1], opt_f64: m.entity_centroid_err
    );
}

fn compute_generalization_fingerprint(
    cfg: &OmniGeneralizationConfig,
    r: &OmniGeneralizationReport,
) -> String {
    let mut h = Digest128::new(0x0A1B_6E4E_5A11_0001);
    digest_write!(h;
        u32: r.engine_version,
        u64s: &[cfg.episodes_per_venue as u64, cfg.context_len as u64, cfg.horizon as u64, cfg.seed],
        call: hash_venue_spec(&cfg.in_domain), list: &cfg.unseen_venues => hash_venue_spec,
        str: &r.entry_name, call: hash_venue_metrics(&r.in_domain),
        list: &r.unseen_venues => hash_venue_metrics, call: hash_venue_metrics(&r.unseen_mean),
        f64: r.generalization_gap_map50, opt_f64: r.generalization_gap_psnr
    );
    h.finish_hex()
}

/// Evaluates `entry` zero-shot across the in-domain venue and every unseen venue in `cfg`,
/// returning a deterministic, finite-validated, 128-bit fingerprinted [`OmniGeneralizationReport`].
pub fn evaluate_omni_generalization<E: OmniEntry + ?Sized>(
    cfg: &OmniGeneralizationConfig,
    entry: &mut E,
) -> Result<OmniGeneralizationReport> {
    cfg.validate()?;
    let num_classes = cfg.in_domain.env_spec.class_names().len();
    let in_domain = evaluate_venue(&cfg.in_domain, cfg, num_classes, entry)?;
    let unseen_venues = cfg
        .unseen_venues
        .iter()
        .map(|v| evaluate_venue(v, cfg, num_classes, entry))
        .collect::<Result<Vec<_>>>()?;
    let unseen_mean = mean_unseen_metrics(&unseen_venues);
    let generalization_gap_map50 = clean_f64(in_domain.clean_map50 - unseen_mean.clean_map50);
    let generalization_gap_psnr =
        in_domain.psnr_1.zip(unseen_mean.psnr_1).map(|(in_p, un_p)| clean_f64(in_p - un_p));

    let mut report = OmniGeneralizationReport {
        entry_name: entry.name().to_string(),
        engine_version: OMNI_GENERALIZATION_ENGINE_VERSION,
        fingerprint: String::new(),
        in_domain,
        unseen_venues,
        unseen_mean,
        generalization_gap_map50,
        generalization_gap_psnr,
    };
    report.fingerprint = compute_generalization_fingerprint(cfg, &report);
    report.check_finite()?;
    Ok(report)
}
